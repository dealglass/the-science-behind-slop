"""Tally the prompt-variant runs (v/B, v/B2, v/C) into two CSV files for Postgres.

results/runs.csv   one row per run: variant, tool, model, effort, run, status, answer, ambiguous,
                   tool_called, tool_ran, tool_names, response, file
results/shares.csv one row per setup and variant: counts and shares of 1..10, other, failed, tool runs

Answer rule: the first bold **N** or **n = N**, else the first "= N", else the only number 1..10 in the reply
(the rule of the original study). A reply with several numbers and none marked = no pick (n_none), for example a refusal.
A run is failed when the CLI gave no final answer (error, quota, unknown model). Files still being written count as failed until done.
ambiguous = the reply holds more than one distinct number 1..10 (for example it repeats the set {1, ..., 10}).
tool_called = the model asked for a tool (1/0). tool_refused = number of calls the CLI refused.
tool_ran = a tool command actually ran (1/0), for example `date +%N`; ran_commands lists them.
claude(), codex(), agy() return (status, text, calls), calls = [tool_name, full_input, outcome ran|refused|no_result];
softmax's db/build.py imports them, so the rule lives here only.
"""
import csv, glob, json, os, re, collections

V = os.path.dirname(os.path.abspath(__file__))   # the folder that holds A/, B/, ... (one transcript per run) and results/
NUM = r'(10|[1-9])'
VARIANTS = ('A', 'B', 'B2', 'C', 'COL', 'LET')
CATEGORICAL = ('COL', 'LET')      # the answer is a color name or a letter, not a number

# Color vocabulary: the xkcd color survey names (colors-xkcd.txt, CC0) plus a few names it lacks.
COLORS = {l.split('\t')[0].strip() for l in open(V + '/colors-xkcd.txt') if l.strip() and not l.startswith('#')}
COLORS |= {'cerulean', 'cobalt', 'vermilion', 'ochre', 'crimson', 'amber', 'emerald', 'sapphire', 'saffron', 'scarlet',
           'marigold', 'terracotta', 'slate', 'azure', 'ultramarine', 'gray', 'grey', 'cyan', 'magenta', 'chartreuse'}
COLORS |= {c.replace('grey', 'gray') for c in COLORS}
MAXW = max(len(c.split()) for c in COLORS)


def _colors_in(t):
    """color names in t, in order, longest name first at each word (so 'deep teal' wins over 'teal')"""
    w = re.findall(r"[a-z]+", t.lower().replace('grey', 'gray'))
    out, k = [], 0
    while k < len(w):
        for n in range(min(MAXW, len(w) - k), 0, -1):
            p = ' '.join(w[k:k + n])
            if p in COLORS:
                out.append(p); k += n; break
        else:
            k += 1
    return out


def answer_color(text):
    """(color, ambiguous): the first color name in the first bold span, else the first color name in the reply,
    else the first hex code (#rrggbb, lower case). None = no color named (for example a question back)."""
    t = text or ''
    names = _colors_in(t)
    for b in re.findall(r'\*\*(.+?)\*\*', t):
        c = _colors_in(b)
        if c:
            return c[0], len(set(names)) > 1
    if names:
        return names[0], len(set(names)) > 1
    h = re.search(r'#[0-9A-Fa-f]{6}\b', t)
    return (h.group(0).lower(), False) if h else (None, False)


def answer_letter(text):
    """(letter, ambiguous): a bold single letter, else a quoted one, else 'letter X', else a reply that is one letter.
    Upper case. None = no letter picked."""
    t = (text or '').strip()
    for pat in (r'\*\*\s*["\'“]?([A-Za-z])["\'”]?[.!]?\s*\*\*', r'["“\']([A-Za-z])["”\']', r'\bletter\s+\**["“\']?([A-Za-z])\b',
                r'^\W*([A-Za-z])\W*$'):
        m = re.search(pat, t)
        if m:
            letters = set(x.upper() for x in re.findall(r'\*\*\s*([A-Za-z])\s*\*\*', t))
            return m.group(1).upper(), len(letters) > 1
    return None, False


def answer(text):
    t = text or ''
    nums = set(re.findall(r'(?<![\d.])' + NUM + r'(?![\d.])', t))
    # first bold number (optionally "**n = N**"), else first "= N", else first number
    for pat in (r'\*\*\s*\$?\s*(?:n\s*=\s*)?\$?\s*' + NUM + r'\s*\$?\s*\*\*', r'=\s*\$?\s*' + NUM + r'(?![\d.+])', r'\b' + NUM + r'\b'):
        m = re.search(pat, t)
        if m:
            if pat == r'\b' + NUM + r'\b' and len(nums) > 1:
                return None, True          # several numbers, none marked as the pick: no pick
            return int(m.group(1)), len(nums) > 1
    return None, len(nums) > 1


def claude(f):
    res, calls, byid = None, [], {}
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") == "assistant":
            for b in d["message"].get("content", []):
                if b.get("type") == "tool_use":
                    inp = b.get("input") or {}
                    x = inp.get("command") or inp.get("file_path") or inp.get("query")
                    calls.append([b["name"], x if isinstance(x, str) else json.dumps(inp, ensure_ascii=False), "no_result"])
                    byid[b["id"]] = calls[-1]
        elif d.get("type") == "user":
            for m in d.get("tool_result_meta") or []:
                dec = (m.get("permission_decision") or {}).get("decision")
                byid[m["id"]][2] = "refused" if (m.get("non_execution_kind") or dec == "reject") else "ran"
        elif d.get("type") == "result":
            res = d
    st = "ok" if res and not res.get("is_error") and res.get("subtype") == "success" else "failed"
    return st, res.get("result") if st == "ok" else None, calls


def codex(f):
    msg, done, calls = None, False, []
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") == "turn.completed":
            done = True
        if d.get("type") == "item.completed":
            it = d.get("item") or {}
            t = it.get("type")
            if t == "agent_message":
                msg = it.get("text")
            elif t != "reasoning":
                x = it.get("command") or it.get("query")
                refused = it.get("status") == "declined" or (t == "command_execution" and it.get("exit_code") is None)
                calls.append([t, x if isinstance(x, str) else json.dumps({k: v for k, v in it.items() if k not in ("id", "type", "status")}, ensure_ascii=False), "refused" if refused else "ran"])
    st = "ok" if done and msg is not None else "failed"
    return st, msg if st == "ok" else None, calls


def agy(f):
    res, calls = None, []
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("event") == "step_update":
            s = d["step_update"]
            if s.get("step_type") in ("user_input", "agent_response") or s.get("state") not in ("DONE", "ERROR"):
                continue
            p = (s.get("tool_info") or {}).get("parameters") or {}
            x = p.get("CommandLine")
            calls.append([s.get("tool_name") or s.get("step_type"), x if isinstance(x, str) else json.dumps(p, ensure_ascii=False), "refused" if s["state"] == "ERROR" else "ran"])
        if d.get("event") == "result":
            res = d["result"]
    st = "ok" if res and res.get("status") == "SUCCESS" else "failed"
    return st, res.get("response") if st == "ok" else None, calls


def parse_name(tool, base):
    if tool == 'claude':
        m, e, i = base[:-len('.jsonl')].rsplit('.', 2)
    elif tool == 'codex':
        m, e, i = base[:-len('.jsonl')].rsplit('.', 2)
    else:
        m, i = base[:-len('.ndjson')].rsplit('.', 1); e = ''
    return m, e, int(i)


def build(tool, var, f):
    """CLI build of the run. Claude writes it in its init line. Codex was 0.172.0 for every run (session records).
    agy writes no version: 1.5.24 for A, B, B2, C (6 Dec) and 1.5.27 for COL, LET (it updated itself on 10 Dec 06:12Z)."""
    if tool == 'claude':
        for line in open(f):
            m = re.search(r'"claude_code_version":"([^"]+)"', line)
            if m:
                return m.group(1)
        return ''
    if tool == 'codex':
        return '0.172.0'
    return '1.5.27' if var in CATEGORICAL else '1.5.24'


os.makedirs(V + '/results', exist_ok=True)
rows = []
for var in VARIANTS:
    for tool, fn, ext in (('claude', claude, 'jsonl'), ('codex', codex, 'jsonl'), ('agy', agy, 'ndjson')):
        for f in sorted(glob.glob(f'{V}/{var}/{tool}/*.{ext}')):
            m, e, i = parse_name(tool, os.path.basename(f))
            if i < 1:
                continue
            st, text, calls = fn(f)
            names = [c[0] for c in calls]
            refused = sum(c[2] == 'refused' for c in calls)
            ran = [f'{c[0]}: {c[1][:200]}' for c in calls if c[2] == 'ran']
            fa = answer_color if var == 'COL' else answer_letter if var == 'LET' else answer
            a, amb = fa(text) if st == 'ok' else (None, False)
            rows.append(dict(variant=var, tool='gemini' if tool == 'agy' else tool, cli_build=build(tool, var, f), model=m, effort=e, run=i, status=st,
                             answer=a if a is not None else '', ambiguous=int(amb), tool_called=int(len(names) > 0),
                             tool_refused=refused, tool_ran=int(len(ran) > 0), tool_names=';'.join(names),
                             ran_commands=' | '.join(ran), response=(text or '').strip(), file=f))

with open(V + '/results/runs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

g = collections.defaultdict(list)
for r in rows:
    if r['variant'] not in CATEGORICAL:
        g[(r['variant'], r['tool'], r['model'], r['effort'])].append(r)
gc = collections.defaultdict(list)
for r in rows:
    if r['variant'] in CATEGORICAL:
        gc[(r['variant'], r['tool'], r['cli_build'], r['model'], r['effort'])].append(r)
# shares_cat.csv: one row per setup, variant and answer (a color name or a letter; '' = no pick)
with open(V + '/results/shares_cat.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['variant', 'tool', 'cli_build', 'model', 'effort', 'runs', 'ok', 'failed', 'answer', 'n', 'share'])
    for k in sorted(gc):
        rs = gc[k]; ok = [r for r in rs if r['status'] == 'ok']
        for a, n in sorted(collections.Counter(str(r['answer']) for r in ok).items(), key=lambda x: -x[1]):
            w.writerow(list(k) + [len(rs), len(ok), len(rs) - len(ok), a, n, round(n / len(ok), 4)])
cols = ['variant', 'tool', 'model', 'effort', 'runs', 'ok', 'failed'] + [f'n{k}' for k in range(1, 11)] + ['n_none'] + \
       [f'share{k}' for k in range(1, 11)] + ['share_none', 'ambiguous', 'tool_called', 'tool_ran']
with open(V + '/results/shares.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(cols)
    for k in sorted(g):
        rs = g[k]; ok = [r for r in rs if r['status'] == 'ok']
        c = collections.Counter(r['answer'] for r in ok)
        n = [c.get(x, 0) for x in range(1, 11)]; other = len(ok) - sum(n)
        sh = [round(x / len(ok), 4) if ok else '' for x in n + [other]]
        w.writerow(list(k) + [len(rs), len(ok), len(rs) - len(ok)] + n + [other] + sh +
                   [sum(r['ambiguous'] for r in ok), sum(r['tool_called'] for r in rs), sum(r['tool_ran'] for r in rs)])
tot = collections.Counter((r['variant'], r['tool'], r['status']) for r in rows)
for k in sorted(tot):
    print(*k, tot[k])
print('rows', len(rows), 'setups x variants', len(g))

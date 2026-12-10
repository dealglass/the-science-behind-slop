"""Build the softmax database from empty: db/schema.sql, then every result file, through db/store.py.

Usage: .venv/bin/python db/build.py [DBNAME]     (default $SOFTMAX_DB or softmax; drops and recreates it)
Inputs: results/ (the result files), results/modal/ (db/snapshot_modal.py), results/code_sha256.json
(reader.py's hash per run file, recorded at run time), and the pick-a-num transcripts in frontier/transcripts.
The frontier runs are read with pick-a-num's own rules, imported from its tally.py.
Refuses to finish if a check fails: a duplicate reading, a count that does not add up, an enum value or a
column without a comment.
"""
import ast, glob, json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import internals  # noqa: E402  (contexts: the lens inputs)
from protocol import FRONTIER, RANGES  # noqa: E402
from db.store import DB, Store, connect  # noqa: E402

DB = sys.argv[1] if len(sys.argv) > 1 else DB
PICKANUM = "frontier/transcripts"


def functions(path, names):
    """Named functions of a script, defined without running its top level."""
    tree = ast.parse(open(path).read())
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) or
                           (isinstance(n, ast.Assign) and all(getattr(t, "id", "").isupper() for t in n.targets)) or
                           (isinstance(n, ast.FunctionDef) and n.name in names)], type_ignores=[])
    ns = {}
    exec(compile(mod, path, "exec"), ns)
    return ns


# ------------------------------------------------------------------------------------ create
with connect("postgres") as c:
    c.autocommit = True
    c.execute(f'DROP DATABASE IF EXISTS "{DB}"')
    c.execute(f'CREATE DATABASE "{DB}"')
st = Store(connect(DB))
conn = st.conn
conn.execute(open("db/schema.sql").read())
conn.commit()

# reference rows in a fixed order: checkpoints in training order, then prompts A, B, B2, C, ranges, wordings
for m in json.load(open("manifest.json")):
    st.checkpoint(m)
for k, p in FRONTIER.items():
    st.prompt(k, p, 1, 10)
for k, (p, lo, hi) in sorted(RANGES.items()):
    st.prompt(k, p, lo, hi)
for cid, p, lo, hi, op in internals.contexts():
    st.prompt(cid.split("/")[0], p, lo, hi)
conn.commit()

# Modal apps and charges; a run log names the app it ran in
app_logs = {}
for log in sorted(glob.glob("logs/*.log")):
    for a in set(re.findall(r"ap-[A-Za-z0-9]{22}", open(log, errors="replace").read())):
        app_logs[a] = log
st.billing(json.load(open("results/modal/billing.json")), app_logs)
log_app = {v: k for k, v in app_logs.items()}


def app_of(*logs):
    for log in logs:
        if log in log_app:
            return log_app[log]
    return None


# ------------------------------------------------------------------------------------ vLLM reads
# step1.json and step1-rerun.json's RL-Zero entries were superseded by step1-rlzero.json (read again with
# 3,500-token answers); test files are not data.
sha = json.load(open("results/code_sha256.json"))
VLLM = [("results/step1.json", "L4"), ("results/step1-rerun.json", "L40S"), ("results/step1-rlzero.json", "L40S")]
VLLM += [(f, "L40S" if "-long" in f else "L4") for f in sorted(glob.glob("results/s15/*.json")) if "test" not in f]
seen = {}
for src, gpu in VLLM:
    app = app_of(f"logs/{os.path.basename(src)[:-5]}.log")
    for r in json.load(open(src)):
        if "spec" not in r:
            continue
        name = r["spec"]["name"]
        if src in ("results/step1.json", "results/step1-rerun.json") and name.startswith("rlzero"):
            continue
        key = (name, r["spec"].get("prompt"))
        assert key not in seen, (key, src, seen.get(key))
        seen[key] = src
        st.vllm(r, src, gpu, sha.get(src), app)
print("vllm: checkpoint x prompt", len(seen))

# ------------------------------------------------------------------------------------ transformers reads
for src, own in (("results/internals/lens.json", False), ("results/internals/lens-own.json", True)):
    app = app_of(f"logs/{os.path.basename(src)[:-5]}.log")
    for r in json.load(open(src)):
        st.lens(r, src, own, app)
for p in json.load(open("results/internals/pairs.json")):
    st.pair(p, "results/internals/pairs.json", app_of("logs/pairs.log"))
for r in json.load(open("results/internals/ablate7.json")):
    st.ablation(r, "results/internals/ablate7.json", app_of("logs/ablate7.log"))
for src in ("results/internals/probes.json", "results/internals/probes-own.json"):
    for r in json.load(open(src)):
        st.probes(r)
st.activations(json.load(open("results/modal/activations.json")))
print("transformers reads, probes and activation pointers loaded")

# ------------------------------------------------------------------------------------ training data
for f in sorted(glob.glob("results/phrase/*.json")):
    base = os.path.basename(f)[:-5]
    if base.startswith("test"):
        continue
    if base == "pretrain-local":
        st.corpus(json.load(open(f)), "local")
    else:
        st.corpus(json.load(open(f)), "modal", app_of(f"logs/phrase-{base}-v2.log", f"logs/phrase-{base}.log"))
print("phrase search loaded")

# ------------------------------------------------------------------------------------ frontier runs
T = functions("frontier/scripts/tally.py", ["answer", "parse_name", "claude", "codex", "agy"])

FR, calls_rows = [], []
for var in ("A", "B", "B2", "C"):
    pid = conn.execute("SELECT prompt_id FROM prompt WHERE prompt_tag = %s", (var,)).fetchone()[0]
    for tool, ext in (("claude", "jsonl"), ("codex", "jsonl"), ("agy", "ndjson")):
        for f in sorted(glob.glob(f"{PICKANUM}/{var}/{tool}/*.{ext}")):
            m, e, i = T["parse_name"](tool, os.path.basename(f))
            if i < 1:
                continue
            status, txt, calls = T[tool](f)
            if status != "ok":
                continue
            a, amb = T["answer"](txt)
            rid = conn.execute("""INSERT INTO frontier_run (prompt_id, frontier_cli, model_name, reasoning_effort, run_number, response_text,
                                  answer, several_numbers, source_file) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING frontier_run_id""",
                               (pid, "gemini" if tool == "agy" else tool, m, e or None, i, (txt or "").strip(), a, amb, f)).fetchone()[0]
            FR.append(rid)
            calls_rows += [(rid, k, name, inp, outcome) for k, (name, inp, outcome) in enumerate(calls, 1)]
st._copy("frontier_tool_call", ["frontier_run_id", "call_index", "tool_name", "call_input", "tool_outcome"], calls_rows)
conn.commit()
print("frontier runs", len(FR), "tool calls", len(calls_rows))

# ------------------------------------------------------------------------------------ checks
for t in [r[0] for r in conn.execute("SELECT relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE nspname = 'public' AND relkind = 'r' ORDER BY 1")]:
    print(f"{t:20s} {conn.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>10,}")
for typ, vals, com in conn.execute("""SELECT t.typname, array_agg(e.enumlabel ORDER BY e.enumsortorder), obj_description(t.oid, 'pg_type')
                                      FROM pg_type t JOIN pg_enum e ON e.enumtypid = t.oid GROUP BY t.typname, t.oid"""):
    lines = {ln.split(":", 1)[0] for ln in (com or "").splitlines()}
    assert set(vals) <= lines, f"enum {typ}: no meaning line for {set(vals) - lines}"
missing = conn.execute("""SELECT c.relname, a.attname FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public' AND c.relkind = 'r' AND a.attnum > 0 AND NOT a.attisdropped
      AND col_description(c.oid, a.attnum) IS NULL""").fetchall()
assert not missing, f"columns without a comment: {missing}"
conn.commit()
conn.autocommit = True
conn.execute("ANALYZE")
print("every enum value and every column has a comment")

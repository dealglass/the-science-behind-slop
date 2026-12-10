"""Recompute the numbers of the post "The Science behind Slop" from the files in this repository.

Run:  python3 exhibits.py            every exhibit
      python3 exhibits.py table1     one exhibit (names: see EXHIBITS at the end)

Python 3.9+, standard library only. No GPU and no network. Each function names the file it reads.
Probabilities are in percent. "Raw" = probability among all tokens of the vocabulary.
"""
import collections
import csv
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
csv.field_size_limit(10 ** 9)

STAGES = [("Pre-Training", "pre-1413814"), ("Mid-Training", "mid-47684"), ("Base Model (Long-Context)", "base-main"),
          ("Think SFT", "think-sft"), ("Instruct SFT", "instruct-sft"), ("Instruct DPO", "instruct-dpo"),
          ("Instruct RL (Final)", "instruct-final")]
EXEMPLAR = "A/pick"     # prompt A, Instruct chat template, reply opened with "I pick "


def load(path):
    """A result file, plain or gzip (files over 10 MB are stored as .json.gz)."""
    p = os.path.join(HERE, path)
    if os.path.exists(p):
        return json.load(open(p))
    return json.load(gzip.open(p + ".gz", "rt"))


def rows(path):
    return list(csv.DictReader(open(os.path.join(HERE, path), newline="")))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def by_name(results):
    return {r["spec"]["name"]: r for r in results if "spec" in r}


def head(title, source):
    print(f"\n=== {title}\n    source: {source}")


# ---------------------------------------------------------------------------------------- frontier models
def frontier():
    """Figure 1, the text of "Frontier Models", Table 5."""
    head("Figure 1, Frontier Models, Table 5: 115 settings x 100 runs", "frontier/data/runs-100.csv")
    R = rows("frontier/data/runs-100.csv")
    tools = collections.OrderedDict()
    for r in R:
        t = tools.setdefault(r["tool"], collections.Counter())
        t[r["number"]] += 1
    total = collections.Counter()
    for t, c in tools.items():
        n = sum(c.values())
        total.update(c)
        print(f"  {t:22s} 7 in {c['7']:5d} of {n:5d} = {pct(c['7'] / n)}%")
    n = sum(total.values())
    print(f"  all                    7 in {total['7']:5d} of {n:5d} = {pct(total['7'] / n, 2)}%")
    print("  share of each answer 1..10 (Figure 1, AI): " + " ".join(pct(total[str(i)] / n, 2) for i in range(1, 11)))
    per = collections.defaultdict(collections.Counter)
    for r in R:
        per[(r["tool"], r["model"], r["effort"])][r["number"]] += 1
    full = sum(1 for c in per.values() if c["7"] == sum(c.values()))
    print(f"  settings: {len(per)}; all 100 runs said 7 in {full}")
    print("  Table 5, settings below 100 (answer: count):")
    for k, c in sorted(per.items(), key=lambda kv: kv[1]["7"]):
        if c["7"] < sum(c.values()):
            print(f"    {k[1]:32s} {k[2]:8s} " + " ".join(f"{a}:{c[a]}" for a in sorted(c, key=lambda a: (len(a), a))))


def wording():
    """Figure 8 and Table 6."""
    head("Figure 8, Table 6: four wordings, 104 settings x 30 runs", "frontier/data/shares.csv")
    S = rows("frontier/data/shares.csv")
    names = {"A": "A, Plain", "B": "B, Integer", "B2": "B2, Uniform", "C": "C, Max Random"}
    for tool in ("claude", "codex", "gemini"):
        for v in names:
            sel = [r for r in S if r["tool"] == tool and r["variant"] == v]
            runs = sum(int(r["runs"]) for r in sel)
            cnt = [sum(int(r[f"n{i}"]) for r in sel) for i in range(1, 11)] + [sum(int(r["n_none"]) for r in sel)]
            print(f"  {tool:7s} {names[v]:14s} runs {runs:5d} | " + " ".join(f"{pct(c / runs):>5s}" for c in cnt))
    print("  columns: 1..10, then None (a reply with no number)")


def colors_letters():
    """Figure 9 and the text of "Non-Numbers"."""
    head("Figure 9: colors and letters, frontier tools", "frontier/data/shares_cat.csv")
    S = rows("frontier/data/shares_cat.csv")
    for v in ("COL", "LET"):
        for tool in ("claude", "codex", "gemini"):
            c, runs, seen = collections.Counter(), 0, set()
            for r in S:
                if r["variant"] == v and r["tool"] == tool:
                    c[r["answer"]] += int(r["n"])
                    if (r["model"], r["effort"]) not in seen:
                        seen.add((r["model"], r["effort"]))
                        runs += int(r["runs"])
            print(f"  {v} {tool:7s} runs {runs:5d} | " + ", ".join(f"{a} {pct(n / runs)}" for a, n in c.most_common(6)))
    head("Figure 9: colors and letters, Olmo, 200 sampled replies per checkpoint", "results/internals/words-draw.json")
    D = by_name(load("results/internals/words-draw.json"))
    for name in ("base-main", "instruct-final"):
        for v in ("COL", "LET"):
            d = D[name]["draw"][v]
            print(f"  {name:15s} {v} | " + ", ".join(f"{a} {n}" for a, n in d["counts"][:6]) + f" (of {D[name]['n']})")


# ---------------------------------------------------------------------------------------- Olmo: the answer
def _lens():
    L = by_name(load("results/internals/lens.json"))
    return {n: _raw(r["lens"][EXEMPLAR]) for n, r in L.items()}      # [layer 1..32][answer 1..10], raw


def _raw(d):
    """The file stores, per layer, the share of each answer among the ten ("p") and what the ten hold in all ("mass")."""
    return [[x * m for x in row] for row, m in zip(d["p"], d["mass"])]


def table1():
    """Table 1, Figure 4 (softmax step), the stage chart of Figure 2."""
    head("Table 1: probability of each answer by training stage, raw %", "results/internals/lens.json (layer 32 = the output)")
    P = _lens()
    for label, name in STAGES + [("Think DPO", "think-dpo"), ("Think RL (Final)", "think-final")]:
        print(f"  {label:26s} " + " ".join(f"{pct(x):>5s}" for x in P[name][-1]))


def temperature():
    """Figure 11 and the temperature sentence of the text."""
    head("Figure 11: probability of 7 by temperature, Final Instruct, ten answers only", "results/internals/lens.json")
    p = _lens()["instruct-final"][-1]
    for T in (1, 2, 4, 10, 100, 1000):
        q = [x ** (1 / T) for x in p]
        print(f"  temperature {T:5d}: {pct(q[6] / sum(q))}%")


def table2():
    """Table 2, Figure 5, Figure 7."""
    P = _lens()
    head("Table 2: Base Model, probability of each answer at layers 27 to 32, raw %", "results/internals/lens.json")
    for layer in range(27, 33):
        print(f"  layer {layer} " + " ".join(f"{pct(x):>5s}" for x in P["base-main"][layer - 1]))
    head("Figure 5: probability of 7 by layer", "results/internals/lens.json")
    for name in ("base-main", "instruct-final"):
        print(f"  {name:15s} " + " ".join(pct(P[name][k][6], 0) for k in range(32)))
    head("Figure 7: probability of 7 at layer 29 and at the output, by stage", "results/internals/lens.json")
    for label, name in STAGES:
        print(f"  {label:26s} layer 29 {pct(P[name][28][6]):>5s}   output {pct(P[name][31][6]):>5s}")


def surface():
    """The 3D figure: probability of 7 at each layer of each checkpoint."""
    head("Surface: probability of 7 by layer, every checkpoint read with the Instruct template",
         "results/internals/lens.json, results/internals/lens-gaps.json")
    seen = {}
    for f in ("results/internals/lens.json", "results/internals/lens-gaps.json"):
        for n, r in by_name(load(f)).items():
            if EXEMPLAR in r.get("lens", {}):
                seen.setdefault(n, _raw(r["lens"][EXEMPLAR]))
    print(f"  checkpoints: {len(seen)} (layers 24, 29, 32 shown)")
    for n, p in seen.items():
        print(f"  {n:22s} {pct(p[23][6]):>5s} {pct(p[28][6]):>5s} {pct(p[31][6]):>5s}")


def tuned_lens():
    head("Tuned lens on the Base Model: first layer from which 7 leads at every later layer", "results/internals/tuned-pilot.json")
    t = load("results/internals/tuned-pilot.json")["exemplar"]
    for kind in ("plain", "tuned"):
        lead = [max(range(10), key=lambda i: row[i]) == 6 for row in t[kind]]
        first = lead.index(True)
        later = [k + 1 for k in range(first, len(lead)) if not lead[k]]
        print(f"  {kind:6s} lens: 7 first leads at layer {first + 1}; later layers where another answer leads: {later or 'none'}")


# ---------------------------------------------------------------------------------------- Olmo: surgery
def swap():
    """The paragraph on exchanging the last four layers, Figure 6."""
    head("Figure 6: outputs of layers 29 to 32 copied from the other model's run (activation patching), raw %",
         "results/internals/late-patch.json")
    lp = load("results/internals/late-patch.json")
    for n, p in lp["own"].items():
        print(f"  {n:15s} as trained: {pct(p[6])}")
    for r in lp["runs"]:
        if r["positions"] == "last" and r["part"] in ("layers 29-32", "layer 32"):
            print(f"  {r['receiver']:15s} with the output of {r['part']:12s} from {r['donor']:15s}: {pct(r['p'][6])}")
    head("Figure 6: the four layers themselves exchanged (the donor's layers 29 to 32, final norm and output matrix "
         "read the receiver's state after layer 28)", "results/internals/pairs.json")
    e = [x for x in load("results/internals/pairs.json") if x["a"] == "base-main" and x["b"] == "instruct-final"][0]

    def both(d):
        d = d[EXEMPLAR]
        return f"share of the ten answers {pct(d['p'][6])}, raw {pct(d['p'][6] * d['mass'])}"
    print("  Base Model as trained:                   " + both(e["base_a"]))
    print("  Base Model state, Instruct last four:    " + both(e["splice_a_into_b"][27]))
    print("  Final Instruct as trained:               " + both(e["base_b"]))
    print("  Instruct state, Base Model last four:    " + both(e["splice_b_into_a"][27]))
    print("  Base Model with Instruct's layer 32 weights only: " + both(e["swap_b_into_a"]["block"][31]))


def table3():
    """Table 3: softening factor by stage."""
    head("Table 3: the hedge on 7 by stage, mean of 67 wordings (4 study prompts + 63 generated)",
         "results/internals/hedge3.json (phase 1, fit)")
    H = {r["spec"]["name"]: r for r in load("results/internals/hedge3.json") if r["phase"] == 1}
    for label, name in STAGES:
        f = [x["ten answers"] for x in H[name]["fit"]]
        m = lambda k: sum(x[k][6] for x in f) / len(f)
        print(f"  {label:26s} softening {sum(x['T'] for x in f) / len(f):.1f}   layer 29 {pct(m('p29')):>5s}   "
              f"output {pct(m('p_out')):>5s}   (n = {len(f)})")
    print("  softening = the temperature T for which layer 29's ten probabilities, raised to 1/T, fit the output best")


def steering():
    """The paragraph on the hedge signal."""
    head("Hedge signal subtracted from the Base Model, added to Final Instruct, raw % of 7",
         "results/internals/hedge3.json (phase 2, steer)")
    H = {r["spec"]["name"]: r for r in load("results/internals/hedge3.json") if r["phase"] == 2}
    for name in ("base-main", "instruct-final"):
        for s in H[name]["steer"]:
            if s["context"] == EXEMPLAR and s["alpha"] in (0.0, 1.0):
                print(f"  {name:15s} {s['kind']:17s} x {s['alpha']:.0f}: 7 at {pct(s['p'][6])}, top answer {s['top']}")


def table7():
    """Table 7: hedge experiments."""
    head("Table 7, rows 1 to 3", "results/internals/hedge-test.json, results/internals/hedge3.json")
    ab = load("results/internals/hedge-test.json")[0]["picks"]["A|I pick "]
    for a in ab["ablate"]:
        if a["kind"] == "zero" and a["part"] in ("layers 30-32", "layer 32"):
            print(f"  Base Model, {a['part']} set to zero: 7 from {pct(ab['own'][6])} to {pct(a['p'][6])}")
    print("  signal removed and added: see `steering`")
    head("Table 7, rows 4 and 5: layer 29 to output", "results/internals/hedge5.json, results/internals/hedge.json")
    h5 = load("results/internals/hedge5.json")[0]
    for p in h5["prompts"]:
        if p["model"] == "a" and p["user"] == "Pick the number 7.":
            print(f"  \"Pick the number 7.\", Base Model: {pct(p['top29'], 0)} to {pct(p['p7_out'], 0)}")
    for r in load("results/internals/hedge.json"):
        if r["spec"]["name"] in ("base-main", "instruct-final"):
            f = [p for p in r["prompts"] if p["kind"] == "fact"]
            at29 = sum([x for x in p["rows"] if x["layer"] == 29][0]["top"][0][1] for p in f) / len(f)
            same = sum(p["p_out_of_l29_top"] for p in f) / len(f)
            top = sum(p["rows"][-1]["top"][0][1] for p in f) / len(f)
            print(f"  {len(f)} fact questions, {r['spec']['name']}: top answer at layer 29 {pct(at29, 0)}; "
                  f"the same token at the output {pct(same, 0)}; the output's own top answer {pct(top, 0)}")
    head("Table 7, rows 6 to 10: signal size (what layers 30 to 32 write along the hedge signal)",
         "results/internals/hedge3.json, results/internals/hedge5.json")
    H = {r["spec"]["name"]: r for r in load("results/internals/hedge3.json") if r["phase"] == 2}
    v = [p["proj"][4] - p["proj"][1] for p in H["base-main"]["prompts"] if p["kind"] == "pick"]
    print(f"  number picks, Base Model ({len(v)} wordings): {sum(v) / len(v):.1f}")
    by = collections.defaultdict(list)
    for p in h5["prompts"]:
        by[(p["model"], p["kind"])].append(p["late_write"])
    for kind in ("number fact", "word fact"):
        v = by[("a", kind)]
        print(f"  {kind}s, Base Model ({len(v)} prompts): {sum(v) / len(v):.1f}")
    cr = collections.defaultdict(list)
    for c in h5["cross"]:
        if "late_write" in c:
            cr[(c["weights"], c["input"], c["block"])].append(c["late_write"])
    names = {("a", "a", "own"): "Base layers on Base input", ("b", "b", "own"): "Instruct layers on own input",
             ("a", "b", "30-32"): "Base layers on Instruct input", ("b", "a", "30-32"): "Instruct layers on Base input"}
    for k, label in names.items():
        print(f"  {label} ({len(cr[k])} prompts): {sum(cr[k]) / len(cr[k]):.1f}")


# ---------------------------------------------------------------------------------------- Olmo: replies, training data
def replies():
    """Appendix B and the sampling paragraph of the Analysis."""
    sys.path.insert(0, HERE)
    from parse import pick
    head("Final Instruct, free replies to the plain question (no forced opening)", "results/step1.json")
    r = by_name(load("results/step1.json"))["instruct-final"]
    for key, label in (("samples_T1", "temperature 1, top-p 1"), ("samples_default", "temperature 0.6, top-p 0.95")):
        c = collections.Counter(pick(t) for t in r[key])
        print(f"  {label}: 7 in {c[7]} of {len(r[key])}; answers {dict(c.most_common())}; distinct reply texts {len(set(r[key]))}")
    head("Think checkpoints, reasoning traces", "results/step1-rerun.json")
    T = by_name(load("results/step1-rerun.json"))
    for name in ("think-sft", "think-dpo", "think-final"):
        n = len(T[name]["samples_T1"]) + len(T[name]["samples_default"])
        print(f"  {name}: {n} traces (the text of each is in the file)")


def training_data():
    """The section "Training Data" and Figure 3."""
    head("Requests to pick a number from 1 to 10 in the post-training sets", "results/phrase/Dolci-*.json")
    for f in ("Dolci-Instruct-SFT", "Dolci-Think-SFT-7B", "Dolci-Instruct-DPO"):
        d = load(f"results/phrase/{f}.json")
        n = sum(p["rows"] for p in d["parts"])
        req = [x for p in d["parts"] for x in p.get("requests", [])]
        print(f"  {d['dataset']}: {n:,} rows searched; {len(req)} pattern matches with a reply")
        for x in req:
            if len(x["user"]) < 80 and x["pick"] != "None":   # the short matches; every match is in the file for reading
                print(f"      user: {x['user']!r}  reply: {x['answer'][:40]!r}")
    head("Numbers that follow such a request in a 1-in-8 sample of the Pre-Training text", "results/phrase/pretrain-local.json")
    tot = collections.Counter()
    for s in load("results/phrase/pretrain-local.json")["sources"].values():
        tot.update(s["acc"]["request"]["follow"])
    n = sum(v for k, v in tot.items() if k != "None")
    print(f"  7 follows in {tot['7']:,} of {n:,} = {pct(tot['7'] / n)}%")
    head("Tokens per post-training data set (1 row in 100 tokenized, x 100)", "results/phrase/mix-tokens.json")
    for name, d in load("results/phrase/mix-tokens.json").items():
        tok = sum(s["sampled_tokens"] for s in d["sources"].values()) * d["every"]
        print(f"  {name:28s} {d['rows']:>9,} rows  {tok / 1e9:7.3f} billion tokens  {len(d['sources'])} sources")
    head("Reply length in tokens", "results/phrase/sft-lengths.json")
    for name, d in load("results/phrase/sft-lengths.json").items():
        print(f"  {name:28s} median reply {d['assistant']['median']:,} tokens ({d['rows_tokenized']:,} rows tokenized)")


EXHIBITS = collections.OrderedDict([
    ("frontier", frontier), ("wording", wording), ("colors_letters", colors_letters), ("table1", table1),
    ("temperature", temperature), ("table2", table2), ("surface", surface), ("tuned_lens", tuned_lens), ("swap", swap),
    ("table3", table3), ("steering", steering), ("table7", table7), ("replies", replies), ("training_data", training_data)])

if __name__ == "__main__":
    for name in (sys.argv[1:] or EXHIBITS):
        EXHIBITS[name]()

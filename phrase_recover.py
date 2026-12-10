"""Work out which files two interrupted phrase-search results cover, and fill what is missing (local CPUs, no Modal).

Both saved results hold counts per source folder but no list of the files counted, and neither log names a file.
So the files are found from the counts: every file that could be missing is scanned again with the same rules,
and the saved docs, bytes and match counts of its source must equal, exactly, the sum over the files said to be done.
If no choice of files, or more than one, gives that equality, the run stops with an error and writes nothing.

  pretrain  results/phrase/pretrain-local.json, written by the earlier local_scan.py. Files finish out of order,
            so the 3,560 counted files are the first 3,572 of the shuffled order less the 12 that the 12 workers
            had in hand. Finds those 12 and writes done_files into the result; local_scan.py resumes from that.
  long      results/phrase/long.json, the Modal run that lost 20 batches of 40 files. Batches are slices of the
            sorted file list; per-source file counts fix 14 of the 20, and the other 6 lie somewhere in three large
            sources, which are scanned whole to find them. Merges the 800 missing files and rewrites the result.

Usage: .venv/bin/python phrase_recover.py pretrain|long [workers] [workers of the dead pretrain run, default 12]

Scanned files are saved every minute beside the result (<result>.parts.json), so a rerun picks up where it died.
The original result is copied to results/phrase/backup-2026-12-08/ before it is rewritten.
"""
import copy, itertools, json, os, shutil, sys, time
from collections import Counter

from local_scan import plan, scan, save, source          # downloads and scanning: one copy, in local_scan.py
from phrase_search import PATTERNS, merge                # matching rules and merging: one copy, in phrase_search.py

HERE = os.path.dirname(os.path.abspath(__file__))
BACKUP = os.path.join(HERE, "results/phrase/backup-2026-12-08")
BATCH = 40                                               # drive_phrase.sh ran the long set with --batch 40, unshuffled


def scan_parts(dataset, files, workers, sidecar):
    """{file: counts of its source} for every file, resuming from and saving to the sidecar."""
    parts = json.load(open(sidecar)) if os.path.exists(sidecar) else {}
    todo = [f for f in files if f not in parts]
    print(f"{len(files)} files to scan: {len(files) - len(todo)} already in {sidecar}, {len(todo)} to go, {workers} workers", flush=True)
    errors, t0, last, n = [], time.time(), time.time(), 0
    for f, r in scan(dataset, todo, workers):
        o = r[source(f)]
        n += 1
        if o.get("errors"):
            errors += o["errors"]
        else:
            parts[f] = o
        if time.time() - last > 60 or n == len(todo):
            save(sidecar, parts)
            last = time.time()
            gb = sum(parts[x]["bytes"] for x in files if x in parts) / 1e9
            print(f"{len(files) - len(todo) + n - len(errors)}/{len(files)} files  {gb:.1f} GB text  {time.time() - t0:.0f}s  "
                  f"{n / (time.time() - t0) * 60:.1f} files/min  failed {len(errors)}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} files failed, run again to retry them: {errors[:3]}")
    return parts


def total(parts):
    """Sum per-file (or per-batch) counts of one source, in the order given."""
    t = {}
    for o in parts:
        merge(t, {"s": o})
    return t.get("s", {"files": 0, "docs": 0, "bytes": 0, "acc": {n: {"n": 0, "follow": {}} for n in PATTERNS}})


def counts(o):
    return (o["files"], o["docs"], o["bytes"], {n: (o["acc"][n]["n"], dict(sorted(o["acc"][n]["follow"].items()))) for n in PATTERNS})


def subsets(vals, k, target):
    """Every k-subset of vals' keys whose values (tuples) add up to target. k up to 4."""
    add = lambda a, b: tuple(x + y for x, y in zip(a, b))
    sub = lambda a, b: tuple(x - y for x, y in zip(a, b))
    ids = sorted(vals)
    if k == 1:
        return [(i,) for i in ids if vals[i] == target]
    pairs = {}
    for a, b in itertools.combinations(ids, 2):
        pairs.setdefault(add(vals[a], vals[b]), []).append((a, b))
    if k == 2:
        return pairs.get(target, [])
    found = set()
    if k == 3:
        for i in ids:
            found |= {tuple(sorted(p + (i,))) for p in pairs.get(sub(target, vals[i]), []) if i not in p}
    elif k == 4:
        for s, ps in pairs.items():
            for q in pairs.get(sub(target, s), []):
                found |= {tuple(sorted(p + q)) for p in ps if not set(p) & set(q)}
    else:
        raise ValueError(f"k={k} not handled")
    return sorted(found)


def left_out(src, units, k, saved, among=None):
    """The k units (files or batches) of one source that the saved counts do not include. Exactly one answer or an error.
    units is every unit of the source that the saved counts may hold; among, if given, limits which of them can be the k."""
    saved = saved or total([])
    everything = total(units.values())
    target = tuple(a - b for a, b in zip(counts(everything)[:3], counts(saved)[:3]))    # files, docs, bytes of what is missing
    cands = subsets({u: counts(units[u])[:3] for u in (among or units)}, k, target)
    good = [c for c in cands if counts(total(o for u, o in units.items() if u not in c)) == counts(saved)]
    if len(good) != 1:
        raise RuntimeError(f"{src}: {len(cands)} choices match files/docs/bytes, {len(good)} match every count; need exactly 1")
    f, d, b, acc = counts(saved)
    print(f"CHECK {src}: {len(units) - k} of {len(units)} rescanned units reproduce the saved counts exactly "
          f"(files {f}, docs {d}, bytes {b}, matches {' '.join(f'{n}={v[0]}' for n, v in acc.items())}, and each following-number count); "
          f"left out: {len(good[0])}", flush=True)
    return list(good[0])


def backup(path):
    os.makedirs(BACKUP, exist_ok=True)
    dst = os.path.join(BACKUP, os.path.basename(path))
    if not os.path.exists(dst):                          # the first copy is the original; never replace it
        shutil.copy2(path, dst)
    return dst


def pretrain(workers, workers_then):
    out = os.path.join(HERE, "results/phrase/pretrain-local.json")
    prev = json.load(open(out))
    if "done_files" in prev:
        print(f"RECOVERED already: {out} lists {len(prev['done_files'])} done files")
        return
    dataset, saved = prev["dataset"], prev["sources"]
    order = plan(dataset, prev["sample_every"])
    assert len(order) == prev["files_total"], (len(order), prev["files_total"])
    assert sum(o["files"] for o in saved.values()) == prev["files_done"] and not any(o.get("errors") for o in saved.values())
    # A worker takes a file only when it is free, in order: the files started are a prefix of the order,
    # and at most workers_then of them were unfinished when the result was written.
    window = order[:prev["files_done"] + workers_then]
    excess = Counter(map(source, window))
    excess.subtract({s: o["files"] for s, o in saved.items()})
    excess = {s: n for s, n in excess.items() if n}
    assert all(n > 0 for n in excess.values()) and sum(excess.values()) == workers_then, excess
    print(f"{dataset}: first {len(window)} files of the order hold {prev['files_done']} counted + {workers_then} not counted, in sources {excess}", flush=True)
    cand = [f for f in window if source(f) in excess]
    parts = scan_parts(dataset, cand, workers, out[:-5] + ".recover.parts.json")
    missing = []
    for s, k in sorted(excess.items()):
        missing += left_out(s, {f: parts[f] for f in cand if source(f) == s}, k, saved.get(s))
    done = [f for f in window if f not in set(missing)]
    assert len(done) == len(set(done)) == prev["files_done"]
    print("not counted, positions in the order:", sorted(order.index(f) for f in missing), flush=True)
    backup(out)
    save(out, {**prev, "done_files": done})
    print(f"RECOVERED {len(done)} done files written to {out}; {len(order) - len(done)} remain of {len(order)}", flush=True)


def long(workers):
    out = os.path.join(HERE, "results/phrase/long.json")
    prev = json.load(open(out))
    if prev["batches_done"] == prev["batches"]:
        n = sum(o["files"] for o in prev["sources"].values())
        print(f"DONE {n}/{prev['files_total']}  (already filled)")
        return
    dataset, saved = prev["dataset"], prev["sources"]
    from huggingface_hub import HfApi
    files = sorted(f for f in HfApi().list_repo_files(dataset, repo_type="dataset")
                   if f.startswith("data/") and (".jsonl" in f or f.endswith(".parquet")))        # the list phrase_search.main builds
    assert len(files) == prev["files_total"], (len(files), prev["files_total"])
    assert not prev["batch_errors"] and not any(o.get("errors") for o in saved.values())
    batches = [files[i:i + BATCH] for i in range(0, len(files), BATCH)]
    assert len(batches) == prev["batches"]
    comp = [Counter(map(source, b)) for b in batches]
    by_src = {}
    for i, c in enumerate(comp):
        for s in c:
            by_src.setdefault(s, []).append(i)
    deficit = {s: sum(comp[i][s] for i in bs) - saved.get(s, {"files": 0})["files"] for s, bs in by_src.items()}
    assert min(deficit.values()) >= 0 and sum(deficit.values()) == len(files) - sum(o["files"] for o in saved.values())
    # A batch is whole: all of its files are in the saved counts or none. Per-source file counts settle most batches.
    state, changed = {}, True                            # batch index -> True (missing) / False (done)
    while changed:
        changed = False
        for s, bs in by_src.items():
            need = deficit[s] - sum(comp[i][s] for i in bs if state.get(i) is True)
            open_ = [i for i in bs if i not in state]
            have = sum(comp[i][s] for i in open_)
            assert 0 <= need <= have, (s, need, have)
            for i in open_:
                if need == have or have - comp[i][s] < need:
                    state[i] = changed = True
                elif need == 0 or comp[i][s] > need:
                    state[i], changed = False, True
            if changed:
                break                                    # recompute with the new facts
    missing = sorted(i for i, v in state.items() if v)
    unknown = [i for i in range(len(batches)) if i not in state]
    groups = {}
    for i in unknown:
        assert len(comp[i]) == 1, f"batch {i} is undetermined and mixes sources"
        groups.setdefault(next(iter(comp[i])), []).append(i)
    need = {s: deficit[s] - sum(comp[i][s] for i in missing) for s in groups}
    print(f"{dataset}: {len(batches)} batches, {prev['batches_done']} saved. File counts fix {len(missing)} missing batches: {missing}", flush=True)
    for s, bs in groups.items():
        print(f"  {need[s]} files ({need[s] // BATCH} batches) missing somewhere in {s}, batches {bs[0]}..{bs[-1]}: scanning all {len(bs)}", flush=True)
        assert need[s] % BATCH == 0
    # The saved counts of a source also hold its files in batches already known to be done (a batch on the edge of
    # the source mixes two sources). Those files are scanned too, or the saved counts cannot be reproduced.
    edge = {s: [i for i in by_src[s] if state.get(i) is False] for s in groups}
    to_scan = [f for i in sorted(missing + unknown) for f in batches[i]]
    to_scan += [f for s, bs in sorted(edge.items()) for i in bs for f in batches[i] if source(f) == s]
    parts = scan_parts(dataset, to_scan, workers, out[:-5] + ".fill.parts.json")

    def batch_part(i, only=None):
        """What scan_jsonl would have returned for batch i: files in order, kept texts capped per batch and source."""
        t = {}
        for f in batches[i]:
            if only and source(f) != only:
                continue
            merge(t, {source(f): copy.deepcopy(parts[f])})
        for o in t.values():
            o["keep"] = {n: o["keep"][n][:50 if n == "request" else 5] for n in PATTERNS}
        return t

    for s, bs in sorted(groups.items()):
        missing += left_out(s, {i: batch_part(i, s)[s] for i in bs + edge[s]}, need[s] // BATCH, saved.get(s), among=bs)
    missing.sort()
    lost = [f for i in missing for f in batches[i]]
    assert len(missing) == prev["batches"] - prev["batches_done"] and len(lost) == len(set(lost)) == sum(deficit.values())
    sources = copy.deepcopy(saved)
    for i in missing:
        merge(sources, batch_part(i))
    assert {s: o["files"] for s, o in sources.items()} == {s: sum(comp[i][s] for i in bs) for s, bs in by_src.items()}
    n = sum(o["files"] for o in sources.values())
    assert n == len(files)
    print(f"missing batches: {missing}", flush=True)
    print(f"files: {sum(o['files'] for o in saved.values())} saved + {len(lost)} filled = {n} of {len(files)}; no file in both", flush=True)
    backup(out)
    save(out, {**prev, "batches_done": len(batches), "sources": sources,
               "filled": {"where": "local CPU", "batches": missing, "files": lost}})
    print(f"wrote {out}")
    print(f"DONE {n}/{len(files)}", flush=True)


if __name__ == "__main__":
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if sys.argv[1] == "pretrain":
        pretrain(w, int(sys.argv[3]) if len(sys.argv) > 3 else 12)
    else:
        long(w)

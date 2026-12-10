"""Phrase search on local CPUs (no Modal): same patterns and counting as phrase_search.py.

Files are taken in phrase_search's shuffled order (seed 0), so whatever has finished is a uniform
random sample of the set. Output has the same shape as phrase_search's, with files_done and
done_files (the names of the files counted).

Usage: .venv/bin/python local_scan.py DATASET OUT [workers] [sample_every] [--no-store]

Resume: if OUT exists the run loads its counts, skips the files named in its done_files and scans
the rest. OUT is rewritten every 20 files (temp file, then rename), so a death loses at most the
files in flight. A file that fails to download or decompress is not counted and is tried again on
the next run. The last line is "DONE <files_done>/<files_total>" when every file has been counted.
--no-store leaves Postgres alone.
"""
import json, os, random, subprocess, sys, time, gzip, io
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from itertools import islice

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phrase_search import PATTERNS, PREFILTER, scan_text, new_acc, merge  # one copy of the matching rules

TMP = "/tmp/olmo-scan"   # downloaded data lives here, apart from the code


def source(f):
    return f.split("/")[1] if f.count("/") > 1 else f


def one(args):
    """Scan one file. Returns (file, {source: counts}); on failure the counts are empty and carry "errors"."""
    dataset, f = args
    from huggingface_hub import hf_hub_download
    src = source(f)
    blank = lambda: {"files": 0, "docs": 0, "bytes": 0, "acc": new_acc(), "keep": {n: [] for n in PATTERNS}}
    o = blank()
    tmp = os.path.join(TMP, dataset.split("/")[-1])   # one folder per dataset: two scans can run side by side
    for attempt in range(6):
        try:
            p = hf_hub_download(dataset, f, repo_type="dataset", local_dir=tmp)
            break
        except Exception as e:
            if attempt == 5:
                o["errors"] = [f"{f}: {e!r}"[:300]]
                return f, {src: o}
            time.sleep(2 ** attempt * 5)
    try:
        with open(p, "rb") as raw:
            magic = raw.read(4)
        if magic == b"\x28\xb5\x2f\xfd":
            proc = subprocess.Popen(["zstd", "-dc", p], stdout=subprocess.PIPE)
            stream = proc.stdout
        else:
            proc, stream = None, gzip.open(p, "rb")
        for line in io.BufferedReader(stream, 1 << 20):
            o["docs"] += 1
            o["bytes"] += len(line)
            if not any(k in line for k in PREFILTER):
                continue
            try:
                text = json.loads(line).get("text", "")
            except Exception:
                continue
            scan_text(text, o["acc"], o["keep"])
        if proc and proc.wait():
            raise RuntimeError(f"zstd exit {proc.returncode}")   # a cut-off file must not count as scanned
    except Exception as e:
        o = blank()
        o["errors"] = [f"{f}: {e!r}"[:300]]
        return f, {src: o}
    finally:
        if os.path.exists(p):
            os.remove(p)
    o["files"] = 1
    return f, {src: o}


def plan(dataset, every):
    """The files of the set, every `every`th, in the seeded shuffled order."""
    from huggingface_hub import HfApi
    files = sorted(f for f in HfApi().list_repo_files(dataset, repo_type="dataset")
                   if f.startswith("data/") and f.endswith((".jsonl.zst", ".jsonl.gz", ".jsonl")))[::every]   # skips broken uploads like ".zst3683979884"
    random.Random(0).shuffle(files)
    return files


def scan(dataset, files, workers):
    """Yield (file, {source: counts}) as files finish, in any order. A worker that dies raises here (a Pool would hang)."""
    todo = iter(files)
    with ProcessPoolExecutor(workers) as ex:
        pending = {ex.submit(one, (dataset, f)) for f in islice(todo, workers * 2)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                yield fut.result()
                for f in islice(todo, 1):
                    pending.add(ex.submit(one, (dataset, f)))


def save(path, obj):
    """Write the whole file beside its place, then rename: a reader never sees half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load(out, dataset, every, files):
    """Counts and done file names of an earlier run of the same plan; fails if they do not add up."""
    prev = json.load(open(out))
    for k, v in (("dataset", dataset), ("sample_every", every), ("files_total", len(files))):
        if prev.get(k) != v:
            sys.exit(f"{out}: {k} is {prev.get(k)!r}, this run has {v!r}; not the same plan, not resuming")
    if "done_files" not in prev:
        sys.exit(f"{out} has no done_files: it does not say which files it counted (phrase_recover.py pretrain works that out)")
    done, total = prev["done_files"], prev["sources"]
    counted = {}
    for f in done:
        counted[source(f)] = counted.get(source(f), 0) + 1
    assert len(done) == len(set(done)) == prev["files_done"], "done_files has repeats or does not match files_done"
    assert set(done) <= set(files), "done_files names files outside the plan"
    assert counted == {s: o["files"] for s, o in total.items() if o["files"]}, "per-source file counts do not match done_files"
    return total, done


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dataset, out = args[0], args[1]
    workers = int(args[2]) if len(args) > 2 else 8
    every = int(args[3]) if len(args) > 3 else 8
    files = plan(dataset, every)
    print(f"{dataset}: {len(files)} files (every {every}th, shuffled), {workers} workers", flush=True)
    total, done = load(out, dataset, every, files) if os.path.exists(out) else ({}, [])
    seen = set(done)
    todo = [f for f in files if f not in seen]
    assert len(done) + len(todo) == len(files)
    print(f"resume: {len(done)} done + {len(todo)} to scan = {len(files)} total", flush=True)
    n, failed, t0 = 0, 0, time.time()
    for f, r in scan(dataset, todo, workers):
        merge(total, r)
        n += 1
        if any(o.get("errors") for o in r.values()):
            failed += 1
        else:
            assert f not in seen, f"{f} counted twice"
            seen.add(f)
            done.append(f)
        if n % 20 == 0 or n == len(todo):
            save(out, {"dataset": dataset, "files_total": len(files), "sample_every": every, "files_done": len(done),
                       "where": "local CPU", "sources": total, "done_files": done})
            gb = sum(s["bytes"] for s in total.values()) / 1e9
            m = sum(s["acc"]["request"]["n"] for s in total.values())
            dt = time.time() - t0
            print(f"{len(done)}/{len(files)} files  {gb:.1f} GB text  request matches {m}  {dt:.0f}s  "
                  f"{n / dt * 60:.1f} files/min  failed {failed}", flush=True)
    if len(done) != len(files):
        sys.exit(f"INCOMPLETE {len(done)}/{len(files)}: {failed} files failed, run again to retry them")
    if "--no-store" not in sys.argv:
        from db.store import Store
        Store().corpus(json.load(open(out)), "local")      # replaces the dataset's earlier rows
        print("stored in Postgres")
    print(f"DONE {len(done)}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()

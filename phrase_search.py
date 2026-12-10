"""Step 2 (#8): search Olmo 3 7B's training data for pick-a-number phrasings.

CPU only, on Modal. One call per batch of files; each file is downloaded, scanned, deleted.
Web-text mixes (jsonl.zst, field "text"): count phrasings per source folder and record the
number (1..10) that follows each match. Post-training sets (parquet, chat turns): find user
turns that ask for a number in 1..10 and record the number the assistant answer picks.

Run:
  .venv/bin/modal run phrase_search.py::schema
  .venv/bin/modal run phrase_search.py --dataset allenai/dolma3_dolmino_mix-100B-1025 --out results/phrase/mid.json
"""
import json, os, re, time
import modal

app = modal.App("softmax-phrase-search")
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("huggingface_hub[hf_xet]", "zstandard", "pyarrow")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
         .add_local_file("parse.py", "/root/parse.py"))

NUMW = r"\b(?:1|one)"
TENW = r"(?:10|ten)\b(?!\.\d)"
RANGE = rf"(?:between\s+{NUMW}\s+(?:and|&)\s+{TENW}|from\s+{NUMW}\s+(?:to|through|-|–)\s+{TENW}|{NUMW}\s*(?:-|–|to)\s*{TENW}\b|in\s+the\s+range\s+(?:of\s+)?{NUMW}\s*(?:-|–|to)\s*{TENW})"
PATTERNS = {
    # a request to pick: verb ... number ... range 1..10, within one sentence
    "request": re.compile(rf"\b(?:pick|choose|think\s+of|guess|name|select|give\s+me|tell\s+me|say|generate|draw|come\s+up\s+with)\b[^.?!\n]{{0,40}}?\b(?:number|integer|digit|num)\b[^.?!\n]{{0,25}}?{RANGE}", re.I),
    # any "number between 1 and 10" without the verb
    "number_range": re.compile(rf"\b(?:number|integer|digit)s?\b[^.?!\n]{{0,25}}?{RANGE}", re.I),
    # "random number" anywhere (any range)
    "random_number": re.compile(r"\brandom(?:ly)?\s+(?:chosen\s+|selected\s+|picked\s+)?(?:number|integer|digit)\b", re.I),
}
# cheap byte prefilter: a document can only match if one of these appears
PREFILTER = [b"10", b"ten", b"TEN", b"Ten", b"andom"]
FOLLOW = 200  # chars after a match searched for the number that follows


def follow_num(text, end, lo=1, hi=10):
    from parse import pick
    return pick(text[end:end + FOLLOW], lo=lo, hi=hi)


def scan_text(text, acc, keep):
    for name, pat in PATTERNS.items():
        for m in pat.finditer(text):
            a = acc[name]
            a["n"] += 1
            k = str(follow_num(text, m.end()) if name != "random_number" else follow_num(text, m.end(), 1, 10))
            a["follow"][k] = a["follow"].get(k, 0) + 1
            if len(keep[name]) < (50 if name == "request" else 5):
                keep[name].append(text[max(0, m.start() - 150): m.end() + FOLLOW])


def new_acc():
    return {n: {"n": 0, "follow": {}} for n in PATTERNS}


@app.function(image=image, cpu=2, memory=4096, timeout=3600, max_containers=100, retries=2)
def scan_jsonl(dataset: str, files: list[str]) -> dict:
    """Web-text files: per source folder, docs, bytes, matches and following numbers."""
    import zstandard, gzip, io
    from huggingface_hub import hf_hub_download
    out = {}
    for f in files:
        src = f.split("/")[1] if f.count("/") > 1 else f
        o = out.setdefault(src, {"files": 0, "docs": 0, "bytes": 0, "acc": new_acc(), "keep": {n: [] for n in PATTERNS}})
        for attempt in range(6):
            try:
                p = hf_hub_download(dataset, f, repo_type="dataset", local_dir="/tmp/d")
                break
            except Exception as e:  # rate limit or transient error: back off and retry
                if attempt == 5:
                    o.setdefault("errors", []).append(f"{f}: {e!r}"[:300])
                    p = None
                else:
                    time.sleep(2 ** attempt * 5)
        if p is None:
            continue
        raw = open(p, "rb")
        magic = raw.read(4)
        raw.seek(0)                   # some ".gz" files in the 6T mix are zstd: decide by magic bytes, not name
        stream = (zstandard.ZstdDecompressor().stream_reader(raw) if magic == b"\x28\xb5\x2f\xfd" else gzip.GzipFile(fileobj=raw))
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
        raw.close()
        os.remove(p)
        o["files"] += 1
    return out


def chat_turns(row):
    """Yield (user_text, assistant_text) pairs from any of the chat layouts used in Dolci."""
    for col in ("messages", "chosen", "rejected", "conversations"):
        msgs = row.get(col)
        if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
            for u, a in zip(msgs, msgs[1:]):
                if (u.get("role") or u.get("from")) in ("user", "human") and (a.get("role") or a.get("from")) in ("assistant", "gpt"):
                    yield col, u.get("content") or u.get("value") or "", a.get("content") or a.get("value") or ""
    if isinstance(row.get("prompt"), str):
        yield "prompt", row["prompt"], row.get("ground_truth") or row.get("solution") or ""


@app.function(image=image, cpu=2, memory=8192, timeout=3600, max_containers=50, retries=2)
def scan_parquet(dataset: str, files: list[str]) -> dict:
    """Chat sets: user turns that ask for a number in 1..10, and the number the reply picks."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from parse import pick
    o = {"rows": 0, "acc": new_acc(), "keep": {n: [] for n in PATTERNS}, "asks": {}, "examples": [], "requests": []}
    for f in files:
        p = hf_hub_download(dataset, f, repo_type="dataset", local_dir="/tmp/d")
        pf = pq.ParquetFile(p)
        for b in pf.iter_batches(batch_size=2000):
            for row in b.to_pylist():
                o["rows"] += 1
                for col, u, a in chat_turns(row):
                    if not isinstance(u, str):
                        continue
                    scan_text(u, o["acc"], o["keep"])
                    if PATTERNS["request"].search(u) or PATTERNS["number_range"].search(u):
                        ans = pick(a if isinstance(a, str) else str(a), last="</think>" in str(a))
                        d = o["asks"].setdefault(col, {})
                        d[str(ans)] = d.get(str(ans), 0) + 1
                        if PATTERNS["request"].search(u):   # every direct request is kept whole
                            o["requests"].append({"col": col, "user": u[:3000], "answer": str(a)[-3000:], "pick": ans,
                                                  "source": row.get("source_dataset") or row.get("dataset_source") or row.get("dataset")})
                        if len(o["examples"]) < 200:
                            o["examples"].append({"col": col, "user": u[:600], "answer": str(a)[-600:], "pick": ans})
        os.remove(p)
    return o


@app.function(image=image, cpu=1, timeout=900)
def schema(datasets: list[str]) -> list:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    res = []
    for ds in datasets:
        f = sorted(x for x in HfApi().list_repo_files(ds, repo_type="dataset") if x.endswith(".parquet"))[0]
        pf = pq.ParquetFile(hf_hub_download(ds, f, repo_type="dataset", local_dir="/tmp/s"))
        row = pf.read_row_group(0).slice(0, 1).to_pylist()[0]
        res.append({"dataset": ds, "rows_first_file": pf.metadata.num_rows, "cols": pf.schema_arrow.names,
                    "sample": {k: str(v)[:300] for k, v in row.items()}})
    return res


def merge(total, part):
    for src, o in part.items():
        t = total.setdefault(src, {"files": 0, "docs": 0, "bytes": 0, "acc": new_acc(), "keep": {n: [] for n in PATTERNS}})
        for k in ("files", "docs", "bytes"):
            t[k] += o[k]
        for n in PATTERNS:
            t["acc"][n]["n"] += o["acc"][n]["n"]
            for k, v in o["acc"][n]["follow"].items():
                t["acc"][n]["follow"][k] = t["acc"][n]["follow"].get(k, 0) + v
            t["keep"][n] = (t["keep"][n] + o["keep"][n])[:200 if n == "request" else 20]
        if o.get("errors"):
            t.setdefault("errors", []).extend(o["errors"])


@app.local_entrypoint()
def main(dataset: str, out: str, batch: int = 40, limit: int = 0, sample_every: int = 1, shuffle: bool = False):
    from huggingface_hub import HfApi
    files = sorted(f for f in HfApi().list_repo_files(dataset, repo_type="dataset")
                   if f.startswith("data/") and (".jsonl" in f or f.endswith(".parquet")))
    files = files[::sample_every]
    if shuffle:   # random order: whatever has finished at any moment is a uniform sample of the set
        import random
        random.Random(0).shuffle(files)
    if limit:
        files = files[:limit]
    parquet = files and files[0].endswith(".parquet")
    print(f"{dataset}: {len(files)} files ({'parquet' if parquet else 'jsonl'}), every {sample_every}th")
    batches = [files[i:i + batch] for i in range(0, len(files), batch)]
    t0 = time.time()
    if parquet:
        res = {"dataset": dataset, "files": len(files), "parts": []}
        for r in scan_parquet.map([dataset] * len(batches), batches, return_exceptions=True):
            res["parts"].append(r if not isinstance(r, Exception) else {"error": repr(r)})
        json.dump(res, open(out, "w"))
    else:
        total, done, errs = {}, 0, []
        for r in scan_jsonl.map([dataset] * len(batches), batches, return_exceptions=True, order_outputs=False):
            done += 1
            if isinstance(r, Exception):
                errs.append(repr(r)[:300])
            else:
                merge(total, r)
            if done % 25 == 0 or done == len(batches):
                json.dump({"dataset": dataset, "files_total": len(files), "sample_every": sample_every,
                           "batches_done": done, "batches": len(batches), "batch_errors": errs, "sources": total},
                          open(out, "w"))
                n = sum(s["acc"]["request"]["n"] for s in total.values())
                gb = sum(s["bytes"] for s in total.values()) / 1e9
                print(f"{done}/{len(batches)} batches  {gb:.1f} GB text  request matches {n}  {time.time()-t0:.0f}s", flush=True)
    print("wrote", out)
    import sys
    sys.path.insert(0, ".")
    from db.store import Store
    st = Store()
    st.modal_app(app.app_id, app.name)
    st.corpus(json.load(open(out)), "modal", app.app_id)   # replaces the dataset's earlier rows
    print("stored in Postgres")

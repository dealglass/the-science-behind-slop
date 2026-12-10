"""Tokens per source dataset in the Dolci post-training sets (local CPU, no Modal).

The paper gives each set's mix in prompts. This counts it in tokens: every row's characters are counted, and one row
in EVERY is tokenized with the Olmo tokenizer; tokens = sampled tokens x EVERY. Text counted: all message contents
(SFT), prompt + chosen + rejected (DPO), prompt (RL).

Usage: .venv/bin/python mix_tokens.py OUT.json DATASET [DATASET ...]
"""
import json, os, sys
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

from protocol import TEMPLATE_FROM

EVERY = 100
TMP = "/tmp/claude-1000/s/920663078495/scratchpad/tok"


def texts(row):
    out = []
    for col in ("messages", "chosen", "rejected", "conversations"):
        v = row.get(col)
        if isinstance(v, list):
            out += [str(m.get("content") or m.get("value") or "") for m in v if isinstance(m, dict)]
    if isinstance(row.get("prompt"), str):
        out.append(row["prompt"])
    return out


def main(out, datasets):
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    res = json.load(open(out)) if os.path.exists(out) else {}
    for ds in datasets:
        if ds in res:
            continue
        files = sorted(f for f in HfApi().list_repo_files(ds, repo_type="dataset") if f.endswith(".parquet"))
        acc, n = {}, 0
        for f in files:
            p = hf_hub_download(ds, f, repo_type="dataset", local_dir=TMP)
            for b in pq.ParquetFile(p).iter_batches(batch_size=2000):
                for row in b.to_pylist():
                    src = str(row.get("source_dataset") or row.get("dataset_source") or row.get("dataset") or row.get("source") or "?")
                    t = texts(row)
                    a = acc.setdefault(src, {"rows": 0, "chars": 0, "sampled_rows": 0, "sampled_chars": 0, "sampled_tokens": 0})
                    c = sum(map(len, t))
                    a["rows"] += 1; a["chars"] += c
                    if n % EVERY == 0:
                        a["sampled_rows"] += 1; a["sampled_chars"] += c
                        a["sampled_tokens"] += sum(len(x) for x in tok(t, add_special_tokens=False)["input_ids"]) if t else 0
                    n += 1
            os.remove(p)
            print(ds, f, n, "rows", flush=True)
        res[ds] = {"files": len(files), "rows": n, "every": EVERY, "sources": acc}
        json.dump(res, open(out, "w"))
    print("DONE", {d: r["rows"] for d, r in res.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])

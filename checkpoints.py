"""Checkpoint lists from Hugging Face's own revision list, never from hand-typed step numbers.

For each repo: every published revision, its weight-file hash (identical hashes are one model), its
config's model type, and whether manifest.json already reads it. Prints published against read per
stage, and writes the unread revisions of the chosen stages as a manifest for internals.py / reader.py.

Usage: .venv/bin/python checkpoints.py OUT.json STAGE [STAGE ...]     stages: long, think-sft
"""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://huggingface.co"
# stage -> (repo, branch pattern, name prefix, manifest fields)
STAGES = {
    "long": ("allenai/Olmo-3-1025-7B", r"stage3-step(\d+)$", "long", {"stage": "3 long context"}),
    "think-sft": ("allenai/Olmo-3-7B-Think-SFT", r"step_?(\d+)$", "think-sft", {"stage": "4 SFT", "think": True}),
}


def get(url):
    return json.load(urllib.request.urlopen(url, timeout=60))


def revision(repo, rev):
    files = get(f"{API}/api/models/{repo}/tree/{rev}")
    cfg = json.load(urllib.request.urlopen(f"{API}/{repo}/resolve/{rev}/config.json", timeout=60))
    return {"rev": rev, "hash": "".join(sorted(f["lfs"]["oid"] for f in files if f["path"].endswith(".safetensors"))),
            "model_type": cfg.get("model_type")}


def stage(key):
    repo, pat, prefix, fields = STAGES[key]
    names = [b["name"] for b in get(f"{API}/api/models/{repo}/refs")["branches"]]
    steps = sorted((int(re.match(pat, n).group(1)), n) for n in names if re.match(pat, n))
    with ThreadPoolExecutor(8) as ex:
        revs = list(ex.map(lambda r: revision(repo, r), ["main"] + [n for _, n in steps]))
    read = {(m["repo"], m.get("rev", "main")) for m in json.load(open("manifest.json"))}
    read_hash = {r["hash"] for r in revs if (repo, r["rev"]) in read}
    out, seen = [], set(read_hash)
    for (step, _), r in zip(steps, revs[1:]):
        if r["hash"] in seen:          # same weights as a revision already read, or as an earlier step
            continue
        seen.add(r["hash"])
        out.append({"name": f"{prefix}-{step}", "repo": repo, "rev": r["rev"], "step": step, **fields,
                    **({"retrofit": True} if r["model_type"] != "olmo3" else {})})
    print(f"{key:10s} {repo}: published {len(steps)} steps + main, distinct weights {len({r['hash'] for r in revs})}, "
          f"already read {len(read_hash)}, to read {len(out)}, config types {sorted({str(r['model_type']) for r in revs})}")
    return out


if __name__ == "__main__":
    specs = [s for k in sys.argv[2:] for s in stage(k)]
    json.dump(specs, open(sys.argv[1], "w"), indent=1)
    print(len(specs), "checkpoints ->", sys.argv[1])

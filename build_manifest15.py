"""Step 1.5 and Step 2 variants: the Step 1 checkpoints, asked other prompts. Writes manifests/<tag>-{brief,long}.json."""
import json, os

from protocol import prompt_range
base = json.load(open("manifest.json"))                      # 36 checkpoints, training order
brief = [m for m in base if not m.get("think") and not m["name"].startswith("rlzero")]
long_ = [m for m in base if m.get("think") or m.get("reason")]   # Think and RL-Zero: long answers

TAGS = ["B", "B2", "C", "R1-5", "R1-20", "R1-100", "R0-9"]   # Step 1.5 prompts, then the Step 2 ranges (A = Step 1)
os.makedirs("manifests", exist_ok=True)
for tag in TAGS:
    p, lo, hi = prompt_range(tag)
    extra = {"prompt": p, "answers": [str(i) for i in range(lo, hi + 1)], "n": 100, "n_default": 100, "variant": tag, "max_tokens": 512}
    json.dump([{**m, **extra} for m in brief], open(f"manifests/{tag}-brief.json", "w"), indent=1)
    json.dump([{**m, **extra} for m in long_], open(f"manifests/{tag}-long.json", "w"), indent=1)
    print(tag, len(brief), "brief,", len(long_), "long")

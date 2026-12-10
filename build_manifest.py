"""Write manifest.json: the Olmo 3 7B checkpoints read in Step 1, in training order."""
import json

B = "allenai/Olmo-3-1025-7B"
m = []
for s in [0, 1000, 5000, 20000, 100000, 300000, 700000, 1000000, 1413814]:
    m.append({"name": f"pre-{s}", "repo": B, "rev": f"stage1-step{s}", "stage": "1 pretraining", "step": s})
for s in [5000, 15000, 30000, 47684]:
    m.append({"name": f"mid-{s}", "repo": B, "rev": f"stage2-step{s}", "stage": "2 mid-training", "step": s})
m.append({"name": "long-11921", "repo": B, "rev": "stage3-step11921", "stage": "3 long context", "step": 11921})
m.append({"name": "base-main", "repo": B, "rev": "main", "stage": "3 long context", "step": -1})

I = "allenai/Olmo-3-7B-Instruct"
m.append({"name": "instruct-sft", "repo": I + "-SFT", "stage": "4 SFT"})
m.append({"name": "instruct-dpo", "repo": I + "-DPO", "stage": "5 DPO"})
for s in ["050", "100", "150", "200", "250", "300", "350", "400"]:
    m.append({"name": f"instruct-rl-{s}", "repo": I, "rev": f"step_{s}", "stage": "6 RL", "step": int(s)})
m.append({"name": "instruct-final", "repo": I, "stage": "6 RL", "step": 10**6})

T = "allenai/Olmo-3-7B-Think"
for name, repo, stage in [("think-sft", T + "-SFT", "4 SFT"), ("think-dpo", T + "-DPO", "5 DPO"), ("think-final", T, "6 RL")]:
    m.append({"name": name, "repo": repo, "stage": stage, "think": True, "chat_own": True, "n": 100, "n_default": 100})

Z = "allenai/Olmo-3-7B-RL-Zero-"
ZR = {"chat_own": True, "reason": True, "n": 100, "n_default": 100}   # reason: answers follow reasoning, 3,500-token cap
for k in ["Math", "Code", "IF", "General"]:
    m.append({"name": f"rlzero-{k.lower()}", "repo": Z + k, "stage": "RL-Zero", **ZR})
for s in ["100", "500"]:
    m.append({"name": f"rlzero-mix-{s}", "repo": Z + "Mix", "rev": f"step_{s}", "stage": "RL-Zero", "step": int(s),
              "chat_own": True, "retrofit": True, **ZR})
m.append({"name": "rlzero-mix", "repo": Z + "Mix", "stage": "RL-Zero", "chat_own": True, "retrofit": True, **ZR})

json.dump(m, open("manifest.json", "w"), indent=1)
print(len(m), "checkpoints")

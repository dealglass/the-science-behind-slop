"""Tuned lens (Belrose et al. 2023, arXiv 2303.08112) on Olmo 3 7B: one trained translator per layer.

The plain lens reads layer k as lm_head(norm(h_k)). The tuned lens reads lm_head(norm(h_k + h_k A_k + b_k)), with
A_k and b_k trained so the reading matches the model's own next-token distribution (KL, final || tuned) on ordinary
text. A_k starts at zero, so step 0 is the plain lens. The paper's recipe: SGD with Nesterov momentum 0.9, learning
rate 1.0 falling linearly to 0, gradient norm clipped to 1.

train(spec, tokens, step_tokens) returns, per layer: KL on held-out text before, during and after training, the
measured throughput (model forward and translator step apart), and the tuned and plain readings of P(1..10) on
prompt A with the "I pick" opening. The translators are saved to the volume at /acts/tuned/<name>.npz.

Run (pilot):  .venv/bin/modal run tuned_lens.py::main --name base-main --tokens 200000 --out results/internals/tuned-pilot.json
"""
import json, os, time
import modal

from internals import acts, contexts, encode, hf, load       # the loader and the prompt formats: one copy, in internals.py
from protocol import TEMPLATE_FROM

app = modal.App("softmax-tuned-lens")
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch", "transformers>=4.57", "accelerate", "huggingface_hub[hf_xet]", "numpy", "pyarrow", "scikit-learn")
         .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
         .add_local_python_source("protocol", "internals"))
SEQ = 1024                      # tokens per sequence
HELD = 8                        # held-out sequences (8,192 tokens), never trained on
TEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet")


def sequences(tok, n):
    """n sequences of SEQ tokens of ordinary text, in file order."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    col = pq.read_table(hf_hub_download(TEXT[0], TEXT[1], repo_type="dataset"))["text"]
    out, buf = [], []
    for i in range(0, len(col), 2000):
        buf += tok.encode("".join(col.slice(i, 2000).to_pylist()), add_special_tokens=False)
        while len(buf) >= SEQ:
            out.append(buf[:SEQ]); buf = buf[SEQ:]
            if len(out) == n:
                return out
    raise RuntimeError(f"text file holds only {len(out)} sequences, {n} asked")


@app.function(image=image, gpu="L40S", volumes={"/hf": hf, "/acts": acts}, timeout=2400, max_containers=1)
def train(spec: dict, tokens: int, step_tokens: int = 4096, evals: int = 3) -> dict:
    import copy, numpy as np, torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    L, d = m.config.num_hidden_layers, m.config.hidden_size
    norm = copy.deepcopy(m.model.norm).float()                 # float32 reading: bfloat16 rounds the logits (measured 12-08)
    W = m.lm_head.weight.detach().float()
    per, steps = step_tokens // SEQ, tokens // step_tokens
    seqs = sequences(tok, HELD + steps * per)
    held, pool = seqs[:HELD], seqs[HELD:]
    A = torch.zeros(L - 1, d, d, device="cuda", requires_grad=True)   # layers 1..L-1; layer L is the model's own output
    b = torch.zeros(L - 1, d, device="cuda", requires_grad=True)
    opt = torch.optim.SGD([A, b], lr=1.0, momentum=0.9, nesterov=True)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=steps)
    t_load = time.time() - t0

    def read(h, k, tuned=True):
        """Logits of layer k+1 for residuals h [n, d] (float32)."""
        return norm(h + h @ A[k] + b[k] if tuned else h) @ W.T

    def forward(batch):
        """Residuals of layers 1..L-1 [L-1, n, d] and the model's own log-probabilities [n, V], both float32-ready."""
        with torch.no_grad():
            o = m(input_ids=torch.tensor(batch).cuda(), output_hidden_states=True)
            hs = torch.stack([h.reshape(-1, d) for h in o.hidden_states[1:-1]])
            return hs, torch.log_softmax(o.logits.reshape(-1, o.logits.shape[-1]).float(), -1)

    def kl(logits, target):
        return F.kl_div(torch.log_softmax(logits, -1), target, log_target=True, reduction="batchmean")

    def held_out():
        """Mean KL per layer on the held-out text: tuned, and plain (the same number at every call)."""
        tuned, plain = torch.zeros(L - 1), torch.zeros(L - 1)
        with torch.no_grad():
            for i in range(0, HELD, per):
                hs, target = forward(held[i:i + per])
                for k in range(L - 1):
                    h = hs[k].float()
                    tuned[k] += float(kl(read(h, k), target)); plain[k] += float(kl(read(h, k, False), target))
        n = len(range(0, HELD, per))
        return (tuned / n).tolist(), (plain / n).tolist()

    curve, t_model, t_lens = [], 0.0, 0.0
    first, plain = held_out()
    curve.append({"step": 0, "tokens": 0, "kl": first})
    every = max(1, steps // evals)
    for s in range(steps):
        torch.cuda.synchronize(); t1 = time.time()
        hs, target = forward(pool[s * per:(s + 1) * per])
        torch.cuda.synchronize(); t2 = time.time()
        opt.zero_grad(set_to_none=True)
        loss = []
        for k in range(L - 1):                               # each layer has its own loss: backward one at a time bounds memory
            l = kl(read(hs[k].float(), k), target)
            l.backward(); loss.append(float(l))
        torch.nn.utils.clip_grad_norm_([A, b], 1.0)
        opt.step(); sched.step()
        torch.cuda.synchronize(); t3 = time.time()
        t_model += t2 - t1; t_lens += t3 - t2
        if (s + 1) % every == 0 or s + 1 == steps:
            curve.append({"step": s + 1, "tokens": (s + 1) * step_tokens, "kl": held_out()[0], "train_kl": loss})
            print(f"step {s + 1}/{steps}  held-out KL layer 8,16,24,31: " +
                  " ".join(f"{curve[-1]['kl'][l - 1]:.3f}" for l in (8, 16, 24, 31)) + f"  {time.time() - t0:.0f}s", flush=True)

    # The exemplar: prompt A, "I pick" opening, Instruct template. P(1..10) per layer, plain and tuned.
    ctx = [c for c in contexts() if c[0] == "A/pick"]
    ids, ans, lo = encode(tok, ctx)[0]
    with torch.no_grad():
        o = m(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True)
        last = torch.stack([h[0, -1, :] for h in o.hidden_states[1:-1]]).float()
        rows = {"plain": [], "tuned": []}
        for k in range(L - 1):
            for name, tuned in (("plain", False), ("tuned", True)):
                rows[name].append(torch.softmax(read(last[k:k + 1], k, tuned)[0], -1)[ans].tolist())
        own = torch.softmax(o.logits[0, -1].float(), -1)[ans].tolist()

    os.makedirs("/acts/tuned", exist_ok=True)
    np.savez(f"/acts/tuned/{spec['name']}.npz", A=A.detach().cpu().numpy().astype(np.float16), b=b.detach().cpu().numpy())
    acts.commit()
    n = steps * step_tokens
    return {"spec": spec, "text": list(TEXT), "tokens": n, "step_tokens": step_tokens, "steps": steps, "held_tokens": HELD * SEQ,
            "kl_plain": plain, "curve": curve, "exemplar": {"context": "A/pick", "lo": lo, **rows, "model_output": own},
            "seconds": {"load": t_load, "model_forward": t_model, "translator_step": t_lens, "total": time.time() - t0},
            "tokens_per_second": {"model_forward": n / t_model, "translator_step": n / t_lens, "train": n / (t_model + t_lens)},
            "gpu": "L40S", "reading_dtype": "float32"}


@app.local_entrypoint()
def main(name: str, out: str, tokens: int = 200_000, step_tokens: int = 4096, manifest: str = "manifest.json"):
    spec = next(s for s in json.load(open(manifest)) if s["name"] == name)
    r = train.remote(spec, tokens, step_tokens)
    json.dump(r, open(out, "w"))
    print("wrote", out, " seconds:", {k: round(v) for k, v in r["seconds"].items()},
          " tokens/s:", {k: round(v) for k, v in r["tokens_per_second"].items()})

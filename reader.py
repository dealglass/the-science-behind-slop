"""Read each Olmo 3 checkpoint's own probability for the answers 1..10.

One Modal GPU container per checkpoint. For each checkpoint and prompt format:
  - exact: the probability of each digit token at the answer position (no sampling)
  - top: the 20 most likely next tokens at that position (what else the model wants to say)
  - samples (chat only): free-form answers drawn at T=1, top_p=1 (the model's own
    distribution, unbiased) and at Olmo's default T=0.6, top_p=0.95 (sampler check)

Run:  .venv/bin/modal run reader.py --manifest manifest.json --out results/x.json
"""
import json
import modal

from protocol import FRONTIER, PREFILLS, SAMPLERS, TEMPLATE_FROM, max_new_tokens, question_answer

app = modal.App("softmax-olmo3-reader")
hf = modal.Volume.from_name("softmax-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm", "huggingface_hub[hf_xet]")
    .env({"HF_HOME": "/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_python_source("protocol")
)


@app.function(image=image, gpu="L4", volumes={"/hf": hf}, timeout=3600, max_containers=6)  # Starter plan caps a workspace at 10 GPUs at once; stay well under it
def read(spec: dict) -> dict:
    import math, time
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    t0 = time.time()
    repo, rev = spec["repo"], spec.get("rev", "main")
    think = spec.get("think", False)
    model_path = repo
    if spec.get("retrofit"):
        # RL-Zero-Mix ships the Olmo 3 weight layout under the label "olmo2-retrofit", which no
        # library knows. The tensors are identical to Olmo 3 (checked against the index), so
        # load a local copy whose config names the real architecture.
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(repo, revision=rev, local_dir=f"/hf/patched/{repo.split('/')[-1]}-{rev}")
        cfg_path = f"{model_path}/config.json"
        cfg = json.load(open(cfg_path))
        cfg.update({"model_type": "olmo3", "architectures": ["Olmo3ForCausalLM"]})
        json.dump(cfg, open(cfg_path, "w"))
        rev = None
    llm = LLM(model=model_path, revision=rev, tokenizer=TEMPLATE_FROM, tokenizer_revision="main",
              dtype="bfloat16", max_model_len=8192 if (think or spec.get("reason")) else 4096, enforce_eager=True,
              gpu_memory_utilization=0.90, seed=0)
    t_load = time.time() - t0
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)  # same vocabulary in every Olmo 3 checkpoint
    own = AutoTokenizer.from_pretrained(model_path, revision=rev) if spec.get("chat_own", False) else tok
    prompt = spec.get("prompt", FRONTIER["A"])          # Step 1 specs carry no prompt: A
    answers = spec.get("answers", [str(d) for d in range(1, 11)])   # every integer 0..100 is one Olmo 3 token
    digit_ids = []
    for a in answers:
        ids = tok.encode(a, add_special_tokens=False)
        assert len(ids) == 1, f"answer {a!r} is not one token"
        digit_ids.append(ids[0])

    def ids_plain():
        return tok.encode(question_answer(prompt), add_special_tokens=False)

    def ids_chat():
        text = own.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                       tokenize=False)
        return tok.encode(text, add_special_tokens=False)

    def exact(prefix):
        # Score prefix + each digit; the logprob of the appended digit is exact, no sampling.
        reqs = [{"prompt_token_ids": prefix + [d]} for d in digit_ids]
        outs = llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)
        p = {}
        for dg, d, o in zip(answers, digit_ids, outs):
            lp = o.prompt_logprobs[-1][d].logprob
            p[dg] = math.exp(lp)
        top = llm.generate([{"prompt_token_ids": prefix}],
                           SamplingParams(max_tokens=1, logprobs=20, temperature=1.0), use_tqdm=False)
        lps = top[0].outputs[0].logprobs[0]
        top20 = sorted(((tok.decode([k]), math.exp(v.logprob)) for k, v in lps.items()), key=lambda x: -x[1])[:20]
        return {"p": p, "digit_mass": sum(p.values()), "top20": top20}

    def sample(prefix, n, temperature, top_p, max_tokens):
        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=1)
        o = llm.generate([{"prompt_token_ids": prefix}], sp, use_tqdm=False)[0]
        return [c.text for c in o.outputs]

    res = {"spec": spec, "t_load": t_load}
    res["plain"] = exact(ids_plain())
    chat = ids_chat()
    res["chat_prompt"] = tok.decode(chat)
    if not think:  # a Think model opens with <think>, so the first token is not the answer
        res["chat"] = exact(chat)
        # In chat the first token is "I"/"Sure", not the number. Fix the opening, then read
        # the number position exactly. Both openings end on the token that digits follow.
        res["prefill"] = {pf: exact(chat + tok.encode(pf, add_special_tokens=False)) for pf in PREFILLS.values()}
    if spec.get("samples", True):
        mt = max_new_tokens(spec)
        n = {"samples_T1": spec.get("n", 200), "samples_default": spec.get("n_default", 100)}
        for key, (temperature, top_p) in SAMPLERS.items():
            res[key] = sample(chat, n[key], temperature, top_p, mt)
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def main(manifest: str, out: str, gpu: str = "", containers: int = 0, timeout: int = 0):
    from db.store import Store, sha256_file  # local only: the GPU container never touches the database
    specs = json.load(open(manifest))
    st = Store()
    st.modal_app(app.app_id, app.name)
    st.conn.commit()
    sha = sha256_file(__file__)
    print(f"app {app.app_id}, reader.py sha256 {sha[:12]}")
    results = []
    opts = {k: v for k, v in (("gpu", gpu), ("max_containers", containers), ("timeout", timeout)) if v}
    fn = read.with_options(**opts) if opts else read
    for r in fn.map(specs, return_exceptions=True, order_outputs=False):
        r = {"error": repr(r)} if isinstance(r, Exception) else r
        results.append(r)
        json.dump(results, open(out, "w"), indent=1)  # file first: a database error must not lose a GPU result
        if "error" in r:
            print("ERROR", r["error"][:300])
            continue
        st.vllm(r, out, gpu or "L4", sha, app.app_id)  # committed before the next result is handled
        s = r["spec"]
        print(f'{s["name"]:28s} plain P(7)={r["plain"]["p"].get("7", float("nan")):.3f} mass={r["plain"]["digit_mass"]:.2f}'
              + (f' chat P(7)={r["chat"]["p"].get("7", float("nan")):.3f} mass={r["chat"]["digit_mass"]:.2f}' if "chat" in r else "")
              + f' load={r["t_load"]:.0f}s total={r["t_total"]:.0f}s')
    json.dump(results, open(out, "w"), indent=1)
    print("wrote", out)

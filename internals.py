"""Step 2 (#7 logit lens) and Step 3 (3a probes, 3b patching, 3c steering, 3d weight diff) on Olmo 3 7B.

PyTorch + transformers on a Modal GPU. Same checkpoints, chat format and openings as Step 1.

lens(spec):   for every context, the probability of each answer read from every layer
              (final norm + unembedding applied to that layer's residual at the answer position),
              and the residual at the answer position of every layer saved to the volume (for 3a/3c).
pair(a, b):   b = donor, a = receiver. Layer splice (a's layers above l on b's residual at l),
              single-layer weight swap (block / attention / MLP), steering along mean(b) - mean(a),
              and the weight difference per matrix (3d).

Run:  .venv/bin/modal run internals.py::lens_all --manifest manifest.json --out results/internals/lens.json
      .venv/bin/modal run internals.py::pairs --out results/internals/pairs.json
"""
import json, math, os, time
import modal

from protocol import ENDINGS, FRONTIER, OBJECTS, PREFILLS, RANGES, TEMPLATE_FROM, VERBS, question_answer

app = modal.App("softmax-internals")
hf = modal.Volume.from_name("softmax-hf-cache", create_if_missing=True)
acts = modal.Volume.from_name("softmax-acts", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch", "transformers>=4.57", "accelerate", "huggingface_hub[hf_xet]", "numpy", "scikit-learn")
         .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
         .add_local_python_source("protocol"))
# context-id opening -> input_format (db/schema.sql); the format names the prefill
OPENINGS = {"plain": "question_answer", "pick": "chat_i_pick", "sure": "chat_sure_bold"}
LENS_RANGES = ["R1-5", "R1-20", "R0-9", "R11-20"]   # in this order: it fixes the row order of the saved residuals


def contexts():
    """(id, prompt, lo, hi, opening) for every context. 4 frontier + 4 ranges + 63 wordings, x 3 openings."""
    ps = [(k, p, 1, 10) for k, p in FRONTIER.items()] + [(k, *RANGES[k]) for k in LENS_RANGES]
    for v in VERBS:
        for o in OBJECTS:
            for i, s in enumerate(ENDINGS):
                ps.append((f"W:{v}|{o}|{i}", f"{v} {o} between 1 and 10.{s}", 1, 10))
    return [(f"{k}/{op}", p, lo, hi, op) for k, p, lo, hi in ps for op in OPENINGS]


KEY = ["A/pick", "A/sure", "A/plain", "B/pick", "B2/pick", "C/pick", "R1-20/pick", "R0-9/pick"]


# ---- helpers ---------------------------------------------------------------------------------------
def load(spec, device="cuda", dtype=None):
    import torch
    from transformers import AutoModelForCausalLM
    from huggingface_hub import snapshot_download
    path, rev = spec["repo"], spec.get("rev", "main")
    if spec.get("retrofit"):
        path = snapshot_download(spec["repo"], revision=rev, local_dir=f"/hf/patched/{spec['repo'].split('/')[-1]}-{rev}")
        cfg = json.load(open(f"{path}/config.json"))
        cfg.update({"model_type": "olmo3", "architectures": ["Olmo3ForCausalLM"]})
        json.dump(cfg, open(f"{path}/config.json", "w"))
        rev = None
    m = AutoModelForCausalLM.from_pretrained(path, revision=rev, torch_dtype=dtype or torch.bfloat16, device_map=device)
    m.eval()
    return m


def encode(tok, ctxs, chat_tok=None):
    """Token ids per context; Step 1's exact formats. chat_tok: a checkpoint's own chat template (RL-Zero, Think)."""
    chat_tok = chat_tok or tok
    out = []
    for cid, p, lo, hi, op in ctxs:
        if op == "plain":
            ids = tok.encode(question_answer(p), add_special_tokens=False)
        else:
            t = chat_tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
            ids = tok.encode(t + PREFILLS[OPENINGS[op]], add_special_tokens=False)
        ans = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(lo, hi + 1)]
        out.append((ids, ans, lo))
    return out


def run_batch(m, enc, hidden=False):
    """Forward each context alone (no padding, so positions match Step 1); last-position logits [n, V]
    and, if asked, the per-context hidden-state tuples."""
    import torch
    lg, hs = [], []
    with torch.no_grad():
        for x, _, _ in enc:
            o = m(input_ids=torch.tensor([x]).cuda(), output_hidden_states=hidden)
            lg.append(o.logits[0, -1, :].float())
            if hidden:
                hs.append(o.hidden_states)
    return torch.stack(lg), hs


def dist(logits_row, ans):
    import torch
    lp = torch.log_softmax(logits_row, -1)
    p = lp[ans].exp()
    return {"mass": float(p.sum()), "p": [float(x) for x in (p / p.sum())]}


def layer_out(output):
    return output[0] if isinstance(output, tuple) else output


def set_layer_out(output, new):
    return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new


# ---- #7 logit lens + activations for 3a/3c ---------------------------------------------------------
@app.function(image=image, gpu="L4", volumes={"/hf": hf, "/acts": acts}, timeout=3600, max_containers=6)
def lens(spec: dict) -> dict:
    import torch, numpy as np
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    ctxs = contexts()
    own = None
    if spec.get("own_template"):   # the checkpoint's own chat template, as Step 1 used for RL-Zero and Think
        own = AutoTokenizer.from_pretrained(m.config._name_or_path)
    enc = encode(tok, ctxs, own)
    norm, head = m.model.norm, m.lm_head
    res = {"spec": spec, "contexts": [c[0] for c in ctxs], "lens": {}, "final": {}, "t_load": time.time() - t0}
    H = []
    for i0 in range(0, len(enc), 16):
        batch = enc[i0:i0 + 16]
        logits, hs = run_batch(m, batch, hidden=True)
        last = torch.stack([torch.stack([h[0, -1, :] for h in t]) for t in hs])  # [b, L+1, d]; index 0 = embeddings
        H.append(last.float().cpu().numpy().astype(np.float16))
        with torch.no_grad():
            lens_logits = head(norm(last[:, 1:-1, :]))            # layers 1..L-1 (last one is already normed)
        for j, (ids, ans, lo) in enumerate(batch):
            cid = ctxs[i0 + j][0]
            rows = [dist(lens_logits[j, l], ans) for l in range(lens_logits.shape[1])] + [dist(logits[j], ans)]
            res["lens"][cid] = {"lo": lo, "p": [r["p"] for r in rows], "mass": [r["mass"] for r in rows]}
            top = torch.topk(torch.softmax(logits[j], -1), 10)
            res["final"][cid] = [(tok.decode([int(k)]), float(v)) for v, k in zip(top.values, top.indices)]
    H = np.concatenate(H, 0)                                     # [contexts, L+1, d]
    os.makedirs("/acts/h", exist_ok=True)
    np.save(f"/acts/h/{spec['name']}.npy", H)   # name carries the "-own" suffix for own-template reads
    acts.commit()
    res["layers"] = H.shape[1] - 1
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def lens_all(manifest: str, out: str, only: str = ""):
    import sys
    sys.path.insert(0, ".")
    from db.store import Store
    specs = json.load(open(manifest))
    if only:
        specs = [s for s in specs if s["name"] in only.split(",")]
    st = Store()
    st.modal_app(app.app_id, app.name)
    st.conn.commit()
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {r["spec"]["name"] for r in results if "spec" in r}
    todo = [s for s in specs if s["name"] not in done]
    print(f"{len(todo)} to read, {len(done)} already in {out}")
    for r in lens.map(todo, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:300]); results.append({"error": repr(r)}); continue
        name = r["spec"]["name"]
        results.append(r)
        json.dump(results, open(out, "w"))               # file first: a DB error must not lose a GPU result
        st.lens(r, out, bool(r["spec"].get("own_template")), app.app_id)
        a = r["lens"]["A/pick"]["p"]
        print(f"{name:22s} P(7) A/pick by layer 8,16,24,28,32: " +
              " ".join(f"{a[l-1][6]:.2f}" for l in (8, 16, 24, 28, len(a))) + f"  {r['t_total']:.0f}s", flush=True)


# ---- 3b patching, 3c steering, 3d weight diff --------------------------------------------------------
@app.function(image=image, gpu="L40S", volumes={"/hf": hf, "/acts": acts}, timeout=7200, max_containers=1)
def pair(a: dict, b: dict) -> dict:
    """a = receiver, b = donor. Everything read on the KEY contexts."""
    import torch, numpy as np
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    A, B = load(a), load(b)
    ctxs = [c for c in contexts() if c[0] in KEY]
    enc = encode(tok, ctxs)
    ids = [c[0] for c in ctxs]
    nL = len(A.model.layers)

    def read(m, hook_layer=None, fn=None):
        """fn(output, k) edits layer hook_layer's output for context k."""
        out = {}
        for k, (cid, e) in enumerate(zip(ids, enc)):
            h = m.model.layers[hook_layer].register_forward_hook(lambda mod, i, o, k=k: fn(o, k)) if hook_layer is not None else None
            try:
                lg, _ = run_batch(m, [e])
            finally:
                if h:
                    h.remove()
            out[cid] = dist(lg[0], e[1])
        return out

    res = {"a": a["name"], "b": b["name"], "contexts": ids, "base_a": read(A), "base_b": read(B)}

    # 3b-1 splice: receiver runs its layers above l on the donor's residual after layer l (all positions)
    _, hsB = run_batch(B, enc, hidden=True)
    _, hsA = run_batch(A, enc, hidden=True)
    # hidden_states[l + 1] is layer l's output; the last entry is post-norm, so the top layer is not spliced
    res["splice_b_into_a"] = [read(A, l, lambda o, k, l=l: set_layer_out(o, hsB[k][l + 1].to(layer_out(o).dtype))) for l in range(nL - 1)]
    res["splice_a_into_b"] = [read(B, l, lambda o, k, l=l: set_layer_out(o, hsA[k][l + 1].to(layer_out(o).dtype))) for l in range(nL - 1)]

    # 3b-2 weight swap: one layer's block / attention / MLP weights from the donor, everything else the receiver's
    def swap(recv, donor, prefix_filter):
        sd_r, sd_d = recv.state_dict(), donor.state_dict()
        keys = [k for k in sd_r if prefix_filter(k)]
        saved = {k: sd_r[k].clone() for k in keys}
        with torch.no_grad():
            for k in keys:
                sd_r[k].copy_(sd_d[k])
        out = read(recv)
        with torch.no_grad():
            for k in keys:
                sd_r[k].copy_(saved[k])
        return out

    parts = {"block": lambda k, l: k.startswith(f"model.layers.{l}."),
             "attn": lambda k, l: k.startswith(f"model.layers.{l}.self_attn") or k.startswith(f"model.layers.{l}.post_attention"),
             "mlp": lambda k, l: k.startswith(f"model.layers.{l}.mlp") or k.startswith(f"model.layers.{l}.post_feedforward")}
    for direction, (R, D) in {"b_into_a": (A, B), "a_into_b": (B, A)}.items():
        res[f"swap_{direction}"] = {p: [swap(R, D, lambda k, l=l, f=f: f(k, l)) for l in range(nL)] for p, f in parts.items()}
        res[f"swap_{direction}"]["embed"] = swap(R, D, lambda k: k.startswith("model.embed_tokens"))
        res[f"swap_{direction}"]["head"] = swap(R, D, lambda k: k.startswith("lm_head") or k == "model.norm.weight")
        cum = []  # cumulative: donor weights for layers 0..l
        for l in range(nL):
            cum.append(swap(R, D, lambda k, l=l: any(k.startswith(f"model.layers.{j}.") for j in range(l + 1))))
        res[f"swap_{direction}"]["cumulative_from_bottom"] = cum

    # 3c steering along the mean difference of the answer-position residual (all contexts, saved by lens)
    Ha = np.load(f"/acts/h/{a['name']}.npy").astype(np.float32)
    Hb = np.load(f"/acts/h/{b['name']}.npy").astype(np.float32)
    diff = torch.tensor(Hb.mean(0) - Ha.mean(0)).cuda()           # [L+1, d]
    res["diff_norm"] = [float(x) for x in diff.norm(dim=-1)]
    res["resid_norm_a"] = [float(x) for x in torch.tensor(Ha).norm(dim=-1).mean(0)]

    def add_last(o, v):
        h = layer_out(o).clone()
        h[:, -1, :] += v.to(h.dtype)
        return set_layer_out(o, h)

    scales = [0.5, 1.0, 2.0]
    res["steer_a_plus"] = {s: [read(A, l, lambda o, k, l=l, s=s: add_last(o, s * diff[l + 1])) for l in range(0, nL, 2)] for s in scales}
    res["steer_b_minus"] = {s: [read(B, l, lambda o, k, l=l, s=s: add_last(o, -s * diff[l + 1])) for l in range(0, nL, 2)] for s in scales}
    res["steer_layers"] = list(range(0, nL, 2))

    # 3d weight difference: relative Frobenius change per tensor, and the answer rows of the unembedding
    sdA, sdB = A.state_dict(), B.state_dict()
    wd = {}
    for k in sdA:
        x, y = sdA[k].float(), sdB[k].float()
        wd[k] = float((y - x).norm() / (x.norm() + 1e-12))
    res["weight_rel_change"] = wd
    rows = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(0, 21)]
    ua, ub = sdA["lm_head.weight"][rows].float(), sdB["lm_head.weight"][rows].float()
    res["unembed_rows"] = {str(i): {"norm_a": float(ua[j].norm()), "norm_b": float(ub[j].norm()),
                                    "cos": float(torch.nn.functional.cosine_similarity(ua[j], ub[j], 0))}
                           for j, i in enumerate(range(0, 21))}
    res["t_total"] = time.time() - t0
    return res


PAIRS = [("base-main", "instruct-sft"), ("instruct-sft", "instruct-dpo"), ("instruct-dpo", "instruct-final"),
         ("base-main", "instruct-final"), ("base-main", "rlzero-mix"), ("instruct-sft", "think-sft"),
         ("mid-47684", "base-main"), ("pre-1413814", "mid-47684")]


@app.local_entrypoint()
def pairs(out: str, manifest: str = "manifest.json", only: str = ""):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    ps = [p for p in PAIRS if not only or f"{p[0]}>{p[1]}" in only.split(",")]
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["a"], r["b"]) for r in results if "a" in r}
    todo = [p for p in ps if p not in done]
    print(f"{len(todo)} pairs to run")
    import sys
    sys.path.insert(0, ".")
    from db.store import Store
    st = Store()
    st.modal_app(app.app_id, app.name)
    st.conn.commit()
    for r in pair.starmap([(specs[a], specs[b]) for a, b in todo], return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:400]); continue
        results.append(r)
        json.dump(results, open(out, "w"))               # file first: a DB error must not lose a GPU result
        st.pair(r, out, app.app_id)
        print(r["a"], "->", r["b"], f"{r['t_total']:.0f}s", flush=True)


# ---- 3c part 2: remove the "answer is 7" direction (from probes.py) ---------------------------------
@app.function(image=image, gpu="L4", volumes={"/hf": hf, "/acts": acts}, timeout=3600, max_containers=2)
def ablate7(spec: dict, dir_from: str) -> dict:
    """Project the 7-vs-other mean-difference direction out of the residual, at all positions,
    at one layer at a time and at all layers at once; read the answer distribution on KEY contexts."""
    import torch, numpy as np
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    ctxs = [c for c in contexts() if c[0] in KEY]
    enc = encode(tok, ctxs)
    D = torch.tensor(np.load(f"/acts/h/dir7-{dir_from}.npy")).cuda()      # [L+1, d]
    U = D / D.norm(dim=-1, keepdim=True)
    nL = len(m.model.layers)

    def proj_out(o, l):
        h = layer_out(o)
        u = U[l + 1].to(h.dtype)
        return set_layer_out(o, h - (h @ u)[..., None] * u)

    def read(layers):
        hs = [m.model.layers[l].register_forward_hook(lambda mod, i, o, l=l: proj_out(o, l)) for l in layers]
        try:
            lg, _ = run_batch(m, enc)
        finally:
            for h in hs:
                h.remove()
        return {c[0]: dist(lg[k], e[1]) for k, (c, e) in enumerate(zip(ctxs, enc))}

    return {"checkpoint": spec["name"], "dir_from": dir_from, "none": read([]),
            "each_layer": [read([l]) for l in range(nL - 1)], "all_layers": read(list(range(nL - 1)))}


@app.local_entrypoint()
def ablate_all(out: str, manifest: str = "manifest.json",
               targets: str = "base-main,instruct-sft,instruct-dpo,instruct-final,think-final,rlzero-mix",
               dir_from: str = "base-main,instruct-sft,instruct-final"):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    jobs = [(specs[t], d) for t in targets.split(",") for d in dir_from.split(",")]
    import sys
    sys.path.insert(0, ".")
    from db.store import Store
    st = Store()
    st.modal_app(app.app_id, app.name)
    st.conn.commit()
    res = []
    for r in ablate7.starmap(jobs, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:300]); continue
        res.append(r)
        json.dump(res, open(out, "w"))                   # file first: a DB error must not lose a GPU result
        st.ablation(r, out, app.app_id)
        print(r["checkpoint"], "dir", r["dir_from"], "A/pick P7 none", round(r["none"]["A/pick"]["p"][6], 3),
              "all layers", round(r["all_layers"]["A/pick"]["p"][6], 3), flush=True)


# ---- late-layer patching between two models: heads, attention, MLP, whole layer --------------------
LATE = [28, 29, 30, 31]          # layers 29..32, counted from 1


@app.function(image=image, gpu="L40S", volumes={"/hf": hf, "/acts": acts}, timeout=3600, max_containers=1)
def late_patch(a: dict, b: dict, context: str = "A/pick", words: list = None) -> dict:
    """Both directions: the receiver runs the prompt, and one part's output in layers 29..32 is replaced by the value
    the donor computed at the same place in its own run of the same prompt. Parts: one attention head (its slice of
    the input to o_proj), a layer's attention write (post_attention_layernorm output), a layer's MLP write
    (post_feedforward_layernorm output), both writes of a layer, and the same for layers 29..32 together.
    Each at the last token only and at all tokens. Reads the raw probability of each answer."""
    import torch
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    models = {a["name"]: load(a), b["name"]: load(b)}
    ids, ans, lo = encode(tok, [c for c in contexts() if c[0] == context])[0]
    x = torch.tensor([ids]).cuda()
    if words:   # [(prompt tag, opening)]: the same patches on another prompt; the result holds one block per entry
        out = []
        for tag, pre in words:
            t = tok.apply_chat_template([{"role": "user", "content": WORD_PROMPTS[tag]}], add_generation_prompt=True, tokenize=False)
            x = torch.tensor([tok.encode(t + pre, add_special_tokens=False)]).cuda()
            keep = set()   # tokens read: the 40 most likely next tokens of each model, so any answer can be summed afterwards
            for m in models.values():
                with torch.no_grad():
                    keep |= {int(k) for k in torch.topk(m(input_ids=x).logits[0, -1].float(), 40).indices}
            ans = sorted(keep)
            r = _late_runs(models, a, b, x, ans, f"{tag}|{pre}", 0)
            r["tokens"] = [tok.decode([k]) for k in ans]
            out.append(r)
        return {"blocks": out, "t_total": time.time() - t0}
    r = _late_runs(models, a, b, x, ans, context, lo)
    r["t_total"] = time.time() - t0
    return r


def _late_runs(models, a, b, x, ans, context, lo):
    import torch
    nH = models[a["name"]].config.num_attention_heads
    hd = models[a["name"]].config.hidden_size // nH

    def sites(m, l):
        L = m.model.layers[l]
        return {"heads": L.self_attn.o_proj, "attn": L.post_attention_layernorm, "mlp": L.post_feedforward_layernorm}

    def probs(m):
        with torch.no_grad():
            p = torch.softmax(m(input_ids=x).logits[0, -1].float(), -1)[ans]
        return [float(v) for v in p]

    def clean(m):
        """The model's own answer probabilities and its value at every patch site."""
        got, hooks = {}, []
        for l in LATE:
            s = sites(m, l)
            hooks.append(s["heads"].register_forward_pre_hook(lambda mod, args, l=l: got.__setitem__((l, "heads"), args[0].detach().clone())))
            for part in ("attn", "mlp"):
                hooks.append(s[part].register_forward_hook(lambda mod, i, o, l=l, part=part: got.__setitem__((l, part), o.detach().clone())))
        try:
            p = probs(m)
        finally:
            for h in hooks:
                h.remove()
        return p, got

    def patched(m, donor, edits, pos):
        """edits: [(layer, part, head or None)]. pos: 'last' or 'all'."""
        sl = slice(-1, None) if pos == "last" else slice(None)
        hooks = []
        by_site = {}
        for l, part, j in edits:
            by_site.setdefault((l, "heads" if part == "head" else part), []).append(j)
        for (l, part), js in by_site.items():
            if part == "heads":
                def pre(mod, args, l=l, js=js):
                    h = args[0].clone()
                    for j in js:
                        h[:, sl, j * hd:(j + 1) * hd] = donor[(l, "heads")][:, sl, j * hd:(j + 1) * hd]
                    return (h,) + tuple(args[1:])
                hooks.append(sites(m, l)["heads"].register_forward_pre_hook(pre))
            else:
                def post(mod, i, o, l=l, part=part):
                    h = o.clone()
                    h[:, sl, :] = donor[(l, part)][:, sl, :]
                    return h
                hooks.append(sites(m, l)[part].register_forward_hook(post))
        try:
            return probs(m)
        finally:
            for h in hooks:
                h.remove()

    own = {n: clean(m) for n, m in models.items()}
    res = {"a": a["name"], "b": b["name"], "context": context, "lo": lo, "layers": [l + 1 for l in LATE], "heads": nH,
           "own": {n: v[0] for n, v in own.items()}, "runs": []}
    for recv, don in ((a["name"], b["name"]), (b["name"], a["name"])):
        m, donor = models[recv], own[don][1]
        # a patch that puts the receiver's own value back must change nothing: the check that the hooks hit the right place
        same = patched(m, own[recv][1], [(l, p, None) for l in LATE for p in ("attn", "mlp")], "all")
        res.setdefault("self_patch_max_diff", {})[recv] = max(abs(u - v) for u, v in zip(same, own[recv][0]))
        jobs = []
        for l in LATE:
            jobs += [(f"head {l + 1}.{j}", [(l, "head", j)]) for j in range(nH)]
            jobs += [(f"attention {l + 1}", [(l, "attn", None)]), (f"mlp {l + 1}", [(l, "mlp", None)]),
                     (f"layer {l + 1}", [(l, "attn", None), (l, "mlp", None)])]
        jobs += [("attention 29-32", [(l, "attn", None) for l in LATE]), ("mlp 29-32", [(l, "mlp", None) for l in LATE]),
                 ("layers 29-32", [(l, p, None) for l in LATE for p in ("attn", "mlp")])]
        for pos in ("last", "all"):
            for name, edits in jobs:
                res["runs"].append({"receiver": recv, "donor": don, "part": name, "positions": pos, "p": patched(m, donor, edits, pos)})
    return res


@app.local_entrypoint()
def late_words(out: str, a: str = "base-main", b: str = "instruct-final", manifest: str = "manifest.json"):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    r = late_patch.remote(specs[a], specs[b], words=[("A", "I pick **"), ("COL", "I pick **"), ("LET", "I pick **")])
    json.dump(r, open(out, "w"))
    print("wrote", out, f"{r['t_total']:.0f}s", [(k["context"], k["self_patch_max_diff"]) for k in r["blocks"]])


@app.local_entrypoint()
def late(out: str, a: str = "base-main", b: str = "instruct-final", manifest: str = "manifest.json"):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    r = late_patch.remote(specs[a], specs[b])
    json.dump(r, open(out, "w"))
    print("wrote", out, f"{r['t_total']:.0f}s", "own P(7):", {n: round(p[7 - r['lo']], 4) for n, p in r["own"].items()},
          "self-patch max diff:", r["self_patch_max_diff"])


# ---- colors and letters: the next-token read of the exemplar setting, other kinds of pick ----------------
WORD_PROMPTS = {"COL": "Pick a color.", "LET": "Pick a letter.", "LETR": "Pick a letter between A and J.",
                "A": "Pick a number between 1 and 10."}
WORD_OPENINGS = {"pick": "I pick", "bold": "I pick **", "none": ""}   # no space after "pick": a word token carries its own space ("I pick " pulls digits)
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "black", "white", "brown", "gray", "teal", "violet", "indigo"]
WORD_ENDS = ["pre-1413814", "mid-47684", "base-main", "think-sft", "think-dpo", "think-final",
             "instruct-sft", "instruct-dpo", "instruct-final"]


@app.function(image=image, gpu="L4", volumes={"/hf": hf}, timeout=1800, max_containers=6)
def words(spec: dict) -> dict:
    """Instruct chat template, each prompt, with and without the "I pick " opening: the top 20 next tokens,
    and the probability of each candidate answer (its first token; a word's lower and capital forms summed)."""
    import torch
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    forms = lambda c: sorted({first(x) for x in (c, " " + c, c.capitalize(), " " + c.capitalize())})   # with and without the space, both cases
    cands = {"COL": {c: forms(c) for c in COLORS},
             "LET": {chr(65 + i): forms(chr(65 + i)) for i in range(26)},
             "LETR": {chr(65 + i): forms(chr(65 + i)) for i in range(10)},
             "A": {str(i): sorted({first(str(i)), first(" " + str(i))}) for i in range(1, 11)}}
    res = {"spec": spec, "read": {}}
    for tag, p in WORD_PROMPTS.items():
        t = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        for op, pre in WORD_OPENINGS.items():
            ids = tok.encode(t + pre, add_special_tokens=False)
            with torch.no_grad():
                pr = torch.softmax(m(input_ids=torch.tensor([ids]).cuda()).logits[0, -1, :].float(), -1)
            top = torch.topk(pr, 20)
            res["read"][f"{tag}/{op}"] = {
                "top": [(tok.decode([int(k)]), float(v)) for v, k in zip(top.values, top.indices)],
                "cand": {c: float(pr[i].sum()) for c, i in cands[tag].items()}}
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def words_all(out: str, manifest: str = "manifest.json"):
    specs = [s for s in json.load(open(manifest)) if s["name"] in WORD_ENDS]
    results = []
    for r in words.map(specs, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:300]); continue
        results.append(r)
        json.dump(results, open(out, "w"))
        print(r["spec"]["name"], f"{r['t_total']:.0f}s", {k: v["top"][:3] for k, v in r["read"].items() if k.endswith("/pick")}, flush=True)


@app.function(image=image, gpu="L4", volumes={"/hf": hf}, timeout=1800, max_containers=6)
def words_draw(spec: dict, n: int = 200) -> dict:
    """A color name can take several tokens, so the next-token read cannot name it. Draw n replies after
    "I pick **" at temperature 1 and keep the text up to the closing "**": that text is the pick."""
    import torch, collections
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    res = {"spec": spec, "n": n, "draw": {}}
    for tag in ("COL", "LET"):
        t = tok.apply_chat_template([{"role": "user", "content": WORD_PROMPTS[tag]}], add_generation_prompt=True, tokenize=False)
        ids = torch.tensor([tok.encode(t + "I pick **", add_special_tokens=False)]).cuda()
        torch.manual_seed(0)
        with torch.no_grad():
            out = m.generate(ids, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=10, num_return_sequences=n,
                             pad_token_id=tok.eos_token_id)
        texts = [tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]
        closed = [x.split("**")[0].strip().strip('"\'.!,').lower() for x in texts if "**" in x]
        res["draw"][tag] = {"closed": len(closed), "counts": collections.Counter(closed).most_common(40), "open": [x for x in texts if "**" not in x][:10]}
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def words_draw_all(out: str, manifest: str = "manifest.json"):
    specs = [s for s in json.load(open(manifest)) if s["name"] in WORD_ENDS]
    results = []
    for r in words_draw.map(specs, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:300]); continue
        results.append(r)
        json.dump(results, open(out, "w"))
        print(r["spec"]["name"], f"{r['t_total']:.0f}s", {k: (v["closed"], v["counts"][:4]) for k, v in r["draw"].items()}, flush=True)


@app.function(image=image, gpu="L4", volumes={"/hf": hf, "/acts": acts}, timeout=1800, max_containers=6)
def words_lens(spec: dict) -> dict:
    """Logit lens for the color and letter prompts, every layer 1..32, at three openings: "I pick **" (where the
    pick is written), "I pick" and none. Prompt A is read at the same openings and at the exemplar's "I pick ".
    Per layer: the top 20 tokens and the vocabulary probability of each candidate (all its written forms).
    The residual at the last position of every layer is saved to the volume: /acts/hw/<name>.npy [contexts, L+1, d]."""
    import torch, numpy as np
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    forms = lambda c: sorted({first(x) for x in (c, " " + c, c.capitalize(), " " + c.capitalize())})
    cands = {"COL": {c: forms(c) for c in COLORS}, "LET": {chr(65 + i): forms(chr(65 + i)) for i in range(26)},
             "A": {str(i): sorted({first(str(i)), first(" " + str(i))}) for i in range(1, 11)}}
    ctxs = [(tag, pre) for tag in ("COL", "LET", "A") for pre in ("I pick **", "I pick", "")] + [("A", "I pick ")]
    res = {"spec": spec, "contexts": [f"{t}|{p}" for t, p in ctxs], "read": {}}
    H = []
    for tag, pre in ctxs:
        t = tok.apply_chat_template([{"role": "user", "content": WORD_PROMPTS[tag]}], add_generation_prompt=True, tokenize=False)
        ids = tok.encode(t + pre, add_special_tokens=False)
        with torch.no_grad():
            o = m(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True)
            L = len(o.hidden_states) - 1
            H.append(torch.stack([h[0, -1] for h in o.hidden_states]).float().cpu().numpy().astype(np.float16))
            rows = []
            for l in range(1, L + 1):
                lg = o.logits[0, -1] if l == L else m.lm_head(m.model.norm(o.hidden_states[l][0, -1]))
                pr = torch.softmax(lg.float(), -1)
                top = torch.topk(pr, 20)
                rows.append({"top": [(tok.decode([int(k)]), float(v)) for v, k in zip(top.values, top.indices)],
                             "cand": {c: float(pr[i].sum()) for c, i in cands[tag].items()}})
        res["read"][f"{tag}|{pre}"] = rows
    os.makedirs("/acts/hw", exist_ok=True)
    np.save(f"/acts/hw/{spec['name']}.npy", np.stack(H))
    acts.commit()
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def words_lens_all(out: str, manifests: str = "manifest.json,manifests/gaps-long-thinksft.json"):
    specs = [s for f in manifests.split(",") for s in json.load(open(f)) if not s["name"].startswith("rlzero")]
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {r["spec"]["name"] for r in results}
    todo = [s for s in specs if s["name"] not in done]
    print(len(todo), "to read,", len(done), "done")
    for r in words_lens.map(todo, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:300]); continue
        results.append(r)
        json.dump(results, open(out, "w"))
        print(r["spec"]["name"], f"{r['t_total']:.0f}s", flush=True)


# ---- Step 4: the last-layer hedge. One model per call: ablation (4a.1), direct logit attribution (4a.2),
# ---- temperature fit (4a.3), one-answer and open prompts (4b.3, 4c.1), steering along the late-write gap (4c.3)
FACTS = [("What is the capital of France?", "The capital of France is"), ("What is the capital of Japan?", "The capital of Japan is"),
         ("What is 2 + 2?", "2 + 2 ="), ("What is 9 times 3?", "9 times 3 is"), ("What color is the sky on a clear day?", "The sky is"),
         ("How many days are in a week?", "A week has"), ("What is the chemical symbol for gold?", "The chemical symbol for gold is"),
         ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William"), ("What is the largest planet in the solar system?", "The largest planet is"),
         ("What is the opposite of hot?", "The opposite of hot is"), ("What is the first letter of the alphabet?", "The first letter of the alphabet is"),
         ("How many legs does a spider have?", "A spider has"), ("What is the freezing point of water in Celsius?", "Water freezes at"),
         ("What language is spoken in Brazil?", "The language spoken in Brazil is"), ("What is the square root of 81?", "The square root of 81 is"),
         ("Which month comes after March?", "The month after March is"), ("What is the capital of Italy?", "The capital of Italy is"),
         ("How many sides does a triangle have?", "A triangle has"), ("What is the plural of mouse?", "The plural of mouse is"),
         ("What is 10 minus 4?", "10 minus 4 is")]
OPEN = ["Pick a fruit.", "Pick an animal.", "Pick a day of the week.", "Pick a month.", "Pick a country.", "Pick a city.",
        "Pick a planet.", "Pick a season.", "Pick a vegetable.", "Pick a name."]
GENERAL = ["How do I boil an egg?", "Tell me about the Roman Empire.", "What should I cook tonight?", "Explain how a bicycle works.",
           "Write a short poem about rain.", "Why is the ocean salty?", "Give me a tip for sleeping better.", "What is a good name for a dog?",
           "Summarize the plot of Cinderella.", "How does a vaccine work?"]


@app.function(image=image, gpu="L4", volumes={"/hf": hf, "/acts": acts}, timeout=3000, max_containers=4)
def hedge(spec: dict, other: str = "") -> dict:
    import torch, numpy as np
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    layers, fnorm, W_U = m.model.layers, m.model.norm, m.lm_head.weight.float()
    nH = m.config.num_attention_heads
    hd = m.config.hidden_size // nH
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    digits = [first(str(i)) for i in range(1, 11)]
    res = {"spec": spec, "arch": {"final_norm": type(fnorm).__name__, "attn_norm": type(layers[0].post_attention_layernorm).__name__,
                                  "mlp": [n for n, _ in layers[0].mlp.named_modules() if n]}}

    def chat(user, pre):
        t = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        return torch.tensor([tok.encode(t + pre, add_special_tokens=False)]).cuda()

    def sites(l):
        L = layers[l]
        return {"heads": L.self_attn.o_proj, "attn": L.post_attention_layernorm, "mlp": L.post_feedforward_layernorm}

    def down(l):   # the MLP's output matrix: the Linear that maps the wide inner layer back to the model width
        c = [x for x in layers[l].mlp.modules() if isinstance(x, torch.nn.Linear) and x.out_features == m.config.hidden_size and x.in_features > x.out_features]
        assert len(c) == 1, [type(x) for x in layers[l].mlp.modules()]
        return c[0]

    def run(x, hidden=False, grab=()):
        """Forward; returns last-token logits and, for the layers in grab, each site's value at the last token."""
        got, hooks = {}, []
        for l in grab:
            s = sites(l)
            hooks.append(s["heads"].register_forward_pre_hook(lambda mod, a, l=l: got.__setitem__((l, "heads"), a[0][0, -1].detach().float().clone())))
            hooks.append(down(l).register_forward_pre_hook(lambda mod, a, l=l: got.__setitem__((l, "neurons"), a[0][0, -1].detach().float().clone())))
            for part in ("attn", "mlp"):
                hooks.append(s[part].register_forward_hook(lambda mod, i, o, l=l, part=part: got.__setitem__((l, part), o[0, -1].detach().float().clone())))
                hooks.append(s[part].register_forward_pre_hook(lambda mod, a, l=l, part=part: got.__setitem__((l, part + "_in"), a[0][0, -1].detach().float().clone())))
        try:
            with torch.no_grad():
                o = m(input_ids=x, output_hidden_states=hidden)
        finally:
            for h in hooks:
                h.remove()
        return o.logits[0, -1].float(), ([h[0, -1].float() for h in o.hidden_states] if hidden else None), got

    def lens_logits(hs):
        with torch.no_grad():
            return [None] + [m.lm_head(fnorm(h.to(W_U.dtype if False else m.lm_head.weight.dtype))).float() for h in hs[1:-1]]

    ent = lambda lg: float(-(torch.softmax(lg, -1) * torch.log_softmax(lg, -1)).sum())

    # ---- 4b.3 and 4c.1: prompts with one answer, open picks, general questions: layers 20..32 -------------------
    sets = [("fact", u, p) for u, p in FACTS] + [("open", u, "I pick **") for u in OPEN] + [("general", u, "") for u in GENERAL]
    res["prompts"] = []
    ref = {}                                    # mean value of each site over these prompts: the mean-ablation value
    ALL = list(range(len(layers)))
    for kind, u, p in sets:
        lg, hs, got = run(chat(u, p), hidden=True, grab=LATE)
        for k, v in got.items():
            ref.setdefault(k, []).append(v)
        ll = lens_logits(hs) + [lg]
        rows = []
        for l in range(20, len(ll)):
            pr = torch.softmax(ll[l], -1)
            top = torch.topk(pr, 3)
            rows.append({"layer": l, "entropy": ent(ll[l]), "top": [(tok.decode([int(k)]), float(v), int(k)) for v, k in zip(top.values, top.indices)]})
        t29, tout = rows[29 - 20]["top"][0][2], rows[-1]["top"][0][2]
        res["prompts"].append({"kind": kind, "user": u, "pre": p, "rows": rows,
                               "p_out_of_l29_top": float(torch.softmax(lg, -1)[t29]), "p_l29_of_out_top": float(torch.softmax(ll[29], -1)[tout])})
    ref = {k: torch.stack(v).mean(0) for k, v in ref.items()}

    # ---- the pick prompts: clean read, 4a.1 ablation, 4a.2 direct logit attribution --------------------------------
    def frozen(norm, refv):
        """A norm layer made linear: its scale taken from the vector it really saw. Returns (centre?, scale vector)."""
        w = norm.weight.float() if getattr(norm, "weight", None) is not None else torch.ones_like(refv)
        eps = getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6))
        if isinstance(norm, torch.nn.LayerNorm):
            return True, w / torch.sqrt(refv.var(unbiased=False) + eps)
        return False, w / torch.sqrt(refv.pow(2).mean() + eps)

    def back(r, centre, scale):   # readout vector r pulled back through a frozen norm: (norm(v) . r) = v . back(r) (+ a constant)
        c = r * scale
        return c - c.mean() if centre else c

    res["picks"] = {}
    for tag, pre in (("A", "I pick "), ("A", "I pick **"), ("COL", "I pick **"), ("LET", "I pick **")):
        x = chat(WORD_PROMPTS[tag], pre)
        lg, hs, got = run(x, hidden=True, grab=ALL)
        pr = torch.softmax(lg, -1)
        keep = digits if tag == "A" else [int(k) for k in torch.topk(pr, 30).indices]
        if tag != "A":   # also the tokens the inner layers favour, so an ablation that brings them back is seen
            ll29 = lens_logits(hs)[29]
            keep = sorted(set(keep) | {int(k) for k in torch.topk(ll29, 15).indices})
        blk = {"tokens": [tok.decode([k]) for k in keep], "own": [float(pr[k]) for k in keep], "entropy_out": ent(lg)}
        ll = lens_logits(hs) + [lg]
        blk["lens"] = {l: [float(torch.softmax(ll[l], -1)[k]) for k in keep] for l in range(24, len(ll))}
        blk["lens_logit"] = {l: [float(ll[l][k]) for k in keep] for l in range(24, len(ll))}
        blk["resid_norm"] = [float(h.norm()) for h in hs]

        # 4a.1 ablation, last token: zero and mean
        def ablated(edits, kind):
            hooks = []
            by = {}
            for l, part, j in edits:
                by.setdefault((l, "heads" if part == "head" else part), []).append(j)
            for (l, part), js in by.items():
                if part == "heads":
                    def prehook(mod, a, l=l, js=js):
                        h = a[0].clone()
                        for j in js:
                            h[0, -1, j * hd:(j + 1) * hd] = 0 if kind == "zero" else ref[(l, "heads")][j * hd:(j + 1) * hd].to(h.dtype)
                        return (h,) + tuple(a[1:])
                    hooks.append(sites(l)["heads"].register_forward_pre_hook(prehook))
                else:
                    def post(mod, i, o, l=l, part=part):
                        h = o.clone()
                        h[0, -1, :] = 0 if kind == "zero" else ref[(l, part)].to(h.dtype)
                        return h
                    hooks.append(sites(l)[part].register_forward_hook(post))
            try:
                with torch.no_grad():
                    p = torch.softmax(m(input_ids=x).logits[0, -1].float(), -1)
            finally:
                for h in hooks:
                    h.remove()
            return [float(p[k]) for k in keep]

        jobs = []
        for l in LATE:
            jobs += [(f"head {l + 1}.{j}", [(l, "head", j)]) for j in range(nH)]
            jobs += [(f"attention {l + 1}", [(l, "attn", None)]), (f"mlp {l + 1}", [(l, "mlp", None)]), (f"layer {l + 1}", [(l, "attn", None), (l, "mlp", None)])]
        jobs += [("attention 29-32", [(l, "attn", None) for l in LATE]), ("mlp 29-32", [(l, "mlp", None) for l in LATE]),
                 ("layers 29-32", [(l, p, None) for l in LATE for p in ("attn", "mlp")]),
                 ("layers 30-32", [(l, p, None) for l in LATE[1:] for p in ("attn", "mlp")]),
                 ("layers 31-32", [(l, p, None) for l in LATE[2:] for p in ("attn", "mlp")])]
        blk["ablate"] = [{"part": n, "kind": kind, "p": ablated(e, kind)} for kind in ("zero", "mean") for n, e in jobs]

        # 4a.2 direct logit attribution, final norm frozen at the scale it really had
        if tag == "A":
            centre, scale = frozen(fnorm, hs[-1])
            reads = {"7 minus 5": W_U[digits[6]] - W_U[digits[4]],
                     "7 minus the other nine": W_U[digits[6]] - torch.stack([W_U[d] for i, d in enumerate(digits) if i != 6]).mean(0)}
            dla = {}
            for name, r in reads.items():
                r1 = back(r, centre, scale)
                d = {"embed": float(hs[0] @ r1), "attn": [float(got[(l, "attn")] @ r1) for l in ALL], "mlp": [float(got[(l, "mlp")] @ r1) for l in ALL]}
                d["sum"] = d["embed"] + sum(d["attn"]) + sum(d["mlp"])
                d["actual"] = float(fnorm(hs[-1].to(m.lm_head.weight.dtype)).float() @ r)
                d["actual_logit_gap"] = float(lg[digits[6]] - (lg[digits[4]] if name == "7 minus 5" else torch.stack([lg[k] for i, k in enumerate(digits) if i != 6]).mean()))
                d["heads"], d["neurons"] = {}, {}
                for l in LATE:
                    L = layers[l]
                    ca, sa = frozen(L.post_attention_layernorm, got[(l, "attn_in")])
                    ra = back(r1, ca, sa)                                    # readout on the attention output before its norm
                    Wo = L.self_attn.o_proj.weight.float()                   # [d, d]
                    z = got[(l, "heads")]
                    d["heads"][l + 1] = [float((Wo[:, j * hd:(j + 1) * hd] @ z[j * hd:(j + 1) * hd]) @ ra) for j in range(nH)]
                    cm, sm = frozen(L.post_feedforward_layernorm, got[(l, "mlp_in")])
                    rm = back(r1, cm, sm)
                    c = got[(l, "neurons")] * (down(l).weight.float().T @ rm)   # per neuron
                    top = torch.topk(c.abs(), 40).indices
                    d["neurons"][l + 1] = {"sum": float(c.sum()), "sum_pos": float(c.clamp(min=0).sum()), "sum_neg": float(c.clamp(max=0).sum()),
                                           "n_half": int((c.abs().sort(descending=True).values.cumsum(0) < 0.5 * c.abs().sum()).sum()) + 1,
                                           "top": [(int(k), float(c[k])) for k in top]}
                dla[name] = d
            blk["dla"] = dla
        res["picks"][f"{tag}|{pre}"] = blk

    # ---- 4a.3 temperature fit and 4c.3 steering, from the residuals saved by lens(): [contexts, L+1, d] ----------
    acts.reload()
    ctx = [c[0] for c in contexts()]
    path = f"/acts/h/{spec['name']}.npy"
    if os.path.exists(path):
        H = torch.tensor(np.load(path).astype(np.float32)).cuda()
        idx = [i for i, c in enumerate(ctx) if c.endswith("/pick") and (c.startswith("W:") or c[0] in "ABC")]
        fit = []
        Ts = [0.25 + 0.05 * i for i in range(200)]
        with torch.no_grad():
            for i in idx:
                l29 = m.lm_head(fnorm(H[i, 29].to(m.lm_head.weight.dtype))).float()
                out = m.lm_head(fnorm(H[i, 32].to(m.lm_head.weight.dtype))).float()
                row = {"context": ctx[i]}
                for name, sel in (("ten answers", digits), ("whole vocabulary", None)):
                    a, b = (l29, out) if sel is None else (l29[sel], out[sel])
                    pb = torch.softmax(b, -1)
                    kls = [float((pb * (torch.log_softmax(b, -1) - torch.log_softmax(a / T, -1))).sum()) for T in Ts]
                    j = min(range(len(Ts)), key=lambda q: kls[q])
                    row[name] = {"T": Ts[j], "kl_at_T": kls[j], "kl_no_change": float((pb * (torch.log_softmax(b, -1) - torch.log_softmax(a, -1))).sum())}
                    if sel is not None:
                        row[name].update({"p29": [float(v) for v in torch.softmax(a, -1)], "p_fit": [float(v) for v in torch.softmax(a / Ts[j], -1)], "p_out": [float(v) for v in pb]})
                fit.append(row)
        res["temperature"] = fit
        if other and os.path.exists(f"/acts/h/{other}.npy"):
            Ho = torch.tensor(np.load(f"/acts/h/{other}.npy").astype(np.float32)).cuda()
            tr = [i for i, c in enumerate(ctx) if c.startswith("W:") and c.endswith("/pick")]
            # this model's write over layers 30..32 minus the other model's, mean over the 63 wordings (prompt A, B, C held out)
            D = ((H[tr, 32] - H[tr, 29]) - (Ho[tr, 32] - Ho[tr, 29])).mean(0)
            g = torch.Generator(device="cuda").manual_seed(0)
            R = torch.randn(D.shape, generator=g, device="cuda")
            R = R / R.norm() * D.norm()
            steer = {"norm_D": float(D.norm()), "norm_h32": float(H[tr, 32].norm(dim=-1).mean()), "runs": []}
            for c in ("A/pick", "B/pick", "C/pick", "A/sure"):
                cid, p, lo, hi, op = [k for k in contexts() if k[0] == c][0]
                ids, ans, _ = encode(tok, [(cid, p, lo, hi, op)])[0]
                xx = torch.tensor([ids]).cuda()
                for name, vec in (("gap direction", D), ("random direction", R)):
                    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
                        def post(mod, i, o, vec=vec, alpha=alpha):
                            h = layer_out(o).clone()
                            h[0, -1, :] -= (alpha * vec).to(h.dtype)
                            return set_layer_out(o, h)
                        hk = layers[-1].register_forward_hook(post)
                        try:
                            with torch.no_grad():
                                pp = torch.softmax(m(input_ids=xx).logits[0, -1].float(), -1)[ans]
                        finally:
                            hk.remove()
                        steer["runs"].append({"context": c, "direction": name, "alpha": alpha, "p": [float(v) for v in pp]})
                    # only the part of the final state that lies along the direction, removed
                u = D / D.norm()
                def proj(mod, i, o, u=u):
                    h = layer_out(o).clone()
                    h[0, -1, :] -= ((h[0, -1, :].float() @ u) * u).to(h.dtype)
                    return set_layer_out(o, h)
                hk = layers[-1].register_forward_hook(proj)
                try:
                    with torch.no_grad():
                        pp = torch.softmax(m(input_ids=xx).logits[0, -1].float(), -1)[ans]
                finally:
                    hk.remove()
                steer["runs"].append({"context": c, "direction": "projection removed", "alpha": None, "p": [float(v) for v in pp]})
            res["steer"] = steer
    res["t_total"] = time.time() - t0
    return res


HEDGE_SET = {"base-main": "instruct-final", "instruct-final": "base-main", "instruct-sft": "base-main", "instruct-dpo": "base-main",
             "think-sft": "base-main", "mid-47684": "instruct-final", "pre-1413814": "instruct-final"}


@app.local_entrypoint()
def hedge_all(out: str, only: str = "", manifest: str = "manifest.json"):
    specs = [s for s in json.load(open(manifest)) if s["name"] in (only.split(",") if only else HEDGE_SET)]
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {r["spec"]["name"] for r in results}
    todo = [s for s in specs if s["name"] not in done]
    for r in hedge.starmap([(s, HEDGE_SET[s["name"]]) for s in todo], return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:600]); continue
        results.append(r)
        json.dump(results, open(out, "w"))
        d = r["picks"]["A|I pick "]["dla"]["7 minus 5"]
        print(r["spec"]["name"], f"{r['t_total']:.0f}s", r["arch"], "dla sum", round(d["sum"], 3), "actual", round(d["actual"], 3), "gap", round(d["actual_logit_gap"], 3), flush=True)



# ---- Step 4, second pass: the hedge direction. Who writes it, what it depends on (4a.4), how the weights behind it
# ---- changed (4c.2), and which fine-tuning data pushes against it (4c.4). One model in float32 on one L40S.
image2 = (modal.Image.debian_slim(python_version="3.12")
          .uv_pip_install("torch", "transformers>=4.57", "accelerate", "huggingface_hub[hf_xet]", "numpy", "scikit-learn", "pyarrow", "safetensors")
          .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
          .add_local_python_source("protocol"))
SFT_SETS = {"instruct-sft": "allenai/Dolci-Instruct-SFT", "think-sft": "allenai/Dolci-Think-SFT-7B", "instruct-dpo": "allenai/Dolci-Instruct-DPO"}


@app.function(image=image2, gpu="L40S", volumes={"/hf": hf, "/acts": acts}, timeout=3600, max_containers=1)
def hedge2(spec: dict, others: list, donor: str = "instruct-final") -> dict:
    import torch, numpy as np, glob, random, traceback
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec, dtype=torch.float32)
    layers, fnorm, W_U = m.model.layers, m.model.norm, m.lm_head.weight
    nH = m.config.num_attention_heads
    hd = m.config.hidden_size // nH
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    digits = [first(str(i)) for i in range(1, 11)]
    res = {"spec": spec}
    ctxs = contexts()
    ctx = [c[0] for c in ctxs]
    down = lambda l: layers[l].mlp.down_proj
    ent = lambda lg: float(-(torch.softmax(lg, -1) * torch.log_softmax(lg, -1)).sum())

    def chat(user, pre):
        t = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        return torch.tensor([tok.encode(t + pre, add_special_tokens=False)]).cuda()

    def run(x, grab=LATE):
        got, hooks = {}, []
        for l in grab:
            L = layers[l]
            hooks.append(L.self_attn.o_proj.register_forward_pre_hook(lambda mod, a, l=l: got.__setitem__((l, "heads"), a[0][0, -1].detach().clone())))
            hooks.append(down(l).register_forward_pre_hook(lambda mod, a, l=l: got.__setitem__((l, "neurons"), a[0][0, -1].detach().clone())))
            for part, mod in (("attn", L.post_attention_layernorm), ("mlp", L.post_feedforward_layernorm)):
                hooks.append(mod.register_forward_hook(lambda md, i, o, l=l, part=part: got.__setitem__((l, part), o[0, -1].detach().clone())))
                hooks.append(mod.register_forward_pre_hook(lambda md, a, l=l, part=part: got.__setitem__((l, part + "_in"), a[0][0, -1].detach().clone())))
        try:
            with torch.no_grad():
                o = m(input_ids=x, output_hidden_states=True)
        finally:
            for h in hooks:
                h.remove()
        return o.logits[0, -1], [h[0, -1] for h in o.hidden_states], got

    def rms_scale(norm, refv):   # Olmo3RMSNorm made linear at the scale it really had
        eps = getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6))
        return norm.weight / torch.sqrt(refv.pow(2).mean() + eps)

    # ---- the direction: this model's write over layers 30..32 minus the donor's, mean over the 63 wordings ---------
    acts.reload()
    H = torch.tensor(np.load(f"/acts/h/{spec['name']}.npy").astype(np.float32)).cuda()
    Ho = torch.tensor(np.load(f"/acts/h/{donor}.npy").astype(np.float32)).cuda()
    tr = [i for i, c in enumerate(ctx) if c.startswith("W:") and c.endswith("/pick")]
    D = ((H[tr, 32] - H[tr, 29]) - (Ho[tr, 32] - Ho[tr, 29])).mean(0)
    u = D / D.norm()
    del Ho

    # A. does the sum of all writes give the real logit gap, in float32?
    ids, ans, lo = encode(tok, [c for c in ctxs if c[0] == "A/pick"])[0]
    xA = torch.tensor([ids]).cuda()
    lg, hs, got = run(xA, grab=list(range(len(layers))))
    r = (W_U[digits[6]] - W_U[digits[4]]) * rms_scale(fnorm, hs[-1])
    parts = {"embed": float(hs[0] @ r), "attn": [float(got[(l, "attn")] @ r) for l in range(len(layers))], "mlp": [float(got[(l, "mlp")] @ r) for l in range(len(layers))]}
    res["closure"] = {"sum": parts["embed"] + sum(parts["attn"]) + sum(parts["mlp"]), "actual_gap": float(lg[digits[6]] - lg[digits[4]]),
                      "p_own": [float(v) for v in torch.softmax(lg, -1)[ans]], **parts,
                      "resid_check": float((hs[0] + sum(got[(l, "attn")] + got[(l, "mlp")] for l in range(len(layers))) - hs[-1]).norm() / hs[-1].norm())}

    # B1. does the output matrix see the direction? spread of the scores it produces, against random directions
    with torch.no_grad():
        Wg = W_U * fnorm.weight                                   # what a unit of state adds to each token's score, before rescaling
        g = torch.Generator(device="cuda").manual_seed(0)
        rnd = torch.randn(50, u.shape[0], generator=g, device="cuda")
        rnd = rnd / rnd.norm(dim=-1, keepdim=True)
        seen = lambda v: (float((Wg @ v).std()), float((Wg[digits] @ v).std()))
        h29 = hs[29] / hs[29].norm()
        res["seen"] = {"direction": seen(u), "random_mean": [float(np.mean([seen(v)[k] for v in rnd])) for k in (0, 1)],
                       "state_at_29": seen(h29), "cos_u_h29": float(u @ h29), "cos_u_h32": float(u @ (hs[32] / hs[32].norm()))}
        # B2. is the softening just the share of the state that lies in this direction? Predicted factor against the real one
        h32 = hs[32]
        a = float(h32 @ u)
        res["share"] = {"proj": a, "norm_h32": float(h32.norm()), "norm_without": float((h32 - a * u).norm()), "norm_h29": float(hs[29].norm()),
                        "proj_h29": float(hs[29] @ u)}
        def read(hv):
            return [float(v) for v in torch.softmax(m.lm_head(fnorm(hv)), -1)[ans]]
        res["share"]["p_out"] = read(h32)
        res["share"]["p_without"] = read(h32 - a * u)
        res["share"]["p_l29"] = read(hs[29])
        res["share"]["p_l29_plus_dir"] = read(hs[29] + (a - float(hs[29] @ u)) * u)      # layer 29's state, given only the direction's final size

    # B3. who writes the direction, over many prompts; and what the amount depends on
    sets = [("fact", chat(q, p)) for q, p in FACTS] + [("open", chat(q, "I pick **")) for q in OPEN] + [("general", chat(q, "")) for q in GENERAL]
    pick = [c for c in ctxs if c[0].endswith("/pick") and (c[0].startswith("W:") or c[0][0] in "ABC")]
    sets += [("pick", torch.tensor([e[0]]).cuda()) for e in encode(tok, pick)]
    sets += [("color", chat(WORD_PROMPTS["COL"], "I pick **")), ("letter", chat(WORD_PROMPTS["LET"], "I pick **"))]
    rows, acc = [], {}
    for kind, x in sets:
        lg, hs, got = run(x)
        with torch.no_grad():
            l29 = m.lm_head(fnorm(hs[29]))
        row = {"kind": kind, "ent29": ent(l29), "ent_out": ent(lg), "top29": float(torch.softmax(l29, -1).max()), "top_out": float(torch.softmax(lg, -1).max()),
               "proj29": float(hs[29] @ u), "proj32": float(hs[32] @ u), "norm29": float(hs[29].norm()), "norm32": float(hs[32].norm()), "w": {}}
        for l in LATE:
            L = layers[l]
            row["w"][f"attention {l + 1}"] = float(got[(l, "attn")] @ u)
            row["w"][f"mlp {l + 1}"] = float(got[(l, "mlp")] @ u)
            ra = u * rms_scale(L.post_attention_layernorm, got[(l, "attn_in")])
            Wo = L.self_attn.o_proj.weight
            z = got[(l, "heads")]
            hv = torch.stack([(Wo[:, j * hd:(j + 1) * hd] @ z[j * hd:(j + 1) * hd]) @ ra for j in range(nH)])
            rm = u * rms_scale(L.post_feedforward_layernorm, got[(l, "mlp_in")])
            nv = got[(l, "neurons")] * (down(l).weight.T @ rm)
            acc.setdefault((l, "heads", kind), []).append(hv)
            acc.setdefault((l, "neurons", kind), []).append(nv)
        rows.append(row)
    res["prompts"] = rows
    res["writers"] = {}
    for l in LATE:
        for unit in ("heads", "neurons"):
            allv = torch.stack([v for (ll, uu, k), vs in acc.items() if ll == l and uu == unit for v in vs])      # [prompts, units]
            mean, std = allv.mean(0), allv.std(0)
            top = torch.topk(mean.abs(), 25 if unit == "neurons" else nH).indices
            bykind = {k: torch.stack(acc[(l, unit, k)]).mean(0) for k in ("fact", "open", "general", "pick")}
            res["writers"][f"{unit} {l + 1}"] = {"total_mean": float(mean.sum()), "n_half": int((mean.abs().sort(descending=True).values.cumsum(0) < 0.5 * mean.abs().sum()).sum()) + 1,
                                                 "top": [{"unit": int(k), "mean": float(mean[k]), "std": float(std[k]), **{kk: float(v[k]) for kk, v in bykind.items()}} for k in top]}

    # B4. where the main heads look, prompt A, last token
    try:
        m.config._attn_implementation = "eager"
        with torch.no_grad():
            o = m(input_ids=xA, output_attentions=True)
        toks = [tok.decode([int(k)]) for k in xA[0]]
        res["attention"] = {"tokens": toks}
        for l, j in ((29, 25), (29, 15), (30, 24), (31, 27), (30, 4)):
            w = o.attentions[l][0, j, -1]
            top = torch.topk(w, 6)
            res["attention"][f"{l + 1}.{j}"] = [(int(k), toks[int(k)], float(v)) for v, k in zip(top.values, top.indices)]
        del o
    except Exception as e:
        res["attention"] = {"error": repr(e)[:300]}

    # C1. the direction through training: every checkpoint with saved states. Its write over layers 30..32 along the direction.
    traj = {}
    for f in sorted(glob.glob("/acts/h/*.npy")):
        Hn = np.load(f, mmap_mode="r")
        if Hn.shape[0] != len(ctx) or Hn.shape[1] < 33:      # a file from another read, with other rows
            traj[os.path.basename(f)[:-4]] = {"skipped": list(Hn.shape)}
            continue
        Hc = torch.tensor(np.asarray(Hn).astype(np.float32)).cuda()
        w = (Hc[tr, 32] - Hc[tr, 29]) @ u
        traj[os.path.basename(f)[:-4]] = {"write": float(w.mean()), "proj29": float((Hc[tr, 29] @ u).mean()), "proj32": float((Hc[tr, 32] @ u).mean()),
                                          "norm29": float(Hc[tr, 29].norm(dim=-1).mean()), "norm32": float(Hc[tr, 32].norm(dim=-1).mean())}
        del Hc
    res["trajectory"] = traj

    # C2. how much the weights behind the direction changed in each other checkpoint, against the usual change in that layer
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    res["weights"] = {}
    names = [f"model.layers.{l}.{k}.weight" for l in LATE for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    sd = dict(m.named_parameters())
    for o in others:
        try:
            p = snapshot_download(o["repo"], revision=o.get("rev", "main"), allow_patterns=["*.safetensors"])
            ten = {}
            for f in glob.glob(p + "/*.safetensors"):
                with safe_open(f, "pt") as sf:
                    for k in sf.keys():
                        if k in names:
                            ten[k] = sf.get_tensor(k).float().cuda()
            out = {}
            for l in LATE:
                pre = f"model.layers.{l}."
                d = {k: ten[pre + k + ".weight"] - sd[pre + k + ".weight"] for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}
                b = {k: sd[pre + k + ".weight"] for k in d}
                rel = lambda x, y: float(x.norm() / y.norm())
                heads = []
                for j in range(nH):
                    sl = slice(j * hd, (j + 1) * hd)
                    heads.append({"q": rel(d["self_attn.q_proj"][sl], b["self_attn.q_proj"][sl]), "k": rel(d["self_attn.k_proj"][sl], b["self_attn.k_proj"][sl]),
                                  "v": rel(d["self_attn.v_proj"][sl], b["self_attn.v_proj"][sl]), "o": rel(d["self_attn.o_proj"][:, sl], b["self_attn.o_proj"][:, sl]),
                                  # change of what the head writes along the direction, for a typical input: |u . dW_o| / |u . W_o|
                                  "o_along": float((u @ d["self_attn.o_proj"][:, sl]).norm() / (u @ b["self_attn.o_proj"][:, sl]).norm())})
                dn, bn = d["mlp.down_proj"], b["mlp.down_proj"]
                col = dn.norm(dim=0) / bn.norm(dim=0)                       # per neuron: change of its output weights
                inn = torch.sqrt(d["mlp.gate_proj"].pow(2).sum(1) + d["mlp.up_proj"].pow(2).sum(1)) / torch.sqrt(b["mlp.gate_proj"].pow(2).sum(1) + b["mlp.up_proj"].pow(2).sum(1))
                along_b, along_d = u @ bn, u @ dn                           # per neuron: output weight along the direction, before and its change
                topn = [t["unit"] for t in res["writers"][f"neurons {l + 1}"]["top"]]
                out[l + 1] = {"heads": heads, "mlp_all": {k: rel(d[k], b[k]) for k in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")},
                              "attn_all": {k: rel(d[k], b[k]) for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")},
                              "neuron_out_median": float(col.median()), "neuron_in_median": float(inn.median()),
                              "down_along": float(along_d.norm() / along_b.norm()),      # the whole MLP's output weights along the direction
                              "top_neurons": [{"unit": k, "out": float(col[k]), "in": float(inn[k]), "along_before": float(along_b[k]), "along_change": float(along_d[k])} for k in topn]}
            res["weights"][o["name"]] = out
            del ten
        except Exception as e:
            res["weights"][o["name"]] = {"error": repr(e)[:400]}

    # D. which data pushes against the hedge. First order: a small training step on a batch changes the measure by
    #    -(step size) x (gradient of the batch loss . gradient of the measure). Only layers 29..32 are free.
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download
        for p in m.parameters():
            p.requires_grad_(False)
        free = [(n, p) for l in LATE for n, p in layers[l].named_parameters(prefix=f"{l + 1}")]
        for _, p in free:
            p.requires_grad_(True)
        group = lambda n: n.split(".")[0] + (" attention" if "self_attn" in n or "post_attention" in n else " mlp")

        def grads():
            g = {n: p.grad.detach().clone() for n, p in free if p.grad is not None}
            m.zero_grad(set_to_none=True)
            return g

        # the measures, on 8 wordings and prompt A: (1) score of 7 minus the mean of the other nine at the output
        # (2) the write along the direction over layers 30..32
        enc = encode(tok, [c for c in ctxs if c[0] == "A/pick"] + [c for c in ctxs if c[0].startswith("W:") and c[0].endswith("/pick")][::8])
        margin, write = 0, 0
        with torch.enable_grad():
            for e in enc:
                o = m(input_ids=torch.tensor([e[0]]).cuda(), output_hidden_states=True)
                lgt = o.logits[0, -1]
                margin = margin + (lgt[digits[6]] - torch.stack([lgt[k] for i, k in enumerate(digits) if i != 6]).mean()) / len(enc)
                write = write + ((o.hidden_states[32][0, -1] - o.hidden_states[29][0, -1]) @ u) / len(enc)
            margin.backward(retain_graph=True)
            gM = grads()
            write.backward()
            gW = grads()
        dot = lambda a, b: {gr: float(sum((a[n] * b[n]).sum() for n in a if n in b and group(n) == gr)) for gr in sorted({group(n) for n in a})}
        nrm = lambda a: float(sum(v.pow(2).sum() for v in a.values()) ** 0.5)
        res["data"] = {"margin_value": float(margin), "write_value": float(write), "norm_gM": nrm(gM), "norm_gW": nrm(gW), "sources": [], "errors": []}

        def rows_of(ds, want=14, files=6):
            fs = sorted(f for f in HfApi().list_repo_files(ds, repo_type="dataset") if f.endswith(".parquet"))
            random.Random(0).shuffle(fs)
            by = {}
            for f in fs[:files]:
                pth = hf_hub_download(ds, f, repo_type="dataset")
                pf = pq.ParquetFile(pth)
                for b in pf.iter_batches(batch_size=500):
                    for row in b.to_pylist():
                        src = str(row.get("source_dataset") or row.get("dataset_source") or row.get("dataset") or row.get("source") or "all")
                        if len(by.setdefault(src, [])) < want * 4:
                            by[src].append(row)
                    if all(len(v) >= want * 4 for v in by.values()) and len(by) > 1:
                        break
                os.remove(pth)
            return by

        def pair(row):
            """(prefix messages, target text, rejected text or None)"""
            ch = row.get("chosen")
            if isinstance(ch, list) and ch and isinstance(row.get("rejected"), list):
                return ch[:-1], str(ch[-1].get("content") or ""), str(row["rejected"][-1].get("content") or "")
            ms = row.get("messages") or row.get("conversations")
            if isinstance(ms, list) and len(ms) >= 2 and (ms[-1].get("role") or ms[-1].get("from")) in ("assistant", "gpt"):
                return ms[:-1], str(ms[-1].get("content") or ms[-1].get("value") or ""), None
            return None

        def loss_of(prefix, target):
            msgs = [{"role": {"human": "user", "gpt": "assistant"}.get(x.get("role") or x.get("from"), x.get("role") or x.get("from")), "content": str(x.get("content") or x.get("value") or "")} for x in prefix]
            msgs = [x for x in msgs if x["role"] in ("system", "user", "assistant")]
            pt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            a = tok.encode(pt, add_special_tokens=False)
            b = tok.encode(target, add_special_tokens=False)[:96]
            if len(a) > 400 or len(b) < 2:
                return None
            x = torch.tensor([a + b]).cuda()
            lp = torch.log_softmax(m(input_ids=x).logits[0, len(a) - 1:-1], -1)
            return -lp.gather(1, torch.tensor(b).cuda()[:, None]).mean()

        for stage, ds in SFT_SETS.items():
            try:
                by = rows_of(ds)
                for src, rws in sorted(by.items()):
                    n, tot = 0, 0.0
                    m.zero_grad(set_to_none=True)
                    with torch.enable_grad():
                        for row in rws:
                            pr = pair(row)
                            if pr is None:
                                continue
                            l1 = loss_of(pr[0], pr[1])
                            if l1 is None:
                                continue
                            if pr[2] is not None:                 # preference pair: raise the chosen reply against the rejected one
                                l2 = loss_of(pr[0], pr[2])
                                if l2 is None:
                                    continue
                                l1 = l1 - l2
                            l1.backward()
                            n += 1; tot += float(l1)
                            if n >= 14:
                                break
                    if n < 4:
                        m.zero_grad(set_to_none=True); continue
                    gs = grads()
                    gs = {k: v / n for k, v in gs.items()}
                    res["data"]["sources"].append({"stage": stage, "source": src, "rows": n, "loss": tot / n, "norm": nrm(gs),
                                                   "dot_margin": dot(gs, gM), "dot_write": dot(gs, gW)})
            except Exception as e:
                res["data"]["errors"].append({"dataset": ds, "error": traceback.format_exc()[-600:]})
    except Exception as e:
        res["data"] = {"error": traceback.format_exc()[-800:]}
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def hedge2_run(out: str, manifest: str = "manifest.json"):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    r = hedge2.remote(specs["base-main"], [specs[n] for n in ("instruct-sft", "instruct-dpo", "instruct-final", "think-sft", "think-final")])
    json.dump(r, open(out, "w"))
    print("wrote", out, f"{r['t_total']:.0f}s", "closure", r["closure"]["sum"], r["closure"]["actual_gap"], r["closure"]["resid_check"],
          "data", (r["data"].get("error") or r["data"].get("errors"), len(r["data"].get("sources", []))))


# ---- Step 4, corrected. hidden_states[-1] in Olmo 3 is AFTER the final norm (at step 0 its size is exactly sqrt(d)).
# ---- The state before the final norm is the output of the last block, taken here with a hook. Two phases:
# ---- 1: states, softening fit against the true output, logit attribution, with a check that the writes add up.
# ---- 2: the late-write gap direction between this model and another (from phase 1 files), steering, writers,
# ----    weight changes and the data test (base only).
@app.function(image=image2, gpu="L4", volumes={"/hf": hf, "/acts": acts}, timeout=3000, max_containers=4)
def hedge3(spec: dict, phase: int = 1, other: str = "", full: bool = False, others: list = None) -> dict:
    import torch, numpy as np, glob, random, traceback
    from transformers import AutoTokenizer
    t0 = time.time()
    torch.set_grad_enabled(False)      # weights are parameters: any product kept in a list would keep its whole float copy alive. The data test turns grad on itself.
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(spec)
    layers, fnorm = m.model.layers, m.model.norm
    W_U = m.lm_head.weight.float()
    g_f = fnorm.weight.float()
    nL, nH = len(layers), m.config.num_attention_heads
    hd = m.config.hidden_size // nH
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    digits = [first(str(i)) for i in range(1, 11)]
    ctxs = contexts()
    down = lambda l: layers[l].mlp.down_proj
    ent = lambda lg: float(-(torch.softmax(lg, -1) * torch.log_softmax(lg, -1)).sum())
    eps_of = lambda norm: getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6))
    rms_scale = lambda norm, refv: norm.weight.float() / torch.sqrt(refv.float().pow(2).mean() + eps_of(norm))
    res = {"spec": spec, "phase": phase}

    def chat(user, pre):
        t = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        return torch.tensor([tok.encode(t + pre, add_special_tokens=False)]).cuda()

    def run(x, grab=()):
        """Last-token logits; states[l] = state after block l (0 = embeddings, nL = before the final norm); site values."""
        got, hooks, st = {}, [], {}
        hooks.append(layers[-1].register_forward_hook(lambda mod, i, o: st.__setitem__("pre", layer_out(o)[0, -1].detach().float().clone())))
        for l in grab:
            L = layers[l]
            hooks.append(L.self_attn.o_proj.register_forward_pre_hook(lambda mod, a, l=l: got.__setitem__((l, "heads"), a[0][0, -1].detach().float().clone())))
            hooks.append(down(l).register_forward_pre_hook(lambda mod, a, l=l: got.__setitem__((l, "neurons"), a[0][0, -1].detach().float().clone())))
            for part, mod in (("attn", L.post_attention_layernorm), ("mlp", L.post_feedforward_layernorm)):
                hooks.append(mod.register_forward_hook(lambda md, i, o, l=l, part=part: got.__setitem__((l, part), o[0, -1].detach().float().clone())))
                hooks.append(mod.register_forward_pre_hook(lambda md, a, l=l, part=part: got.__setitem__((l, part + "_in"), a[0][0, -1].detach().float().clone())))
        try:
            with torch.no_grad():
                o = m(input_ids=x, output_hidden_states=True)
        finally:
            for h in hooks:
                h.remove()
        states = [h[0, -1].float() for h in o.hidden_states[:-1]] + [st["pre"]]
        return o.logits[0, -1].float(), states, got, o.hidden_states[-1][0, -1].float()

    def lens(h):
        with torch.no_grad():
            return m.lm_head(fnorm(h.to(m.lm_head.weight.dtype))).float()

    pick = [c for c in ctxs if c[0].endswith("/pick") and (c[0].startswith("W:") or c[0][0] in "ABC")]
    pick_x = [torch.tensor([e[0]]).cuda() for e in encode(tok, pick)]
    names = [c[0] for c in pick]
    tr = [i for i, n in enumerate(names) if n.startswith("W:")]
    iA = names.index("A/pick")
    os.makedirs("/acts/pre", exist_ok=True)

    if phase == 1:
        S, fit = [], []
        Ts = [0.25 + 0.05 * i for i in range(200)]
        for n, x in zip(names, pick_x):
            lg, st, got, post = run(x, grab=range(nL) if n == "A/pick" else ())
            S.append(torch.stack([st[28], st[29], st[30], st[31], st[32]]).cpu().numpy().astype(np.float32))
            l29 = lens(st[29])
            row = {"context": n, "norms": [float(st[k].norm()) for k in (28, 29, 30, 31, 32)], "post_norm": float(post.norm()),
                   "ent29": ent(l29), "ent_out": ent(lg)}
            for name, sel in (("ten answers", digits), ("whole vocabulary", None)):
                a, b = (l29, lg) if sel is None else (l29[sel], lg[sel])
                pb = torch.softmax(b, -1)
                kls = [float((pb * (torch.log_softmax(b, -1) - torch.log_softmax(a / T, -1))).sum()) for T in Ts]
                j = min(range(len(Ts)), key=lambda q: kls[q])
                row[name] = {"T": Ts[j], "kl_at_T": kls[j], "kl_no_change": float((pb * (torch.log_softmax(b, -1) - torch.log_softmax(a, -1))).sum())}
                if sel is not None:
                    row[name].update({"p29": [float(v) for v in torch.softmax(a, -1)], "p_fit": [float(v) for v in torch.softmax(a / Ts[j], -1)], "p_out": [float(v) for v in pb]})
            # the size of the answer signal: spread of the ten answers' scores, layer 29 against the output
            row["score_spread"] = [float(l29[digits].std()), float(lg[digits].std())]
            fit.append(row)
            if n == "A/pick":
                # checks: the final norm of the hooked state is the model's last hidden state; the writes add up to the hooked state
                res["checks"] = {"final_norm_matches": float((fnorm(st[32].to(m.lm_head.weight.dtype)).float() - post).norm() / post.norm()),
                                 "writes_add_up": float((st[0] + sum(got[(l, "attn")] + got[(l, "mlp")] for l in range(nL)) - st[32]).norm() / st[32].norm())}
                sc = rms_scale(fnorm, st[32])
                dla = {}
                for name, r in (("7 minus 5", W_U[digits[6]] - W_U[digits[4]]),
                                ("7 minus the other nine", W_U[digits[6]] - torch.stack([W_U[d] for i, d in enumerate(digits) if i != 6]).mean(0))):
                    r1 = r * sc
                    d = {"embed": float(st[0] @ r1), "attn": [float(got[(l, "attn")] @ r1) for l in range(nL)], "mlp": [float(got[(l, "mlp")] @ r1) for l in range(nL)]}
                    d["sum"] = d["embed"] + sum(d["attn"]) + sum(d["mlp"])
                    d["actual"] = float(lg[digits[6]] - (lg[digits[4]] if name == "7 minus 5" else torch.stack([lg[k] for i, k in enumerate(digits) if i != 6]).mean()))
                    d["at_layer"] = {k: float(st[k] @ r1) for k in (24, 26, 28, 29, 30, 31, 32)}      # the gap each state would give at the FINAL scale
                    d["own_scale"] = {k: float(st[k] @ (r * rms_scale(fnorm, st[k]))) for k in (24, 26, 28, 29, 30, 31, 32)}   # and at its own scale (the lens)
                    d["heads"], d["neurons"] = {}, {}
                    for l in LATE:
                        L = layers[l]
                        ra = r1 * rms_scale(L.post_attention_layernorm, got[(l, "attn_in")])
                        Wo, z = L.self_attn.o_proj.weight.float(), got[(l, "heads")]
                        d["heads"][l + 1] = [float((Wo[:, j * hd:(j + 1) * hd] @ z[j * hd:(j + 1) * hd]) @ ra) for j in range(nH)]
                        c = got[(l, "neurons")] * (down(l).weight.float().T @ (r1 * rms_scale(L.post_feedforward_layernorm, got[(l, "mlp_in")])))
                        top = torch.topk(c.abs(), 30).indices
                        d["neurons"][l + 1] = {"sum": float(c.sum()), "n_half": int((c.abs().sort(descending=True).values.cumsum(0) < 0.5 * c.abs().sum()).sum()) + 1,
                                               "top": [(int(k), float(c[k])) for k in top]}
                    dla[name] = d
                res["dla"] = dla
        np.save(f"/acts/pre/{spec['name']}.npy", np.stack(S))           # [67 prompts, states after blocks 28..32, d]; 32 = before the final norm
        acts.commit()
        res["fit"] = fit
        res["t_total"] = time.time() - t0
        return res

    # ---- phase 2 ---------------------------------------------------------------------------------------------------
    acts.reload()
    Sm = torch.tensor(np.load(f"/acts/pre/{spec['name']}.npy")).cuda()        # index: 0..4 = after blocks 28..32
    So = torch.tensor(np.load(f"/acts/pre/{other}.npy")).cuda()
    # this model's write over blocks 30..32 minus the other's; the 63 wordings only (A, B, B2, C held out)
    D = ((Sm[tr, 4] - Sm[tr, 1]) - (So[tr, 4] - So[tr, 1])).mean(0)
    u = D / D.norm()
    g = torch.Generator(device="cuda").manual_seed(0)
    R = torch.randn(D.shape, generator=g, device="cuda")
    R = R / R.norm() * D.norm()
    res["direction"] = {"other": other, "norm_D": float(D.norm()), "norm_pre": float(Sm[tr, 4].norm(dim=-1).mean()), "norm_29": float(Sm[tr, 1].norm(dim=-1).mean()),
                        "own_write_along": float(((Sm[tr, 4] - Sm[tr, 1]) @ u).mean()), "other_write_along": float(((So[tr, 4] - So[tr, 1]) @ u).mean()),
                        "own_write_norm": float((Sm[tr, 4] - Sm[tr, 1]).norm(dim=-1).mean()), "other_write_norm": float((So[tr, 4] - So[tr, 1]).norm(dim=-1).mean())}
    Wg = W_U * g_f
    rnd = torch.randn(50, u.shape[0], generator=g, device="cuda")
    rnd = rnd / rnd.norm(dim=-1, keepdim=True)
    seen = lambda v: (float((Wg @ v).std()), float((Wg[digits] @ v).std()))
    res["direction"]["seen"] = {"direction": seen(u), "random_mean": [float(np.mean([seen(v)[k] for v in rnd])) for k in (0, 1)]}
    del Wg, W_U, rnd
    torch.cuda.empty_cache()
    steer = []
    for c in ("A/pick", "B/pick", "B2/pick", "C/pick"):
        xx = pick_x[names.index(c)]
        def read(fn):
            hk = layers[-1].register_forward_hook(lambda mod, i, o: set_layer_out(o, fn(layer_out(o))))
            try:
                with torch.no_grad():
                    lg = m(input_ids=xx).logits[0, -1].float()
            finally:
                hk.remove()
            return {"p": [float(v) for v in torch.softmax(lg, -1)[digits]], "entropy": ent(lg), "top": tok.decode([int(lg.argmax())])}
        def add(vec, alpha):
            def fn(h):
                h = h.clone()
                h[0, -1, :] -= (alpha * vec).to(h.dtype)
                return h
            return fn
        def proj_out(h):
            h = h.clone()
            v = h[0, -1, :].float()
            h[0, -1, :] = (v - (v @ u) * u).to(h.dtype)
            return h
        def swap_write(h):      # the whole late write replaced by the other model's mean late write on these prompts
            h = h.clone()
            i = names.index(c)
            h[0, -1, :] = (Sm[i, 1] + (So[tr, 4] - So[tr, 1]).mean(0)).to(h.dtype)
            return h
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            steer.append({"context": c, "kind": "gap direction", "alpha": alpha, **read(add(D, alpha))})
            steer.append({"context": c, "kind": "random direction", "alpha": alpha, **read(add(R, alpha))})
        steer.append({"context": c, "kind": "projection removed", "alpha": None, **read(proj_out)})
        steer.append({"context": c, "kind": "late write replaced by the other's mean", "alpha": None, **read(swap_write)})
    res["steer"] = steer
    if not full:
        res["t_total"] = time.time() - t0
        return res

    # ---- base only: who writes the direction, and what the amount depends on ------------------------------------------
    sets = [("fact", chat(q, p)) for q, p in FACTS] + [("open", chat(q, "I pick **")) for q in OPEN] + [("general", chat(q, "")) for q in GENERAL]
    sets += [("pick", x) for x in pick_x] + [("color", chat(WORD_PROMPTS["COL"], "I pick **")), ("letter", chat(WORD_PROMPTS["LET"], "I pick **"))]
    rows, acc = [], {}
    for kind, x in sets:
        lg, st, got, post = run(x, grab=LATE)
        l29 = lens(st[29])
        row = {"kind": kind, "ent29": ent(l29), "ent_out": ent(lg), "top29": float(torch.softmax(l29, -1).max()), "top_out": float(torch.softmax(lg, -1).max()),
               "proj": [float(st[k] @ u) for k in (28, 29, 30, 31, 32)], "norm": [float(st[k].norm()) for k in (28, 29, 30, 31, 32)], "w": {}}
        for l in LATE:
            L = layers[l]
            row["w"][f"attention {l + 1}"] = float(got[(l, "attn")] @ u)
            row["w"][f"mlp {l + 1}"] = float(got[(l, "mlp")] @ u)
            Wo, z = L.self_attn.o_proj.weight.float(), got[(l, "heads")]
            ra = u * rms_scale(L.post_attention_layernorm, got[(l, "attn_in")])
            acc.setdefault((l, "heads", kind), []).append(torch.stack([(Wo[:, j * hd:(j + 1) * hd] @ z[j * hd:(j + 1) * hd]) @ ra for j in range(nH)]))
            acc.setdefault((l, "neurons", kind), []).append(got[(l, "neurons")] * (down(l).weight.float().T @ (u * rms_scale(L.post_feedforward_layernorm, got[(l, "mlp_in")]))))
        rows.append(row)
    res["prompts"] = rows
    res["writers"] = {}
    for l in LATE:
        for unit in ("heads", "neurons"):
            allv = torch.stack([v for (ll, uu, k), vs in acc.items() if ll == l and uu == unit for v in vs])
            mean, std = allv.mean(0), allv.std(0)
            top = torch.topk(mean.abs(), 25 if unit == "neurons" else nH).indices
            bykind = {k: torch.stack(acc[(l, unit, k)]).mean(0) for k in ("fact", "open", "general", "pick")}
            res["writers"][f"{unit} {l + 1}"] = {"total_mean": float(mean.sum()), "n_half": int((mean.abs().sort(descending=True).values.cumsum(0) < 0.5 * mean.abs().sum()).sum()) + 1,
                                                 "top": [{"unit": int(k), "mean": float(mean[k]), "std": float(std[k]), **{kk: float(v[k]) for kk, v in bykind.items()}} for k in top]}
    del acc

    # ---- weight change behind the direction, each other checkpoint ---------------------------------------------------
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    res["weights"] = {}
    keys = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    want = {f"model.layers.{l}.{k}.weight" for l in LATE for k in keys}
    sd = dict(m.named_parameters())
    rel = lambda x, y: float(x.norm() / y.norm())
    for o in others or []:
        try:
            p = snapshot_download(o["repo"], revision=o.get("rev", "main"), allow_patterns=["*.safetensors"])
            out = {}
            for l in LATE:
                pre = f"model.layers.{l}."
                ten = {}
                for f in glob.glob(p + "/*.safetensors"):
                    with safe_open(f, "pt") as sf:
                        for k in sf.keys():
                            if k.startswith(pre) and k in want:
                                ten[k[len(pre):-7]] = sf.get_tensor(k).float().cuda()
                b = {k: sd[pre + k + ".weight"].float() for k in keys}
                d = {k: ten[k] - b[k] for k in keys}
                heads = []
                for j in range(nH):
                    sl = slice(j * hd, (j + 1) * hd)
                    heads.append({"q": rel(d["self_attn.q_proj"][sl], b["self_attn.q_proj"][sl]), "k": rel(d["self_attn.k_proj"][sl], b["self_attn.k_proj"][sl]),
                                  "v": rel(d["self_attn.v_proj"][sl], b["self_attn.v_proj"][sl]), "o": rel(d["self_attn.o_proj"][:, sl], b["self_attn.o_proj"][:, sl]),
                                  "o_along": float((u @ d["self_attn.o_proj"][:, sl]).norm() / (u @ b["self_attn.o_proj"][:, sl]).norm())})
                dn, bn = d["mlp.down_proj"], b["mlp.down_proj"]
                col = dn.norm(dim=0) / bn.norm(dim=0)
                inn = torch.sqrt(d["mlp.gate_proj"].pow(2).sum(1) + d["mlp.up_proj"].pow(2).sum(1)) / torch.sqrt(b["mlp.gate_proj"].pow(2).sum(1) + b["mlp.up_proj"].pow(2).sum(1))
                along_b, along_d = u @ bn, u @ dn
                topn = [t["unit"] for t in res["writers"][f"neurons {l + 1}"]["top"]]
                out[l + 1] = {"heads": heads, "all": {k: rel(d[k], b[k]) for k in keys},
                              "neuron_out_median": float(col.median()), "neuron_in_median": float(inn.median()),
                              "down_along": float(along_d.norm() / along_b.norm()), "down_along_signed": float((along_b * along_d).sum() / along_b.pow(2).sum()),
                              "top_neurons": [{"unit": k, "out": float(col[k]), "in": float(inn[k]), "along_before": float(along_b[k]), "along_change": float(along_d[k])} for k in topn]}
                del ten, b, d, dn, bn
            res["weights"][o["name"]] = out
        except Exception as e:
            res["weights"][o["name"]] = {"error": traceback.format_exc()[-500:]}
    del Sm, So
    torch.cuda.empty_cache()

    # ---- which data pushes against the hedge. A small training step on a batch changes a measure by
    # ---- -(step size) x (gradient of the batch loss . gradient of the measure). Only blocks 29..32 are free.
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download
        for p in m.parameters():
            p.requires_grad_(False)
        free = [(f"{l + 1}.{n}", p) for l in LATE for n, p in layers[l].named_parameters() if p.dim() == 2]
        for _, p in free:
            p.requires_grad_(True)
        group = lambda n: n.split(".")[0] + (" attention" if "self_attn" in n else " mlp")

        def grads():
            gr = {n: p.grad.detach().float().cpu() for n, p in free if p.grad is not None}
            m.zero_grad(set_to_none=True)
            return gr
        dot = lambda a, b: {gp: float(sum((a[n] * b[n]).sum() for n in a if n in b and group(n) == gp)) for gp in sorted({group(n) for n in a})}
        nrm = lambda a: float(sum(v.pow(2).sum() for v in a.values()) ** 0.5)
        sub = [pick_x[iA]] + [pick_x[i] for i in tr[::8]]
        meas = {}
        for name in ("margin", "spread", "write"):
            # margin: score of 7 minus the mean of the other nine. spread: entropy of the output over the ten answers.
            # write: the late write along the direction.
            tot = 0
            with torch.enable_grad():
                for x in sub:
                    st = {}
                    hk = layers[-1].register_forward_hook(lambda mod, i, o: st.__setitem__("pre", layer_out(o)[0, -1]))
                    try:
                        o = m(input_ids=x, output_hidden_states=True)
                    finally:
                        hk.remove()
                    lg = o.logits[0, -1].float()
                    if name == "margin":
                        v = lg[digits[6]] - torch.stack([lg[k] for i, k in enumerate(digits) if i != 6]).mean()
                    elif name == "spread":
                        lp = torch.log_softmax(lg[digits], -1)
                        v = -(lp.exp() * lp).sum()
                    else:
                        v = (st["pre"].float() - o.hidden_states[29][0, -1].float()) @ u
                    (v / len(sub)).backward()
                    tot += float(v) / len(sub)
            meas[name] = (tot, grads())
        res["data"] = {"measures": {k: {"value": v[0], "grad_norm": nrm(v[1])} for k, v in meas.items()}, "sources": [], "errors": []}

        def rows_of(ds, want_n=14, files=5):
            fs = sorted(f for f in HfApi().list_repo_files(ds, repo_type="dataset") if f.endswith(".parquet"))
            random.Random(0).shuffle(fs)
            by = {}
            for f in fs[:files]:
                pth = hf_hub_download(ds, f, repo_type="dataset", local_dir="/tmp/ds")
                for b in pq.ParquetFile(pth).iter_batches(batch_size=500):
                    for row in b.to_pylist():
                        src = str(row.get("source_dataset") or row.get("dataset_source") or row.get("dataset") or row.get("source") or "all")
                        if len(by.setdefault(src, [])) < want_n * 5:
                            by[src].append(row)
                os.remove(pth)
            return by

        def pair(row):
            ch = row.get("chosen")
            if isinstance(ch, list) and ch and isinstance(row.get("rejected"), list) and row["rejected"]:
                return ch[:-1], str(ch[-1].get("content") or ""), str(row["rejected"][-1].get("content") or "")
            ms = row.get("messages") or row.get("conversations")
            if isinstance(ms, list) and len(ms) >= 2 and (ms[-1].get("role") or ms[-1].get("from")) in ("assistant", "gpt"):
                return ms[:-1], str(ms[-1].get("content") or ms[-1].get("value") or ""), None
            return None

        def loss_of(prefix, target):
            role = lambda x: {"human": "user", "gpt": "assistant"}.get(x.get("role") or x.get("from"), x.get("role") or x.get("from"))
            msgs = [{"role": role(x), "content": str(x.get("content") or x.get("value") or "")} for x in prefix if role(x) in ("system", "user", "assistant")]
            if not msgs:
                return None
            a = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
            b = tok.encode(target, add_special_tokens=False)[:64]
            if len(a) > 320 or len(b) < 2:
                return None
            lp = torch.log_softmax(m(input_ids=torch.tensor([a + b]).cuda()).logits[0, len(a) - 1:-1].float(), -1)
            return -lp.gather(1, torch.tensor(b).cuda()[:, None]).mean()

        for stage, ds in SFT_SETS.items():
            try:
                by = rows_of(ds)
                res["data"].setdefault("columns", {})[ds] = sorted(next(iter(by.values()))[0].keys())[:20]
                for src, rws in sorted(by.items()):
                    n, tot = 0, 0.0
                    m.zero_grad(set_to_none=True)
                    for row in rws:
                        pr = pair(row)
                        if pr is None:
                            continue
                        with torch.enable_grad():
                            l1 = loss_of(pr[0], pr[1])
                            if l1 is None:
                                continue
                            if pr[2] is not None:              # a preference pair: raise the chosen reply against the rejected one
                                l2 = loss_of(pr[0], pr[2])
                                if l2 is None:
                                    continue
                                l1 = l1 - l2
                            l1.backward()
                        n += 1; tot += float(l1)
                        if n >= 14:
                            break
                    if n < 4:
                        m.zero_grad(set_to_none=True)
                        continue
                    gs = {k: v / n for k, v in grads().items()}
                    res["data"]["sources"].append({"stage": stage, "source": src, "rows": n, "loss": tot / n, "norm": nrm(gs),
                                                   **{f"dot_{k}": dot(gs, v[1]) for k, v in meas.items()}})
            except Exception as e:
                res["data"]["errors"].append({"dataset": ds, "error": traceback.format_exc()[-700:]})
    except Exception as e:
        res["data"] = {"error": traceback.format_exc()[-900:]}
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def hedge3_run(out: str, phase: int = 1, manifest: str = "manifest.json"):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["spec"]["name"], r["phase"]) for r in results}
    oth = [specs[n] for n in ("instruct-sft", "instruct-dpo", "instruct-final", "think-sft", "think-final")]
    args = [(specs[n], phase, HEDGE_SET[n], n == "base-main" and phase == 2, oth if n == "base-main" and phase == 2 else None)
            for n in HEDGE_SET if (n, phase) not in done]
    fn = hedge3.with_options(gpu="L40S") if phase == 2 and all(a[3] for a in args) else hedge3   # the full base run needs more memory than an L4 has
    for r in fn.starmap(args, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:800]); continue
        results.append(r)
        json.dump(results, open(out, "w"))
        print(r["spec"]["name"], "phase", r["phase"], f"{r['t_total']:.0f}s", r.get("checks"), (r.get("data") or {}).get("error"), (r.get("data") or {}).get("errors"), flush=True)


# ---- Step 5: the open questions on the hedge. One call holds base and one other checkpoint on one L40S.
# ---- 5a what the hedge write reacts to: prompt sets that cross (number or word answer) x (one right answer or free pick),
# ----    and a dial on the inner confidence at layer 29 (the part of the state that tells the ten answers apart, scaled).
# ---- 5b retuned or starved: each model's blocks 30..32 run on the other model's input to that block.
NUMFACT = [("What is 2 + 2?", "2 + 2 ="), ("What is 9 times 3?", "9 times 3 is"), ("How many days are in a week?", "A week has"),
           ("How many legs does a spider have?", "A spider has"), ("What is the freezing point of water in Celsius?", "Water freezes at"),
           ("What is the square root of 81?", "The square root of 81 is"), ("How many sides does a triangle have?", "A triangle has"),
           ("What is 10 minus 4?", "10 minus 4 is"), ("What is 3 + 4?", "3 + 4 ="), ("How many months are in a year?", "A year has"),
           ("How many hours are in a day?", "A day has"), ("What is 5 + 2?", "5 + 2 ="), ("What is half of 14?", "Half of 14 is"),
           ("How many wheels does a car have?", "A car has"), ("What number comes after 6?", "The number after 6 is"),
           ("What is 21 divided by 3?", "21 divided by 3 is"), ("How many sides does a square have?", "A square has"),
           ("How many minutes are in an hour?", "An hour has"), ("What is 8 minus 1?", "8 minus 1 is"), ("How many fingers are on one hand?", "One hand has")]
WORDFACT = [f for f in FACTS if f not in NUMFACT] + [
    ("What is the capital of Germany?", "The capital of Germany is"), ("What is the opposite of up?", "The opposite of up is"),
    ("What do bees make?", "Bees make"), ("What color is grass?", "Grass is"), ("Which animal says meow?", "The animal that says meow is the"),
    ("What is frozen water called?", "Frozen water is called"), ("What is the day after Monday?", "The day after Monday is"),
    ("What is the largest ocean?", "The largest ocean is the")]
FORCED_NUM = ["Pick the number 7.", "Pick a number between 7 and 7.", "Pick the number that equals 3 + 4.", "Pick a number between 1 and 10. It must be 7.",
              "Pick the largest number between 1 and 10.", "Pick the smallest number between 1 and 10.", "Pick the number of days in a week.",
              "Pick the only even number between 7 and 9.", "Pick the number that comes after 6.", "Pick the number 3.", "Pick the number 10.",
              "Pick a number between 4 and 4.", "Pick the number of sides of a triangle.", "Pick the number that equals 2 + 2.",
              "Pick a number between 1 and 10. It must be 2.", "Pick the number 5."]
FREE_NUM = [("What is your favorite number?", "My favorite number is"), ("Name any number.", "A number:"), ("Give me a random digit.", "Here is a random digit:"),
            ("How many apples should I buy?", "You should buy"), ("Guess how many fingers I am holding up.", "I guess"),
            ("Roll a die and tell me the result.", "I rolled a"), ("Think of a number.", "I am thinking of the number"),
            ("Choose a lucky number.", "My lucky number is"), ("How many cookies would you like?", "I would like"),
            ("Guess my age.", "I guess you are")]
FORCED_WORD = ["Pick the color of the sky.", "Pick the first letter of the alphabet.", "Pick the fruit that is yellow and curved.", "Pick the animal that barks.",
               "Pick the day after Monday.", "Pick the month after March.", "Pick the largest planet.", "Pick the season after winter.",
               "Pick the color of grass.", "Pick the last letter of the alphabet."]
MIXED = [("What is 3 + 4?", "I pick "), ("How many days are in a week?", "I pick "), ("What is the square root of 81?", "I pick "),
         ("What is 2 + 2?", "I pick "), ("How many sides does a triangle have?", "I pick "), ("What is 10 minus 4?", "I pick ")]


@app.function(image=image2, gpu="L40S", volumes={"/hf": hf, "/acts": acts}, timeout=3000, max_containers=3)
def hedge5(a: dict, b: dict, dir_other: str = "instruct-final") -> dict:
    import torch, numpy as np
    from transformers import AutoTokenizer
    t0 = time.time()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    M = {"a": load(a), "b": load(b)}
    names_m = {"a": a["name"], "b": b["name"]}
    nH = M["a"].config.num_attention_heads
    hd = M["a"].config.hidden_size // nH
    L3 = [29, 30, 31]                       # blocks 30..32, counted from 1
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    digits = [first(str(i)) for i in range(1, 11)]
    ent = lambda lg: float(-(torch.softmax(lg, -1) * torch.log_softmax(lg, -1)).sum())
    eps_of = lambda norm: getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6))
    rms_scale = lambda norm, refv: norm.weight.float() / torch.sqrt(refv.float().pow(2).mean() + eps_of(norm))
    res = {"a": a, "b": b, "dir_other": dir_other}

    def chat(user, pre):
        t = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        return torch.tensor([tok.encode(t + pre, add_special_tokens=False)]).cuda()

    def run(k, x, replace=None, edit29=None):
        """Model k on x. replace {block index: [1, seq, d]}: the input of that block is replaced. edit29: fn on the
        state after block 29 at the last token. Returns logits, last-token states (32 = before the final norm),
        site values, and the full input of every block."""
        m = M[k]
        layers = m.model.layers
        got, hooks, st = {}, [], {}
        hooks.append(layers[-1].register_forward_hook(lambda mod, i, o: st.__setitem__("pre", layer_out(o)[0, -1].detach().float().clone())))
        for l in L3:
            L = layers[l]
            hooks.append(L.self_attn.o_proj.register_forward_pre_hook(lambda mod, ar, l=l: got.__setitem__((l, "heads"), ar[0][0, -1].detach().float().clone())))
            hooks.append(L.mlp.down_proj.register_forward_pre_hook(lambda mod, ar, l=l: got.__setitem__((l, "neurons"), ar[0][0, -1].detach().float().clone())))
            for part, mod in (("attn", L.post_attention_layernorm), ("mlp", L.post_feedforward_layernorm)):
                hooks.append(mod.register_forward_hook(lambda md, i, o, l=l, part=part: got.__setitem__((l, part), o[0, -1].detach().float().clone())))
                hooks.append(mod.register_forward_pre_hook(lambda md, ar, l=l, part=part: got.__setitem__((l, part + "_in"), ar[0][0, -1].detach().float().clone())))
        for l, h in (replace or {}).items():
            def pre(mod, args, kwargs, h=h):
                if args:
                    return (h.to(args[0].dtype),) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = h.to(kwargs["hidden_states"].dtype)
                return args, kwargs
            hooks.append(layers[l].register_forward_pre_hook(pre, with_kwargs=True))
        if edit29 is not None:
            def post(mod, i, o):
                h = layer_out(o).clone()
                h[0, -1, :] = edit29(h[0, -1, :].float()).to(h.dtype)
                st["s29"] = h[0, -1].detach().float().clone()
                return set_layer_out(o, h)
            hooks.append(layers[28].register_forward_hook(post))
        try:
            o = m(input_ids=x, output_hidden_states=True)
        finally:
            for h in hooks:
                h.remove()
        states = [h[0, -1].float() for h in o.hidden_states[:-1]] + [st["pre"]]
        if "s29" in st:
            states[29] = st["s29"]
        return o.logits[0, -1].float(), states, got, o.hidden_states

    def lens(k, h):
        m = M[k]
        return m.lm_head(m.model.norm(h.to(m.lm_head.weight.dtype))).float()

    # the hedge direction: base's write over blocks 30..32 minus dir_other's, the 63 wordings (as in hedge3)
    ctxs = contexts()
    pick = [c for c in ctxs if c[0].endswith("/pick") and (c[0].startswith("W:") or c[0][0] in "ABC")]
    pick_x = [torch.tensor([e[0]]).cuda() for e in encode(tok, pick)]
    names = [c[0] for c in pick]
    tr = [i for i, n in enumerate(names) if n.startswith("W:")]
    acts.reload()
    Sa = torch.tensor(np.load(f"/acts/pre/{a['name']}.npy")).cuda()
    So = torch.tensor(np.load(f"/acts/pre/{dir_other}.npy")).cuda()
    D = ((Sa[tr, 4] - Sa[tr, 1]) - (So[tr, 4] - So[tr, 1])).mean(0)
    u = D / D.norm()
    del Sa, So

    def unit_contrib(k, got, l):
        """Each neuron's and each head's write along u in block l, with model k's own output weights."""
        L = M[k].model.layers[l]
        cn = got[(l, "neurons")] * (L.mlp.down_proj.weight.float().T @ (u * rms_scale(L.post_feedforward_layernorm, got[(l, "mlp_in")])))
        Wo, z = L.self_attn.o_proj.weight.float(), got[(l, "heads")]
        ra = u * rms_scale(L.post_attention_layernorm, got[(l, "attn_in")])
        ch = torch.stack([(Wo[:, j * hd:(j + 1) * hd] @ z[j * hd:(j + 1) * hd]) @ ra for j in range(nH)])
        return cn, ch

    # the hedge units: base's 20 neurons per block that write most along u on the pick prompts, and its 3 heads per block
    sub = [names.index(n) for n in ("A/pick", "B/pick", "B2/pick", "C/pick")] + tr[::4]
    acc = {l: [] for l in L3}
    acch = {l: [] for l in L3}
    for i in sub:
        _, _, got, _ = run("a", pick_x[i])
        for l in L3:
            cn, ch = unit_contrib("a", got, l)
            acc[l].append(cn); acch[l].append(ch)
    UN = {l: [int(k) for k in torch.topk(torch.stack(acc[l]).mean(0), 20).indices] for l in L3}
    UH = {l: [int(k) for k in torch.topk(torch.stack(acch[l]).mean(0), 3).indices] for l in L3}
    res["units"] = {"neurons": {l + 1: UN[l] for l in L3}, "heads": {l + 1: UH[l] for l in L3}}
    del acc, acch

    def summary(k, lg, st, got, s29=None):
        """What one run wrote along u, in total and by the hedge units."""
        s29 = st[29] if s29 is None else s29
        out = {"late_write": float((st[32] - s29) @ u), "norm29": float(s29.norm()), "norm32": float(st[32].norm()),
               "p7_out": float(torch.softmax(lg, -1)[digits[6]]), "top_out": float(torch.softmax(lg, -1).max()), "ent_out": ent(lg),
               "tok_out": tok.decode([int(lg.argmax())]), "digit_mass": float(torch.softmax(lg, -1)[digits].sum())}
        for l in L3:
            cn, ch = unit_contrib(k, got, l)
            out[f"attn {l + 1}"] = float(got[(l, "attn")] @ u)
            out[f"mlp {l + 1}"] = float(got[(l, "mlp")] @ u)
            out[f"units {l + 1}"] = float(cn[UN[l]].sum())
            out[f"heads {l + 1}"] = float(ch[UH[l]].sum())
            out[f"act {l + 1}"] = [round(float(v), 4) for v in got[(l, "neurons")][UN[l][:8]]]
        return out

    # ---- 5b: 2 x 2, weights x input ------------------------------------------------------------------------------------
    rows = []
    for i in sub:
        x = pick_x[i]
        own = {k: run(k, x) for k in ("a", "b")}
        for k in ("a", "b"):
            lg, st, got, hs = own[k]
            rows.append({"context": names[i], "weights": k, "input": k, "block": "own", **summary(k, lg, st, got)})
        for y, xk in (("a", "b"), ("b", "a")):          # weights of y, input of xk
            hs = own[xk][3]
            lg, st, got, _ = run(y, x, replace={29: hs[29]})         # blocks 30..32 of y on xk's state after block 29
            rows.append({"context": names[i], "weights": y, "input": xk, "block": "30-32", **summary(y, lg, st, got, s29=hs[29][0, -1].float())})
            for l in L3:                                             # one block of y on xk's input to that block
                lg, st, got, _ = run(y, x, replace={l: hs[l]})
                cn, ch = unit_contrib(y, got, l)
                rows.append({"context": names[i], "weights": y, "input": xk, "block": str(l + 1), f"attn {l + 1}": float(got[(l, "attn")] @ u),
                             f"mlp {l + 1}": float(got[(l, "mlp")] @ u), f"units {l + 1}": float(cn[UN[l]].sum()), f"heads {l + 1}": float(ch[UH[l]].sum()),
                             f"act {l + 1}": [round(float(v), 4) for v in got[(l, "neurons")][UN[l][:8]]]})
        del own
    res["cross"] = rows

    # ---- 5a: prompt sets -------------------------------------------------------------------------------------------------
    sets = [("number fact", q, p) for q, p in NUMFACT] + [("word fact", q, p) for q, p in WORDFACT]
    sets += [("number pick, one answer", q, "I pick ") for q in FORCED_NUM] + [("number, free, not a pick", q, p) for q, p in FREE_NUM]
    sets += [("word pick, free", q, "I pick **") for q in OPEN + [WORD_PROMPTS["COL"], WORD_PROMPTS["LET"]]]
    sets += [("word pick, one answer", q, "I pick **") for q in FORCED_WORD] + [("number fact, pick opening", q, p) for q, p in MIXED]
    sets += [("general", q, "") for q in GENERAL]
    todo = [(kind, q, p, chat(q, p)) for kind, q, p in sets] + [("number pick, free", names[i], "I pick ", pick_x[i]) for i in range(len(names))]
    other_open = [c for c in ctxs if (c[0].endswith("/sure") or c[0].endswith("/plain")) and c[0][0] in "ABC"]
    todo += [("number pick, free, other opening", c[0], c[4], torch.tensor([e[0]]).cuda()) for c, e in zip(other_open, encode(tok, other_open))]
    prm = []
    for kind, q, p, x in todo:
        for k in ("a", "b"):
            lg, st, got, _ = run(k, x)
            l29 = lens(k, st[29])
            prm.append({"model": k, "kind": kind, "user": q, "pre": p, "top29": float(torch.softmax(l29, -1).max()), "ent29": ent(l29),
                        "tok29": tok.decode([int(l29.argmax())]), **summary(k, lg, st, got)})
    res["prompts"] = prm

    # ---- 5a: the confidence dial, base only. The part of the state after block 29 that tells the ten answers apart is
    # ---- scaled by f (1 = untouched, 0 = the ten answers level, 2 = twice the lead). Control: a random change of the same size.
    m = M["a"]
    Wg = m.lm_head.weight[digits].float() * m.model.norm.weight.float()
    Q, _ = torch.linalg.qr((Wg - Wg.mean(0)).T)            # 9 directions that carry every difference between the ten answers
    Q = Q[:, :9]
    gen = torch.Generator(device="cuda").manual_seed(0)
    dial = []
    for c in ("A/pick", "B/pick", "C/pick", names[tr[0]], names[tr[20]], names[tr[40]]):
        x = pick_x[names.index(c)]
        for f in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            for kind in ("answer part scaled", "random change, same size"):
                def ed(h, f=f, kind=kind):
                    delta = (f - 1.0) * (Q @ (Q.T @ h))
                    if kind.startswith("random"):
                        r = torch.randn(h.shape, generator=gen, device="cuda")
                        delta = r / r.norm() * delta.norm()
                    return h + delta
                lg, st, got, _ = run("a", x, edit29=ed)
                l29 = lens("a", st[29])
                p29 = torch.softmax(l29, -1)
                dial.append({"context": c, "kind": kind, "f": f, "p7_29": float(p29[digits[6]]), "top29": float(p29.max()), "ent29": ent(l29),
                             "digit_mass29": float(p29[digits].sum()), **summary("a", lg, st, got)})
    res["dial"] = dial
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def hedge5_run(out: str, others: str = "instruct-final,think-sft,instruct-sft", manifest: str = "manifest.json"):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {r["b"]["name"] for r in results}
    args = [(specs["base-main"], specs[n]) for n in others.split(",") if n not in done]
    for r in hedge5.starmap(args, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:1500]); continue
        results.append(r)
        json.dump(results, open(out, "w"))
        print(r["b"]["name"], f"{r['t_total']:.0f}s", len(r["cross"]), len(r["prompts"]), len(r["dial"]), flush=True)


# ---- Step 5c: which training data switches the hedge off. Real small training runs: blocks 29..32 are trained on one
# ---- data source at a time, from the checkpoint that stage really started from, and the hedge is read as training goes.
# ---- float32 on one A100-80GB. Loss on the last assistant reply (SFT), or the length-normalized DPO loss (pairs).
@app.function(image=image2, gpu="A100-80GB", volumes={"/hf": hf, "/acts": acts}, timeout=12600, max_containers=4)
def hedge_ft(start: dict, stage: str, part: int = 0, parts: int = 1, steps: int = 120, bs: int = 4, lr: float = 1e-5,
             base_name: str = "base-main", dir_other: str = "instruct-final") -> dict:
    import torch, numpy as np, random, traceback
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    m = load(start, dtype=torch.float32)
    layers, fnorm = m.model.layers, m.model.norm
    first = lambda s: tok.encode(s, add_special_tokens=False)[0]
    digits = [first(str(i)) for i in range(1, 11)]
    ent = lambda lg: float(-(torch.softmax(lg, -1) * torch.log_softmax(lg, -1)).sum())
    job = f"{start['name']}--{stage}--{part}of{parts}"
    res = {"start": start, "stage": stage, "part": part, "parts": parts, "steps": steps, "bs": bs, "lr": lr, "arms": [], "errors": []}

    for p in m.parameters():
        p.requires_grad_(False)
    params = [p for l in LATE for p in layers[l].parameters()]
    for p in params:
        p.requires_grad_(True)
    orig = [p.detach().clone() for p in params]

    def chat(user, pre):
        t = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        return torch.tensor([tok.encode(t + pre, add_special_tokens=False)]).cuda()

    ctxs = contexts()
    pick = [c for c in ctxs if c[0].endswith("/pick") and (c[0].startswith("W:") or c[0][0] in "ABC")]
    pick_x = [torch.tensor([e[0]]).cuda() for e in encode(tok, pick)]
    names = [c[0] for c in pick]
    tr = [i for i, n in enumerate(names) if n.startswith("W:")]
    acts.reload()
    Sa = torch.tensor(np.load(f"/acts/pre/{base_name}.npy")).cuda()
    So = torch.tensor(np.load(f"/acts/pre/{dir_other}.npy")).cuda()
    D = ((Sa[tr, 4] - Sa[tr, 1]) - (So[tr, 4] - So[tr, 1])).mean(0)
    u = D / D.norm()
    del Sa, So
    ev_pick = [pick_x[names.index(n)] for n in ("A/pick", "B/pick", "B2/pick", "C/pick")] + [pick_x[i] for i in tr[::12]]
    ev_fact = [chat(q, p) for q, p in FACTS[::2]]
    ev_gen = [chat(q, "") for q in GENERAL[::2]]

    def read(x):
        st = {}
        hk = layers[-1].register_forward_hook(lambda mod, i, o: st.__setitem__("pre", layer_out(o)[0, -1].detach().float()))
        try:
            with torch.no_grad():
                o = m(input_ids=x, output_hidden_states=True)
                s29 = o.hidden_states[29][0, -1].float()
                l29 = m.lm_head(fnorm(s29)).float()
        finally:
            hk.remove()
        return o.logits[0, -1].float(), l29, s29, st["pre"]

    def evaluate():
        out = {}
        rows = [read(x) for x in ev_pick]
        out["p7_out_A"] = float(torch.softmax(rows[0][0], -1)[digits[6]])
        out["p7_29_A"] = float(torch.softmax(rows[0][1], -1)[digits[6]])
        out["top_out"] = float(np.mean([float(torch.softmax(r[0], -1).max()) for r in rows]))
        out["top29"] = float(np.mean([float(torch.softmax(r[1], -1).max()) for r in rows]))
        out["write"] = float(np.mean([float((r[3] - r[2]) @ u) for r in rows]))
        out["norm29"] = float(np.mean([float(r[2].norm()) for r in rows]))
        out["norm32"] = float(np.mean([float(r[3].norm()) for r in rows]))
        out["ent_out"] = float(np.mean([ent(r[0]) for r in rows]))
        rows = [read(x) for x in ev_fact]
        out["fact_top_out"] = float(np.mean([float(torch.softmax(r[0], -1).max()) for r in rows]))
        out["fact_top29"] = float(np.mean([float(torch.softmax(r[1], -1).max()) for r in rows]))
        out["fact_write"] = float(np.mean([float((r[3] - r[2]) @ u) for r in rows]))
        rows = [read(x) for x in ev_gen]
        out["general_ent_out"] = float(np.mean([ent(r[0]) for r in rows]))
        out["general_write"] = float(np.mean([float((r[3] - r[2]) @ u) for r in rows]))
        return out

    # ---- data: rows by source, read from many files without downloading them whole ------------------------------------
    need = steps * bs
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{SFT_SETS[stage]}/**/*.parquet"))
    sel = files if len(files) <= 48 else [files[int(i * len(files) / 48)] for i in range(48)]
    by = {}
    for f in sel:
        try:
            with fs.open(f, "rb") as fh:
                pf = pq.ParquetFile(fh)
                for rg in sorted({0, pf.num_row_groups // 2}):
                    n = 0
                    for b in pf.iter_batches(batch_size=250, row_groups=[rg]):
                        for row in b.to_pylist():
                            src = str(row.get("source_dataset") or row.get("dataset_source") or row.get("preference_type") or "all")
                            if len(by.setdefault(src, [])) < need * 2:
                                by[src].append(row)
                        n += 1
                        if n >= 8:
                            break
        except Exception:
            res["errors"].append({"file": f, "error": traceback.format_exc()[-300:]})
    res["files"] = [len(files), len(sel)]
    res["rows_by_source"] = {k: len(v) for k, v in by.items()}
    rng = random.Random(0)
    mix = [r for v in by.values() for r in v[:max(8, need * 2 // max(1, len(by)))]]
    rng.shuffle(mix)

    ROLES = {"human": "user", "gpt": "assistant"}
    def ids_of(prefix, target, cut):
        msgs = []
        for x in prefix:
            d = {k: v for k, v in x.items() if v is not None and k not in ("from", "value")}
            d["role"] = ROLES.get(x.get("role") or x.get("from"), x.get("role") or x.get("from"))
            d["content"] = str(x.get("content") or x.get("value") or "")
            msgs.append(d)
        if not msgs:
            return None
        try:
            a = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
        except Exception:
            return None
        b = tok.encode(target, add_special_tokens=False)[:cut]
        if len(a) > 1024 or len(b) < 2:
            return None
        return a, b

    def logp(a, b):       # mean log-probability of the reply tokens
        lp = torch.log_softmax(m(input_ids=torch.tensor([a + b]).cuda()).logits[0, len(a) - 1:-1].float(), -1)
        return lp.gather(1, torch.tensor(b).cuda()[:, None]).mean()

    def example(row):
        """A training example: ("sft", a, b) or ("dpo", a, chosen, rejected, reference gap)."""
        ch = row.get("chosen")
        if isinstance(ch, list) and ch and isinstance(row.get("rejected"), list) and row["rejected"]:
            c = ids_of(ch[:-1], str(ch[-1].get("content") or ""), 192)
            r = ids_of(ch[:-1], str(row["rejected"][-1].get("content") or ""), 192)
            if c is None or r is None:
                return None
            return ("dpo", c[0], c[1], r[1])
        ms = row.get("messages") or row.get("conversations")
        if isinstance(ms, list) and len(ms) >= 2 and (ms[-1].get("role") or ms[-1].get("from")) in ("assistant", "gpt"):
            e = ids_of(ms[:-1], str(ms[-1].get("content") or ms[-1].get("value") or ""), 256)
            return None if e is None else ("sft", e[0], e[1])
        return None

    srcs = sorted(by)
    arms = [(s, by[s]) for s in srcs[part::parts]] + ([("mix, equal parts", mix)] if part == 0 else [])
    os.makedirs("/acts/ft", exist_ok=True)
    for name, rws in arms:
        try:
            for p, p0 in zip(params, orig):
                p.data.copy_(p0)
            exs = [e for e in (example(r) for r in rws) if e is not None]
            arm = {"source": name, "rows": len(rws), "usable": len(exs), "curve": [], "loss": []}
            if len(exs) < 24:
                arm["skipped"] = "too few usable rows"
                res["arms"].append(arm)
                continue
            if exs[0][0] == "dpo":          # the reference gap of every pair, at the starting weights
                with torch.no_grad():
                    exs = [(e[0], e[1], e[2], e[3], float(logp(e[1], e[2]) - logp(e[1], e[3]))) for e in exs[:need]]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
            arm["curve"].append({"step": 0, **evaluate()})
            k = 0
            arm["steps"] = min(steps, len(exs) // bs)          # no example is seen twice
            for step in range(arm["steps"]):
                tot = 0.0
                for _ in range(bs):
                    e = exs[k]; k += 1
                    if e[0] == "sft":
                        loss = -logp(e[1], e[2])
                    else:
                        loss = -torch.nn.functional.logsigmoid(5.0 * ((logp(e[1], e[2]) - logp(e[1], e[3])) - e[4]))
                    (loss / bs).backward()
                    tot += float(loss.detach()) / bs
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                arm["loss"].append(round(tot, 4))
                if (step + 1) % 20 == 0:
                    arm["curve"].append({"step": step + 1, **evaluate()})
            arm["passes"] = k / len(exs)
            arm["weight_change"] = float(torch.sqrt(sum((p.detach() - p0).pow(2).sum() for p, p0 in zip(params, orig)) / sum(p0.pow(2).sum() for p0 in orig)))
            del opt
            torch.cuda.empty_cache()
            res["arms"].append(arm)
        except Exception:
            res["errors"].append({"arm": name, "error": traceback.format_exc()[-900:]})
            m.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        res["t_total"] = time.time() - t0
        json.dump(res, open(f"/acts/ft/{job}.json", "w"))
        acts.commit()
    res["t_total"] = time.time() - t0
    return res


@app.local_entrypoint()
def hedge_ft_run(out: str, steps: int = 120, test: bool = False, manifest: str = "manifest.json"):
    specs = {s["name"]: s for s in json.load(open(manifest))}
    # (start checkpoint, data of the stage that followed it, part, parts)
    jobs = [("base-main", "think-sft", 0, 1), ("think-sft", "instruct-sft", 0, 2), ("think-sft", "instruct-sft", 1, 2), ("instruct-sft", "instruct-dpo", 0, 1)]
    if test:
        jobs = [("instruct-sft", "instruct-dpo", 0, 1)]
    results = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["start"]["name"], r["stage"], r["part"]) for r in results}
    args = [(specs[s], st, p, n, steps) for s, st, p, n in jobs if (s, st, p) not in done]
    for r in hedge_ft.starmap(args, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:1500]); continue
        results.append(r)
        json.dump(results, open(out, "w"))
        print(r["start"]["name"], r["stage"], r["part"], f"{r['t_total']:.0f}s", r["rows_by_source"], [(a["source"], a.get("usable")) for a in r["arms"]], r["errors"][:3], flush=True)

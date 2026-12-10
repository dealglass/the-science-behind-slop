"""Logit lens over ALL tokens, recomputed on CPU from the residuals the lens job saved (no GPU, no model run).

Input   the volume softmax-acts, h/<name>.npy  [contexts, 33, 4096] float16 (index 0 = embeddings,
        index k = after block k; index 32 is already final-normed), downloaded to WORK/h/ beforehand;
        model.norm.weight and lm_head.weight of each checkpoint, fetched from Hugging Face by HTTP
        byte range out of the safetensors shard that holds them (nothing else of the checkpoint).
Output  results/internals/lens-top/<name>.json: the 20 most probable tokens per context and layer 1..32
        (float32 softmax over the whole vocabulary), and a check against the stored lens results.

The check has two parts. The stored lens was computed in bfloat16 on the GPU (layers 1..31: head, log-softmax
and the answer normalisation all in bfloat16; layer 32: bfloat16 logits, float32 softmax), so
  f32:  the float32 distribution written here against the stored numbers (differs by bfloat16 rounding);
  bf16: the same arithmetic with bfloat16 rounding emulated at every step the GPU rounded, against the
        stored numbers (differs only where a matmul lands on the other side of a rounding boundary).

Usage: .venv/bin/python lens_recover.py [--work DIR] [--keep-head] NAME [NAME ...] | --all
"""
import argparse, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from protocol import TEMPLATE_FROM

WORK = "/tmp/softmax-lens-recover"
OUT = os.path.join(HERE, "results/internals/lens-top")
EPS = 1e-6           # config.rms_norm_eps
TOP = 20
KEYS = ("model.norm.weight", "lm_head.weight")
BYTES = {"hf": 0}    # bytes received from Hugging Face by this process


# ---- Hugging Face: two tensors by byte range ---------------------------------------------------------
def http_get(url, headers, start=None, end=None):
    from huggingface_hub.utils import get_session
    h = dict(headers)
    if start is not None:
        h["Range"] = f"bytes={start}-{end}"
    for attempt in range(6):
        try:
            r = get_session().get(url, headers=h, follow_redirects=True, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            if start is not None and (r.status_code != 206 or len(r.content) != end - start + 1):
                raise IOError(f"range not honoured: status {r.status_code}, {len(r.content)} bytes")
            BYTES["hf"] += len(r.content)
            return r.content
        except Exception as e:
            if attempt == 5:
                raise
            print(f"  retry {attempt + 1}: {type(e).__name__}", flush=True)
            time.sleep(2 ** attempt)


def fetch_weights(repo, rev, dest):
    """model.norm.weight and lm_head.weight as float32 arrays; the head is staged in dest (bfloat16 bytes)."""
    from huggingface_hub import HfApi, hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    headers = build_hf_headers()
    idx = http_get(hf_hub_url(repo, "model.safetensors.index.json", revision=rev), headers)
    if idx is not None:
        wm = json.loads(idx)["weight_map"]
        where = {k: wm[k] for k in KEYS}
    else:
        files = [f for f in HfApi().list_repo_files(repo, revision=rev) if f.endswith(".safetensors")]
        where = {k: None for k in KEYS}
        cand = files
    out, info = {}, {}
    hdr_cache = {}
    for k in KEYS:
        for f in ([where[k]] if where[k] else cand):
            url = hf_hub_url(repo, f, revision=rev)
            if f not in hdr_cache:
                n = struct.unpack("<Q", http_get(url, headers, 0, 7))[0]
                hdr_cache[f] = (n, json.loads(http_get(url, headers, 8, 8 + n - 1)))
            n, hdr = hdr_cache[f]
            if k in hdr:
                break
        else:
            raise KeyError(f"{k} not in any safetensors file of {repo}@{rev}")
        t = hdr[k]
        a, b = t["data_offsets"]
        a, b = 8 + n + a, 8 + n + b
        info[k] = {"file": f, "dtype": t["dtype"], "shape": t["shape"], "bytes": b - a}
        path = os.path.join(dest, k + ".bin")
        step = 32 << 20
        parts = [(s, min(s + step, b) - 1) for s in range(a, b, step)]
        with open(path, "wb") as fh:
            fh.truncate(b - a)
        def one(p):
            data = http_get(url, headers, p[0], p[1])
            with open(path, "r+b") as fh:
                fh.seek(p[0] - a)
                fh.write(data)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, parts))
        out[k] = to_f32(np.fromfile(path, dtype=np.uint8), t["dtype"]).reshape(t["shape"])
    return out, info


def to_f32(raw, dtype):
    if dtype == "BF16":   # bfloat16 = the upper 16 bits of a float32
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    return raw.view({"F32": "<f4", "F16": "<f2"}[dtype]).astype(np.float32)


# ---- arithmetic --------------------------------------------------------------------------------------
def bf16(x):
    """Round float32 to the nearest bfloat16 (ties to even), returned as float32."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    b = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return b.view(np.float32)


def rmsnorm(h, w):
    """Olmo3RMSNorm.forward: float32; x * rsqrt(mean(x^2) + eps) * weight."""
    h = h.astype(np.float32)
    return w * (h / np.sqrt((h * h).mean(-1, keepdims=True) + np.float32(EPS)))


def log_softmax(z):
    m = z.max(-1, keepdims=True)
    e = np.exp(z - m)
    return z - m - np.log(e.sum(-1, keepdims=True, dtype=np.float64)).astype(np.float32)


def stored_results():
    res = {}
    for f in ("lens.json", "lens-own.json"):
        for r in json.load(open(os.path.join(HERE, "results/internals", f))):
            if "spec" in r:
                res[r["spec"]["name"]] = r
    return res


def process(name, stored, tok, work, keep_head=False):
    t0 = time.time()
    st = stored[name]
    spec = st["spec"]
    repo, rev = spec["repo"], spec.get("rev", "main")
    H = np.load(os.path.join(work, "h", name + ".npy"))
    ctx_ids = st["contexts"]
    from internals import contexts
    ctxs = contexts()
    assert [c[0] for c in ctxs] == ctx_ids, "context order differs from the stored lens"
    assert H.shape == (len(ctx_ids), 33, 4096) and H.dtype == np.float16, (H.shape, H.dtype)
    dest = os.path.join(work, "w", name)
    os.makedirs(dest, exist_ok=True)
    b0 = BYTES["hf"]
    try:
        W, info = fetch_weights(repo, rev, dest)
    finally:
        if not keep_head:
            for k in KEYS:
                p = os.path.join(dest, k + ".bin")
                if os.path.exists(p):
                    os.remove(p)
            os.rmdir(dest)
    t_fetch = time.time() - t0
    g, head = W["model.norm.weight"], W["lm_head.weight"]
    assert g.shape == (4096,) and head.shape[1] == 4096, (g.shape, head.shape)
    V = head.shape[0]
    headT = np.ascontiguousarray(head.T)
    ans_of = {(lo, hi): [tok.encode(str(i), add_special_tokens=False)[0] for i in range(lo, hi + 1)]
              for _, _, lo, hi, _ in ctxs}

    top, text = {}, {}
    d = {"f32": {"p": 0.0, "mass": 0.0, "final": 0.0}, "bf16": {"p": 0.0, "mass": 0.0, "final": 0.0}}
    by_layer = {"f32": np.zeros(32), "bf16": np.zeros(32)}
    final_tok_mismatch = {"f32": 0, "bf16": 0}
    final_untied = {"f32": 0, "bf16": 0}
    worst = {}
    for i0 in range(0, len(ctx_ids), 8):
        h = H[i0:i0 + 8]
        n = h.shape[0]
        x = np.concatenate([rmsnorm(h[:, 1:32], g), h[:, 32:33].astype(np.float32)], 1)   # layers 1..32
        z = x.reshape(n * 32, 4096) @ headT                                               # float32 logits
        lp = log_softmax(z)
        # what the GPU did: norm output and logits rounded to bfloat16 (layer 32 input already is bfloat16)
        zb = bf16(bf16(x).reshape(n * 32, 4096) @ headT)
        lpb = log_softmax(zb)
        idx = np.argpartition(-lp, TOP, axis=-1)[:, :TOP]
        val = np.take_along_axis(lp, idx, -1)
        order = np.argsort(-val, -1, kind="stable")
        idx, val = np.take_along_axis(idx, order, -1), np.exp(np.take_along_axis(val, order, -1))
        for j in range(n):
            cid, _, lo, hi, _ = ctxs[i0 + j]
            ans = ans_of[(lo, hi)]
            rows = slice(j * 32, j * 32 + 32)
            for t in np.unique(idx[rows]):
                if int(t) not in text:
                    text[int(t)] = tok.decode([int(t)])
            top[cid] = [[[int(t), text[int(t)], float(f"{v:.6g}")] for t, v in zip(idx[r], val[r])]
                        for r in range(j * 32, j * 32 + 32)]
            sp, sm = np.array(st["lens"][cid]["p"]), np.array(st["lens"][cid]["mass"])
            assert st["lens"][cid]["lo"] == lo and sp.shape == (32, len(ans))
            # f32: dist() in float32
            p = np.exp(lp[rows][:, ans])
            mass = p.sum(-1)
            # bf16: dist() as torch ran it on a bfloat16 row (layers 1..31) and on a float32 row (layer 32)
            pb = bf16(np.exp(bf16(lpb[rows][:, ans])))
            mb = bf16(pb.sum(-1))
            qb = bf16(pb / mb[:, None])
            p32 = np.exp(lpb[rows][31, ans])
            mb[31], qb[31] = p32.sum(), p32 / p32.sum()
            for mode, q, m in (("f32", p / mass[:, None], mass), ("bf16", qb, mb)):
                dp, dm = np.abs(q - sp).max(-1), np.abs(m - sm)
                by_layer[mode] = np.maximum(by_layer[mode], np.maximum(dp, dm))
                if dp.max() > d[mode]["p"]:
                    worst[mode] = [cid, int(dp.argmax()) + 1]
                d[mode]["p"] = max(d[mode]["p"], float(dp.max()))
                d[mode]["mass"] = max(d[mode]["mass"], float(dm.max()))
            # layer-32 top 10 against the stored final
            sf = st["final"][cid]
            for mode, l in (("f32", lp[rows][31]), ("bf16", lpb[rows][31])):
                k = np.argsort(-l, kind="stable")[:11]
                pk = np.exp(l[k[:10]])
                d[mode]["final"] = max(d[mode]["final"], float(np.abs(pk - np.array([v for _, v in sf])).max()))
                for i, (s, _) in enumerate(sf):
                    if tok.decode([int(k[i])]) != s:
                        final_tok_mismatch[mode] += 1
                        # a swap inside a group of equal logits (bfloat16 ties; topk's order is arbitrary) is not an error
                        tied = (i > 0 and l[k[i - 1]] == l[k[i]]) or l[k[i + 1]] == l[k[i]]
                        final_untied[mode] += not tied
    check = {
        "max_abs_diff_p": d["f32"]["p"], "max_abs_diff_mass": d["f32"]["mass"],
        "max_abs_diff_final_prob": d["f32"]["final"], "final_top10_token_mismatches": final_tok_mismatch["f32"],
        "max_abs_diff_by_layer": [float(f"{v:.3g}") for v in by_layer["f32"]],
        "worst_context_layer": worst.get("f32"),
        "bf16_emulated": {
            "max_abs_diff_p": d["bf16"]["p"], "max_abs_diff_mass": d["bf16"]["mass"],
            "max_abs_diff_final_prob": d["bf16"]["final"],
            "final_top10_token_mismatches": final_tok_mismatch["bf16"],
            "final_top10_token_mismatches_outside_ties": final_untied["bf16"],
            "max_abs_diff_by_layer": [float(f"{v:.3g}") for v in by_layer["bf16"]],
            "worst_context_layer": worst.get("bf16")},
        "final_top10_slots": 10 * len(ctx_ids),
        "note": "f32 = the distribution in this file; bf16_emulated = same with the GPU's bfloat16 rounding. "
                "Both against results/internals/lens*.json (p and mass, layers 1..32; final = layer-32 top 10).",
    }
    res = {"name": name, "repo": repo, "rev": rev, "weights": info, "vocab": V, "layers": list(range(1, 33)),
           "top_k": TOP, "contexts": ctx_ids, "top": top, "check": check,
           "hf_bytes": BYTES["hf"] - b0}
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, name + ".json.part")
    json.dump(res, open(tmp, "w"), ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, os.path.join(OUT, name + ".json"))
    b = check["bf16_emulated"]
    print(f"{name:20s} f32: p {d['f32']['p']:.2e} mass {d['f32']['mass']:.2e} final {d['f32']['final']:.2e} "
          f"tokmis {final_tok_mismatch['f32']} | bf16: p {b['max_abs_diff_p']:.2e} mass {b['max_abs_diff_mass']:.2e} "
          f"final {b['max_abs_diff_final_prob']:.2e} tokmis {final_tok_mismatch['bf16']} untied {final_untied['bf16']} | "
          f"hf {res['hf_bytes']} B, fetch {t_fetch:.0f}s, total {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--keep-head", action="store_true")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    stored = stored_results()
    if a.all:   # instruct-final first, then the other Instruct-template reads, then the own-template reads
        plain = [n for n in stored if not n.endswith("-own")]
        names = ["instruct-final"] + [n for n in plain if n != "instruct-final"] + [n for n in stored if n.endswith("-own")]
    else:
        names = a.names
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM)
    for n in names:
        if not a.redo and os.path.exists(os.path.join(OUT, n + ".json")):
            print(n, "already done", flush=True)
            continue
        try:
            process(n, stored, tok, a.work, a.keep_head)
        except Exception as e:
            print(f"FAILED {n}: {e!r}"[:500], flush=True)
    print("hf bytes total", BYTES["hf"], flush=True)


if __name__ == "__main__":
    main()

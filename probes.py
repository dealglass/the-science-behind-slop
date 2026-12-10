"""Step 3a: linear probes on the answer-position residual, every layer, every checkpoint read by the lens.

Input: /acts/h/<checkpoint>.npy from internals.lens ([213 contexts, 33 layers, 4096]) and the
checkpoint's own final answer per context (top answer at the last layer, from results/internals/lens.json).
For each layer:
  - "answer" probe: multinomial logistic regression predicting the model's own final answer
    (5-fold cross-validated accuracy, with the majority-class rate as the floor)
  - "is7" probe: binary, answer == 7 vs not, when both classes have at least 5 contexts
  - transfer: the final Instruct model's is7 probe applied to every other checkpoint
CPU only.

Run: .venv/bin/modal run probes.py --lens results/internals/lens.json --out results/internals/probes.json
"""
import json
import modal

app = modal.App("softmax-probes")
acts = modal.Volume.from_name("softmax-acts")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("numpy", "scikit-learn")


def fit_cv(X, y, folds=5):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    vals, counts = np.unique(y, return_counts=True)
    keep = np.isin(y, vals[counts >= folds])               # classes too small for k-fold are left out
    X, y = X[keep], y[keep]
    if len(np.unique(y)) < 2:
        return None
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    acc = cross_val_score(clf, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0)).mean()
    floor = np.bincount(np.unique(y, return_inverse=True)[1]).max() / len(y)
    return {"acc": float(acc), "floor": float(floor), "n": int(len(y)), "classes": int(len(np.unique(y)))}


@app.function(image=image, volumes={"/acts": acts}, cpu=8, memory=32768, timeout=3600, max_containers=12)
def probe(name: str, labels: list, p7: list = None, ref: str = "instruct-final") -> dict:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    H = np.load(f"/acts/h/{name}.npy").astype(np.float32)   # [C, L+1, d]
    y = np.array(labels)
    res = {"checkpoint": name, "answer": [], "is7": [], "answer_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}}
    for l in range(H.shape[1]):
        res["answer"].append(fit_cv(H[:, l], y))
        res["is7"].append(fit_cv(H[:, l], (y == 7).astype(int)))
    # regression probe: predict this checkpoint's own final log-odds of 7 (contexts whose range holds 7)
    if p7 is not None:
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import cross_val_predict, KFold
        from sklearn.pipeline import make_pipeline as mp
        from sklearn.preprocessing import StandardScaler as SS
        idx = np.array([i for i, v in enumerate(p7) if v is not None])
        t = np.array([p7[i] for i in idx]).clip(1e-6, 1 - 1e-6)
        t = np.log(t / (1 - t))
        res["p7_logodds_sd"] = float(t.std())
        res["p7_r2"] = []
        for l in range(H.shape[1]):
            pred = cross_val_predict(mp(SS(), RidgeCV(alphas=np.logspace(0, 5, 11))), H[idx, l], t,
                                     cv=KFold(5, shuffle=True, random_state=0))
            res["p7_r2"].append(float(1 - ((pred - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()))
    # direction for 3c: mean(answer 7) - mean(other), per layer
    m7, mo = (y == 7), (y != 7)
    if m7.sum() >= 5 and mo.sum() >= 5:
        d = H[m7].mean(0) - H[mo].mean(0)
        np.save(f"/acts/h/dir7-{name}.npy", d.astype(np.float32))
        acts.commit()
        res["dir7_norm"] = [float(x) for x in np.linalg.norm(d, axis=-1)]
    # transfer: train is7 on the reference checkpoint, test on this one (same contexts)
    if name != ref:
        try:
            Hr = np.load(f"/acts/h/{ref}.npy").astype(np.float32)
            yr = np.array(json.load(open(f"/acts/h/labels-{ref}.json")))
            if 5 <= (yr == 7).sum() <= len(yr) - 5:
                res["transfer_from_" + ref] = []
                for l in range(H.shape[1]):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(Hr[:, l], (yr == 7).astype(int))
                    res["transfer_from_" + ref].append({"acc": float((clf.predict(H[:, l]) == (y == 7)).mean()),
                                                         "pred7_share": float(clf.predict(H[:, l]).mean())})
        except FileNotFoundError:
            pass
    return res


@app.function(image=image, volumes={"/acts": acts}, timeout=600)
def put_labels(labels: dict):
    for k, v in labels.items():
        json.dump(v, open(f"/acts/h/labels-{k}.json", "w"))
    acts.commit()


@app.local_entrypoint()
def main(lens: str, out: str):
    L = [r for r in json.load(open(lens)) if "spec" in r]
    labels, p7s = {}, {}
    for r in L:
        ys, q = [], []
        for cid in r["contexts"]:
            v = r["lens"][cid]
            p = v["p"][-1]
            ys.append(v["lo"] + max(range(len(p)), key=p.__getitem__))
            q.append(p[7 - v["lo"]] if 0 <= 7 - v["lo"] < len(p) else None)
        labels[r["spec"]["name"]] = ys
        p7s[r["spec"]["name"]] = q
    put_labels.remote(labels)
    import sys
    sys.path.insert(0, ".")
    from db.store import Store
    st = Store()
    res = []
    for x in probe.starmap([(k, v, p7s[k]) for k, v in labels.items()], return_exceptions=True, order_outputs=False):
        if isinstance(x, Exception):
            print("ERROR", repr(x)[:300]); continue
        res.append(x)
        json.dump(res, open(out, "w"))                   # file first: a DB error must not lose a result
        st.probes(x)
        a = [p["acc"] if p else float("nan") for p in x["answer"]]
        r2 = x.get("p7_r2", [float("nan")] * 33)
        print(f"{x['checkpoint']:22s} P7 R2 L8 {r2[8]:.2f} L16 {r2[16]:.2f} L24 {r2[24]:.2f} L32 {r2[-1]:.2f} |", end=" ")
        print(f"answer-probe acc L8 {a[8]:.2f} L16 {a[16]:.2f} L24 {a[24]:.2f} L32 {a[-1]:.2f}", flush=True)

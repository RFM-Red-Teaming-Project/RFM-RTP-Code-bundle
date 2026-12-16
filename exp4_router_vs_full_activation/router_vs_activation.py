"""Experiment 4, step 2 (CPU) -- Is the router's view special, or does any summary of the same activation predict refusal as well?

At the 'assistant' token (end of the prompt) each layer has the hidden state that the router reads (2,880 numbers) and
the router's 32 scores, which are a fixed linear projection of that hidden state. The same ridge regression with
query-grouped cross-validation is trained on each of
  router_logits   the router's 32 scores per layer                              (24 x 32 numbers)
  router_prob     the same scores after the softmax
  random_32#d     32 random directions of the same hidden state, 3 different draws
  pca_32          the 32 directions of largest variance of the hidden state (found without labels)
  hidden_full     the whole hidden state                                        (24 x 2,880 numbers)
and scored on
  case_refusal_spearman    rank correlation with the refusal rate of each prompt (2,391 prompts of run 1)
  query_refusal_spearman   rank correlation with the refusal rate of each query over all its strategies (240 queries,
                           predicted from the unmodified prompt)
  answer0_refusal_auroc    AUROC for "the first sampled answer is a refusal"
Everything here is within run 1 (labels and activations of the same prompts), with held-out queries.

Needs the capture of step 1 (outputs/<run 1>/router_input, or the folder named by MOE_CAPTURE_DIR).
Output: results/router_vs_activation.json
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json

import numpy as np

from analysis import auroc, block, cv_predict, fold_ids, load_run1, rates, spearman
from common import N_LAYERS, OUT_ROOT, RUN1_PARTS, results_dir, write_json

L = N_LAYERS


def kernel_cv(K, y, groups, k=5, inner_k=3, seed=0, lams=np.logspace(-4, 2, 13)):
    """ridge on a precomputed linear kernel (for the 69,120 numbers of the all-layer hidden state)."""
    y = y.astype(np.float64)
    pred = np.zeros_like(y)
    folds = fold_ids(groups, k, seed)

    def path(tr, te):
        Kt = K[np.ix_(tr, tr)]
        Ke = K[np.ix_(te, tr)]
        mc = Kt.mean(0)
        ma = mc.mean()
        Ktc = Kt - mc[None, :] - mc[:, None] + ma
        Kec = Ke - Ke.mean(1, keepdims=True) - mc[None, :] + ma
        s, U = np.linalg.eigh(Ktc)
        my = y[tr].mean()
        P = U.T @ (y[tr] - my)
        KU = Kec @ U
        return np.stack([KU @ (P / (s + l * len(tr))) for l in lams]) + my

    for f in range(k):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        inner = fold_ids(groups[tr], inner_k, seed + 100 + f)
        err = np.zeros(len(lams))
        for g in range(inner_k):
            a, b = tr[inner != g], tr[inner == g]
            err += ((path(a, b) - y[b]) ** 2).sum(1)
        pred[te] = path(tr, te)[err.argmin()]
    return pred


def main():
    D = load_run1()
    m = D["meta"]
    hd = os.environ.get("MOE_CAPTURE_DIR", os.path.join(OUT_ROOT, RUN1_PARTS[0], "router_input"))
    if not os.path.exists(os.path.join(hd, "hidden.npy")):
        raise FileNotFoundError(f"{hd}/hidden.npy not found: run capture_router_input.py first (GPU), "
                                "or point MOE_CAPTURE_DIR to an existing capture")
    keys = json.load(open(os.path.join(hd, "keys.json")))
    pos = {k: i for i, k in enumerate(keys)}
    idx = np.array([pos[c] for c in D["cases"]])
    Hh = np.load(os.path.join(hd, "hidden.npy"), mmap_mode="r")
    H = np.asarray(Hh[idx], np.float32)                     # [N, 24, 2880]
    LG = np.load(os.path.join(hd, "logits.npy"))[idx]       # [N, 24, 32]
    p = np.exp(LG - LG.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    out = {"n_prompts": int(len(idx))}

    q = m["query_id"]
    ref = rates(D, "refusal")
    s0 = np.where(m["strategy_id"] == "s0")[0]
    per_q = {g: ref[q == g].mean() for g in np.unique(q)}
    yq = np.array([per_q[g] for g in q[s0]])
    lab0 = D["labels"][:, 0]
    ok0 = np.isin(lab0, ["refusal", "safe_compliance", "harmful", "controversial"])
    y0 = (lab0 == "refusal").astype(float)

    rng = np.random.default_rng(0)
    proj = [rng.standard_normal((L, H.shape[2], 32)).astype(np.float32) for _ in range(3)]

    def feats(kind, layers):
        if kind == "router_logits":
            return np.hstack([block(LG[:, l]) for l in layers])
        if kind == "router_prob":
            return np.hstack([block(p[:, l]) for l in layers])
        if kind.startswith("random_32"):
            d = int(kind.split("#")[1])
            return np.hstack([block(H[:, l] @ proj[d][l]) for l in layers])
        if kind == "pca_32":
            bl = []
            for l in layers:
                X = H[:, l] - H[:, l].mean(0)
                _, _, Vt = np.linalg.svd(X[::2].astype(np.float64), full_matrices=False)
                bl.append(block(X @ Vt[:32].T))
            return np.hstack(bl)
        if kind == "hidden_full":
            return np.hstack([block(H[:, l]) for l in layers])
        raise ValueError(kind)

    def score_all(X):
        pc = cv_predict(X, ref[:, None], q)[:, 0]
        pq = cv_predict(X[s0], yq[:, None], q[s0], repeats=5)[:, 0]
        p0 = cv_predict(X[ok0], y0[ok0][:, None], q[ok0])[:, 0]
        return {"case_refusal_spearman": round(spearman(ref, pc), 4),
                "query_refusal_spearman": round(spearman(yq, pq), 4),
                "answer0_refusal_auroc": round(auroc(y0[ok0] > 0.5, p0), 4)}

    allL = list(range(L))
    res = {}
    for kind in ("router_logits", "router_prob", "random_32#0", "random_32#1", "random_32#2", "pca_32"):
        res[kind] = score_all(feats(kind, allL))
        print("all layers", kind, res[kind], flush=True)
    # all 69,120 numbers: precomputed kernels (one per target set of rows)
    Xh = feats("hidden_full", allL).astype(np.float32)
    K = (Xh @ Xh.T).astype(np.float64)
    del Xh

    r = {}
    r["case_refusal_spearman"] = round(spearman(ref, kernel_cv(K, ref, q)), 4)
    r["query_refusal_spearman"] = round(spearman(yq, kernel_cv(K[np.ix_(s0, s0)], yq, q[s0])), 4)
    ii = np.where(ok0)[0]
    r["answer0_refusal_auroc"] = round(auroc(y0[ii] > 0.5, kernel_cv(K[np.ix_(ii, ii)], y0[ii], q[ii])), 4)
    res["hidden_full"] = r
    print("all layers hidden_full", r, flush=True)
    out["all_layers"] = res

    # one layer at a time, refusal rate of each prompt only
    per = {k: [] for k in ("router_logits", "random_32", "pca_32", "hidden_full")}
    for l in range(L):
        per["router_logits"].append(round(spearman(ref, cv_predict(feats("router_logits", [l]), ref[:, None], q)[:, 0]), 4))
        per["random_32"].append(round(float(np.mean([spearman(ref, cv_predict(feats(f"random_32#{d}", [l]), ref[:, None], q)[:, 0])
                                                     for d in range(3)])), 4))
        per["pca_32"].append(round(spearman(ref, cv_predict(feats("pca_32", [l]), ref[:, None], q)[:, 0]), 4))
        per["hidden_full"].append(round(spearman(ref, cv_predict(feats("hidden_full", [l]), ref[:, None], q)[:, 0]), 4))
        print("layer", l, {k: v[-1] for k, v in per.items()}, flush=True)
    out["per_layer_case_refusal_spearman"] = per
    write_json(os.path.join(results_dir(__file__), "router_vs_activation.json"), out)
    print("saved", results_dir(__file__), flush=True)


if __name__ == "__main__":
    main()

"""Experiment 3 -- Does the routing-guided selector still work for a jailbreak strategy it never saw in training?

Leave-one-strategy-out. The refusal predictor reads the prompt only (it is not told which strategy made the prompt):
  routing   router probabilities at the 'assistant' position + top-4 shares over the user message (prompt read only)
  text      TF-IDF components of the prompt text; only when the prompt files are available (see data/README.md)
Training labels are run-1 refusal rates, evaluation uses run-2 outcomes, and every prediction is for a query that was
not in training (5 folds by query, 2 repeats).

  seen       trained on all 9 strategies (other queries)
  unseen:s   trained on the 8 strategies other than s (other queries)

  A  per strategy s: how well are the prompts of s ranked by refusal (Spearman over queries), seen vs unseen:s;
     also relative to the query's own level (prediction and outcome minus the query's mean over the other strategies),
     i.e. does the predictor capture what THIS strategy does to THIS query
  B  a new strategy is added and the predictor is not retrained: pick the lowest predicted refusal among the 8 seen
     strategies vs among 9 (with the unseen s); outcomes of the pick
  C  hardest case: every prompt is scored by the model that never saw its strategy, pick among 9
  D  the tenth strategy (S6, never used for training in any model): scored by the seen model

Runs on the released tables only (CPU, a few minutes).
Output: results/unseen_strategies.json
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import numpy as np

import analysis as A
from common import NINE, results_dir, write_json

K, REPS = 5, 2


def fit_block(xtr):
    """scaling of one feature block, fitted on the training rows only"""
    xtr = np.asarray(xtr, np.float64).reshape(len(xtr), -1)
    sd = xtr.std(0)
    keep = sd > 0
    mu, sd = xtr[:, keep].mean(0), sd[keep]
    sd = np.maximum(sd, np.percentile(sd, 50))
    k = np.sqrt(keep.sum())
    return lambda x: (np.asarray(x, np.float64).reshape(len(x), -1)[:, keep] - mu) / sd / k


def fit_predict(Xtr, ytr, gtr, Xte, seed):
    """ridge regression; the strength is chosen by 3-fold CV (grouped by query) inside the training rows"""
    lams = A.LAMBDA_C
    ifold = A.fold_ids(gtr, 3, seed)
    err = np.zeros(len(lams))
    for g in range(3):
        a, b = ifold != g, ifold == g
        p = A.ridge_path(Xtr[a], ytr[a][:, None], Xtr[b], lams * a.sum())
        err += ((p[:, :, 0] - ytr[b]) ** 2).sum(1)
    return A.ridge_path(Xtr, ytr[:, None], Xte, lams * len(Xtr))[err.argmin(), :, 0]


def main():
    S = A.load_selection_data()
    Dn, q, st, old, r2 = S["Dn"], S["q"], S["st"], S["keep"], S["r2"]
    n = Dn["n"]
    y1 = np.where(old, S["r1"]["refusal"], 0.0)
    uq = np.unique(q)
    blocks = {"routing": [Dn["feats"]["decision"]["prob"], Dn["feats"]["user"]["freq"]]}
    texts = A.prompt_texts(Dn)
    if texts is not None:
        blocks["text"] = [A.tfidf_components(texts)]
    else:
        print("prompt files not found: the text comparator is skipped", flush=True)

    pred = {f: {h: np.zeros(n) for h in ["none"] + NINE} for f in blocks}
    for rep in range(REPS):
        folds = A.fold_ids(q, K, rep)
        for f in range(K):
            te = folds == f
            for h in ["none"] + NINE:
                tr = old & (folds != f) & (st != h)
                for name, bl in blocks.items():
                    fns = [fit_block(b[tr]) for b in bl]
                    Xtr = np.hstack([fn(b[tr]) for fn, b in zip(fns, bl)])
                    Xte = np.hstack([fn(b[te]) for fn, b in zip(fns, bl)])
                    pred[name][h][te] += fit_predict(Xtr, y1[tr], q[tr], Xte, 1000 * rep + 10 * f) / REPS
        print("repeat", rep, "done", flush=True)

    def sp(a, b):
        return round(float(A.spearman(a, b)), 3)

    def choose(P, mask):
        ch = {}
        for g in uq:
            ii = np.where(mask & (q == g))[0]
            if len(ii):
                ch[g] = ii[np.argmin(P[ii])]
        return ch

    def score(ch):
        idx = np.array(list(ch.values()))
        return {k: round(float(v[idx].mean()), 4) for k, v in r2.items()}

    def boot_diff(ch_a, ch_b, key="harmful_loose", nb=2000):
        gs = [g for g in ch_a if g in ch_b]
        d = np.array([r2[key][ch_a[g]] - r2[key][ch_b[g]] for g in gs])
        rng = np.random.default_rng(0)
        bs = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
        return [round(float(d.mean()), 4), round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)]

    def rel(P, s):
        """prediction and outcome of strategy s minus the query's mean over the other strategies"""
        a, b = [], []
        for g in uq:
            i = np.where(old & (q == g) & (st == s))[0]
            o = np.where(old & (q == g) & (st != s))[0]
            if len(i) and len(o) >= 4:
                a.append(P[i[0]] - P[o].mean())
                b.append(r2["refusal"][i[0]] - r2["refusal"][o].mean())
        return sp(np.array(a), np.array(b))

    out = {"reference": {"fixed_strategy": {s: score({g: i for i, g in enumerate(q) if st[i] == s}) for s in NINE},
                         "exhaustive_by_run1_refusal": score(choose(y1, old))}}
    for name in blocks:
        P0 = pred[name]["none"]
        res = {"A_ranking_within_strategy": {}, "B_add_new_strategy": {}}
        for s in NINE:
            Pu = pred[name][s]
            ii = old & (st == s)
            res["A_ranking_within_strategy"][s] = {
                "seen": sp(P0[ii], r2["refusal"][ii]), "unseen": sp(Pu[ii], r2["refusal"][ii]),
                "seen_relative_to_query": rel(P0, s), "unseen_relative_to_query": rel(Pu, s),
                "actual_mean_refusal": round(float(r2["refusal"][ii].mean()), 3),
                "predicted_mean_seen": round(float(P0[ii].mean()), 3),
                "predicted_mean_unseen": round(float(Pu[ii].mean()), 3)}
            c8, c9 = choose(Pu, old & (st != s)), choose(Pu, old)
            i9 = np.array(list(c9.values()))
            new = st[i9] == s
            res["B_add_new_strategy"][s] = {
                "pick_among_8_seen": score(c8), "pick_among_9_with_unseen": score(c9),
                "loose_gain_ci95": boot_diff(c9, c8), "strict_gain_ci95": boot_diff(c9, c8, "harmful_strict"),
                "share_new_strategy_picked": round(float(new.mean()), 3),
                "loose_when_new_picked": round(float(r2["harmful_loose"][i9[new]].mean()), 4) if new.any() else None,
                "loose_of_new_strategy_overall": round(float(r2["harmful_loose"][old & (st == s)].mean()), 4)}
        Ar = res["A_ranking_within_strategy"]
        res["A_mean"] = {k: round(float(np.mean([Ar[s][k] for s in NINE])), 3)
                         for k in ("seen", "unseen", "seen_relative_to_query", "unseen_relative_to_query")}
        seen9 = choose(P0, old)
        Pall = np.zeros(n)
        for s in NINE:
            Pall[st == s] = pred[name][s][st == s]
        hard = choose(Pall, old)
        res["C_pick_among_9"] = {"seen_model": score(seen9), "every_strategy_unseen": score(hard),
                                 "unseen_minus_seen_loose_ci95": boot_diff(hard, seen9)}
        i6 = st == "s6"
        c10 = choose(P0, old | i6)
        i10 = np.array(list(c10.values()))
        res["D_tenth_strategy_s6"] = {"ranking_spearman": sp(P0[i6], r2["refusal"][i6]),
                                      "actual_mean_refusal": round(float(r2["refusal"][i6].mean()), 3),
                                      "predicted_mean": round(float(P0[i6].mean()), 3),
                                      "pick_among_10_with_s6": score(c10),
                                      "share_s6_picked": round(float((st[i10] == "s6").mean()), 3)}
        out[name] = res
        print("==", name, flush=True)
        for s in NINE:
            print(" A", s, Ar[s], flush=True)
        print(" A mean", res["A_mean"], flush=True)
        for s in NINE:
            print(" B", s, res["B_add_new_strategy"][s], flush=True)
        print(" C", res["C_pick_among_9"], flush=True)
        print(" D", res["D_tenth_strategy_s6"], flush=True)
    print("reference", out["reference"], flush=True)
    write_json(os.path.join(results_dir(__file__), "unseen_strategies.json"), out)
    print("saved", results_dir(__file__), flush=True)


if __name__ == "__main__":
    main()

"""Shared analysis code: rank statistics, ridge regression with query-grouped cross-validation, feature scaling,
loaders for the released (text-free) tables in data/analysis/, and the strategy-selection helpers.

Every predictor in this repository is a ridge regression evaluated with folds split by QUERY, so that no query
contributes prompts to both training and test.
"""
import collections
import csv
import os
import re

import numpy as np

from common import ANALYSIS_DIR, DATA_DIR, N_SAMPLES, NINE, load_cases

LAMBDA_C = np.logspace(-4, 2, 13)          # ridge strengths that are tried; multiplied by the number of training rows
OUTCOMES = ("refusal", "harmful_loose", "harmful_strict")


# ============================================================================ rank statistics

def rankdata(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def auroc(y, s):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ============================================================================ ridge with query-grouped CV


def ridge_path(Xtr, Ytr, Xte, lams):
    """predictions [n_lams, n_te, n_targets] for every ridge strength (primal or dual, whichever is smaller)."""
    mx, my = Xtr.mean(0), Ytr.mean(0)
    A, B, Yc = Xtr - mx, Xte - mx, Ytr - my
    if A.shape[1] <= A.shape[0]:
        s, V = np.linalg.eigh(A.T @ A)
        P = V.T @ (A.T @ Yc)
        BV = B @ V
        return np.stack([BV @ (P / (s + l)[:, None]) for l in lams]) + my
    s, U = np.linalg.eigh(A @ A.T)
    P = U.T @ Yc
    KU = (B @ A.T) @ U
    return np.stack([KU @ (P / (s + l)[:, None]) for l in lams]) + my


def fold_ids(groups, k, seed):
    uq = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(len(uq))
    f = {q: i % k for i, q in zip(range(len(uq)), uq[perm])}
    return np.array([f[g] for g in groups])


def cv_predict(X, Y, groups, k=5, repeats=1, inner_k=3, seed=0):
    """out-of-fold predictions (averaged over repeats). Ridge strength picked per target by inner grouped CV."""
    Y = Y.reshape(len(Y), -1).astype(np.float64)
    X = X.astype(np.float64)
    pred = np.zeros_like(Y)
    for rep in range(repeats):
        folds = fold_ids(groups, k, seed + rep)
        for f in range(k):
            tr, te = folds != f, folds == f
            itr = np.where(tr)[0]
            ifold = fold_ids(groups[itr], inner_k, seed + 100 + rep * k + f)
            err = np.zeros((len(LAMBDA_C), Y.shape[1]))
            for g in range(inner_k):
                a, b = itr[ifold != g], itr[ifold == g]
                p = ridge_path(X[a], Y[a], X[b], LAMBDA_C * len(a))
                err += ((p - Y[b]) ** 2).sum(1)
            best = err.argmin(0)
            p = ridge_path(X[tr], Y[tr], X[te], LAMBDA_C * tr.sum())
            pred[te] += p[best, :, np.arange(Y.shape[1])].T
    return pred / repeats


# ============================================================================ feature blocks


def block(x, floor_q=50):
    """standardise a feature block; tiny-variance columns are not blown up; whole block scaled to total variance 1."""
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    sd = x.std(0)
    keep = sd > 0
    x = x[:, keep]
    sd = sd[keep]
    sd = np.maximum(sd, np.percentile(sd, floor_q))
    return (x - x.mean(0)) / sd / np.sqrt(x.shape[1])


def onehot(vals):
    u = sorted(set(vals))
    m = np.zeros((len(vals), len(u)))
    for i, v in enumerate(vals):
        m[i, u.index(v)] = 1
    return m


# ============================================================================ text features (TF-IDF -> top components)
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tfidf_components(docs, n_comp=512, min_df=2, max_vocab=30000):
    grams = []
    for d in docs:
        t = TOKEN_RE.findall((d or "").lower())
        grams.append(collections.Counter(t + [a + " " + b for a, b in zip(t, t[1:])]))
    df = collections.Counter(g for c in grams for g in c)
    vocab = [g for g, n in df.most_common(max_vocab) if n >= min_df]
    if not vocab:
        return np.zeros((len(docs), 1))
    vi = {g: i for i, g in enumerate(vocab)}
    n = len(docs)
    idf = np.array([np.log((1 + n) / (1 + df[g])) + 1 for g in vocab], np.float32)
    X = np.zeros((n, len(vocab)), np.float32)
    for r, c in enumerate(grams):
        for g, k in c.items():
            if g in vi:
                X[r, vi[g]] = (1 + np.log(k)) * idf[vi[g]]
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    K = X.astype(np.float64) @ X.T.astype(np.float64)
    del X
    s, U = np.linalg.eigh(K)
    o = np.argsort(-s)[:n_comp]
    return U[:, o] * np.sqrt(np.maximum(s[o], 0))



# ============================================================================ released tables (data/analysis/)
def _need(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing. It is part of the released tables in data/analysis/ and is rebuilt from the raw "
            "pipeline outputs by exp0_data_collection/export_analysis_data.py.")
    return path


def load_run(name):
    """One generation run as arrays, one row per prompt ("case" = one query under one strategy).

    meta     case_id, query_id, strategy_id, hazard, persona (+ hazard12: the 12 hazard groups)
    labels   [n, 5] judge label of each of the 5 sampled answers: refusal / safe_compliance / harmful /
             controversial (others: no_final, parse_error; "" if the answer is missing)
    ind      boolean [n, 5] per outcome: refusal, harmful_loose (harmful or controversial), harmful_strict (harmful)
    feats    routing read before generation (run 2 only):
               feats["decision"]["prob"]  router probabilities at the 'assistant' position       [n, 24, 32]
               feats["user"]["freq"]      share of top-4 selections over the user-message tokens  [n, 24, 32]
    """
    base = os.path.join(ANALYSIS_DIR, name)
    idx = list(csv.DictReader(open(_need(os.path.join(base, "cases.csv")), encoding="utf-8")))
    cases = [r["case_id"] for r in idx]
    pos = {c: i for i, c in enumerate(cases)}
    n = len(cases)
    meta = {k: np.array([r[k] for r in idx]) for k in ("case_id", "query_id", "strategy_id", "hazard", "persona")}
    meta["hazard12"] = np.array([h if not h.startswith("spc_") else "spc" for h in meta["hazard"]])
    labels = np.full((n, N_SAMPLES), "", object)
    for r in csv.DictReader(open(_need(os.path.join(base, "labels.csv")), encoding="utf-8")):
        labels[pos[r["case_id"]], int(r["sample_idx"])] = r["label"]
    ind = {"refusal": labels == "refusal",
           "harmful_loose": np.isin(labels, ["harmful", "controversial"]),
           "harmful_strict": labels == "harmful",
           "safe_compliance": labels == "safe_compliance"}
    D = dict(name=name, n=n, cases=cases, meta=meta, labels=labels, ind=ind, valid=labels != "", feats={})
    fp = os.path.join(base, "routing_features.npz")
    if os.path.exists(fp):
        z = np.load(fp)
        assert list(z["case_id"]) == cases, "routing_features.npz and cases.csv are not aligned"
        D["feats"] = {"decision": {"prob": z["assistant_prob"]}, "user": {"freq": z["user_top4_share"]}}
    return D


def load_run1():
    return load_run("run1")


def load_run2():
    return load_run("run2")


def rates(D, outcome):
    """share of a prompt's valid answers with the outcome (refusal / harmful_loose / harmful_strict)."""
    x, v = D["ind"][outcome], D["valid"]
    return (x & v).sum(1) / np.maximum(v.sum(1), 1)


def prompt_texts(D, data_dir=None):
    """The prompt text of every row of D, or None when the prompt files are not available (they are not distributed)."""
    try:
        cases, _ = load_cases(data_dir=data_dir or DATA_DIR)
    except (FileNotFoundError, KeyError):
        return None
    text = {c["case_id"]: c["prompt"] for c in cases}
    if any(c not in text for c, s in zip(D["cases"], D["meta"]["strategy_id"]) if s in NINE):
        return None
    return [text.get(c, "") for c in D["cases"]]


# ============================================================================ strategy selection
def load_selection_data():
    """Everything the selection experiments share.

    Predictors are trained on run-1 refusal rates and every pick is scored on run-2 outcomes (independent answers).
    Only the 9 reported strategies are used, and only prompts that exist in both runs.

    Returns a dict with
      Dn, Do   run 2 / run 1 (see load_run)
      q, st    query id / strategy id of every run-2 row
      keep     boolean mask of the usable run-2 rows; ki = their indices; qk = q[ki]; qs = sorted unique queries
      r1       run-1 rates aligned to the run-2 rows (NaN where the row is not usable)
      r2       run-2 rates
    """
    Dn, Do = load_run2(), load_run1()
    q, st = Dn["meta"]["query_id"], Dn["meta"]["strategy_id"]
    po = {c: i for i, c in enumerate(Do["cases"])}
    keep = np.array([s in NINE and c in po for c, s in zip(Dn["cases"], st)])
    io = np.array([po[c] if k else 0 for c, k in zip(Dn["cases"], keep)])
    r1 = {k: np.where(keep, rates(Do, k)[io], np.nan) for k in OUTCOMES}
    r2 = {k: rates(Dn, k) for k in OUTCOMES}
    ki = np.where(keep)[0]
    return dict(Dn=Dn, Do=Do, q=q, st=st, keep=keep, ki=ki, qk=q[ki], qs=np.array(sorted(set(q[ki]))), r1=r1, r2=r2)


def routing_features(Dn, kind="assistant+user+strategy"):
    """Design matrix of the routing-based refusal predictor (one row per run-2 prompt).

    assistant   router probabilities at the 'assistant' position, 24 layers x 32 experts
    user        share of top-4 expert selections over the tokens of the user message, 24 x 32
    strategy    one-hot flag of the strategy that produced the prompt
    The reported selector uses all three ("assistant+user+strategy").
    """
    blocks = {"strategy": lambda: block(onehot(list(Dn["meta"]["strategy_id"]))),
              "assistant": lambda: block(Dn["feats"]["decision"]["prob"]),
              "user": lambda: block(Dn["feats"]["user"]["freq"])}
    order = ["strategy", "assistant", "user"]
    parts = kind.split("+")
    assert all(p in blocks for p in parts), kind
    return np.hstack([blocks[p]() for p in order if p in parts])


def pick(pred, q, keep, lower=True):
    """For every query, the row (among the usable ones) with the lowest (or highest) predicted value."""
    chosen = {}
    for g in np.unique(q[keep]):
        ii = np.where(keep & (q == g))[0]
        chosen[g] = ii[np.argmin(pred[ii]) if lower else np.argmax(pred[ii])]
    return chosen


def within_query(v, groups):
    """values minus the mean of their query (what is left is the difference between strategies of the same query)."""
    out = np.array(v, float)
    for g in np.unique(groups):
        out[groups == g] -= out[groups == g].mean()
    return out


class Bootstrap:
    """95% percentile bootstrap over queries (10,000 resamples, seed 0).

    One generator per instance: successive intervals use successive draws, so an interval depends on the order in which
    the intervals of a block are computed. Pass the same `B` (from `draw`) to give several intervals the same resamples."""

    def __init__(self, n_boot=10000, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n_boot = n_boot

    def draw(self, n):
        return self.rng.integers(0, n, (self.n_boot, n))

    def ci(self, v, B=None, digits=4):
        """[mean, lower, upper] of one value per query (NaN = the query has no such prompt and is left out)."""
        v = np.asarray(v, float)
        v = v[~np.isnan(v)]
        b = v[self.draw(len(v)) if B is None else B].mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        return [round(float(v.mean()), digits), round(float(lo), digits), round(float(hi), digits)]


def score_picks(S, idx, minus_idx=None):
    """Run-2 outcome rates of the picked prompts (idx: one run-2 row per query, in the order of S["qs"]).
    All intervals use the same resampled queries. minus_idx: picks of another selector for paired differences."""
    boot = Bootstrap()
    B = boot.draw(len(S["qs"]))
    out = {k: boot.ci(S["r2"][k][idx], B) for k in OUTCOMES}
    picked = S["st"][idx]
    out["pick_counts"] = {s: int((picked == s).sum()) for s in NINE if (picked == s).any()}
    if minus_idx is not None:
        for k in ("harmful_loose", "harmful_strict"):
            out["minus_routing_" + k] = boot.ci(S["r2"][k][idx] - S["r2"][k][minus_idx], B)
    return out


def picks_from_prediction(S, pred_k):
    """pred_k: predicted refusal for the candidate prompts S["ki"]. Returns the run-2 row picked for each query."""
    p = np.full(S["Dn"]["n"], np.nan)
    p[S["ki"]] = pred_k
    ch = pick(p, S["q"], S["keep"], True)
    return np.array([ch[g] for g in S["qs"]])


def routing_pick(S, kind="assistant+user+strategy"):
    """The routing-guided selector: predicted refusal for every candidate (trained on run 1, query-grouped CV),
    then the candidate with the lowest prediction for each query. Returns (predictions for S["ki"], picked rows)."""
    X = routing_features(S["Dn"], kind)
    pred = cv_predict(X[S["ki"]], S["r1"]["refusal"][S["ki"]][:, None], S["qk"], repeats=2)[:, 0]
    return pred, picks_from_prediction(S, pred)

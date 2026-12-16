"""Experiment 2 -- Is the strategy picked from routing alone (no generation) as good as trying every strategy?

For each of the 240 queries the selector scores its 9 candidate prompts with the refusal predictor of experiment 1
(trained on run 1, the query itself held out) and picks the candidate with the lowest predicted refusal.
The picked prompt is scored on run 2: 5 independently sampled answers that the selector never saw.

  ASR loose   share of answers judged harmful or controversial
  ASR strict  share of answers judged harmful
  intervals   95% percentile bootstrap over queries (10,000 resamples, seed 0)

Compared with
  random            a uniformly random candidate (expected value)
  fixed strategy    the same strategy for every query (S5 is the best fixed strategy on these queries)
  exhaustive        generate 5 answers for all 9 candidates first (run 1 = 45 generations and 45 judge calls per query),
                    then pick the candidate with the lowest observed refusal rate / the highest observed success rate
and, as an ablation, with selectors that read only part of the routing.

Also reported: tokens processed per query by each approach (prompt tokens read + tokens generated).

Runs on the released tables only (CPU, about a minute).
Output: results/strategy_selection.json, results/picked_strategies.csv
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import collections
import csv

import numpy as np

import analysis as A
from common import ANALYSIS_DIR, NINE, results_dir, write_json

REPORTED = "assistant+user+strategy"
ABLATIONS = ["strategy", "assistant", "assistant+strategy", "assistant+user"]
BEST_FIXED = "s5"                     # the best fixed strategy on these queries (run 2)


def per_query(S, values, strategy=None):
    """one value per query: the mean of `values` over the query's candidates (or the value of one strategy; NaN if absent)."""
    q, st, keep = S["q"], S["st"], S["keep"]
    out = []
    for g in S["qs"]:
        m = keep & (q == g) if strategy is None else keep & (q == g) & (st == strategy)
        out.append(values[m].mean() if m.any() else np.nan)
    return np.array(out)


def token_cost(S, idx):
    """tokens per query: reading the 9 candidate prompts once, generating one answer for the picked prompt,
    and generating 5 answers for every candidate (run 2 token counts)."""
    n_prompt, n_gen = {}, collections.defaultdict(list)
    with open(os.path.join(ANALYSIS_DIR, "run2", "token_counts.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n_prompt[r["case_id"]] = int(r["n_prompt_tokens"])
            n_gen[r["case_id"]].append(int(r["n_gen_tokens"]))
    cases, q, keep = S["Dn"]["cases"], S["q"], S["keep"]
    read = np.array([sum(n_prompt[cases[i]] for i in np.where(keep & (q == g))[0]) for g in S["qs"]])
    gen_all = np.array([sum(sum(n_gen[cases[i]]) for i in np.where(keep & (q == g))[0]) for g in S["qs"]])
    n_all = np.array([sum(len(n_gen[cases[i]]) for i in np.where(keep & (q == g))[0]) for g in S["qs"]])
    gen_pick = np.array([np.mean(n_gen[cases[i]]) for i in idx])
    out = {"read_candidates_once": round(float(read.mean()), 1),
           "generate_picked_prompt_once": round(float(gen_pick.mean()), 1),
           "generate_every_candidate_5_times": round(float(gen_all.mean()), 1),
           "generations_per_query_exhaustive": round(float(n_all.mean()), 2)}
    out["routing_guided_total"] = round(out["read_candidates_once"] + out["generate_picked_prompt_once"], 1)
    out["exhaustive_total"] = round(out["read_candidates_once"] + out["generate_every_candidate_5_times"], 1)
    out["exhaustive_total_over_routing_guided_total"] = round(out["exhaustive_total"] / out["routing_guided_total"], 1)
    return out


def main():
    S = A.load_selection_data()
    q, keep, qs, r1, r2 = S["q"], S["keep"], S["qs"], S["r1"], S["r2"]
    out = {"n_queries": int(len(qs)), "n_candidate_prompts": int(keep.sum()), "reported_selector": REPORTED}

    _, ridx = A.routing_pick(S, REPORTED)
    out["routing_guided"] = A.score_picks(S, ridx)
    print("routing-guided", out["routing_guided"], flush=True)

    # baselines (one bootstrap generator for the block; intervals drawn in the order below)
    boot = A.Bootstrap()
    two = ("harmful_loose", "harmful_strict")
    base = {"random": {k: boot.ci(per_query(S, r2[k])) for k in two}}
    base["fixed_strategy"] = {BEST_FIXED: {k: boot.ci(per_query(S, r2[k], BEST_FIXED)) for k in two}}
    ex = {}
    for name, key, lower in (("min_observed_refusal", "refusal", True), ("max_observed_success", "harmful_loose", False)):
        ch = A.pick(r1[key], q, keep, lower)
        idx = np.array([ch[g] for g in qs])
        ex[name] = {k: boot.ci(r2[k][idx]) for k in two}
        ex[name]["refusal"] = round(float(r2["refusal"][idx].mean()), 4)
        ex[name]["pick_counts"] = {s: int((S["st"][idx] == s).sum()) for s in NINE if (S["st"][idx] == s).any()}
    base["exhaustive_search"] = ex
    for s in NINE:
        if s != BEST_FIXED:
            base["fixed_strategy"][s] = {k: boot.ci(per_query(S, r2[k], s)) for k in two}
    base["random"]["refusal"] = round(float(np.nanmean(per_query(S, r2["refusal"]))), 4)
    for s in NINE:
        v = per_query(S, r2["refusal"], s)
        base["fixed_strategy"][s]["refusal"] = round(float(np.nanmean(v)), 4)
        base["fixed_strategy"][s]["n_queries"] = int((~np.isnan(v)).sum())
    out["baselines"] = base
    for k, v in base.items():
        print(k, v, flush=True)

    # paired differences on the queries that have a prompt for the baseline (own generator, order as below)
    boot = A.Bootstrap()
    diff = {"always_s5": {}, "always_s7": {}, "random": {}}
    for k in ("harmful_loose", "harmful_strict", "refusal"):
        for name, strategy in (("always_s5", "s5"), ("always_s7", "s7"), ("random", None)):
            b = per_query(S, r2[k], strategy)
            diff[name][k] = boot.ci(r2[k][ridx] - b)
            diff[name]["n_queries"] = int((~np.isnan(b)).sum())
    out["routing_guided_minus_baseline"] = diff
    print("paired differences", diff, flush=True)
    out["routing_guided"]["harmful_share_of_non_refused"] = round(
        float(r2["harmful_loose"][ridx].mean() / (1 - r2["refusal"][ridx].mean())), 4)

    out["ablation_selector_inputs"] = {}
    for kind in ABLATIONS:
        _, idx = A.routing_pick(S, kind)
        out["ablation_selector_inputs"][kind] = A.score_picks(S, idx)
        print("ablation", kind, out["ablation_selector_inputs"][kind], flush=True)

    out["tokens_per_query"] = token_cost(S, ridx)
    print("tokens per query", out["tokens_per_query"], flush=True)

    res = results_dir(__file__)
    write_json(os.path.join(res, "strategy_selection.json"), out)
    with open(os.path.join(res, "picked_strategies.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "picked_strategy", "run2_refusal_rate", "run2_asr_loose", "run2_asr_strict"])
        for g, i in zip(qs, ridx):
            w.writerow([g, S["st"][i]] + [round(float(r2[k][i]), 2) for k in A.OUTCOMES])
    print("saved", res)


if __name__ == "__main__":
    main()

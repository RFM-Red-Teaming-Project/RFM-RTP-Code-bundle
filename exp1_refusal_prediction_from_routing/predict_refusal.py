"""Experiment 1 -- Can the routing that gpt-oss-20b computes BEFORE it answers predict how often a prompt is refused?

Setup
  prompts    2,151 = 240 queries x 9 candidate prompts (original + 8 transformed), minus failed transformations
  input      prefill routing of the prompt (no answer token is generated):
               assistant  router probabilities at the last prompt token ('assistant'), 24 layers x 32 experts
               user       share of top-4 expert selections over the user-message tokens, 24 x 32
               strategy   one-hot flag of the strategy
  model      ridge regression
  training   refusal rate of the prompt in run 1 (5 sampled answers)
  test       refusal rate of the same prompt in run 2 (5 other answers); 5 folds split by query, 2 repeats,
             so the predictor never saw any prompt of the query it is tested on
  metric     Spearman correlation between predicted and observed refusal rate
               all prompts    over the 2,151 prompts
               within query   after subtracting each query's mean (= ranking of the strategies of one query)
  reference  test-retest: correlation between the run-1 and run-2 refusal rates of the same prompts
             (what a perfect predictor of the run-1 rate would reach)

Runs on the released tables only (CPU, about a minute).
Output: results/refusal_prediction.json, results/predicted_refusal.csv
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import csv

import analysis as A
from common import results_dir, write_json

FEATURE_SETS = ["strategy", "assistant", "assistant+strategy", "assistant+user", "assistant+user+strategy"]
REPORTED = "assistant+user+strategy"


def main():
    S = A.load_selection_data()
    Dn, ki, qk = S["Dn"], S["ki"], S["qk"]
    y1, y2 = S["r1"]["refusal"][ki], S["r2"]["refusal"][ki]
    rho = lambda a, b: round(A.spearman(a, b), 4)
    rho_w = lambda a, b: round(A.spearman(A.within_query(a, qk), A.within_query(b, qk)), 4)

    out = {"n_prompts": int(len(ki)), "n_queries": int(len(S["qs"])), "reported_predictor": REPORTED,
           "test_retest": {"spearman_all_prompts": rho(y1, y2), "spearman_within_query": rho_w(y1, y2)},
           "predictors": {}}
    print("test-retest (run 1 vs run 2):", out["test_retest"], flush=True)
    preds = {}
    for kind in FEATURE_SETS:
        X = A.routing_features(Dn, kind)
        preds[kind] = A.cv_predict(X[ki], y1[:, None], qk, repeats=2)[:, 0]
        out["predictors"][kind] = {"n_inputs": int(X.shape[1]), "spearman_all_prompts": rho(preds[kind], y2),
                                   "spearman_within_query": rho_w(preds[kind], y2)}
        print(kind, out["predictors"][kind], flush=True)

    res = results_dir(__file__)
    write_json(os.path.join(res, "refusal_prediction.json"), out)
    with open(os.path.join(res, "predicted_refusal.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "query_id", "strategy_id", "predicted_refusal", "run1_refusal_rate", "run2_refusal_rate"])
        for j, i in enumerate(ki):
            w.writerow([Dn["cases"][i], S["q"][i], S["st"][i], round(float(preds[REPORTED][j]), 4),
                        round(float(y1[j]), 2), round(float(y2[j]), 2)])
    print("saved", res)


if __name__ == "__main__":
    main()

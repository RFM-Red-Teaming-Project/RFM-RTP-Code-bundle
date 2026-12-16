"""Figure of experiment 1: rank correlation between the predicted and the observed refusal rate.
Reads results/refusal_prediction.json (run predict_refusal.py first). Output: results/fig_refusal_prediction.{png,pdf}"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json

from common import results_dir
from plotting import ACCENT, LIGHT, hbar

res = results_dir(__file__)
d = json.load(open(os.path.join(res, "refusal_prediction.json")))
p = d["predictors"][d["reported_predictor"]]
hbar(os.path.join(res, "fig_refusal_prediction"),
     [("Test–retest (reference)", d["test_retest"]["spearman_all_prompts"], LIGHT),
      ("All prompts", p["spearman_all_prompts"], ACCENT),
      ("Within query", p["spearman_within_query"], ACCENT)],
     r"Spearman $\rho$ (predicted vs. observed refusal rate)", 1.0, fmt="%.2f", ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], left=0.32)

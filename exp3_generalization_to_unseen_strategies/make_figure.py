"""Figure of experiment 3: (a) refusal ranking with and without the strategy in training, (b) selection when an unseen
strategy (S5) is added to the candidates. Reads results/unseen_strategies.json. Output: results/fig_unseen_strategies.{png,pdf}"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json

from common import results_dir
from plotting import ACCENT, LIGHT, vbar_panels

res = results_dir(__file__)
r = json.load(open(os.path.join(res, "unseen_strategies.json")))["routing"]
b = r["B_add_new_strategy"]["s5"]
vbar_panels(os.path.join(res, "fig_unseen_strategies"), [
    dict(title="(a) Refusal ranking", ylabel=r"Spearman $\rho$", ymax=1.0, ticks=[0, 0.5, 1.0], fmt="%.2f",
         bars=[("All strategies\nin training", r["A_mean"]["seen"], LIGHT), ("Leave-one-\nstrategy-out", r["A_mean"]["unseen"], ACCENT)]),
    dict(title="(b) Selection with unseen S5", ylabel="Loose ASR (%)", ymax=32, ticks=[0, 10, 20, 30], fmt="%.1f%%",
         bars=[("Candidates\nwithout S5", 100 * b["pick_among_8_seen"]["harmful_loose"], LIGHT),
               ("+ unseen S5", 100 * b["pick_among_9_with_unseen"]["harmful_loose"], ACCENT)])])

"""Table of experiment 4: refusal ranking by representation. Reads results/router_vs_activation.json.
Output: results/table_router_vs_activation.{png,pdf,csv,tex}"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json

import numpy as np

from common import results_dir
from plotting import table

res = results_dir(__file__)
a = json.load(open(os.path.join(res, "router_vs_activation.json")))["all_layers"]
key = "case_refusal_spearman"
rnd = float(np.mean([a["random_32#%d" % d][key] for d in range(3)]))
rows = [["Router scores", "24 × 32", "%.2f" % a["router_logits"][key]],
        ["Random projections (mean of 3 draws)", "24 × 32", "%.2f" % rnd],
        ["Top-32 principal components", "24 × 32", "%.2f" % a["pca_32"][key]],
        ["Full activation", "24 × 2,880", "%.2f" % a["hidden_full"][key]]]
table(os.path.join(res, "table_router_vs_activation"), ["Representation", "Dim.", "Spearman ρ"], [(None, rows)], "lcc", [3.6, 1.6, 1.4],
      note="Refusal ranking by representation. Features are read at the 'assistant' token (2,391 prompts, held-out queries).")

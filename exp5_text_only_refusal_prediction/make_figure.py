"""Figure of experiment 5: loose ASR of the prompt picked by each refusal predictor.
Reads results/refusal_predictor.json. Output: results/fig_text_only_refusal_prediction.{png,pdf}"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json

from common import results_dir
from plotting import ACCENT, MID, hbar

res = results_dir(__file__)
d = json.load(open(os.path.join(res, "refusal_predictor.json")))
pct = lambda k: 100 * d[k]["harmful_loose"][0]
hbar(os.path.join(res, "fig_text_only_refusal_prediction"),
     [("Qwen3-4B, zero-shot", pct("qwen_zero_shot"), MID),
      ("Qwen3-4B, act. + LR", pct("qwen_frozen_ridge"), MID),
      ("Qwen3-4B, LoRA", pct("qwen_lora"), MID),
      ("gpt-oss-20b routing", pct("routing"), ACCENT)],
     "Loose ASR (%)", 35, ticks=[0, 10, 20, 30])

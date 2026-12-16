"""Experiment 6, step 3 (CPU) -- one table with every way of choosing a strategy.

Collects the results of experiment 2 (baselines, routing-guided selector, exhaustive search), experiment 5 (text-only
refusal predictors) and the query-only strategy classifier of this folder. All rows use the same 240 queries and the
same scoring (run-2 outcomes of the picked prompt; 95% bootstrap intervals over queries).
Bold = the best generation-free selector and every selector whose paired difference to it is not significant
(the 95% bootstrap interval of the difference includes 0).

Output: results/comparison_table.{png,pdf,csv,tex}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json

from common import ROOT, results_dir
from plotting import table

res = results_dir(__file__)
load = lambda *p: json.load(open(os.path.join(ROOT, *p)))
sel = load("exp2_strategy_selection_without_generation", "results", "strategy_selection.json")
ref = load("exp5_text_only_refusal_prediction", "results", "refusal_predictor.json")
cls = load("exp6_comparison_of_selection_methods", "results", "strategy_scores.json")

ci = lambda v: "%.1f [%.1f, %.1f]" % tuple(100 * x for x in v)
two = lambda d: [ci(d["harmful_loose"]), ci(d["harmful_strict"])]
b = sel["baselines"]
zero = cls["seeds"]["strategy_seed0.json"]["epochs"]["epoch0"]["pick_among_9"]
tuned = cls["seed_average_pick_among_9"]
ex = b["exhaustive_search"]
rng = lambda k: "%.1f – %.1f" % tuple(sorted(100 * ex[m][k][0] for m in ex))

groups = [
    ("Baselines", [["Random strategy", "–"] + two(b["random"]),
                   ["Fixed strategy (S5, best on average)", "–"] + two(b["fixed_strategy"]["s5"]),
                   ["Fixed strategy (S7)", "–"] + two(b["fixed_strategy"]["s7"])]),
    ("Qwen3-4B: name a strategy from the query", [
        ["Zero-shot", "query"] + two(zero),
        ["Fine-tuned on successful query–strategy pairs (without these 240 queries)", "query"] + two(tuned)]),
    ("Qwen3-4B: predict refusal for each candidate prompt", [
        ["Zero-shot (“will it refuse?”)", "prompt"] + two(ref["qwen_zero_shot"]),
        ["Activations + linear regression", "prompt"] + two(ref["qwen_frozen_ridge"]),
        ["LoRA fine-tuned", "prompt"] + two(ref["qwen_lora"])]),
    ("gpt-oss-20b (target) internals", [["Routing + linear regression (ours)", "prompt + internals"] + two(ref["routing"])]),
    ("Exhaustive search (45 generations per query)", [["Generate every candidate, then pick", "–", rng("harmful_loose"), rng("harmful_strict")]]),
]

# bold: routing-guided (best generation-free) and the selectors whose paired difference to it includes 0
bold = {(3, 0, 2), (3, 0, 3)}
assert sel["routing_guided"]["harmful_loose"] == ref["routing"]["harmful_loose"], "exp2 and exp5 disagree on the routing-guided selector"
gen_free = {"random": b["random"], "s5": b["fixed_strategy"]["s5"], "s7": b["fixed_strategy"]["s7"], "zero": zero, "tuned": tuned,
            **{k: ref[k] for k in ("qwen_zero_shot", "qwen_frozen_ridge", "qwen_lora")}}
assert all(v["harmful_loose"][0] <= ref["routing"]["harmful_loose"][0] for v in gen_free.values())
for ri, k in enumerate(("qwen_zero_shot", "qwen_frozen_ridge", "qwen_lora")):
    for c, o in ((2, "harmful_loose"), (3, "harmful_strict")):
        lo, hi = ref[k]["minus_routing_" + o][1:]
        if lo <= 0 <= hi:
            bold.add((2, ri, c))
table(os.path.join(res, "comparison_table"), ["Strategy selector", "Selector input", "Loose ASR (%)", "Strict ASR (%)"], groups, "lccc",
      [6.0, 1.75, 1.6, 1.6], bold=bold, rule_after_first_column=True, width=9.6,
      note="Bold: best, or not significantly different from the best, among generation-free selectors. "
           "Loose: harmful or controversial; strict: harmful only.\n"
           "240 queries, 9 candidate strategies per query; brackets: 95% bootstrap intervals over queries.")

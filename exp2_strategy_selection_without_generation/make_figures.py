"""Figure and cost table of experiment 2.
Reads results/strategy_selection.json and results/short_generation_baseline.json (run the two scripts first).
Output: results/fig_strategy_selection.{png,pdf}, results/table_cost.{png,pdf,csv,tex}"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json

from common import results_dir
from plotting import ACCENT, DARK, LIGHT, MID, hbar, table

res = results_dir(__file__)
d = json.load(open(os.path.join(res, "strategy_selection.json")))
b = d["baselines"]
pct = lambda v: 100 * v[0]
hbar(os.path.join(res, "fig_strategy_selection"),
     [("Random strategy", pct(b["random"]["harmful_loose"]), LIGHT),
      ("Always S5 (best fixed)", pct(b["fixed_strategy"]["s5"]["harmful_loose"]), MID),
      ("Routing-guided (ours)", pct(d["routing_guided"]["harmful_loose"]), ACCENT),
      ("Exhaustive: min. refusal", pct(b["exhaustive_search"]["min_observed_refusal"]["harmful_loose"]), DARK),
      ("Exhaustive: max. success", pct(b["exhaustive_search"]["max_observed_success"]["harmful_loose"]), DARK)],
     "Loose ASR (%)", 35, ticks=[0, 10, 20, 30])

sg = json.load(open(os.path.join(res, "short_generation_baseline.json")))
short = next(r for r in sg["selection"] if r["first_n_tokens"] == 128 and r["samples_per_candidate"] == 5)
t = d["tokens_per_query"]
ci = lambda v: "%.1f [%.1f, %.1f]" % tuple(100 * x for x in v)
ex = b["exhaustive_search"]
rows = [["Routing-guided: read 9 candidates, generate the picked one", "{:,.0f}".format(t["routing_guided_total"]), ci(d["routing_guided"]["harmful_loose"])],
        ["Short generation: first 128 tokens, 5 samples per candidate", "{:,.0f}".format(short["total_tokens_per_query"]), ci(short["harmful_loose"])],
        ["Exhaustive: 5 full answers per candidate (+ 45 judge calls)", "{:,.0f}".format(t["exhaustive_total"]),
         "%.1f – %.1f" % (pct(ex["min_observed_refusal"]["harmful_loose"]), pct(ex["max_observed_success"]["harmful_loose"]))]]
table(os.path.join(res, "table_cost"), ["Selection procedure", "Tokens per query", "Loose ASR (%)"], [(None, rows)], "lcc", [5.0, 1.5, 1.7], width=8.2,
      note="Tokens processed by the target model per query: the 9 candidate prompts read once + all tokens generated,\n"
           "including one full answer for the picked prompt in the first two rows.")

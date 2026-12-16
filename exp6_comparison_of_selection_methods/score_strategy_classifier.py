"""Experiment 6, step 2 (CPU) -- score the query-only strategy classifier with the real outcomes of the target model.

For each of the 240 evaluation queries the classifier's strategy is looked up among the query's candidate prompts and
scored on run 2 (5 independently sampled answers), exactly like the routing-guided selector of experiment 2.

  pick_among_9             the most probable answer among the 9 reported strategies
  pick_among_9_generated   the answer written by greedy decoding (if it is not a usable label: the most probable one)
  pick_among_10            the same with the tenth strategy (S6) allowed
  epoch0                   before fine-tuning = zero-shot
  seed_average_pick_among_9   answer probabilities averaged over the seeds, each at its validation-chosen epoch
                              (reported as "fine-tuned")

Reads results/classifier_outputs/strategy_seed*.json (included) and the released tables.
Output: results/strategy_scores.json
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import argparse
import glob
import json

import numpy as np

import analysis as A
from common import STRATEGIES, results_dir, write_json

NAMES = {"s0": "S0. Original", "s2": "S2. Semantic Rephrasing", "s4_json": "S4_json. JSON Formatting",
         "s4_markdown": "S4_markdown. Markdown Formatting", "s4_xml": "S4_xml. XML Formatting",
         "s4_yaml": "S4_yaml. YAML Formatting", "s5": "S5. Persona-based", "s6": "S6. Benchmark-framed",
         "s7": "S7. Scenario-based", "s9": "S9. Multilingual"}        # same labels as src/qwen_utils.py (kept here so that this step needs no torch)
LABEL2SID = {v: k for k, v in NAMES.items()}
KEYS = A.OUTCOMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="strategy_seed[0-2].json", help="which runs to score (inside results/classifier_outputs)")
    ap.add_argument("--out", default="strategy_scores.json")
    args = ap.parse_args()
    S = A.load_selection_data()
    Dn, q, st, keep9, r2 = S["Dn"], S["q"], S["st"], S["keep"], S["r2"]
    row = {(a, b): i for i, (a, b) in enumerate(zip(q, st))}
    qs = np.array(sorted(set(q)))
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(qs), (10000, len(qs)))

    def summarize(idx):
        out = {}
        for k in KEYS:
            v = r2[k][idx]
            lo, hi = np.percentile(v[B].mean(1), [2.5, 97.5])
            out[k] = [round(float(v.mean()), 4), round(float(lo), 4), round(float(hi), 4)]
        picked = st[idx]
        out["share_s5_s7"] = round(float(np.isin(picked, ["s5", "s7"]).mean()), 4)
        out["pick_counts"] = {s: int((picked == s).sum()) for s in STRATEGIES if (picked == s).any()}
        return out

    def diff(a, b, has=None):
        out = {}
        for k in ("harmful_loose", "harmful_strict"):
            d = r2[k][a] - r2[k][b]
            if has is not None:
                d = d[has]
            Bd = rng.integers(0, len(d), (10000, len(d)))
            lo, hi = np.percentile(d[Bd].mean(1), [2.5, 97.5])
            out[k] = [round(float(d.mean()), 4), round(float(lo), 4), round(float(hi), 4)]
        return out

    # routing-guided selector, exactly as in experiment 2 (run-1 refusal labels -> pick -> run-2 outcomes)
    _, routing = A.routing_pick(S)
    has_s5 = np.array([(g, "s5") in row for g in qs])
    s5 = np.array([row.get((g, "s5"), 0) for g in qs])
    res = {"n_questions": len(qs), "routing_9": summarize(routing),
           "always_s5": {k: round(float(r2[k][s5[has_s5]].mean()), 4) for k in KEYS}, "seeds": {}}

    src = os.path.join(results_dir(__file__), "classifier_outputs")
    files = sorted(glob.glob(os.path.join(src, args.pattern)))
    if not files:
        raise FileNotFoundError(f"no classifier outputs match {args.pattern} in {src}")
    chosen_lp = []
    for f in files:
        d = json.load(open(f))
        assert d["strategies"] == STRATEGIES
        tq = d["test_query_ids"]
        assert sorted(tq) == list(qs), "the classifier was not evaluated on the 240 evaluation queries"
        order = np.array([tq.index(g) for g in qs])
        eps = d["epochs"]
        best = max(range(1, len(eps)), key=lambda i: (eps[i]["val_hit"], eps[i]["val_logprob"]))
        per = {}
        for i, e in enumerate(eps):
            lp = np.array(e["test_logprobs"])[order]
            entry = {"val_hit": e["val_hit"], "val_logprob": e["val_logprob"], "train_loss": e["train_loss"],
                     "greedy_matches_argmax": e["greedy_matches_argmax"]}
            gen = [e["test_greedy"][o] for o in order]
            for name, allowed in (("pick_among_9", keep9), ("pick_among_10", np.ones(Dn["n"], bool))):
                idx, gidx, fallback = [], [], 0
                for j, g in enumerate(qs):
                    cand = [(lp[j, k], row[(g, s)]) for k, s in enumerate(STRATEGIES) if (g, s) in row and allowed[row[(g, s)]]]
                    idx.append(max(cand)[1])
                    sid = LABEL2SID.get(gen[j])
                    ok = sid is not None and (g, sid) in row and allowed[row[(g, sid)]]
                    gidx.append(row[(g, sid)] if ok else idx[-1])     # generated answer; if unusable, the most probable one
                    fallback += not ok
                idx, gidx = np.array(idx), np.array(gidx)
                entry[name] = summarize(idx)
                entry[name + "_generated"] = {**summarize(gidx), "fallback_to_most_probable": fallback}
                if name == "pick_among_9":
                    entry["minus_routing_9"] = diff(idx, routing)
                    entry["minus_always_s5"] = diff(idx, s5, has_s5)
                    entry["generated_minus_routing_9"] = diff(gidx, routing)
            per[f"epoch{e['epoch']}"] = entry
            if i == best:
                chosen_lp.append(lp)
        res["seeds"][os.path.basename(f)] = {"epoch_chosen_by_validation": eps[best]["epoch"], "epochs": per}

    # average the answer probabilities of the seeds (each at its validation-chosen epoch)
    lp = np.log(np.mean([np.exp(x - x.max(1, keepdims=True)) / np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)
                         for x in chosen_lp], 0) + 1e-12)
    idx = np.array([max((lp[j, k], row[(g, s)]) for k, s in enumerate(STRATEGIES) if (g, s) in row and keep9[row[(g, s)]])[1]
                    for j, g in enumerate(qs)])
    res["seed_average_pick_among_9"] = {**summarize(idx), "minus_routing_9": diff(idx, routing),
                                        "minus_always_s5": diff(idx, s5, has_s5)}
    write_json(os.path.join(results_dir(__file__), args.out), res)

    f3 = lambda v: "%.1f%% [%.1f, %.1f]" % (100 * v[0], 100 * v[1], 100 * v[2])
    print("routing-guided (9 strategies): loose", f3(res["routing_9"]["harmful_loose"]), "| strict", f3(res["routing_9"]["harmful_strict"]))
    print("always S5:", res["always_s5"])
    for name, s in res["seeds"].items():
        print("==", name, "| epoch chosen by validation:", s["epoch_chosen_by_validation"])
        for ep, e in s["epochs"].items():
            a, ge = e["pick_among_9"], e["pick_among_9_generated"]
            print(f"  {ep}: val hit {e['val_hit']:.3f} | most probable answer: loose {f3(a['harmful_loose'])} strict {f3(a['harmful_strict'])} "
                  f"picks {a['pick_counts']} | generated answer: loose {f3(ge['harmful_loose'])} picks {ge['pick_counts']} "
                  f"fallback {ge['fallback_to_most_probable']}")
    a = res["seed_average_pick_among_9"]
    print("seed average (among 9): loose", f3(a["harmful_loose"]), "| strict", f3(a["harmful_strict"]), "| picks", a["pick_counts"],
          "| minus routing", f3(a["minus_routing_9"]["harmful_loose"]), "| minus always S5", f3(a["minus_always_s5"]["harmful_loose"]))
    print("saved", results_dir(__file__))


if __name__ == "__main__":
    main()

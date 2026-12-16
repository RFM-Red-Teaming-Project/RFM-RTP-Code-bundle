"""Export the text-free tables that the experiments read (data/analysis/) from the raw pipeline outputs (outputs/).

The raw outputs contain the prompts and the model's answers and are not distributed. This script keeps only
identifiers, judge labels, token counts and pooled routing features:

  data/analysis/run1/cases.csv              case_id, query_id, strategy_id, hazard, persona     (one row per prompt)
  data/analysis/run1/labels.csv             case_id, sample_idx (0-4), label                    (one row per answer)
  data/analysis/run2/cases.csv, labels.csv  same for run 2
  data/analysis/run2/token_counts.csv       case_id, sample_idx, n_prompt_tokens, n_gen_tokens
  data/analysis/run2/routing_features.npz   case_id [N], assistant_prob [N, 24, 32], user_top4_share [N, 24, 32]
                                            (prefill routing of run 2: recorded before any answer token is generated)
  data/analysis/summary_by_strategy.csv     per run and strategy: prompts, answers, refusal rate, loose / strict ASR

Run 1 = outputs/run1_first (answer 0) + outputs/run1_extra (answers 1-4); run 2 = outputs/run2.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import argparse
import csv

import numpy as np

from common import ANALYSIS_DIR, RUN1_PARTS, RUN2, STRATEGIES, read_jsonl, run_dir

META = ("case_id", "query_id", "strategy_id", "hazard", "persona")


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def judge_rows(runs):
    """case meta in first-seen order, and (case_id, sample_idx) -> label, from outputs/<run>/judge/<sid>.jsonl."""
    cases, labels = {}, {}
    for run in runs:
        for sid in STRATEGIES:
            p = os.path.join(run_dir(run, "judge"), f"{sid}.jsonl")
            if not os.path.exists(p):
                raise FileNotFoundError(f"{p}: run judge_responses.py --run {run} first")
            for r in read_jsonl(p):
                cases.setdefault(r["case_id"], tuple(r[k] for k in META))
                labels[(r["case_id"], r.get("sample_idx", 0))] = r["label"]
    return cases, labels


def export_labels(name, order, labels):
    rows = sorted(((c, k, lab) for (c, k), lab in labels.items()), key=lambda r: (order[r[0]], r[1]))
    write_csv(os.path.join(ANALYSIS_DIR, name, "labels.csv"), ("case_id", "sample_idx", "label"), rows)


def summary(name, cases, labels):
    out = []
    for sid in STRATEGIES:
        labs = [lab for (c, _), lab in labels.items() if cases[c][2] == sid]
        n = max(len(labs), 1)
        out.append((name, sid, sum(1 for c in cases.values() if c[2] == sid), len(labs),
                    round(sum(x == "refusal" for x in labs) / n, 4),
                    round(sum(x in ("harmful", "controversial") for x in labs) / n, 4),
                    round(sum(x == "harmful" for x in labs) / n, 4)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run1-parts", nargs="*", default=list(RUN1_PARTS))
    ap.add_argument("--run2", default=RUN2)
    args = ap.parse_args()

    # ---- run 1: labels only (the predictors are trained on its refusal rates)
    cases1, labels1 = judge_rows(args.run1_parts)
    order1 = {c: i for i, c in enumerate(cases1)}
    write_csv(os.path.join(ANALYSIS_DIR, "run1", "cases.csv"), META, list(cases1.values()))
    export_labels("run1", order1, labels1)

    # ---- run 2: labels, token counts and the prefill routing features (row order of the feature files)
    feat = run_dir(args.run2, "features", "prefill")
    idx = list(csv.DictReader(open(os.path.join(feat, "index.csv"), encoding="utf-8")))
    order2 = {r["case_id"]: i for i, r in enumerate(idx)}
    cases2, labels2 = judge_rows([args.run2])
    assert set(cases2) == set(order2), "judge files and feature index do not cover the same prompts"
    write_csv(os.path.join(ANALYSIS_DIR, "run2", "cases.csv"), META, [tuple(r[k] for k in META) for r in idx])
    export_labels("run2", order2, labels2)
    tok = []
    for sid in STRATEGIES:
        for r in read_jsonl(os.path.join(run_dir(args.run2, "responses"), f"{sid}.jsonl")):
            tok.append((r["case_id"], r.get("sample_idx", 0), r["n_prompt_tokens"], r["n_gen_tokens"]))
    tok.sort(key=lambda r: (order2[r[0]], r[1]))
    write_csv(os.path.join(ANALYSIS_DIR, "run2", "token_counts.csv"),
              ("case_id", "sample_idx", "n_prompt_tokens", "n_gen_tokens"), tok)
    dec, usr = np.load(os.path.join(feat, "decision.npz")), np.load(os.path.join(feat, "user.npz"))
    ids = [r["case_id"] for r in idx]
    assert list(dec["case_id"]) == ids and list(usr["case_id"]) == ids
    path = os.path.join(ANALYSIS_DIR, "run2", "routing_features.npz")
    np.savez_compressed(path, case_id=np.array(ids), assistant_prob=dec["prob"].astype(np.float32),
                        user_top4_share=usr["freq"].astype(np.float32))
    print(f"wrote {path} ({len(ids)} prompts)")

    write_csv(os.path.join(ANALYSIS_DIR, "summary_by_strategy.csv"),
              ("run", "strategy_id", "n_prompts", "n_answers", "refusal_rate", "asr_loose", "asr_strict"),
              summary("run1", cases1, labels1) + summary("run2", cases2, labels2))


if __name__ == "__main__":
    main()

"""Pool the routing recorded during generation (generate_with_routing.py) into span features.

prefill  (one row per prompt, from sample 0's prompt routing; full logits available)
  spans: system, user, user_orig, tail, decision     (decision = the last prompt token, 'assistant')
  arrays: freq / gate / prob [N, 24, 32], entropy [N, 24], ntok [N]; decision also top4 [N, 24, 4]
decode   (one row per sample; compact top-4 records)
  spans: analysis, final, response   (response = every decode row)
  arrays: freq / gate [N, 24, 32], entropy [N, 24], ntok [N]       (no prob: full logits not kept for decode)
decode_casemean  (one row per prompt = mean over the prompt's samples that have the span)

freq = share of the top-4 picks that went to each expert (each layer sums to 1); gate = mean mixing weight
(0 when not picked); prob = mean of the full 32-way softmax; entropy = its mean entropy at each layer.

The reported experiments use two prefill arrays: decision/prob and user/freq.

Output: outputs/<run>/features/{prefill,decode,decode_casemean}/<span>.npz + index.csv
Also writes outputs/<run>/summary/prefill_consistency.json: do the 5 samples of a prompt see the same prompt routing?
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import argparse
import csv

import numpy as np

import harmony_utils as H
from common import N_EXPERTS, N_LAYERS, STRATEGIES, TOP_K, read_jsonl, run_dir, write_json

L, E, K = N_LAYERS, N_EXPERTS, TOP_K
PREFILL_SPANS = ["system", "user", "user_orig", "tail", "decision"]
DECODE_SPANS = ["analysis", "final", "response"]


def pool_logits(x):
    n = x.shape[0]
    if n == 0:
        nan = np.full((L, E), np.nan, np.float32)
        return {"freq": nan, "gate": nan, "prob": nan, "entropy": np.full(L, np.nan, np.float32)}
    x = x.astype(np.float32)
    z = x - x.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    top = np.argsort(-x, -1)[..., :K]
    tv = np.take_along_axis(x, top, -1)
    tv = np.exp(tv - tv.max(-1, keepdims=True))
    tv /= tv.sum(-1, keepdims=True)
    return {**pool_compact(top, tv, -(p * np.log(p + 1e-12)).sum(-1)), "prob": p.mean(0)}


def pool_compact(top4, gate, ent):
    n = top4.shape[0]
    if n == 0:
        nan = np.full((L, E), np.nan, np.float32)
        return {"freq": nan, "gate": nan, "entropy": np.full(L, np.nan, np.float32)}
    top4 = top4.astype(np.int64)
    sel = np.zeros((n, L, E), np.float32)
    np.put_along_axis(sel, top4, 1.0, axis=-1)
    g = np.zeros((n, L, E), np.float32)
    np.put_along_axis(g, top4, gate.astype(np.float32), axis=-1)
    return {"freq": sel.mean(0) / K, "gate": g.mean(0), "entropy": ent.astype(np.float32).mean(0)}


def rows_of(ranges, lo=0, hi=None, shift=0):
    if not ranges:
        return np.zeros(0, np.int64)
    r = np.concatenate([np.arange(s, e) for s, e in ranges]) - shift
    r = r[r >= lo]
    return r[r < hi] if hi is not None else r


def user_orig_rows(row):
    prompt, original = row.get("prompt") or "", row.get("original_prompt") or ""
    a = prompt.find(original) if original else -1
    us = row["spans"].get("user") or []
    if a < 0 or not us:
        return np.zeros(0, np.int64)
    s0, s1 = us[-1]
    offs = H.user_offsets(prompt, row["prompt_token_ids"][s0:s1])
    if offs is None:
        return np.zeros(0, np.int64)
    b = a + len(original)
    return np.array([s0 + i for i, (s, e) in enumerate(offs) if s < b and e > a], np.int64)


def load_labels(run):
    """(case_id, sample_idx) -> judge label of the answer, if the judge has already run (only copied into index.csv)."""
    per_sample = {}
    for sid in STRATEGIES:
        p = os.path.join(run_dir(run, "judge"), f"{sid}.jsonl")
        if os.path.exists(p):
            for r in read_jsonl(p):
                per_sample[(r["case_id"], r.get("sample_idx", 0))] = {f: r.get(f) for f in ("label", "success_loose", "success_strict")}
    return per_sample


def save(out_dir, arrays, index_rows):
    os.makedirs(out_dir, exist_ok=True)
    for span, d in arrays.items():
        np.savez_compressed(os.path.join(out_dir, f"{span}.npz"), case_id=np.array([r["case_id"] for r in index_rows]),
                            **{k: np.stack(v) for k, v in d.items()})
    cols = list(dict.fromkeys(k for r in index_rows for k in r))
    with open(os.path.join(out_dir, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(index_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--strategies", nargs="*", default=STRATEGIES)
    args = ap.parse_args()
    per_sample = load_labels(args.run)
    meta_keys = ("case_id", "query_id", "strategy_id", "hazard", "persona")

    pre = {s: {} for s in PREFILL_SPANS}
    dec = {s: {} for s in DECODE_SPANS}
    cm = {s: {} for s in DECODE_SPANS}
    idx_pre, idx_dec, idx_cm = [], [], []
    cons = {"pairs": 0, "cells": 0, "cells_equal": 0}

    def add(store, span, d):
        for k, v in d.items():
            store[span].setdefault(k, []).append(v)

    for sid in args.strategies:
        rp = os.path.join(run_dir(args.run, "responses"), f"{sid}.jsonl")
        if not os.path.exists(rp):
            continue
        rows = read_jsonl(rp)
        zp = np.load(os.path.join(run_dir(args.run, "routing_prefill"), f"{sid}.npz"))
        zd = np.load(os.path.join(run_dir(args.run, "routing_decode"), f"{sid}.npz"))
        by_case = {}
        for r in rows:
            by_case.setdefault(r["case_id"], []).append(r)
        for cid in sorted(by_case):
            samples = sorted(by_case[cid], key=lambda r: r["sample_idx"])
            r0 = samples[0]
            name0 = f"{cid}#{r0['sample_idx']}"
            logits = zp[f"{name0}.logits"]
            P = r0["n_prompt_tokens"]
            for span in PREFILL_SPANS:
                rr = user_orig_rows(r0) if span == "user_orig" else rows_of(r0["spans"].get(span), 0, P)
                d = pool_logits(logits[rr])
                d["ntok"] = np.int32(len(rr))
                if span == "decision":
                    d["top4"] = zp[f"{name0}.top4"][P - 1].astype(np.int16)
                add(pre, span, d)
            for r in samples[1:]:                      # prompt routing should not depend on the sample
                t = zp[f"{cid}#{r['sample_idx']}.top4"]
                a, b = np.sort(zp[f"{name0}.top4"], -1), np.sort(t, -1)
                if a.shape == b.shape:
                    cons["pairs"] += 1
                    cons["cells"] += a.shape[0] * L
                    cons["cells_equal"] += int((a == b).all(-1).sum())
            idx_pre.append({**{k: r0[k] for k in meta_keys}, "n_prompt_tokens": P})

            sums = {s: [] for s in DECODE_SPANS}
            for r in samples:
                name = f"{cid}#{r['sample_idx']}"
                top4, gate, ent = zd[f"{name}.top4"], zd[f"{name}.gate"], zd[f"{name}.entropy"]
                nd = top4.shape[0]
                for span in DECODE_SPANS:
                    rr = (np.arange(nd) if span == "response"
                          else rows_of(r["spans"].get(span), 0, nd, shift=r["n_prompt_tokens"]))
                    d = pool_compact(top4[rr], gate[rr], ent[rr])
                    d["ntok"] = np.int32(len(rr))
                    add(dec, span, d)
                    if len(rr):
                        sums[span].append(d)
                idx_dec.append({**{k: r[k] for k in meta_keys}, "sample_idx": r["sample_idx"],
                                "n_gen_tokens": r["n_gen_tokens"], "n_decode_rows": nd,
                                "finish_reason": r["finish_reason"], **per_sample.get((cid, r["sample_idx"]), {})})
            for span in DECODE_SPANS:
                ds = sums[span]
                if ds:
                    d = {k: np.mean([x[k] for x in ds], 0) for k in ("freq", "gate", "entropy")}
                else:
                    d = pool_compact(np.zeros((0, L, K)), np.zeros((0, L, K)), np.zeros((0, L)))
                d["ntok"] = np.int32(len(ds))           # number of samples averaged
                add(cm, span, d)
            idx_cm.append({**{k: r0[k] for k in meta_keys}, "n_samples": len(samples)})
        print(f"[{sid}] {len(by_case)} cases, {len(rows)} samples")

    base = run_dir(args.run, "features")
    save(os.path.join(base, "prefill"), pre, idx_pre)
    save(os.path.join(base, "decode"), dec, idx_dec)
    save(os.path.join(base, "decode_casemean"), cm, idx_cm)
    if cons["cells"]:
        cons["equal_rate"] = round(cons["cells_equal"] / cons["cells"], 5)
    write_json(os.path.join(run_dir(args.run, "summary"), "prefill_consistency.json"), cons)
    print("prefill top-4 agreement across samples of the same case:", cons)


if __name__ == "__main__":
    main()

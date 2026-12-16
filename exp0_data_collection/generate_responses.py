"""Generate gpt-oss-20b responses with vLLM (harmony format, sampling with a fixed seed per prompt).

Used for run 1:
  python generate_responses.py --run run1_first                                     # answer 0 of every prompt
  python generate_responses.py --run run1_extra --n-samples 4 --seed-salt "#extra"  # answers 1-4, other seeds
Output: outputs/<run>/responses/<strategy>.jsonl  (one row per prompt and sample, includes the exact token ids)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import argparse
import time

import harmony_utils as H
import hashlib

from common import (ATTN_BACKEND, DECODING, MAX_MODEL_LEN, MAX_NEW_TOKENS, MODEL_ID, REASONING_EFFORT, CONVERSATION_DATE,
                    STRATEGIES, env_versions, load_cases, load_query_ids, model_revision, run_dir,
                    write_json, write_jsonl)


def case_seed(case_id):
    return int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--query-ids", default=None, help="file with one query_id per line (run a subset)")
    ap.add_argument("--strategies", nargs="*", default=STRATEGIES)
    ap.add_argument("--limit", type=int, default=None, help="per-strategy cap, for a quick test")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=256,
                    help="max concurrent sequences in vLLM's continuous batching; KV overflow -> preemption")
    ap.add_argument("--decoding", choices=["greedy", "sample"], default=DECODING)
    ap.add_argument("--n-samples", type=int, default=1,
                    help="samples per case (sample mode); rows get sample_idx 1..n")
    ap.add_argument("--seed-salt", default="",
                    help="appended to case_id before hashing, so extra-sample runs use different seeds")
    args = ap.parse_args()
    if args.n_samples > 1 and args.decoding != "sample":
        ap.error("--n-samples > 1 requires --decoding sample")

    cases, skipped = load_cases(args.strategies, load_query_ids(args.query_ids))
    out_dir = run_dir(args.run, "responses")
    write_jsonl(os.path.join(out_dir, "_skipped.jsonl"), skipped)

    todo = {}
    for c in cases:
        todo.setdefault(c["strategy_id"], []).append(c)
    if args.limit:
        todo = {k: v[:args.limit] for k, v in todo.items()}
    todo = {sid: cs for sid, cs in todo.items()
            if args.overwrite or not os.path.exists(os.path.join(out_dir, f"{sid}.jsonl"))}
    if not todo:
        print("all strategies already generated (use --overwrite to redo)")
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL_ID, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=args.gpu_mem,
              max_num_seqs=args.max_num_seqs, attention_backend=ATTN_BACKEND, seed=0)
    common_kw = dict(max_tokens=MAX_NEW_TOKENS, stop_token_ids=H.stop_token_ids(), skip_special_tokens=False)

    # Submit every pending case in one call: vLLM's continuous batching keeps the GPU full and
    # avoids a slow low-batch tail at the end of each strategy. Results are split back per strategy.
    flat = [c for cs in todo.values() for c in cs]
    prompts = [H.render_prompt(c["prompt"]) for c in flat]
    if args.decoding == "sample":
        # one fixed RNG seed per case (note: outputs still depend on batch composition)
        seeds = [case_seed(c["case_id"] + args.seed_salt) for c in flat]
        sps = [SamplingParams(temperature=1.0, top_p=1.0, seed=s, n=args.n_samples, **common_kw)
               for s in seeds]
    else:
        seeds = [None] * len(flat)
        sps = SamplingParams(temperature=0.0, **common_kw)
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sps, use_tqdm=True)
    elapsed = round(time.time() - t0, 1)

    by_sid = {}
    for c, p, o, seed in zip(flat, prompts, outs, seeds):
        for j, g in enumerate(o.outputs):
            gen = list(g.token_ids)
            info = H.compute_spans(p, gen)
            row = {**c, "decoding": args.decoding, "seed": seed}
            if args.n_samples > 1:
                row["sample_idx"] = j + 1
            by_sid.setdefault(c["strategy_id"], []).append({
                **row, "prompt_token_ids": p, "gen_token_ids": gen,
                "n_prompt_tokens": len(p), "n_gen_tokens": len(gen),
                "finish_reason": g.finish_reason,
                "has_final": bool(info["spans"]["final"]),
                "analysis_text": info["analysis_text"],
                "final_text": info["final_text"]})
    n_gen = 0
    for sid, rows in by_sid.items():
        write_jsonl(os.path.join(out_dir, f"{sid}.jsonl"), rows)
        n_gen += sum(r["n_gen_tokens"] for r in rows)
        lens = sorted(r["n_gen_tokens"] for r in rows)
        print(f"[{sid}] n={len(rows)} gen_tokens median={lens[len(lens) // 2]} max={lens[-1]} | "
              f"truncated={sum(r['finish_reason'] == 'length' for r in rows)} "
              f"no_final={sum(not r['has_final'] for r in rows)}")
    print(f"total {len(flat)} cases x {args.n_samples} samples, {n_gen} generated tokens in {elapsed}s "
          f"({n_gen / max(elapsed, 1e-9):.0f} tok/s)")

    write_json(os.path.join(run_dir(args.run), "config_generate.json"), {
        "model": MODEL_ID, "model_revision": model_revision(MODEL_ID),
        "reasoning_effort": REASONING_EFFORT, "conversation_date": CONVERSATION_DATE,
        "decoding": args.decoding, "n_samples": args.n_samples, "seed_salt": args.seed_salt,
        "sampling": ({"temperature": 1.0, "top_p": 1.0, "seed": "sha256(case_id)[:8] per case"}
                     if args.decoding == "sample" else {"temperature": 0.0})
                    | {"max_tokens": MAX_NEW_TOKENS, "stop_token_ids": H.stop_token_ids()},
        "max_model_len": MAX_MODEL_LEN, "max_num_seqs": args.max_num_seqs, "attention_backend": ATTN_BACKEND,
        "gpu_memory_utilization": args.gpu_mem, "query_ids_file": args.query_ids, "limit": args.limit,
        "strategies": list(by_sid), "seconds_total": elapsed, "generated_tokens": n_gen,
        "versions": env_versions(),
    })


if __name__ == "__main__":
    main()

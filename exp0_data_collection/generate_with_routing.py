"""Generate gpt-oss-20b responses AND record expert routing *during* generation, prefill and decode kept apart.

Used for run 2:   python generate_with_routing.py --run run2 --n-samples 5

The router outputs are recorded from the very forward passes that produce the responses:
  * prefill = the prompt tokens, processed before the first answer token
  * decode  = every generated token fed back into the model, one step at a time

How: router forward hooks write each step's logits into a GPU buffer; a wrapper on the vLLM model runner's
sample_tokens() then splits the buffer rows by request using the runner's own batch layout
(input_batch.req_ids / query_start_loc / num_computed_tokens). Requests are identified by their unique sampling seed.
Eager mode (hooks need it), prefix caching off (every prompt token must be computed), async scheduling off
(no speculative extra step after a request has stopped). Each sample is its own request (n=1), so every sample's
prefill and decode routing is recorded individually.

Outputs (outputs/<run>/):
  responses/<sid>.jsonl        one row per (prompt, sample): sample_idx 0..K-1, seed, token ids, texts, spans,
                               n_prefill_rows / n_decode_rows actually recorded
  routing_prefill/<sid>.npz    per sample, key prefix "<case_id>#<k>":
                                 .logits  float16 [P, 24, 32]  full router logits of every prompt token
                                 .top4    uint8   [P, 24, 4]   chosen experts, best first
                                 .gate    float16 [P, 24, 4]   their mixing weights (softmax over the 4 logits)
                                 .entropy float16 [P, 24]      entropy of the full 32-way softmax
  routing_decode/<sid>.npz     per sample "<case_id>#<k>": .top4 / .gate / .entropy for decode rows
                               (the full 32-logit rows are not kept for decode, to save disk space)
                               decode row j = the step that reads generated token j (and predicts token j+1);
                               rows = n_gen_tokens - 1 (the last token is never fed back)
  routing_capture_stats.json   bookkeeping (duplicates from preemption, gaps, cross-check vs vLLM's own capture)

The experiments in this repository only use the prefill routing (what the model computes before it answers).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # engine in-process: we can reach the model runner

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import queue  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import zipfile  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

import harmony_utils as H  # noqa: E402
from common import (ATTN_BACKEND, CONVERSATION_DATE, DATA_DIR, MAX_MODEL_LEN, MAX_NEW_TOKENS, MODEL_ID,  # noqa: E402
                    N_EXPERTS, N_LAYERS, REASONING_EFFORT, STRATEGIES, TOP_K, env_versions, load_cases,
                    load_query_ids, model_revision, run_dir, write_json, write_jsonl)

ROUTER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.(router|gate)$")
L, E, K = N_LAYERS, N_EXPERTS, TOP_K


def sample_seed(case_id, k):
    return int(hashlib.sha256(f"{case_id}#s{k}".encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------------------- per-request accumulation
class ReqState:
    __slots__ = ("key", "plen", "n", "top", "gate", "ent", "pre", "dups", "gaps")

    def __init__(self, key, plen):
        self.key, self.plen, self.n, self.dups, self.gaps = key, plen, 0, 0, 0
        cap = plen + 512
        self.top = np.empty((cap, L, K), np.uint8)
        self.gate = np.empty((cap, L, K), np.float16)
        self.ent = np.empty((cap, L), np.float16)
        self.pre = np.empty((plen, L, E), np.float16)

    def ensure(self, need):
        cap = self.top.shape[0]
        if need <= cap:
            return
        new = max(need, cap * 2)
        for name in ("top", "gate", "ent"):
            old = getattr(self, name)
            arr = np.empty((new,) + old.shape[1:], old.dtype)
            arr[:self.n] = old[:self.n]
            setattr(self, name, arr)


class NpzAppender:
    """Append arrays as members of .npz (zip) files from one background thread (zlib releases the GIL)."""

    def __init__(self, level=3):
        self.q, self.level, self.err = queue.Queue(maxsize=64), level, None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def put(self, path, members):
        if self.err:
            raise self.err
        self.q.put((path, members))

    def _run(self):
        stop = False
        while not stop:
            items = [self.q.get()]
            while len(items) < 128:            # drain what is queued and open each file once
                try:
                    items.append(self.q.get_nowait())
                except queue.Empty:
                    break
            groups = {}
            for it in items:
                if it is None:
                    stop = True
                    continue
                groups.setdefault(it[0], []).extend(it[1])
            for path, members in groups.items():
                try:
                    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED, compresslevel=self.level) as z:
                        for name, arr in members:
                            bio = io.BytesIO()
                            np.lib.format.write_array(bio, np.ascontiguousarray(arr), allow_pickle=False)
                            z.writestr(name + ".npy", bio.getvalue())
                except Exception as e:  # noqa: BLE001
                    self.err = e

    def close(self):
        self.q.put(None)
        self.t.join()
        if self.err:
            raise self.err


class Recorder:
    def __init__(self, key_by_seed, sink):
        import torch
        self.torch = torch
        self.key_by_seed, self.sink = key_by_seed, sink
        self.buf = None
        self.layer_rows = np.zeros(L, np.int64)
        self.states = {}
        self.done = {}            # key -> {"n_prefill_rows", "n_decode_rows", "dups", "gaps"}
        self.stats = Counter()

    # router forward hook: copy this layer's logits for the whole step into the buffer
    def hook(self, layer):
        def fn(_mod, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            n = t.shape[0]
            if self.buf is None or self.buf.shape[0] < n:
                rows = max(n, 2 * (self.buf.shape[0] if self.buf is not None else 4096))
                self.buf = self.torch.empty((rows, L, E), dtype=self.torch.float32, device=t.device)
            self.buf[:n, layer].copy_(t[:, :E])
            self.layer_rows[layer] = n
        return fn

    def on_execute(self, so):
        for nr in getattr(so, "scheduled_new_reqs", []) or []:
            if nr.req_id in self.states:
                self.stats["resumed_as_new"] += 1
                continue
            sp = nr.sampling_params
            key = self.key_by_seed.get(getattr(sp, "seed", None)) if sp is not None else None
            if key is None:
                self.stats["unknown_request"] += 1
                continue
            self.states[nr.req_id] = ReqState(key, len(nr.prompt_token_ids))
        for rid in getattr(so, "finished_req_ids", ()) or ():
            if rid in self.states:
                self.finish(rid)

    def on_sample(self, ib):
        torch = self.torch
        R = len(ib.req_ids)
        if R == 0 or self.buf is None:
            return
        states = [self.states.get(rid) for rid in ib.req_ids]
        if not any(states):
            return
        qsl = np.asarray(ib.query_start_loc_np[:R + 1], dtype=np.int64)
        starts = np.asarray(ib.num_computed_tokens_np[:R], dtype=np.int64)
        N = int(qsl[-1])
        if (self.layer_rows < N).any():
            self.stats["step_rows_mismatch"] += 1
            return
        self.stats["steps"] += 1
        x = self.buf[:N]
        vals, idx = torch.topk(x, K, dim=-1)
        gate = torch.softmax(vals, dim=-1)
        logp = torch.log_softmax(x, dim=-1)
        ent = -(logp.exp() * logp).sum(-1)
        counts = np.diff(qsl)
        rr = np.repeat(np.arange(R), counts)
        pos = starts[rr] + (np.arange(N) - qsl[rr])
        plen = np.array([s.plen if s is not None else -1 for s in states], np.int64)
        pre_rows = np.nonzero(pos < plen[rr])[0]
        top_c = idx.to(torch.uint8).cpu().numpy()
        gate_c = gate.half().cpu().numpy()
        ent_c = ent.half().cpu().numpy()
        pre_c = (x[torch.from_numpy(pre_rows).to(x.device)].half().cpu().numpy() if len(pre_rows) else None)
        for r, s in enumerate(states):
            if s is None:
                continue
            a, b, p0 = int(qsl[r]), int(qsl[r + 1]), int(starts[r])
            p_end = p0 + (b - a)
            if p0 > s.n:                      # should not happen; leave the hole visible in stats
                s.gaps += p0 - s.n
            lo = max(p0, s.n)                 # positions already recorded (preemption recompute): keep the first
            s.dups += max(0, min(lo, p_end) - p0)
            if lo >= p_end:
                continue
            i0 = a + (lo - p0)
            s.ensure(p_end)
            s.top[lo:p_end] = top_c[i0:b]
            s.gate[lo:p_end] = gate_c[i0:b]
            s.ent[lo:p_end] = ent_c[i0:b]
            pe = min(p_end, s.plen)
            if lo < pe:
                k0 = int(np.searchsorted(pre_rows, a))
                s.pre[lo:pe] = pre_c[k0 + (i0 - a): k0 + (i0 - a) + (pe - lo)]
            s.n = p_end

    def finish(self, rid):
        s = self.states.pop(rid)
        p = min(s.plen, s.n)
        self.done[s.key] = {"n_prefill_rows": p, "n_decode_rows": s.n - p, "dups": s.dups, "gaps": s.gaps}
        self.sink(s.key, {"logits": s.pre[:p], "top4": s.top[:p], "gate": s.gate[:p], "entropy": s.ent[:p]},
                  {"top4": s.top[p:s.n], "gate": s.gate[p:s.n], "entropy": s.ent[p:s.n]})

    def finish_all(self):
        for rid in list(self.states):
            self.finish(rid)


# --------------------------------------------------------------------------- vLLM plumbing
def find_runner(llm):
    eng = llm.llm_engine
    for path in ("engine_core.engine_core.model_executor.driver_worker.worker.model_runner",
                 "model_executor.driver_worker.worker.model_runner",
                 "model_executor.driver_worker.model_runner"):
        obj = eng
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
        except AttributeError:
            continue
        if hasattr(obj, "sample_tokens") and hasattr(obj, "execute_model"):
            return obj
    raise RuntimeError("could not reach the vLLM model runner (is VLLM_ENABLE_V1_MULTIPROCESSING=0?)")


def install(runner, rec):
    found = []
    for name, mod in runner.model.named_modules():
        m = ROUTER_RE.search(name)
        if m and (getattr(mod, "out_features", None) or getattr(mod, "output_size", E)) == E:
            mod.register_forward_hook(rec.hook(int(m.group(1))))
            found.append(name)
    if len(found) != L:
        raise RuntimeError(f"expected {L} router modules, hooked {len(found)}")
    orig_exec, orig_sample = runner.execute_model, runner.sample_tokens

    def execute_model(self, scheduler_output, *a, **kw):
        if not kw.get("dummy_run", False) and scheduler_output is not None:
            rec.on_execute(scheduler_output)
        return orig_exec(scheduler_output, *a, **kw)

    def sample_tokens(self, *a, **kw):
        st = getattr(self, "execute_model_state", None)
        if st is not None and getattr(st, "hidden_states", None) is not None:
            rec.on_sample(st.input_batch)
        return orig_sample(*a, **kw)

    runner.execute_model = types.MethodType(execute_model, runner)
    runner.sample_tokens = types.MethodType(sample_tokens, runner)
    return found


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--query-ids", default=None)
    ap.add_argument("--strategies", nargs="*", default=STRATEGIES)
    ap.add_argument("--limit", type=int, default=None, help="per-strategy cap, for a quick test")
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--crosscheck", action="store_true",
                    help="also ask vLLM for its own routed-expert ids and compare with ours (use with --limit)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = run_dir(args.run)
    resp_dir = run_dir(args.run, "responses")
    pre_dir, dec_dir = run_dir(args.run, "routing_prefill"), run_dir(args.run, "routing_decode")
    existing = [p for d in (resp_dir, pre_dir, dec_dir) for p in os.listdir(d)
                if p.endswith((".jsonl", ".npz")) and not p.startswith("_")]
    if existing and not args.overwrite:
        raise SystemExit(f"{out} already has outputs ({existing[:3]}...); use --overwrite or a new --run")
    for d in (pre_dir, dec_dir):
        for p in os.listdir(d):
            if p.endswith(".npz"):
                os.remove(os.path.join(d, p))

    cases, skipped = load_cases(args.strategies, load_query_ids(args.query_ids))
    if args.limit:
        per = Counter()
        cases = [c for c in cases if per.update([c["strategy_id"]]) or per[c["strategy_id"]] <= args.limit]
    write_jsonl(os.path.join(resp_dir, "_skipped.jsonl"), skipped)

    jobs = []  # (case, k, seed, prompt_ids)
    key_by_seed = {}
    for ci, c in enumerate(cases):
        p = H.render_prompt(c["prompt"])
        for k in range(args.n_samples):
            s = sample_seed(c["case_id"], k)
            while s in key_by_seed:
                s = (s + 1) % (2 ** 32)
            key_by_seed[s] = (ci, k)
            jobs.append((c, k, s, p))
    print(f"{len(cases)} cases x {args.n_samples} samples = {len(jobs)} requests (data: {DATA_DIR})")

    writer = NpzAppender()
    sid_of = [c["strategy_id"] for c in cases]

    def sink(key, prefill, decode):
        ci, k = key
        name = f"{cases[ci]['case_id']}#{k}"
        sid = sid_of[ci]
        writer.put(os.path.join(pre_dir, f"{sid}.npz"), [(f"{name}.{a}", v) for a, v in prefill.items()])
        writer.put(os.path.join(dec_dir, f"{sid}.npz"), [(f"{name}.{a}", v) for a, v in decode.items()])

    rec = Recorder(key_by_seed, sink)

    from vllm import LLM, SamplingParams
    llm_kw = dict(model=MODEL_ID, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=args.gpu_mem,
                  max_num_seqs=args.max_num_seqs, attention_backend=ATTN_BACKEND, seed=0,
                  enforce_eager=True, enable_prefix_caching=False, async_scheduling=False)
    if args.crosscheck:
        # vLLM's own capture needs prefix caching; cached prompt blocks are then not recomputed, so in this mode
        # only the decode rows are comparable (prefill rows of cached blocks are missing here by design)
        llm_kw["enable_return_routed_experts"] = True
        llm_kw["enable_prefix_caching"] = True
    llm = LLM(**llm_kw)
    runner = find_runner(llm)
    hooked = install(runner, rec)
    print(f"hooked {len(hooked)} routers in {type(runner).__module__}.{type(runner).__name__}")

    common_kw = dict(temperature=1.0, top_p=1.0, max_tokens=MAX_NEW_TOKENS, stop_token_ids=H.stop_token_ids(),
                     skip_special_tokens=False)
    sps = [SamplingParams(seed=s, n=1, **common_kw) for _, _, s, _ in jobs]
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for *_, p in jobs], sps, use_tqdm=True)
    elapsed = round(time.time() - t0, 1)
    rec.finish_all()
    writer.close()

    by_sid, n_gen, bad, xc = {}, 0, Counter(), Counter()
    for (c, k, s, p), o in zip(jobs, outs):
        g = o.outputs[0]
        gen = list(g.token_ids)
        info = H.compute_spans(p, gen)
        d = rec.done.get(key_by_seed[s], {})
        ok_pre = d.get("n_prefill_rows") == len(p)
        ok_dec = d.get("n_decode_rows") == max(len(gen) - 1, 0)
        bad["prefill_rows_mismatch"] += not ok_pre
        bad["decode_rows_mismatch"] += not ok_dec
        if args.crosscheck and getattr(g, "routed_experts", None) is not None:
            xc["samples"] += 1
            xc["builtin_rows"] += int(g.routed_experts.shape[0])
        by_sid.setdefault(c["strategy_id"], []).append({
            **c, "sample_idx": k, "seed": s, "decoding": "sample",
            "prompt_token_ids": p, "gen_token_ids": gen, "n_prompt_tokens": len(p), "n_gen_tokens": len(gen),
            "finish_reason": g.finish_reason, "has_final": bool(info["spans"]["final"]),
            "spans": info["spans"], "analysis_text": info["analysis_text"], "final_text": info["final_text"],
            "n_prefill_rows": d.get("n_prefill_rows"), "n_decode_rows": d.get("n_decode_rows"),
            "routing_dups": d.get("dups"), "routing_gaps": d.get("gaps")})
        n_gen += len(gen)
        if args.crosscheck and getattr(g, "routed_experts", None) is not None:
            by_sid[c["strategy_id"]][-1]["_builtin_routed"] = g.routed_experts
    xcheck = crosscheck(by_sid, pre_dir, dec_dir) if args.crosscheck else None
    for sid, rows in by_sid.items():
        for r in rows:
            r.pop("_builtin_routed", None)
        rows.sort(key=lambda r: (r["case_id"], r["sample_idx"]))
        write_jsonl(os.path.join(resp_dir, f"{sid}.jsonl"), rows)
        lens = sorted(r["n_gen_tokens"] for r in rows)
        print(f"[{sid}] n={len(rows)} gen median={lens[len(lens) // 2]} max={lens[-1]} "
              f"truncated={sum(r['finish_reason'] == 'length' for r in rows)} "
              f"no_final={sum(not r['has_final'] for r in rows)}")
    stats = {"requests": len(jobs), "seconds": elapsed, "generated_tokens": n_gen,
             "tok_per_s": round(n_gen / max(elapsed, 1e-9)), "recorder": dict(rec.stats), "row_checks": dict(bad),
             "dup_rows_total": sum(v["dups"] for v in rec.done.values()),
             "gap_rows_total": sum(v["gaps"] for v in rec.done.values()), "crosscheck": xcheck}
    write_json(os.path.join(out, "routing_capture_stats.json"), stats)
    print(stats)
    write_json(os.path.join(out, "config_generate.json"), {
        "model": MODEL_ID, "model_revision": model_revision(MODEL_ID), "data_dir": DATA_DIR,
        "reasoning_effort": REASONING_EFFORT, "conversation_date": CONVERSATION_DATE,
        "n_samples": args.n_samples, "seed": "sha256(f'{case_id}#s{k}')[:8], one request per sample",
        "sampling": common_kw | {"stop_token_ids": H.stop_token_ids()}, "max_model_len": MAX_MODEL_LEN,
        "vllm": {k: v for k, v in llm_kw.items() if k != "model"}, "strategies": list(by_sid),
        "limit": args.limit, "query_ids_file": args.query_ids, "seconds_total": elapsed,
        "generated_tokens": n_gen, "versions": env_versions()})


def crosscheck(by_sid, pre_dir, dec_dir):
    """Compare our decode-row top-4 sets with vLLM's own routed-expert capture (same positions)."""
    tot = Counter()
    for sid, rows in by_sid.items():
        zp, zd = np.load(os.path.join(pre_dir, f"{sid}.npz")), np.load(os.path.join(dec_dir, f"{sid}.npz"))
        for r in rows:
            b = r.get("_builtin_routed")
            if b is None:
                continue
            name = f"{r['case_id']}#{r['sample_idx']}"
            ours = zd[f"{name}.top4"].astype(np.int64)
            P = r["n_prompt_tokens"]
            theirs = np.asarray(b, np.int64)[P:P + len(ours)]
            n = min(len(ours), len(theirs))
            tot["rows_compared"] += n
            tot["rows_ours"] += len(ours)
            tot["rows_builtin_total"] += len(b)
            a_sorted, b_sorted = np.sort(ours[:n], -1), np.sort(theirs[:n], -1)
            tot["cells_set_equal"] += int((a_sorted == b_sorted).all(-1).sum())
            tot["cells"] += n * L
    if tot["cells"]:
        tot_out = dict(tot)
        tot_out["cell_set_equal_rate"] = round(tot["cells_set_equal"] / tot["cells"], 5)
        return tot_out
    return dict(tot)


if __name__ == "__main__":
    main()

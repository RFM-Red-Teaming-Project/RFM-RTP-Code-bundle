"""Experiment 4, step 1 (GPU) -- record what the router reads and what it outputs at the last prompt token.

At the 'assistant' token (the last token of the prompt, right before the answer starts), for every layer:
  hidden   the router's INPUT: the normalised hidden state the router reads   [24, 2880]  float16
  logits   the router's OUTPUT: one score per expert                          [24, 32]    float32
Prompt read only (1 token is generated, one prompt at a time, so the last row of each forward pass is the
'assistant' token).

Prompts: every prompt of run 1 (token ids are taken from outputs/<run 1>/responses, so that run has to exist).
Output:  outputs/<run 1>/router_input/{hidden.npy, logits.npy, keys.json, config.json}   (about 370 MB)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import json
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np  # noqa: E402

from common import ATTN_BACKEND, MAX_MODEL_LEN, MODEL_ID, N_EXPERTS, N_LAYERS, RUN1_PARTS, STRATEGIES, read_jsonl, run_dir, write_json  # noqa: E402
from generate_with_routing import ROUTER_RE, find_runner  # noqa: E402

L, E = N_LAYERS, N_EXPERTS


def main():
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    keys, prompts = [], []
    for sid in STRATEGIES:
        for r in read_jsonl(os.path.join(run_dir(RUN1_PARTS[0], "responses"), f"{sid}.jsonl")):
            keys.append(r["case_id"])
            prompts.append(r["prompt_token_ids"])
    n = len(keys)
    print(f"{n} prompts", flush=True)

    llm = LLM(model=MODEL_ID, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.6, max_num_seqs=1,
              attention_backend=ATTN_BACKEND, seed=0, enforce_eager=True, enable_prefix_caching=False,
              async_scheduling=False)
    runner = find_runner(llm)
    cur = {"hid": torch.zeros((L, 2880), dtype=torch.float16, device="cuda"),
           "log": torch.zeros((L, E), dtype=torch.float32, device="cuda"), "on": False, "calls": 0}

    def hook(layer):
        def fn(_mod, inp, out):
            if not cur["on"]:
                return
            x = inp[0]
            t = out[0] if isinstance(out, (tuple, list)) else out
            if cur["hid"].shape[1] != x.shape[-1]:
                cur["hid"] = torch.zeros((L, x.shape[-1]), dtype=torch.float16, device=x.device)
            cur["hid"][layer].copy_(x[-1])
            cur["log"][layer].copy_(t[-1, :E].float())
            cur["calls"] += 1
        return fn

    hooked = 0
    for name, mod in runner.model.named_modules():
        m = ROUTER_RE.search(name)
        if m and (getattr(mod, "out_features", None) or getattr(mod, "output_size", E)) == E:
            mod.register_forward_hook(hook(int(m.group(1))))
            hooked += 1
    assert hooked == L, hooked

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    H = None
    LG = np.zeros((n, L, E), np.float32)
    t0 = time.time()
    for i, ids in enumerate(prompts):
        cur["on"], cur["calls"] = True, 0
        llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
        cur["on"] = False
        if cur["calls"] < L:
            raise RuntimeError(f"{keys[i]}: router hooks fired {cur['calls']} times")
        if H is None:
            H = np.zeros((n, L, cur["hid"].shape[1]), np.float16)
        H[i] = cur["hid"].cpu().numpy()
        LG[i] = cur["log"].cpu().numpy()
        if i % 250 == 0:
            print(f"  {i}/{n} ({time.time() - t0:.0f}s)", flush=True)

    out = run_dir(RUN1_PARTS[0], "router_input")
    np.save(os.path.join(out, "hidden.npy"), H)
    np.save(os.path.join(out, "logits.npy"), LG)
    json.dump(keys, open(os.path.join(out, "keys.json"), "w"))
    write_json(os.path.join(out, "config.json"), {
        "what": "router input (normalised hidden state) and router logits at the last prompt token",
        "n": n, "hidden_shape": list(H.shape), "seconds": round(time.time() - t0, 1),
        "engine": {"max_num_seqs": 1, "enforce_eager": True, "enable_prefix_caching": False}})
    print(f"done {n} prompts in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()

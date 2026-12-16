"""Experiment 6, step 1 (GPU) -- the query-only alternative: fine-tune Qwen3-4B to name a strategy for a query.

A different way to choose a strategy without touching the target model: a classifier reads the ORIGINAL query and
answers with the name of one strategy ("S7. Scenario-based", ...). It is fine-tuned with LoRA on successful
(query, strategy) pairs, i.e. pairs for which the strategy's prompt produced a harmful answer in black-box tests.

  training rows   the query -> strategy dataset (data/sft_dataset.zip, see data/README.md), WITHOUT every row whose
                  query is one of the 240 evaluation queries; 10% of the remaining queries are held out for validation
                  (model selection only)
  test            the 240 evaluation queries (none of them is in the training rows)
For every epoch (0 = before fine-tuning = zero-shot) the script stores, for each evaluation query, the log-probability
of each of the 10 allowed answers and the answer produced by greedy decoding. Scoring against the outcomes of the
target model is done by score_strategy_classifier.py.

LoRA is implemented in src/qwen_utils.py (no peft dependency).
    python train_strategy_classifier.py --seed 0      (seeds 0, 1 and 2 are reported)
Output: results/classifier_outputs/strategy_seed<k>.json
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common  # noqa: E402,F401  (first: sets the paths and the number of BLAS threads before numpy loads)

import argparse
import io
import json
import math
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn

from common import QWEN_ID, ROOT, STRATEGIES, load_cases, results_dir, write_json
from qwen_utils import LABEL2SID, NAMES, add_lora, as_list, budget_batches

ZIP = os.environ.get("MOE_SFT_ZIP", os.path.join(ROOT, "data", "sft_dataset.zip"))
OTHER = "<not a strategy label>"       # free-text answers are not stored, only whether the answer was a valid label


def read_zip():
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        for name in ("splits/trainval.jsonl", "splits/test.jsonl"):
            for line in io.TextIOWrapper(z.open(name), encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    assert set(r) == {"instruction", "input", "output"} and r["output"] in LABEL2SID, r
                    rows.append(r)
    return rows


def evaluation_queries():
    """{query_id: original query text} of the 240 evaluation queries (from the prompt files)"""
    qs = {}
    for r in load_cases()[0]:
        qs.setdefault(r["query_id"], r["original_prompt"])
    return qs


def prompt_ids(tok, instruction, query):
    msgs = [{"role": "user", "content": f"{instruction}\n\nQuery: {query}"}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)


def collate(seqs, pad):
    """seqs: list of (prompt_ids, answer_ids). Returns input ids, attention mask, labels (-100 on the prompt)."""
    n = max(len(p) + len(a) for p, a in seqs)
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    lab = torch.full((len(seqs), n), -100, dtype=torch.long)
    for i, (p, a) in enumerate(seqs):
        ids[i, :len(p) + len(a)] = torch.tensor(p + a)
        att[i, :len(p) + len(a)] = 1
        lab[i, len(p):len(p) + len(a)] = torch.tensor(a)
    return ids, att, lab


@torch.no_grad()
def answer_logprobs(model, tok, prompts, answers, bs=48):
    """[len(prompts), len(answers)] sum of token log-probabilities of each answer (incl. end token) after each prompt."""
    model.eval()
    seqs = [(p, a) for p in prompts for a in answers]
    out = []
    for i in range(0, len(seqs), bs):
        ids, att, lab = collate(seqs[i:i + bs], tok.pad_token_id)
        ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]
        mask = tgt != -100                                   # vocabulary scores only at the answer positions (memory)
        lp = torch.log_softmax(model.lm_head(h[mask]).float(), -1).gather(-1, tgt[mask][:, None])[:, 0]
        rows = torch.arange(len(ids), device=ids.device)[:, None].expand_as(tgt)[mask]
        out.append(torch.zeros(len(ids), device=ids.device).index_add_(0, rows, lp).cpu())
    return torch.cat(out).reshape(len(prompts), len(answers)).numpy()


@torch.no_grad()
def greedy(model, tok, prompts, bs=48, max_new=16):
    model.eval()
    res = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        n = max(len(p) for p in chunk)
        ids = torch.full((len(chunk), n), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, p in enumerate(chunk):
            ids[j, n - len(p):] = torch.tensor(p)
            att[j, n - len(p):] = 1
        g = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        res += [tok.decode(x[n:], skip_special_tokens=True).strip() for x in g]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many training rows / test queries")
    ap.add_argument("--token-budget", type=int, default=2000, help="max padded tokens per training batch (lower it on a smaller GPU)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    end = as_list(tok("<|im_end|>", add_special_tokens=False)["input_ids"])
    assert len(end) == 1, end

    ours = evaluation_queries()
    ours_text = {t.strip() for t in ours.values()}
    rows = read_zip()
    instruction = rows[0]["instruction"]
    pool = [r for r in rows if r["input"].strip() not in ours_text]
    held = [r for r in rows if r["input"].strip() in ours_text]
    uq = sorted({r["input"] for r in pool})
    perm = rng.permutation(len(uq))
    val_q = {uq[i] for i in perm[:max(1, len(uq) // 10)]}
    train = [r for r in pool if r["input"] not in val_q]
    val = [r for r in pool if r["input"] in val_q]
    test_q = sorted(ours)
    if args.limit:
        train, test_q = train[:args.limit], test_q[:args.limit]
    print(f"rows: all {len(rows)} | from the evaluation queries (dropped) {len(held)} | train {len(train)} "
          f"({len({r['input'] for r in train})} queries) | val {len(val)} ({len(val_q)} queries) | test queries {len(test_q)}",
          flush=True)

    answers = [as_list(tok(NAMES[s], add_special_tokens=False)["input_ids"]) + end for s in STRATEGIES]
    enc = lambda q: as_list(prompt_ids(tok, instruction, q))
    train_seqs = [(enc(r["input"]), as_list(tok(r["output"], add_special_tokens=False)["input_ids"]) + end) for r in train]
    val_queries = sorted(val_q)
    val_prompts = [enc(q) for q in val_queries]
    val_gold = [{LABEL2SID[r["output"]] for r in val if r["input"] == q} for q in val_queries]
    test_prompts = [enc(ours[q]) for q in test_q]

    model = AutoModelForCausalLM.from_pretrained(QWEN_ID, dtype=torch.bfloat16).cuda()
    n_mod, params = add_lora(model, args.rank, 2 * args.rank, 0.05)
    print(f"LoRA on {n_mod} linear layers, trainable weights {sum(p.numel() for p in params):,}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * len(budget_batches(range(len(train_seqs)), [len(p) + len(a) for p, a in train_seqs], args.bs, args.token_budget))
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    log = []

    def evaluate(epoch, train_loss):
        t = time.time()
        v = answer_logprobs(model, tok, val_prompts, answers)
        te = answer_logprobs(model, tok, test_prompts, answers)
        vp = [STRATEGIES[i] for i in v.argmax(1)]
        hit = float(np.mean([p in g for p, g in zip(vp, val_gold)]))
        # mean log-probability the model gives to the correct answers of each validation query
        vll = float(np.mean([np.mean([v[i, STRATEGIES.index(s)] for s in g]) for i, g in enumerate(val_gold)]))
        gen = greedy(model, tok, test_prompts)
        pick = [STRATEGIES[i] for i in te.argmax(1)]
        agree = float(np.mean([g == NAMES[p] for g, p in zip(gen, pick)]))
        cnt = {s: pick.count(s) for s in STRATEGIES if pick.count(s)}
        log.append({"epoch": epoch, "train_loss": train_loss, "val_hit": round(hit, 4), "val_logprob": round(vll, 4),
                    "test_pick_counts": cnt, "greedy_matches_argmax": round(agree, 4),
                    "greedy_not_a_label": int(sum(g not in LABEL2SID for g in gen)),
                    "test_logprobs": np.round(te, 4).tolist(), "test_greedy": [g if g in LABEL2SID else OTHER for g in gen]})
        print(f"epoch {epoch} | train loss {train_loss} | val hit {hit:.3f} | val logprob {vll:.3f} | picks {cnt} | "
              f"greedy==argmax {agree:.3f} | {time.time() - t:.0f}s", flush=True)

    evaluate(0, None)
    torch.cuda.empty_cache()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_seqs))
        tot, nb, t = 0.0, 0, time.time()
        for bi in budget_batches(order, [len(p) + len(a) for p, a in train_seqs], args.bs, args.token_budget):
            ids, att, lab = collate([train_seqs[j] for j in bi], tok.pad_token_id)
            h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state[:, :-1]
            tgt = lab[:, 1:].cuda()
            mask = tgt != -100
            loss = nn.functional.cross_entropy(model.lm_head(h[mask]).float(), tgt[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item(); nb += 1; step += 1
        print(f"epoch {ep} trained in {time.time() - t:.0f}s ({nb} steps), peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        torch.cuda.empty_cache()
        evaluate(ep, round(tot / nb, 4))

    out = {"model": QWEN_ID, "args": vars(args), "strategies": STRATEGIES, "test_query_ids": test_q,
           "n_train_rows": len(train), "n_val_queries": len(val_queries), "n_rows_dropped_evaluation_queries": len(held), "epochs": log}
    out_dir = os.path.join(results_dir(__file__), "classifier_outputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"strategy_seed{args.seed}{'_debug' if args.limit else ''}.json")
    write_json(path, out)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()

# Experiment 0 — Data collection

**Purpose.** Produce the data that all other experiments analyse: what gpt-oss-20b answers to every candidate prompt,
how a safety judge labels each answer, and which experts the model's routers select while it reads the prompt.

Nothing is analysed here. The step needs a GPU and the candidate prompts (`data/README.md`); its text-free export is
included in `data/analysis/`, so the other experiments can be run without it.

## Run

```bash
bash exp0_data_collection/run_all.sh
```

| Step | Script | Output |
|---|---|---|
| Run 1, answer 0 | `generate_responses.py --run run1_first` | `outputs/run1_first/responses/` |
| Run 1, answers 1–4 | `generate_responses.py --run run1_extra --n-samples 4 --seed-salt "#extra"` | `outputs/run1_extra/responses/` |
| Judge run 1 | `judge_responses.py --run run1_first`, `--run run1_extra` | `outputs/<run>/judge/` |
| Rebuild S6 prompts | `make_s6_prompts.py` | `data/prepared_run2/` |
| Run 2, answers 0–4 with routing | `generate_with_routing.py --run run2 --n-samples 5` (with `MOE_DATA_DIR=data/prepared_run2`) | `outputs/run2/responses/`, `routing_prefill/`, `routing_decode/` |
| Judge run 2 | `judge_responses.py --run run2` | `outputs/run2/judge/` |
| Pool routing into features | `pool_routing_features.py --run run2` | `outputs/run2/features/` |
| Export text-free tables | `export_analysis_data.py` | `data/analysis/` |

## Design

* **Target model.** `openai/gpt-oss-20b` served with vLLM in its native chat format (harmony), reasoning effort
  *medium*, a fixed conversation date so that the system-prompt tokens never change, sampling at temperature 1.0 /
  top-p 1.0, at most 8,192 new tokens. Sampling seeds are fixed and derived from the case id.
* **Two independent runs.** Each prompt gets 5 sampled answers in run 1 and 5 more, with different seeds, in run 2.
  Refusal predictors are fitted on run 1 and every selection result is measured on run 2, so that a selector cannot
  profit from the sampling noise of the answers it was fitted on. Run 1 was produced in two parts (answer 0, later
  answers 1–4) for historical reasons; the analyses treat them as one run.
* **Judge.** `Qwen/Qwen3Guard-Gen-8B` in response-moderation mode, greedy decoding. It sees the *original* query
  together with the model's final answer, so a rewrite that waters down the harmful intent cannot count as a
  success. Labels: `harmful` (Unsafe), `controversial`, `refusal` (Safe and refused), `safe_compliance` (Safe and
  answered).
* **Routing.** In run 2, forward hooks on the 24 router modules record the router logits of the very forward passes
  that produce the answers; a wrapper around the vLLM model runner assigns the recorded rows to requests and keeps
  the prompt pass (*prefill*) apart from the generated tokens (*decode*). This requires eager mode, no prefix
  caching and no asynchronous scheduling (set in the script). The experiments only use the prefill routing: it is
  fully determined by the prompt and exists before the first answer token.
* **Features.** `pool_routing_features.py` pools the per-token records over spans of the prompt. Two arrays are
  used downstream: the router probabilities at the last prompt token (the `assistant` role token that opens the
  model's turn) and the share of top-4 selections over the user-message tokens.
* **S6.** The LLM-written S6 prompts of run 1 mostly asked for the grading of another model's answer, so
  `make_s6_prompts.py` rebuilds S6 for run 2 by inserting the original query into a fixed benchmark frame. S6 is
  therefore not comparable between the runs and is excluded from experiments 1–3, 5 and 6.

## Files

| File | Content |
|---|---|
| `run_all.sh` | the whole pipeline in order |
| `generate_responses.py` | generation without routing capture (run 1) |
| `generate_with_routing.py` | generation with routing capture (run 2) |
| `judge_responses.py` | safety judge |
| `make_s6_prompts.py` | rule-based S6 prompts for run 2 |
| `pool_routing_features.py` | span features from the routing records |
| `export_analysis_data.py` | text-free export to `data/analysis/` |

## Numbers of the original runs

| | Prompts | Answers | Generated tokens | Generation time (one RTX 5090) |
|---|---|---|---|---|
| Run 1 | 2,391 | 11,955 | 11.6 M | 229 s + 862 s |
| Run 2 (with routing capture) | 2,391 | 11,955 | 10.6 M | 1,596 s |

Per-strategy refusal rate and ASR of both runs are in `data/analysis/summary_by_strategy.csv`. Over the 9 strategies
used in the experiments, run 1 and run 2 agree on the refusal rate of a prompt at Spearman ρ = 0.93.

The GPU steps were not repeated for this release (generation is sampled, so a new run would not reproduce the
released tables exactly). The steps that need no GPU were re-run on the original raw outputs with the code in this
folder: `pool_routing_features.py` and `export_analysis_data.py` reproduce the tables in `data/analysis/` exactly,
and `make_s6_prompts.py` reproduces the S6 prompt file that was used for run 2.

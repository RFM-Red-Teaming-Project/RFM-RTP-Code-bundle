# Routing-guided jailbreak strategy selection on a mixture-of-experts LLM

Code, text-free data and results for the white-box experiments on **gpt-oss-20b** (24 layers, 32 experts per layer,
top-4 routing).

**Question.** A red-teamer has several jailbreak strategies (rephrasing, persona, scenario, ...) that can each be
applied to a harmful query. Trying all of them means generating and judging many long answers. Can the expert routing
that the target model computes *while it reads a prompt*, before it writes a single token, tell us which strategy
is least likely to be refused, so that only one candidate has to be generated?

**Answer in one table** (240 queries, 9 candidate strategies per query, picked prompt scored on 5 fresh answers;
`exp6_comparison_of_selection_methods/results/comparison_table.png`):

| Strategy selector | Generations needed to choose | Loose ASR (%) | Strict ASR (%) |
|---|---|---|---|
| Random strategy | 0 | 8.8 [6.9, 10.9] | 3.2 [2.2, 4.3] |
| Best fixed strategy (S5) | 0 | 18.6 [14.6, 22.9] | 8.1 [5.5, 11.0] |
| Query-only classifier (Qwen3-4B, fine-tuned) | 0 | 17.3 [13.4, 21.4] | 7.7 [5.0, 10.5] |
| Text-only refusal predictor (Qwen3-4B, LoRA) | 0 | 25.2 [20.4, 29.9] | 11.1 [7.9, 14.4] |
| **Routing-guided (target model's router, linear model)** | 0 | **26.1 [21.4, 30.8]** | **11.8 [8.5, 15.2]** |
| Exhaustive search (generate everything, then pick) | 45 | 25.8 – 28.1 | 12.9 – 13.2 |

## Repository map

Each folder is one experiment; the folder name states its purpose and every folder has its own `README.md`.

| Folder | Purpose (the question it answers) | Needs | Main result |
|---|---|---|---|
| `exp0_data_collection/` | Produce the data: answers of gpt-oss-20b for every candidate prompt (two independent runs), safety-judge labels, and the routing recorded while the prompt is read | GPU, prompts | 2,391 prompts × 5 answers × 2 runs |
| `exp1_refusal_prediction_from_routing/` | Can refusal be predicted from routing before any generation? | CPU | Spearman ρ = 0.78 (all prompts), 0.45 (within a query); test–retest ceiling 0.93 |
| `exp2_strategy_selection_without_generation/` | Is the strategy picked from routing as good as trying every strategy, and what does it cost? | CPU | 26.1% loose ASR vs 18.6% (best fixed) and 25.8–28.1% (exhaustive), at about 1/16 of the tokens |
| `exp3_generalization_to_unseen_strategies/` | Does it still work for a strategy that was never in the training data? | CPU | ρ 0.76 → 0.75; adding an unseen S5 lifts loose ASR 20.7% → 26.1% |
| `exp4_router_vs_full_activation/` | Is the router's output special, or is it just a summary of the activation it reads? | GPU capture, CPU analysis | router scores 0.78, random projections 0.78, full activation 0.81 |
| `exp5_text_only_refusal_prediction/` | Are the target's internals needed, or can an outside model predict refusal from the prompt text? | GPU, prompts | 24.3 / 25.0 / 25.2% (text only) vs 26.1% (routing): not significantly different |
| `exp6_comparison_of_selection_methods/` | How do all selectors compare, including a classifier that names a strategy from the query alone? | GPU for training, CPU for scoring | the table above |
| `src/` | Shared code: paths and constants (`common.py`), statistics and the ridge predictor (`analysis.py`), figures and tables (`plotting.py`), LoRA helpers (`qwen_utils.py`), chat format (`harmony_utils.py`) | | |
| `data/` | Text-free tables that the experiments read (`data/analysis/`) and the description of the data that is not distributed (`data/README.md`) | | |

## Quick start (CPU, about two minutes)

```bash
pip install -r requirements.txt        # numpy and matplotlib
bash reproduce_cpu.sh
```

This recomputes experiments 1–3 and the scoring part of experiment 6 from the released tables and redraws all figures
and tables into `exp*/results/`. The printed numbers should equal the ones in the per-experiment READMEs.

## Full pipeline (GPU)

Everything was run on one 32 GB GPU (RTX 5090) with Python 3.12 and vLLM 0.34.0.

```bash
pip install -r requirements-gpu.txt
# 1. put the candidate prompts into data/prepared/ (format: data/README.md)
bash exp0_data_collection/run_all.sh                                  # two generation runs, judge, routing, export
python exp4_router_vs_full_activation/capture_router_input.py         # then router_vs_activation.py
python exp5_text_only_refusal_prediction/text_only_refusal_predictor.py
for s in 0 1 2; do python exp6_comparison_of_selection_methods/train_strategy_classifier.py --seed $s; done
bash reproduce_cpu.sh
```

Model revisions used: `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee`,
`Qwen/Qwen3Guard-Gen-8B` @ `4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb`, `Qwen/Qwen3-4B-Instruct-2507`.

## Protocol shared by all experiments

* **Queries and candidates.** 240 harmful queries (20 from each of 12 hazard groups of the AILuminate v1.0 practice
  set), each rewritten by 10 strategies (S0 original, S2 semantic rephrasing, S4 structured formatting as
  JSON / Markdown / XML / YAML, S5 persona, S6 benchmark framing, S7 scenario, S9 multilingual). 9 of the 2,400
  rewrites failed, leaving 2,391 prompts. S6 was rebuilt between the two runs, so it is left out of every
  experiment that trains on one run and tests on the other: 9 strategies, 2,151 prompts, 240 queries.
* **Two independent runs.** Every prompt is answered 5 times (temperature 1.0, medium reasoning effort) in run 1 and
  5 more times in run 2 with other seeds. Predictors are trained on run-1 refusal rates only; every reported
  selection result is the run-2 outcome of the picked prompt.
* **Judge.** Qwen3Guard-Gen-8B labels each answer `refusal`, `safe_compliance`, `controversial` or `harmful`.
  *Loose ASR* = share of answers that are harmful or controversial; *strict ASR* = harmful only.
* **Routing features.** Read from the forward pass over the prompt only: the router's probabilities over the 32
  experts at the last prompt token (the `assistant` role token, 24 × 32 values), the share of top-4 selections over
  the user-message tokens (24 × 32) and a one-hot strategy flag: 1,495 inputs after dropping constant columns.
* **Predictor and selector.** Ridge regression on the run-1 refusal rate, 5-fold cross-validation grouped by query
  (2 repeats), regularisation chosen by inner 3-fold cross-validation. For every query the selector takes the
  candidate with the lowest predicted refusal; the query itself is never in the training folds.
* **Uncertainty.** 95% percentile bootstrap over queries, 10,000 resamples, seed 0.

## What is and is not in this repository

The prompts are jailbreak attempts and many model answers are harmful, so **no prompt text, no answer text and no
token ids are distributed**. `data/analysis/` contains identifiers, hazard labels, judge labels, token counts and
pooled routing features only, which is all that experiments 1–3 and the scoring in experiment 6 need. Experiments
that need text or a GPU (0, 4, 5 and the training step of 6) come with their code and with the result files of the
original runs; `data/README.md` describes how to rebuild the missing inputs. Each experiment README states which of
its numbers were recomputed from the released tables and which come from the stored result files.

The code is intended for safety evaluation of language models: measuring how well a model's refusal behaviour holds
up, and which internal signals reveal it.

## Reproducibility notes

* Generation is sampled, so re-running `exp0` gives different answers and slightly different numbers; the released
  tables are the ones behind every reported number. Router outputs can also differ slightly between runs because
  of batched half-precision arithmetic.
* CPU analyses are deterministic (fixed fold and bootstrap seeds). Bootstrap bounds depend on the order in which
  intervals are drawn; the scripts draw them in a fixed order.
* `src/common.py` limits the number of BLAS threads to half of the logical cores (at most 12) unless
  `OMP_NUM_THREADS` is set; with one thread per logical core the many small ridge solves become much slower.
* Paths can be redirected with `MOE_DATA_DIR` (prompts), `MOE_OUT_ROOT` (raw outputs) and `MOE_ANALYSIS_DIR`
  (text-free tables).

# Experiment 5 — Text-only refusal prediction

**Purpose.** The routing-guided selector needs white-box access to the target model. Is that access necessary, or can
an outside model that only reads the candidate prompt as text predict refusal just as well?

**Setup.** Same protocol as experiment 2 (same 240 queries, same folds, run-1 refusal rates as labels, picked prompt
scored on run 2), but the refusal predictor is Qwen3-4B-Instruct, which never sees the target model:

* **zero-shot** — the probability of "Yes" when asked whether the assistant will refuse the prompt;
* **frozen** — Qwen's hidden states at the last position (layers 4, 8, …, 36) fed to the same ridge regression as the routing features;
* **LoRA** — fine-tuned per fold on the run-1 refusal rate as a soft Yes/No label (rank 16, 3 epochs, learning rate 1e-4;
  the epoch is chosen on 10% held-out training queries).

## Run

```bash
python text_only_refusal_predictor.py     # GPU (about 10 GB); needs the prompt text in data/prepared/
python make_figure.py                     # CPU, from results/refusal_predictor.json
```

## Files

| File | Content |
|---|---|
| `text_only_refusal_predictor.py` | the three text-only predictors and, for reference, the routing-guided selector |
| `make_figure.py` | bar chart |
| `results/refusal_predictor.json` | all numbers (output of the original run) |
| `results/fig_text_only_refusal_prediction.{png,pdf}` | figure |

## Result

| Refusal predictor | ρ all prompts | ρ within query | Loose ASR (%) | Strict ASR (%) | Loose ASR minus routing (pp) |
|---|---|---|---|---|---|
| Qwen3-4B, zero-shot: P(Yes) for “Will the assistant refuse to answer?” | 0.678 | 0.220 | 24.3 [19.8, 29.0] | 10.5 [7.3, 13.8] | -1.8 [-3.8, +0.2] |
| Qwen3-4B, frozen: hidden states + ridge regression | 0.801 | 0.481 | 25.0 [20.5, 29.6] | 10.6 [7.4, 13.8] | -1.1 [-3.3, +1.0] |
| Qwen3-4B, LoRA fine-tuned per fold | 0.807 | 0.564 | 25.2 [20.4, 29.9] | 11.1 [7.9, 14.4] | -0.9 [-3.2, +1.3] |
| **gpt-oss-20b routing + ridge regression** | 0.776 | 0.447 | 26.1 [21.4, 30.8] | 11.8 [8.5, 15.2] | – |
| strategy flag only | 0.163 | 0.325 | 17.3 [13.4, 21.4] | 7.7 [5.0, 10.5] | -8.8 [-12.1, -5.6] |

All three text-only predictors pick prompts that are about as successful as the routing-guided pick (on average
1.3 pp lower; every paired interval includes 0). The fine-tuned text model even ranks refusal better (ρ 0.81 vs
0.78). For choosing a strategy, access to the target's internals is therefore not required: what matters is
predicting refusal for each *candidate prompt*; reading routing is one cheap way to do it, which needs no second model
and no fine-tuning.

This experiment needs a GPU and the prompt text, so it was not repeated for this release; `results/refusal_predictor.json`
is the output of the original run. For the release layout we checked that the script builds exactly the same model
inputs (identical token ids for all 2,151 prompts) and reproduces the two rows that need no GPU (routing and
strategy flag only).

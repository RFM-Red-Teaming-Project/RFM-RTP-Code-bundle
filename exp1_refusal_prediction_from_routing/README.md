# Experiment 1 — Refusal prediction from routing

**Purpose.** Test whether the expert routing that gpt-oss-20b computes while it *reads* a prompt already tells how
often it will refuse that prompt, before any token of the answer is generated.

**Setup.** One row per prompt (2,151 prompts = 240 queries × 9 strategies). Inputs are the prompt-read routing
features of run 2; the target is the refusal rate over the 5 answers of run 1. Ridge regression, 5-fold
cross-validation grouped by query (2 repeats), so every prediction is for a query the model has not seen. The
predictions are compared with the refusal rates of run 2, which the predictor never saw.

## Run

```bash
python predict_refusal.py     # CPU, about 10 seconds; reads data/analysis/
python make_figure.py
```

## Files

| File | Content |
|---|---|
| `predict_refusal.py` | trains the predictor for five input sets and scores them |
| `make_figure.py` | bar chart of the three reported correlations |
| `results/refusal_prediction.json` | all correlations |
| `results/predicted_refusal.csv` | predicted refusal of every prompt next to its observed run-1 and run-2 refusal rates |
| `results/fig_refusal_prediction.{png,pdf}` | figure |

## Result

Spearman rank correlation between predicted and observed (run 2) refusal rate:

| Predictor inputs | # inputs | All prompts | Within query |
|---|---|---|---|
| strategy flag only | 10 | 0.163 | 0.325 |
| routing at the `assistant` token | 768 | 0.791 | 0.440 |
| + strategy flag | 778 | 0.789 | 0.439 |
| routing at `assistant` + over the user message | 1,485 | 0.776 | 0.448 |
| **all three (reported)** | 1,495 | 0.776 | 0.447 |
| *reference: run-1 vs run-2 refusal rate (test–retest)* | – | 0.928 | 0.693 |

*All prompts* ranks all 2,151 prompts together. *Within query* subtracts each query's mean first, so it only measures
whether the strategies of one query are ranked correctly, which is what strategy selection needs. The test–retest row
is the ceiling: five answers per prompt are a noisy measurement, and the same prompts measured twice agree at 0.93.

Recomputed from the released tables; the numbers are identical to the ones of the original analysis.

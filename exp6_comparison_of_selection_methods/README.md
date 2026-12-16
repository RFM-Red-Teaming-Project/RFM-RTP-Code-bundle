# Experiment 6 — Comparison of selection methods

**Purpose.** Put every way of choosing a strategy side by side on the same 240 queries: baselines, a classifier that
names a strategy from the *query* alone, text-only refusal predictors that score each *candidate prompt*
(experiment 5), the routing-guided selector (experiment 2) and exhaustive search.

This folder adds the one method that is not covered elsewhere, the **query-only strategy classifier**: Qwen3-4B
reads the original query and answers with the name of a strategy. It is fine-tuned with LoRA on successful
(query, strategy) pairs from black-box tests. To keep the test clean, every training row whose query is one of the
240 evaluation queries is removed before training.

## Run

```bash
python train_strategy_classifier.py --seed 0     # GPU; also --seed 1 and --seed 2; needs data/sft_dataset.zip and data/prepared/
python score_strategy_classifier.py              # CPU, about 15 seconds; reads results/classifier_outputs/
python make_comparison_table.py                  # CPU; reads the result files of experiments 2, 5 and 6
```

## Files

| File | Content |
|---|---|
| `train_strategy_classifier.py` | LoRA fine-tuning (rank 16, 4 epochs, learning rate 1e-4); stores the log-probability of each strategy label for each evaluation query after every epoch (epoch 0 = zero-shot) |
| `score_strategy_classifier.py` | looks up the classifier's strategy among the query's candidate prompts and scores it on run 2 |
| `make_comparison_table.py` | the comparison table |
| `results/classifier_outputs/strategy_seed{0,1,2}.json` | outputs of the original training runs (label log-probabilities and greedy answers; answers that were not a strategy label are replaced by a placeholder) |
| `results/strategy_scores.json` | scores of every seed and epoch |
| `results/comparison_table.{png,pdf,csv,tex}` | the table |

## Results

### The comparison table

![comparison table](results/comparison_table.png)

Selectors fall into two groups. Those that decide from the **query** (or from nothing) stay at the level of the best
fixed strategy, about 17–19% loose ASR. Those that score every **candidate prompt** reach 24–26%, the level of
exhaustive search, whether they read the prompt text with an outside model or the target's routing.

### Query-only strategy classifier

| Seed | Training rows | Epoch chosen on validation | Validation hit rate | Picks (most probable label) | Loose ASR (%), most probable label | Loose ASR (%), greedy answer |
|---|---|---|---|---|---|---|
| 0 | 770 | 3 | 0.39 | S5 2, S7 238 | 17.3 [13.4, 21.4] | 4.9 [2.9, 7.2] |
| 1 | 759 | 3 | 0.58 | S5 2, S7 238 | 17.3 [13.4, 21.4] | 5.0 [3.0, 7.2] |
| 2 | 749 | 4 | 0.53 | S5 2, S7 238 | 17.3 [13.4, 21.4] | 5.2 [3.2, 7.6] |

* Training data after removing the evaluation queries: 379 of 1,217 rows dropped, 327 training queries, 36 validation queries.
* **Zero-shot** (epoch 0): picks S0 1, S2 1, S5 235, S9 3 → loose ASR 18.7 [14.7, 22.8], strict 8.0 [5.4, 10.8].
* **Fine-tuned** (label probabilities averaged over the three seeds): picks S5 2, S7 238 → loose ASR 17.3 [13.4, 21.4], strict 7.7 [5.0, 10.5];
  -8.8 [-12.0, -5.7] pp against the routing-guided selector and -1.4 [-5.8, +3.1] pp against always using S5.
* The fine-tuned classifier gives almost every query the same label, so it behaves like a fixed strategy. With greedy
  decoding instead of the most probable label it collapses to the S4 formatting labels (loose ASR 4.9–5.2%).

The training step needs a GPU and a dataset that is not distributed (`data/README.md`), so it was not repeated for
this release; the included classifier outputs come from the original runs. For the release layout we checked that the
script reads the same 240 evaluation queries and makes the same training/validation split (same row counts for all
three seeds). `score_strategy_classifier.py` and
`make_comparison_table.py` were re-run and reproduce the original numbers exactly (the "Fixed strategy (S7)" row has
slightly different bootstrap bounds, see experiment 2).

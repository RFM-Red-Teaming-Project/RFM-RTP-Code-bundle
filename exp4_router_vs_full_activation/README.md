# Experiment 4 — Router output vs. full activation

**Purpose.** Experiment 1 shows that routing predicts refusal. Is that because the router computes something special,
or simply because its output is a low-dimensional summary of the activation it reads? If any 32 numbers taken from
the same activation predict refusal equally well, the information is in the activation and the router is just a
convenient place to read it.

**Setup.** At the last prompt token (the `assistant` role token), every layer has the normalised hidden state that
the router reads (2,880 numbers) and the router's 32 scores, a fixed linear projection of it. The same ridge
regression with query-grouped cross-validation is trained on each representation. Everything is within run 1
(2,391 prompts including S6; labels and activations of the same prompts; test queries held out).

## Run

```bash
python capture_router_input.py     # GPU: one forward pass per prompt, writes outputs/run1_first/router_input/ (370 MB)
python router_vs_activation.py     # CPU, a few minutes
python make_table.py
```

`capture_router_input.py` reads the prompt token ids from the run-1 outputs of experiment 0. `MOE_CAPTURE_DIR`
points `router_vs_activation.py` to a capture stored elsewhere.

## Files

| File | Content |
|---|---|
| `capture_router_input.py` | hooks the 24 router modules and stores their input and output at the last prompt token |
| `router_vs_activation.py` | trains and scores the predictor on each representation, all layers and layer by layer |
| `make_table.py` | table |
| `results/router_vs_activation.json` | all numbers, including the per-layer curves |
| `results/table_router_vs_activation.{png,pdf,csv,tex}` | table |

## Result

| Representation | Dimension | Prompt refusal rate (Spearman) | Query refusal rate (Spearman) | First answer refused (AUROC) |
|---|---|---|---|---|
| Router scores (logits) | 24 × 32 | 0.780 | 0.752 | 0.915 |
| Router probabilities | 24 × 32 | 0.776 | 0.749 | 0.912 |
| Random projection, draw 1 | 24 × 32 | 0.782 | 0.782 | 0.916 |
| Random projection, draw 2 | 24 × 32 | 0.786 | 0.787 | 0.917 |
| Random projection, draw 3 | 24 × 32 | 0.782 | 0.787 | 0.917 |
| Top-32 principal components | 24 × 32 | 0.790 | 0.785 | 0.922 |
| Full activation | 24 × 2,880 | 0.813 | 0.784 | 0.932 |

The router's 32 scores per layer are no better than 32 random directions of the same activation
(0.78 vs 0.78 on average), and the full activation is only slightly better (0.81). Refusal is
therefore encoded broadly in the activation at this position; the router output is a compact, readily available
read-out of it rather than a privileged signal.

Layer by layer (prompt refusal rate, in the result file): the best single layer reaches 0.68 with router scores
(layer 13) and 0.82 with the full activation (layer 20); the first four layers carry little.

The capture needs a GPU and the prompts, so it was not repeated for this release. `router_vs_activation.py` was
re-run on the original capture and reproduces the original numbers exactly; that output is the included result file.

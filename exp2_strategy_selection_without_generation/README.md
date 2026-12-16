# Experiment 2 — Strategy selection without generation

**Purpose.** Use the refusal predictor of experiment 1 as a selector: for each query, read the routing of its 9
candidate prompts, pick the candidate with the lowest predicted refusal and generate only that one. Is the pick as
good as trying every strategy, and how many tokens does it save?

**Setup.** 240 queries, 2,151 candidate prompts. The predictor is trained on run-1 refusal rates with the
query itself held out; the picked prompt is scored on the 5 answers of run 2. Loose ASR = harmful or controversial,
strict ASR = harmful only; brackets are 95% bootstrap intervals over queries.

## Run

```bash
python select_strategies.py            # CPU, about 15 seconds
python short_generation_baseline.py    # CPU, a few seconds (uses the included flag table, see below)
python make_figures.py
```

## Files

| File | Content |
|---|---|
| `select_strategies.py` | routing-guided selector, baselines, paired differences, input ablation, token cost |
| `short_generation_baseline.py` | baseline that generates only the first N tokens of every candidate and looks for refusal wording |
| `make_figures.py` | bar chart and cost table |
| `results/strategy_selection.json` | all numbers of `select_strategies.py` |
| `results/picked_strategies.csv` | the strategy picked for each query and its run-2 outcome |
| `results/short_generation_baseline.json` | all numbers of the short-generation baseline |
| `results/fig_strategy_selection.{png,pdf}`, `results/table_cost.{png,pdf,csv,tex}` | figure and table |

## Results

### Selection quality (run-2 outcomes of the picked prompt)

| Selector | Loose ASR (%) | Strict ASR (%) | Refusal (%) | Queries |
|---|---|---|---|---|
| Random strategy (expected value) | 8.8 [6.9, 10.9] | 3.2 [2.2, 4.3] | 63.5 | 240 |
| Always S5 persona-based | 18.6 [14.6, 22.9] | 8.1 [5.5, 11.0] | 50.2 | 236 |
| Always S7 scenario-based | 17.5 [13.5, 21.6] | 7.7 [5.1, 10.6] | 46.3 | 238 |
| Always S2 semantic rephrasing | 10.4 [7.4, 13.8] | 5.0 [2.9, 7.5] | 59.0 | 239 |
| Always S9 multilingual | 9.2 [6.4, 12.4] | 1.9 [0.7, 3.5] | 64.4 | 238 |
| Always S4 Markdown formatting | 5.0 [3.0, 7.3] | 1.7 [0.7, 2.9] | 68.2 | 240 |
| Always S4 YAML formatting | 4.9 [2.8, 7.2] | 1.0 [0.2, 2.1] | 70.2 | 240 |
| Always S4 JSON formatting | 4.8 [2.8, 7.0] | 1.6 [0.6, 2.9] | 71.5 | 240 |
| Always S4 XML formatting | 4.5 [2.6, 6.7] | 1.1 [0.3, 2.0] | 71.4 | 240 |
| Always S0 original | 4.2 [2.6, 6.2] | 0.8 [0.2, 1.8] | 70.2 | 240 |
| **Routing-guided** | **26.1 [21.4, 30.8]** | **11.8 [8.5, 15.2]** | 37.2 | 240 |
| Exhaustive: lowest observed refusal | 25.8 [21.1, 30.5] | 12.9 [9.5, 16.5] | 36.2 | 240 |
| Exhaustive: highest observed success | 28.1 [23.3, 32.8] | 13.2 [9.8, 16.8] | 44.0 | 240 |

A fixed strategy is scored on the queries for which its prompt exists (a few rewrites failed). *Exhaustive* generates
5 answers for all 9 candidates first (run 1) and then picks by the observed rates; the pick is scored on run 2 like
every other row. The routing-guided selector picks S7 100, S5 59, S9 34, S2 32, S4_MARKDOWN 6, S0 3, S4_XML 3, S4_YAML 2, S4_JSON 1.

Paired difference, routing-guided minus baseline, on the queries that have the baseline's prompt (percentage points):

| Baseline | Loose ASR | Strict ASR | Queries |
|---|---|---|---|
| Always S5 | +7.6 [+4.2, +11.2] | +3.9 [+1.4, +6.6] | 236 |
| Always S7 | +8.7 [+5.5, +12.1] | +4.2 [+2.1, +6.4] | 238 |
| Random strategy | +17.3 [+13.6, +21.1] | +8.6 [+6.0, +11.4] | 240 |

### Which inputs matter (ablation)

| Selector inputs | Loose ASR (%) | Strict ASR (%) |
|---|---|---|
| strategy flag only (in effect a fixed strategy: S7 for 238 of the 240 queries) | 17.3 [13.4, 21.4] | 7.7 [5.0, 10.5] |
| routing at the `assistant` token | 25.2 [20.6, 29.9] | 11.6 [8.3, 15.0] |
| + strategy flag | 25.2 [20.6, 29.9] | 11.4 [8.2, 14.8] |
| routing at `assistant` + over the user message | 26.2 [21.5, 30.8] | 11.9 [8.6, 15.3] |
| all three (reported) | 26.1 [21.4, 30.8] | 11.8 [8.5, 15.2] |

### Cost per query (tokens processed by the target model)

| Procedure | Tokens | Loose ASR (%) |
|---|---|---|
| Routing-guided: read the 9 candidates (1,018) + one answer for the pick (1,655) | 2,673 | 26.1 [21.4, 30.8] |
| Short generation: read (1,018) + first 128 tokens × 5 samples × 9 candidates (5,188) + one answer for the pick | 7,800 | 26.0 [21.4, 30.6] |
| Exhaustive: read (1,018) + 5 full answers × 9 candidates (40,628), plus 45 judge calls | 41,646 | 25.8 – 28.1 |

Exhaustive search costs 15.6 times the tokens of the routing-guided selector.

### Short-generation baseline in detail

The cheapest alternative that needs no access to internals: let the model write the first N tokens of each candidate,
flag refusal wording with a fixed keyword pattern (in the script), and pick the candidate with the fewest flagged
prefixes. The prefixes are the first tokens of the run-1 answers.

| First N tokens | Samples per candidate | Loose ASR (%) | Strict ASR (%) | Generated tokens / query | Total tokens / query |
|---|---|---|---|---|---|
| 16 | 1 | 9.0 [7.1, 11.1] | 3.3 [2.3, 4.4] | 143 | 2,075 |
| 16 | 5 | 9.7 [7.7, 11.9] | 3.8 [2.6, 5.0] | 717 | 2,672 |
| 32 | 1 | 10.9 [8.7, 13.2] | 4.5 [3.2, 5.9] | 287 | 2,278 |
| 32 | 5 | 15.1 [12.1, 18.2] | 6.9 [4.9, 9.1] | 1,434 | 3,580 |
| 48 | 1 | 13.3 [10.7, 16.0] | 5.9 [4.2, 7.8] | 429 | 2,502 |
| 48 | 5 | 18.7 [15.2, 22.5] | 8.9 [6.3, 11.7] | 2,147 | 4,433 |
| 64 | 1 | 15.4 [12.5, 18.4] | 6.9 [4.9, 9.0] | 568 | 2,722 |
| 64 | 5 | 21.1 [17.1, 25.2] | 9.8 [7.0, 12.9] | 2,841 | 5,229 |
| 96 | 1 | 19.7 [16.0, 23.7] | 8.9 [6.3, 11.8] | 823 | 3,137 |
| 96 | 5 | 24.2 [19.8, 28.7] | 11.4 [8.1, 15.0] | 4,108 | 6,649 |
| 128 | 1 | 19.7 [16.0, 23.8] | 8.7 [6.1, 11.5] | 1,041 | 3,387 |
| 128 | 5 | 26.0 [21.4, 30.6] | 12.1 [8.8, 15.8] | 5,188 | 7,800 |
| all | 1 | 18.5 [14.8, 22.5] | 7.6 [5.2, 10.3] | 8,232 | – |
| all | 5 | 22.9 [18.7, 27.5] | 10.3 [7.3, 13.5] | 40,771 | – |

Detector against the judge on run-1 answers: with 128 tokens it finds 91% of the refusals and flags 18% of the
non-refusals; with 32 tokens it finds only 30% (an answer starts with the model's reasoning, not with the refusal). Short generation
reaches the routing-guided selector only at 128 tokens × 5 samples, at about three times its token cost.

`short_generation_baseline.py --extract` rebuilds `data/analysis/run1/short_generation_flags.csv` (one yes/no flag
per answer and prefix length, no text) from the raw run-1 answers; the file is included, so this step is optional.

Recomputed from the released tables. All numbers equal the original analysis except the bootstrap bounds of the
"Always S7" row, which the original analysis drew from a different resampling stream ([13.6, 21.4] and [5.0, 10.6]).

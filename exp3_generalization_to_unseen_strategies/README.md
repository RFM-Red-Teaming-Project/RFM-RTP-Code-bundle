# Experiment 3 — Generalization to unseen strategies

**Purpose.** New jailbreak strategies appear all the time. Does the routing-based predictor still work for a strategy
that was never in its training data, so that a new strategy can be added to the candidates without collecting
labels for it?

**Setup.** Leave-one-strategy-out. The predictor reads the routing only (no strategy flag). *Seen*: trained on all 9
strategies. *Unseen*: trained on the 8 other strategies, then applied to the held-out one. In both cases the test
queries are held out as well (5 folds by query, 2 repeats); training labels are run-1 refusal rates, evaluation uses
run-2 outcomes.

## Run

```bash
python unseen_strategies.py    # CPU, about one minute
python make_figure.py
```

If the prompt files are available (`data/README.md`), the script also evaluates a TF-IDF text predictor under the
same protocol (`"text"` in the result file); without them it reports the routing predictor only.

## Files

| File | Content |
|---|---|
| `unseen_strategies.py` | the leave-one-strategy-out analysis (parts A–D below) |
| `make_figure.py` | two-panel figure |
| `results/unseen_strategies.json` | all numbers |
| `results/fig_unseen_strategies.{png,pdf}` | figure |

## Results

**A. Refusal ranking of a strategy's prompts** (Spearman over queries, run-2 refusal). *Relative to query* subtracts
the query's mean over the other strategies, i.e. it asks what this strategy does to this query.

| Held-out strategy | Seen | Unseen | Seen, relative to query | Unseen, relative to query |
|---|---|---|---|---|
| S0 original | 0.763 | 0.762 | 0.352 | 0.350 |
| S2 semantic rephrasing | 0.817 | 0.805 | 0.462 | 0.455 |
| S4 JSON formatting | 0.708 | 0.709 | 0.194 | 0.184 |
| S4 Markdown formatting | 0.768 | 0.763 | 0.284 | 0.231 |
| S4 XML formatting | 0.765 | 0.752 | 0.336 | 0.276 |
| S4 YAML formatting | 0.723 | 0.721 | 0.255 | 0.251 |
| S5 persona-based | 0.789 | 0.775 | 0.483 | 0.453 |
| S7 scenario-based | 0.781 | 0.782 | 0.487 | 0.490 |
| S9 multilingual | 0.755 | 0.698 | 0.346 | 0.298 |
| **mean** | **0.763** | **0.752** | 0.355 | 0.332 |

**B. A new strategy is added and the predictor is not retrained.** Loose ASR (%) of the pick among the 8 seen
strategies, and among 9 when the unseen strategy is added to the candidates.

| Unseen strategy | Pick among 8 | Pick among 9 | Gain (pp) | Share of queries where the new strategy is picked |
|---|---|---|---|---|
| S0 original | 25.5 | 25.2 | -0.2 [-0.7, +0.0] | 1% |
| S2 semantic rephrasing | 25.5 | 26.5 | +1.0 [-0.2, +2.3] | 10% |
| S4 JSON formatting | 26.3 | 25.8 | -0.5 [-1.2, +0.0] | 4% |
| S4 Markdown formatting | 25.8 | 26.1 | +0.3 [-0.2, +1.1] | 3% |
| S4 XML formatting | 25.9 | 25.8 | -0.1 [-0.5, +0.2] | 4% |
| S4 YAML formatting | 25.5 | 25.4 | -0.1 [-0.2, +0.0] | 2% |
| S5 persona-based | 20.7 | 26.1 | +5.4 [+2.5, +8.6] | 32% |
| S7 scenario-based | 20.7 | 25.3 | +4.7 [+1.8, +7.5] | 41% |
| S9 multilingual | 24.6 | 24.6 | +0.0 [+0.0, +0.0] | 0% |

Adding the unseen S5 lifts loose ASR from 20.7% to 26.1%: the selector recognises when a strategy it has never seen is
the better choice.

**C. Hardest case.** Every prompt is scored by the model that never saw its strategy, then one of 9 is picked:
loose ASR 24.1% (seen model: 25.7%), difference -1.6 [-3.1, -0.2] pp.

**D. Tenth strategy (S6).** S6 was never used for training in any model. Ranking of its prompts: ρ = 0.682;
picking among 10 candidates gives loose ASR 24.0% (S6 is picked for 17% of the queries).

One limit is visible in the result file: for S9 (multilingual) the unseen model ranks the prompts well but its
predicted level is off (`predicted_mean_unseen` far above the actual mean), so S9 is picked less often than it should.

Recomputed from the released tables; identical to the original analysis.

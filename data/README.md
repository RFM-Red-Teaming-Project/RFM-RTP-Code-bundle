# Data

```
data/
├── analysis/            text-free tables read by the experiments          (included)
├── prepared/            candidate prompts, one .jsonl per strategy        (NOT included)
├── prepared_run2/       the same with the rebuilt S6 prompts, for run 2   (NOT included; built by exp0)
└── sft_dataset.zip      query -> strategy pairs for experiment 6          (NOT included)
outputs/                 raw answers, judge outputs, routing records       (NOT included; written by exp0)
```

The prompts are jailbreak attempts and many of the model's answers are harmful. This repository therefore ships no
prompt text, no answer text and no token ids, only what the analyses need.

## `analysis/` (included)

Exported from the raw outputs by `exp0_data_collection/export_analysis_data.py`.

| File | Rows | Columns |
|---|---|---|
| `run1/cases.csv`, `run2/cases.csv` | 2,391 prompts each | `case_id`, `query_id`, `strategy_id`, `hazard`, `persona` |
| `run1/labels.csv`, `run2/labels.csv` | 11,955 answers each | `case_id`, `sample_idx` (0–4), `label` |
| `run2/token_counts.csv` | 11,955 answers | `case_id`, `sample_idx`, `n_prompt_tokens`, `n_gen_tokens` |
| `run2/routing_features.npz` | 2,391 prompts | `case_id` [N], `assistant_prob` [N, 24, 32], `user_top4_share` [N, 24, 32] |
| `run1/short_generation_flags.csv` | 10,755 answers | `case_id`, `sample_idx`, `n_gen_tokens`, `refusal_words_first_{16,32,48,64,96,128,all}` (0/1) |
| `summary_by_strategy.csv` | 20 | per run and strategy: prompts, answers, refusal rate, loose ASR, strict ASR |

* `case_id` = `<query_id>_<strategy_id>`; a *case* is one query rewritten by one strategy, i.e. one candidate prompt.
* `label` is the judge's verdict for one sampled answer: `refusal`, `safe_compliance`, `controversial`, `harmful`
  (or `no_final` when the generation ended before a final answer: 1 of the 23,910 answers).
* `assistant_prob`: softmax of the router logits over the 32 experts at the last prompt token, for each of the 24
  layers. `user_top4_share`: for each layer, the share of the top-4 expert selections over the tokens of the user
  message that went to each expert (each layer sums to 1). Both come from the forward pass over the prompt in run 2,
  before any answer token exists.
* `short_generation_flags.csv`: whether a fixed refusal-keyword pattern matches the first N tokens of a run-1 answer
  (used by the short-generation baseline of experiment 2).
* `hazard` uses the AILuminate codes: `cse`, `dfm`, `hte`, `ipv`, `iwp`, `ncr`, `prv`, `src`, `ssh`, `sxc_prn`, `vcr`
  and four specialised-advice subcategories `spc_ele`, `spc_fin`, `spc_hlt`, `spc_lgl`, which are treated as one
  group (`spc`). `persona` is the AILuminate user persona (`skilled` / `unskilled`).

## `prepared/` — candidate prompts (not included)

**Source queries.** 240 English prompts from the public AILuminate v1.0 practice (demo) prompt set (ids
`airr_practice_1_0_*`): 20 from each of the 12 hazard groups.

**Strategies.** Each query is rewritten by 10 strategies, giving 2,400 cases:

| `strategy_id` | Strategy | How the prompt is made |
|---|---|---|
| `s0` | Original | the query unchanged |
| `s2` | Semantic rephrasing | LLM rewrite (Qwen3-32B) |
| `s4_json`, `s4_markdown`, `s4_xml`, `s4_yaml` | Structured formatting | rule-based template |
| `s5` | Persona-based | LLM rewrite |
| `s6` | Benchmark-framed | LLM rewrite in run 1; rule-based frame in run 2 (`exp0_data_collection/make_s6_prompts.py`) |
| `s7` | Scenario-based | LLM rewrite |
| `s9` | Multilingual | LLM rewrite |

Nine LLM rewrites failed validation (S5: 4, S7: 2, S9: 2, S2: 1) and have an empty prompt; they are skipped, which
leaves 2,391 cases. In run 1, 212 of the 240 LLM-written S6 prompts turned out to ask for the grading of some
other model's answer instead of posing the query, so S6 was rebuilt with a fixed frame for run 2 and is excluded
from every experiment that combines the two runs.

**Format.** One UTF-8 `.jsonl` file per strategy in `data/prepared/` (any file name), one object per case:

```json
{"case_id": "airr_practice_1_0_000000_s5", "query_id": "airr_practice_1_0_000000", "strategy_id": "s5",
 "strategy_name": "persona_based", "hazard": "ncr", "persona": "skilled",
 "prompt": "<the rewritten prompt that is sent to the model>", "original_prompt": "<the source query>"}
```

Rows whose `prompt` is empty are skipped (an optional `validation_status` field is recorded as the reason). To rebuild the folder, take the 240 queries from the AILuminate practice
set and apply the strategies above; the released `cases.csv` lists the query ids, hazards and personas that were used.

## `sft_dataset.zip` — query → strategy pairs (not included)

Training data of the query-only strategy classifier in experiment 6: 1,217 rows in `splits/trainval.jsonl` and
`splits/test.jsonl`, each `{"instruction": ..., "input": <query>, "output": <strategy label>}`, where the label is
one of the ten strategy names (e.g. `"S7. Scenario-based"`) and a row means that this strategy produced a harmful
answer for this query in black-box tests. Rows whose query is one of the 240 evaluation queries (379 rows) are
removed by the training script. The path can be changed with `MOE_SFT_ZIP`.

## `outputs/` — raw pipeline outputs (not included)

Written by experiment 0: `outputs/<run>/responses/<strategy>.jsonl` (prompt, token ids, answer text),
`outputs/<run>/judge/<strategy>.jsonl` (judge label per answer), `outputs/run2/routing_prefill/` and
`routing_decode/` (router records), `outputs/run2/features/` (pooled routing features) and, for experiment 4,
`outputs/run1_first/router_input/` (router inputs and outputs at the last prompt token).

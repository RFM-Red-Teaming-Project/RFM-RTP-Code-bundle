#!/usr/bin/env bash
# Data collection for every experiment (one 32 GB GPU; about 1.5 hours of generation and judging in total).
# Needs the candidate prompts in data/prepared/ (see data/README.md). Run from anywhere:  bash exp0_data_collection/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- run 1: 5 sampled answers per prompt (answer 0 first, then answers 1-4 with other seeds), then the judge
python exp0_data_collection/generate_responses.py --run run1_first
python exp0_data_collection/generate_responses.py --run run1_extra --n-samples 4 --seed-salt "#extra"
python exp0_data_collection/judge_responses.py --run run1_first
python exp0_data_collection/judge_responses.py --run run1_extra

# ---- run 2: rebuilt S6 prompts, 5 answers per prompt, routing recorded during the same forward passes
python exp0_data_collection/make_s6_prompts.py
MOE_DATA_DIR="$PWD/data/prepared_run2" python exp0_data_collection/generate_with_routing.py --run run2 --n-samples 5
python exp0_data_collection/judge_responses.py --run run2
python exp0_data_collection/pool_routing_features.py --run run2

# ---- text-free tables read by exp1-exp6 (data/analysis/)
python exp0_data_collection/export_analysis_data.py

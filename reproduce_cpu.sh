#!/usr/bin/env bash
# Recompute everything that needs no GPU from the released tables in data/analysis/ (about two minutes on a desktop CPU)
# and redraw every figure and table. Results are written to exp*/results/.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

$PY exp1_refusal_prediction_from_routing/predict_refusal.py
$PY exp1_refusal_prediction_from_routing/make_figure.py

$PY exp2_strategy_selection_without_generation/select_strategies.py
$PY exp2_strategy_selection_without_generation/short_generation_baseline.py
$PY exp2_strategy_selection_without_generation/make_figures.py

$PY exp3_generalization_to_unseen_strategies/unseen_strategies.py
$PY exp3_generalization_to_unseen_strategies/make_figure.py

$PY exp4_router_vs_full_activation/make_table.py                  # from the included result file (the analysis needs the GPU capture)
$PY exp5_text_only_refusal_prediction/make_figure.py              # from the included result file (the predictors need a GPU)

$PY exp6_comparison_of_selection_methods/score_strategy_classifier.py
$PY exp6_comparison_of_selection_methods/make_comparison_table.py
echo "done"

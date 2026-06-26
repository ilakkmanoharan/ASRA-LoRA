#!/usr/bin/env bash
# End-to-end HypothesisLoRA pipeline: train → eval → Kaggle cache → Phase 7 notebook
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m pip install -q -r requirements-train.txt

python3 train/hypothesis_lora_sft.py --max-rows 5000 --max-steps 120
python3 eval/hypothesis_lora_eval.py --max-eval-rows 100
python3 tools/export_kaggle_lora_cache.py --max-entries 600
python3 tools/sync_phase7_lora.py
python3 scripts/build_portfolio_pages.py

echo "Done. Weights: adapters/hypothesis-lora-v0/"
echo "Eval: data/reports/hypothesis_lora_eval.json"
echo "Notebook: ~/Projects/asra/kaggle-notebooks/phase7/asra-phase-7-arc-prize-2026.ipynb"

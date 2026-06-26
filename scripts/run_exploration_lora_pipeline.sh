#!/usr/bin/env bash
# ExplorationLoRA: train → eval (Dataset 2 next-action)
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m pip install -q -r requirements-train.txt

python3 train/exploration_lora_sft.py --max-rows 4000 --max-steps 100
python3 eval/exploration_lora_eval.py --max-eval-rows 150

echo "Done. Weights: adapters/exploration-lora-v0/"
echo "Eval: data/reports/exploration_lora_eval.json"

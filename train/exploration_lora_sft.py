#!/usr/bin/env python3
"""Train ExplorationLoRA on Dataset 2 (next-action recommendation)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.lora_common import GENERATED, load_rows, run_sft_trainer

DEFAULT_DATASET = "dataset2_next_action_v0.jsonl"
DEFAULT_OUTPUT = "adapters/exploration-lora-v0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-rows", type=int, default=4000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    path = GENERATED / args.dataset
    rows = load_rows(path, args.max_rows)
    if not rows:
        raise SystemExit(f"No rows in {path}")

    run_sft_trainer(
        rows=rows,
        model_name=args.model,
        output_dir=ROOT / args.output,
        max_steps=args.max_steps,
        adapter_key="exploration_lora",
        dataset_name=args.dataset,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Held-out evaluation for ExplorationLoRA on Dataset 2."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infer.exploration_lora import ExplorationLoRA

GENERATED = ROOT / "data" / "generated"
REPORTS = ROOT / "data" / "reports"
ADAPTERS = ROOT / "adapters"


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def split_by_episode(rows: list[dict], val_fraction: float = 0.05, seed: int = 42) -> tuple[list[dict], list[dict]]:
    episodes = sorted({r.get("meta", {}).get("episode_id", str(i)) for i, r in enumerate(rows)})
    rng = random.Random(seed)
    rng.shuffle(episodes)
    n_val = max(1, int(len(episodes) * val_fraction))
    val_eps = set(episodes[:n_val])
    train, val = [], []
    for r in rows:
        ep = r.get("meta", {}).get("episode_id", "")
        (val if ep in val_eps else train).append(r)
    return train, val


def majority_baseline(val: list[dict]) -> float:
    counts = Counter(r["output"] for r in val)
    majority = counts.most_common(1)[0][0]
    return sum(1 for r in val if r["output"] == majority) / len(val)


def eval_model(val: list[dict], adapter_dir: Path, max_rows: int | None = 200) -> dict:
    model = ExplorationLoRA(adapter_dir=adapter_dir)
    subset = val[:max_rows] if max_rows else val
    correct = 0
    confusion: Counter[tuple[str, str]] = Counter()
    for row in subset:
        inp = row["input"]
        pred = model.recommend_next_action(
            frontier_summary=inp["frontier_summary"],
            last_transitions=inp.get("last_transitions"),
        )
        gold = row["output"]
        pred_action = pred["next_action"]
        if pred_action == gold:
            correct += 1
        confusion[(gold, pred_action)] += 1
    acc = correct / len(subset) if subset else 0.0
    return {
        "accuracy": acc,
        "n_eval": len(subset),
        "correct": correct,
        "majority_baseline": majority_baseline(subset),
        "confusion_top": confusion.most_common(15),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset2_next_action_v0.jsonl")
    parser.add_argument("--adapter", default=str(ADAPTERS / "exploration-lora-v0"))
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-eval-rows", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_rows(GENERATED / args.dataset)
    _, val = split_by_episode(rows, args.val_fraction, args.seed)
    metrics = eval_model(val, Path(args.adapter), args.max_eval_rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "exploration_lora_eval.json"
    payload = {
        "dataset": args.dataset,
        "adapter": args.adapter,
        "val_fraction": args.val_fraction,
        **metrics,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

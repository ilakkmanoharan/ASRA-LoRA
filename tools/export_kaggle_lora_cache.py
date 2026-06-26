#!/usr/bin/env python3
"""Export HypothesisLoRA predictions as Kaggle-embeddable cache JSON + Python snippet."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infer.hypothesis_lora import HypothesisLoRA, cache_key

GENERATED = ROOT / "data" / "generated"
ADAPTERS = ROOT / "adapters"


def build_cache_from_dataset(path: Path, max_entries: int = 800) -> dict[str, str]:
    """Fallback: most frequent (state_hash, action) -> gold label from D1."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        inp = row["input"]
        key = cache_key(inp["state_hash"], inp["action"])
        counts[(key, row["output"])] += 1
    by_key: dict[str, Counter[str]] = {}
    for (key, label), n in counts.items():
        by_key.setdefault(key, Counter())[label] += n
    ranked = sorted(by_key.items(), key=lambda kv: sum(kv[1].values()), reverse=True)
    cache: dict[str, str] = {}
    for key, ctr in ranked[:max_entries]:
        cache[key] = ctr.most_common(1)[0][0]
    return cache


def build_cache_from_model(path: Path, adapter_dir: Path, max_entries: int = 400) -> dict[str, str]:
    model = HypothesisLoRA(adapter_dir=adapter_dir)
    seen: set[str] = set()
    cache: dict[str, str] = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        inp = row["input"]
        key = cache_key(inp["state_hash"], inp["action"])
        if key in seen:
            continue
        seen.add(key)
        pred = model.classify_action_effect(
            inp["state_hash"],
            inp["action"],
            inp.get("diff_summary", ""),
            int(inp.get("num_changed_cells") or 0),
        )
        cache[key] = pred["semantic_label"]
        if len(cache) >= max_entries:
            break
    return cache


def write_embed_snippet(cache: dict[str, str], out_py: Path) -> None:
    lines = [
        "# --- ASRA-LoRA LORA CACHE START (auto-generated; do not edit) ---",
        "HYPOTHESIS_LORA_CACHE: Dict[str, str] = " + json.dumps(cache, indent=2),
        "HYPOTHESIS_LORA_META = " + json.dumps(
            {"entries": len(cache), "adapter": "hypothesis-lora-v0", "dataset": "dataset1_action_effect_v0"},
            indent=2,
        ),
        "# --- ASRA-LoRA LORA CACHE END ---",
        "",
    ]
    out_py.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-model", action="store_true", help="Run adapter inference (slow)")
    parser.add_argument("--max-entries", type=int, default=600)
    parser.add_argument("--adapter", default=str(ADAPTERS / "hypothesis-lora-v0"))
    parser.add_argument("--out-json", default=str(ADAPTERS / "hypothesis_lora_kaggle_cache.json"))
    parser.add_argument("--out-py", default=str(ADAPTERS / "hypothesis_lora_kaggle_cache_embed.py"))
    args = parser.parse_args()

    d1 = GENERATED / "dataset1_action_effect_v0.jsonl"
    if args.from_model and (Path(args.adapter) / "adapter_config.json").exists():
        cache = build_cache_from_model(d1, Path(args.adapter), args.max_entries)
    else:
        cache = build_cache_from_dataset(d1, args.max_entries)

    Path(args.out_json).write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    write_embed_snippet(cache, Path(args.out_py))
    print(f"Wrote {len(cache)} entries -> {args.out_json}")


if __name__ == "__main__":
    main()

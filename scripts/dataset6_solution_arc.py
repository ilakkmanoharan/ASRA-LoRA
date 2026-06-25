from __future__ import annotations

from typing import Any, Iterator

from scripts.dataset5_hypothesis_arc import _iter_arc_pairs
from scripts.paths import ARC_ORIGINAL_EVAL, ARC_ORIGINAL_TRAINING


def build_rows(
    training_root=ARC_ORIGINAL_TRAINING,
    evaluation_root=ARC_ORIGINAL_EVAL,
) -> Iterator[dict[str, Any]]:
    seen: set[tuple[str, int, int]] = set()
    for root in (training_root, evaluation_root):
        for task_id, inp, out in _iter_arc_pairs(root):
            key = (task_id, len(inp), len(out))
            if key in seen:
                continue
            seen.add(key)
            yield {
                "dataset": "solution_arc_v0",
                "instruction": "Predict the output grid for this ARC input.",
                "input": {
                    "task_id": task_id,
                    "input_grid": inp,
                },
                "output": {
                    "output_grid": out,
                },
                "meta": {"source": str(root), "split": "original_arc"},
            }

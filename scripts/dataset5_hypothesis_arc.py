from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from scripts.paths import ARC_ORIGINAL_EVAL, ARC_ORIGINAL_TRAINING


def _grid_size(grid: list[list[int]]) -> tuple[int, int]:
    h = len(grid)
    w = len(grid[0]) if grid else 0
    return h, w


def _color_set(grid: list[list[int]]) -> set[int]:
    return {cell for row in grid for cell in row}


def _hypotheses(task_id: str, inp: list[list[int]], out: list[list[int]]) -> str:
    in_h, in_w = _grid_size(inp)
    out_h, out_w = _grid_size(out)
    in_colors = _color_set(inp)
    out_colors = _color_set(out)
    lines = []
    if (out_h, out_w) == (in_h * 3, in_w * 3) and in_h > 0 and in_w > 0:
        lines.append("1. Tile each input cell into a 3×3 block (scale-up pattern).")
    elif (out_h, out_w) == (in_h, in_w):
        lines.append("1. Same-shape transformation (recolor, move, or filter objects).")
    else:
        lines.append(f"1. Resize or crop: input {in_h}x{in_w} to output {out_h}x{out_w}.")
    added = sorted(out_colors - in_colors)
    removed = sorted(in_colors - out_colors)
    if added:
        lines.append(f"2. Introduce or map to new colors: {added}.")
    if removed:
        lines.append(f"3. Remove or replace colors: {removed}.")
    if not added and not removed:
        lines.append("2. Preserve color palette; geometry or layout may change.")
    lines.append(f"{len(lines) + 1}. Task-specific compositional rule for ARC task {task_id}.")
    return "\n".join(lines[:4])


def _iter_arc_pairs(arc_root: Path) -> Iterator[tuple[str, list[list[int]], list[list[int]]]]:
    if not arc_root.exists():
        return
    for path in sorted(arc_root.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        task_id = path.stem
        for split in ("train", "test"):
            for pair in task.get(split, []):
                yield task_id, pair["input"], pair["output"]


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
                "dataset": "hypothesis_arc_v0",
                "instruction": "Given ARC input and output grids, list plausible transformation rules.",
                "input": {
                    "task_id": task_id,
                    "input_grid": inp,
                    "output_grid": out,
                },
                "output": _hypotheses(task_id, inp, out),
                "meta": {"source": str(root), "split": "original_arc"},
            }

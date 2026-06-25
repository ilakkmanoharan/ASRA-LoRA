from __future__ import annotations

from typing import Any


def classify_effect(
    changed_cells: int,
    total_cells: int,
    terminal: bool,
    repeated_state: bool,
    dead_end: bool = False,
) -> str:
    if terminal:
        return "terminal_transition"
    if dead_end:
        return "dead_end"
    if repeated_state:
        return "repeated_state"
    if changed_cells == 0:
        return "no_change"
    ratio = changed_cells / total_cells if total_cells else 0.0
    return "small_change" if ratio <= 0.25 else "large_change"


def effect_from_transition(row: dict[str, Any]) -> str:
    state = row["state"]
    next_state = row["next_state"]
    diff = row.get("diff") or {}
    changed = int(diff.get("num_changed_cells", 0))
    height = state.get("height", len(state.get("grid", [])))
    width = state.get("width", len(state.get("grid", [[]])[0]) if state.get("grid") else 0)
    total_cells = max(height * width, 1)
    terminal = bool(row.get("terminal_state", False))
    repeated = state.get("state_hash") == next_state.get("state_hash")
    exploration = (row.get("metadata") or {}).get("exploration") or {}
    dead_end = bool(exploration.get("dead_end")) or float((row.get("metadata") or {}).get("dead_end_score") or 0) > 0.5
    return classify_effect(changed, total_cells, terminal, repeated, dead_end)


def diff_summary(diff: dict[str, Any]) -> str:
    changed = diff.get("num_changed_cells", 0)
    ratio = diff.get("change_ratio", 0.0)
    colors = diff.get("added_colors") or []
    return f"changed_cells={changed}, change_ratio={ratio:.3f}, added_colors={colors}"

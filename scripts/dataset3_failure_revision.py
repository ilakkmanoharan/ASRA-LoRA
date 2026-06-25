from __future__ import annotations

from typing import Any, Iterator

from scripts.effect import diff_summary, effect_from_transition
from scripts.io_utils import iter_transition_files, read_jsonl
from scripts.paths import ASRA_DATA

_REVISIONS = {
    "repeated_state": "Hypothesis rejected: action revisits the same state hash. Revise policy to penalize this (state, action) pair.",
    "no_change": "Hypothesis rejected: action produced zero cell changes. Try a different action or exploration branch.",
    "dead_end": "Hypothesis rejected: transition marked dead end. Backtrack and avoid this action in the current state.",
    "terminal_transition": "Terminal reached; archive transition and reset exploration for the next episode.",
    "small_change": "Partial success: localized transform observed. Narrow hypothesis to region-specific rules.",
    "large_change": "Broad state change observed. Test whether the rule generalizes or overfits a subset of cells.",
}


def _failed_hypothesis(row: dict[str, Any], effect: str) -> str:
    action = row["action"].get("name")
    if effect in {"repeated_state", "no_change", "dead_end"}:
        return f"Action {action} is unproductive in state {row['state'].get('state_hash', '')[:12]}"
    return f"Action {action} effect={effect} with {diff_summary(row.get('diff') or {})}"


def build_rows(data_root=ASRA_DATA) -> Iterator[dict[str, Any]]:
    for path in iter_transition_files(data_root):
        for row in read_jsonl(path):
            effect = effect_from_transition(row)
            if effect not in {"repeated_state", "no_change", "dead_end", "small_change", "large_change", "terminal_transition"}:
                continue
            if effect in {"small_change", "large_change"} and float((row.get("reward") or 0)) > 0:
                continue
            yield {
                "dataset": "failure_revision_v0",
                "instruction": "Diagnose the failed attempt and revise the hypothesis.",
                "input": {
                    "failed_hypothesis": _failed_hypothesis(row, effect),
                    "effect_type": effect,
                    "diff_summary": diff_summary(row.get("diff") or {}),
                },
                "output": _REVISIONS.get(effect, "Revise hypothesis and select a different experiment."),
                "meta": {
                    "episode_id": row.get("episode_id"),
                    "action": row["action"].get("name"),
                    "source_file": str(path),
                },
            }

from __future__ import annotations

from typing import Any, Iterator

from scripts.effect import diff_summary, effect_from_transition
from scripts.io_utils import iter_transition_files, read_jsonl
from scripts.paths import ASRA_DATA


def build_rows(data_root=ASRA_DATA) -> Iterator[dict[str, Any]]:
    for path in iter_transition_files(data_root):
        for row in read_jsonl(path):
            state = row["state"]
            action = row["action"]
            diff = row.get("diff") or {}
            effect = effect_from_transition(row)
            yield {
                "dataset": "action_effect_v0",
                "instruction": "Classify the action effect for this transition.",
                "input": {
                    "state_hash": state.get("state_hash"),
                    "action": action.get("name"),
                    "diff_summary": diff_summary(diff),
                    "num_changed_cells": diff.get("num_changed_cells", 0),
                },
                "output": effect,
                "meta": {
                    "episode_id": row.get("episode_id"),
                    "game_id": row.get("game_id"),
                    "source_file": str(path),
                    "agent_version": (row.get("metadata") or {}).get("agent_version"),
                },
            }

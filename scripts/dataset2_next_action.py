from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterator

from scripts.io_utils import iter_transition_files, read_jsonl
from scripts.paths import ASRA_DATA


def _transition_brief(row: dict[str, Any]) -> dict[str, Any]:
    exploration = (row.get("metadata") or {}).get("exploration") or {}
    diff = row.get("diff") or {}
    return {
        "action": row["action"].get("name"),
        "state_hash": row["state"].get("state_hash", "")[:12],
        "next_state_hash": row["next_state"].get("state_hash", "")[:12],
        "changed_cells": diff.get("num_changed_cells", 0),
        "novelty": exploration.get("novelty"),
        "usefulness": exploration.get("usefulness"),
        "visit_count_before": exploration.get("visit_count_before"),
        "loop_detected": exploration.get("loop_detected"),
    }


def build_rows(data_root=ASRA_DATA) -> Iterator[dict[str, Any]]:
    for path in iter_transition_files(data_root):
        transitions = list(read_jsonl(path))
        if len(transitions) < 2:
            continue
        visit_counts: dict[str, int] = defaultdict(int)
        for idx, row in enumerate(transitions):
            state_hash = row["state"].get("state_hash", "")
            visit_counts[state_hash] += 1
            history = [_transition_brief(t) for t in transitions[max(0, idx - 3) : idx]]
            exploration = (row.get("metadata") or {}).get("exploration") or {}
            if not exploration and idx < 1:
                continue
            yield {
                "dataset": "next_action_v0",
                "instruction": "Recommend the next action given exploration context.",
                "input": {
                    "frontier_summary": {
                        "visit_count_current_state": visit_counts[state_hash],
                        "novelty": exploration.get("novelty"),
                        "usefulness": exploration.get("usefulness"),
                        "loop_detected": exploration.get("loop_detected"),
                        "policy": (row.get("metadata") or {}).get("policy"),
                    },
                    "last_transitions": history,
                },
                "output": row["action"].get("name"),
                "meta": {
                    "episode_id": row.get("episode_id"),
                    "step_index": row.get("step_index"),
                    "reward": row.get("reward"),
                    "source_file": str(path),
                },
            }

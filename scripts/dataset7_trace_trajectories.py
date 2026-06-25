from __future__ import annotations

from typing import Any, Iterator

from scripts.dataset5_hypothesis_arc import _hypotheses, _iter_arc_pairs
from scripts.effect import diff_summary, effect_from_transition
from scripts.io_utils import iter_transition_files, read_jsonl
from scripts.paths import ARC_ORIGINAL_TRAINING, ASRA_DATA


def _trace_from_transition_episode(transitions: list[dict[str, Any]], source: str) -> dict[str, Any] | None:
    if len(transitions) < 3:
        return None
    stages = []
    for row in transitions[:8]:
        effect = effect_from_transition(row)
        stages.append(
            {
                "observation": f"state={row['state'].get('state_hash', '')[:12]} action={row['action'].get('name')}",
                "hypothesis": f"Action may produce {effect}.",
                "attempt": row["action"].get("name"),
                "failure": effect in {"repeated_state", "no_change", "dead_end"},
                "revision": f"Update policy after {diff_summary(row.get('diff') or {})}",
                "effect": effect,
            }
        )
    return {
        "dataset": "trace_trajectory_v0",
        "instruction": "Follow the adaptive reasoning trace stages for this episode.",
        "input": {"episode_id": transitions[0].get("episode_id"), "domain": "asra_transition"},
        "output": {"stages": stages},
        "meta": {"source_file": source, "num_steps": len(transitions)},
    }


def _trace_from_arc(task_id: str, inp: list[list[int]], out: list[list[int]], source: str) -> dict[str, Any]:
    hypotheses = _hypotheses(task_id, inp, out)
    return {
        "dataset": "trace_trajectory_v0",
        "instruction": "Produce a full reasoning trace for this ARC pair.",
        "input": {"task_id": task_id, "input_grid": inp, "domain": "original_arc"},
        "output": {
            "stages": [
                {"stage": "observation", "text": f"Input grid {len(inp)}x{len(inp[0]) if inp else 0}; output grid size differs."},
                {"stage": "hypothesis", "text": hypotheses.split("\n")[0]},
                {"stage": "attempt", "text": "Apply top candidate rule to training pairs."},
                {"stage": "failure", "text": "Reject rules that mismatch any training pair."},
                {"stage": "revision", "text": "Refine to compositional rule consistent with all pairs."},
                {"stage": "solution", "text": "Emit output grid matching inferred rule."},
            ],
            "output_grid": out,
        },
        "meta": {"source": source, "task_id": task_id},
    }


def build_rows(
    data_root=ASRA_DATA,
    arc_root=ARC_ORIGINAL_TRAINING,
    max_transition_episodes: int = 5000,
    max_arc_tasks: int = 400,
) -> Iterator[dict[str, Any]]:
    count = 0
    for path in iter_transition_files(data_root):
        transitions = list(read_jsonl(path))
        row = _trace_from_transition_episode(transitions, str(path))
        if row:
            yield row
            count += 1
            if count >= max_transition_episodes:
                break

    arc_count = 0
    for task_id, inp, out in _iter_arc_pairs(arc_root):
        yield _trace_from_arc(task_id, inp, out, str(arc_root))
        arc_count += 1
        if arc_count >= max_arc_tasks:
            break

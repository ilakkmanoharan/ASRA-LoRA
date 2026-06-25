from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from scripts.paths import ASRA_SUBMISSIONS


def _load_logs(submissions_root: Path) -> list[dict[str, Any]]:
    logs: list[dict[str, Any]] = []
    for path in sorted(submissions_root.glob("phase*/submissions/*/submission-log.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_archive_path"] = str(path)
        logs.append(payload)
    logs.sort(key=lambda row: row.get("submitted_at_utc") or "")
    return logs


def _score(row: dict[str, Any]) -> float:
    try:
        return float(row.get("public_score") or 0)
    except (TypeError, ValueError):
        return 0.0


def _critique(row: dict[str, Any], delta: float | None) -> str:
    score = _score(row)
    phase = row.get("phase")
    track_b = row.get("track_b_score") or ""
    if delta is None:
        return f"Phase {phase} baseline submit established at score {score:.2f}. Validate gateway plumbing before chasing score."
    if delta > 0:
        return f"Score improved by {delta:.2f} to {score:.2f}. Keep change; run repeated-run eval to confirm stability."
    if delta < 0:
        return f"Score dropped by {abs(delta):.2f} to {score:.2f}. Revert risky policy changes and isolate regression."
    return f"Score flat at {score:.2f}. {track_b} Next: improve exploration efficiency or action semantics."


def _changes(row: dict[str, Any], delta: float | None) -> list[str]:
    phase = int(row.get("phase") or 0)
    changes = []
    if delta is not None and delta <= 0:
        changes.append("Add loop detection penalty when revisit count exceeds 2.")
    if phase <= 1:
        changes.append("Ensure transition logging captures diff and state_hash on every action.")
    if phase >= 2:
        changes.append("Attach object-scene hints only when they change action ranking.")
    if phase >= 3:
        changes.append("Weight novelty and usefulness separately instead of hash novelty alone.")
    if phase >= 4:
        changes.append("Confirm or refute action semantics before reusing an action in the same state.")
    return changes[:3]


def build_rows(submissions_root=ASRA_SUBMISSIONS) -> Iterator[dict[str, Any]]:
    logs = _load_logs(submissions_root)
    prev_score: float | None = None
    for row in logs:
        score = _score(row)
        delta = None if prev_score is None else score - prev_score
        yield {
            "dataset": "submit_postmortem_v0",
            "instruction": "Analyze this Kaggle submission and propose concrete agent changes.",
            "input": {
                "submission_log": {
                    "phase": row.get("phase"),
                    "agent_tag": row.get("agent_tag"),
                    "public_score": row.get("public_score"),
                    "status": row.get("status"),
                    "message": row.get("message"),
                    "track_a_plumbing": row.get("track_a_plumbing"),
                    "track_b_score": row.get("track_b_score"),
                },
                "score_delta_vs_previous": delta,
            },
            "output": {
                "critique": _critique(row, delta),
                "recommended_changes": _changes(row, delta),
            },
            "meta": {
                "submission_ref": row.get("submission_ref"),
                "archive_path": row.get("_archive_path"),
            },
        }
        prev_score = score

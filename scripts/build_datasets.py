#!/usr/bin/env python3
"""Build ASRA-LoRA synthetic datasets 1–7."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset1_action_effect import build_rows as build_dataset1
from scripts.dataset2_next_action import build_rows as build_dataset2
from scripts.dataset3_failure_revision import build_rows as build_dataset3
from scripts.dataset4_submit_postmortem import build_rows as build_dataset4
from scripts.dataset5_hypothesis_arc import build_rows as build_dataset5
from scripts.dataset6_solution_arc import build_rows as build_dataset6
from scripts.dataset7_trace_trajectories import build_rows as build_dataset7
from scripts.io_utils import write_json, write_jsonl
from scripts.paths import ASRA_DATA, ASRA_REPO, GENERATED_DIR, KAGGLE_COMPETITION_DIR


DATASETS = {
    "1": ("dataset1_action_effect_v0.jsonl", build_dataset1),
    "2": ("dataset2_next_action_v0.jsonl", build_dataset2),
    "3": ("dataset3_failure_revision_v0.jsonl", build_dataset3),
    "4": ("dataset4_submit_postmortem_v0.jsonl", build_dataset4),
    "5": ("dataset5_hypothesis_arc_v0.jsonl", build_dataset5),
    "6": ("dataset6_solution_arc_v0.jsonl", build_dataset6),
    "7": ("dataset7_trace_trajectory_v0.jsonl", build_dataset7),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="*",
        choices=sorted(DATASETS),
        help="Build specific datasets (default: all)",
    )
    args = parser.parse_args()
    selected = args.only or sorted(DATASETS)

    if not ASRA_DATA.exists():
        raise SystemExit(
            f"ASRA data not found at {ASRA_DATA}. Set ASRA_REPO={ASRA_REPO} or clone asra."
        )

    manifest: dict[str, object] = {
        "asra_repo": str(ASRA_REPO),
        "asra_data": str(ASRA_DATA),
        "kaggle_competition_dir": str(KAGGLE_COMPETITION_DIR),
        "datasets": {},
    }

    for key in selected:
        filename, builder = DATASETS[key]
        out_path = GENERATED_DIR / filename
        count = write_jsonl(out_path, builder())
        manifest["datasets"][filename] = {"rows": count, "path": str(out_path)}
        print(f"dataset {key}: {count:,} rows -> {out_path}")

    write_json(GENERATED_DIR / "manifest.json", manifest)
    print(f"manifest -> {GENERATED_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()

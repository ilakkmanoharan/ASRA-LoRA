#!/usr/bin/env python3
"""Build all GitHub Pages portfolio artifacts into docs/."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.visualize_datasets import collect_stats, main as write_reports  # noqa: E402
from scripts.viz.build_adapter_page import build as build_adapter
from scripts.viz.build_arc_gallery import build as build_arc
from scripts.viz.build_dashboard import build as build_dashboard
from scripts.viz.build_episode_replay import build as build_replay
from scripts.viz.build_graphs import build as build_state_graph
from scripts.viz.build_graphs import build_exploration
from scripts.viz.build_index import build as build_index
from scripts.viz.build_reasoning_trace import build as build_trace
from scripts.viz.build_score_ladder import build as build_ladder
from scripts.viz.build_training_qa import build as build_qa
from scripts.viz.common import DOCS, REPORTS


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "assets").mkdir(exist_ok=True)
    css_src = ROOT / "docs" / "assets" / "style.css"
    if not css_src.exists():
        raise SystemExit("Missing docs/assets/style.css")

    build_index()
    build_ladder()
    build_arc()
    build_trace()
    build_qa()
    build_state_graph()
    build_exploration()
    build_replay()
    build_adapter()
    build_dashboard()

    stats = collect_stats()
    from scripts.visualize_datasets import render_html
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "dataset_dashboard.html").write_text(render_html(stats), encoding="utf-8")
    import json
    (REPORTS / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print("GitHub Pages site built in docs/")
    print("Enable: Settings → Pages → Branch main → /docs")
    for p in sorted(DOCS.glob("*.html")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()

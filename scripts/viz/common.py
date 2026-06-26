from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "data" / "generated"
REPORTS = ROOT / "data" / "reports"
DOCS = ROOT / "docs"

ARC_COLORS = {
    0: "#000000",
    1: "#0074D9",
    2: "#FF4136",
    3: "#2ECC40",
    4: "#FFDC00",
    5: "#AAAAAA",
    6: "#F012BE",
    7: "#FF851B",
    8: "#7FDBFF",
    9: "#870C25",
}


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def manifest_rows() -> dict[str, int]:
    path = GENERATED / "manifest.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v.get("rows", 0) for k, v in data.get("datasets", {}).items()}


def page_shell(title: str, subtitle: str, body: str, active: str = "", page_title: str | None = None) -> str:
    nav = [
        ("index.html", "Home", "home"),
        ("dashboard.html", "Dashboard", "dashboard"),
        ("score-ladder.html", "Kaggle Ladder", "ladder"),
        ("arc-gallery.html", "ARC Gallery", "arc"),
        ("reasoning-trace.html", "Reasoning Trace", "trace"),
        ("training-qa.html", "Training QA", "qa"),
        ("state-graph.html", "State Graph", "state"),
        ("exploration-graph.html", "Exploration", "explore"),
        ("episode-replay.html", "Episode Replay", "replay"),
        ("adapter.html", "LoRA Adapter", "adapter"),
    ]
    links = "\n".join(
        f'<a href="{href}" class="{"active" if key == active else ""}">{label}</a>'
        for href, label, key in nav
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{page_title or title} · ASRA-LoRA</title>
  <link rel="stylesheet" href="assets/style.css"/>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
</head>
<body>
  <nav class="topnav">{links}</nav>
  <header class="hero">
    <h1>{title}</h1>
    <p class="sub">{subtitle}</p>
  </header>
  <main>{body}</main>
  <footer>
    <a href="https://github.com/ilakkmanoharan/ASRA-LoRA">ASRA-LoRA</a> ·
    <a href="https://sci-layer.vercel.app/articles/asra-lora-adaptive-scientific-reasoning-lora-fine-tuning">SciLayer paper</a>
  </footer>
</body>
</html>"""


def grid_svg(grid: list[list[int]], cell: int = 14) -> str:
    if not grid:
        return "<svg></svg>"
    h, w = len(grid), len(grid[0])
    rects = []
    for y, row in enumerate(grid):
        for x, color in enumerate(row):
            fill = ARC_COLORS.get(color, "#333")
            rects.append(
                f'<rect x="{x*cell}" y="{y*cell}" width="{cell}" height="{cell}" fill="{fill}" stroke="#1a1a2e" stroke-width="0.5"/>'
            )
    return (
        f'<svg class="arc-grid" width="{w*cell}" height="{h*cell}" viewBox="0 0 {w*cell} {h*cell}">'
        + "".join(rects)
        + "</svg>"
    )

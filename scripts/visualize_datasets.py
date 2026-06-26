#!/usr/bin/env python3
"""Generate an interactive HTML dashboard for ASRA-LoRA v0 datasets."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "data" / "generated"
REPORTS = ROOT / "data" / "reports"


def load_jsonl(name: str, limit: int | None = None) -> list[dict]:
    rows = []
    path = GENERATED / name
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def collect_stats() -> dict:
    stats: dict = {"datasets": {}}

    # Dataset 1
    d1_effects = Counter()
    d1_agents = Counter()
    d1_changed = []
    for row in load_jsonl("dataset1_action_effect_v0.jsonl", limit=100_000):
        d1_effects[row["output"]] += 1
        d1_agents[row.get("meta", {}).get("agent_version") or "unknown"] += 1
        d1_changed.append(row["input"].get("num_changed_cells", 0))
    stats["datasets"]["1_action_effect"] = {
        "effects": dict(d1_effects),
        "agents": dict(d1_agents.most_common(12)),
        "changed_cells_hist": _histogram(d1_changed, bins=20),
    }

    # Dataset 2
    d2_actions = Counter()
    d2_novelty = []
    d2_usefulness = []
    for row in load_jsonl("dataset2_next_action_v0.jsonl", limit=50_000):
        d2_actions[row["output"]] += 1
        fs = row["input"].get("frontier_summary") or {}
        if fs.get("novelty") is not None:
            d2_novelty.append(float(fs["novelty"]))
        if fs.get("usefulness") is not None:
            d2_usefulness.append(float(fs["usefulness"]))
    stats["datasets"]["2_next_action"] = {
        "actions": dict(d2_actions.most_common(12)),
        "novelty_hist": _histogram(d2_novelty, bins=20),
        "usefulness_hist": _histogram(d2_usefulness, bins=20),
    }

    # Dataset 3
    d3_effects = Counter()
    for row in load_jsonl("dataset3_failure_revision_v0.jsonl", limit=50_000):
        d3_effects[row["input"].get("effect_type", "unknown")] += 1
    stats["datasets"]["3_failure_revision"] = {"effect_types": dict(d3_effects)}

    # Dataset 4
    d4_phases = []
    d4_scores = []
    for row in load_jsonl("dataset4_submit_postmortem_v0.jsonl"):
        log = row["input"]["submission_log"]
        d4_phases.append(f"Phase {log.get('phase')}")
        try:
            d4_scores.append(float(log.get("public_score") or 0))
        except (TypeError, ValueError):
            d4_scores.append(0.0)
    stats["datasets"]["4_submit_postmortem"] = {
        "phases": d4_phases,
        "scores": d4_scores,
    }

    # Dataset 5/6
    d5_sizes = Counter()
    for row in load_jsonl("dataset5_hypothesis_arc_v0.jsonl"):
        g = row["input"]["input_grid"]
        d5_sizes[f"{len(g)}×{len(g[0]) if g else 0}"] += 1
    stats["datasets"]["5_hypothesis_arc"] = {
        "grid_sizes": dict(d5_sizes.most_common(15)),
    }

    # Dataset 7
    d7_domains = Counter()
    d7_stage_counts = Counter()
    for row in load_jsonl("dataset7_trace_trajectory_v0.jsonl"):
        domain = (row.get("input") or {}).get("domain", "unknown")
        d7_domains[domain] += 1
        out = row.get("output") or {}
        stages = out.get("stages") or []
        d7_stage_counts[len(stages)] += 1
    stats["datasets"]["7_trace_trajectory"] = {
        "domains": dict(d7_domains),
        "stage_counts": dict(d7_stage_counts),
    }

    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    stats["manifest"] = manifest.get("datasets", {})
    return stats


def _histogram(values: list[float | int], bins: int = 20) -> dict:
    if not values:
        return {"labels": [], "counts": []}
    lo, hi = min(values), max(values)
    if lo == hi:
        return {"labels": [str(lo)], "counts": [len(values)]}
    width = (hi - lo) / bins
    counts = [0] * bins
    labels = []
    for i in range(bins):
        start = lo + i * width
        end = start + width
        labels.append(f"{start:.2f}–{end:.2f}")
    for v in values:
        idx = min(int((v - lo) / width), bins - 1)
        counts[idx] += 1
    return {"labels": labels, "counts": counts}


def render_html(stats: dict) -> str:
    data_json = json.dumps(stats)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ASRA-LoRA Dataset Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0b1020;
      --card: #121a2f;
      --text: #e8eefc;
      --muted: #8fa3c8;
      --accent: #5eead4;
      --accent2: #818cf8;
      --warn: #fbbf24;
      --border: #24304d;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      background: radial-gradient(1200px 600px at 10% -10%, #1a2450 0%, var(--bg) 55%);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      padding: 2rem 2rem 1rem;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0 0 .25rem; font-size: 1.75rem; }}
    .sub {{ color: var(--muted); max-width: 70ch; }}
    main {{ padding: 1.5rem 2rem 3rem; display: grid; gap: 1.25rem; }}
    .grid {{ display: grid; gap: 1.25rem; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }}
    .card {{
      background: linear-gradient(180deg, rgba(255,255,255,.03), transparent), var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1rem 1.25rem;
      box-shadow: 0 10px 30px rgba(0,0,0,.25);
    }}
    .card h2 {{ margin: 0 0 .25rem; font-size: 1rem; }}
    .card p {{ margin: 0 0 .75rem; color: var(--muted); font-size: .85rem; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .75rem; }}
    .kpi {{
      background: rgba(94,234,212,.06);
      border: 1px solid rgba(94,234,212,.15);
      border-radius: 10px;
      padding: .75rem;
    }}
    .kpi .n {{ font-size: 1.35rem; font-weight: 700; color: var(--accent); }}
    .kpi .l {{ font-size: .75rem; color: var(--muted); }}
    canvas {{ max-height: 280px; }}
    footer {{ padding: 0 2rem 2rem; color: var(--muted); font-size: .8rem; }}
  </style>
</head>
<body>
  <header>
    <h1>ASRA-LoRA Dataset Dashboard</h1>
    <p class="sub">Interactive overview of synthetic training corpora — class balance, exploration signals, Kaggle score ladder, and trace coverage.</p>
    <div class="kpis" id="kpis"></div>
  </header>
  <main class="grid" id="charts"></main>
  <footer>Generated by scripts/visualize_datasets.py · Open <code>data/reports/dataset_dashboard.html</code> in a browser</footer>
  <script>
    const STATS = {data_json};

    const palette = ["#5eead4","#818cf8","#f472b6","#fbbf24","#34d399","#60a5fa","#fb7185","#a78bfa"];

    function kpi(label, value) {{
      const el = document.createElement("div");
      el.className = "kpi";
      el.innerHTML = `<div class="n">${{value}}</div><div class="l">${{label}}</div>`;
      return el;
    }}

    const kpis = document.getElementById("kpis");
    const manifest = STATS.manifest || {{}};
    const totalRows = Object.values(manifest).reduce((s, m) => s + (m.rows || 0), 0);
    kpis.appendChild(kpi("Total rows", totalRows.toLocaleString()));
    kpis.appendChild(kpi("Datasets", Object.keys(manifest).length));
    kpis.appendChild(kpi("Largest corpus", "D1 · 81k"));

    function addCard(title, subtitle, canvasId) {{
      const card = document.createElement("section");
      card.className = "card";
      card.innerHTML = `<h2>${{title}}</h2><p>${{subtitle}}</p><canvas id="${{canvasId}}"></canvas>`;
      document.getElementById("charts").appendChild(card);
      return document.getElementById(canvasId);
    }}

    function barChart(canvas, labels, values, label) {{
      new Chart(canvas, {{
        type: "bar",
        data: {{ labels, datasets: [{{ label, data: values, backgroundColor: palette.map((c,i)=>c+"99"), borderColor: palette, borderWidth: 1 }}] }},
        options: {{
          responsive: true,
          plugins: {{ legend: {{ display: false }} }},
          scales: {{
            x: {{ ticks: {{ color: "#8fa3c8", maxRotation: 45 }}, grid: {{ color: "#24304d" }} }},
            y: {{ ticks: {{ color: "#8fa3c8" }}, grid: {{ color: "#24304d" }} }}
          }}
        }}
      }});
    }}

    function doughnut(canvas, labels, values) {{
      new Chart(canvas, {{
        type: "doughnut",
        data: {{ labels, datasets: [{{ data: values, backgroundColor: palette }}] }},
        options: {{ plugins: {{ legend: {{ position: "bottom", labels: {{ color: "#e8eefc" }} }} }} }}
      }});
    }}

    const d1 = STATS.datasets["1_action_effect"];
    doughnut(addCard("D1 · Action effects", "Class balance for SemanticsLoRA / HypothesisLoRA precursor", "c1"),
      Object.keys(d1.effects), Object.values(d1.effects));

    barChart(addCard("D1 · Changed cells", "Distribution of cell diffs per transition", "c1h"),
      d1.changed_cells_hist.labels.slice(0,12), d1.changed_cells_hist.counts.slice(0,12), "count");

    const d2 = STATS.datasets["2_next_action"];
    barChart(addCard("D2 · Next actions", "Which actions appear as labels in ExplorationLoRA data", "c2"),
      Object.keys(d2.actions), Object.values(d2.actions), "rows");

    barChart(addCard("D2 · Novelty scores", "Phase 3 exploration signal distribution", "c2n"),
      d2.novelty_hist.labels.filter((_,i)=>i%2===0), d2.novelty_hist.counts.filter((_,i)=>i%2===0), "count");

    const d3 = STATS.datasets["3_failure_revision"];
    doughnut(addCard("D3 · Failure types", "What drives FailureLoRA revision pairs", "c3"),
      Object.keys(d3.effect_types), Object.values(d3.effect_types));

    const d4 = STATS.datasets["4_submit_postmortem"];
    barChart(addCard("D4 · Kaggle score ladder", "Public score by ASRA phase submit", "c4"),
      d4.phases, d4.scores, "score");

    const d5 = STATS.datasets["5_hypothesis_arc"];
    barChart(addCard("D5 · ARC grid sizes", "Original ARC task geometry in hypothesis corpus", "c5"),
      Object.keys(d5.grid_sizes), Object.values(d5.grid_sizes), "tasks");

    const d7 = STATS.datasets["7_trace_trajectory"];
    doughnut(addCard("D7 · Trace domains", "Transition episodes vs Original ARC traces", "c7"),
      Object.keys(d7.domains), Object.values(d7.domains));
  </script>
</body>
</html>"""


def main() -> None:
    stats = collect_stats()
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "dataset_dashboard.html"
    out.write_text(render_html(stats), encoding="utf-8")
    summary = REPORTS / "dataset_stats.json"
    summary.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"dashboard -> {out}")
    print(f"stats     -> {summary}")


if __name__ == "__main__":
    main()

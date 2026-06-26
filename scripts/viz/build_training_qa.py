from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scripts.viz.common import DOCS, GENERATED, load_jsonl, page_shell


def _oversample_weights(counts: dict[str, int]) -> dict[str, float]:
    if not counts:
        return {}
    total = sum(counts.values())
    n = len(counts)
    return {k: (total / (n * v)) if v else 1.0 for k, v in counts.items()}


def build() -> Path:
    d1 = Counter()
    d3 = Counter()
    novelty, usefulness = [], []
    for row in load_jsonl(GENERATED / "dataset1_action_effect_v0.jsonl", limit=80_000):
        d1[row["output"]] += 1
    for row in load_jsonl(GENERATED / "dataset3_failure_revision_v0.jsonl", limit=80_000):
        d3[row["input"].get("effect_type", "?")] += 1
    for row in load_jsonl(GENERATED / "dataset2_next_action_v0.jsonl", limit=15_000):
        fs = row["input"].get("frontier_summary") or {}
        if fs.get("novelty") is not None and fs.get("usefulness") is not None:
            novelty.append(float(fs["novelty"]))
            usefulness.append(float(fs["usefulness"]))
    w1 = _oversample_weights(dict(d1))
    w3 = _oversample_weights(dict(d3))
    rows1 = "".join(f"<tr><td>{k}</td><td>{d1[k]:,}</td><td>{w1[k]:.2f}×</td></tr>" for k in sorted(d1, key=d1.get, reverse=True))
    rows3 = "".join(f"<tr><td>{k}</td><td>{d3[k]:,}</td><td>{w3[k]:.2f}×</td></tr>" for k in sorted(d3, key=d3.get, reverse=True))
    scatter = [{"x": n, "y": u} for n, u in zip(novelty[:3000], usefulness[:3000])]
    body = f"""
    <div class="grid">
      <div class="card"><h2>D1 class balance</h2><canvas id="d1"></canvas></div>
      <div class="card"><h2>D3 failure types</h2><canvas id="d3"></canvas></div>
    </div>
    <div class="card" style="margin-top:1rem"><h2>Oversampling weights (inverse frequency)</h2>
      <div class="grid">
        <div><h3>Dataset 1</h3><table class="stat-table"><tr><th>Class</th><th>Count</th><th>Weight</th></tr>{rows1}</table></div>
        <div><h3>Dataset 3</h3><table class="stat-table"><tr><th>Class</th><th>Count</th><th>Weight</th></tr>{rows3}</table></div>
      </div>
    </div>
    <div class="card" style="margin-top:1rem"><h2>D2 novelty vs usefulness</h2><canvas id="scatter"></canvas></div>
    <script>
    const d1labels = {json.dumps(list(d1.keys()))};
    const d1vals = {json.dumps(list(d1.values()))};
    const d3labels = {json.dumps(list(d3.keys()))};
    const d3vals = {json.dumps(list(d3.values()))};
    const scatter = {json.dumps(scatter)};
    new Chart(document.getElementById('d1'), {{ type:'doughnut', data:{{ labels:d1labels, datasets:[{{ data:d1vals, backgroundColor:['#5eead4','#818cf8','#f472b6','#fbbf24','#34d399','#fb7185'] }}] }}, options:{{ plugins:{{ legend:{{ position:'bottom', labels:{{ color:'#e8eefc' }} }} }} }} }});
    new Chart(document.getElementById('d3'), {{ type:'bar', data:{{ labels:d3labels, datasets:[{{ data:d3vals, backgroundColor:'#818cf899' }}] }}, options:{{ plugins:{{ legend:{{ display:false }} }}, scales:{{ x:{{ ticks:{{ color:'#8fa3c8' }} }}, y:{{ ticks:{{ color:'#8fa3c8' }} }} }} }} }});
    new Chart(document.getElementById('scatter'), {{ type:'scatter', data:{{ datasets:[{{ label:'transitions', data:scatter, backgroundColor:'rgba(94,234,212,.35)' }}] }}, options:{{ plugins:{{ legend:{{ display:false }} }}, scales:{{ x:{{ title:{{ display:true, text:'novelty', color:'#8fa3c8' }}, ticks:{{ color:'#8fa3c8' }} }}, y:{{ title:{{ display:true, text:'usefulness', color:'#8fa3c8' }}, ticks:{{ color:'#8fa3c8' }} }} }} }} }});
    </script>
    """
    out = DOCS / "training-qa.html"
    out.write_text(page_shell("Training QA", "Class balance and oversampling guidance for LoRA SFT.", body, "qa"), encoding="utf-8")
    return out

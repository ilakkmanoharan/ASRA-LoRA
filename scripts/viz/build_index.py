from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scripts.viz.common import DOCS, GENERATED, REPORTS, load_jsonl, manifest_rows, page_shell


def build() -> Path:
    rows = manifest_rows()
    total = sum(rows.values())
    body = f"""
    <section class="hero-card">
      <span class="badge">Synthetic datasets · v0 shipped</span>
      <h2 style="margin:.5rem 0 0">242K+ reasoning rows across 7 LoRA training corpora</h2>
      <p>Built from ASRA transition logs, Kaggle submission archives, and Original ARC — ready for Qwen2.5 adapter training.</p>
      <div class="kpis">
        <div class="kpi"><div class="n">{total:,}</div><div class="l">Total SFT rows</div></div>
        <div class="kpi"><div class="n">7</div><div class="l">Dataset modules</div></div>
        <div class="kpi"><div class="n">81k</div><div class="l">Action-effect rows</div></div>
        <div class="kpi"><div class="n">1.8k</div><div class="l">ARC hypothesis pairs</div></div>
      </div>
      <a class="btn" href="dashboard.html">Open interactive dashboard →</a>
      <a class="btn" href="adapter.html" style="margin-left:.5rem;background:#334155">LoRA adapter pipeline →</a>
    </section>
    <div class="grid">
      <div class="card"><h2>Tier 1 · Portfolio</h2><p>Kaggle score ladder, ARC gallery, annotated reasoning trace.</p>
        <a href="score-ladder.html">Score ladder</a> · <a href="arc-gallery.html">ARC gallery</a> · <a href="reasoning-trace.html">Trace</a></div>
      <div class="card"><h2>Tier 2 · Training QA</h2><p>Class balance, oversampling weights, novelty scatter.</p>
        <a href="training-qa.html">Training QA</a> · <code>streamlit run scripts/explore_streamlit.py</code></div>
      <div class="card"><h2>Tier 3 · ASRA research</h2><p>State graphs, exploration heatmaps, episode replay.</p>
        <a href="state-graph.html">State graph</a> · <a href="exploration-graph.html">Exploration</a> · <a href="episode-replay.html">Replay</a></div>
    </div>
    <section class="card" style="margin-top:1rem">
      <h2>Dataset inventory</h2>
      <table class="stat-table"><tr><th>File</th><th>Rows</th></tr>
      {"".join(f"<tr><td>{k}</td><td>{v:,}</td></tr>" for k,v in sorted(rows.items()))}
      </table>
    </section>
    """
    out = DOCS / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        page_shell(
            "ASRA-LoRA",
            "Research page for synthetic datasets and the LoRA training pipeline.",
            body,
            "home",
            page_title="Research",
        ),
        encoding="utf-8",
    )
    return out

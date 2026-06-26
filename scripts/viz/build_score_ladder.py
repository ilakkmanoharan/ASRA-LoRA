from __future__ import annotations

import json
from pathlib import Path

from scripts.paths import ASRA_SUBMISSIONS
from scripts.viz.common import DOCS, GENERATED, load_jsonl, page_shell


def build() -> Path:
  rows = load_jsonl(GENERATED / "dataset4_submit_postmortem_v0.jsonl")
  cards = []
  for row in rows:
    log = row["input"]["submission_log"]
    out = row["output"]
    phase = log.get("phase")
    score = log.get("public_score", "—")
    ref = row.get("meta", {}).get("submission_ref", "")
    changes = out.get("recommended_changes") or []
    cards.append(f"""
    <div class="card">
      <h2>Phase {phase} · ref {ref}</h2>
      <p><span class="badge">score {score}</span> {log.get('message','')}</p>
      <p>{out.get('critique','')}</p>
      <ul>{"".join(f"<li>{c}</li>" for c in changes)}</ul>
    </div>""")
  # Also read raw submission logs for track annotations
  extra = []
  for path in sorted(ASRA_SUBMISSIONS.glob("phase*/submissions/*/submission-log.json")):
    log = json.loads(path.read_text(encoding="utf-8"))
    extra.append(
      f"<tr><td>{log.get('phase')}</td><td>{log.get('public_score')}</td>"
      f"<td>{log.get('submission_ref')}</td><td>{log.get('track_b_score','')[:60]}</td></tr>"
    )
  body = f"""
  <div class="card"><h2>Public score ladder</h2><p>ARC-AGI-3 Kaggle submits — Phase 1 baseline 0.03</p>
    <canvas id="ladder"></canvas></div>
  <table class="stat-table"><tr><th>Phase</th><th>Score</th><th>Ref</th><th>Notes</th></tr>{"".join(extra)}</table>
  <div class="grid" style="margin-top:1rem">{"".join(cards)}</div>
  <script>
  const phases = {json.dumps([f"Phase {r['input']['submission_log']['phase']}" for r in rows])};
  const scores = {json.dumps([float(r['input']['submission_log'].get('public_score') or 0) for r in rows])};
  new Chart(document.getElementById('ladder'), {{
    type: 'line',
    data: {{ labels: phases, datasets: [{{ label: 'Public score', data: scores, borderColor: '#5eead4', backgroundColor: 'rgba(94,234,212,.15)', fill: true, tension: .3 }}] }},
    options: {{ plugins: {{ legend: {{ labels: {{ color: '#e8eefc' }} }} }}, scales: {{ x: {{ ticks: {{ color: '#8fa3c8' }} }}, y: {{ ticks: {{ color: '#8fa3c8' }}, suggestedMax: 0.05 }} }} }}
  }});
  </script>
  """
  out = DOCS / "score-ladder.html"
  out.write_text(page_shell("Kaggle Score Ladder", "Competition submit history tied to Dataset 4 post-mortems.", body, "ladder"), encoding="utf-8")
  return out

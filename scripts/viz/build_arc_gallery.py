from __future__ import annotations

import random
from pathlib import Path

from scripts.viz.common import DOCS, GENERATED, grid_svg, load_jsonl, page_shell


def build(sample: int = 24) -> Path:
    rows = load_jsonl(GENERATED / "dataset5_hypothesis_arc_v0.jsonl")
    random.seed(42)
    sample_rows = random.sample(rows, min(sample, len(rows)))
    cards = []
    for row in sample_rows:
        inp = row["input"]
        task = inp["task_id"]
        gin, gout = inp["input_grid"], inp["output_grid"]
        hyp = row["output"].replace("\n", "<br/>")
        cards.append(f"""
        <div class="card">
          <h2>Task {task}</h2>
          <div class="arc-pair">
            <div><div class="badge">input</div>{grid_svg(gin)}</div>
            <div style="font-size:1.4rem;color:var(--muted)">→</div>
            <div><div class="badge">output</div>{grid_svg(gout)}</div>
          </div>
          <p style="margin-top:.75rem"><strong>Hypotheses</strong><br/>{hyp}</p>
        </div>""")
    body = f'<div class="grid">{"".join(cards)}</div>'
    out = DOCS / "arc-gallery.html"
    out.write_text(page_shell("ARC Gallery", "Original ARC input/output pairs with synthetic hypotheses (Dataset 5).", body, "arc"), encoding="utf-8")
    return out

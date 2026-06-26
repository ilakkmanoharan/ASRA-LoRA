from __future__ import annotations

import json
from pathlib import Path

from scripts.paths import ASRA_DATA
from scripts.viz.common import DOCS, page_shell
from scripts.effect import effect_from_transition


def build(max_steps: int = 12) -> Path:
    tpath = next(ASRA_DATA.glob("arc_exploration/transitions/*.jsonl"), None)
    episode = []
    if tpath:
        with tpath.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_steps:
                    break
                row = json.loads(line)
                effect = effect_from_transition(row)
                episode.append({
                    "step": i + 1,
                    "action": row["action"].get("name"),
                    "state": row["state"].get("state_hash", "")[:12],
                    "next": row["next_state"].get("state_hash", "")[:12],
                    "changed": (row.get("diff") or {}).get("num_changed_cells", 0),
                    "effect": effect,
                    "predicted": _rule_predict(effect, row),
                })
    data_json = json.dumps(episode)
    body = f"""
    <div class="card">
      <h2>Episode replay</h2>
      <p>Step through a real ASRA transition episode. <strong>LoRA overlay</strong> shows rule-based stand-in until <code>adapters/hypothesis-lora-v0</code> is trained.</p>
      <div class="replay-controls">
        <button onclick="prev()">← Prev</button>
        <button onclick="next()">Next →</button>
        <span id="stepLabel" class="badge">Step 0</span>
      </div>
      <div id="panel"></div>
      <div class="pred-slot" id="loraSlot">LoRA prediction slot</div>
    </div>
    <script>
    const EP = {data_json};
    let idx = 0;
    function render() {{
      const e = EP[idx];
      document.getElementById('stepLabel').textContent = `Step ${{e.step}} / ${{EP.length}}`;
      document.getElementById('panel').innerHTML = `
        <p><strong>Action</strong> ${{e.action}}</p>
        <p><strong>State</strong> ${{e.state}} → <strong>Next</strong> ${{e.next}}</p>
        <p><strong>Changed cells</strong> ${{e.changed}} · <strong>Effect</strong> ${{e.effect}}</p>`;
      document.getElementById('loraSlot').innerHTML = `<strong>Adapter output (v0 stand-in):</strong> ${{e.predicted}}<br/><em>Train Qwen2.5 HypothesisLoRA: <code>python train/hypothesis_lora_sft.py</code></em>`;
    }}
    function next() {{ idx = Math.min(EP.length-1, idx+1); render(); }}
    function prev() {{ idx = Math.max(0, idx-1); render(); }}
    render();
    </script>
    """
    out = DOCS / "episode-replay.html"
    out.write_text(page_shell("Episode Replay", "Live transition replay with LoRA prediction overlay slot.", body, "replay"), encoding="utf-8")
    return out


def _rule_predict(effect: str, row: dict) -> str:
    action = row["action"].get("name")
    if effect == "no_change":
        return f"Revise: avoid {action} in this state; try higher-novelty action."
    if effect == "repeated_state":
        return f"Revise: {action} loops — penalize revisit."
    if effect == "small_change":
        return f"Hypothesis: {action} applies localized transform ({effect})."
    return f"Hypothesis: {action} → {effect}"

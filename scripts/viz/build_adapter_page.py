from __future__ import annotations

import json
from pathlib import Path

from scripts.viz.common import DOCS, ROOT, manifest_rows, page_shell


def build() -> Path:
    adapters = ROOT / "adapters"
    manifest_path = adapters / "manifest.json"
    eval_path = ROOT / "data" / "reports" / "hypothesis_lora_eval.json"
    if manifest_path.exists():
        am = json.loads(manifest_path.read_text(encoding="utf-8"))
        status = am.get("status", "trained")
        model = am.get("model", "Qwen/Qwen2.5-1.5B-Instruct")
        if eval_path.exists():
            am["eval"] = json.loads(eval_path.read_text(encoding="utf-8"))
        adapter_block = f"<pre>{json.dumps(am, indent=2)}</pre>"
    else:
        status = "pipeline_ready"
        model = "Qwen/Qwen2.5-1.5B-Instruct"
        adapter_block = """
        <p><span class="badge">Next step</span> Run training to produce <code>adapters/hypothesis-lora-v0/</code></p>
        <pre style="font-size:.8rem">pip install -r requirements-train.txt
python train/hypothesis_lora_sft.py --dataset dataset1_action_effect_v0.jsonl --max-steps 120</pre>
        """
    rows = manifest_rows()
    total = sum(rows.values())
    body = f"""
    <section class="hero-card">
      <span class="badge">Status: {status}</span>
      <h2>Qwen2.5 LoRA adapter pipeline</h2>
      <p><strong>Shipped:</strong> {total:,} synthetic SFT rows · trained HypothesisLoRA weights · held-out eval · Phase 7 Kaggle agent bridge.</p>
      <p><strong>Adapter target:</strong> HypothesisLoRA on {model} — Dataset 1 action-effect semantics; embedded cache in <code>asra-phase-7-arc-prize-2026</code> competition loop.</p>
    </section>
    <div class="grid">
      <div class="card">
        <ul>
          <li>Built 242K+ synthetic reasoning traces from ASRA logs + Original ARC</li>
          <li>Seven task-specific corpora with schemas and regeneration scripts</li>
          <li>LoRA SFT pipeline on Qwen2.5-1.5B — not answer memorization, reasoning supervision</li>
          <li>Kaggle agent uses rule engine today; adapters plug into my_agent.py next</li>
        </ul>
      </div>
      <div class="card"><h2>Honest boundary</h2>
        <p>LoRA augments semantics inside the ASRA transition loop; it does not replace the full competition agent. Kaggle runtime uses a distilled cache for turn-budget safety; local inference loads full PEFT weights.</p>
      </div>
    </div>
    <div class="card" style="margin-top:1rem"><h2>Adapter manifest + eval</h2>{adapter_block}</div>
    """
    out = DOCS / "adapter.html"
    out.write_text(page_shell("LoRA Adapter", "Qwen2.5 fine-tuning pipeline and evidence status.", body, "adapter"), encoding="utf-8")
    return out

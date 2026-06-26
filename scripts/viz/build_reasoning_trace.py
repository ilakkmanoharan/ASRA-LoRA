from __future__ import annotations

from pathlib import Path

from scripts.viz.common import DOCS, GENERATED, load_jsonl, page_shell


def build() -> Path:
    rows = load_jsonl(GENERATED / "dataset7_trace_trajectory_v0.jsonl")
    pick = next((r for r in rows if r.get("input", {}).get("domain") == "asra_transition"), rows[0] if rows else None)
    if not pick:
        body = "<p>No trace data.</p>"
    else:
        stages = pick["output"].get("stages") or []
        parts = []
        for i, st in enumerate(stages):
            fail = st.get("failure") or st.get("effect") in {"repeated_state", "no_change", "dead_end"}
            cls = "trace-stage fail" if fail else "trace-stage"
            if "stage" in st:
                parts.append(f'<div class="{cls}"><strong>{st["stage"]}</strong><br/>{st.get("text","")}</div>')
            else:
                parts.append(
                    f'<div class="{cls}"><strong>Step {i+1}</strong><br/>'
                    f'Observation: {st.get("observation","")}<br/>'
                    f'Hypothesis: {st.get("hypothesis","")}<br/>'
                    f'Attempt: {st.get("attempt","")} · Effect: {st.get("effect","")}<br/>'
                    f'Revision: {st.get("revision","")}</div>'
                )
        body = f"""
        <div class="card">
          <p><span class="badge">{pick['input'].get('domain')}</span> episode {pick['input'].get('episode_id','')}</p>
          <h2>Annotated reasoning trace (Dataset 7)</h2>
          <p>Observation → Hypothesis → Attempt → Failure analysis → Revision — ASRA-LoRA training format.</p>
          {"".join(parts)}
        </div>
        <div class="card">
          <h2>Pipeline</h2>
          <pre style="color:var(--accent);font-size:.85rem;overflow:auto">Observation → Hypothesis → Exploration → Attempt → Failure → Revision → Solution</pre>
        </div>
        """
    out = DOCS / "reasoning-trace.html"
    out.write_text(page_shell("Reasoning Trace", "One fully annotated adaptive reasoning trajectory.", body, "trace"), encoding="utf-8")
    return out

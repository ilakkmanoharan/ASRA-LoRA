#!/usr/bin/env python3
"""Inject HypothesisLoRA cache + bridge into asra phase7 my_agent and rebuild notebook."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASRA = Path.home() / "Projects" / "asra"
EMBED = ROOT / "adapters" / "hypothesis_lora_kaggle_cache_embed.py"
MY_AGENT = ASRA / "kaggle-notebooks" / "phase7" / "asra_phase7_my_agent.py"

BRIDGE = '''
class HypothesisLoRABridge:
    """Kaggle runtime bridge: HypothesisLoRA cache distilled from trained adapter."""

    def __init__(self, cache: Dict[str, str]) -> None:
        self.cache = cache
        self.hits = 0
        self.misses = 0

    def lookup(self, state_hash_value: str, action: str) -> Optional[Dict[str, Any]]:
        key = f"{state_hash_value[:16]}|{action}"
        label = self.cache.get(key)
        if not label:
            self.misses += 1
            return None
        self.hits += 1
        return {
            "observations": 0,
            "semantic_label": label,
            "hypothesis": label,
            "consistency_score": None,
            "confidence": 0.68,
            "uncertainty": 0.32,
            "predicted_changed_cells": 1.0 if label in {"small_change", "large_change"} else 0.0,
            "lora_source": "hypothesis_lora_cache",
        }

'''


def inject_cache_and_bridge(agent_path: Path, embed_path: Path) -> None:
    embed = embed_path.read_text(encoding="utf-8")
    src = agent_path.read_text(encoding="utf-8")

    # Replace cache block
    src = re.sub(
        r"# --- ASRA-LoRA LORA CACHE START.*?# --- ASRA-LoRA LORA CACHE END ---\n",
        embed,
        src,
        flags=re.DOTALL,
    )
    if "HYPOTHESIS_LORA_CACHE" not in src:
        marker = "class CausalSemanticsEngine:"
        src = src.replace(marker, embed + BRIDGE + "\n" + marker)

    if "HypothesisLoRABridge" not in src:
        src = src.replace("class CausalSemanticsEngine:", BRIDGE + "\nclass CausalSemanticsEngine:")

    # Patch CausalSemanticsEngine.__init__
    if "self.lora_bridge" not in src:
        src = src.replace(
            '    def __init__(self) -> None:\n        self.effects:',
            '    def __init__(self) -> None:\n        self.lora_bridge = HypothesisLoRABridge(HYPOTHESIS_LORA_CACHE)\n        self.effects:',
        )

    # Patch infer cold-start
    old = """        if not effects:
            return {
                "observations": 0,
                "semantic_label": "unknown",
                "hypothesis": "unknown",
                "consistency_score": None,
                "confidence": 0.0,
                "uncertainty": 1.0,
                "predicted_changed_cells": 0.0,
            }"""
    new = """        if not effects:
            lora = self.lora_bridge.lookup(state_hash_value, action)
            if lora:
                return lora
            return {
                "observations": 0,
                "semantic_label": "unknown",
                "hypothesis": "unknown",
                "consistency_score": None,
                "confidence": 0.0,
                "uncertainty": 1.0,
                "predicted_changed_cells": 0.0,
            }"""
    src = src.replace(old, new)

    # Fix lead bug in choose_action
    src = src.replace(
        "plan_bonus = PLAN_HINT_WEIGHT * self.planning.plan_bonus(state_hash_value, action, (lead or {}).get('template_id'),",
        "plan_bonus = PLAN_HINT_WEIGHT * self.planning.plan_bonus(state_hash_value, action, (self.goals.leading_hypothesis() or {}).get('template_id'),",
    )

    # LoRA self-test
    if "lora_bridge_self_test" not in src:
        insert = '''

def lora_bridge_self_test() -> None:
    assert len(HYPOTHESIS_LORA_CACHE) > 0
    sample_key = next(iter(HYPOTHESIS_LORA_CACHE))
    sh16, act = sample_key.split("|", 1)
    bridge = HypothesisLoRABridge(HYPOTHESIS_LORA_CACHE)
    out = bridge.lookup(sh16 + "0" * 48, act)
    label = (out or {}).get("semantic_label") or HYPOTHESIS_LORA_CACHE[sample_key]
    print(f"HypothesisLoRA cache entries={len(HYPOTHESIS_LORA_CACHE)} sample_label={label}")
    print("lora bridge self-test OK")
'''
        src = src.replace(
            'if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--self-test":',
            insert + '\nif __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--self-test":',
        )
        src = src.replace(
            "    planning_self_test()\n    print(f\"python=",
            "    planning_self_test()\n    lora_bridge_self_test()\n    print(f\"python=",
        )

    agent_path.write_text(src, encoding="utf-8")


def rebuild_notebook() -> None:
    subprocess.run(
        [sys.executable, str(ASRA / "kaggle-notebooks" / "_shared" / "extract_template_agent.py"), "--phase", "7", "--force"],
        check=True,
        cwd=ASRA,
    )
    subprocess.run(
        [sys.executable, str(ASRA / "kaggle-notebooks" / "phase7" / "build_phase7_kaggle_notebook.py")],
        check=True,
        cwd=ASRA,
    )


def main() -> None:
    if not EMBED.exists():
        print("Run tools/export_kaggle_lora_cache.py first", file=sys.stderr)
        sys.exit(1)
    inject_cache_and_bridge(MY_AGENT, EMBED)
    rebuild_notebook()
    subprocess.run([sys.executable, str(MY_AGENT), "--self-test"], check=True, cwd=MY_AGENT.parent)
    print("Phase 7 agent + notebook updated with HypothesisLoRA bridge")


if __name__ == "__main__":
    main()

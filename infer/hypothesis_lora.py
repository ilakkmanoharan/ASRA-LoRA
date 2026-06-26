"""HypothesisLoRA / SemanticsLoRA inference for Dataset 1 action-effect labels."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "data" / "generated"
DEFAULT_ADAPTER = ROOT / "adapters" / "hypothesis-lora-v0"
DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"

VALID_LABELS = frozenset(
    {
        "small_change",
        "large_change",
        "no_change",
        "repeated_state",
        "terminal_transition",
        "dead_end",
    }
)


def format_prompt(instruction: str, row_input: dict[str, Any]) -> str:
    return f"{instruction}\n\n{json.dumps(row_input, ensure_ascii=False)}"


def parse_label(text: str) -> str:
    text = text.strip().split("\n")[0].strip().lower()
    text = re.sub(r"[^a-z_]", "", text)
    if text in VALID_LABELS:
        return text
    for label in VALID_LABELS:
        if label in text:
            return label
    return "small_change"


def cache_key(state_hash: str, action: str) -> str:
    return f"{state_hash[:16]}|{action}"


class HypothesisLoRA:
    """Load Qwen2.5 + PEFT adapter and classify action-effect labels."""

    def __init__(
        self,
        adapter_dir: str | Path = DEFAULT_ADAPTER,
        base_model: str = DEFAULT_BASE,
        max_new_tokens: int = 12,
    ) -> None:
        self.adapter_dir = Path(adapter_dir)
        self.base_model = base_model
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device in {"mps", "cuda"} else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        if (self.adapter_dir / "adapter_config.json").exists():
            self._model = PeftModel.from_pretrained(base, str(self.adapter_dir))
        else:
            self._model = base
        self._model.to(device)
        self._model.eval()
        self._device = device

    def classify_action_effect(
        self,
        state_hash: str,
        action: str,
        diff_summary: str = "",
        num_changed_cells: int = 0,
    ) -> dict[str, Any]:
        row_input = {
            "state_hash": state_hash,
            "action": action,
            "diff_summary": diff_summary or f"changed_cells={num_changed_cells}",
            "num_changed_cells": num_changed_cells,
        }
        instruction = "Classify the action effect for this transition."
        self._load()
        import torch

        user = format_prompt(instruction, row_input)
        prompt = f"<|im_start|>user\n{user}\n<|im_start|>assistant\n"
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        text = self._tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        label = parse_label(text)
        return {
            "semantic_label": label,
            "hypothesis": label,
            "confidence": 0.72,
            "uncertainty": 0.28,
            "predicted_changed_cells": float(num_changed_cells),
            "observations": 0,
            "lora_source": "hypothesis_lora",
        }


def self_test(adapter_dir: str | Path = DEFAULT_ADAPTER, limit: int = 5) -> None:
    path = GENERATED / "dataset1_action_effect_v0.jsonl"
    model = HypothesisLoRA(adapter_dir=adapter_dir)
    for i, line in enumerate(path.open(encoding="utf-8")):
        if i >= limit:
            break
        row = json.loads(line)
        inp = row["input"]
        pred = model.classify_action_effect(
            inp["state_hash"],
            inp["action"],
            inp.get("diff_summary", ""),
            int(inp.get("num_changed_cells") or 0),
        )
        gold = row["output"]
        print(f"{i}: gold={gold} pred={pred['semantic_label']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.self_test:
        self_test(args.adapter, args.limit)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

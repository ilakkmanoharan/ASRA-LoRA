"""ExplorationLoRA inference — recommend next ARC-AGI-3 action."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "data" / "generated"
DEFAULT_ADAPTER = ROOT / "adapters" / "exploration-lora-v0"
DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"

VALID_ACTIONS = tuple([f"ACTION{i}" for i in range(1, 8)] + ["RESET"])


def format_prompt(instruction: str, row_input: dict[str, Any]) -> str:
    return f"{instruction}\n\n{json.dumps(row_input, ensure_ascii=False)}"


def parse_action(text: str) -> str:
    text = text.strip().split("\n")[0].strip().upper()
    for action in VALID_ACTIONS:
        if action in text:
            return action
    match = re.search(r"ACTION\d+", text)
    if match:
        return match.group(0)
    if "RESET" in text:
        return "RESET"
    return "ACTION1"


class ExplorationLoRA:
    """Load Qwen2.5 + PEFT adapter and recommend next exploration action."""

    def __init__(
        self,
        adapter_dir: str | Path = DEFAULT_ADAPTER,
        base_model: str = DEFAULT_BASE,
        max_new_tokens: int = 16,
    ) -> None:
        self.adapter_dir = Path(adapter_dir)
        self.base_model = base_model
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None
        self._device = "cpu"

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

    def recommend_next_action(
        self,
        *,
        frontier_summary: dict[str, Any],
        last_transitions: list[dict[str, Any]] | None = None,
        hypotheses: list[str] | None = None,
    ) -> dict[str, Any]:
        row_input: dict[str, Any] = {
            "frontier_summary": frontier_summary,
            "last_transitions": last_transitions or [],
        }
        if hypotheses:
            row_input["hypotheses"] = hypotheses

        instruction = "Recommend the next action given exploration context."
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
        action = parse_action(text)
        return {
            "next_action": action,
            "raw": text.strip(),
            "confidence": 0.7,
            "lora_source": "exploration_lora",
        }


def self_test(adapter_dir: str | Path = DEFAULT_ADAPTER, limit: int = 5) -> None:
    path = GENERATED / "dataset2_next_action_v0.jsonl"
    model = ExplorationLoRA(adapter_dir=adapter_dir)
    for i, line in enumerate(path.open(encoding="utf-8")):
        if i >= limit:
            break
        row = json.loads(line)
        inp = row["input"]
        pred = model.recommend_next_action(
            frontier_summary=inp["frontier_summary"],
            last_transitions=inp.get("last_transitions"),
        )
        gold = row["output"]
        print(f"{i}: gold={gold} pred={pred['next_action']}")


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

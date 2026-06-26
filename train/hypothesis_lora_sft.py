#!/usr/bin/env python3
"""Train HypothesisLoRA / SemanticsLoRA on Qwen2.5-1.5B (action-effect or ARC hypotheses)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "data" / "generated"
ADAPTERS = ROOT / "adapters"
REPORTS = ROOT / "data" / "reports"


def format_sft(row: dict) -> dict:
    user = f"{row['instruction']}\n\n{json.dumps(row['input'], ensure_ascii=False)}"
    out = row["output"]
    if not isinstance(out, str):
        out = json.dumps(out, ensure_ascii=False)
    return {"text": f"<|im_start|>user\n{user}\n<|im_start|>assistant\n{out}"}


def load_rows(path: Path, max_rows: int | None) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    if max_rows and len(rows) > max_rows:
        rng = random.Random(42)
        rng.shuffle(rows)
        rows = rows[:max_rows]
    return rows


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset1_action_effect_v0.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output", default="adapters/hypothesis-lora-v0")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--dry-run", action="store_true", help="Load data only; skip GPU training")
    args = parser.parse_args()

    path = GENERATED / args.dataset
    rows = load_rows(path, args.max_rows)
    texts = [format_sft(r) for r in rows]
    print(f"Loaded {len(texts)} SFT examples from {path.name}")

    if args.dry_run:
        ADAPTERS.mkdir(parents=True, exist_ok=True)
        manifest = {
            "status": "dry_run",
            "model": args.model,
            "dataset": args.dataset,
            "examples": len(texts),
            "metrics": {},
        }
        (ADAPTERS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print("Dry run complete — install torch/peft/trl and remove --dry-run to train.")
        return

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from trl import SFTTrainer
    except ImportError as exc:
        raise SystemExit("pip install -r requirements-train.txt") from exc

    device = pick_device()
    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    print(f"Training on device={device} dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if device == "mps":
        model.to(device)

    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    ds = Dataset.from_list(texts)
    out_dir = ROOT / args.output
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=TrainingArguments(
            output_dir=str(out_dir),
            max_steps=args.max_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            logging_steps=10,
            save_steps=max(20, args.max_steps),
            report_to="none",
            use_cpu=(device == "cpu"),
        ),
    )
    train_result = trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    loss = float(train_result.training_loss) if train_result.training_loss else None
    manifest = {
        "status": "trained",
        "model": args.model,
        "dataset": args.dataset,
        "examples": len(texts),
        "max_steps": args.max_steps,
        "device": device,
        "metrics": {"train_loss": loss},
    }
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    (ADAPTERS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    print(f"Saved adapter to {out_dir}")


if __name__ == "__main__":
    main()

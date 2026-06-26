"""Shared LoRA SFT helpers for ASRA-LoRA trainers."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "data" / "generated"
ADAPTERS = ROOT / "adapters"
REPORTS = ROOT / "data" / "reports"


def format_sft(row: dict) -> dict:
    instruction = row.get("instruction", "Complete the task.")
    user = f"{instruction}\n\n{json.dumps(row['input'], ensure_ascii=False)}"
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


def run_sft_trainer(
    *,
    rows: list[dict],
    model_name: str,
    output_dir: Path,
    max_steps: int,
    adapter_key: str,
    dataset_name: str,
    dry_run: bool,
) -> None:
    texts = [format_sft(r) for r in rows]
    print(f"Prepared {len(texts)} SFT examples for {adapter_key}")

    if dry_run:
        ADAPTERS.mkdir(parents=True, exist_ok=True)
        manifest_path = ADAPTERS / "manifest.json"
        manifest = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest[adapter_key] = {
            "status": "dry_run",
            "model": model_name,
            "dataset": dataset_name,
            "examples": len(texts),
            "metrics": {},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Dry run complete for {adapter_key}")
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
    print(f"Training {adapter_key} on device={device} dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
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
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=TrainingArguments(
            output_dir=str(output_dir),
            max_steps=max_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            logging_steps=10,
            save_steps=max(20, max_steps),
            report_to="none",
            use_cpu=(device == "cpu"),
        ),
        max_seq_length=512,
    )
    train_result = trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    loss = float(train_result.training_loss) if train_result.training_loss else None

    manifest_path = ADAPTERS / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[adapter_key] = {
        "status": "trained",
        "model": model_name,
        "dataset": dataset_name,
        "examples": len(texts),
        "max_steps": max_steps,
        "device": device,
        "metrics": {"train_loss": loss},
        "adapter_dir": str(output_dir.relative_to(ROOT)),
    }
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    print(f"Saved {adapter_key} adapter to {output_dir}")

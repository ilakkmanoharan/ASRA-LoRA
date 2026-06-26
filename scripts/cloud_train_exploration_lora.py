#!/usr/bin/env python3
"""Push ExplorationLoRA training to Kaggle GPU, wait, and download adapter weights."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
KERNEL_PKG = ROOT / "kaggle" / "exploration-lora-train"
BUNDLE_DIR = KERNEL_PKG / "bundle"
DEFAULT_SLUG = "ilakkmanoharan/asra-lora-exploration-train"


def setup_kaggle_credentials() -> None:
    token = os.getenv("KAGGLE_API_TOKEN") or os.getenv("KAGGLE_KEY")
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        return
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")
    if username and key:
        return
    if (Path.home() / ".kaggle" / "kaggle.json").exists():
        return
    raise SystemExit(
        "Set KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY, or ~/.kaggle/kaggle.json) "
        "for cloud training."
    )


def kernel_ref_from_push_url(url: str, fallback: str) -> str:
    if not url:
        return fallback
    full = url if url.startswith("http") else f"https://www.kaggle.com{url}"
    match = re.search(r"/code/([^/]+)/([^/?#]+)", urlparse(full).path)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    return fallback


def stage_kernel_bundle() -> None:
    """Copy trainer code + Dataset 2 into the kernel package (no git clone on Kaggle)."""
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)

    def copy_tree(rel: str) -> None:
        src = ROOT / rel
        dst = BUNDLE_DIR / rel
        shutil.copytree(src, dst)

    copy_tree("train")
    copy_tree("infer")
    (BUNDLE_DIR / "eval").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "eval/exploration_lora_eval.py", BUNDLE_DIR / "eval/exploration_lora_eval.py")
    shutil.copy2(ROOT / "requirements-train.txt", BUNDLE_DIR / "requirements-train.txt")
    dataset_dst = BUNDLE_DIR / "data" / "generated"
    dataset_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        ROOT / "data/generated/dataset2_next_action_v0.jsonl",
        dataset_dst / "dataset2_next_action_v0.jsonl",
    )


def write_cloud_config(*, max_rows: int, max_steps: int) -> Path:
    config_path = KERNEL_PKG / "cloud_train_config.json"
    config_path.write_text(
        json.dumps(
            {"max_rows": max_rows, "max_steps": max_steps, "run_eval": False},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return config_path


def push_kernel(*, max_rows: int, max_steps: int) -> tuple[str, str | None]:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    stage_kernel_bundle()
    write_cloud_config(max_rows=max_rows, max_steps=max_steps)
    response = api.kernels_push(str(KERNEL_PKG))
    version = getattr(response, "versionNumber", None)
    url = getattr(response, "url", "") or f"https://www.kaggle.com/code/{DEFAULT_SLUG}"
    slug = kernel_ref_from_push_url(url, DEFAULT_SLUG)
    return slug, str(version) if version is not None else None


def wait_for_kernel(
    kernel_slug: str,
    *,
    poll_seconds: int = 90,
    max_polls: int = 120,
    initial_delay_seconds: int = 60,
) -> str:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    if initial_delay_seconds > 0:
        time.sleep(initial_delay_seconds)

    last_error = ""
    for attempt in range(max_polls):
        try:
            status_response = api.kernels_status(kernel_slug)
        except Exception as exc:
            last_error = str(exc)
            time.sleep(poll_seconds)
            continue

        status = str(getattr(status_response, "status", status_response)).upper()
        if "." in status:
            status = status.split(".")[-1]
        if status in {"COMPLETE", "COMPLETED"}:
            return status
        if status in {"FAILED", "ERROR", "CANCELLED"}:
            failure = getattr(status_response, "failureMessage", None)
            raise SystemExit(f"Kernel {kernel_slug} failed: {status} {failure or last_error}")
        if attempt < max_polls - 1:
            time.sleep(poll_seconds)

    raise SystemExit(f"Kernel {kernel_slug} timed out after {max_polls} polls")


def download_output(kernel_slug: str, dest: Path) -> list[Path]:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    api.kernels_output(kernel_slug, str(dest), force=True, quiet=True)
    return [p for p in dest.rglob("*") if p.is_file()]


def install_adapter(download_dir: Path, adapter_dest: Path) -> Path:
    archive = download_dir / "exploration-lora-v0.tar.gz"
    extracted = download_dir / "exploration-lora-v0"

    if adapter_dest.exists():
        shutil.rmtree(adapter_dest)
    adapter_dest.parent.mkdir(parents=True, exist_ok=True)

    if archive.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(path=adapter_dest.parent)
    elif extracted.exists():
        shutil.copytree(extracted, adapter_dest)
    else:
        raise SystemExit(
            f"No adapter archive in Kaggle output. Files: {[p.name for p in download_dir.iterdir()]}"
        )

    if not (adapter_dest / "adapter_config.json").exists():
        raise SystemExit(f"Invalid adapter at {adapter_dest}")
    return adapter_dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rows", type=int, default=int(os.getenv("EXPLORATION_LORA_MAX_ROWS", "4000")))
    parser.add_argument("--max-steps", type=int, default=int(os.getenv("EXPLORATION_LORA_MAX_STEPS", "100")))
    parser.add_argument("--kernel-slug", default=DEFAULT_SLUG)
    parser.add_argument("--output-dir", default=str(ROOT / "adapters" / "exploration-lora-v0"))
    parser.add_argument("--download-dir", default=str(ROOT / "cloud-output" / "exploration-lora"))
    parser.add_argument("--push-only", action="store_true")
    parser.add_argument("--skip-push", action="store_true", help="Only wait/download from existing kernel slug")
    parser.add_argument("--no-wait", action="store_true", help="With --skip-push, download immediately without polling")
    args = parser.parse_args()

    setup_kaggle_credentials()

    kernel_slug = args.kernel_slug
    if not args.skip_push:
        print(f"Pushing training kernel to Kaggle GPU ({args.max_rows} rows, {args.max_steps} steps)...")
        kernel_slug, version = push_kernel(max_rows=args.max_rows, max_steps=args.max_steps)
        print(f"Pushed {kernel_slug} v{version}")
        if args.push_only:
            print(json.dumps({"kernel_slug": kernel_slug, "version": version}))
            return
        print("Waiting for Kaggle GPU training to complete (typically 15–45 min)...")
        wait_for_kernel(kernel_slug)
    else:
        print(f"Skipping push for {kernel_slug}")
        if not args.no_wait:
            print("Waiting for Kaggle GPU training to complete...")
            wait_for_kernel(kernel_slug)

    download_dir = Path(args.download_dir)
    files = download_output(kernel_slug, download_dir)
    print(f"Downloaded {len(files)} file(s) from Kaggle output")

    adapter_dest = Path(args.output_dir)
    install_adapter(download_dir, adapter_dest)
    print(f"Installed ExplorationLoRA weights to {adapter_dest}")

    eval_report = download_dir / "exploration_lora_eval.json"
    if eval_report.exists():
        reports = ROOT / "data" / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        shutil.copy2(eval_report, reports / "exploration_lora_eval.json")
        print(f"Copied eval report to {reports / 'exploration_lora_eval.json'}")

    manifest = download_dir / "manifest.json"
    if manifest.exists():
        shutil.copy2(manifest, ROOT / "adapters" / "manifest.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fetch ARC Prize 2026 ARC-AGI-3 competition bundle from Kaggle."""

from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "private" / "kaggle-dataset" / "competition"


def main() -> None:
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        print("Set KAGGLE_API_TOKEN (see private/secrets/kaggle-token.md)", file=sys.stderr)
        raise SystemExit(1)

    try:
        import kagglehub
    except ImportError:
        print("pip install kagglehub", file=sys.stderr)
        raise SystemExit(1)

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        cache_path = Path(kagglehub.competition_download("arc-prize-2026-arc-agi-3"))
    except Exception as exc:
        print(
            "Kaggle download failed. Accept competition rules at:\n"
            "https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules\n"
            f"Error: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    print(f"Cached at {cache_path}")
    for item in cache_path.iterdir():
        dest = OUT / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
        print(f"  -> {dest}")

    for zpath in OUT.glob("*.zip"):
        extract_dir = OUT / zpath.stem
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(extract_dir)
        print(f"  extracted {zpath.name} -> {extract_dir}")


if __name__ == "__main__":
    main()

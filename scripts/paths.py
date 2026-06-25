from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GENERATED_DIR = DATA_DIR / "generated"
SCHEMAS_DIR = DATA_DIR / "schemas"

# Override with ASRA_REPO env var if needed.
ASRA_REPO = Path(os.environ.get("ASRA_REPO", Path.home() / "Projects" / "asra"))
ASRA_DATA = ASRA_REPO / "asra-arc" / "data"
ASRA_SUBMISSIONS = ASRA_REPO / "kaggle-notebooks"
ARC_ORIGINAL_TRAINING = ASRA_DATA / "arc" / "original" / "_repo" / "data" / "training"
ARC_ORIGINAL_EVAL = ASRA_DATA / "arc" / "original" / "_repo" / "data" / "evaluation"
KAGGLE_COMPETITION_DIR = ROOT / "private" / "kaggle-dataset" / "competition"

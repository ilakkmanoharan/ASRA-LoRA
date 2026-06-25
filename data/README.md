# ASRA-LoRA datasets

Synthetic SFT datasets for LoRA training. Generated from local ASRA transition logs, Kaggle submission archives, and Original ARC tasks.

## Generate all datasets

```bash
cd ASRA-LoRA
python3 scripts/build_datasets.py
```

Requires `~/Projects/asra` (or set `ASRA_REPO`).

Outputs land in `data/generated/`:

| File | Dataset | Source |
|------|---------|--------|
| `dataset1_action_effect_v0.jsonl` | Action-effect classification | ASRA transition JSONL |
| `dataset2_next_action_v0.jsonl` | Next-action recommendation | Phase 3+ exploration metadata |
| `dataset3_failure_revision_v0.jsonl` | Failure → revision | Transition replay |
| `dataset4_submit_postmortem_v0.jsonl` | Submit post-mortem | `kaggle-notebooks/phase*/submissions/` |
| `dataset5_hypothesis_arc_v0.jsonl` | Grid → hypotheses | Original ARC train/eval |
| `dataset6_solution_arc_v0.jsonl` | Grid → output (baseline) | Original ARC |
| `dataset7_trace_trajectory_v0.jsonl` | Full reasoning traces | Transitions + ARC |

Row counts are recorded in `data/generated/manifest.json`.

## Kaggle ARC-AGI-3 competition data

Competition bundle (optional, for local agent runs):

```bash
export KAGGLE_API_TOKEN="..."   # never commit
python3 scripts/fetch_kaggle_arc.py
```

**Note:** Download requires accepting competition rules at  
https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules

Datasets 1–4 do **not** require the competition bundle — they use local `asra-arc/data` and submission archives.

## Schemas

See `data/schemas/README.md`.

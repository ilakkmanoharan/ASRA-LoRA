# ASRA-LoRA

[Research papers](PAPERS.md)

Adaptive Scientific Reasoning through LoRA fine-tuning on synthetic reasoning traces.

**Paper:** https://sci-layer.vercel.app/articles/asra-lora-adaptive-scientific-reasoning-lora-fine-tuning

## Datasets

```bash
python3 scripts/build_datasets.py
```

See [`data/README.md`](data/README.md) and [`data/generated/manifest.json`](data/generated/manifest.json).

| Dataset | Rows (v0) | Purpose |
|---------|-----------|---------|
| 1 — action effect | 81,391 | Semantics / HypothesisLoRA |
| 2 — next action | 70,342 | ExplorationLoRA |
| 3 — failure revision | 81,391 | FailureLoRA |
| 4 — submit post-mortem | 5 | Meta-agent / notebook strategist |
| 5 — ARC hypotheses | 1,859 | HypothesisLoRA (Original ARC) |
| 6 — ARC solutions | 1,859 | SolutionLoRA baseline |
| 7 — reasoning traces | 5,400 | TraceLoRA |

Sources: local ASRA transition logs (`ASRA_REPO/asra-arc/data`), Kaggle submission archives, Original ARC.

## Requirements

- Python 3.9+
- Local clone of [asra](https://github.com/ilakkmanoharan/asra) at `~/Projects/asra` or set `ASRA_REPO`

Optional: `kagglehub` + `KAGGLE_API_TOKEN` for ARC-AGI-3 competition bundle (`scripts/fetch_kaggle_arc.py`).

## Portfolio site (GitHub Pages)

```bash
pip install -r requirements-viz.txt
python3 scripts/build_portfolio_pages.py
```

Then enable **Settings → Pages → Branch `main` → `/docs`**.

Live URL: `https://ilakkmanoharan.github.io/ASRA-LoRA/`

Interactive explorer (local):

```bash
streamlit run scripts/explore_streamlit.py
```

## Train LoRA adapters

### HypothesisLoRA (Dataset 1)

```bash
pip install -r requirements-train.txt
python3 train/hypothesis_lora_sft.py --max-rows 5000 --max-steps 120
python3 eval/hypothesis_lora_eval.py
bash scripts/run_lora_pipeline.sh   # train + eval + Kaggle cache + Phase 7 sync
```

### ExplorationLoRA (Dataset 2)

**Local** (slow on CPU; use a GPU machine or cloud below):

```bash
python3 train/exploration_lora_sft.py --max-rows 4000 --max-steps 100
python3 eval/exploration_lora_eval.py
bash scripts/run_exploration_lora_pipeline.sh
python3 -m infer.exploration_lora --self-test --limit 5
```

**Cloud (Kaggle GPU)** — recommended:

1. Add `KAGGLE_API_TOKEN` to [ASRA-LoRA repository secrets](https://github.com/ilakkmanoharan/ASRA-LoRA/settings/secrets/actions).
2. **Actions → Train ExplorationLoRA (Kaggle GPU) → Run workflow** (defaults: 4000 rows, 100 steps).
3. When it finishes, download the **exploration-lora-v0** artifact and extract to `adapters/exploration-lora-v0/`, or re-run with **commit weights** enabled (~75MB).

From your machine (same Kaggle token):

```bash
python3 scripts/cloud_train_exploration_lora.py --max-rows 4000 --max-steps 100
```

Dry-run locally first: `python3 train/exploration_lora_sft.py --dry-run`

After weights exist at `adapters/exploration-lora-v0/`, the ARC-AGI-3 daily agent uses `exploration_lora` mode instead of heuristics.

Merge ARC-AGI-3 research cycle exports:

```bash
cat ../ilakk-manoharan/arc-agi-3-research/research/datasets/*/dataset2_exploration_cycle.jsonl \
  >> data/generated/dataset2_next_action_v0.jsonl
```

## Layout

```text
paper/           Concept paper
data/            Schemas + generated JSONL + reports
docs/            GitHub Pages portfolio (Tier 1–3)
scripts/         Dataset builders + viz + Streamlit
train/           Qwen2.5 LoRA SFT
private/         Roadmaps, marketing (gitignored)
```

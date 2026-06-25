# ASRA-LoRA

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

## Layout

```text
paper/           Concept paper
data/            Schemas + generated JSONL
scripts/         Dataset builders
private/         Roadmaps, marketing (gitignored)
```

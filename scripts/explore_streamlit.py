#!/usr/bin/env python3
"""Streamlit explorer — pick any dataset row and inspect input/output."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "data" / "generated"

DATASETS = {
    "1 — Action effect": "dataset1_action_effect_v0.jsonl",
    "2 — Next action": "dataset2_next_action_v0.jsonl",
    "3 — Failure revision": "dataset3_failure_revision_v0.jsonl",
    "4 — Submit post-mortem": "dataset4_submit_postmortem_v0.jsonl",
    "5 — ARC hypotheses": "dataset5_hypothesis_arc_v0.jsonl",
    "6 — ARC solutions": "dataset6_solution_arc_v0.jsonl",
    "7 — Traces": "dataset7_trace_trajectory_v0.jsonl",
}


@st.cache_data
def load_rows(filename: str, limit: int = 5000) -> list[dict]:
    path = GENERATED / filename
    rows = []
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if i >= limit:
                break
            rows.append(json.loads(line))
    return rows


def render_grid(grid: list[list[int]]) -> None:
    if not grid:
        return
    colors = {0: "#000", 1: "#0074D9", 2: "#FF4136", 3: "#2ECC40", 4: "#FFDC00", 5: "#AAA", 6: "#F012BE", 7: "#FF851B", 8: "#7FDBFF", 9: "#870C25"}
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    arr = np.array(grid)
    cmap = [colors.get(i, "#333") for i in range(10)]
    fig, ax = plt.subplots(figsize=(min(6, len(grid[0]) * 0.4), min(6, len(grid) * 0.4)))
    for y in range(arr.shape[0]):
        for x in range(arr.shape[1]):
            ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=colors.get(int(arr[y, x]), "#333"), edgecolor="#222"))
    ax.set_xlim(0, arr.shape[1])
    ax.set_ylim(0, arr.shape[0])
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")
    st.pyplot(fig)


def main() -> None:
    st.set_page_config(page_title="ASRA-LoRA Dataset Explorer", layout="wide")
    st.title("ASRA-LoRA Dataset Explorer")
    st.caption("Tier 2 — interactive row browser for training QA")
    choice = st.selectbox("Dataset", list(DATASETS.keys()))
    filename = DATASETS[choice]
    limit = st.slider("Rows loaded", 100, 5000, 1000, step=100)
    rows = load_rows(filename, limit=limit)
    idx = st.number_input("Row index", 0, max(0, len(rows) - 1), 0)
    row = rows[idx]
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input")
        st.json(row.get("input"))
        inp = row.get("input") or {}
        if "input_grid" in inp:
            render_grid(inp["input_grid"])
        if "output_grid" in inp:
            st.caption("Output grid (hypothesis tasks)")
            render_grid(inp["output_grid"])
    with col2:
        st.subheader("Output")
        st.json(row.get("output"))
        out = row.get("output") or {}
        if isinstance(out, dict) and "output_grid" in out:
            render_grid(out["output_grid"])
    st.subheader("Metadata")
    st.json(row.get("meta", {}))


if __name__ == "__main__":
    main()

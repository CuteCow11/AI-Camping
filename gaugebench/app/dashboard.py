from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from gaugebench.analysis.taxonomy import classify_error
from gaugebench.gen.augment import apply_augmentations, sample_augmentation_params
from gaugebench.gen.gauge import render_gauge
from gaugebench.gen.tasks import _sample_t1_spec

ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR = ROOT / "samples"


@st.cache_data
def _load_jsonl(path_str: str) -> list[dict[str, Any]]:
    p = Path(path_str)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


@st.cache_data
def _load_json(path_str: str) -> dict[str, Any]:
    p = Path(path_str)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="GaugeBench Dashboard", layout="wide")
    st.title("GaugeBench: Analog Gauge & Dial Meter Evaluation")

    tasks = _load_jsonl(str(SAMPLES_DIR / "tasks.jsonl"))
    preds = _load_jsonl(str(SAMPLES_DIR / "predictions.jsonl"))
    val_report = _load_json(str(SAMPLES_DIR / "validation_report.json"))
    items_by_id = {it["id"]: it for it in tasks}

    if not tasks:
        st.warning("No tasks found in samples/tasks.jsonl. Run `gaugebench generate` first.")
        return

    with st.sidebar:
        st.header("Filters")
        all_models = sorted({r["model"] for r in preds})
        sel_models = st.multiselect("Models", all_models, default=all_models)
        all_tasks = sorted({it["task_type"] for it in tasks})
        sel_tasks = st.multiselect("Task Types", all_tasks, default=all_tasks)
        sel_diffs = st.multiselect("Difficulty", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
        sel_cond = st.selectbox("Condition", ["standard", "text_only", "zoom"], index=0)

    filtered_preds = [
        r
        for r in preds
        if r["model"] in sel_models
        and r["task_type"] in sel_tasks
        and int(r["difficulty"]) in sel_diffs
        and r["condition"] == sel_cond
        and r["correct"] is not None
    ]

    tab_lb, tab_browser, tab_failures, tab_val, tab_figs, tab_live = st.tabs(
        [
            "Leaderboard",
            "Item Browser",
            "Failure Gallery",
            "Validation",
            "Figures",
            "Live Generate",
        ]
    )

    with tab_lb:
        if not filtered_preds:
            st.info("No predictions match the current filter selection.")
        else:
            df = pd.DataFrame(filtered_preds)
            board = (
                df.groupby("model")
                .agg(
                    scored=("correct", "count"),
                    accuracy=("correct", "mean"),
                    mean_latency_s=("latency_s", "mean"),
                    total_cost_usd=("cost_usd", "sum"),
                )
                .reset_index()
                .sort_values("accuracy", ascending=False)
            )
            board["accuracy"] = (board["accuracy"] * 100).round(1)
            board["mean_latency_s"] = board["mean_latency_s"].round(2)
            board["total_cost_usd"] = board["total_cost_usd"].round(4)
            st.dataframe(board, use_container_width=True, hide_index=True)

            pivot = (
                df.pivot_table(
                    index="model",
                    columns="task_type",
                    values="correct",
                    aggfunc="mean",
                )
                * 100.0
            ).round(1)
            st.subheader("Accuracy (%) by Model and Task")
            st.dataframe(pivot, use_container_width=True)

    with tab_browser:
        browser_items = [
            it
            for it in tasks
            if it["task_type"] in sel_tasks and int(it["difficulty"]) in sel_diffs
        ]
        if not browser_items:
            st.info("No items match the filter.")
        else:
            item_ids = [it["id"] for it in browser_items]
            chosen_id = st.selectbox("Item ID", item_ids)
            item = items_by_id[chosen_id]
            cols = st.columns([1.2, 1.3])
            with cols[0]:
                for rel in item["image_paths"]:
                    img_path = SAMPLES_DIR / rel
                    if img_path.exists():
                        st.image(Image.open(img_path), caption=rel, use_container_width=True)
            with cols[1]:
                st.markdown(
                    f"**Task:** `{item['task_type']}` | **Difficulty:** `{item['difficulty']}`"
                )
                st.markdown(f"**Question:** {item['question']}")
                st.markdown(f"**Reference:** `{item['answer']}` (tolerance `{item['tolerance']}`)")
                item_preds = [
                    r for r in preds if r["id"] == chosen_id and r["condition"] == sel_cond
                ]
                rows_display = []
                for r in item_preds:
                    err_tag = classify_error(item, r) or ("correct" if r["correct"] else "other")
                    rows_display.append(
                        {
                            "model": r["model"],
                            "answer": r["parsed_answer"],
                            "correct": r["correct"],
                            "confidence": r["confidence"],
                            "error_tag": err_tag,
                        }
                    )
                if rows_display:
                    st.dataframe(
                        pd.DataFrame(rows_display), use_container_width=True, hide_index=True
                    )

    with tab_failures:
        failures = [r for r in filtered_preds if r["correct"] is False]
        st.write(f"Showing up to 24 failures out of {len(failures)} matching incorrect responses.")
        cols = st.columns(3)
        for idx, r in enumerate(failures[:24]):
            it = items_by_id[r["id"]]
            tag = classify_error(it, r) or "other"
            with cols[idx % 3]:
                img_path = SAMPLES_DIR / it["image_paths"][0]
                if img_path.exists():
                    st.image(Image.open(img_path), use_container_width=True)
                st.caption(
                    f"{r['id']} | {r['model']} | ref={r['reference']} | "
                    f"pred={r['parsed_answer']} | tag={tag}"
                )

    with tab_val:
        if not val_report:
            st.info("No validation_report.json found.")
        else:
            st.json(val_report)

    with tab_figs:
        fig_dir = SAMPLES_DIR / "figures"
        figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
        if not figs:
            st.info("No figures generated yet. Run `gaugebench analyze`.")
        else:
            cols = st.columns(2)
            for idx, fp in enumerate(figs):
                with cols[idx % 2]:
                    st.image(Image.open(fp), caption=fp.name, use_container_width=True)

    with tab_live:
        diff_slider = st.slider("Difficulty", min_value=1, max_value=5, value=3)
        seed_input = st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)
        if st.button("Generate T1 Item"):
            rng = random.Random(int(seed_input) + diff_slider * 97)
            spec = _sample_t1_spec(rng, diff_slider)
            ren = render_gauge(spec, rng=rng)
            aug_p = sample_augmentation_params(diff_slider, rng)
            aug = apply_augmentations(
                ren.image,
                ren.needle_mask,
                ren.label_boxes,
                ren.needle_tip_xy,
                ren.center_xy,
                aug_p,
                rng,
            )
            st.image(aug.image, caption=f"Reference: {spec.needle_value} {spec.unit}", width=512)
            st.json(spec.to_dict())


if __name__ == "__main__":
    main()

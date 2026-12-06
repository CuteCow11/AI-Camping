from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from gaugebench.analysis.calibration import plot_reliability_diagram
from gaugebench.analysis.curves import compute_and_plot_psychometrics
from gaugebench.analysis.score import parse_numeric
from gaugebench.analysis.taxonomy import summarize_error_taxonomy

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _plot_accuracy_by_task(
    preds: list[dict[str, Any]],
    out_path: Path,
) -> dict[str, dict[str, float]]:
    models = sorted({r["model"] for r in preds if r["condition"] == "standard"})
    tasks = sorted({r["task_type"] for r in preds if r["condition"] == "standard"})
    table: dict[str, dict[str, float]] = {}

    x = np.arange(len(tasks))
    width = 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=140)

    for idx, model in enumerate(models):
        table[model] = {}
        vals: list[float] = []
        for task in tasks:
            rows = [
                r
                for r in preds
                if r["model"] == model
                and r["condition"] == "standard"
                and r["task_type"] == task
                and r["correct"] is not None
            ]
            acc = (sum(1 for r in rows if r["correct"]) / len(rows)) if rows else 0.0
            table[model][task] = acc
            vals.append(acc)
        offset = (idx - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=model)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Standard Condition Accuracy by Model and Task")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return table


def _plot_accuracy_by_difficulty(
    preds: list[dict[str, Any]],
    out_path: Path,
) -> dict[str, dict[int, float]]:
    models = sorted({r["model"] for r in preds if r["condition"] == "standard"})
    diffs = [1, 2, 3, 4, 5]
    table: dict[str, dict[int, float]] = {}

    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=140)
    for model in models:
        table[model] = {}
        vals: list[float] = []
        for d in diffs:
            rows = [
                r
                for r in preds
                if r["model"] == model
                and r["condition"] == "standard"
                and int(r["difficulty"]) == d
                and r["correct"] is not None
            ]
            acc = (sum(1 for r in rows if r["correct"]) / len(rows)) if rows else 0.0
            table[model][d] = acc
            vals.append(acc)
        ax.plot(diffs, vals, marker="o", linewidth=2.0, label=model)

    ax.set_xticks(diffs)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Difficulty Level")
    ax.set_ylabel("Accuracy")
    ax.set_title("Standard Condition Accuracy vs Difficulty")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return table


def _plot_error_taxonomy(
    taxonomy: dict[str, dict[str, int]],
    out_path: Path,
) -> None:
    models = sorted(taxonomy.keys())
    if not models:
        return
    categories = [
        "off_by_one_minor",
        "major_minor_confusion",
        "wrong_scale_ring",
        "dial_direction_error",
        "hallucinated_on_unanswerable",
        "sign_error",
        "other",
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=140)
    x = np.arange(len(models))
    bottom = np.zeros(len(models))
    for cat in categories:
        counts = np.array([taxonomy[m].get(cat, 0) for m in models], dtype=np.float64)
        if counts.sum() > 0:
            ax.bar(x, counts, bottom=bottom, label=cat)
            bottom += counts
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Error Count")
    ax.set_title("Error Taxonomy by Model (Standard Condition)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_ablation_gaps(
    cond_acc: dict[tuple[str, str], float],
    models: list[str],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=140)
    x = np.arange(len(models))
    w = 0.25
    std = [cond_acc.get((m, "standard"), 0.0) for m in models]
    txt = [cond_acc.get((m, "text_only"), 0.0) for m in models]
    zm = [cond_acc.get((m, "zoom"), 0.0) for m in models]
    ax.bar(x - w, std, width=w, label="standard")
    ax.bar(x, txt, width=w, label="text_only")
    ax.bar(x + w, zm, width=w, label="zoom (T1/T2/T3/T6)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Condition Comparison: Standard vs Text-Only vs Zoom")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _compute_counterfactual_consistency(
    items_by_id: dict[str, dict[str, Any]],
    preds: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    pairs_by_model: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in preds:
        if row["condition"] != "standard":
            continue
        item = items_by_id.get(row["id"])
        if item and item.get("pair_id"):
            pairs_by_model[row["model"]][item["pair_id"]].append(row)

    out: dict[str, dict[str, Any]] = {}
    for model, pair_map in sorted(pairs_by_model.items()):
        total_pairs = 0
        both_correct = 0
        monotonic = 0
        for _pid, rows in pair_map.items():
            if len(rows) != 2:
                continue
            total_pairs += 1
            r_a, r_b = sorted(rows, key=lambda r: r["id"])
            if r_a["correct"] and r_b["correct"]:
                both_correct += 1
            p_a = parse_numeric(r_a["raw_answer"])
            p_b = parse_numeric(r_b["raw_answer"])
            ref_a = float(items_by_id[r_a["id"]]["answer"])
            ref_b = float(items_by_id[r_b["id"]]["answer"])
            if p_a is not None and p_b is not None:
                expected_delta = ref_b - ref_a
                observed_delta = p_b - p_a
                if (
                    expected_delta * observed_delta > 0
                    and abs(observed_delta - expected_delta) <= abs(expected_delta) * 0.75
                ):
                    monotonic += 1
        out[model] = {
            "pairs": total_pairs,
            "both_correct_rate": (both_correct / total_pairs) if total_pairs else 0.0,
            "monotonic_shift_rate": (monotonic / total_pairs) if total_pairs else 0.0,
        }
    return out


def run_analysis(
    tasks_path: Path,
    predictions_path: Path,
    figures_dir: Path,
    findings_md_path: Path,
) -> Path:
    """Compute all benchmark metrics, generate figures, and write FINDINGS.md."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = tasks_path.parent
    items = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    items_by_id = {it["id"]: it for it in items}
    preds = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in preds:
        if row["correct"] is not None:
            by_group[(row["model"], row["condition"])].append(row)

    cond_acc: dict[tuple[str, str], float] = {}
    for (m, c), rows in by_group.items():
        cond_acc[(m, c)] = sum(1 for r in rows if r["correct"]) / len(rows)

    models = sorted({r["model"] for r in preds})
    task_table = _plot_accuracy_by_task(preds, figures_dir / "accuracy_by_task.png")
    diff_table = _plot_accuracy_by_difficulty(preds, figures_dir / "accuracy_by_difficulty.png")
    taxonomy = summarize_error_taxonomy(items_by_id, preds)
    _plot_error_taxonomy(taxonomy, figures_dir / "error_taxonomy.png")
    _plot_ablation_gaps(cond_acc, models, figures_dir / "ablation_gaps.png")
    psychometrics = compute_and_plot_psychometrics(items_by_id, preds, figures_dir)
    calibration = plot_reliability_diagram(preds, figures_dir / "calibration_reliability.png")
    counterfactual = _compute_counterfactual_consistency(items_by_id, preds)

    # Zoom gain evaluated on the tasks that received zoom crops (T1, T2, T3, T6).
    zoom_gains: dict[str, tuple[float, float, float]] = {}
    for m in models:
        zoom_ids = {r["id"] for r in preds if r["model"] == m and r["condition"] == "zoom"}
        std_sub = [
            r
            for r in preds
            if r["model"] == m
            and r["condition"] == "standard"
            and r["id"] in zoom_ids
            and r["correct"] is not None
        ]
        zm_sub = [
            r
            for r in preds
            if r["model"] == m
            and r["condition"] == "zoom"
            and r["id"] in zoom_ids
            and r["correct"] is not None
        ]
        s_acc = (sum(1 for r in std_sub if r["correct"]) / len(std_sub)) if std_sub else 0.0
        z_acc = (sum(1 for r in zm_sub if r["correct"]) / len(zm_sub)) if zm_sub else 0.0
        zoom_gains[m] = (s_acc, z_acc, z_acc - s_acc)

    lines = [
        "# GaugeBench Findings",
        "",
        "## Summary by Model and Condition",
        "",
        "| Model | Condition | Scored | Accuracy | Mean Latency (s) | Total Cost ($) | Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (model, cond), rows in sorted(by_group.items()):
        acc = cond_acc[(model, cond)]
        lat = sum(float(r.get("latency_s") or 0.0) for r in rows) / len(rows)
        cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        errs = sum(1 for r in rows if r.get("error"))
        lines.append(
            f"| {model} | {cond} | {len(rows)} | {acc:.1%} | {lat:.2f} | {cost:.4f} | {errs} |"
        )

    lines.extend(["", "## Standard Accuracy by Task", ""])
    tasks = sorted({t for m_map in task_table.values() for t in m_map})
    lines.append("| Model | " + " | ".join(tasks) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in tasks) + " |")
    for m in models:
        vals = " | ".join(f"{task_table.get(m, {}).get(t, 0.0):.1%}" for t in tasks)
        lines.append(f"| {m} | {vals} |")

    lines.extend(["", "## Standard Accuracy by Difficulty", ""])
    lines.append("| Model | d=1 | d=2 | d=3 | d=4 | d=5 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        vals = " | ".join(f"{diff_table.get(m, {}).get(d, 0.0):.1%}" for d in (1, 2, 3, 4, 5))
        lines.append(f"| {m} | {vals} |")

    lines.extend(["", "## Visual-Necessity Gap, Zoom Gain, and Probes", ""])
    lines.append(
        "| Model | Standard | Text-Only | Visual Gap | "
        "Zoom Delta (T1/2/3/6) | Minor-Tick Probe | Bracket Probe |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        s_all = cond_acc.get((m, "standard"), 0.0)
        t_all = cond_acc.get((m, "text_only"), 0.0)
        v_gap = s_all - t_all
        _, _, z_delta = zoom_gains.get(m, (0.0, 0.0, 0.0))
        p_mt = cond_acc.get((m, "probe_minor_tick"), 0.0)
        p_br = cond_acc.get((m, "probe_bracket"), 0.0)
        lines.append(
            f"| {m} | {s_all:.1%} | {t_all:.1%} | {v_gap:+.1%} | "
            f"{z_delta:+.1%} | {p_mt:.1%} | {p_br:.1%} |"
        )

    lines.extend(["", "## Psychometric 50% Thresholds", ""])
    lines.append("| Model | Tilt x50 (deg) | Blur x50 | Tick Density x50 |")
    lines.append("| --- | ---: | ---: | ---: |")
    for m in models:
        t50 = psychometrics.get("tilt", {}).get(m, {}).get("threshold_50")
        b50 = psychometrics.get("blur", {}).get(m, {}).get("threshold_50")
        d50 = psychometrics.get("tick_density", {}).get(m, {}).get("threshold_50")
        t50_s = str(t50) if t50 is not None else "n/a"
        b50_s = str(b50) if b50 is not None else "n/a"
        d50_s = str(d50) if d50 is not None else "n/a"
        lines.append(f"| {m} | {t50_s} | {b50_s} | {d50_s} |")

    lines.extend(["", "## Error Taxonomy (Standard Condition)", ""])
    cats = [
        "off_by_one_minor",
        "major_minor_confusion",
        "wrong_scale_ring",
        "dial_direction_error",
        "hallucinated_on_unanswerable",
        "sign_error",
        "other",
    ]
    lines.append("| Model | " + " | ".join(cats) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in cats) + " |")
    for m in models:
        row_vals = " | ".join(str(taxonomy.get(m, {}).get(c, 0)) for c in cats)
        lines.append(f"| {m} | {row_vals} |")

    lines.extend(["", "## Counterfactual Pair Consistency and Calibration", ""])
    lines.append("| Model | Pairs | Both Correct | Monotonic +1 Tick | ECE | Brier |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        cf = counterfactual.get(m, {})
        cal = calibration.get(m, {})
        ece_s = f"{cal['ece']:.3f}" if cal.get("ece") is not None else "n/a"
        br_s = f"{cal['brier']:.3f}" if cal.get("brier") is not None else "n/a"
        lines.append(
            f"| {m} | {cf.get('pairs', 0)} | {cf.get('both_correct_rate', 0.0):.1%} | "
            f"{cf.get('monotonic_shift_rate', 0.0):.1%} | {ece_s} | {br_s} |"
        )

    lines.extend(["", "## Model-by-Model Evidence Summary", ""])
    for m in models:
        s_all = cond_acc.get((m, "standard"), 0.0)
        t_all = cond_acc.get((m, "text_only"), 0.0)
        _, _, z_delta = zoom_gains.get(m, (0.0, 0.0, 0.0))
        top_err = max(taxonomy.get(m, {"none": 0}).items(), key=lambda kv: kv[1])[0]
        top_task = max(task_table.get(m, {"n/a": 0.0}).items(), key=lambda kv: kv[1])
        low_task = min(task_table.get(m, {"n/a": 0.0}).items(), key=lambda kv: kv[1])
        lines.append(
            f"- **{m}**: standard accuracy `{s_all:.1%}` vs text-only `{t_all:.1%}` "
            f"(visual gap `{s_all - t_all:+.1%}`), zoom delta `{z_delta:+.1%}`; "
            f"strongest on `{top_task[0]}` (`{top_task[1]:.1%}`), weakest on `{low_task[0]}` "
            f"(`{low_task[1]:.1%}`); dominant failure mode `{top_err}`."
        )

    summary_json = {
        "task_table": task_table,
        "diff_table": diff_table,
        "taxonomy": taxonomy,
        "psychometrics": psychometrics,
        "calibration": calibration,
        "counterfactual": counterfactual,
        "zoom_gains": {
            m: {"std": v[0], "zoom": v[1], "delta": v[2]} for m, v in zoom_gains.items()
        },
    }
    (samples_dir / "analysis_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    findings_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return findings_md_path

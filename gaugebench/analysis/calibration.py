from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_calibration_metrics(rows: list[dict[str, Any]], n_bins: int = 10) -> dict[str, Any]:
    """Compute ECE, Brier score, and binned reliability stats from confidence and correctness."""
    confs: list[float] = []
    accs: list[float] = []
    for r in rows:
        if r.get("correct") is None:
            continue
        c = r.get("confidence")
        if isinstance(c, (int, float)) and not isinstance(c, bool):
            confs.append(max(0.0, min(1.0, float(c))))
            accs.append(1.0 if r["correct"] else 0.0)

    if not confs:
        return {"count": 0, "ece": None, "brier": None, "bins": []}

    c_arr = np.array(confs, dtype=np.float64)
    a_arr = np.array(accs, dtype=np.float64)
    brier = float(np.mean((c_arr - a_arr) ** 2))

    ece = 0.0
    bins_out: list[dict[str, float]] = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if hi == 1.0:
            mask = (c_arr >= lo) & (c_arr <= hi)
        else:
            mask = (c_arr >= lo) & (c_arr < hi)
        cnt = int(np.count_nonzero(mask))
        if cnt > 0:
            mean_c = float(np.mean(c_arr[mask]))
            mean_a = float(np.mean(a_arr[mask]))
            ece += (cnt / len(c_arr)) * abs(mean_a - mean_c)
            bins_out.append({"conf": mean_c, "acc": mean_a, "count": cnt})

    return {
        "count": len(confs),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "mean_conf": round(float(c_arr.mean()), 4),
        "mean_acc": round(float(a_arr.mean()), 4),
        "bins": bins_out,
    }


def plot_reliability_diagram(
    preds: list[dict[str, Any]],
    out_path: Path,
) -> dict[str, dict[str, Any]]:
    """Plot calibration reliability curves per model on standard condition."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    models = sorted({r["model"] for r in preds if r["condition"] == "standard"})
    metrics_by_model: dict[str, dict[str, Any]] = {}

    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=140)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Perfect calibration")

    for model in models:
        rows = [r for r in preds if r["model"] == model and r["condition"] == "standard"]
        cal = compute_calibration_metrics(rows)
        metrics_by_model[model] = cal
        if cal["bins"]:
            xs = [b["conf"] for b in cal["bins"]]
            ys = [b["acc"] for b in cal["bins"]]
            ax.plot(xs, ys, marker="o", linewidth=2.0, label=f"{model} (ECE={cal['ece']:.3f})")

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Reported Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Confidence Calibration Reliability Diagram")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return metrics_by_model

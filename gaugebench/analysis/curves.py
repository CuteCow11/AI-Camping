from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fit_logistic_threshold(xs: list[float], ys: list[int]) -> dict[str, Any]:
    """Fit logistic accuracy curve P(correct | x) and compute its 50% crossing point."""
    if len(xs) < 6 or len(set(ys)) < 2:
        mean_acc = float(np.mean(ys)) if ys else 0.0
        return {"slope": 0.0, "intercept": 0.0, "threshold_50": None, "mean_acc": mean_acc}

    x_arr = np.array(xs, dtype=np.float64).reshape(-1, 1)
    y_arr = np.array(ys, dtype=np.int32)
    clf = LogisticRegression(C=10.0, max_iter=500)
    clf.fit(x_arr, y_arr)
    b0 = float(clf.intercept_[0])
    b1 = float(clf.coef_[0][0])
    x_50 = (-b0 / b1) if abs(b1) > 1e-6 else None
    return {
        "slope": round(b1, 5),
        "intercept": round(b0, 5),
        "threshold_50": round(x_50, 2) if x_50 is not None else None,
        "mean_acc": round(float(y_arr.mean()), 4),
    }


def extract_factor(item: dict[str, Any], factor_name: str) -> float | None:
    factors = item.get("factors", {})
    if factor_name == "tilt":
        val = factors.get("perspective_deg")
        return float(val) if val is not None else None
    if factor_name == "blur":
        b = float(factors.get("blur_radius") or 0.0)
        m = float(factors.get("motion_blur_len") or 0.0)
        return round(b + 0.2 * m, 4)
    if factor_name == "tick_density":
        val = factors.get("tick_density")
        return float(val) if val is not None else None
    return None


def compute_and_plot_psychometrics(
    items_by_id: dict[str, dict[str, Any]],
    preds: list[dict[str, Any]],
    figures_dir: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Fit logistic psychometric curves vs tilt, blur, and tick density and save plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    factors_meta = [
        ("tilt", "Perspective Tilt (deg)", "psychometric_tilt.png"),
        ("blur", "Combined Blur Index", "psychometric_blur.png"),
        ("tick_density", "Tick Label Count", "psychometric_tick_density.png"),
    ]
    models = sorted({r["model"] for r in preds if r["condition"] == "standard"})
    summary: dict[str, dict[str, dict[str, Any]]] = {}

    for fname, xlabel, out_name in factors_meta:
        fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=140)
        summary[fname] = {}
        for model in models:
            xs: list[float] = []
            ys: list[int] = []
            for row in preds:
                if (
                    row["model"] != model
                    or row["condition"] != "standard"
                    or row["correct"] is None
                ):
                    continue
                x = extract_factor(items_by_id[row["id"]], fname)
                if x is not None:
                    xs.append(x)
                    ys.append(1 if row["correct"] else 0)
            fit = fit_logistic_threshold(xs, ys)
            summary[fname][model] = fit
            if xs:
                x_min, x_max = min(xs), max(xs)
                grid = np.linspace(x_min, x_max, 80)
                if abs(fit["slope"]) > 1e-6:
                    logits = fit["intercept"] + fit["slope"] * grid
                    probs = 1.0 / (1.0 + np.exp(-logits))
                else:
                    probs = np.full_like(grid, fit["mean_acc"])
                t50 = fit["threshold_50"]
                lbl = f"{model} (x50={t50:.1f})" if t50 is not None else model
                ax.plot(grid, probs, linewidth=2.0, label=lbl)

                # Overlay binned empirical rates for visual verification.
                bins = np.linspace(x_min, x_max + 1e-6, 5)
                for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
                    vals = [y for xv, y in zip(xs, ys, strict=True) if b0 <= xv < b1]
                    if vals:
                        ax.scatter([(b0 + b1) / 2.0], [sum(vals) / len(vals)], s=22, alpha=0.65)

        ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1.0)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Psychometric Curve: Accuracy vs {xlabel}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures_dir / out_name)
        plt.close(fig)

    return summary

from __future__ import annotations

from collections import Counter
from typing import Any

from gaugebench.analysis.score import normalize_abstention, normalize_dial_string, parse_numeric


def classify_error(item: dict[str, Any], pred_row: dict[str, Any]) -> str | None:
    """Assign a domain-specific error category for an incorrect prediction."""
    if pred_row.get("correct") is True:
        return None
    if pred_row.get("correct") is None:
        return None

    ref = item["answer"]
    raw_ans = pred_row.get("raw_answer")
    if ref == "cannot_determine":
        return "hallucinated_on_unanswerable"
    if normalize_abstention(raw_ans):
        return "other"

    ttype = item["task_type"]
    params = item.get("params", {})
    factors = item.get("factors", {})

    if ttype in ("T1", "T2"):
        pred_num = parse_numeric(raw_ans)
        if pred_num is None:
            return "other"
        ref_num = float(ref)
        tol = float(item["tolerance"])

        if ttype == "T2" and params.get("scale_type") == "dual_ring":
            conv = float(params.get("inner_conversion", 1.0))
            needle_val = float(params["needle_value"])
            other_val = needle_val if factors.get("target_ring") == "inner" else needle_val * conv
            if abs(pred_num - other_val) <= max(2.0 * tol, 0.08 * abs(other_val) + 0.5):
                return "wrong_scale_ring"

        m_tick = float(factors.get("minor_tick") or (2.0 * tol))
        if factors.get("target_ring") == "inner":
            m_tick = m_tick * float(params.get("inner_conversion", 1.0))
        err = abs(pred_num - ref_num)
        if err <= 1.55 * m_tick:
            return "off_by_one_minor"

        maj_step = float(params.get("major_step", 10.0))
        if factors.get("target_ring") == "inner" and params.get("inner_major_step"):
            maj_step = float(params["inner_major_step"])
        # Check if error looks like miscounting minor subdivisions or reading wrong major tick.
        if err <= 0.6 * maj_step or abs(err % maj_step) <= 1.5 * m_tick:
            return "major_minor_confusion"
        return "other"

    if ttype == "T5":
        ref_str = str(ref)
        pred_str = normalize_dial_string(raw_ans, len(ref_str))
        if pred_str is None:
            return "other"
        directions = factors.get("directions", [])
        for i, (rc, pc) in enumerate(zip(ref_str, pred_str, strict=True)):
            if rc != pc:
                rd, pd = int(rc), int(pc)
                # Opposite-direction read maps digit d -> (10 - d) % 10 (or adjacent carry).
                if pd == (10 - rd) % 10 or (i < len(directions) and directions[i] == "CCW"):
                    return "dial_direction_error"
                if abs(pd - rd) in (1, 9):
                    return "dial_direction_error"
        return "other"

    if ttype == "T6":
        pred_num = parse_numeric(raw_ans)
        if pred_num is not None:
            ref_num = float(ref)
            tol = float(item["tolerance"])
            if pred_num * ref_num < 0 and abs(abs(pred_num) - abs(ref_num)) <= max(2.0 * tol, 0.5):
                return "sign_error"
        return "other"

    return "other"


def summarize_error_taxonomy(
    items_by_id: dict[str, dict[str, Any]],
    preds: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    """Count error taxonomy labels per model on the standard condition."""
    counts: dict[str, Counter[str]] = {}
    for row in preds:
        if row["condition"] != "standard" or row["correct"] is not False:
            continue
        item = items_by_id[row["id"]]
        tag = classify_error(item, row) or "other"
        counts.setdefault(row["model"], Counter())[tag] += 1
    return {m: dict(c) for m, c in sorted(counts.items())}

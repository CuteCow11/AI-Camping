from __future__ import annotations

import math
import re
from typing import Any

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def normalize_abstention(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    norm = value.strip().lower().replace(" ", "_").replace("-", "_")
    return norm in {"cannot_determine", "unanswerable", "unclear", "occluded", "abstain"}


def parse_numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        match = _NUM_RE.search(value.strip())
        if match:
            f = float(match.group(0))
            return f if math.isfinite(f) else None
    return None


def normalize_yes_no(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not isinstance(value, str):
        return None
    norm = value.strip().lower().rstrip(".")
    if norm in {"yes", "y", "true"}:
        return "yes"
    if norm in {"no", "n", "false"}:
        return "no"
    return None


def normalize_letter(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().upper()
    match = re.search(r"\b([A-E])\b", cleaned)
    if match:
        return match.group(1)
    if len(cleaned) == 1 and cleaned in "ABCDE":
        return cleaned
    return None


def normalize_dial_string(value: Any, expected_len: int) -> str | None:
    if isinstance(value, int) and not isinstance(value, bool):
        s = str(value).zfill(expected_len)
        return s if len(s) == expected_len else None
    if not isinstance(value, str):
        return None
    digits = re.sub(r"\D", "", value)
    if len(digits) == expected_len:
        return digits
    return None


def score_prediction(item: dict[str, Any], raw_answer: Any) -> dict[str, Any]:
    """Score a single model answer against reference truth and tolerance."""
    ref = item["answer"]
    if ref == "cannot_determine":
        correct = normalize_abstention(raw_answer)
        return {
            "correct": correct,
            "parsed_answer": "cannot_determine" if correct else raw_answer,
            "abs_error": None,
        }

    if normalize_abstention(raw_answer):
        return {"correct": False, "parsed_answer": "cannot_determine", "abs_error": None}

    ans_type = item["answer_type"]
    if ans_type == "numeric":
        pred_num = parse_numeric(raw_answer)
        if pred_num is None:
            return {"correct": False, "parsed_answer": None, "abs_error": None}
        ref_num = float(ref)
        tol = float(item["tolerance"])
        err = abs(pred_num - ref_num)
        return {"correct": err <= tol + 1e-9, "parsed_answer": pred_num, "abs_error": err}

    if ans_type == "yes_no":
        pred_yn = normalize_yes_no(raw_answer)
        return {"correct": pred_yn == str(ref).lower(), "parsed_answer": pred_yn, "abs_error": None}

    if ans_type == "letter":
        pred_ltr = normalize_letter(raw_answer)
        return {
            "correct": pred_ltr == str(ref).upper(),
            "parsed_answer": pred_ltr,
            "abs_error": None,
        }

    if ans_type == "dial_string":
        ref_str = str(ref)
        pred_str = normalize_dial_string(raw_answer, len(ref_str))
        return {"correct": pred_str == ref_str, "parsed_answer": pred_str, "abs_error": None}

    raise ValueError(f"unknown answer_type: {ans_type}")

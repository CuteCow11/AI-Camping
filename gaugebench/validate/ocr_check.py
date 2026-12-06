from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

LOGGER = logging.getLogger("gaugebench.validate")
_READER: Any = None
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _get_reader() -> Any:
    global _READER
    if _READER is None:
        import easyocr

        _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _READER


def _match_text(expected: str, detected: str) -> bool:
    exp_clean = expected.strip()
    det_clean = detected.strip().replace(",", "").replace("O", "0").replace("o", "0")
    if exp_clean == det_clean:
        return True
    if _NUM_RE.match(exp_clean) and _NUM_RE.match(det_clean):
        return abs(float(exp_clean) - float(det_clean)) < 1e-3
    return False


def check_ocr_legibility(
    item: dict[str, Any],
    samples_dir: Path,
    min_recall: float = 0.60,
) -> tuple[bool, float, str | None]:
    """Run EasyOCR recognition on tick-label crops and require recall >= min_recall."""
    label_boxes = item.get("label_boxes", [])
    if not label_boxes:
        return True, 1.0, None

    outer_boxes = [lb for lb in label_boxes if lb.get("ring") == "outer"]
    target_boxes = outer_boxes if outer_boxes else label_boxes

    # T6 stores label_boxes in the second (t1) frame coordinates; single-image tasks have length 1.
    img_path = samples_dir / item["image_paths"][-1]
    arr = np.array(Image.open(img_path).convert("RGB"))
    h, w, _ = arr.shape
    reader = _get_reader()

    matched = 0
    pad = 6
    for lb in target_boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in lb["bbox"]]
        crop = arr[max(0, y0 - pad) : min(h, y1 + pad), max(0, x0 - pad) : min(w, x1 + pad)]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        # Normalize dark aviation dial faces so EasyOCR sees dark digits on light background.
        if float(np.mean(gray)) < 115.0:
            gray = 255 - gray
        scale_fx = 3.0 if (y1 - y0) < 22 else 2.0
        up = cv2.resize(gray, None, fx=scale_fx, fy=scale_fx, interpolation=cv2.INTER_CUBIC)
        res = reader.recognize(up, allowlist="0123456789.-")
        if res and res[0][2] >= 0.15 and _match_text(lb["text"], res[0][1]):
            matched += 1

    recall = matched / len(target_boxes)
    if recall < min_recall:
        return False, recall, f"ocr recall {recall:.2f} below {min_recall:.2f}"
    return True, recall, None

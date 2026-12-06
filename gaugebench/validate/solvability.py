from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LOGGER = logging.getLogger("gaugebench.validate")


def _check_tip_mask(
    mask_path: Path,
    tip_xy: list[float],
    occluded: bool,
    label_boxes: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    tx, ty = float(tip_xy[0]), float(tip_xy[1])
    if not (12.0 <= tx <= 1012.0 and 12.0 <= ty <= 1012.0):
        return False, "needle tip out of frame"

    mask_arr = np.array(Image.open(mask_path).convert("L"))
    h, w = mask_arr.shape
    r = 14
    x0, x1 = max(0, int(tx) - r), min(w, int(tx) + r + 1)
    y0, y1 = max(0, int(ty) - r), min(h, int(ty) + r + 1)
    tip_pixels = int(np.count_nonzero(mask_arr[y0:y1, x0:x1] > 127))

    if occluded:
        if tip_pixels > 0:
            return False, "occluded control still has visible needle tip"
        return True, None

    total_pixels = int(np.count_nonzero(mask_arr > 127))
    if tip_pixels < 2 or total_pixels < 40:
        return False, "needle occluded"

    for box in label_boxes:
        bx0, by0, bx1, by1 = box["bbox"]
        if bx0 < 0 or by0 < 0 or bx1 > w or by1 > h:
            return False, "label box clipped outside frame"

    return True, None


def check_solvability(item: dict[str, Any], samples_dir: Path) -> tuple[bool, str | None]:
    """Verify needle tip visibility for answerable items or occlusion for controls."""
    image_paths = item.get("image_paths", [])
    mask_paths = item.get("mask_paths", [])
    if not image_paths:
        return False, "missing image_paths"

    for rel in image_paths:
        p = samples_dir / rel
        if not p.exists():
            return False, f"missing image {rel}"
        with Image.open(p) as im:
            if im.size != (1024, 1024):
                return False, f"unexpected image size {im.size}"

    if not mask_paths:
        return False, "missing mask_paths"
    for rel_m in mask_paths:
        if not (samples_dir / rel_m).exists():
            return False, f"missing mask {rel_m}"

    if item["task_type"] in ("T4", "T5"):
        for box in item.get("label_boxes", []):
            bx0, by0, bx1, by1 = box["bbox"]
            if bx0 < 0 or by0 < 0 or bx1 > 1024 or by1 > 1024:
                return False, "label box clipped outside frame"
        return True, None

    occluded = bool(item.get("factors", {}).get("occluded_tip", False))
    if item["task_type"] == "T6":
        ok_t0, reason_t0 = _check_tip_mask(
            samples_dir / mask_paths[0],
            item["needle_tip_xy_t0"],
            False,
            [],
        )
        if not ok_t0:
            return False, f"t0 {reason_t0}"
        return _check_tip_mask(
            samples_dir / mask_paths[1],
            item["needle_tip_xy"],
            occluded,
            item.get("label_boxes", []),
        )

    tip_xy = item.get("needle_tip_xy")
    if not tip_xy or len(tip_xy) != 2:
        return False, "missing needle_tip_xy"

    return _check_tip_mask(
        samples_dir / mask_paths[0],
        tip_xy,
        occluded,
        item.get("label_boxes", []),
    )

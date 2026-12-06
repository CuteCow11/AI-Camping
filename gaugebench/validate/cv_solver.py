from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gaugebench.gen.gauge import GaugeSpec, angle_to_value, minor_tick_step


def _point_to_line_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    denom = math.hypot(dx, dy)
    if denom == 0:
        return math.hypot(px - x1, py - y1)
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / denom


def detect_needle_angle_hough(
    image_path: Path,
    center_xy: tuple[float, float],
    size: int = 1024,
) -> float | None:
    """Detect gauge needle orientation in clockwise degrees from 12 o'clock using Hough lines."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cx, cy = center_xy

    # Mask outside the inner dial annulus so bezel edges and tick rings do not dominate Hough votes.
    yy, xx = np.mgrid[0 : gray.shape[0], 0 : gray.shape[1]]
    dist = np.hypot(xx - cx, yy - cy)
    annulus = ((dist >= size * 0.045) & (dist <= size * 0.34)).astype(np.uint8) * 255

    edges = cv2.Canny(gray, 50, 140)
    edges = cv2.bitwise_and(edges, annulus)
    lines = cv2.HoughLinesP(
        edges, 1, math.pi / 360.0, threshold=40, minLineLength=60, maxLineGap=15
    )
    if lines is None:
        return None

    candidates: list[tuple[float, float]] = []
    for seg in lines.reshape(-1, 4):
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        if _point_to_line_dist(cx, cy, x1, y1, x2, y2) > 22.0:
            continue
        # Direction from dial center toward the segment midpoint selects the forward needle half.
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if math.hypot(mx - cx, my - cy) < size * 0.08:
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        # Clockwise degrees from 12 o'clock: atan2(dx, -dy).
        ang = math.degrees(math.atan2(mx - cx, -(my - cy))) % 360.0
        candidates.append((ang, length))

    if not candidates:
        return None

    # Circular weighted average around the longest candidate to avoid wrap-around cancellation.
    ref_ang = max(candidates, key=lambda c: c[1])[0]
    aligned_sum = 0.0
    weight_sum = 0.0
    for ang, length in candidates:
        diff = ((ang - ref_ang + 180.0) % 360.0) - 180.0
        if abs(diff) <= 15.0:
            aligned_sum += (ref_ang + diff) * length
            weight_sum += length
    return (aligned_sum / weight_sum) % 360.0


def solve_item_cv(
    item: dict[str, Any], samples_dir: Path
) -> tuple[bool, float | None, float | None]:
    """Run CV needle solver on low-difficulty linear gauges and compare with reference answer."""
    params = item["params"]
    if params.get("scale_type") != "linear" or item.get("factors", {}).get("occluded_tip"):
        return False, None, None

    spec = GaugeSpec(**params)
    center = tuple(item["center_xy"])
    ang = detect_needle_angle_hough(samples_dir / item["image_paths"][0], center, size=spec.size)
    if ang is None:
        return False, None, None

    # Unwrap detected 0..360 angle into [start_angle, end_angle] span.
    best_ang = None
    best_dist = 1e9
    for k in (-1, 0, 1, 2):
        cand = ang + 360.0 * k
        if spec.start_angle - 5.0 <= cand <= spec.end_angle + 5.0:
            dist = 0.0
        else:
            dist = min(abs(cand - spec.start_angle), abs(cand - spec.end_angle))
        if dist < best_dist:
            best_dist = dist
            best_ang = cand

    if best_ang is None:
        return False, None, None

    pred_val = angle_to_value(best_ang, spec)
    ref_val = float(spec.needle_value)
    tol = (
        float(item["tolerance"])
        if item["answer_type"] == "numeric"
        else 0.5 * minor_tick_step(spec)
    )
    return abs(pred_val - ref_val) <= tol, pred_val, abs(pred_val - ref_val)

from __future__ import annotations

import math
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from gaugebench.gen.dial_meter import read_dials_by_standard_rule
from gaugebench.validate.ocr_check import _get_reader

_INTERVAL_RE = re.compile(r"after\s+(\d+(?:\.\d+)?)\s+minutes", re.IGNORECASE)
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_SOLVE_LOCK = threading.Lock()


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _rectify_plate_or_ellipse(rgb: np.ndarray, *, allow_quad: bool = True) -> np.ndarray:
    """Rectify perspective tilt and rotation using dial ellipse first, then faceplate quad."""
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 30, 100)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    all_cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best_ell = None
    best_score = -1.0
    for cnt in all_cnts:
        if len(cnt) < 20:
            continue
        area = cv2.contourArea(cnt)
        # Restrict to inner dial-face area [0.14..0.55] so outer bezels (0.61) are not shrunk.
        if not (0.14 * w * h <= area <= 0.55 * w * h):
            continue
        ell = cv2.fitEllipse(cnt)
        (ecx, ecy), (ma, ma2), _ang = ell
        if min(ma, ma2) <= 0:
            continue
        ratio = min(ma, ma2) / max(ma, ma2)
        if ratio < 0.48 or math.hypot(ecx - w / 2.0, ecy - h / 2.0) > 0.24 * w:
            continue
        ell_area = math.pi * (ma / 2.0) * (ma2 / 2.0)
        fill_score = 1.0 - abs(area - ell_area) / max(1.0, ell_area)
        if fill_score > 0.85 and fill_score * area > best_score:
            best_score = fill_score * area
            best_ell = ell

    if best_ell is not None:
        (ecx, ecy), (d1, d2), ang_deg = best_ell
        ratio = min(d1, d2) / max(d1, d2)
        if ratio > 0.95 and math.hypot(ecx - w / 2.0, ecy - h / 2.0) < 35.0:
            return rgb
        rad = math.radians(ang_deg)
        u_vec = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)
        v_vec = np.array([-math.sin(rad), math.cos(rad)], dtype=np.float32)
        rx, ry = d1 / 2.0, d2 / 2.0
        src_pts = np.array(
            [
                [ecx + rx * u_vec[0], ecy + rx * u_vec[1]],
                [ecx + ry * v_vec[0], ecy + ry * v_vec[1]],
                [ecx - rx * u_vec[0], ecy - rx * u_vec[1]],
                [ecx - ry * v_vec[0], ecy - ry * v_vec[1]],
            ],
            dtype=np.float32,
        )
        r_target = 0.39 * w
        cx, cy = w / 2.0, h / 2.0
        dst_pts = np.array(
            [
                [cx + r_target * u_vec[0], cy + r_target * u_vec[1]],
                [cx + r_target * v_vec[0], cy + r_target * v_vec[1]],
                [cx - r_target * u_vec[0], cy - r_target * u_vec[1]],
                [cx - r_target * v_vec[0], cy - r_target * v_vec[1]],
            ],
            dtype=np.float32,
        )
        h_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        return cv2.warpPerspective(rgb, h_mat, (w, h), flags=cv2.INTER_LINEAR)

    if not allow_quad:
        return rgb

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.28 * w * h:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best_area = area
            best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is not None:
        src = _order_quad_points(best_quad)
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        h_mat = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(rgb, h_mat, (w, h), flags=cv2.INTER_LINEAR)
    return rgb


def _find_dial_center_and_radius(rect_rgb: np.ndarray) -> tuple[float, float, float]:
    """Segment the inner dial face from the center outward to avoid outer bezel/nameplate bias."""
    h, w, _ = rect_rgb.shape
    gray = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2GRAY)

    # Sample inner dial face reference intensity in [0.10*w..0.22*w] from image center.
    yy, xx = np.mgrid[0:h, 0:w]
    d0 = np.hypot(xx - w / 2.0, yy - h / 2.0)
    seed_vals = gray[(d0 >= 0.08 * w) & (d0 <= 0.22 * w)]
    face_med = float(np.median(seed_vals)) if seed_vals.size else 240.0

    # Inner dial face matches face_med within +/-35 gray levels, cleanly bounded by the inner bezel.
    face_mask = (np.abs(gray.astype(np.float32) - face_med) < 35.0).astype(np.uint8) * 255
    face_mask[d0 > 0.45 * w] = 0
    face_mask = cv2.morphologyEx(face_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        largest = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if 0.24 * w * h <= area <= 0.54 * w * h:
            (x, y), rad = cv2.minEnclosingCircle(largest)
            if math.hypot(x - w / 2.0, y - h / 2.0) < 0.16 * w and 0.26 * w <= rad <= 0.45 * w:
                return float(x), float(y), float(rad)

    # Dark-face dial fallback (e.g. black aviation dial on dark steel panel).
    if face_med < 110.0:
        ring_mask = ((gray > 95) & (d0 < 0.46 * w)).astype(np.uint8) * 255
        r_cnts, _ = cv2.findContours(ring_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_c: tuple[float, float, float] | None = None
        best_r = 0.0
        for rc in r_cnts:
            area = cv2.contourArea(rc)
            if area < 1500:
                continue
            (x, y), rad = cv2.minEnclosingCircle(rc)
            if (
                0.26 * w <= rad <= 0.45 * w
                and math.hypot(x - w / 2.0, y - h / 2.0) < 0.16 * w
                and rad > best_r
            ):
                best_r = float(rad)
                best_c = (float(x), float(y), float(rad))
        if best_c is not None:
            return best_c

    return w / 2.0, h / 2.0, 0.39 * w


def _align_upright_by_gap(
    rect_rgb: np.ndarray, cx: float, cy: float, r_face: float
) -> tuple[np.ndarray, float]:
    """Find the widest contiguous empty tick gap (bottom 90 deg) and center it at 180 deg."""
    h, w, _ = rect_rgb.shape
    gray = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - cx, yy - cy)
    face_vals = gray[(dist >= 0.42 * r_face) & (dist <= 0.62 * r_face)]
    face_med = float(np.median(face_vals)) if face_vals.size else 240.0

    rs = np.linspace(0.79 * r_face, 0.89 * r_face, 12)
    energies = np.zeros(360, dtype=np.float32)
    for deg in range(360):
        rad = math.radians(deg)
        xs = np.clip(np.round(cx + rs * math.sin(rad)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy - rs * math.cos(rad)).astype(int), 0, h - 1)
        diff = np.abs(gray[ys, xs] - face_med)
        energies[deg] = float(np.percentile(diff, 85))

    smooth = np.convolve(
        np.concatenate([energies, energies, energies]),
        np.ones(75, dtype=np.float32) / 75.0,
        mode="same",
    )[360:720]
    gap_center = 152.0 + float(np.argmin(smooth[152:209]))
    rot_ccw = (gap_center - 180.0 + 180.0) % 360.0 - 180.0
    if abs(rot_ccw) > 25.0 or abs(rot_ccw) < 0.8:
        return rect_rgb, 0.0
    mat = cv2.getRotationMatrix2D((cx, cy), rot_ccw, 1.0)
    upright = cv2.warpAffine(rect_rgb, mat, (w, h), flags=cv2.INTER_LINEAR)
    return upright, rot_ccw


def _detect_needle_and_occlusion(
    upright_rgb: np.ndarray,
    cx: float,
    cy: float,
    r_face: float,
    start_ang: float = 225.0,
    end_ang: float = 495.0,
) -> tuple[float, bool]:
    """Detect needle angle and verify tip visibility against physical cap occlusions."""
    h, w, _ = upright_rgb.shape
    rgb_f = upright_rgb.astype(np.float32)
    gray = cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - cx, yy - cy)
    face_mask = (dist >= 0.40 * r_face) & (dist <= 0.65 * r_face)
    face_rgb = (
        np.median(rgb_f[face_mask], axis=0) if np.any(face_mask) else np.array([240, 240, 240])
    )
    face_gray = float(np.median(gray[face_mask])) if np.any(face_mask) else 240.0

    rs_shaft = np.linspace(0.16 * r_face, 0.72 * r_face, 80)
    thetas = np.arange(start_ang - 6.0, end_ang + 6.0, 0.25)
    best_ang = start_ang
    best_score = -1.0

    for ang in thetas:
        rad = math.radians(ang)
        xs = np.clip(np.round(cx + rs_shaft * math.sin(rad)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy - rs_shaft * math.cos(rad)).astype(int), 0, h - 1)
        diff_rgb = np.linalg.norm(rgb_f[ys, xs] - face_rgb, axis=1)
        frac_fg = float(np.mean(diff_rgb > 32.0))
        mean_diff = float(np.mean(diff_rgb))
        score = frac_fg * 200.0 + mean_diff
        if score > best_score:
            best_score = score
            best_ang = float(ang)

    fine_thetas = np.arange(best_ang - 2.5, best_ang + 2.55, 0.25)
    weights: list[float] = []
    for ang in fine_thetas:
        rad = math.radians(ang)
        xs = np.clip(np.round(cx + rs_shaft * math.sin(rad)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy - rs_shaft * math.cos(rad)).astype(int), 0, h - 1)
        diff_rgb = np.linalg.norm(rgb_f[ys, xs] - face_rgb, axis=1)
        weights.append(float(np.mean(diff_rgb > 32.0)) ** 2)
    w_arr = np.array(weights)
    if w_arr.sum() > 0:
        best_ang = float(np.sum(fine_thetas * w_arr) / np.sum(w_arr))

    # Occlusion cap check:
    # 1) On light faces (face_gray > 95), check dark-gray circular cap at r=0.79*r_face.
    # 2) On all faces, check shaft dropout (r=0.74..0.88) and gold rim at r=65..115px.
    rad = math.radians(best_ang)
    tip_cx = cx + 0.79 * r_face * math.sin(rad)
    tip_cy = cy - 0.79 * r_face * math.cos(rad)
    px0, px1 = max(0, int(tip_cx - 28)), min(w, int(tip_cx + 28))
    py0, py1 = max(0, int(tip_cy - 28)), min(h, int(tip_cy + 28))
    patch_rgb = rgb_f[py0:py1, px0:px1]
    patch_gray = gray[py0:py1, px0:px1]

    dark_cap_hit = False
    if face_gray > 95.0 and patch_gray.size > 0:
        cap_dark_frac = float(np.mean((patch_gray >= 22.0) & (patch_gray <= 85.0)))
        patch_chroma = np.max(patch_rgb, axis=2) - np.min(patch_rgb, axis=2)
        cap_neutral_frac = float(np.mean(patch_chroma < 28.0))
        dark_cap_hit = cap_dark_frac > 0.72 and cap_neutral_frac > 0.72

    # Check shaft continuity out to tip vs dropout inside cap:
    rs_inner = np.linspace(0.26 * r_face, 0.54 * r_face, 30)
    rs_outer = np.linspace(0.73 * r_face, 0.87 * r_face, 20)
    ix = np.clip(np.round(cx + rs_inner * math.sin(rad)).astype(int), 0, w - 1)
    iy = np.clip(np.round(cy - rs_inner * math.cos(rad)).astype(int), 0, h - 1)
    ox = np.clip(np.round(cx + rs_outer * math.sin(rad)).astype(int), 0, w - 1)
    oy = np.clip(np.round(cy - rs_outer * math.cos(rad)).astype(int), 0, h - 1)
    inner_fg = float(np.mean(np.linalg.norm(rgb_f[iy, ix] - face_rgb, axis=1) > 35.0))
    outer_fg = float(np.mean(np.linalg.norm(rgb_f[oy, ox] - face_rgb, axis=1) > 35.0))

    ring_dist = np.hypot(xx - tip_cx, yy - tip_cy)
    rim_mask = (ring_dist >= 65.0) & (ring_dist <= 115.0) & (dist <= 0.96 * r_face)
    rim_rgb = rgb_f[rim_mask]
    # Yellow-olive cap rim (180, 165, 64) has R~G; orange needles (244, 156, 36) have R-G ~ 88.
    yellow_rim_px = int(
        np.count_nonzero(
            (rim_rgb[:, 0] > 110)
            & (rim_rgb[:, 1] > 105)
            & (rim_rgb[:, 2] < 100)
            & (np.abs(rim_rgb[:, 0] - rim_rgb[:, 1]) < 40)
            & ((rim_rgb[:, 0] - rim_rgb[:, 2]) > 45)
        )
    )
    shaft_dropped = inner_fg > 0.55 and outer_fg < 0.30
    occluded = dark_cap_hit or (shaft_dropped and yellow_rim_px >= 60) or (yellow_rim_px >= 95)
    return best_ang, occluded


def _fit_ransac_scale(
    pairs: list[tuple[float, float, float]],
) -> tuple[float, float] | None:
    """Fit positive-slope linear mapping (ang -> val_or_log10) via RANSAC."""
    if len(pairs) < 2:
        return None
    val_span = max(1e-3, max(v for _, v, _ in pairs) - min(v for _, v, _ in pairs))
    inlier_tol = max(0.08, 0.025 * val_span)

    best_inliers: list[tuple[float, float, float]] = []
    best_conf_sum = -1.0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            da = pairs[j][0] - pairs[i][0]
            dv = pairs[j][1] - pairs[i][1]
            if abs(da) < 12.0 or (dv * da) <= 0:
                continue
            m = dv / da
            b = pairs[i][1] - m * pairs[i][0]
            if min(v for _, v, _ in pairs) >= 0 and (m * 360.0 + b) < 0.0:
                continue
            inliers = [p for p in pairs if abs((m * p[0] + b) - p[1]) <= inlier_tol]
            c_sum = sum(p[2] for p in inliers)
            if len(inliers) > len(best_inliers) or (
                len(inliers) == len(best_inliers) and c_sum > best_conf_sum
            ):
                best_inliers = inliers
                best_conf_sum = c_sum

    pts = best_inliers if len(best_inliers) >= 2 else pairs
    xs = np.array([a for a, _, _ in pts], dtype=np.float64)
    ys = np.array([v for _, v, _ in pts], dtype=np.float64)
    if np.ptp(xs) < 1e-3 or np.ptp(ys) < 1e-6:
        return None
    slope, intercept = np.polyfit(xs, ys, 1)
    if slope <= 0:
        return None
    return float(slope), float(intercept)


def _read_scale_by_annulus(
    upright_rgb: np.ndarray,
    cx: float,
    cy: float,
    r_face: float,
    *,
    ring: str = "outer",
    is_log: bool = False,
    outer_fit: tuple[float, float] | None = None,
    enhance: bool = False,
) -> tuple[float, float] | None:
    """Run single-pass masked-annulus EasyOCR and fit linear/log scale."""
    h, w, _ = upright_rgb.shape
    reader = _get_reader()
    gray = cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2GRAY)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - cx, yy - cy)
    face_vals = gray[(dist >= 0.42 * r_face) & (dist <= 0.62 * r_face)]
    face_med = float(np.median(face_vals)) if face_vals.size else 240.0
    if face_med < 115.0:
        gray = 255 - gray

    if ring == "inner":
        r_lo, r_hi = 0.21 * r_face, 0.50 * r_face
        scale = 2.0
        min_conf_hi, min_conf_lo = 0.25, 0.12
    else:
        r_lo, r_hi = 0.45 * r_face, 0.74 * r_face
        scale = 1.5 if enhance else 1.0
        min_conf_hi, min_conf_lo = 0.35, 0.18

    if enhance or outer_fit is not None:
        # Second-pass enhancement for blurry/low-contrast or glared dials using CLAHE.
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    keep = (dist >= r_lo) & (dist <= r_hi)
    masked = np.where(keep, gray, 255).astype(np.uint8)
    pad = int(r_hi + 16.0)
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad))
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad))
    crop = masked[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    res = reader.readtext(
        crop,
        detail=1,
        allowlist="0123456789.-",
        min_size=5,
        text_threshold=0.20 if outer_fit is not None else (0.25 if ring == "inner" else 0.35),
    )

    all_pairs: list[tuple[float, float, float]] = []
    for box, txt, conf in res:
        c = float(conf)
        clean = txt.strip().rstrip("-.")
        if not clean or not _NUM_RE.match(clean):
            continue
        int_part = clean.lstrip("-").split(".")[0]
        if len(int_part) > 1 and int_part.startswith("0"):
            continue
        val = float(clean)
        if is_log and val <= 0:
            continue
        bx = (sum(p[0] for p in box) / 4.0) / scale + x0
        by = (sum(p[1] for p in box) / 4.0) / scale + y0
        ang = math.degrees(math.atan2(bx - cx, -(by - cy))) % 360.0
        if ang < 185.0:
            ang += 360.0
        if not (205.0 <= ang <= 515.0):
            continue
        all_pairs.append((ang, math.log10(val) if is_log else val, c))

    if outer_fit is not None and not is_log:
        m_out, b_out = outer_fit
        if m_out > 1e-6:
            ang_zero = -b_out / m_out
            if 200.0 <= ang_zero <= 265.0:
                all_pairs.append((ang_zero, 0.0, 0.65))

    hi_pairs = [p for p in all_pairs if p[2] >= min_conf_hi]
    fit = _fit_ransac_scale(hi_pairs)
    if fit is not None and len(hi_pairs) >= 2:
        return fit
    lo_pairs = [p for p in all_pairs if p[2] >= min_conf_lo]
    return _fit_ransac_scale(lo_pairs)


def _detect_red_zone(
    upright_rgb: np.ndarray,
    cx: float,
    cy: float,
    r_face: float,
    needle_ang: float,
) -> bool:
    """Detect the red-zone arc span [red_lo, red_hi] and check if needle_ang falls inside."""
    h, w, _ = upright_rgb.shape
    rs_red = np.linspace(0.81 * r_face, 0.89 * r_face, 10)
    red_angles: list[float] = []
    for deg in np.arange(225.0, 496.0, 1.0):
        rad = math.radians(deg)
        xs = np.clip(np.round(cx + rs_red * math.sin(rad)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy - rs_red * math.cos(rad)).astype(int), 0, h - 1)
        pts_rgb = upright_rgb[ys, xs].astype(np.int32)
        red_excess = pts_rgb[:, 0] - np.maximum(pts_rgb[:, 1], pts_rgb[:, 2])
        if np.sum(red_excess > 50) >= 4:
            red_angles.append(float(deg))

    if len(red_angles) < 8:
        return False
    runs: list[list[float]] = []
    for a in red_angles:
        if not runs or (a - runs[-1][-1]) > 6.0:
            runs.append([a])
        else:
            runs[-1].append(a)
    longest = max(runs, key=len)
    if len(longest) < 8:
        return False
    return (longest[0] - 0.8) <= needle_ang <= (longest[-1] + 0.8)


def _solve_single_dial_pixels(
    img_path: Path,
    *,
    ring: str = "outer",
    is_log: bool = False,
) -> tuple[float | str | None, bool]:
    """Read a single dial from raw image pixels only."""
    rgb = np.array(Image.open(img_path).convert("RGB"))
    rect = _rectify_plate_or_ellipse(rgb)
    cx, cy, r_face = _find_dial_center_and_radius(rect)
    upright, _ = _align_upright_by_gap(rect, cx, cy, r_face)
    needle_ang, occluded = _detect_needle_and_occlusion(upright, cx, cy, r_face)
    if occluded:
        return "cannot_determine", False

    in_red = _detect_red_zone(upright, cx, cy, r_face, needle_ang)
    fit = _read_scale_by_annulus(upright, cx, cy, r_face, ring=ring, is_log=is_log)
    if fit is None:
        outer_fit = (
            _read_scale_by_annulus(upright, cx, cy, r_face, ring="outer", is_log=False)
            if ring == "inner"
            else None
        )
        fit = _read_scale_by_annulus(
            upright,
            cx,
            cy,
            r_face,
            ring=ring,
            is_log=is_log,
            outer_fit=outer_fit,
            enhance=True,
        )
    if fit is None:
        return None, in_red

    slope, intercept = fit
    raw_val = slope * needle_ang + intercept
    val = (10.0**raw_val) if is_log else raw_val
    return round(val, 4), in_red


def _solve_t4_panel_pixels(img_path: Path) -> str:
    """Solve a 3-5 gauge panel via badge localization and normalized needle angles."""
    rgb = np.array(Image.open(img_path).convert("RGB"))
    h, w, _ = rgb.shape

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 100)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 0.35 * w * h:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best_area = area
            best_quad = approx.reshape(4, 2).astype(np.float32)
    if best_quad is not None:
        src = _order_quad_points(best_quad)
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        rgb = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (w, h))

    arr = rgb.astype(np.int32)
    yellow = (
        (arr[:, :, 0] > 155)
        & (arr[:, :, 1] > 110)
        & (arr[:, :, 2] < 95)
        & ((arr[:, :, 0] - arr[:, :, 2]) > 75)
    ).astype(np.uint8) * 255
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    y_cnts, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tags: list[tuple[int, int, int, int]] = []
    for c in y_cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        fill = cv2.contourArea(c) / max(1, bw * bh)
        if 25 <= bw <= 95 and 18 <= bh <= 80 and fill >= 0.30:
            tags.append((x, y, bw, bh))

    if len(tags) < 3:
        return "cannot_determine"

    # Align badge row coordinates against panel roll so top row (A,B) precedes (C,D).
    centers = [(tx + bw / 2.0, ty + bh / 2.0) for tx, ty, bw, bh in tags]
    row_slopes: list[float] = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dx = centers[j][0] - centers[i][0]
            dy = centers[j][1] - centers[i][1]
            if dx < 0:
                dx, dy = -dx, -dy
            if dx > 160.0 and abs(dy) < 0.55 * dx:
                row_slopes.append(math.atan2(dy, dx))
    theta = float(np.median(row_slopes)) if row_slopes else 0.0
    c_cos, c_sin = math.cos(-theta), math.sin(-theta)
    paired = []
    for b, (bx, by) in zip(tags, centers, strict=True):
        rx = bx * c_cos - by * c_sin
        ry = bx * c_sin + by * c_cos
        paired.append((ry, rx, b))
    paired.sort(key=lambda t: (round(t[0] / 140.0), t[1]))
    tags = [t[2] for t in paired]

    # Mask all yellow A-E badges on a clean copy so neighbors never pollute sub-dial crops.
    clean_rgb = rgb.copy()
    panel_med = np.median(rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    for tx, ty, bw, bh in tags:
        y_a, y_b = max(0, ty - 4), min(h, ty + bh + 4)
        x_a, x_b = max(0, tx - 4), min(w, tx + bw + 4)
        clean_rgb[y_a:y_b, x_a:x_b] = panel_med

    # Compute max vertical crop span without crossing into the row below.
    if len(tags) <= 4:
        ys_t = [t[1] for t in tags]
        row_gap = max(220, int(max(ys_t) - min(ys_t)))
        base_cell = min(440, max(260, row_gap - 12))
    else:
        base_cell = 310

    best_letter = "A"
    best_frac = -1.0
    for idx, (tx, ty, bw, bh) in enumerate(tags[:5]):
        letter = chr(ord("A") + idx)
        cx_tag = tx + bw // 2
        cell_px = base_cell
        # Shrink cell_px vertically if another badge sits directly below this sub-gauge.
        for o_idx, (ox, oy, obw, _obh) in enumerate(tags[:5]):
            if o_idx == idx:
                continue
            ocx = ox + obw // 2
            if oy > ty + bh and abs(ocx - cx_tag) < cell_px * 0.65:
                cell_px = min(cell_px, max(220, oy - (ty + int(bh * 0.5)) - 6))
        x0 = max(0, min(w - cell_px, cx_tag - cell_px // 2))
        y0 = max(0, min(h - cell_px, ty + int(bh * 0.55)))
        sub = clean_rgb[y0 : y0 + cell_px, x0 : x0 + cell_px]
        sub_1024 = cv2.resize(sub, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        sub_rect = _rectify_plate_or_ellipse(sub_1024, allow_quad=False)
        cx, cy, r_face = _find_dial_center_and_radius(sub_rect)
        upright, _ = _align_upright_by_gap(sub_rect, cx, cy, r_face)
        ang, occ = _detect_needle_and_occlusion(upright, cx, cy, r_face)
        if occ:
            return "cannot_determine"
        frac = (ang - 225.0) / 270.0
        if frac > best_frac:
            best_frac = frac
            best_letter = letter
    return best_letter


def _solve_t5_dial_meter_pixels(img_path: Path, question: str) -> str:
    """Solve a 4- or 5-dial alternating CW/CCW utility meter directly from raw pixels."""
    rgb = np.array(Image.open(img_path).convert("RGB"))
    h, w, _ = rgb.shape

    n_match = re.search(r"(\d+)-dial", question)
    n_dials = int(n_match.group(1)) if n_match else 4

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 0.25 * w * h:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            pts_q = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            qw = 0.5 * (np.linalg.norm(pts_q[1] - pts_q[0]) + np.linalg.norm(pts_q[2] - pts_q[3]))
            qh = 0.5 * (np.linalg.norm(pts_q[3] - pts_q[0]) + np.linalg.norm(pts_q[2] - pts_q[1]))
            if qw >= 1.15 * qh:
                best_area = area
                best_quad = pts_q

    if best_quad is not None:
        top_w = float(np.linalg.norm(best_quad[1] - best_quad[0]))
        bot_w = float(np.linalg.norm(best_quad[2] - best_quad[3]))
        left_h = float(np.linalg.norm(best_quad[3] - best_quad[0]))
        right_h = float(np.linalg.norm(best_quad[2] - best_quad[1]))
        tilt_dy = abs(float(best_quad[1][1] - best_quad[0][1]))
        if abs(top_w - bot_w) > 35.0 or abs(left_h - right_h) > 35.0 or tilt_dy > 20.0:
            dst = np.array([[30, 205], [994, 205], [994, 819], [30, 819]], dtype=np.float32)
            rgb = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(best_quad, dst), (w, h))

    plate_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    plate_edges = cv2.Canny(cv2.GaussianBlur(plate_gray, (3, 3), 0), 40, 120)
    d_cnts, _ = cv2.findContours(plate_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # Store (dcx, dcy, d1, d2, ell_ang)
    dial_ells: list[tuple[float, float, float, float, float]] = []
    for cnt in d_cnts:
        if len(cnt) < 20:
            continue
        area = cv2.contourArea(cnt)
        if not (4500 <= area <= 45000):
            continue
        (dcx, dcy), (d1, d2), eang = cv2.fitEllipse(cnt)
        if min(d1, d2) < 55.0 or max(d1, d2) > 255.0:
            continue
        if min(d1, d2) / max(d1, d2) < 0.52 or not (320 <= dcy <= 720):
            continue
        ell_area = math.pi * (d1 / 2.0) * (d2 / 2.0)
        if abs(area - ell_area) / max(1.0, ell_area) > 0.18:
            continue
        if not any(abs(dcx - ex) < 55 for ex, *_ in dial_ells):
            dial_ells.append((float(dcx), float(dcy), float(d1), float(d2), float(eang)))

    dial_ells.sort(key=lambda t: t[0])
    if 2 <= len(dial_ells) < n_dials:
        xs_d = np.array([d[0] for d in dial_ells])
        ys_d = np.array([d[1] for d in dial_ells])
        d1_m = float(np.median([d[2] for d in dial_ells]))
        d2_m = float(np.median([d[3] for d in dial_ells]))
        ang_m = float(np.median([d[4] for d in dial_ells]))
        diffs = np.diff(xs_d)
        unit_dx = float(np.min(diffs))
        if unit_dx > 60.0:
            slope_y, int_y = np.polyfit(xs_d, ys_d, 1)
            full: list[tuple[float, float, float, float, float]] = [dial_ells[0]]
            for d in dial_ells[1:]:
                gap = d[0] - full[-1][0]
                steps = max(1, int(round(gap / unit_dx)))
                for s in range(1, steps):
                    nx = full[-1][0] + gap * (s / steps)
                    full.append((float(nx), float(slope_y * nx + int_y), d1_m, d2_m, ang_m))
                full.append(d)
            while len(full) < n_dials:
                if full[0][0] - unit_dx > 60.0 and (
                    full[-1][0] + unit_dx > w - 60.0
                    or (full[0][0] - unit_dx) > (w - full[-1][0] - unit_dx)
                ):
                    nx = full[0][0] - unit_dx
                    full.insert(0, (float(nx), float(slope_y * nx + int_y), d1_m, d2_m, ang_m))
                else:
                    nx = full[-1][0] + unit_dx
                    full.append((float(nx), float(slope_y * nx + int_y), d1_m, d2_m, ang_m))
            if len(full) == n_dials:
                dial_ells = full

    if len(dial_ells) != n_dials:
        pad_x = int(w * 0.03)
        inner_w = w - 2 * pad_x - 40
        slot_w = inner_w / n_dials
        dial_d = 2.0 * min(slot_w * 0.43, (int(h * 0.80) - int(h * 0.20)) * 0.31)
        cy_def = h / 2.0 + 18.0
        dial_ells = [
            (pad_x + 20 + slot_w * (i + 0.5), cy_def, dial_d, dial_d, 0.0) for i in range(n_dials)
        ]

    plate_rot = 0.0
    if len(dial_ells) >= 2:
        plate_rot = math.degrees(
            math.atan2(dial_ells[-1][1] - dial_ells[0][1], dial_ells[-1][0] - dial_ells[0][0])
        )
        if abs(plate_rot) > 25.0:
            plate_rot = 0.0

    reader = _get_reader()
    cw_first_score = 0
    ccw_first_score = 0
    pointer_vals: list[float] = []
    rgb_f = rgb.astype(np.float32)

    for idx, (dcx, dcy, d1, d2, eang) in enumerate(dial_ells):
        dr = max(d1, d2) / 2.0
        # De-ellipse skewed dials into a 240x240 true circle patch before reading needle angle.
        if min(d1, d2) / max(1.0, max(d1, d2)) < 0.94:
            rad_e = math.radians(eang)
            u_e = np.array([math.cos(rad_e), math.sin(rad_e)], dtype=np.float32)
            v_e = np.array([-math.sin(rad_e), math.cos(rad_e)], dtype=np.float32)
            rx, ry = d1 / 2.0, d2 / 2.0
            src_d = np.array(
                [
                    [dcx + rx * u_e[0], dcy + rx * u_e[1]],
                    [dcx + ry * v_e[0], dcy + ry * v_e[1]],
                    [dcx - rx * u_e[0], dcy - rx * u_e[1]],
                    [dcx - ry * v_e[0], dcy - ry * v_e[1]],
                ],
                dtype=np.float32,
            )
            r_c = 100.0
            cx_c = cy_c = 120.0
            dst_d = np.array(
                [
                    [cx_c + r_c * u_e[0], cy_c + r_c * u_e[1]],
                    [cx_c + r_c * v_e[0], cy_c + r_c * v_e[1]],
                    [cx_c - r_c * u_e[0], cy_c - r_c * u_e[1]],
                    [cx_c - r_c * v_e[0], cy_c - r_c * v_e[1]],
                ],
                dtype=np.float32,
            )
            dial_patch = cv2.warpPerspective(
                rgb_f, cv2.getPerspectiveTransform(src_d, dst_d), (240, 240), flags=cv2.INTER_LINEAR
            )
            pcx, pcy, pr = cx_c, cy_c, r_c
            patch_u8 = np.clip(dial_patch, 0, 255).astype(np.uint8)
            p_gray = cv2.cvtColor(patch_u8, cv2.COLOR_RGB2GRAY)
            pw = ph = 240
        else:
            dial_patch = rgb_f
            p_gray = plate_gray
            pcx, pcy, pr = dcx, dcy, dr
            pw, ph = w, h

        for sign, expected_cw in ((1.0, True), (-1.0, False)):
            rad = math.radians(sign * 36.0 + plate_rot)
            tx = pcx + 0.63 * pr * math.sin(rad)
            ty = pcy - 0.63 * pr * math.cos(rad)
            crop = p_gray[
                max(0, int(ty - 16)) : min(ph, int(ty + 16)),
                max(0, int(tx - 16)) : min(pw, int(tx + 16)),
            ]
            if crop.size > 0:
                up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                res = reader.recognize(up, allowlist="19")
                if res and float(res[0][2]) >= 0.2:
                    d_txt = res[0][1].strip()
                    dial_is_cw = (d_txt == "1") == expected_cw
                    if (idx % 2 == 0) == dial_is_cw:
                        cw_first_score += 1
                    else:
                        ccw_first_score += 1

        rs = np.linspace(0.20 * pr, 0.76 * pr, 36)
        best_ang = 0.0
        best_red = -1.0
        for deg in np.arange(0.0, 360.0, 0.5):
            rad = math.radians(deg)
            xs = np.clip(np.round(pcx + rs * math.sin(rad)).astype(int), 0, pw - 1)
            ys = np.clip(np.round(pcy - rs * math.cos(rad)).astype(int), 0, ph - 1)
            pts = dial_patch[ys, xs]
            red_score = float(np.mean(pts[:, 0] - np.maximum(pts[:, 1], pts[:, 2])))
            if red_score > best_red:
                best_red = red_score
                best_ang = float(deg)

        tip_r = 0.66 * pr
        tx = int(pcx + tip_r * math.sin(math.radians(best_ang)))
        ty = int(pcy - tip_r * math.cos(math.radians(best_ang)))
        oc_patch = p_gray[max(0, ty - 24) : min(ph, ty + 24), max(0, tx - 24) : min(pw, tx + 24)]
        if oc_patch.size > 0 and np.count_nonzero(oc_patch < 75) > 0.35 * oc_patch.size:
            return "cannot_determine"
        pointer_vals.append((best_ang - plate_rot) % 360.0)

    start_cw = cw_first_score >= ccw_first_score
    resolved_dirs = [("CW" if (i % 2 == 0) == start_cw else "CCW") for i in range(n_dials)]

    pval_digits: list[float] = []
    for ang, d_str in zip(pointer_vals, resolved_dirs, strict=True):
        if d_str == "CW":
            pval_digits.append((ang / 36.0) % 10.0)
        else:
            pval_digits.append(((360.0 - ang) / 36.0) % 10.0)

    return read_dials_by_standard_rule(pval_digits)


def solve_item_from_pixels(
    image_paths: list[Path],
    question: str,
    task_type: str,
) -> dict[str, Any]:
    """Solve any GaugeBench item using only raw image pixels and question text."""
    with _SOLVE_LOCK:
        return _solve_item_impl(image_paths, question, task_type)


def _solve_item_impl(
    image_paths: list[Path],
    question: str,
    task_type: str,
) -> dict[str, Any]:
    if task_type == "T1":
        val, _ = _solve_single_dial_pixels(image_paths[0], ring="outer", is_log=False)
        return {"answer": val if val is not None else "cannot_determine", "confidence": 0.9}

    if task_type == "T2":
        is_log = "logarithmic" in question.lower()
        ring = "inner" if "inner ring" in question.lower() else "outer"
        val, _ = _solve_single_dial_pixels(image_paths[0], ring=ring, is_log=is_log)
        return {"answer": val if val is not None else "cannot_determine", "confidence": 0.85}

    if task_type == "T3":
        val, in_red = _solve_single_dial_pixels(image_paths[0], ring="outer", is_log=False)
        if val == "cannot_determine":
            return {"answer": "cannot_determine", "confidence": 0.9}
        return {"answer": "yes" if in_red else "no", "confidence": 0.9}

    if task_type == "T4":
        return {"answer": _solve_t4_panel_pixels(image_paths[0]), "confidence": 0.9}

    if task_type == "T5":
        return {"answer": _solve_t5_dial_meter_pixels(image_paths[0], question), "confidence": 0.85}

    if task_type == "T6":
        v0, _ = _solve_single_dial_pixels(image_paths[0], ring="outer", is_log=False)
        v1, _ = _solve_single_dial_pixels(image_paths[1], ring="outer", is_log=False)
        if v0 == "cannot_determine" or v1 == "cannot_determine" or v0 is None or v1 is None:
            return {"answer": "cannot_determine", "confidence": 0.85}
        m = _INTERVAL_RE.search(question)
        dt = float(m.group(1)) if m else 1.0
        return {"answer": round((float(v1) - float(v0)) / dt, 4), "confidence": 0.85}

    raise ValueError(f"unsupported task_type: {task_type}")

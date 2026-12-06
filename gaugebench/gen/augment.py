from __future__ import annotations

import io
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from gaugebench.gen.gauge import LabelBox


@dataclass(frozen=True)
class AugmentationParams:
    perspective_deg: float
    rotation_deg: float
    blur_radius: float
    motion_blur_len: int
    glare_alpha: float
    brightness: float
    noise_std: float
    jpeg_quality: int
    bg_clutter: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AugmentedResult:
    image: Image.Image
    needle_mask: Image.Image
    label_boxes: list[LabelBox]
    needle_tip_xy: tuple[float, float]
    center_xy: tuple[float, float]
    homography: list[list[float]]


def sample_augmentation_params(difficulty: int, rng: random.Random) -> AugmentationParams:
    """Sample augmentation intensities scaled monotonically by difficulty 1..5."""
    if difficulty == 1:
        return AugmentationParams(
            perspective_deg=0.0,
            rotation_deg=0.0,
            blur_radius=0.0,
            motion_blur_len=0,
            glare_alpha=0.0,
            brightness=1.0,
            noise_std=0.0,
            jpeg_quality=100,
            bg_clutter=0.0,
        )
    if difficulty == 2:
        return AugmentationParams(
            perspective_deg=rng.uniform(3.0, 10.0),
            rotation_deg=rng.uniform(-5.0, 5.0),
            blur_radius=rng.uniform(0.0, 0.5),
            motion_blur_len=0,
            glare_alpha=rng.uniform(0.0, 0.08),
            brightness=rng.uniform(0.88, 1.08),
            noise_std=rng.uniform(0.0, 3.0),
            jpeg_quality=rng.randint(85, 95),
            bg_clutter=rng.uniform(0.0, 0.25),
        )
    if difficulty == 3:
        return AugmentationParams(
            perspective_deg=rng.uniform(10.0, 20.0),
            rotation_deg=rng.uniform(-10.0, 10.0),
            blur_radius=rng.uniform(0.4, 1.1),
            motion_blur_len=rng.choice([0, 5]),
            glare_alpha=rng.uniform(0.08, 0.22),
            brightness=rng.uniform(0.75, 1.12),
            noise_std=rng.uniform(3.0, 7.0),
            jpeg_quality=rng.randint(70, 85),
            bg_clutter=rng.uniform(0.2, 0.5),
        )
    if difficulty == 4:
        use_motion = rng.random() < 0.4
        return AugmentationParams(
            perspective_deg=rng.uniform(20.0, 33.0),
            rotation_deg=rng.uniform(-15.0, 15.0),
            blur_radius=0.0 if use_motion else rng.uniform(0.6, 1.1),
            motion_blur_len=rng.choice([5, 7]) if use_motion else 0,
            glare_alpha=rng.uniform(0.16, 0.30),
            brightness=rng.uniform(0.70, 1.12),
            noise_std=rng.uniform(5.0, 9.0),
            jpeg_quality=rng.randint(58, 76),
            bg_clutter=rng.uniform(0.4, 0.75),
        )
    use_motion = rng.random() < 0.5
    return AugmentationParams(
        perspective_deg=rng.uniform(32.0, 45.0),
        rotation_deg=rng.uniform(-18.0, 18.0),
        blur_radius=0.0 if use_motion else rng.uniform(0.9, 1.5),
        motion_blur_len=rng.choice([5, 7]) if use_motion else 0,
        glare_alpha=rng.uniform(0.24, 0.40),
        brightness=rng.uniform(0.65, 1.10),
        noise_std=rng.uniform(6.0, 11.0),
        jpeg_quality=rng.randint(50, 70),
        bg_clutter=rng.uniform(0.6, 1.0),
    )


def _build_homography(
    width: int,
    height: int,
    perspective_deg: float,
    rotation_deg: float,
    tilt_azimuth_deg: float,
) -> np.ndarray:
    cx, cy = width / 2.0, height / 2.0
    rot_rad = math.radians(rotation_deg)
    az_rad = math.radians(tilt_azimuth_deg)
    tilt_rad = math.radians(perspective_deg)

    # Rotate 2D corners, apply 3D plane tilt along tilt_azimuth, then project back to 2D.
    corners = np.array(
        [[-cx, -cy], [cx, -cy], [cx, cy], [-cx, cy]],
        dtype=np.float64,
    )
    cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)
    rot_2d = np.array([[cos_r, -sin_r], [sin_r, cos_r]], dtype=np.float64)
    pts_rot = corners @ rot_2d.T

    cos_a, sin_a = math.cos(az_rad), math.sin(az_rad)
    focal = 2.4 * max(width, height)
    shrink = 1.0 - 0.16 * (perspective_deg / 45.0)
    dst = np.zeros((4, 2), dtype=np.float32)
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)

    for i, (px, py) in enumerate(pts_rot):
        u = px * cos_a + py * sin_a
        v = -px * sin_a + py * cos_a
        u_3d = u * math.cos(tilt_rad)
        z_3d = u * math.sin(tilt_rad)
        rx = u_3d * cos_a - v * sin_a
        ry = u_3d * sin_a + v * cos_a
        scale = (focal / (focal + z_3d)) * shrink
        dst[i, 0] = cx + rx * scale
        dst[i, 1] = cy + ry * scale

    return cv2.getPerspectiveTransform(src, dst)


def _transform_points(
    points: list[tuple[float, float]], h_mat: np.ndarray
) -> list[tuple[float, float]]:
    arr = np.array(points, dtype=np.float64).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(arr, h_mat).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in warped]


def _transform_label_boxes(boxes: list[LabelBox], h_mat: np.ndarray) -> list[LabelBox]:
    if not boxes:
        return []
    corners: list[tuple[float, float]] = []
    for box in boxes:
        x0, y0, x1, y1 = box.bbox
        corners.extend([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    warped = _transform_points(corners, h_mat)
    out: list[LabelBox] = []
    for idx, box in enumerate(boxes):
        pts = warped[idx * 4 : (idx + 1) * 4]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append(
            LabelBox(
                text=box.text,
                value=box.value,
                bbox=[min(xs), min(ys), max(xs), max(ys)],
                ring=box.ring,
            )
        )
    return out


def _make_clutter_background(
    width: int, height: int, clutter: float, rng: random.Random
) -> np.ndarray:
    base = rng.randint(56, 124)
    bg = np.full((height, width, 3), base, dtype=np.uint8)
    if clutter <= 0:
        return bg
    n_bands = int(3 + clutter * 8)
    for _ in range(n_bands):
        x0 = rng.randint(0, width - 1)
        y0 = rng.randint(0, height - 1)
        x1 = rng.randint(0, width - 1)
        y1 = rng.randint(0, height - 1)
        shade = rng.randint(36, 148)
        color = (
            shade + rng.randint(-10, 10),
            shade + rng.randint(-8, 8),
            shade + rng.randint(-10, 10),
        )
        cv2.line(bg, (x0, y0), (x1, y1), color, thickness=rng.randint(3, 14))
    return bg


def _apply_motion_blur(arr: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    if length <= 1:
        return arr
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    return cv2.filter2D(arr, -1, kernel)


def _apply_glare(arr: np.ndarray, alpha: float, rng: random.Random) -> np.ndarray:
    if alpha <= 0:
        return arr
    h, w, _ = arr.shape
    cx = rng.uniform(0.22 * w, 0.78 * w)
    cy = rng.uniform(0.22 * h, 0.78 * h)
    angle = math.radians(rng.uniform(0.0, 180.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    u = dx * math.cos(angle) + dy * math.sin(angle)
    v = -dx * math.sin(angle) + dy * math.cos(angle)
    streak = np.exp(-0.5 * ((u / (w * 0.42)) ** 2 + (v / (h * 0.085)) ** 2))
    glare = np.clip(streak * alpha * 255.0, 0, 255)[..., None]
    out = np.clip(arr.astype(np.float32) + glare, 0, 255)
    return out.astype(np.uint8)


def apply_augmentations(
    image: Image.Image,
    needle_mask: Image.Image,
    label_boxes: list[LabelBox],
    needle_tip_xy: tuple[float, float],
    center_xy: tuple[float, float],
    aug: AugmentationParams,
    rng: random.Random,
) -> AugmentedResult:
    """Apply geometric transforms identically to image, mask, and boxes, then degrade image."""
    w, h = image.size
    h_mat = _build_homography(
        w,
        h,
        perspective_deg=aug.perspective_deg,
        rotation_deg=aug.rotation_deg,
        tilt_azimuth_deg=rng.uniform(0.0, 360.0),
    )

    img_arr = np.array(image)
    mask_arr = np.array(needle_mask)
    bg_arr = _make_clutter_background(w, h, aug.bg_clutter, rng)

    # Composite warped gauge onto cluttered industrial background via a warped alpha canvas.
    ones = np.full((h, w), 255, dtype=np.uint8)
    warped_img = cv2.warpPerspective(img_arr, h_mat, (w, h), flags=cv2.INTER_LINEAR)
    warped_alpha = cv2.warpPerspective(ones, h_mat, (w, h), flags=cv2.INTER_NEAREST)
    fg_mask = warped_alpha > 0
    composited = bg_arr.copy()
    composited[fg_mask] = warped_img[fg_mask]

    warped_mask = cv2.warpPerspective(mask_arr, h_mat, (w, h), flags=cv2.INTER_NEAREST)
    warped_boxes = _transform_label_boxes(label_boxes, h_mat)
    warped_tip, warped_center = _transform_points([needle_tip_xy, center_xy], h_mat)

    if aug.motion_blur_len > 1:
        composited = _apply_motion_blur(composited, aug.motion_blur_len, rng.uniform(0.0, 180.0))

    pil_img = Image.fromarray(composited)
    if aug.blur_radius > 0.05:
        pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=aug.blur_radius))

    if abs(aug.brightness - 1.0) > 1e-3:
        pil_img = ImageEnhance.Brightness(pil_img).enhance(aug.brightness)

    arr = _apply_glare(np.array(pil_img), aug.glare_alpha, rng)
    if aug.noise_std > 0:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.normal(0.0, aug.noise_std, size=arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out_img = Image.fromarray(arr)
    if aug.jpeg_quality < 98:
        buf = io.BytesIO()
        out_img.save(buf, format="JPEG", quality=aug.jpeg_quality)
        buf.seek(0)
        out_img = Image.open(buf).convert("RGB")

    return AugmentedResult(
        image=out_img,
        needle_mask=Image.fromarray(warped_mask, mode="L"),
        label_boxes=warped_boxes,
        needle_tip_xy=warped_tip,
        center_xy=warped_center,
        homography=h_mat.tolist(),
    )

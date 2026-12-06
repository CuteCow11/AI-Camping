from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"


@dataclass(frozen=True)
class GaugeSpec:
    min_val: float
    max_val: float
    unit: str
    start_angle: float = 225.0
    end_angle: float = 495.0
    major_step: float = 10.0
    minor_divisions: int = 5
    scale_type: str = "linear"
    inner_unit: str | None = None
    inner_conversion: float = 1.0
    inner_major_step: float | None = None
    red_zone: tuple[float, float] | None = None
    needle_value: float = 0.0
    style: str = "industrial"
    font_size: int = 34
    clutter: float = 0.0
    size: int = 1024
    occluded_tip: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LabelBox:
    text: str
    value: float
    bbox: list[float]
    ring: str = "outer"


@dataclass
class RenderedGauge:
    image: Image.Image
    needle_mask: Image.Image
    label_boxes: list[LabelBox]
    needle_tip_xy: tuple[float, float]
    center_xy: tuple[float, float]
    needle_angle_deg: float


def minor_tick_step(spec: GaugeSpec) -> float:
    return spec.major_step / spec.minor_divisions


def value_to_angle(value: float, spec: GaugeSpec) -> float:
    """Map a reading value to clockwise degrees from 12 o'clock."""
    span = spec.end_angle - spec.start_angle
    if spec.scale_type == "log":
        lo = math.log10(spec.min_val)
        hi = math.log10(spec.max_val)
        frac = (math.log10(value) - lo) / (hi - lo)
    else:
        frac = (value - spec.min_val) / (spec.max_val - spec.min_val)
    return spec.start_angle + frac * span


def angle_to_value(angle_deg: float, spec: GaugeSpec) -> float:
    """Invert value_to_angle analytically for linear, dual_ring, and log scales."""
    span = spec.end_angle - spec.start_angle
    frac = (angle_deg - spec.start_angle) / span
    if spec.scale_type == "log":
        lo = math.log10(spec.min_val)
        hi = math.log10(spec.max_val)
        return 10.0 ** (lo + frac * (hi - lo))
    return spec.min_val + frac * (spec.max_val - spec.min_val)


def _polar_xy(cx: float, cy: float, radius: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return cx + radius * math.sin(rad), cy - radius * math.cos(rad)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REGULAR
    return ImageFont.truetype(str(path), size=size)


def _format_tick(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    if abs(value) >= 10:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _style_palette(style: str) -> dict[str, tuple[int, int, int]]:
    palettes = {
        "industrial": {
            "bg": (212, 216, 220),
            "bezel": (64, 70, 78),
            "bezel_inner": (122, 128, 136),
            "face": (248, 247, 242),
            "tick": (26, 28, 32),
            "text": (20, 22, 26),
            "needle": (196, 36, 32),
            "hub": (42, 46, 52),
            "inner": (28, 86, 152),
            "red": (216, 48, 42),
        },
        "utility": {
            "bg": (202, 206, 200),
            "bezel": (54, 62, 58),
            "bezel_inner": (108, 118, 112),
            "face": (244, 241, 228),
            "tick": (24, 28, 24),
            "text": (22, 26, 22),
            "needle": (28, 30, 34),
            "hub": (88, 92, 88),
            "inner": (160, 72, 28),
            "red": (204, 52, 44),
        },
        "aviation": {
            "bg": (46, 50, 56),
            "bezel": (30, 33, 38),
            "bezel_inner": (84, 88, 96),
            "face": (24, 28, 34),
            "tick": (238, 240, 242),
            "text": (242, 244, 246),
            "needle": (244, 156, 36),
            "hub": (110, 116, 124),
            "inner": (102, 198, 236),
            "red": (224, 64, 54),
        },
        "medical": {
            "bg": (224, 232, 238),
            "bezel": (96, 110, 124),
            "bezel_inner": (164, 178, 190),
            "face": (253, 254, 255),
            "tick": (32, 44, 58),
            "text": (24, 36, 48),
            "needle": (18, 108, 186),
            "hub": (54, 68, 82),
            "inner": (176, 60, 72),
            "red": (220, 56, 66),
        },
    }
    return palettes[style]


def _draw_arc_band(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r_outer: float,
    r_inner: float,
    a_start: float,
    a_end: float,
    color: tuple[int, int, int],
) -> None:
    steps = max(24, int(abs(a_end - a_start) / 2))
    outer_pts = [
        _polar_xy(cx, cy, r_outer, a_start + (a_end - a_start) * i / steps)
        for i in range(steps + 1)
    ]
    inner_pts = [
        _polar_xy(cx, cy, r_inner, a_end - (a_end - a_start) * i / steps) for i in range(steps + 1)
    ]
    draw.polygon(outer_pts + inner_pts, fill=color)


def _iter_linear_ticks(
    min_val: float, max_val: float, major_step: float, minor_divisions: int
) -> tuple[list[float], list[float]]:
    majors: list[float] = []
    minors: list[float] = []
    n_major = int(round((max_val - min_val) / major_step))
    for i in range(n_major + 1):
        v_maj = min_val + i * major_step
        if v_maj <= max_val + 1e-6:
            majors.append(v_maj)
        if i < n_major:
            for m in range(1, minor_divisions):
                v_min = v_maj + m * (major_step / minor_divisions)
                if v_min < max_val - 1e-6:
                    minors.append(v_min)
    return majors, minors


def _iter_log_ticks(min_val: float, max_val: float) -> tuple[list[float], list[float]]:
    majors: list[float] = []
    minors: list[float] = []
    exp_min = int(round(math.log10(min_val)))
    exp_max = int(round(math.log10(max_val)))
    for e in range(exp_min, exp_max + 1):
        base = 10.0**e
        if base <= max_val * 1.0001:
            majors.append(base)
        if e < exp_max:
            for mult in range(2, 10):
                val = mult * base
                if val < max_val:
                    minors.append(val)
    return majors, minors


def render_gauge(spec: GaugeSpec, rng: random.Random | None = None) -> RenderedGauge:
    """Render an analog gauge at 2x supersampling and downscale to spec.size."""
    local_rng = rng or random.Random(0)
    scale = 2
    canvas_px = spec.size * scale
    cx = canvas_px / 2.0
    cy = canvas_px / 2.0
    palette = _style_palette(spec.style)

    img = Image.new("RGB", (canvas_px, canvas_px), palette["bg"])
    draw = ImageDraw.Draw(img)
    mask = Image.new("L", (canvas_px, canvas_px), 0)
    mask_draw = ImageDraw.Draw(mask)

    r_bezel = canvas_px * 0.44
    r_bezel_in = canvas_px * 0.405
    r_face = canvas_px * 0.39
    r_tick_outer = canvas_px * 0.355
    r_major_in = canvas_px * 0.305
    r_minor_in = canvas_px * 0.330
    r_label = canvas_px * 0.245

    if spec.clutter > 0:
        screw_r = canvas_px * 0.018
        for sx, sy in [
            (canvas_px * 0.08, canvas_px * 0.08),
            (canvas_px * 0.92, canvas_px * 0.08),
            (canvas_px * 0.08, canvas_px * 0.92),
            (canvas_px * 0.92, canvas_px * 0.92),
        ]:
            draw.ellipse(
                [sx - screw_r, sy - screw_r, sx + screw_r, sy + screw_r], fill=(115, 120, 128)
            )
            draw.line([sx - screw_r * 0.7, sy, sx + screw_r * 0.7, sy], fill=(55, 60, 66), width=4)
        plate_font = _load_font(26, bold=True)
        serial = f"SN-{local_rng.randint(1000, 9999)}"
        draw.rectangle(
            [canvas_px * 0.36, canvas_px * 0.90, canvas_px * 0.64, canvas_px * 0.96],
            fill=(52, 58, 66),
            outline=(150, 155, 162),
            width=3,
        )
        draw.text(
            (canvas_px * 0.50, canvas_px * 0.93),
            serial,
            fill=(232, 236, 240),
            font=plate_font,
            anchor="mm",
        )

    draw.ellipse([cx - r_bezel, cy - r_bezel, cx + r_bezel, cy + r_bezel], fill=palette["bezel"])
    draw.ellipse(
        [cx - r_bezel_in, cy - r_bezel_in, cx + r_bezel_in, cy + r_bezel_in],
        fill=palette["bezel_inner"],
    )
    draw.ellipse([cx - r_face, cy - r_face, cx + r_face, cy + r_face], fill=palette["face"])

    if spec.red_zone is not None:
        rz_lo, rz_hi = spec.red_zone
        _draw_arc_band(
            draw,
            cx,
            cy,
            r_tick_outer,
            r_major_in,
            value_to_angle(rz_lo, spec),
            value_to_angle(rz_hi, spec),
            palette["red"],
        )

    if spec.scale_type == "log":
        majors, minors = _iter_log_ticks(spec.min_val, spec.max_val)
    else:
        majors, minors = _iter_linear_ticks(
            spec.min_val, spec.max_val, spec.major_step, spec.minor_divisions
        )

    for v in minors:
        ang = value_to_angle(v, spec)
        p0 = _polar_xy(cx, cy, r_minor_in, ang)
        p1 = _polar_xy(cx, cy, r_tick_outer, ang)
        draw.line([p0, p1], fill=palette["tick"], width=4)

    font_tick = _load_font(spec.font_size * scale, bold=True)
    font_tick_long = _load_font(max(18, int(spec.font_size * 0.72)) * scale, bold=True)
    label_boxes: list[LabelBox] = []
    for v in majors:
        ang = value_to_angle(v, spec)
        p0 = _polar_xy(cx, cy, r_major_in, ang)
        p1 = _polar_xy(cx, cy, r_tick_outer, ang)
        draw.line([p0, p1], fill=palette["tick"], width=7)

        lx, ly = _polar_xy(cx, cy, r_label, ang)
        txt = _format_tick(v)
        use_font = font_tick_long if len(txt) >= 4 else font_tick
        bx0, by0, bx1, by1 = draw.textbbox((lx, ly), txt, font=use_font, anchor="mm")
        draw.text((lx, ly), txt, fill=palette["text"], font=use_font, anchor="mm")
        label_boxes.append(
            LabelBox(
                text=txt,
                value=float(v),
                bbox=[bx0 / scale, by0 / scale, bx1 / scale, by1 / scale],
                ring="outer",
            )
        )

    if spec.scale_type == "dual_ring" and spec.inner_unit:
        r_in_ring = canvas_px * 0.185
        r_in_tick = canvas_px * 0.165
        r_in_label = canvas_px * 0.130
        inner_min = spec.min_val * spec.inner_conversion
        inner_max = spec.max_val * spec.inner_conversion
        in_step = spec.inner_major_step or ((inner_max - inner_min) / 5.0)
        draw.arc(
            [cx - r_in_ring, cy - r_in_ring, cx + r_in_ring, cy + r_in_ring],
            start=spec.start_angle - 90,
            end=spec.end_angle - 90,
            fill=palette["inner"],
            width=4,
        )
        font_inner = _load_font(max(20, int(spec.font_size * 0.65)) * scale, bold=True)
        in_majors, _ = _iter_linear_ticks(inner_min, inner_max, in_step, 2)
        for iv in in_majors:
            outer_equiv = iv / spec.inner_conversion
            ang = value_to_angle(outer_equiv, spec)
            p0 = _polar_xy(cx, cy, r_in_tick, ang)
            p1 = _polar_xy(cx, cy, r_in_ring, ang)
            draw.line([p0, p1], fill=palette["inner"], width=5)
            lx, ly = _polar_xy(cx, cy, r_in_label, ang)
            txt = _format_tick(iv)
            bx0, by0, bx1, by1 = draw.textbbox((lx, ly), txt, font=font_inner, anchor="mm")
            draw.text((lx, ly), txt, fill=palette["inner"], font=font_inner, anchor="mm")
            label_boxes.append(
                LabelBox(
                    text=txt,
                    value=float(iv),
                    bbox=[bx0 / scale, by0 / scale, bx1 / scale, by1 / scale],
                    ring="inner",
                )
            )

    unit_y = cy + canvas_px * (0.215 if spec.scale_type == "dual_ring" else 0.14)
    font_unit = _load_font(max(22, int(spec.font_size * 0.78)) * scale, bold=True)
    draw.text(
        (cx, unit_y),
        spec.unit,
        fill=palette["text"],
        font=font_unit,
        anchor="mm",
    )
    if spec.scale_type == "dual_ring" and spec.inner_unit:
        font_sub = _load_font(max(18, int(spec.font_size * 0.58)) * scale, bold=True)
        draw.text(
            (cx, cy + canvas_px * 0.275),
            f"({spec.inner_unit})",
            fill=palette["inner"],
            font=font_sub,
            anchor="mm",
        )

    if spec.clutter > 0.3:
        font_warn = _load_font(18 * scale, bold=False)
        draw.text(
            (cx, cy - canvas_px * 0.085),
            "CALIBRATED 20C",
            fill=palette["bezel_inner"],
            font=font_warn,
            anchor="mm",
        )

    needle_ang = value_to_angle(spec.needle_value, spec)
    r_tip = canvas_px * 0.345
    r_tail = canvas_px * 0.075
    half_base = canvas_px * 0.014
    half_tip = canvas_px * 0.003

    tip_pt = _polar_xy(cx, cy, r_tip, needle_ang)
    tail_pt = _polar_xy(cx, cy, r_tail, needle_ang + 180.0)
    left_base = _polar_xy(cx, cy, half_base, needle_ang - 90.0)
    right_base = _polar_xy(cx, cy, half_base, needle_ang + 90.0)
    left_tip = _polar_xy(tip_pt[0], tip_pt[1], half_tip, needle_ang - 90.0)
    right_tip = _polar_xy(tip_pt[0], tip_pt[1], half_tip, needle_ang + 90.0)
    needle_poly = [tail_pt, left_base, left_tip, right_tip, right_base]

    draw.polygon(needle_poly, fill=palette["needle"])
    mask_draw.polygon(needle_poly, fill=255)

    hub_r = canvas_px * 0.030
    draw.ellipse([cx - hub_r, cy - hub_r, cx + hub_r, cy + hub_r], fill=palette["hub"])

    if spec.occluded_tip:
        occ_r = canvas_px * 0.095
        ox, oy = _polar_xy(cx, cy, r_tip * 0.90, needle_ang)
        draw.ellipse(
            [ox - occ_r, oy - occ_r, ox + occ_r, oy + occ_r],
            fill=(44, 48, 54),
            outline=(180, 165, 64),
            width=8,
        )
        # Zero out occluded tip pixels in the mask so solvability checks see the obstruction.
        mask_draw.ellipse([ox - occ_r, oy - occ_r, ox + occ_r, oy + occ_r], fill=0)

    out_img = img.resize((spec.size, spec.size), Image.Resampling.LANCZOS)
    out_mask = mask.resize((spec.size, spec.size), Image.Resampling.NEAREST)
    return RenderedGauge(
        image=out_img,
        needle_mask=out_mask,
        label_boxes=label_boxes,
        needle_tip_xy=(tip_pt[0] / scale, tip_pt[1] / scale),
        center_xy=(cx / scale, cy / scale),
        needle_angle_deg=needle_ang,
    )

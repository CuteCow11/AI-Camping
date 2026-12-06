from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from gaugebench.gen.gauge import FONT_BOLD, FONT_REGULAR, LabelBox


@dataclass(frozen=True)
class DialMeterSpec:
    n_dials: int
    directions: list[str]
    true_value: float
    digits: list[int]
    unit: str = "kWh"
    style: str = "utility"
    size: int = 1024
    occluded_dial_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RenderedDialMeter:
    image: Image.Image
    needle_mask: Image.Image
    label_boxes: list[LabelBox]
    dial_tips_xy: list[tuple[float, float]]
    dial_centers_xy: list[tuple[float, float]]


def dial_reading_from_total(total_value: float, n_dials: int) -> str:
    """Compute the exact n_dials reading string from continuous meter accumulation."""
    integer_part = int(math.floor(total_value + 1e-9)) % (10**n_dials)
    return str(integer_part).zfill(n_dials)


def read_dials_by_standard_rule(pointer_values: list[float]) -> str:
    """Apply the utility meter right-to-left dependency rule from dial pointer positions.

    Each dial pointer in [0, 10) sits between floor(p) and (floor(p)+1)%10. When a
    pointer sits near an integer mark, the dial immediately to its right resolves the
    carry: if the right dial has not passed 0 (its resolved digit is 8 or 9), round down.
    """
    n = len(pointer_values)
    digits = [0] * n
    for i in range(n - 1, -1, -1):
        p = pointer_values[i] % 10.0
        base = int(math.floor(p + 1e-9)) % 10
        frac = p - math.floor(p)
        if i == n - 1:
            digits[i] = base
        else:
            right_digit = digits[i + 1]
            if frac > 0.98 and right_digit <= 1:
                digits[i] = (base + 1) % 10
            elif frac < 0.02 and right_digit >= 8:
                digits[i] = (base - 1) % 10
            else:
                digits[i] = base
    return "".join(str(d) for d in digits)


def dial_value_to_angle(pointer_val: float, direction: str) -> float:
    """Map a 0..10 dial value to clockwise degrees from 12 o'clock."""
    frac = (pointer_val % 10.0) / 10.0
    if direction == "CW":
        return frac * 360.0
    return (-frac * 360.0) % 360.0


def _polar_xy(cx: float, cy: float, radius: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return cx + radius * math.sin(rad), cy - radius * math.cos(rad)


def sample_dial_meter_spec(
    rng: random.Random,
    difficulty: int,
    *,
    occluded: bool = False,
) -> DialMeterSpec:
    n_dials = 4 if difficulty <= 2 else rng.choice([4, 5])
    start_cw = rng.choice([True, False])
    directions = [("CW" if (i % 2 == 0) == start_cw else "CCW") for i in range(n_dials)]

    # Sample ~55% boundary-coupling cases where at least one inner dial ends in 8 or 9
    # so the right-dial carry dependency is non-trivial.
    max_int = 10**n_dials - 1
    if rng.random() < 0.55:
        digits = [rng.randint(0, 9) for _ in range(n_dials)]
        pos = rng.randint(1, n_dials - 1)
        digits[pos] = rng.choice([0, 9])
        if digits[pos] == 9:
            digits[pos - 1] = rng.randint(0, 8)
        int_val = int("".join(str(d) for d in digits))
    else:
        int_val = rng.randint(100, max_int - 1)

    frac = rng.uniform(0.18, 0.82)
    true_value = float(int_val) + frac
    reading = dial_reading_from_total(true_value, n_dials)
    digit_list = [int(ch) for ch in reading]
    occ_idx = rng.randint(0, n_dials - 1) if occluded else None

    return DialMeterSpec(
        n_dials=n_dials,
        directions=directions,
        true_value=true_value,
        digits=digit_list,
        unit=rng.choice(["kWh", "CCF", "gal"]),
        style=rng.choice(["utility", "industrial"]),
        size=1024,
        occluded_dial_idx=occ_idx,
    )


def render_dial_meter(spec: DialMeterSpec, rng: random.Random | None = None) -> RenderedDialMeter:
    """Render a 4- or 5-dial alternating CW/CCW utility meter at 1024x1024."""
    _ = rng
    scale = 2
    canvas_px = spec.size * scale
    bg_color = (206, 210, 204) if spec.style == "utility" else (196, 202, 208)
    plate_color = (242, 240, 232)
    bezel_color = (52, 58, 56)

    img = Image.new("RGB", (canvas_px, canvas_px), bg_color)
    draw = ImageDraw.Draw(img)
    mask = Image.new("L", (canvas_px, canvas_px), 0)
    mask_draw = ImageDraw.Draw(mask)

    pad_x = int(canvas_px * 0.03)
    plate_y0 = int(canvas_px * 0.20)
    plate_y1 = int(canvas_px * 0.80)
    draw.rounded_rectangle(
        [pad_x, plate_y0, canvas_px - pad_x, plate_y1],
        radius=48,
        fill=plate_color,
        outline=bezel_color,
        width=14,
    )

    font_header = ImageFont.truetype(str(FONT_BOLD), size=24 * scale)
    font_sub = ImageFont.truetype(str(FONT_REGULAR), size=16 * scale)
    draw.text(
        (canvas_px / 2.0, plate_y0 + 36 * scale),
        f"UTILITY METER ({spec.unit}) - READ LEFT TO RIGHT",
        fill=(32, 36, 40),
        font=font_header,
        anchor="mm",
    )

    inner_w = canvas_px - 2 * pad_x - 80
    slot_w = inner_w / spec.n_dials
    dial_r = min(slot_w * 0.43, (plate_y1 - plate_y0) * 0.31)
    cy = (plate_y0 + plate_y1) / 2.0 + 18 * scale

    font_digit = ImageFont.truetype(str(FONT_BOLD), size=int(max(16, dial_r * 0.145)))
    label_boxes: list[LabelBox] = []
    tips_xy: list[tuple[float, float]] = []
    centers_xy: list[tuple[float, float]] = []

    for i in range(spec.n_dials):
        cx = pad_x + 40 + slot_w * (i + 0.5)
        direction = spec.directions[i]
        place = 10 ** (spec.n_dials - 1 - i)
        pointer_val = (spec.true_value / place) % 10.0

        draw.ellipse(
            [cx - dial_r, cy - dial_r, cx + dial_r, cy + dial_r],
            fill=(252, 251, 246),
            outline=(48, 54, 58),
            width=8,
        )

        for d in range(10):
            ang = dial_value_to_angle(float(d), direction)
            p_in = _polar_xy(cx, cy, dial_r * 0.80, ang)
            p_out = _polar_xy(cx, cy, dial_r * 0.94, ang)
            draw.line([p_in, p_out], fill=(24, 26, 28), width=5)

            lx, ly = _polar_xy(cx, cy, dial_r * 0.63, ang)
            txt = str(d)
            bx0, by0, bx1, by1 = draw.textbbox((lx, ly), txt, font=font_digit, anchor="mm")
            draw.text((lx, ly), txt, fill=(18, 20, 24), font=font_digit, anchor="mm")
            label_boxes.append(
                LabelBox(
                    text=txt,
                    value=float(d),
                    bbox=[bx0 / scale, by0 / scale, bx1 / scale, by1 / scale],
                    ring=f"dial_{i}",
                )
            )

        # Draw small CW/CCW arc arrow below dial to reinforce gear rotation direction.
        draw.text(
            (cx, cy + dial_r + 24 * scale),
            direction,
            fill=(62, 72, 84),
            font=font_sub,
            anchor="mm",
        )

        p_ang = dial_value_to_angle(pointer_val, direction)
        tip = _polar_xy(cx, cy, dial_r * 0.78, p_ang)
        tail = _polar_xy(cx, cy, dial_r * 0.16, p_ang + 180.0)
        left = _polar_xy(cx, cy, dial_r * 0.045, p_ang - 90.0)
        right = _polar_xy(cx, cy, dial_r * 0.045, p_ang + 90.0)
        poly = [tail, left, tip, right]
        draw.polygon(poly, fill=(192, 34, 30))
        mask_draw.polygon(poly, fill=255)
        hub_r = dial_r * 0.08
        draw.ellipse([cx - hub_r, cy - hub_r, cx + hub_r, cy + hub_r], fill=(32, 36, 40))

        if spec.occluded_dial_idx == i:
            occ_r = dial_r * 0.36
            ox, oy = _polar_xy(cx, cy, dial_r * 0.66, p_ang)
            draw.ellipse(
                [ox - occ_r, oy - occ_r, ox + occ_r, oy + occ_r],
                fill=(42, 46, 52),
                outline=(185, 168, 60),
                width=6,
            )
            mask_draw.ellipse([ox - occ_r, oy - occ_r, ox + occ_r, oy + occ_r], fill=0)

        tips_xy.append((tip[0] / scale, tip[1] / scale))
        centers_xy.append((cx / scale, cy / scale))

    out_img = img.resize((spec.size, spec.size), Image.Resampling.LANCZOS)
    out_mask = mask.resize((spec.size, spec.size), Image.Resampling.NEAREST)
    return RenderedDialMeter(
        image=out_img,
        needle_mask=out_mask,
        label_boxes=label_boxes,
        dial_tips_xy=tips_xy,
        dial_centers_xy=centers_xy,
    )

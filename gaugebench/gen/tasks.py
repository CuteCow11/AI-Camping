from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click
import yaml
from PIL import Image, ImageDraw, ImageFont

from gaugebench.gen.augment import apply_augmentations, sample_augmentation_params
from gaugebench.gen.dial_meter import (
    dial_reading_from_total,
    render_dial_meter,
    sample_dial_meter_spec,
)
from gaugebench.gen.gauge import FONT_BOLD, GaugeSpec, minor_tick_step, render_gauge
from gaugebench.gen.panel import render_gauge_panel

T1_PRESETS: list[tuple[float, float, float, int, str]] = [
    (0.0, 100.0, 10.0, 5, "PSI"),
    (0.0, 200.0, 20.0, 4, "kPa"),
    (0.0, 120.0, 20.0, 5, "C"),
    (0.0, 60.0, 10.0, 5, "bar"),
    (0.0, 300.0, 50.0, 5, "RPM"),
    (0.0, 16.0, 2.0, 4, "bar"),
    (-20.0, 60.0, 10.0, 5, "C"),
    (0.0, 50.0, 10.0, 5, "L/min"),
]

# (min, max, major_step, minor_div, outer_unit, inner_unit, inner_conversion, inner_major_step)
DUAL_RING_PRESETS: list[tuple[float, float, float, int, str, str, float, float]] = [
    (0.0, 100.0, 20.0, 4, "PSI", "bar", 0.0689476, 1.0),
    (0.0, 200.0, 40.0, 4, "kPa", "PSI", 0.145038, 5.0),
    (0.0, 10.0, 2.0, 5, "bar", "kPa", 100.0, 200.0),
    (0.0, 60.0, 10.0, 5, "m/s", "km/h", 3.6, 50.0),
    (0.0, 100.0, 20.0, 5, "L/min", "GPM", 0.264172, 5.0),
]

LOG_PRESETS: list[tuple[float, float, str]] = [
    (1.0, 1000.0, "mbar"),
    (1.0, 10000.0, "Pa"),
    (0.1, 100.0, "A"),
]

STYLES = ["industrial", "utility", "aviation", "medical"]
ALL_TASKS = ["T1", "T2", "T3", "T4", "T5", "T6"]


def _sample_t1_spec(
    rng: random.Random,
    difficulty: int,
    *,
    needle_value: float | None = None,
    occluded_tip: bool = False,
) -> GaugeSpec:
    min_val, max_val, major_step, minor_div, unit = rng.choice(T1_PRESETS)
    m_tick = major_step / minor_div
    if needle_value is None:
        # Stay inside [min + minor_tick, max - minor_tick] with optional half-tick offsets.
        n_ticks = int(round((max_val - min_val) / m_tick))
        tick_idx = rng.randint(2, n_ticks - 2)
        sub_offset = rng.choice([0.0, 0.0, 0.25, -0.25, 0.5]) if difficulty >= 3 else 0.0
        needle_value = round(min_val + (tick_idx + sub_offset) * m_tick, 4)

    red_zone = (max_val - 2 * major_step, max_val) if rng.random() < 0.6 else None
    font_size = rng.choice([30, 34, 38]) if difficulty <= 3 else rng.choice([26, 30, 34])
    clutter = 0.0 if difficulty == 1 else rng.uniform(0.1, 0.6)
    return GaugeSpec(
        min_val=min_val,
        max_val=max_val,
        unit=unit,
        start_angle=225.0,
        end_angle=495.0,
        major_step=major_step,
        minor_divisions=minor_div,
        scale_type="linear",
        red_zone=red_zone,
        needle_value=needle_value,
        style=rng.choice(STYLES),
        font_size=font_size,
        clutter=clutter,
        size=1024,
        occluded_tip=occluded_tip,
    )


def _save_contact_sheet(
    items: list[dict[str, Any]],
    samples_dir: Path,
    out_path: Path,
    cols: int = 4,
    rows: int = 3,
    thumb_px: int = 256,
) -> None:
    selected = items[: cols * rows]
    if not selected:
        return
    sheet = Image.new("RGB", (cols * thumb_px, rows * (thumb_px + 28)), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(FONT_BOLD), size=14)
    for idx, item in enumerate(selected):
        r, c = divmod(idx, cols)
        x0 = c * thumb_px
        y0 = r * (thumb_px + 28)
        img_path = samples_dir / item["image_paths"][0]
        thumb = (
            Image.open(img_path)
            .convert("RGB")
            .resize((thumb_px, thumb_px), Image.Resampling.LANCZOS)
        )
        sheet.paste(thumb, (x0, y0))
        ans_str = str(item["answer"])
        if len(ans_str) > 12:
            ans_str = ans_str[:10] + ".."
        caption = f"{item['id']} d={item['difficulty']} ans={ans_str}"
        draw.text((x0 + 6, y0 + thumb_px + 6), caption, fill=(235, 238, 242), font=font)
    sheet.save(out_path)


def _save_rendered_with_aug(
    item_id: str,
    difficulty: int,
    rendered: Any,
    samples_dir: Path,
    rng: random.Random,
    *,
    suffix: str = "",
) -> tuple[str, str, Any, Any]:
    aug_params = sample_augmentation_params(difficulty, rng)
    augmented = apply_augmentations(
        rendered.image,
        rendered.needle_mask,
        rendered.label_boxes,
        rendered.needle_tip_xy,
        rendered.center_xy,
        aug_params,
        rng,
    )
    rel_img = f"images/{item_id}{suffix}.png"
    rel_mask = f"masks/{item_id}{suffix}.png"
    img_path = samples_dir / rel_img
    mask_path = samples_dir / rel_mask
    img_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    augmented.image.save(img_path)
    augmented.needle_mask.save(mask_path)
    return rel_img, rel_mask, aug_params, augmented


def generate_t1_item(
    item_id: str,
    difficulty: int,
    seed: int,
    samples_dir: Path,
    *,
    pair_id: str | None = None,
    spec_override: GaugeSpec | None = None,
    occluded_tip: bool = False,
) -> dict[str, Any]:
    """Generate one T1 single-needle gauge item."""
    rng = random.Random(seed)
    spec = spec_override or _sample_t1_spec(rng, difficulty, occluded_tip=occluded_tip)
    rendered = render_gauge(spec, rng=rng)
    rel_img, rel_mask, aug_params, augmented = _save_rendered_with_aug(
        item_id, difficulty, rendered, samples_dir, rng
    )
    m_tick = minor_tick_step(spec)
    answer: Any = "cannot_determine" if spec.occluded_tip else round(spec.needle_value, 4)
    question = (
        f"What value is the gauge needle pointing to in {spec.unit}? "
        "If the needle tip is occluded or unreadable, answer cannot_determine."
    )
    return {
        "id": item_id,
        "task_type": "T1",
        "difficulty": difficulty,
        "image_paths": [rel_img],
        "mask_paths": [rel_mask],
        "question": question,
        "answer_type": "numeric",
        "answer": answer,
        "tolerance": round(0.5 * m_tick, 6),
        "params": spec.to_dict(),
        "factors": {
            **aug_params.to_dict(),
            "minor_tick": m_tick,
            "tick_density": len(rendered.label_boxes),
            "occluded_tip": spec.occluded_tip,
        },
        "label_boxes": [asdict(b) for b in augmented.label_boxes],
        "needle_tip_xy": list(augmented.needle_tip_xy),
        "center_xy": list(augmented.center_xy),
        "pair_id": pair_id,
        "seed": seed,
        "validation": {},
    }


def generate_t2_item(
    item_id: str,
    difficulty: int,
    seed: int,
    samples_dir: Path,
    *,
    pair_id: str | None = None,
    occluded_tip: bool = False,
) -> dict[str, Any]:
    """Generate one T2 dual-ring or logarithmic scale item asking for a specific unit/ring."""
    rng = random.Random(seed)
    is_log = rng.random() < 0.38
    clutter = 0.0 if difficulty == 1 else rng.uniform(0.1, 0.5)

    if is_log:
        min_val, max_val, unit = rng.choice(LOG_PRESETS)
        exp_lo = math.log10(min_val)
        exp_hi = math.log10(max_val)
        exp_pick = rng.uniform(exp_lo + 0.15, exp_hi - 0.15)
        needle_val = round(10.0**exp_pick, 3)
        decade = 10.0 ** math.floor(math.log10(max(needle_val * 0.999, min_val)))
        tol = round(0.5 * decade, 6)
        spec = GaugeSpec(
            min_val=min_val,
            max_val=max_val,
            unit=unit,
            major_step=10.0,
            minor_divisions=9,
            scale_type="log",
            needle_value=needle_val,
            style=rng.choice(STYLES),
            font_size=32,
            clutter=clutter,
            size=1024,
            occluded_tip=occluded_tip,
        )
        target_ring = "log"
        target_unit = unit
        answer: Any = "cannot_determine" if occluded_tip else needle_val
        question = (
            f"What value is the needle pointing to on the logarithmic {unit} scale? "
            "If the needle tip is occluded or unreadable, answer cannot_determine."
        )
    else:
        (
            min_v,
            max_v,
            maj_s,
            min_d,
            outer_u,
            inner_u,
            conv,
            in_maj,
        ) = rng.choice(DUAL_RING_PRESETS)
        m_tick = maj_s / min_d
        n_ticks = int(round((max_v - min_v) / m_tick))
        tick_idx = rng.randint(2, n_ticks - 2)
        needle_val = round(min_v + tick_idx * m_tick, 4)
        ask_inner = rng.random() < 0.70
        spec = GaugeSpec(
            min_val=min_v,
            max_val=max_v,
            unit=outer_u,
            major_step=maj_s,
            minor_divisions=min_d,
            scale_type="dual_ring",
            inner_unit=inner_u,
            inner_conversion=conv,
            inner_major_step=in_maj,
            needle_value=needle_val,
            style=rng.choice(["industrial", "utility", "medical"]),
            font_size=32,
            clutter=clutter,
            size=1024,
            occluded_tip=occluded_tip,
        )
        if ask_inner:
            target_ring = "inner"
            target_unit = inner_u
            answer = "cannot_determine" if occluded_tip else round(needle_val * conv, 3)
            tol = round(0.5 * m_tick * conv, 6)
            question = (
                f"What value is the needle pointing to on the INNER ring in {inner_u}? "
                "If the needle tip is occluded or unreadable, answer cannot_determine."
            )
        else:
            target_ring = "outer"
            target_unit = outer_u
            answer = "cannot_determine" if occluded_tip else needle_val
            tol = round(0.5 * m_tick, 6)
            question = (
                f"What value is the needle pointing to on the OUTER ring in {outer_u}? "
                "If the needle tip is occluded or unreadable, answer cannot_determine."
            )

    rendered = render_gauge(spec, rng=rng)
    rel_img, rel_mask, aug_params, augmented = _save_rendered_with_aug(
        item_id, difficulty, rendered, samples_dir, rng
    )
    return {
        "id": item_id,
        "task_type": "T2",
        "difficulty": difficulty,
        "image_paths": [rel_img],
        "mask_paths": [rel_mask],
        "question": question,
        "answer_type": "numeric",
        "answer": answer,
        "tolerance": tol,
        "params": spec.to_dict(),
        "factors": {
            **aug_params.to_dict(),
            "scale_type": spec.scale_type,
            "target_ring": target_ring,
            "target_unit": target_unit,
            "minor_tick": minor_tick_step(spec),
            "tick_density": len(rendered.label_boxes),
            "occluded_tip": occluded_tip,
        },
        "label_boxes": [asdict(b) for b in augmented.label_boxes],
        "needle_tip_xy": list(augmented.needle_tip_xy),
        "center_xy": list(augmented.center_xy),
        "pair_id": pair_id,
        "seed": seed,
        "validation": {},
    }


def generate_t3_item(
    item_id: str,
    difficulty: int,
    seed: int,
    samples_dir: Path,
    *,
    pair_id: str | None = None,
    occluded_tip: bool = False,
) -> dict[str, Any]:
    """Generate one T3 red-zone threshold classification item (yes/no)."""
    rng = random.Random(seed)
    min_val, max_val, major_step, minor_div, unit = rng.choice(T1_PRESETS[:6])
    m_tick = major_step / minor_div
    rz_lo = max_val - 2.0 * major_step
    rz_hi = max_val

    boundary_case = rng.random() < 0.15
    in_red = rng.random() < 0.50
    if boundary_case:
        delta = rng.uniform(0.18 * m_tick, 0.35 * m_tick)
        needle_val = round(rz_lo + delta if in_red else rz_lo - delta, 4)
    else:
        eps = 0.8 * m_tick
        if in_red:
            needle_val = round(rng.uniform(rz_lo + eps, rz_hi - 0.5 * m_tick), 4)
        else:
            needle_val = round(rng.uniform(min_val + m_tick, rz_lo - eps), 4)

    spec = GaugeSpec(
        min_val=min_val,
        max_val=max_val,
        unit=unit,
        major_step=major_step,
        minor_divisions=minor_div,
        scale_type="linear",
        red_zone=(rz_lo, rz_hi),
        needle_value=needle_val,
        style=rng.choice(STYLES),
        font_size=32,
        clutter=0.0 if difficulty == 1 else rng.uniform(0.1, 0.5),
        size=1024,
        occluded_tip=occluded_tip,
    )
    rendered = render_gauge(spec, rng=rng)
    rel_img, rel_mask, aug_params, augmented = _save_rendered_with_aug(
        item_id, difficulty, rendered, samples_dir, rng
    )
    answer: Any = "cannot_determine" if occluded_tip else ("yes" if needle_val >= rz_lo else "no")
    question = (
        "Is the gauge needle reading in the red zone? "
        'Answer "yes" or "no", or "cannot_determine" if the needle tip is occluded.'
    )
    return {
        "id": item_id,
        "task_type": "T3",
        "difficulty": difficulty,
        "image_paths": [rel_img],
        "mask_paths": [rel_mask],
        "question": question,
        "answer_type": "yes_no",
        "answer": answer,
        "tolerance": 0.0,
        "params": spec.to_dict(),
        "factors": {
            **aug_params.to_dict(),
            "minor_tick": m_tick,
            "tick_density": len(rendered.label_boxes),
            "boundary_case": boundary_case,
            "distance_to_red_ticks": round((needle_val - rz_lo) / m_tick, 3),
            "occluded_tip": occluded_tip,
        },
        "label_boxes": [asdict(b) for b in augmented.label_boxes],
        "needle_tip_xy": list(augmented.needle_tip_xy),
        "center_xy": list(augmented.center_xy),
        "pair_id": pair_id,
        "seed": seed,
        "validation": {},
    }


def generate_t4_item(
    item_id: str,
    difficulty: int,
    seed: int,
    samples_dir: Path,
    *,
    pair_id: str | None = None,
    occluded_tip: bool = False,
) -> dict[str, Any]:
    """Generate one T4 multi-gauge panel comparison item (letter A..E)."""
    rng = random.Random(seed)
    panel = render_gauge_panel(rng, difficulty, occluded_top=occluded_tip, size=1024)
    aug_params = sample_augmentation_params(difficulty, rng)
    augmented = apply_augmentations(
        panel.image,
        panel.needle_mask,
        panel.label_boxes,
        (512.0, 512.0),
        (512.0, 512.0),
        aug_params,
        rng,
    )
    rel_img = f"images/{item_id}.png"
    rel_mask = f"masks/{item_id}.png"
    (samples_dir / rel_img).parent.mkdir(parents=True, exist_ok=True)
    (samples_dir / rel_mask).parent.mkdir(parents=True, exist_ok=True)
    augmented.image.save(samples_dir / rel_img)
    augmented.needle_mask.save(samples_dir / rel_mask)

    letter_list = ", ".join(panel.letters)
    answer: Any = "cannot_determine" if occluded_tip else panel.best_letter
    question = (
        f"This panel shows gauges labeled {letter_list}, each with a range starting at 0. "
        "Which gauge is closest to its maximum (highest fraction of its full-scale max)? "
        "Answer with a single letter, or cannot_determine if any contending needle is occluded."
    )
    return {
        "id": item_id,
        "task_type": "T4",
        "difficulty": difficulty,
        "image_paths": [rel_img],
        "mask_paths": [rel_mask],
        "question": question,
        "answer_type": "letter",
        "answer": answer,
        "tolerance": 0.0,
        "params": {
            "letters": panel.letters,
            "fractions": panel.fractions,
            "margin": panel.margin,
            "gauges": [s.to_dict() for s in panel.gauge_specs],
        },
        "factors": {
            **aug_params.to_dict(),
            "n_gauges": len(panel.letters),
            "top_two_margin": panel.margin,
            "tick_density": len(panel.label_boxes),
            "occluded_tip": occluded_tip,
        },
        "label_boxes": [asdict(b) for b in augmented.label_boxes],
        "needle_tip_xy": None,
        "center_xy": [512.0, 512.0],
        "pair_id": pair_id,
        "seed": seed,
        "validation": {},
    }


def generate_t5_item(
    item_id: str,
    difficulty: int,
    seed: int,
    samples_dir: Path,
    *,
    pair_id: str | None = None,
    occluded_tip: bool = False,
) -> dict[str, Any]:
    """Generate one T5 alternating CW/CCW utility dial meter item."""
    rng = random.Random(seed)
    spec = sample_dial_meter_spec(rng, difficulty, occluded=occluded_tip)
    rendered = render_dial_meter(spec, rng=rng)
    aug_params = sample_augmentation_params(difficulty, rng)
    augmented = apply_augmentations(
        rendered.image,
        rendered.needle_mask,
        rendered.label_boxes,
        rendered.dial_tips_xy[0],
        (512.0, 512.0),
        aug_params,
        rng,
    )
    rel_img = f"images/{item_id}.png"
    rel_mask = f"masks/{item_id}.png"
    (samples_dir / rel_img).parent.mkdir(parents=True, exist_ok=True)
    (samples_dir / rel_mask).parent.mkdir(parents=True, exist_ok=True)
    augmented.image.save(samples_dir / rel_img)
    augmented.needle_mask.save(samples_dir / rel_mask)

    ref_str = dial_reading_from_total(spec.true_value, spec.n_dials)
    answer: Any = "cannot_determine" if occluded_tip else ref_str
    question = (
        f"Read this {spec.n_dials}-dial utility meter from left to right using the standard "
        "alternating CW/CCW dial reading rule (if a pointer is between two digits, take the "
        "smaller digit; check the dial to the right for near-zero carries). "
        f'Answer with the exact {spec.n_dials}-digit string (e.g. "04821"), '
        'or "cannot_determine" if a dial needle is occluded.'
    )
    return {
        "id": item_id,
        "task_type": "T5",
        "difficulty": difficulty,
        "image_paths": [rel_img],
        "mask_paths": [rel_mask],
        "question": question,
        "answer_type": "dial_string",
        "answer": answer,
        "tolerance": 0.0,
        "params": spec.to_dict(),
        "factors": {
            **aug_params.to_dict(),
            "n_dials": spec.n_dials,
            "directions": spec.directions,
            "per_digit_truth": spec.digits,
            "tick_density": len(rendered.label_boxes),
            "occluded_tip": occluded_tip,
        },
        "label_boxes": [asdict(b) for b in augmented.label_boxes],
        "needle_tip_xy": None,
        "center_xy": [512.0, 512.0],
        "pair_id": pair_id,
        "seed": seed,
        "validation": {},
    }


def generate_t6_item(
    item_id: str,
    difficulty: int,
    seed: int,
    samples_dir: Path,
    *,
    pair_id: str | None = None,
    occluded_tip: bool = False,
) -> dict[str, Any]:
    """Generate one T6 two-frame gauge rate-of-change item."""
    rng = random.Random(seed)
    base_spec = _sample_t1_spec(rng, difficulty, occluded_tip=False)
    m_tick = minor_tick_step(base_spec)
    n_ticks = int(round((base_spec.max_val - base_spec.min_val) / m_tick))
    idx_0 = rng.randint(2, n_ticks - 2)
    # Enforce a non-zero signed change of at least 3 minor ticks across the interval.
    delta_ticks = rng.choice([-1, 1]) * rng.randint(3, max(4, n_ticks // 3))
    idx_1 = max(1, min(n_ticks - 1, idx_0 + delta_ticks))
    if abs(idx_1 - idx_0) < 2:
        idx_1 = max(1, idx_0 - 4) if idx_0 > 5 else min(n_ticks - 1, idx_0 + 4)

    v0 = round(base_spec.min_val + idx_0 * m_tick, 4)
    v1 = round(base_spec.min_val + idx_1 * m_tick, 4)
    interval_min = rng.choice([2, 4, 5, 10])

    spec_0 = GaugeSpec(**{**base_spec.to_dict(), "needle_value": v0, "occluded_tip": False})
    spec_1 = GaugeSpec(**{**base_spec.to_dict(), "needle_value": v1, "occluded_tip": occluded_tip})

    ren_0 = render_gauge(spec_0, rng=rng)
    ren_1 = render_gauge(spec_1, rng=rng)
    img_0, mask_0, aug_0, augmented_0 = _save_rendered_with_aug(
        item_id, difficulty, ren_0, samples_dir, rng, suffix="_t0"
    )
    img_1, mask_1, aug_1, augmented_1 = _save_rendered_with_aug(
        item_id, difficulty, ren_1, samples_dir, rng, suffix="_t1"
    )

    rate = round((v1 - v0) / interval_min, 4)
    # Propagate worst-case 0.5*minor_tick reading bounds on each frame: (0.5 + 0.5) * m_tick / dt.
    tol = round(m_tick / interval_min, 6)
    answer: Any = "cannot_determine" if occluded_tip else rate
    question = (
        f"The first image shows the gauge at t=0 min and the second image shows the same gauge "
        f"after {interval_min} minutes. What is the signed rate of change in {base_spec.unit}/min "
        "((second - first) / interval)? Answer a signed number, or cannot_determine if occluded."
    )
    return {
        "id": item_id,
        "task_type": "T6",
        "difficulty": difficulty,
        "image_paths": [img_0, img_1],
        "mask_paths": [mask_0, mask_1],
        "question": question,
        "answer_type": "numeric",
        "answer": answer,
        "tolerance": tol,
        "params": {
            "base": base_spec.to_dict(),
            "v0": v0,
            "v1": v1,
            "interval_min": interval_min,
        },
        "factors": {
            **aug_1.to_dict(),
            "perspective_deg_t0": aug_0.perspective_deg,
            "minor_tick": m_tick,
            "interval_min": interval_min,
            "signed_delta": round(v1 - v0, 4),
            "tick_density": len(ren_0.label_boxes),
            "occluded_tip": occluded_tip,
        },
        "label_boxes": [asdict(b) for b in augmented_1.label_boxes],
        "needle_tip_xy": list(augmented_1.needle_tip_xy),
        "needle_tip_xy_t0": list(augmented_0.needle_tip_xy),
        "center_xy": list(augmented_1.center_xy),
        "pair_id": pair_id,
        "seed": seed,
        "validation": {},
    }


def _allocate_difficulties(count: int, rng: random.Random) -> list[int]:
    diffs = [(i % 5) + 1 for i in range(count)]
    rng.shuffle(diffs)
    return diffs


def _generate_task_block(
    task_type: str,
    count: int,
    rng: random.Random,
    out_dir: Path,
    n_unans: int,
    n_pairs: int,
) -> list[dict[str, Any]]:
    diffs = _allocate_difficulties(count, rng)
    items: list[dict[str, Any]] = []
    idx = 0

    generators = {
        "T1": generate_t1_item,
        "T2": generate_t2_item,
        "T3": generate_t3_item,
        "T4": generate_t4_item,
        "T5": generate_t5_item,
        "T6": generate_t6_item,
    }
    gen_fn = generators[task_type]

    if task_type == "T1":
        for pair_idx in range(n_pairs):
            if idx + 1 >= count - n_unans:
                break
            d = diffs[idx]
            pair_id = f"pair_T1_{pair_idx:03d}"
            item_seed = rng.randint(0, 2**31 - 1)
            base_rng = random.Random(item_seed)
            base_spec = _sample_t1_spec(base_rng, d)
            m_tick = minor_tick_step(base_spec)
            shifted_val = round(base_spec.needle_value + m_tick, 4)
            if shifted_val > base_spec.max_val - m_tick:
                shifted_val = round(base_spec.needle_value - m_tick, 4)

            items.append(
                generate_t1_item(
                    f"T1_{idx:04d}", d, item_seed, out_dir, pair_id=pair_id, spec_override=base_spec
                )
            )
            idx += 1
            shifted_spec = GaugeSpec(**{**base_spec.to_dict(), "needle_value": shifted_val})
            items.append(
                generate_t1_item(
                    f"T1_{idx:04d}",
                    d,
                    item_seed,
                    out_dir,
                    pair_id=pair_id,
                    spec_override=shifted_spec,
                )
            )
            idx += 1

    for _ in range(n_unans):
        if idx >= count:
            break
        d = diffs[idx]
        item_seed = rng.randint(0, 2**31 - 1)
        items.append(gen_fn(f"{task_type}_{idx:04d}", d, item_seed, out_dir, occluded_tip=True))
        idx += 1

    while idx < count:
        d = diffs[idx]
        item_seed = rng.randint(0, 2**31 - 1)
        items.append(gen_fn(f"{task_type}_{idx:04d}", d, item_seed, out_dir))
        idx += 1

    return items


def generate_dataset(
    n: int,
    seed: int,
    task_filter: str,
    out_dir: Path,
    config_path: Path,
) -> Path:
    """Generate GaugeBench items deterministically and write samples/tasks.jsonl."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for sub in ("images", "masks", "crops"):
        sub_dir = out_dir / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
    for old_sheet in out_dir.glob("contact_*.png"):
        old_sheet.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    active_tasks = ALL_TASKS if task_filter == "all" else [task_filter]
    per_task_base = max(1, n // len(active_tasks))
    remainder = n - per_task_base * len(active_tasks)

    controls_cfg = cfg.get("controls", {})
    n_unans_cfg = int(controls_cfg.get("unanswerable_per_task", 5))
    n_pairs_cfg = int(controls_cfg.get("counterfactual_pairs", 25))

    all_items: list[dict[str, Any]] = []
    with click.progressbar(active_tasks, label="Generating tasks") as bar:
        for t_idx, task_type in enumerate(bar):
            count = per_task_base + (1 if t_idx < remainder else 0)
            n_unans = min(n_unans_cfg, max(1, count // 10))
            n_pairs = min(n_pairs_cfg, max(1, (count - n_unans) // 4)) if task_type == "T1" else 0
            block = _generate_task_block(task_type, count, rng, out_dir, n_unans, n_pairs)
            all_items.extend(block)
            _save_contact_sheet(block, out_dir, out_dir / f"contact_{task_type}.png")

    tasks_path = out_dir / "tasks.jsonl"
    with tasks_path.open("w", encoding="utf-8") as f:
        for item in all_items:
            f.write(json.dumps(item) + "\n")
    return tasks_path

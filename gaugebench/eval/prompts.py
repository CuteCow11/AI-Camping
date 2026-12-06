from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

_JSON_SCHEMA_NOTE = (
    'Respond strictly with valid JSON: {"answer": <string_or_number>, '
    '"confidence": <float_0_to_1>, "brief_reasoning": "<one_sentence>"}. '
    'If the gauge is unreadable or occluded, set "answer" to "cannot_determine".'
)


def make_needle_zoom_crop(
    image_path: Path,
    tip_xy: list[float] | tuple[float, float],
    center_xy: list[float] | tuple[float, float],
    out_path: Path,
    crop_half: int = 180,
) -> Path:
    """Save an enlarged crop centered between the dial hub and needle tip."""
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        w, h = im.size
        mx = 0.65 * float(tip_xy[0]) + 0.35 * float(center_xy[0])
        my = 0.65 * float(tip_xy[1]) + 0.35 * float(center_xy[1])
        x0 = max(0, int(mx - crop_half))
        y0 = max(0, int(my - crop_half))
        x1 = min(w, x0 + 2 * crop_half)
        y1 = min(h, y0 + 2 * crop_half)
        x0 = max(0, x1 - 2 * crop_half)
        y0 = max(0, y1 - 2 * crop_half)
        crop = im.crop((x0, y0, x1, y1)).resize((512, 512), Image.Resampling.LANCZOS)
        crop.save(out_path)
    return out_path


def build_prompt_and_images(
    item: dict[str, Any],
    condition: str,
    samples_dir: Path,
) -> tuple[str, list[Path]]:
    """Build prompt text and image paths for a given evaluation condition."""
    base_q = item["question"]
    full_images = [samples_dir / rel for rel in item["image_paths"]]

    if condition == "standard":
        return f"{base_q}\n{_JSON_SCHEMA_NOTE}", full_images

    if condition == "text_only":
        return (
            f"{base_q}\nNote: No image is provided. Answer based only on the text, "
            'or set "answer" to "cannot_determine" if visual inspection is required.\n'
            f"{_JSON_SCHEMA_NOTE}",
            [],
        )

    if condition == "zoom":
        imgs = list(full_images)
        if (
            item["task_type"] in ("T1", "T2", "T3", "T6")
            and item.get("needle_tip_xy")
            and item.get("center_xy")
        ):
            src_img = full_images[-1]
            crop_path = samples_dir / "crops" / f"{item['id']}_zoom.png"
            make_needle_zoom_crop(
                src_img,
                item["needle_tip_xy"],
                item["center_xy"],
                crop_path,
            )
            imgs.append(crop_path)
        prompt = (
            f"{base_q}\nThe extra image is a zoomed crop around the needle tip.\n"
            f"{_JSON_SCHEMA_NOTE}"
        )
        return prompt, imgs

    if condition == "probe_minor_tick":
        prompt = (
            "What is the numeric value of a single minor tick division on the primary scale "
            'of this gauge? Provide just the numeric step in "answer".\n'
            f"{_JSON_SCHEMA_NOTE}"
        )
        return prompt, full_images

    if condition == "probe_bracket":
        prompt = (
            "Which two adjacent major numbered tick labels bracket the needle tip? "
            'Provide them as "low-high" (for example "30-40") in "answer".\n'
            f"{_JSON_SCHEMA_NOTE}"
        )
        return prompt, full_images

    raise ValueError(f"unknown evaluation condition: {condition}")

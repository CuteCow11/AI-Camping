from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from gaugebench.gen.gauge import FONT_BOLD, GaugeSpec, LabelBox, render_gauge

PANEL_PRESETS: list[tuple[float, float, int, str]] = [
    (100.0, 20.0, 5, "PSI"),
    (200.0, 50.0, 5, "kPa"),
    (60.0, 10.0, 5, "bar"),
    (300.0, 50.0, 5, "RPM"),
    (120.0, 20.0, 4, "C"),
    (80.0, 20.0, 4, "L/min"),
    (16.0, 4.0, 4, "bar"),
    (500.0, 100.0, 5, "mV"),
]


@dataclass
class RenderedPanel:
    image: Image.Image
    needle_mask: Image.Image
    label_boxes: list[LabelBox]
    gauge_specs: list[GaugeSpec]
    fractions: list[float]
    letters: list[str]
    best_letter: str
    margin: float
    occluded: bool


def render_gauge_panel(
    rng: random.Random,
    difficulty: int,
    *,
    occluded_top: bool = False,
    size: int = 1024,
) -> RenderedPanel:
    """Render a 3-5 gauge panel with distinct ranges and a guaranteed top-two fraction margin."""
    n_gauges = 3 if difficulty <= 2 else rng.choice([4, 5])
    presets = rng.sample(PANEL_PRESETS, k=n_gauges)

    # Sample fractions so top-1 exceeds top-2 by at least 0.08 while avoiding trivial ties.
    top_frac = rng.uniform(0.68, 0.94)
    second_frac = rng.uniform(0.35, top_frac - 0.10)
    rest_fracs = [rng.uniform(0.12, second_frac - 0.04) for _ in range(n_gauges - 2)]
    fracs = [top_frac, second_frac] + rest_fracs
    rng.shuffle(fracs)

    styles = rng.choices(["industrial", "utility", "aviation", "medical"], k=n_gauges)
    best_idx = max(range(n_gauges), key=lambda i: fracs[i])
    sorted_fracs = sorted(fracs, reverse=True)
    margin = sorted_fracs[0] - sorted_fracs[1]

    specs: list[GaugeSpec] = []
    for i, (max_val, major_step, minor_div, unit) in enumerate(presets):
        needle_val = round(fracs[i] * max_val, 3)
        specs.append(
            GaugeSpec(
                min_val=0.0,
                max_val=max_val,
                unit=unit,
                major_step=major_step,
                minor_divisions=minor_div,
                scale_type="linear",
                red_zone=(max_val - major_step, max_val) if rng.random() < 0.4 else None,
                needle_value=needle_val,
                style=styles[i],
                font_size=36,
                clutter=0.0,
                size=440,
                occluded_tip=occluded_top and (i == best_idx),
            )
        )

    panel = Image.new("RGB", (size, size), (42, 46, 52))
    panel_mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(panel)
    font_tag = ImageFont.truetype(str(FONT_BOLD), size=34)

    if n_gauges <= 4:
        cell_px = 450
        positions = [(36, 44), (538, 44), (36, 536), (538, 536)][:n_gauges]
    else:
        cell_px = 316
        positions = [(22, 120), (354, 120), (686, 120), (188, 560), (520, 560)]

    letters = [chr(ord("A") + i) for i in range(n_gauges)]
    all_boxes: list[LabelBox] = []

    for i, (spec, (x0, y0)) in enumerate(zip(specs, positions, strict=True)):
        sub_font = 26 if n_gauges == 5 else 30
        sub = render_gauge(
            GaugeSpec(**{**spec.to_dict(), "size": cell_px, "font_size": sub_font}), rng=rng
        )
        panel.paste(sub.image, (x0, y0))
        panel_mask.paste(sub.needle_mask, (x0, y0))
        tag_x = x0 + cell_px // 2
        tag_y = max(22, y0 - 20)
        draw.rounded_rectangle(
            [tag_x - 28, tag_y - 22, tag_x + 28, tag_y + 22],
            radius=8,
            fill=(240, 184, 48),
            outline=(18, 20, 24),
            width=3,
        )
        draw.text((tag_x, tag_y), letters[i], fill=(18, 20, 24), font=font_tag, anchor="mm")
        for lb in sub.label_boxes:
            bx0, by0, bx1, by1 = lb.bbox
            all_boxes.append(
                LabelBox(
                    text=lb.text,
                    value=lb.value,
                    bbox=[bx0 + x0, by0 + y0, bx1 + x0, by1 + y0],
                    ring=f"panel_{letters[i]}",
                )
            )

    return RenderedPanel(
        image=panel,
        needle_mask=panel_mask,
        label_boxes=all_boxes,
        gauge_specs=specs,
        fractions=[round(f, 5) for f in fracs],
        letters=letters,
        best_letter=letters[best_idx],
        margin=round(margin, 5),
        occluded=occluded_top,
    )

from __future__ import annotations

import numpy as np

from gaugebench.analysis.score import score_prediction
from gaugebench.gen.gauge import GaugeSpec, minor_tick_step, render_gauge, value_to_angle


def run_answer_key_mutation_tests() -> dict[str, bool]:
    """Verify the scorer accepts reference truth and rejects canonical mutant answers."""
    results: dict[str, bool] = {}

    t1_item = {"answer_type": "numeric", "answer": 42.0, "tolerance": 1.0}
    results["t1_accept_ref"] = score_prediction(t1_item, "42.0")["correct"]
    results["t1_reject_off_by_one_tick"] = not score_prediction(t1_item, "44.0")["correct"]

    t2_item = {"answer_type": "numeric", "answer": 2.9, "tolerance": 0.15}
    results["t2_accept_ref"] = score_prediction(t2_item, 2.9)["correct"]
    results["t2_reject_wrong_ring"] = not score_prediction(t2_item, 42.0)["correct"]
    results["t2_reject_wrong_unit"] = not score_prediction(t2_item, 290.0)["correct"]

    t4_item = {"answer_type": "letter", "answer": "B", "tolerance": 0.0}
    results["t4_accept_ref"] = score_prediction(t4_item, "B")["correct"]
    results["t4_reject_wrong_letter"] = not score_prediction(t4_item, "C")["correct"]

    t5_item = {"answer_type": "dial_string", "answer": "04821", "tolerance": 0.0}
    results["t5_accept_ref"] = score_prediction(t5_item, "04821")["correct"]
    results["t5_reject_swapped_digits"] = not score_prediction(t5_item, "04281")["correct"]

    return results


def run_image_mutation_test() -> dict[str, bool]:
    """Verify +1 minor tick needle mutation shifts reference and mask deterministically."""
    spec_a = GaugeSpec(
        min_val=0.0,
        max_val=100.0,
        unit="PSI",
        major_step=10.0,
        minor_divisions=5,
        needle_value=40.0,
    )
    m_tick = minor_tick_step(spec_a)
    spec_b = GaugeSpec(
        min_val=0.0,
        max_val=100.0,
        unit="PSI",
        major_step=10.0,
        minor_divisions=5,
        needle_value=40.0 + m_tick,
    )

    ren_a = render_gauge(spec_a)
    ren_b = render_gauge(spec_b)

    ref_shift_exact = abs((spec_b.needle_value - spec_a.needle_value) - m_tick) < 1e-9
    expected_d_ang = value_to_angle(spec_b.needle_value, spec_b) - value_to_angle(
        spec_a.needle_value, spec_a
    )
    angle_shift_exact = (
        abs((ren_b.needle_angle_deg - ren_a.needle_angle_deg) - expected_d_ang) < 1e-9
    )

    mask_a = np.array(ren_a.needle_mask)
    mask_b = np.array(ren_b.needle_mask)
    masks_differ = int(np.count_nonzero(mask_a != mask_b)) > 200

    return {
        "image_mutant_ref_shift_exact": ref_shift_exact,
        "image_mutant_angle_shift_exact": angle_shift_exact,
        "image_mutant_mask_changed": masks_differ,
    }


def run_all_mutation_tests() -> dict[str, bool]:
    out = run_answer_key_mutation_tests()
    out.update(run_image_mutation_test())
    return out

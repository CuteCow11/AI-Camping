import random

from gaugebench.analysis.score import score_prediction
from gaugebench.gen.augment import apply_augmentations, sample_augmentation_params
from gaugebench.gen.gauge import (
    GaugeSpec,
    angle_to_value,
    minor_tick_step,
    render_gauge,
    value_to_angle,
)
from gaugebench.validate.mutation import run_all_mutation_tests


def test_value_angle_roundtrip_linear() -> None:
    spec = GaugeSpec(min_val=0.0, max_val=100.0, unit="PSI", major_step=10.0, minor_divisions=5)
    for val in (0.0, 12.5, 42.0, 77.3, 100.0):
        ang = value_to_angle(val, spec)
        assert abs(angle_to_value(ang, spec) - val) < 1e-9


def test_value_angle_roundtrip_log() -> None:
    spec = GaugeSpec(min_val=1.0, max_val=1000.0, unit="mbar", scale_type="log")
    for val in (1.0, 5.0, 10.0, 250.0, 1000.0):
        ang = value_to_angle(val, spec)
        assert abs(angle_to_value(ang, spec) - val) < 1e-9


def test_t1_scorer_half_minor_tick_tolerance() -> None:
    spec = GaugeSpec(min_val=0.0, max_val=100.0, unit="PSI", major_step=10.0, minor_divisions=5)
    tol = 0.5 * minor_tick_step(spec)
    item = {"answer_type": "numeric", "answer": 42.0, "tolerance": tol}
    assert score_prediction(item, 42.0)["correct"] is True
    assert score_prediction(item, 43.0)["correct"] is True
    assert score_prediction(item, 43.1)["correct"] is False


def test_augmentation_transforms_tip_deterministically() -> None:
    spec = GaugeSpec(min_val=0.0, max_val=100.0, unit="PSI", needle_value=50.0)
    ren = render_gauge(spec, rng=random.Random(7))
    aug_params = sample_augmentation_params(1, random.Random(7))
    aug = apply_augmentations(
        ren.image,
        ren.needle_mask,
        ren.label_boxes,
        ren.needle_tip_xy,
        ren.center_xy,
        aug_params,
        random.Random(7),
    )
    assert aug.needle_tip_xy == ren.needle_tip_xy


def test_mutation_suite_all_pass() -> None:
    results = run_all_mutation_tests()
    assert all(results.values()), results

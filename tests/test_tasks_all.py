import random

from gaugebench.analysis.score import score_prediction
from gaugebench.gen.dial_meter import (
    dial_reading_from_total,
    dial_value_to_angle,
    read_dials_by_standard_rule,
)
from gaugebench.gen.panel import render_gauge_panel
from gaugebench.gen.tasks import (
    generate_t2_item,
    generate_t3_item,
    generate_t4_item,
    generate_t5_item,
    generate_t6_item,
)


def test_ccw_dial_rounds_down_when_next_dial_low() -> None:
    # Dial 1 sits just past 4 (4.01 -> near mark 4), while dial 2 is at 9.2 (has not passed 0).
    reading = read_dials_by_standard_rule([1.49, 4.01, 9.20, 2.50])
    assert reading == "1392"


def test_cw_dial_keeps_digit_when_next_dial_passed_zero() -> None:
    # Dial 1 sits just past 4 (4.01), and dial 2 is at 0.35 (passed 0), so dial 1 stays 4.
    reading = read_dials_by_standard_rule([1.49, 4.01, 0.35, 5.10])
    assert reading == "1405"


def test_dial_reading_matches_alternating_gear_positions() -> None:
    total = 4821.35
    assert dial_reading_from_total(total, 5) == "04821"
    assert dial_value_to_angle(2.5, "CW") == 90.0
    assert dial_value_to_angle(2.5, "CCW") == 270.0


def test_t4_panel_enforces_top_two_margin() -> None:
    panel = render_gauge_panel(random.Random(11), difficulty=3)
    assert panel.margin >= 0.08
    assert panel.best_letter in panel.letters


def test_t2_through_t6_item_generation_and_scoring(tmp_path) -> None:
    t2 = generate_t2_item("T2_test", 2, 101, tmp_path)
    t3 = generate_t3_item("T3_test", 2, 102, tmp_path)
    t4 = generate_t4_item("T4_test", 3, 103, tmp_path)
    t5 = generate_t5_item("T5_test", 2, 104, tmp_path)
    t6 = generate_t6_item("T6_test", 2, 105, tmp_path)

    for item in (t2, t3, t4, t5, t6):
        assert score_prediction(item, item["answer"])["correct"] is True
        for rel in item["image_paths"]:
            assert (tmp_path / rel).exists()
    assert len(t6["image_paths"]) == 2

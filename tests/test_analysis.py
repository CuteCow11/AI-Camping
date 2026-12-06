from gaugebench.analysis.calibration import compute_calibration_metrics
from gaugebench.analysis.curves import fit_logistic_threshold
from gaugebench.analysis.taxonomy import classify_error
from gaugebench.eval.run_eval import _score_bracket_probe


def test_bracket_probe_parses_hyphen_separator_without_negative_sign() -> None:
    item = {
        "params": {"needle_value": 165.0},
        "factors": {"occluded_tip": False},
        "label_boxes": [
            {"value": 100.0, "ring": "outer"},
            {"value": 150.0, "ring": "outer"},
            {"value": 200.0, "ring": "outer"},
        ],
    }
    res = _score_bracket_probe(item, "150-200")
    assert res["correct"] is True
    assert res["parsed_answer"] == "150-200"


def test_taxonomy_flags_wrong_ring_and_unanswerable() -> None:
    dual_item = {
        "id": "T2_1",
        "task_type": "T2",
        "answer": 2.9,
        "tolerance": 0.15,
        "params": {
            "scale_type": "dual_ring",
            "inner_conversion": 0.0689476,
            "needle_value": 42.0,
            "major_step": 20.0,
        },
        "factors": {"target_ring": "inner", "minor_tick": 5.0},
    }
    assert classify_error(dual_item, {"correct": False, "raw_answer": "42.0"}) == "wrong_scale_ring"

    unans_item = {"id": "T1_0", "task_type": "T1", "answer": "cannot_determine", "tolerance": 1.0}
    assert (
        classify_error(unans_item, {"correct": False, "raw_answer": "35.0"})
        == "hallucinated_on_unanswerable"
    )


def test_taxonomy_flags_dial_direction_and_sign_error() -> None:
    t5_item = {
        "id": "T5_1",
        "task_type": "T5",
        "answer": "04821",
        "tolerance": 0.0,
        "params": {},
        "factors": {"directions": ["CW", "CCW", "CW", "CCW", "CW"]},
    }
    assert (
        classify_error(t5_item, {"correct": False, "raw_answer": "06821"}) == "dial_direction_error"
    )

    t6_item = {
        "id": "T6_1",
        "task_type": "T6",
        "answer": -2.5,
        "tolerance": 0.4,
        "params": {},
        "factors": {},
    }
    assert classify_error(t6_item, {"correct": False, "raw_answer": "2.5"}) == "sign_error"


def test_logistic_fit_and_calibration_ece() -> None:
    xs = [0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 45.0]
    ys = [1, 1, 1, 1, 0, 0, 0]
    fit = fit_logistic_threshold(xs, ys)
    assert fit["slope"] < 0
    assert 15.0 <= fit["threshold_50"] <= 35.0

    rows = [{"correct": True, "confidence": 0.9}, {"correct": False, "confidence": 0.9}]
    cal = compute_calibration_metrics(rows, n_bins=5)
    assert abs(cal["ece"] - 0.4) < 1e-6

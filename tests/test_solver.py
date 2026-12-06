from gaugebench.analysis.score import score_prediction
from gaugebench.gen.tasks import (
    generate_t1_item,
    generate_t3_item,
    generate_t4_item,
    generate_t5_item,
)
from gaugebench.solver.hybrid_cv import solve_item_from_pixels


def test_hybrid_cv_solves_t1_and_abstains_on_occlusion(tmp_path) -> None:
    t1_ok = generate_t1_item("T1_s1", 3, 201, tmp_path, occluded_tip=False)
    t1_occ = generate_t1_item("T1_s2", 2, 202, tmp_path, occluded_tip=True)

    for item in (t1_ok, t1_occ):
        imgs = [tmp_path / rel for rel in item["image_paths"]]
        pred = solve_item_from_pixels(imgs, item["question"], item["task_type"])
        assert score_prediction(item, pred["answer"])["correct"] is True, (item["id"], pred)


def test_hybrid_cv_solves_t3_t4_t5_from_pixels(tmp_path) -> None:
    items = [
        generate_t3_item("T3_s1", 3, 203, tmp_path),
        generate_t4_item("T4_s1", 3, 204, tmp_path),
        generate_t5_item("T5_s1", 3, 205, tmp_path),
    ]
    for item in items:
        imgs = [tmp_path / rel for rel in item["image_paths"]]
        pred = solve_item_from_pixels(imgs, item["question"], item["task_type"])
        assert score_prediction(item, pred["answer"])["correct"] is True, (item["id"], pred)

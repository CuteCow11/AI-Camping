import csv

from gaugebench.validate.audit import compute_audit_agreement, export_human_audit_csv


def test_audit_csv_stratifies_across_tasks(tmp_path) -> None:
    items = [
        {
            "id": f"T{t}_{i}",
            "task_type": f"T{t}",
            "difficulty": 1,
            "image_paths": [f"images/T{t}_{i}.png"],
            "question": "q",
            "answer": "1",
        }
        for t in range(1, 7)
        for i in range(10)
    ]
    out_csv = export_human_audit_csv(items, tmp_path / "audit.csv", count=30)
    with out_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    tasks = {r["task_type"] for r in rows}
    assert tasks == {"T1", "T2", "T3", "T4", "T5", "T6"}


def test_compute_audit_agreement_kappa(tmp_path) -> None:
    p = tmp_path / "filled.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "task_type",
                "difficulty",
                "image_paths",
                "question",
                "reference_answer",
                "rater_a",
                "rater_b",
            ]
        )
        w.writerow(["1", "T1", "1", "a.png", "q", "10", "10", "10"])
        w.writerow(["2", "T1", "1", "b.png", "q", "20", "20", "20"])
        w.writerow(["3", "T1", "2", "c.png", "q", "30", "30", "32"])
        w.writerow(["4", "T3", "1", "d.png", "q", "yes", "yes", "yes"])
    metrics = compute_audit_agreement(p)
    assert metrics["annotated_rows"] == 4
    assert metrics["inter_rater_agreement"] == 0.75
    assert metrics["rater_a_vs_reference"] == 1.0

from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import click
from sklearn.metrics import cohen_kappa_score

from gaugebench.gen.gauge import GaugeSpec
from gaugebench.gen.tasks import (
    generate_t1_item,
    generate_t2_item,
    generate_t3_item,
    generate_t4_item,
    generate_t5_item,
    generate_t6_item,
)
from gaugebench.validate.cv_solver import solve_item_cv
from gaugebench.validate.mutation import run_all_mutation_tests
from gaugebench.validate.ocr_check import check_ocr_legibility
from gaugebench.validate.solvability import check_solvability

LOGGER = logging.getLogger("gaugebench.validate")


def compute_dataset_hash(tasks_path: Path, samples_dir: Path) -> str:
    """Compute a deterministic SHA-256 hash over tasks.jsonl and referenced images."""
    hasher = hashlib.sha256()
    lines = tasks_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        item = json.loads(line)
        canonical = json.dumps(
            {k: v for k, v in item.items() if k != "validation"},
            sort_keys=True,
        )
        hasher.update(canonical.encode("utf-8"))
        for rel in item.get("image_paths", []):
            hasher.update((samples_dir / rel).read_bytes())
    return hasher.hexdigest()


def export_human_audit_csv(items: list[dict[str, Any]], out_csv: Path, count: int = 50) -> Path:
    """Export a task-stratified sample of items for two independent human raters."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_type"], []).append(it)
    sample: list[dict[str, Any]] = []
    task_keys = sorted(by_task.keys())
    per_task = max(1, count // max(1, len(task_keys)))
    for tk in task_keys:
        group = by_task[tk]
        step = max(1, len(group) // per_task)
        # Stride across each task block so controls at the front do not dominate the audit sample.
        picked = group[::step][:per_task]
        sample.extend(picked)
    if len(sample) < count:
        seen = {it["id"] for it in sample}
        for it in items:
            if it["id"] not in seen:
                sample.append(it)
                seen.add(it["id"])
                if len(sample) >= count:
                    break
    sample = sample[:count]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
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
        for it in sample:
            writer.writerow(
                [
                    it["id"],
                    it["task_type"],
                    it["difficulty"],
                    ";".join(it["image_paths"]),
                    it["question"],
                    it["answer"],
                    "",
                    "",
                ]
            )
    return out_csv


def compute_audit_agreement(csv_path: Path) -> dict[str, Any]:
    """Compute inter-rater and rater-vs-reference agreement from filled audit CSV."""
    refs: list[str] = []
    rater_a: list[str] = []
    rater_b: list[str] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ra = row.get("rater_a", "").strip()
            rb = row.get("rater_b", "").strip()
            if ra and rb:
                refs.append(str(row["reference_answer"]).strip())
                rater_a.append(ra)
                rater_b.append(rb)
    if not rater_a:
        return {"annotated_rows": 0, "inter_rater_agreement": None, "cohens_kappa": None}
    exact = sum(a == b for a, b in zip(rater_a, rater_b, strict=True)) / len(rater_a)
    kappa = float(cohen_kappa_score(rater_a, rater_b)) if len(set(rater_a + rater_b)) > 1 else 1.0
    ref_match_a = sum(a == r for a, r in zip(rater_a, refs, strict=True)) / len(refs)
    return {
        "annotated_rows": len(rater_a),
        "inter_rater_agreement": exact,
        "cohens_kappa": kappa,
        "rater_a_vs_reference": ref_match_a,
    }


def _regenerate_item(item: dict[str, Any], samples_dir: Path, attempt: int) -> dict[str, Any]:
    new_seed = int(item["seed"]) + 10007 * attempt
    ttype = item["task_type"]
    occluded = bool(item.get("factors", {}).get("occluded_tip", False))
    if ttype == "T1":
        if item.get("pair_id") is not None:
            spec = GaugeSpec(**item["params"])
            return generate_t1_item(
                item["id"],
                item["difficulty"],
                new_seed,
                samples_dir,
                pair_id=item["pair_id"],
                spec_override=spec,
                occluded_tip=occluded,
            )
        return generate_t1_item(
            item["id"],
            item["difficulty"],
            new_seed,
            samples_dir,
            pair_id=item.get("pair_id"),
            occluded_tip=occluded,
        )
    generators = {
        "T2": generate_t2_item,
        "T3": generate_t3_item,
        "T4": generate_t4_item,
        "T5": generate_t5_item,
        "T6": generate_t6_item,
    }
    if ttype in generators:
        return generators[ttype](
            item["id"],
            item["difficulty"],
            new_seed,
            samples_dir,
            pair_id=item.get("pair_id"),
            occluded_tip=occluded,
        )
    raise ValueError(f"regeneration not implemented for task_type={ttype}")


def _write_validation_md(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# GaugeBench Validation Report",
        "",
        f"- Dataset hash (`sha256`): `{summary['dataset_hash']}`",
        f"- Total items: `{summary['total_items']}`",
        f"- Validation passed: `{summary['passed']}`",
        f"- Solvability pass rate: `{summary['solvability_passed']}/{summary['total_items']}`",
    ]
    if summary["ocr_checked"] > 0:
        lines.append(
            f"- OCR pass rate (>=60% tick labels): "
            f"`{summary['ocr_passed']}/{summary['ocr_checked']}` "
            f"(mean recall `{summary['ocr_mean_recall']:.3f}`)"
        )
    else:
        lines.append("- OCR check: skipped (`--skip-ocr`)")

    cv = summary["cv_solver"]
    lines.append(
        f"- CV Hough-line solver (difficulty<=2 linear): "
        f"`{cv['correct']}/{cv['checked']}` ({cv['agreement']:.1%})"
    )
    lines.extend(["", "## Mutation Tests", ""])
    for name, ok in summary["mutations"].items():
        lines.append(f"- `{name}`: `{'PASS' if ok else 'FAIL'}`")

    lines.extend(["", "## Rejections & Regenerations", ""])
    if summary["rejection_counts"]:
        for reason, count in summary["rejection_counts"].items():
            lines.append(f"- `{reason}`: `{count}`")
        lines.append("")
        lines.append("### Example Rejected Images")
        for ex in summary["rejected_examples"][:10]:
            lines.append(f"- `{ex['id']}` ({ex['reason']}): `{ex['image_path']}`")
    else:
        lines.append("- None")

    lines.extend(["", "## Manual Fixes", "", "- None", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_full_validation(
    tasks_path: Path,
    report_path: Path,
    validation_md_path: Path,
    *,
    skip_ocr: bool = False,
    export_audit: bool = True,
) -> dict[str, Any]:
    """Run solvability, OCR, CV solver, mutation, and audit export, freezing dataset hash."""
    samples_dir = tasks_path.parent
    rejected_dir = samples_dir / "rejected"
    if rejected_dir.exists():
        shutil.rmtree(rejected_dir)
    items = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rejection_counts: Counter[str] = Counter()
    rejected_examples: list[dict[str, str]] = []
    ocr_recalls: list[float] = []
    solv_passed = 0
    ocr_passed = 0
    ocr_checked = 0

    validated_items: list[dict[str, Any]] = []
    with click.progressbar(items, label="Validating dataset") as bar:
        for item in bar:
            current = item
            passed_item = False
            recall = None
            for attempt in range(6):
                ok_solv, reason = check_solvability(current, samples_dir)
                if not ok_solv:
                    LOGGER.info("rejected %s: %s", current["id"], reason)
                    rejection_counts[str(reason)] += 1
                    rejected_dir.mkdir(parents=True, exist_ok=True)
                    rej_img = rejected_dir / f"{current['id']}_try{attempt}.png"
                    shutil.copy2(samples_dir / current["image_paths"][0], rej_img)
                    rejected_examples.append(
                        {"id": current["id"], "reason": str(reason), "image_path": str(rej_img)}
                    )
                    current = _regenerate_item(current, samples_dir, attempt + 1)
                    continue

                if (
                    not skip_ocr
                    and current["task_type"] not in ("T4", "T5")
                    and not current.get("factors", {}).get("occluded_tip")
                ):
                    ok_ocr, recall, ocr_reason = check_ocr_legibility(current, samples_dir)
                    if not ok_ocr:
                        LOGGER.info("rejected %s: %s", current["id"], ocr_reason)
                        rejection_counts["low_ocr_recall"] += 1
                        rejected_dir.mkdir(parents=True, exist_ok=True)
                        rej_img = rejected_dir / f"{current['id']}_ocr{attempt}.png"
                        shutil.copy2(samples_dir / current["image_paths"][0], rej_img)
                        rejected_examples.append(
                            {
                                "id": current["id"],
                                "reason": str(ocr_reason),
                                "image_path": str(rej_img),
                            }
                        )
                        current = _regenerate_item(current, samples_dir, attempt + 1)
                        continue

                passed_item = True
                break

            if passed_item:
                solv_passed += 1
                if recall is not None:
                    ocr_checked += 1
                    ocr_passed += 1
                    ocr_recalls.append(recall)
            current["validation"] = {
                "solvability": passed_item,
                "ocr_recall": round(recall, 4) if recall is not None else None,
            }
            validated_items.append(current)

    # Persist updated tasks.jsonl after any rejections/regenerations.
    with tasks_path.open("w", encoding="utf-8") as f:
        for item in validated_items:
            f.write(json.dumps(item) + "\n")

    cv_checked = 0
    cv_correct = 0
    for item in validated_items:
        if (
            item["difficulty"] <= 2
            and item["params"].get("scale_type") == "linear"
            and not item.get("factors", {}).get("occluded_tip")
        ):
            cv_checked += 1
            ok_cv, pred_val, abs_err = solve_item_cv(item, samples_dir)
            item["validation"]["cv_pred"] = round(pred_val, 4) if pred_val is not None else None
            item["validation"]["cv_abs_error"] = round(abs_err, 4) if abs_err is not None else None
            item["validation"]["cv_correct"] = ok_cv
            if ok_cv:
                cv_correct += 1

    with tasks_path.open("w", encoding="utf-8") as f:
        for item in validated_items:
            f.write(json.dumps(item) + "\n")

    mutations = run_all_mutation_tests()
    audit_csv_path = None
    if export_audit:
        audit_csv_path = str(
            export_human_audit_csv(validated_items, samples_dir / "audit_sample.csv")
        )

    dataset_hash = compute_dataset_hash(tasks_path, samples_dir)
    all_mutations_ok = all(mutations.values())
    passed = (solv_passed == len(validated_items)) and all_mutations_ok

    summary = {
        "passed": passed,
        "total_items": len(validated_items),
        "solvability_passed": solv_passed,
        "ocr_checked": ocr_checked,
        "ocr_passed": ocr_passed,
        "ocr_mean_recall": (sum(ocr_recalls) / len(ocr_recalls)) if ocr_recalls else None,
        "cv_solver": {
            "checked": cv_checked,
            "correct": cv_correct,
            "agreement": (cv_correct / cv_checked) if cv_checked else 0.0,
        },
        "mutations": mutations,
        "rejection_counts": dict(rejection_counts),
        "rejected_examples": rejected_examples,
        "audit_csv": audit_csv_path,
        "dataset_hash": dataset_hash,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_validation_md(summary, validation_md_path)
    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m gaugebench.validate.audit <audit_sample.csv>")
    print(json.dumps(compute_audit_agreement(Path(sys.argv[1])), indent=2))

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from src.generator import load_dataset
from src.ml_model import (
    run_ml_pipeline,
    train_and_evaluate_demand_model,
    train_and_evaluate_risk_model,
)


def test_ml_pipeline_temporal_split_metrics_and_json_output(tmp_path: Path) -> None:
    bundle = load_dataset("data")
    semesters = bundle.dirty_semesters
    latest = max(semesters, key=lambda s: s.semester_id)

    output_file = tmp_path / "ml_metrics.json"
    report = run_ml_pipeline(semesters, output_path=output_file, seed=42)

    demand = report["demand_model"]
    risk = report["risk_model"]

    # 1. Strict temporal split for both models (no overlap, train strictly earlier than test).
    for model_report in (demand, risk):
        train_sems = model_report["train_semesters"]
        test_sem = model_report["test_semester"]
        assert len(train_sems) >= 1
        assert max(train_sems) < test_sem
        assert test_sem not in set(train_sems)
        assert test_sem == latest.semester_id

    # 2. Demand model metrics and per-course predictions.
    demand_metrics = demand["metrics"]
    assert math.isfinite(demand_metrics["mae"]) and demand_metrics["mae"] >= 0.0
    assert math.isfinite(demand_metrics["rmse"]) and demand_metrics["rmse"] >= 0.0
    assert math.isfinite(demand_metrics["r2"])
    if "precision" in demand_metrics:
        for key in ("precision", "recall", "f1"):
            assert 0.0 <= demand_metrics[key] <= 1.0

    demand_preds = demand["predictions"]
    assert len(demand_preds) == len(latest.courses)
    expected_course_ids = {c.course_id for c in latest.courses}
    assert {p["course_id"] for p in demand_preds} == expected_course_ids
    for pred in demand_preds:
        assert {
            "course_id",
            "course_name",
            "actual_enrollment",
            "predicted_enrollment",
            "capacity",
            "predicted_utilization",
            "high_demand_risk",
        }.issubset(pred.keys())
        assert pred["predicted_enrollment"] >= 0.0
        assert pred["predicted_utilization"] >= 0.0
        assert isinstance(pred["high_demand_risk"], bool)

    # 3. Risk model metrics and per-student predictions.
    risk_metrics = risk["metrics"]
    for key in ("precision", "recall", "f1", "roc_auc"):
        assert risk_metrics[key] is not None
        assert math.isfinite(risk_metrics[key])
        assert 0.0 <= risk_metrics[key] <= 1.0
    assert risk_metrics["roc_auc"] > 0.6

    risk_preds = risk["predictions"]
    assert len(risk_preds) == len(latest.students)
    expected_student_ids = {s.student_id for s in latest.students}
    assert {p["student_id"] for p in risk_preds} == expected_student_ids
    for pred in risk_preds:
        assert {
            "student_id",
            "is_irregular",
            "risk_score",
            "predicted_risk",
            "actual_outcome",
            "total_units",
            "hard_error_count",
            "soft_error_count",
        }.issubset(pred.keys())
        assert 0.0 <= pred["risk_score"] <= 1.0
        assert pred["predicted_risk"] in (0, 1)
        assert pred["actual_outcome"] in (0, 1)

    # 4. Output JSON persistence.
    assert output_file.exists()
    saved = json.loads(output_file.read_text(encoding="utf-8"))
    assert saved["seed"] == 42
    assert saved["demand_model"]["test_semester"] == latest.semester_id
    assert saved["risk_model"]["test_semester"] == latest.semester_id
    assert saved["demand_model"]["metrics"] == demand_metrics
    assert saved["risk_model"]["metrics"] == risk_metrics
    assert len(saved["demand_model"]["top_predictions"]) > 0
    assert len(saved["risk_model"]["top_predictions"]) > 0


def test_risk_model_zero_target_leakage_from_latest_semester() -> None:
    bundle = load_dataset("data")
    semesters_original = bundle.dirty_semesters
    semesters_mutated = copy.deepcopy(semesters_original)

    # Flip every student outcome ONLY in the latest semester.
    latest_mutated = max(semesters_mutated, key=lambda s: s.semester_id)
    latest_mutated.student_outcomes = {
        sid: 1 - outcome for sid, outcome in latest_mutated.student_outcomes.items()
    }

    report_original = train_and_evaluate_risk_model(semesters_original, seed=42)
    report_mutated = train_and_evaluate_risk_model(semesters_mutated, seed=42)

    scores_original = {
        p["student_id"]: p["risk_score"] for p in report_original["predictions"]
    }
    scores_mutated = {
        p["student_id"]: p["risk_score"] for p in report_mutated["predictions"]
    }

    assert scores_original == scores_mutated


def test_demand_model_zero_target_leakage_from_latest_semester() -> None:
    bundle = load_dataset("data")
    semesters_original = bundle.dirty_semesters
    semesters_mutated = copy.deepcopy(semesters_original)

    # Mutate ONLY the latest semester's section enrollments (leaving rooms/capacities intact).
    latest_mutated = max(semesters_mutated, key=lambda s: s.semester_id)
    for sec in latest_mutated.sections:
        sec.student_ids = sec.student_ids[:1]

    report_original = train_and_evaluate_demand_model(semesters_original, seed=42)
    report_mutated = train_and_evaluate_demand_model(semesters_mutated, seed=42)

    preds_original = {
        p["course_id"]: p["predicted_enrollment"] for p in report_original["predictions"]
    }
    preds_mutated = {
        p["course_id"]: p["predicted_enrollment"] for p in report_mutated["predictions"]
    }

    assert preds_original == preds_mutated

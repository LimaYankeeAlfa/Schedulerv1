from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.checker import check_schedule
from src.models import Section, SemesterSchedule

DEMAND_FEATURES: tuple[str, ...] = (
    "prev_enrollment",
    "prev_utilization",
    "prev_capacity",
    "enrollment_trend",
    "rolling_mean_enrollment",
    "year_level",
    "units",
    "requires_lab",
    "prereq_count",
    "semester_id",
)

RISK_FEATURES: tuple[str, ...] = (
    "is_irregular",
    "year_level",
    "completed_count",
    "enrolled_courses",
    "total_units",
    "hard_error_count",
    "soft_error_count",
    "long_gap_count",
    "far_b2b_count",
    "overloaded_days",
    "max_daily_units",
)


def _validate_and_order_semesters(
    semesters: list[SemesterSchedule],
) -> tuple[list[SemesterSchedule], int]:
    if len(semesters) < 2:
        raise ValueError(
            f"At least 2 semesters are required for temporal train/test split, got {len(semesters)}."
        )
    ordered = sorted(semesters, key=lambda s: int(s.semester_id))
    sem_ids = [int(s.semester_id) for s in ordered]
    if len(set(sem_ids)) != len(sem_ids):
        raise ValueError(f"Duplicate semester_id values found: {sem_ids}")
    return ordered, sem_ids[-1]


def _build_demand_dataframe(ordered_semesters: list[SemesterSchedule]) -> pd.DataFrame:
    history_enrollment: dict[str, list[int]] = {}
    history_utilization: dict[str, list[float]] = {}
    history_capacity: dict[str, list[int]] = {}
    rows: list[dict[str, Any]] = []

    for sem_idx, schedule in enumerate(ordered_semesters):
        sem_id = int(schedule.semester_id)
        room_cap = {r.room_id: int(r.capacity) for r in schedule.rooms}

        enrollment_by_course: dict[str, int] = {c.course_id: 0 for c in schedule.courses}
        capacity_by_course: dict[str, int] = {c.course_id: 0 for c in schedule.courses}
        for sec in schedule.sections:
            if sec.course_id in enrollment_by_course:
                enrollment_by_course[sec.course_id] += len(sec.student_ids)
                capacity_by_course[sec.course_id] += room_cap.get(sec.room_id, 0)

        for course in schedule.courses:
            cid = course.course_id
            past_enroll = history_enrollment.get(cid, [])
            past_util = history_utilization.get(cid, [])
            past_cap = history_capacity.get(cid, [])

            prev_enrollment = float(past_enroll[-1]) if past_enroll else 0.0
            prev_utilization = float(past_util[-1]) if past_util else 0.0
            prev_capacity = float(past_cap[-1]) if past_cap else 0.0
            enrollment_trend = (
                float(past_enroll[-1] - past_enroll[-2]) if len(past_enroll) >= 2 else 0.0
            )
            rolling_mean_enrollment = (
                float(np.mean(past_enroll)) if past_enroll else 0.0
            )

            actual_enrollment = int(enrollment_by_course[cid])
            total_capacity = int(capacity_by_course[cid])
            actual_utilization = (
                float(actual_enrollment) / float(total_capacity)
                if total_capacity > 0
                else 0.0
            )

            rows.append(
                {
                    "semester_id": sem_id,
                    "has_lag": sem_idx > 0,
                    "course_id": cid,
                    "course_name": course.name,
                    "prev_enrollment": prev_enrollment,
                    "prev_utilization": prev_utilization,
                    "prev_capacity": prev_capacity,
                    "enrollment_trend": enrollment_trend,
                    "rolling_mean_enrollment": rolling_mean_enrollment,
                    "year_level": int(course.year_level),
                    "units": int(course.units),
                    "requires_lab": int(bool(course.requires_lab)),
                    "prereq_count": int(len(course.prereqs)),
                    "total_capacity": total_capacity,
                    "actual_enrollment": actual_enrollment,
                    "actual_utilization": actual_utilization,
                }
            )

            # Update causal history only after recording this semester's lagged features.
            history_enrollment.setdefault(cid, []).append(actual_enrollment)
            history_utilization.setdefault(cid, []).append(actual_utilization)
            history_capacity.setdefault(cid, []).append(total_capacity)

    return pd.DataFrame(rows)


def train_and_evaluate_demand_model(
    semesters: list[SemesterSchedule],
    seed: int = 42,
    high_demand_threshold: float = 0.85,
) -> dict[str, Any]:
    """Train a temporal course-demand regressor on earlier semesters and evaluate on the latest."""
    ordered, latest_semester_id = _validate_and_order_semesters(semesters)
    df = _build_demand_dataframe(ordered)

    train_mask = df["semester_id"] < latest_semester_id
    if len(ordered) >= 3:
        # Exclude the initial lagless semester when multiple historical semesters exist.
        train_mask = train_mask & df["has_lag"]
    test_mask = df["semester_id"] == latest_semester_id

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    x_train = train_df[list(DEMAND_FEATURES)].to_numpy(dtype=float)
    y_train = train_df["actual_enrollment"].to_numpy(dtype=float)
    x_test = test_df[list(DEMAND_FEATURES)].to_numpy(dtype=float)
    y_test = test_df["actual_enrollment"].to_numpy(dtype=float)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=seed)),
        ]
    )
    pipeline.fit(x_train, y_train)
    raw_preds = pipeline.predict(x_test)
    y_pred = np.maximum(0.0, raw_preds)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred)) if len(y_test) >= 2 else 0.0

    predictions: list[dict[str, Any]] = []
    y_true_high: list[int] = []
    y_pred_high: list[int] = []

    for row, pred_val in zip(test_df.itertuples(index=False), y_pred):
        capacity = int(row.total_capacity)
        actual_enrollment = int(row.actual_enrollment)
        predicted_enrollment = float(pred_val)
        predicted_utilization = (
            predicted_enrollment / float(capacity) if capacity > 0 else 0.0
        )
        actual_utilization = (
            float(actual_enrollment) / float(capacity) if capacity > 0 else 0.0
        )
        high_demand_risk = bool(predicted_utilization >= high_demand_threshold)

        y_true_high.append(int(actual_utilization >= high_demand_threshold))
        y_pred_high.append(int(high_demand_risk))

        predictions.append(
            {
                "course_id": str(row.course_id),
                "course_name": str(row.course_name),
                "actual_enrollment": actual_enrollment,
                "predicted_enrollment": round(predicted_enrollment, 4),
                "capacity": capacity,
                "predicted_utilization": round(predicted_utilization, 4),
                "high_demand_risk": high_demand_risk,
            }
        )

    predictions.sort(key=lambda item: (-item["predicted_utilization"], item["course_id"]))

    metrics: dict[str, float | None] = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }
    if len(set(y_true_high)) == 2:
        metrics["precision"] = float(
            precision_score(y_true_high, y_pred_high, zero_division=0.0)
        )
        metrics["recall"] = float(
            recall_score(y_true_high, y_pred_high, zero_division=0.0)
        )
        metrics["f1"] = float(f1_score(y_true_high, y_pred_high, zero_division=0.0))

    train_semesters = sorted(int(s) for s in train_df["semester_id"].unique().tolist())
    return {
        "model_name": "Ridge",
        "train_semesters": train_semesters,
        "test_semester": int(latest_semester_id),
        "feature_names": list(DEMAND_FEATURES),
        "high_demand_threshold": float(high_demand_threshold),
        "metrics": metrics,
        "predictions": predictions,
    }


def _extract_semester_student_rows(schedule: SemesterSchedule) -> list[dict[str, Any]]:
    sem_id = int(schedule.semester_id)
    course_by_id = {c.course_id: c for c in schedule.courses}
    detected = check_schedule(schedule)

    hard_counts: dict[str, int] = {}
    soft_counts: dict[str, int] = {}
    long_gap_counts: dict[str, int] = {}
    far_b2b_counts: dict[str, int] = {}
    overloaded_day_counts: dict[str, int] = {}

    for err in detected:
        sid = err.entity_id
        if err.severity == "hard":
            hard_counts[sid] = hard_counts.get(sid, 0) + 1
        elif err.severity == "soft":
            soft_counts[sid] = soft_counts.get(sid, 0) + 1

        if err.category == "long_empty_gap":
            long_gap_counts[sid] = long_gap_counts.get(sid, 0) + 1
        elif err.category == "far_apart_back_to_back":
            far_b2b_counts[sid] = far_b2b_counts.get(sid, 0) + 1
        elif err.category == "excessive_daily_units":
            overloaded_day_counts[sid] = overloaded_day_counts.get(sid, 0) + 1

    sections_by_student: dict[str, list[Section]] = {s.student_id: [] for s in schedule.students}
    for sec in schedule.sections:
        for sid in sec.student_ids:
            if sid in sections_by_student:
                sections_by_student[sid].append(sec)

    rows: list[dict[str, Any]] = []
    for student in schedule.students:
        sid = student.student_id
        enrolled = sections_by_student[sid]
        total_units = sum(int(course_by_id[s.course_id].units) for s in enrolled)

        units_by_day: dict[str, int] = {}
        for sec in enrolled:
            units_by_day[sec.day] = units_by_day.get(sec.day, 0) + int(
                course_by_id[sec.course_id].units
            )
        max_daily_units = max(units_by_day.values()) if units_by_day else 0

        rows.append(
            {
                "semester_id": sem_id,
                "student_id": sid,
                "is_irregular": int(bool(student.is_irregular)),
                "year_level": int(student.year_level),
                "completed_count": int(len(student.completed_courses)),
                "enrolled_courses": int(len(enrolled)),
                "total_units": int(total_units),
                "hard_error_count": int(hard_counts.get(sid, 0)),
                "soft_error_count": int(soft_counts.get(sid, 0)),
                "long_gap_count": int(long_gap_counts.get(sid, 0)),
                "far_b2b_count": int(far_b2b_counts.get(sid, 0)),
                "overloaded_days": int(overloaded_day_counts.get(sid, 0)),
                "max_daily_units": int(max_daily_units),
                "actual_outcome": int(schedule.student_outcomes.get(sid, 0)),
            }
        )

    return rows


def train_and_evaluate_risk_model(
    semesters: list[SemesterSchedule],
    seed: int = 42,
    risk_threshold: float = 0.5,
) -> dict[str, Any]:
    """Train a temporal student drop/delay risk classifier on earlier semesters and evaluate on the latest."""
    ordered, latest_semester_id = _validate_and_order_semesters(semesters)

    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for schedule in ordered:
        sem_rows = _extract_semester_student_rows(schedule)
        if int(schedule.semester_id) < latest_semester_id:
            train_rows.extend(sem_rows)
        else:
            test_rows.extend(sem_rows)

    train_df = pd.DataFrame(train_rows)
    test_df = pd.DataFrame(test_rows)

    x_train = train_df[list(RISK_FEATURES)].to_numpy(dtype=float)
    y_train = train_df["actual_outcome"].to_numpy(dtype=int)
    x_test = test_df[list(RISK_FEATURES)].to_numpy(dtype=float)
    y_test = test_df["actual_outcome"].to_numpy(dtype=int)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    alpha=10.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    y_prob = pipeline.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= risk_threshold).astype(int)

    precision = float(precision_score(y_test, y_pred, zero_division=0.0))
    recall = float(recall_score(y_test, y_pred, zero_division=0.0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0.0))
    roc_auc = (
        float(roc_auc_score(y_test, y_prob)) if len(set(y_test.tolist())) == 2 else None
    )

    predictions: list[dict[str, Any]] = []
    for row, prob, pred in zip(test_df.itertuples(index=False), y_prob, y_pred):
        predictions.append(
            {
                "student_id": str(row.student_id),
                "is_irregular": bool(row.is_irregular),
                "risk_score": round(float(prob), 6),
                "predicted_risk": int(pred),
                "actual_outcome": int(row.actual_outcome),
                "total_units": int(row.total_units),
                "hard_error_count": int(row.hard_error_count),
                "soft_error_count": int(row.soft_error_count),
            }
        )

    predictions.sort(key=lambda item: (-item["risk_score"], item["student_id"]))

    train_semesters = sorted(int(s) for s in train_df["semester_id"].unique().tolist())
    return {
        "model_name": "LogisticRegression",
        "train_semesters": train_semesters,
        "test_semester": int(latest_semester_id),
        "feature_names": list(RISK_FEATURES),
        "risk_threshold": float(risk_threshold),
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
        },
        "predictions": predictions,
    }


def run_ml_pipeline(
    semesters: list[SemesterSchedule],
    output_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run both temporal ML pipelines and optionally persist metrics + top predictions JSON."""
    demand_report = train_and_evaluate_demand_model(semesters, seed=seed)
    risk_report = train_and_evaluate_risk_model(semesters, seed=seed)

    combined: dict[str, Any] = {
        "seed": int(seed),
        "demand_model": demand_report,
        "risk_model": risk_report,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        persisted_payload = {
            "seed": int(seed),
            "demand_model": {
                "model_name": demand_report["model_name"],
                "train_semesters": demand_report["train_semesters"],
                "test_semester": demand_report["test_semester"],
                "metrics": demand_report["metrics"],
                "top_predictions": demand_report["predictions"][:10],
            },
            "risk_model": {
                "model_name": risk_report["model_name"],
                "train_semesters": risk_report["train_semesters"],
                "test_semester": risk_report["test_semester"],
                "metrics": risk_report["metrics"],
                "top_predictions": risk_report["predictions"][:20],
            },
        }
        out_file.write_text(json.dumps(persisted_payload, indent=2) + "\n", encoding="utf-8")

    return combined

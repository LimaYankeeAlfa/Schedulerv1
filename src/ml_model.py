from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.checker import check_schedule
from src.models import Section, SemesterSchedule

DEMAND_FEATURES: tuple[str, ...] = (
    "prev_enrollment", "prev_utilization", "prev_capacity", "enrollment_trend",
    "rolling_mean_enrollment", "year_level", "units", "requires_lab", "prereq_count", "semester_id",
)
RISK_FEATURES: tuple[str, ...] = (
    "is_irregular", "year_level", "completed_count", "enrolled_courses", "total_units",
    "hard_error_count", "soft_error_count", "long_gap_count", "far_b2b_count", "overloaded_days", "max_daily_units",
)


def _clf_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0.0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0.0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0.0)),
    }


def _validate_and_order_semesters(semesters: list[SemesterSchedule]) -> tuple[list[SemesterSchedule], int]:
    if len(semesters) < 2:
        raise ValueError(f"At least 2 semesters are required for temporal train/test split, got {len(semesters)}.")
    ordered = sorted(semesters, key=lambda s: int(s.semester_id))
    sem_ids = [int(s.semester_id) for s in ordered]
    if len(set(sem_ids)) != len(sem_ids):
        raise ValueError(f"Duplicate semester_id values found: {sem_ids}")
    return ordered, sem_ids[-1]


def _build_demand_dataframe(ordered_semesters: list[SemesterSchedule]) -> pd.DataFrame:
    # Causal per-course history: (actual_enrollment, actual_utilization, total_capacity)
    history: dict[str, list[tuple[int, float, int]]] = {}
    rows: list[dict[str, Any]] = []
    for sem_idx, schedule in enumerate(ordered_semesters):
        sem_id = int(schedule.semester_id)
        room_cap = {r.room_id: int(r.capacity) for r in schedule.rooms}
        enroll_by_c, cap_by_c = Counter(), Counter()
        for sec in schedule.sections:
            enroll_by_c[sec.course_id] += len(sec.student_ids)
            cap_by_c[sec.course_id] += room_cap.get(sec.room_id, 0)
        for course in schedule.courses:
            cid = course.course_id
            past = history.get(cid, [])
            prev_e, prev_u, prev_c = (float(past[-1][0]), float(past[-1][1]), float(past[-1][2])) if past else (0.0, 0.0, 0.0)
            trend = float(past[-1][0] - past[-2][0]) if len(past) >= 2 else 0.0
            rolling_mean = float(np.mean([h[0] for h in past])) if past else 0.0
            actual_e, total_c = int(enroll_by_c[cid]), int(cap_by_c[cid])
            actual_u = float(actual_e) / float(total_c) if total_c > 0 else 0.0
            rows.append({
                "semester_id": sem_id, "has_lag": sem_idx > 0, "course_id": cid, "course_name": course.name,
                "prev_enrollment": prev_e, "prev_utilization": prev_u, "prev_capacity": prev_c,
                "enrollment_trend": trend, "rolling_mean_enrollment": rolling_mean,
                "year_level": int(course.year_level), "units": int(course.units),
                "requires_lab": int(bool(course.requires_lab)), "prereq_count": len(course.prereqs),
                "total_capacity": total_c, "actual_enrollment": actual_e, "actual_utilization": actual_u,
            })
            # Update causal history strictly after recording this semester's lagged features.
            history.setdefault(cid, []).append((actual_e, actual_u, total_c))
    return pd.DataFrame(rows)


def train_and_evaluate_demand_model(
    semesters: list[SemesterSchedule], seed: int = 42, high_demand_threshold: float = 0.85,
) -> dict[str, Any]:
    """Train a temporal course-demand regressor on earlier semesters and evaluate on the latest."""
    ordered, latest_id = _validate_and_order_semesters(semesters)
    df = _build_demand_dataframe(ordered)
    train_mask = (df["semester_id"] < latest_id) & (df["has_lag"] if len(ordered) >= 3 else True)
    train_df, test_df = df.loc[train_mask].copy(), df.loc[df["semester_id"] == latest_id].copy()

    feats = list(DEMAND_FEATURES)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=seed))])
    pipe.fit(train_df[feats].to_numpy(dtype=float), train_df["actual_enrollment"].to_numpy(dtype=float))
    y_test = test_df["actual_enrollment"].to_numpy(dtype=float)
    y_pred = np.maximum(0.0, pipe.predict(test_df[feats].to_numpy(dtype=float)))

    predictions, y_true_high, y_pred_high = [], [], []
    for row, pred_val in zip(test_df.itertuples(index=False), y_pred):
        cap, actual, pred_f = int(row.total_capacity), int(row.actual_enrollment), float(pred_val)
        pred_u = pred_f / float(cap) if cap > 0 else 0.0
        actual_u = float(actual) / float(cap) if cap > 0 else 0.0
        high_risk = bool(pred_u >= high_demand_threshold)
        y_true_high.append(int(actual_u >= high_demand_threshold))
        y_pred_high.append(int(high_risk))
        predictions.append({
            "course_id": str(row.course_id), "course_name": str(row.course_name),
            "actual_enrollment": actual, "predicted_enrollment": round(pred_f, 4),
            "capacity": cap, "predicted_utilization": round(pred_u, 4), "high_demand_risk": high_risk,
        })
    predictions.sort(key=lambda x: (-x["predicted_utilization"], x["course_id"]))

    metrics: dict[str, float | None] = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)) if len(y_test) >= 2 else 0.0,
    }
    if len(set(y_true_high)) == 2:
        metrics.update(_clf_metrics(y_true_high, y_pred_high))
    return {
        "model_name": "Ridge",
        "train_semesters": sorted(int(s) for s in train_df["semester_id"].unique().tolist()),
        "test_semester": int(latest_id), "feature_names": feats,
        "high_demand_threshold": float(high_demand_threshold), "metrics": metrics, "predictions": predictions,
    }


def _extract_semester_student_rows(schedule: SemesterSchedule) -> list[dict[str, Any]]:
    sem_id = int(schedule.semester_id)
    course_units = {c.course_id: int(c.units) for c in schedule.courses}
    detected = check_schedule(schedule)
    sev_c = Counter((e.entity_id, e.severity) for e in detected)
    cat_c = Counter((e.entity_id, e.category) for e in detected)
    secs_by_stu: dict[str, list[Section]] = {s.student_id: [] for s in schedule.students}
    for sec in schedule.sections:
        for sid in sec.student_ids:
            if sid in secs_by_stu:
                secs_by_stu[sid].append(sec)

    rows: list[dict[str, Any]] = []
    for st in schedule.students:
        sid, enrolled = st.student_id, secs_by_stu[st.student_id]
        units_by_day: Counter[str] = Counter()
        for sec in enrolled:
            units_by_day[sec.day] += course_units[sec.course_id]
        rows.append({
            "semester_id": sem_id, "student_id": sid, "is_irregular": int(bool(st.is_irregular)),
            "year_level": int(st.year_level), "completed_count": len(st.completed_courses),
            "enrolled_courses": len(enrolled), "total_units": sum(units_by_day.values()),
            "hard_error_count": sev_c[(sid, "hard")], "soft_error_count": sev_c[(sid, "soft")],
            "long_gap_count": cat_c[(sid, "long_empty_gap")], "far_b2b_count": cat_c[(sid, "far_apart_back_to_back")],
            "overloaded_days": cat_c[(sid, "excessive_daily_units")],
            "max_daily_units": max(units_by_day.values(), default=0),
            "actual_outcome": int(schedule.student_outcomes.get(sid, 0)),
        })
    return rows


def train_and_evaluate_risk_model(
    semesters: list[SemesterSchedule], seed: int = 42, risk_threshold: float = 0.5,
) -> dict[str, Any]:
    """Train a temporal student drop/delay risk classifier on earlier semesters and evaluate on the latest."""
    ordered, latest_id = _validate_and_order_semesters(semesters)
    train_df = pd.DataFrame([r for s in ordered if int(s.semester_id) < latest_id for r in _extract_semester_student_rows(s)])
    test_df = pd.DataFrame([r for s in ordered if int(s.semester_id) == latest_id for r in _extract_semester_student_rows(s)])

    feats = list(RISK_FEATURES)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(alpha=10.0, max_iter=1000, class_weight="balanced", random_state=seed)),
    ])
    pipe.fit(train_df[feats].to_numpy(dtype=float), train_df["actual_outcome"].to_numpy(dtype=int))
    y_test = test_df["actual_outcome"].to_numpy(dtype=int)
    y_prob = pipe.predict_proba(test_df[feats].to_numpy(dtype=float))[:, 1]
    y_pred = (y_prob >= risk_threshold).astype(int)

    predictions = sorted(
        (
            {
                "student_id": str(r.student_id), "is_irregular": bool(r.is_irregular),
                "risk_score": round(float(prob), 6), "predicted_risk": int(pred),
                "actual_outcome": int(r.actual_outcome), "total_units": int(r.total_units),
                "hard_error_count": int(r.hard_error_count), "soft_error_count": int(r.soft_error_count),
            }
            for r, prob, pred in zip(test_df.itertuples(index=False), y_prob, y_pred)
        ),
        key=lambda x: (-x["risk_score"], x["student_id"]),
    )
    roc_auc = float(roc_auc_score(y_test, y_prob)) if len(set(y_test.tolist())) == 2 else None
    return {
        "model_name": "LogisticRegression",
        "train_semesters": sorted(int(s) for s in train_df["semester_id"].unique().tolist()),
        "test_semester": int(latest_id), "feature_names": feats, "risk_threshold": float(risk_threshold),
        "metrics": {**_clf_metrics(y_test, y_pred), "roc_auc": roc_auc}, "predictions": predictions,
    }


def run_ml_pipeline(
    semesters: list[SemesterSchedule], output_path: str | Path | None = None, seed: int = 42,
) -> dict[str, Any]:
    """Run both temporal ML pipelines and optionally persist metrics + top predictions JSON."""
    demand_rep = train_and_evaluate_demand_model(semesters, seed=seed)
    risk_rep = train_and_evaluate_risk_model(semesters, seed=seed)
    combined: dict[str, Any] = {"seed": int(seed), "demand_model": demand_rep, "risk_model": risk_rep}
    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        persisted = {
            "seed": int(seed),
            **{
                k: {
                    "model_name": rep["model_name"], "train_semesters": rep["train_semesters"],
                    "test_semester": rep["test_semester"], "metrics": rep["metrics"], "top_predictions": rep["predictions"][:n],
                }
                for k, rep, n in (("demand_model", demand_rep, 10), ("risk_model", risk_rep, 20))
            },
        }
        out_file.write_text(json.dumps(persisted, indent=2) + "\n", encoding="utf-8")
    return combined

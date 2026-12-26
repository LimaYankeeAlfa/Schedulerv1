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
    "has_hard_error", "has_long_gap", "has_far_b2b", "has_overloaded_day", "lab_course_count", "total_gap_hours",
)
RISK_FEATURE_LABELS: dict[str, str] = {
    "is_irregular": "Irregular Student Standing",
    "year_level": "Year Level",
    "completed_count": "Completed Courses",
    "enrolled_courses": "Enrolled Classes",
    "total_units": "Total Enrolled Units",
    "hard_error_count": "Urgent Schedule Conflicts",
    "soft_error_count": "Comfort Warnings",
    "long_gap_count": "Long Empty Wait Gaps",
    "far_b2b_count": "Far Back-to-Back Walks",
    "overloaded_days": "Overloaded Study Days",
    "max_daily_units": "Peak Daily Unit Load",
    "has_hard_error": "Has Any Urgent Conflict",
    "has_long_gap": "Has Long Daily Wait",
    "has_far_b2b": "Has Far Back-to-Back Walk",
    "has_overloaded_day": "Has Heavy Daily Unit Load",
    "lab_course_count": "Lab Classes Taken",
    "total_gap_hours": "Weekly Idle Gap Hours",
}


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
    if train_df.empty or test_df.empty:
        raise ValueError("Insufficient course rows across semesters to train and evaluate the demand model.")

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
    course_lab = {c.course_id: bool(c.requires_lab) for c in schedule.courses}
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
        by_day_slots: dict[str, list[tuple[int, int]]] = {}
        lab_cnt = 0
        for sec in enrolled:
            units_by_day[sec.day] += course_units.get(sec.course_id, 0)
            by_day_slots.setdefault(sec.day, []).append((int(sec.start_hour), int(sec.end_hour)))
            if course_lab.get(sec.course_id, False):
                lab_cnt += 1
        total_gap_h = 0
        for slots in by_day_slots.values():
            ordered_s = sorted(slots)
            for (_, e1), (s2, _) in zip(ordered_s, ordered_s[1:]):
                if s2 > e1:
                    total_gap_h += s2 - e1
        hc, lg, fb, od = sev_c[(sid, "hard")], cat_c[(sid, "long_empty_gap")], cat_c[(sid, "far_apart_back_to_back")], cat_c[(sid, "excessive_daily_units")]
        rows.append({
            "semester_id": sem_id, "student_id": sid, "is_irregular": int(bool(st.is_irregular)),
            "year_level": int(st.year_level), "completed_count": len(st.completed_courses),
            "enrolled_courses": len(enrolled), "total_units": sum(units_by_day.values()),
            "hard_error_count": hc, "soft_error_count": sev_c[(sid, "soft")],
            "long_gap_count": lg, "far_b2b_count": fb, "overloaded_days": od,
            "max_daily_units": max(units_by_day.values(), default=0),
            "has_hard_error": int(hc > 0), "has_long_gap": int(lg > 0),
            "has_far_b2b": int(fb > 0), "has_overloaded_day": int(od > 0),
            "lab_course_count": lab_cnt, "total_gap_hours": total_gap_h,
            "actual_outcome": int(schedule.student_outcomes.get(sid, 0)),
        })
    return rows


def train_and_evaluate_risk_model(
    semesters: list[SemesterSchedule], seed: int = 42, risk_threshold: float | None = None,
) -> dict[str, Any]:
    """Train a temporal student drop/delay risk classifier on earlier semesters and evaluate on the latest."""
    ordered, latest_id = _validate_and_order_semesters(semesters)
    train_df = pd.DataFrame([r for s in ordered if int(s.semester_id) < latest_id for r in _extract_semester_student_rows(s)])
    test_df = pd.DataFrame([r for s in ordered if int(s.semester_id) == latest_id for r in _extract_semester_student_rows(s)])
    if train_df.empty or test_df.empty:
        raise ValueError("Insufficient student records across semesters to train and evaluate the risk model.")

    feats = list(RISK_FEATURES)
    y_train = train_df["actual_outcome"].to_numpy(dtype=int)
    y_test = test_df["actual_outcome"].to_numpy(dtype=int)
    unique_classes = sorted(set(y_train.tolist()))
    feature_drivers: list[dict[str, Any]] = []
    chosen_threshold = 0.5 if risk_threshold is None else float(risk_threshold)

    if len(unique_classes) < 2:
        prior_prob = float(unique_classes[0]) if unique_classes else 0.0
        y_prob = np.full(len(test_df), prior_prob, dtype=float)
    else:
        import inspect
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        lr_kwargs: dict[str, Any] = {"max_iter": 1000, "class_weight": "balanced", "random_state": seed}
        if "alpha" in lr_params:
            lr_kwargs["alpha"] = 25.0
        else:
            lr_kwargs["C"] = 0.04
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**lr_kwargs)),
        ])
        x_train = train_df[feats].to_numpy(dtype=float)
        pipe.fit(x_train, y_train)
        if risk_threshold is None:
            # Tune decision threshold strictly on training probabilities (zero test leakage)
            tr_probs = pipe.predict_proba(x_train)[:, 1]
            best_th, best_f1 = 0.5, -1.0
            for cand_th in np.linspace(0.35, 0.75, 17):
                f1_val = float(f1_score(y_train, (tr_probs >= cand_th).astype(int), zero_division=0.0))
                if f1_val > best_f1:
                    best_f1, best_th = f1_val, float(cand_th)
            chosen_threshold = round(best_th, 3)

        coefs = pipe.named_steps["model"].coef_[0]
        max_abs = float(np.max(np.abs(coefs))) or 1.0
        feature_drivers = sorted(
            [
                {
                    "feature": f,
                    "label": RISK_FEATURE_LABELS.get(f, f.replace("_", " ").title()),
                    "weight": round(float(c), 4),
                    "importance_pct": round(abs(float(c)) / max_abs * 100.0, 1),
                    "direction": "Increases Risk" if float(c) >= 0 else "Protective",
                }
                for f, c in zip(feats, coefs)
            ],
            key=lambda d: (-d["importance_pct"], d["feature"]),
        )[:6]
        y_prob = pipe.predict_proba(test_df[feats].to_numpy(dtype=float))[:, 1]
    y_pred = (y_prob >= chosen_threshold).astype(int)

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
        "test_semester": int(latest_id), "feature_names": feats, "risk_threshold": float(chosen_threshold),
        "feature_drivers": feature_drivers,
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
        from src.config import atomic_write_text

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
        atomic_write_text(output_path, json.dumps(persisted, indent=2) + "\n")
    return combined

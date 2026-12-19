from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

# Ensure repo root is on sys.path when invoked via `streamlit run src/dashboard.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.checker import check_schedule, summarize_schedule_metrics
from src.generator import generate_dataset, load_dataset
from src.ml_model import run_ml_pipeline
from src.models import DAYS, DatasetBundle, HOURS, SemesterSchedule
from src.optimizer import OptimizationResult, optimize_schedule

ERROR_COLUMNS: list[str] = [
    "severity",
    "category",
    "entity_id",
    "section_ids",
    "details",
]

DEMAND_COLUMNS: list[str] = [
    "course_id",
    "course_name",
    "predicted_enrollment",
    "capacity",
    "predicted_utilization",
    "high_demand_risk",
    "actual_enrollment",
]

RISK_COLUMNS: list[str] = [
    "student_id",
    "is_irregular",
    "risk_score",
    "predicted_risk",
    "total_units",
    "hard_error_count",
    "soft_error_count",
]

SUMMARY_METRICS_ORDER: tuple[str, ...] = (
    "hard_error_count",
    "soft_error_count",
    "avg_gap_hours",
    "overloaded_student_days",
    "far_back_to_back_count",
    "room_utilization",
)

CHANGES_COLUMNS: list[str] = [
    "change_type",
    "section_id",
    "course_id",
    "before",
    "after",
    "details",
]


def build_errors_dataframe(schedule: SemesterSchedule) -> pd.DataFrame:
    """Return a sorted table of detected hard and soft errors for a semester."""
    detected = check_schedule(schedule)
    if not detected:
        return pd.DataFrame(columns=ERROR_COLUMNS)

    severity_rank = {"hard": 0, "soft": 1}
    ordered = sorted(
        detected,
        key=lambda e: (
            severity_rank.get(e.severity, 2),
            e.category,
            e.entity_id,
            tuple(e.section_ids),
        ),
    )
    rows = [
        {
            "severity": err.severity,
            "category": err.category,
            "entity_id": err.entity_id,
            "section_ids": ", ".join(err.section_ids),
            "details": err.details,
        }
        for err in ordered
    ]
    return pd.DataFrame(rows, columns=ERROR_COLUMNS)


def build_utilization_and_peak_figures(
    schedule: SemesterSchedule,
) -> tuple[go.Figure, go.Figure]:
    """Build Plotly room-utilization bar chart and DAYS x HOURS peak-load heatmap."""
    total_slots_per_room = len(DAYS) * len(HOURS)
    occupied_by_room: dict[str, set[tuple[str, int]]] = {
        room.room_id: set() for room in schedule.rooms
    }
    peak_counts: dict[tuple[str, int], int] = {
        (day, hour): 0 for day in DAYS for hour in HOURS
    }

    for sec in schedule.sections:
        for hour in range(sec.start_hour, sec.end_hour):
            if sec.room_id in occupied_by_room:
                occupied_by_room[sec.room_id].add((sec.day, hour))
            if (sec.day, hour) in peak_counts:
                peak_counts[(sec.day, hour)] += 1

    room_rows: list[dict[str, Any]] = []
    for room in schedule.rooms:
        occ_hours = len(occupied_by_room[room.room_id])
        util_pct = (
            (100.0 * occ_hours / total_slots_per_room)
            if total_slots_per_room > 0
            else 0.0
        )
        room_rows.append(
            {
                "room_id": room.room_id,
                "building": room.building,
                "capacity": room.capacity,
                "room_type": "Lab" if room.is_lab else "Lecture",
                "occupied_hours": occ_hours,
                "utilization_pct": round(util_pct, 2),
            }
        )
    room_rows.sort(key=lambda r: (-r["utilization_pct"], r["building"], r["room_id"]))

    util_fig = go.Figure()
    buildings = sorted({r["building"] for r in room_rows})
    for bldg in buildings:
        subset = [r for r in room_rows if r["building"] == bldg]
        util_fig.add_trace(
            go.Bar(
                name=bldg,
                x=[r["room_id"] for r in subset],
                y=[r["utilization_pct"] for r in subset],
                customdata=[
                    [r["room_type"], r["capacity"], r["occupied_hours"], total_slots_per_room]
                    for r in subset
                ],
                hovertemplate=(
                    "<b>%{x}</b> (" + bldg + ")<br>"
                    "Type: %{customdata[0]} | Cap: %{customdata[1]}<br>"
                    "Occupied: %{customdata[2]}/%{customdata[3]} hrs (%{y:.1f}%)"
                    "<extra></extra>"
                ),
            )
        )
    util_fig.update_layout(
        title=f"Room Utilization (%) — Semester {schedule.semester_id}",
        xaxis_title="Room",
        yaxis_title="Utilization (%)",
        yaxis=dict(range=[0, 105]),
        barmode="group",
        legend_title="Building",
        margin=dict(l=40, r=20, t=50, b=60),
    )

    hour_labels = [f"{h:02d}:00" for h in HOURS]
    z_matrix = [
        [peak_counts[(day, hour)] for hour in HOURS]
        for day in DAYS
    ]
    peak_fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=hour_labels,
            y=list(DAYS),
            colorscale="YlOrRd",
            text=z_matrix,
            texttemplate="%{text}",
            hovertemplate=(
                "Day: %{y}<br>Hour: %{x}<br>Active Sections: %{z}<extra></extra>"
            ),
            colorbar=dict(title="Sections"),
        )
    )
    peak_fig.update_layout(
        title=f"Peak Class Hours (Active Sections) — Semester {schedule.semester_id}",
        xaxis_title="Hour of Day",
        yaxis_title="Day of Week",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=50, r=20, t=50, b=50),
    )

    return util_fig, peak_fig


def build_ml_risk_dataframes(
    semesters: list[SemesterSchedule],
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run temporal ML models and return demand DataFrame, student risk DataFrame, and metrics."""
    report = run_ml_pipeline(semesters, output_path=None, seed=seed)
    demand_report = report["demand_model"]
    risk_report = report["risk_model"]

    demand_preds = demand_report.get("predictions", [])
    demand_df = (
        pd.DataFrame(demand_preds)[DEMAND_COLUMNS]
        if demand_preds
        else pd.DataFrame(columns=DEMAND_COLUMNS)
    )

    risk_preds = risk_report.get("predictions", [])
    risk_df = (
        pd.DataFrame(risk_preds)[RISK_COLUMNS]
        if risk_preds
        else pd.DataFrame(columns=RISK_COLUMNS)
    )

    metadata: dict[str, Any] = {
        "seed": int(seed),
        "demand_model_name": demand_report["model_name"],
        "risk_model_name": risk_report["model_name"],
        "train_semesters": list(demand_report["train_semesters"]),
        "test_semester": int(demand_report["test_semester"]),
        "high_demand_threshold": float(demand_report["high_demand_threshold"]),
        "risk_threshold": float(risk_report["risk_threshold"]),
        "demand_metrics": dict(demand_report["metrics"]),
        "risk_metrics": dict(risk_report["metrics"]),
    }
    return demand_df, risk_df, metadata


def build_before_after_view(
    dirty_schedule: SemesterSchedule,
    opt_result: OptimizationResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build before-vs-after metrics comparison and schedule changes DataFrames."""
    before = opt_result.before_metrics or summarize_schedule_metrics(dirty_schedule)
    after = opt_result.after_metrics or summarize_schedule_metrics(
        opt_result.optimized_schedule
    )

    summary_rows: list[dict[str, Any]] = []
    for metric in SUMMARY_METRICS_ORDER:
        b_val = float(before.get(metric, 0.0))
        a_val = float(after.get(metric, 0.0))
        summary_rows.append(
            {
                "metric": metric,
                "before": round(b_val, 4),
                "after": round(a_val, 4),
                "delta": round(a_val - b_val, 4),
            }
        )
    summary_df = pd.DataFrame(summary_rows, columns=["metric", "before", "after", "delta"])

    change_rows: list[dict[str, Any]] = []
    for mv in opt_result.moved_sections:
        before_slot = (
            f"{mv['from_day']} {mv['from_start_hour']:02d}:00-{mv['from_end_hour']:02d}:00 "
            f"@ {mv['from_room_id']}"
        )
        after_slot = (
            f"{mv['to_day']} {mv['to_start_hour']:02d}:00-{mv['to_end_hour']:02d}:00 "
            f"@ {mv['to_room_id']}"
        )
        change_rows.append(
            {
                "change_type": "section_moved",
                "section_id": mv["section_id"],
                "course_id": mv["course_id"],
                "before": before_slot,
                "after": after_slot,
                "details": f"Reassigned from {before_slot} to {after_slot}",
            }
        )

    for drop in opt_result.dropped_enrollments:
        change_rows.append(
            {
                "change_type": "enrollment_dropped",
                "section_id": drop["section_id"],
                "course_id": drop["course_id"],
                "before": f"Enrolled ({drop['student_id']})",
                "after": "Dropped",
                "details": (
                    f"Student {drop['student_id']} removed due to missing prereqs: "
                    f"{drop['missing_prereqs']}"
                ),
            }
        )

    changes_df = (
        pd.DataFrame(change_rows, columns=CHANGES_COLUMNS)
        if change_rows
        else pd.DataFrame(columns=CHANGES_COLUMNS)
    )
    return summary_df, changes_df


@st.cache_data(show_spinner="Loading dataset...")
def _load_saved_bundle(data_dir: str) -> DatasetBundle:
    return load_dataset(data_dir)


@st.cache_data(show_spinner="Generating synthetic cohort...")
def _generate_cohort_bundle(
    seed: int,
    num_semesters: int,
    num_students: int,
    irregular_ratio: float,
) -> DatasetBundle:
    return generate_dataset(
        seed=seed,
        num_semesters=num_semesters,
        num_students=num_students,
        irregular_ratio=irregular_ratio,
    )


@st.cache_data(show_spinner="Running temporal ML models...")
def _cached_ml_results(
    source_key: str,
    variant: str,
    seed: int,
    num_semesters: int,
    num_students: int,
    irregular_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    bundle = (
        _load_saved_bundle(str(_REPO_ROOT / "data"))
        if source_key == "saved"
        else _generate_cohort_bundle(seed, num_semesters, num_students, irregular_ratio)
    )
    semesters = bundle.dirty_semesters if variant == "Dirty" else bundle.clean_semesters
    return build_ml_risk_dataframes(semesters, seed=seed)


@st.cache_data(show_spinner="Optimizing schedule with CP-SAT...")
def _cached_optimize(
    source_key: str,
    variant: str,
    semester_idx: int,
    seed: int,
    num_semesters: int,
    num_students: int,
    irregular_ratio: float,
    time_limit_seconds: float,
) -> tuple[OptimizationResult, pd.DataFrame, pd.DataFrame]:
    bundle = (
        _load_saved_bundle(str(_REPO_ROOT / "data"))
        if source_key == "saved"
        else _generate_cohort_bundle(seed, num_semesters, num_students, irregular_ratio)
    )
    semesters = bundle.dirty_semesters if variant == "Dirty" else bundle.clean_semesters
    target_schedule = semesters[semester_idx]
    opt_result = optimize_schedule(
        target_schedule,
        time_limit_seconds=time_limit_seconds,
        seed=seed,
    )
    summary_df, changes_df = build_before_after_view(target_schedule, opt_result)
    return opt_result, summary_df, changes_df


def main() -> None:
    st.set_page_config(
        page_title="University Schedule Audit & Optimizer",
        layout="wide",
    )
    st.title("University Schedule Audit, ML Risk & CP-SAT Optimizer")

    with st.sidebar:
        st.header("Dataset & Controls")
        data_source = st.radio(
            "Dataset Source",
            options=["Saved Dataset (data/)", "Generate Synthetic Cohort"],
            index=0,
        )

        if data_source == "Saved Dataset (data/)":
            source_key = "saved"
            bundle = _load_saved_bundle(str(_REPO_ROOT / "data"))
            seed = int(bundle.seed)
            num_semesters = len(bundle.dirty_semesters)
            num_students = len(bundle.dirty_semesters[0].students)
            irregular_ratio = sum(
                1 for s in bundle.dirty_semesters[0].students if s.is_irregular
            ) / max(1, num_students)
            st.caption(
                f"Loaded `data/` (seed={seed}, semesters={num_semesters}, students={num_students})"
            )
        else:
            source_key = "synthetic"
            seed = int(st.number_input("Random Seed", min_value=1, max_value=99999, value=42))
            num_semesters = int(st.slider("Semesters", min_value=6, max_value=8, value=6))
            num_students = int(st.slider("Students", min_value=100, max_value=400, value=200, step=50))
            irregular_ratio = float(
                st.slider("Irregular Ratio", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
            )
            bundle = _generate_cohort_bundle(seed, num_semesters, num_students, irregular_ratio)

        variant = st.radio("Schedule Variant", options=["Dirty", "Clean"], index=0)
        semesters = bundle.dirty_semesters if variant == "Dirty" else bundle.clean_semesters
        semester_ids = [s.semester_id for s in semesters]
        selected_sem_id = st.selectbox(
            "Semester",
            options=semester_ids,
            index=len(semester_ids) - 1,
        )
        semester_idx = semester_ids.index(selected_sem_id)
        schedule = semesters[semester_idx]

        st.divider()
        st.subheader("Optimizer Settings")
        time_limit = float(
            st.slider("Solver Time Limit (s)", min_value=2.0, max_value=20.0, value=10.0, step=1.0)
        )
        run_opt_clicked = st.button("Run CP-SAT Optimizer", type="primary")

    metrics = summarize_schedule_metrics(schedule)
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("Hard Errors", metrics["hard_error_count"])
    kpi2.metric("Soft Errors", metrics["soft_error_count"])
    kpi3.metric("Room Utilization", f"{metrics['room_utilization'] * 100:.1f}%")
    kpi4.metric("Avg Daily Gap (hrs)", f"{metrics['avg_gap_hours']:.2f}")
    kpi5.metric("Sections / Students", f"{len(schedule.sections)} / {len(schedule.students)}")

    tab_errors, tab_util, tab_ml, tab_opt = st.tabs(
        [
            "Errors Table",
            "Utilization & Peak Hours",
            "Demand & Risk Scores",
            "Before / After Optimizer",
        ]
    )

    with tab_errors:
        st.subheader(f"Detected Constraint Violations — Semester {schedule.semester_id} ({variant})")
        errors_df = build_errors_dataframe(schedule)
        if errors_df.empty:
            st.success("No hard or soft constraint violations detected in this semester.")
        else:
            col_f1, col_f2 = st.columns(2)
            severities = sorted(errors_df["severity"].unique().tolist())
            selected_sev = col_f1.multiselect("Severity", options=severities, default=severities)
            categories = sorted(errors_df["category"].unique().tolist())
            selected_cat = col_f2.multiselect("Category", options=categories, default=categories)

            filtered_errors = errors_df[
                errors_df["severity"].isin(selected_sev)
                & errors_df["category"].isin(selected_cat)
            ]
            st.caption(f"Showing {len(filtered_errors)} of {len(errors_df)} detected errors.")
            st.dataframe(filtered_errors, width="stretch", hide_index=True)

    with tab_util:
        st.subheader(f"Room Utilization & Peak Class Hours — Semester {schedule.semester_id}")
        util_fig, peak_fig = build_utilization_and_peak_figures(schedule)
        st.plotly_chart(util_fig, width="stretch")
        st.plotly_chart(peak_fig, width="stretch")

    with tab_ml:
        st.subheader("Temporal ML Demand Forecast & Student Drop/Delay Risk")
        demand_df, risk_df, ml_meta = _cached_ml_results(
            source_key=source_key,
            variant=variant,
            seed=seed,
            num_semesters=num_semesters,
            num_students=num_students,
            irregular_ratio=irregular_ratio,
        )

        st.caption(
            f"Trained on semesters {ml_meta['train_semesters']} -> "
            f"evaluated on semester {ml_meta['test_semester']}."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Demand MAE", f"{ml_meta['demand_metrics']['mae']:.2f}")
        m2.metric("Demand R2", f"{ml_meta['demand_metrics']['r2']:.3f}")
        m3.metric("Risk F1", f"{ml_meta['risk_metrics']['f1']:.3f}")
        roc_auc = ml_meta["risk_metrics"].get("roc_auc")
        m4.metric("Risk ROC-AUC", f"{roc_auc:.3f}" if roc_auc is not None else "N/A")

        st.markdown("#### High-Demand Courses")
        high_only = st.checkbox("Show high-demand risk courses only", value=False)
        shown_demand = demand_df[demand_df["high_demand_risk"]] if high_only else demand_df
        st.dataframe(shown_demand, width="stretch", hide_index=True)

        st.markdown("#### Student Drop/Delay Risk Scores")
        rf1, rf2 = st.columns(2)
        irregular_only = rf1.checkbox("Focus on irregular students only", value=False)
        min_risk = rf2.slider("Minimum risk score", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

        shown_risk = risk_df[risk_df["risk_score"] >= min_risk]
        if irregular_only:
            shown_risk = shown_risk[shown_risk["is_irregular"]]
        st.caption(
            f"Showing {len(shown_risk)} of {len(risk_df)} students "
            f"({int(risk_df['is_irregular'].sum())} irregular total)."
        )
        st.dataframe(shown_risk, width="stretch", hide_index=True)

    with tab_opt:
        st.subheader(f"CP-SAT Before / After Optimization — Semester {schedule.semester_id}")
        opt_state_key = (
            f"opt::{source_key}::{variant}::{semester_idx}::{seed}::"
            f"{num_semesters}::{num_students}::{irregular_ratio:.2f}::{time_limit:.1f}"
        )
        if run_opt_clicked or st.button("Run Optimizer on Selected Semester"):
            st.session_state["active_opt_key"] = opt_state_key

        if st.session_state.get("active_opt_key") == opt_state_key:
            opt_result, summary_df, changes_df = _cached_optimize(
                source_key=source_key,
                variant=variant,
                semester_idx=semester_idx,
                seed=seed,
                num_semesters=num_semesters,
                num_students=num_students,
                irregular_ratio=irregular_ratio,
                time_limit_seconds=time_limit,
            )
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Solver Status", opt_result.status)
            o2.metric("Solve Time", f"{opt_result.solve_time_seconds:.2f}s")
            o3.metric("Moved Sections", len(opt_result.moved_sections))
            o4.metric("Dropped Enrollments", len(opt_result.dropped_enrollments))

            st.markdown("#### Before vs After Metrics")
            st.dataframe(summary_df, width="stretch", hide_index=True)

            comp_fig = go.Figure(
                data=[
                    go.Bar(name="Before", x=summary_df["metric"], y=summary_df["before"]),
                    go.Bar(name="After", x=summary_df["metric"], y=summary_df["after"]),
                ]
            )
            comp_fig.update_layout(
                title="Before vs After Optimization Metrics",
                barmode="group",
                xaxis_title="Metric",
                yaxis_title="Value",
                margin=dict(l=40, r=20, t=50, b=60),
            )
            st.plotly_chart(comp_fig, width="stretch")

            st.markdown("#### Schedule Changes")
            if changes_df.empty:
                st.info("No section moves or enrollment drops were required.")
            else:
                st.dataframe(changes_df, width="stretch", hide_index=True)
        else:
            st.info(
                "Click **Run CP-SAT Optimizer** in the sidebar or the button above "
                "to repair hard errors and compare Before vs After metrics."
            )


if __name__ == "__main__":
    main()

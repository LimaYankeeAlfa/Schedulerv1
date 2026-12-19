from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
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
from src.editor import (
    add_instructor,
    add_student,
    create_section,
    delete_section,
    drop_student,
    enroll_student,
    lay_off_instructor,
    reinstate_instructor,
    reinstate_student,
    save_schedule_json,
    unenroll_student,
    update_section,
)
from src.floorplan import (
    build_floor_plan_figure,
    compare_floor_plans_before_after,
    find_available_rooms,
    get_floor_plan_snapshot,
    inspect_room_daily_schedule,
    list_buildings_and_floors,
)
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


@dataclass
class WorkbenchState:
    base_schedule: SemesterSchedule
    working_schedule: SemesterSchedule
    history: list[SemesterSchedule] = field(default_factory=list)
    last_before_clean: SemesterSchedule | None = None
    last_opt_result: OptimizationResult | None = None
    change_log: list[str] = field(default_factory=list)


def create_workbench_state(schedule: SemesterSchedule) -> WorkbenchState:
    """Initialize an isolated workbench state from a base semester schedule."""
    base_copy = copy.deepcopy(schedule)
    return WorkbenchState(
        base_schedule=base_copy,
        working_schedule=copy.deepcopy(base_copy),
        history=[],
        last_before_clean=None,
        last_opt_result=None,
        change_log=[f"Loaded semester {schedule.semester_id} base schedule."],
    )


def apply_edit(
    state: WorkbenchState,
    updated_schedule: SemesterSchedule,
    note: str,
) -> WorkbenchState:
    """Push current working schedule to undo history and install an edited schedule."""
    return WorkbenchState(
        base_schedule=state.base_schedule,
        working_schedule=copy.deepcopy(updated_schedule),
        history=[*state.history, copy.deepcopy(state.working_schedule)],
        last_before_clean=state.last_before_clean,
        last_opt_result=state.last_opt_result,
        change_log=[*state.change_log, note],
    )


def undo_edit(state: WorkbenchState) -> WorkbenchState:
    """Restore the most recent schedule from undo history if available."""
    if not state.history:
        return state
    previous_schedule = copy.deepcopy(state.history[-1])
    remaining_history = list(state.history[:-1])
    return WorkbenchState(
        base_schedule=state.base_schedule,
        working_schedule=previous_schedule,
        history=remaining_history,
        last_before_clean=state.last_before_clean,
        last_opt_result=state.last_opt_result,
        change_log=[*state.change_log, "Undo: reverted last change."],
    )


def reset_workbench(state: WorkbenchState) -> WorkbenchState:
    """Restore the base schedule and clear undo history and optimization snapshots."""
    base_copy = copy.deepcopy(state.base_schedule)
    return WorkbenchState(
        base_schedule=base_copy,
        working_schedule=copy.deepcopy(base_copy),
        history=[],
        last_before_clean=None,
        last_opt_result=None,
        change_log=[f"Reset semester {base_copy.semester_id} to base schedule."],
    )


def run_auto_clean(
    state: WorkbenchState,
    time_limit_seconds: float = 10.0,
    seed: int = 42,
) -> WorkbenchState:
    """Optimize the live working schedule with CP-SAT and record before/after snapshots."""
    before_snapshot = copy.deepcopy(state.working_schedule)
    opt_result = optimize_schedule(
        before_snapshot,
        time_limit_seconds=time_limit_seconds,
        seed=seed,
    )
    summary_note = (
        f"Auto-Clean ({opt_result.status}, {opt_result.solve_time_seconds:.2f}s): "
        f"hard errors {opt_result.before_metrics['hard_error_count']} -> "
        f"{opt_result.after_metrics['hard_error_count']}, "
        f"moved {len(opt_result.moved_sections)}, "
        f"reassigned {len(opt_result.reassigned_instructors)}, "
        f"dropped {len(opt_result.dropped_enrollments)}."
    )
    return WorkbenchState(
        base_schedule=state.base_schedule,
        working_schedule=copy.deepcopy(opt_result.optimized_schedule),
        history=[*state.history, before_snapshot],
        last_before_clean=before_snapshot,
        last_opt_result=opt_result,
        change_log=[*state.change_log, summary_note],
    )


def build_live_status_metrics(schedule: SemesterSchedule) -> dict[str, Any]:
    """Compute top-strip KPIs and disruption alert counts for a live schedule."""
    metrics = summarize_schedule_metrics(schedule)
    counts = metrics["counts_by_category"]
    active_instructors = sum(1 for inst in schedule.instructors if inst.is_active)
    dropped_students = sum(1 for stu in schedule.students if stu.is_dropped)
    pinned_sections = sum(1 for sec in schedule.sections if sec.is_pinned)
    return {
        "hard_error_count": int(metrics["hard_error_count"]),
        "soft_error_count": int(metrics["soft_error_count"]),
        "active_instructors": int(active_instructors),
        "total_instructors": int(len(schedule.instructors)),
        "dropped_students": int(dropped_students),
        "total_students": int(len(schedule.students)),
        "pinned_sections": int(pinned_sections),
        "total_sections": int(len(schedule.sections)),
        "avg_gap_hours": float(metrics["avg_gap_hours"]),
        "room_utilization": float(metrics["room_utilization"]),
        "inactive_instructor_errors": int(counts.get("inactive_instructor", 0)),
        "dropped_student_errors": int(counts.get("dropped_student_enrolled", 0)),
    }


def _replace_active_semester(
    semesters: list[SemesterSchedule],
    working_schedule: SemesterSchedule,
) -> list[SemesterSchedule]:
    return [
        working_schedule if int(sem.semester_id) == int(working_schedule.semester_id) else sem
        for sem in semesters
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

    for re in opt_result.reassigned_instructors:
        old_inst = re.get("old_instructor_id") or "Unassigned"
        new_inst = re["new_instructor_id"]
        change_rows.append(
            {
                "change_type": "reassigned_instructor",
                "section_id": re["section_id"],
                "course_id": re["course_id"],
                "before": old_inst,
                "after": new_inst,
                "details": f"Instructor reassigned from {old_inst} to {new_inst}",
            }
        )

    for drop in opt_result.dropped_enrollments:
        reason = drop.get("reason", "missing_prerequisite")
        if reason == "dropped_student":
            details = f"Dropped student {drop['student_id']} removed from {drop['section_id']}"
        else:
            missing = drop.get("missing_prereqs", "")
            details = (
                f"Student {drop['student_id']} removed due to missing prereqs: {missing}"
            )
        change_rows.append(
            {
                "change_type": "enrollment_dropped",
                "section_id": drop["section_id"],
                "course_id": drop["course_id"],
                "before": f"Enrolled ({drop['student_id']})",
                "after": "Dropped",
                "details": details,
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


def _commit_state(new_state: WorkbenchState, level: str, message: str) -> None:
    st.session_state["workbench_state"] = new_state
    st.session_state["workbench_flash"] = (level, message)
    st.rerun()


def _render_manual_builder_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    st.subheader(f"Manual Schedule Builder & Disruptions — Semester {schedule.semester_id}")

    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    student_by_id = {s.student_id: s for s in schedule.students}

    course_options = [c.course_id for c in sorted(schedule.courses, key=lambda c: c.course_id)]
    room_options = [
        r.room_id for r in sorted(schedule.rooms, key=lambda r: (r.building, int(r.floor), r.room_id))
    ]
    inst_options = [""] + [
        i.instructor_id for i in sorted(schedule.instructors, key=lambda i: i.instructor_id)
    ]
    student_options = [s.student_id for s in sorted(schedule.students, key=lambda s: s.student_id)]
    section_options = [sec.section_id for sec in sorted(schedule.sections, key=lambda s: s.section_id)]

    def _fmt_course(cid: str) -> str:
        c = course_by_id[cid]
        lab_tag = " [Lab]" if c.requires_lab else ""
        return f"{c.course_id} — {c.name} ({c.units}u{lab_tag})"

    def _fmt_room(rid: str) -> str:
        r = room_by_id[rid]
        kind = "Lab" if r.is_lab else "Lecture"
        return f"{r.room_id} ({r.building} F{r.floor}, {kind}, cap {r.capacity})"

    def _fmt_inst(iid: str) -> str:
        if not iid:
            return "(Unassigned)"
        inst = inst_by_id.get(iid)
        if inst is None:
            return f"{iid} (Unknown)"
        status = "Active" if inst.is_active else "LAID OFF"
        return f"{inst.instructor_id} — {inst.name} ({inst.department}, {status})"

    def _fmt_student(sid: str) -> str:
        stu = student_by_id[sid]
        tags: list[str] = [f"Y{stu.year_level}"]
        if stu.is_irregular:
            tags.append("Irregular")
        if stu.is_dropped:
            tags.append("DROPPED")
        return f"{stu.student_id} ({', '.join(tags)})"

    def _fmt_section(sec_id: str) -> str:
        sec = next(s for s in schedule.sections if s.section_id == sec_id)
        pin = " [PINNED]" if sec.is_pinned else ""
        inst_tag = sec.instructor_id or "UNASSIGNED"
        return (
            f"{sec.section_id} | {sec.course_id} | {sec.day} "
            f"{sec.start_hour:02d}:00-{sec.end_hour:02d}:00 @ {sec.room_id} | "
            f"{inst_tag} ({len(sec.student_ids)} stu){pin}"
        )

    sec_col, stu_col, inst_col = st.tabs(
        ["Sections", "Students & Irregulars", "Teachers & Layoffs"]
    )

    with sec_col:
        c_create, c_edit = st.columns(2)
        with c_create:
            st.markdown("#### Create New Section")
            with st.form("create_section_form"):
                new_course = st.selectbox(
                    "Course",
                    options=course_options,
                    format_func=_fmt_course,
                )
                new_inst = st.selectbox(
                    "Instructor",
                    options=inst_options,
                    index=1 if len(inst_options) > 1 else 0,
                    format_func=_fmt_inst,
                )
                new_room = st.selectbox(
                    "Room",
                    options=room_options,
                    format_func=_fmt_room,
                )
                tc1, tc2, tc3 = st.columns(3)
                new_day = tc1.selectbox("Day", options=list(DAYS))
                new_start = tc2.selectbox(
                    "Start Hour",
                    options=list(HOURS),
                    format_func=lambda h: f"{h:02d}:00",
                )
                new_dur = tc3.selectbox("Duration (h)", options=[1, 2, 3], index=1)
                new_students = st.multiselect(
                    "Initial Students (optional)",
                    options=student_options,
                    format_func=_fmt_student,
                )
                new_pinned = st.checkbox("Pin section (keep slot/room during Auto-Clean)", value=False)
                submitted_create = st.form_submit_button("Create Section", type="primary")
                if submitted_create:
                    try:
                        updated = create_section(
                            schedule,
                            course_id=new_course,
                            instructor_id=new_inst,
                            room_id=new_room,
                            day=new_day,
                            start_hour=int(new_start),
                            end_hour=int(new_start) + int(new_dur),
                            student_ids=list(new_students),
                            is_pinned=bool(new_pinned),
                        )
                        created_id = updated.sections[-1].section_id
                        note = (
                            f"Created section {created_id} ({new_course}) on {new_day} "
                            f"{int(new_start):02d}:00-{int(new_start) + int(new_dur):02d}:00 "
                            f"@ {new_room}."
                        )
                        _commit_state(apply_edit(wb_state, updated, note), "success", note)
                    except ValueError as exc:
                        st.error(str(exc))

        with c_edit:
            st.markdown("#### Edit / Move / Pin / Delete Section")
            if not section_options:
                st.info("No sections exist in this semester.")
            else:
                target_sec_id = st.selectbox(
                    "Select Section",
                    options=section_options,
                    format_func=_fmt_section,
                    key="edit_target_section_id",
                )
                target_sec = next(s for s in schedule.sections if s.section_id == target_sec_id)
                inst_default_idx = (
                    inst_options.index(target_sec.instructor_id)
                    if target_sec.instructor_id in inst_options
                    else 0
                )
                room_default_idx = (
                    room_options.index(target_sec.room_id)
                    if target_sec.room_id in room_options
                    else 0
                )
                day_default_idx = list(DAYS).index(target_sec.day) if target_sec.day in DAYS else 0
                start_default_idx = (
                    list(HOURS).index(int(target_sec.start_hour))
                    if int(target_sec.start_hour) in HOURS
                    else 0
                )
                current_dur = max(1, min(3, int(target_sec.end_hour) - int(target_sec.start_hour)))
                dur_options = [1, 2, 3]

                with st.form(f"edit_section_form_{target_sec_id}"):
                    ed_inst = st.selectbox(
                        "Instructor",
                        options=inst_options,
                        index=inst_default_idx,
                        format_func=_fmt_inst,
                    )
                    ed_room = st.selectbox(
                        "Room",
                        options=room_options,
                        index=room_default_idx,
                        format_func=_fmt_room,
                    )
                    ec1, ec2, ec3 = st.columns(3)
                    ed_day = ec1.selectbox("Day", options=list(DAYS), index=day_default_idx)
                    ed_start = ec2.selectbox(
                        "Start Hour",
                        options=list(HOURS),
                        index=start_default_idx,
                        format_func=lambda h: f"{h:02d}:00",
                    )
                    ed_dur = ec3.selectbox(
                        "Duration (h)",
                        options=dur_options,
                        index=dur_options.index(current_dur),
                    )
                    ed_pinned = st.checkbox("Pinned", value=bool(target_sec.is_pinned))
                    submitted_update = st.form_submit_button("Update Section", type="primary")
                    if submitted_update:
                        try:
                            updated = update_section(
                                schedule,
                                target_sec_id,
                                instructor_id=ed_inst,
                                room_id=ed_room,
                                day=ed_day,
                                start_hour=int(ed_start),
                                end_hour=int(ed_start) + int(ed_dur),
                                is_pinned=bool(ed_pinned),
                            )
                            note = (
                                f"Updated section {target_sec_id} -> {ed_day} "
                                f"{int(ed_start):02d}:00-{int(ed_start) + int(ed_dur):02d}:00 "
                                f"@ {ed_room} (pinned={ed_pinned})."
                            )
                            _commit_state(apply_edit(wb_state, updated, note), "success", note)
                        except ValueError as exc:
                            st.error(str(exc))

                if st.button(
                    f"Delete Section {target_sec_id}",
                    key=f"delete_sec_btn_{target_sec_id}",
                ):
                    try:
                        updated = delete_section(schedule, target_sec_id)
                        note = f"Deleted section {target_sec_id}."
                        _commit_state(apply_edit(wb_state, updated, note), "warning", note)
                    except ValueError as exc:
                        st.error(str(exc))

    with stu_col:
        s_add, s_manage = st.columns(2)
        with s_add:
            st.markdown("#### Add New Irregular / Regular Student")
            with st.form("add_student_form"):
                stu_irregular = st.checkbox("Irregular student", value=True)
                stu_year = st.selectbox("Year Level", options=[1, 2, 3, 4], index=1)
                stu_completed = st.multiselect(
                    "Completed Courses",
                    options=course_options,
                    format_func=_fmt_course,
                )
                stu_block = st.text_input("Block ID (optional, leave blank for none)", value="")
                submitted_stu = st.form_submit_button("Add Student", type="primary")
                if submitted_stu:
                    try:
                        block_val = stu_block.strip() or None
                        updated, created_stu = add_student(
                            schedule,
                            is_irregular=bool(stu_irregular),
                            year_level=int(stu_year),
                            completed_courses=list(stu_completed),
                            block_id=block_val,
                        )
                        kind = "irregular" if created_stu.is_irregular else "regular"
                        note = f"Added {kind} student {created_stu.student_id} (Year {created_stu.year_level})."
                        _commit_state(apply_edit(wb_state, updated, note), "success", note)
                    except ValueError as exc:
                        st.error(str(exc))

        with s_manage:
            st.markdown("#### Enroll / Unenroll / Drop / Reinstate Student")
            if not student_options:
                st.info("No students exist in this semester.")
            else:
                sel_student_id = st.selectbox(
                    "Select Student",
                    options=student_options,
                    format_func=_fmt_student,
                    key="manage_student_id",
                )
                sel_student = student_by_id[sel_student_id]
                enrolled_secs = [
                    sec.section_id
                    for sec in schedule.sections
                    if sel_student_id in sec.student_ids
                ]
                st.caption(
                    f"Status: {'DROPPED' if sel_student.is_dropped else 'Active'} | "
                    f"Type: {'Irregular' if sel_student.is_irregular else 'Regular'} | "
                    f"Enrolled sections ({len(enrolled_secs)}): "
                    f"{', '.join(enrolled_secs) if enrolled_secs else 'None'}"
                )

                if section_options:
                    enroll_sec_id = st.selectbox(
                        "Section for Enrollment Action",
                        options=section_options,
                        format_func=_fmt_section,
                        key="enroll_target_section_id",
                    )
                    eb1, eb2 = st.columns(2)
                    if eb1.button("Enroll Student", key="btn_enroll_student", width="stretch"):
                        try:
                            updated = enroll_student(schedule, sel_student_id, enroll_sec_id)
                            note = f"Enrolled {sel_student_id} in {enroll_sec_id}."
                            _commit_state(apply_edit(wb_state, updated, note), "success", note)
                        except ValueError as exc:
                            st.error(str(exc))
                    if eb2.button("Unenroll Student", key="btn_unenroll_student", width="stretch"):
                        try:
                            updated = unenroll_student(schedule, sel_student_id, enroll_sec_id)
                            note = f"Unenrolled {sel_student_id} from {enroll_sec_id}."
                            _commit_state(apply_edit(wb_state, updated, note), "success", note)
                        except ValueError as exc:
                            st.error(str(exc))

                st.divider()
                remove_on_drop = st.checkbox(
                    "Remove from sections immediately (uncheck to leave stale enrollments for Auto-Clean)",
                    value=False,
                    key="drop_remove_immediately",
                )
                db1, db2 = st.columns(2)
                if db1.button(
                    "Drop Student",
                    disabled=sel_student.is_dropped,
                    key="btn_drop_student",
                    width="stretch",
                ):
                    updated = drop_student(
                        schedule,
                        sel_student_id,
                        remove_from_sections=bool(remove_on_drop),
                    )
                    mode_text = (
                        "removed from sections"
                        if remove_on_drop
                        else "left stale enrollments for Auto-Clean"
                    )
                    note = f"Dropped student {sel_student_id} ({mode_text})."
                    _commit_state(apply_edit(wb_state, updated, note), "warning", note)

                if db2.button(
                    "Reinstate Student",
                    disabled=not sel_student.is_dropped,
                    key="btn_reinstate_student",
                    width="stretch",
                ):
                    updated = reinstate_student(schedule, sel_student_id)
                    note = f"Reinstated student {sel_student_id}."
                    _commit_state(apply_edit(wb_state, updated, note), "success", note)

    with inst_col:
        i_add, i_manage = st.columns(2)
        with i_add:
            st.markdown("#### Add New Instructor")
            with st.form("add_instructor_form"):
                inst_name = st.text_input("Full Name", value="")
                inst_dept = st.text_input("Department", value="CS")
                submitted_inst = st.form_submit_button("Add Instructor", type="primary")
                if submitted_inst:
                    try:
                        updated, created_inst = add_instructor(
                            schedule,
                            name=inst_name,
                            department=inst_dept,
                        )
                        note = (
                            f"Added instructor {created_inst.instructor_id} "
                            f"({created_inst.name}, {created_inst.department})."
                        )
                        _commit_state(apply_edit(wb_state, updated, note), "success", note)
                    except ValueError as exc:
                        st.error(str(exc))

        with i_manage:
            st.markdown("#### Lay Off / Reinstate Instructor")
            real_inst_options = [i for i in inst_options if i]
            if not real_inst_options:
                st.info("No instructors exist in this semester.")
            else:
                sel_inst_id = st.selectbox(
                    "Select Instructor",
                    options=real_inst_options,
                    format_func=_fmt_inst,
                    key="manage_instructor_id",
                )
                sel_inst = inst_by_id[sel_inst_id]
                assigned_secs = [
                    sec.section_id
                    for sec in schedule.sections
                    if sec.instructor_id == sel_inst_id
                ]
                st.caption(
                    f"Status: {'Active' if sel_inst.is_active else 'LAID OFF'} | "
                    f"Department: {sel_inst.department} | "
                    f"Assigned sections ({len(assigned_secs)}): "
                    f"{', '.join(assigned_secs) if assigned_secs else 'None'}"
                )
                unassign_on_layoff = st.checkbox(
                    "Unassign sections immediately",
                    value=False,
                    key="layoff_unassign_sections",
                )
                lb1, lb2 = st.columns(2)
                if lb1.button(
                    "Lay Off Instructor",
                    disabled=not sel_inst.is_active,
                    key="btn_layoff_instructor",
                    width="stretch",
                ):
                    updated = lay_off_instructor(
                        schedule,
                        sel_inst_id,
                        unassign_sections=bool(unassign_on_layoff),
                    )
                    note = (
                        f"Laid off instructor {sel_inst_id} ({sel_inst.name}, "
                        f"unassign_sections={unassign_on_layoff})."
                    )
                    _commit_state(apply_edit(wb_state, updated, note), "warning", note)

                if lb2.button(
                    "Reinstate Instructor",
                    disabled=sel_inst.is_active,
                    key="btn_reinstate_instructor",
                    width="stretch",
                ):
                    updated = reinstate_instructor(schedule, sel_inst_id)
                    note = f"Reinstated instructor {sel_inst_id} ({sel_inst.name})."
                    _commit_state(apply_edit(wb_state, updated, note), "success", note)

    st.divider()
    st.markdown("#### Recent Changes Log")
    recent_entries = list(reversed(wb_state.change_log[-15:]))
    if not recent_entries:
        st.caption("No edits recorded yet.")
    else:
        for idx, entry in enumerate(recent_entries, start=1):
            st.markdown(f"{idx}. {entry}")


def _render_floor_plan_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    st.subheader(f"Interactive 2D Floor Plan — Semester {schedule.semester_id}")

    buildings_and_floors = list_buildings_and_floors(schedule)
    if not buildings_and_floors:
        st.info("No rooms are configured in this semester.")
        return

    buildings = list(buildings_and_floors.keys())
    c1, c2, c3, c4 = st.columns(4)
    selected_building = c1.selectbox("Building", options=buildings, key="fp_building")
    floors = buildings_and_floors[selected_building]
    selected_floor = int(
        c2.selectbox("Floor", options=floors, format_func=lambda f: f"Floor {f}", key="fp_floor")
    )
    selected_day = c3.selectbox("Day", options=list(DAYS), key="fp_day")
    selected_hour = int(
        c4.selectbox(
            "Hour",
            options=list(HOURS),
            format_func=lambda h: f"{h:02d}:00-{h + 1:02d}:00",
            key="fp_hour",
        )
    )

    snapshot = get_floor_plan_snapshot(
        schedule,
        building=selected_building,
        floor=selected_floor,
        day=selected_day,
        hour=selected_hour,
    )

    status_counts = snapshot["status"].value_counts().to_dict() if not snapshot.empty else {}
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rooms on Floor", len(snapshot))
    m2.metric("Available", int(status_counts.get("available", 0)))
    m3.metric("Occupied", int(status_counts.get("occupied", 0)))
    m4.metric("Unstaffed", int(status_counts.get("unstaffed", 0)))
    m5.metric("Conflict", int(status_counts.get("conflict", 0)))

    floor_room_ids = snapshot["room_id"].tolist() if not snapshot.empty else []
    all_room_ids = [
        r.room_id for r in sorted(schedule.rooms, key=lambda r: (r.building, int(r.floor), r.room_id))
    ]
    inspect_all_campus = st.checkbox(
        "Allow inspecting rooms across all buildings/floors",
        value=False,
        key="fp_inspect_all_campus",
    )
    inspector_options = all_room_ids if inspect_all_campus else (floor_room_ids or all_room_ids)
    inspected_room_id = st.selectbox(
        "Inspect Room (highlighted on map when on active floor)",
        options=inspector_options,
        key="fp_inspected_room",
    )

    floor_fig = build_floor_plan_figure(
        schedule,
        building=selected_building,
        floor=selected_floor,
        day=selected_day,
        hour=selected_hour,
        selected_room_id=inspected_room_id if inspected_room_id in floor_room_ids else None,
    )
    st.plotly_chart(floor_fig, width="stretch")

    flagged = (
        snapshot[snapshot["has_conflict"] | snapshot["has_unstaffed"]]
        if not snapshot.empty
        else pd.DataFrame()
    )
    if not flagged.empty:
        st.error(
            f"{len(flagged)} room(s) on {selected_building} Floor {selected_floor} have "
            f"conflicts or unstaffed classes at {selected_day} {selected_hour:02d}:00."
        )
        alert_display = flagged[
            [
                "room_id",
                "status",
                "room_type",
                "enrolled_count",
                "capacity",
                "conflict_categories",
                "details",
            ]
        ].copy()
        alert_display["conflict_categories"] = alert_display["conflict_categories"].apply(
            lambda cats: ", ".join(cats) if cats else "-"
        )
        st.dataframe(alert_display, width="stretch", hide_index=True)
    else:
        st.success(
            f"No room conflicts or unstaffed classes on {selected_building} Floor {selected_floor} "
            f"at {selected_day} {selected_hour:02d}:00."
        )

    st.divider()
    insp_col, finder_col = st.columns(2)
    with insp_col:
        st.markdown(f"#### Classroom Inspector — {inspected_room_id} ({selected_day})")
        room_summary, daily_df = inspect_room_daily_schedule(
            schedule,
            inspected_room_id,
            selected_day,
        )
        st.caption(
            f"{room_summary['building']} Floor {room_summary['floor']} | "
            f"Coords ({room_summary['x']:.1f}, {room_summary['y']:.1f}) | "
            f"{'Lab' if room_summary['is_lab'] else 'Lecture'} | "
            f"Capacity {room_summary['capacity']}"
        )
        im1, im2, im3 = st.columns(3)
        im1.metric("Sections Today", room_summary["total_sections_today"])
        im2.metric("Conflicts", room_summary["conflict_count"])
        im3.metric("Unstaffed", room_summary["unstaffed_count"])
        if daily_df.empty:
            st.info(f"No classes scheduled in {inspected_room_id} on {selected_day}.")
        else:
            daily_display = daily_df.copy()
            daily_display["slot"] = daily_display.apply(
                lambda r: f"{int(r['start_hour']):02d}:00-{int(r['end_hour']):02d}:00",
                axis=1,
            )
            daily_display["instructor"] = daily_display.apply(
                lambda r: (
                    f"{r['instructor_name']} ({'Active' if r['instructor_active'] else 'Inactive'})"
                ),
                axis=1,
            )
            daily_display["issues"] = daily_display["issues"].apply(
                lambda xs: ", ".join(xs) if xs else "OK"
            )
            st.dataframe(
                daily_display[
                    [
                        "slot",
                        "section_id",
                        "course_id",
                        "instructor",
                        "enrolled_count",
                        "capacity",
                        "is_pinned",
                        "issues",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

    with finder_col:
        st.markdown("#### Available Room Finder")
        fc1, fc2, fc3 = st.columns(3)
        find_day = fc1.selectbox("Day", options=list(DAYS), index=list(DAYS).index(selected_day), key="finder_day")
        find_start = int(
            fc2.selectbox(
                "Start Hour",
                options=list(HOURS),
                index=list(HOURS).index(selected_hour),
                format_func=lambda h: f"{h:02d}:00",
                key="finder_start",
            )
        )
        end_options = list(range(find_start + 1, HOURS[-1] + 2))
        find_end = int(
            fc3.selectbox(
                "End Hour",
                options=end_options,
                index=0,
                format_func=lambda h: f"{h:02d}:00",
                key="finder_end",
            )
        )
        fc4, fc5, fc6 = st.columns(3)
        find_min_cap = int(
            fc4.number_input("Min Capacity", min_value=1, max_value=300, value=25, step=5, key="finder_cap")
        )
        find_bldg = fc5.selectbox("Building Filter", options=["All"] + buildings, key="finder_bldg")
        floor_filter_opts = (
            ["All"] + buildings_and_floors[find_bldg]
            if find_bldg != "All"
            else ["All"] + sorted({f for fls in buildings_and_floors.values() for f in fls})
        )
        find_floor = fc6.selectbox("Floor Filter", options=floor_filter_opts, key="finder_floor")
        find_lab = st.checkbox("Requires Lab", value=False, key="finder_lab")

        avail_df = find_available_rooms(
            schedule,
            day=find_day,
            start_hour=find_start,
            end_hour=find_end,
            min_capacity=find_min_cap,
            requires_lab=bool(find_lab),
            building=None if find_bldg == "All" else find_bldg,
            floor=None if find_floor == "All" else int(find_floor),
        )
        st.caption(
            f"Found {len(avail_df)} available room(s) for {find_day} "
            f"{find_start:02d}:00-{find_end:02d}:00."
        )
        if avail_df.empty:
            st.warning("No rooms match the selected availability filters.")
        else:
            st.dataframe(avail_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Before vs After Optimization Floor Plan Comparison")
    if wb_state.last_opt_result is None or wb_state.last_before_clean is None:
        st.info(
            "Click **Auto-Clean Schedule** in the sidebar to compare Before vs After 2D floor plans."
        )
    else:
        before_sched = wb_state.last_before_clean
        after_sched = wb_state.last_opt_result.optimized_schedule
        comp_summary, comp_df = compare_floor_plans_before_after(
            before_sched,
            after_sched,
            building=selected_building,
            floor=selected_floor,
            day=selected_day,
            hour=selected_hour,
        )
        cs1, cs2, cs3, cs4 = st.columns(4)
        cs1.metric("Room Changes (Floor/Slot)", comp_summary["moved_room_count"])
        cs2.metric("Slot Changes (Floor/Slot)", comp_summary["moved_slot_count"])
        cs3.metric(
            "Conflict Rooms",
            comp_summary["after_conflict_rooms"],
            delta=comp_summary["after_conflict_rooms"] - comp_summary["before_conflict_rooms"],
            delta_color="inverse",
        )
        cs4.metric(
            "Unstaffed Rooms",
            comp_summary["after_unstaffed_rooms"],
            delta=comp_summary["after_unstaffed_rooms"] - comp_summary["before_unstaffed_rooms"],
            delta_color="inverse",
        )

        col_before, col_after = st.columns(2)
        with col_before:
            st.markdown("**Before Auto-Clean**")
            st.plotly_chart(
                build_floor_plan_figure(
                    before_sched,
                    building=selected_building,
                    floor=selected_floor,
                    day=selected_day,
                    hour=selected_hour,
                ),
                width="stretch",
            )
        with col_after:
            st.markdown("**After Auto-Clean**")
            st.plotly_chart(
                build_floor_plan_figure(
                    after_sched,
                    building=selected_building,
                    floor=selected_floor,
                    day=selected_day,
                    hour=selected_hour,
                ),
                width="stretch",
            )

        if comp_df.empty:
            st.caption("No sections occupied this floor at the selected day/hour before or after.")
        else:
            st.dataframe(comp_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="University Schedule Workbench & 2D Floor Plan",
        layout="wide",
    )
    st.title("University Schedule Workbench, 2D Floor Plan & CP-SAT Auto-Clean")

    with st.sidebar:
        st.header("Dataset & Workbench")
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
        base_schedule = semesters[semester_idx]

        context_key = (
            source_key,
            variant,
            int(selected_sem_id),
            int(seed),
            int(num_semesters),
            int(num_students),
            round(float(irregular_ratio), 4),
        )
        if (
            "workbench_state" not in st.session_state
            or st.session_state.get("workbench_context_key") != context_key
        ):
            st.session_state["workbench_state"] = create_workbench_state(base_schedule)
            st.session_state["workbench_context_key"] = context_key

        wb_state: WorkbenchState = st.session_state["workbench_state"]

        st.divider()
        st.subheader("Auto-Clean Optimizer")
        time_limit = float(
            st.slider("Solver Time Limit (s)", min_value=2.0, max_value=20.0, value=10.0, step=1.0)
        )
        auto_clean_clicked = st.button(
            "Auto-Clean Schedule",
            type="primary",
            width="stretch",
        )

        st.divider()
        st.subheader("Workbench Actions")
        ub1, ub2 = st.columns(2)
        undo_clicked = ub1.button(
            "Undo",
            disabled=len(wb_state.history) == 0,
            width="stretch",
        )
        reset_clicked = ub2.button("Reset to Base", width="stretch")

        save_clicked = st.button(
            "Save to data/edited_schedule.json",
            width="stretch",
        )
        export_payload = json.dumps(wb_state.working_schedule.to_dict(), indent=2) + "\n"
        st.download_button(
            "Download JSON",
            data=export_payload,
            file_name=f"semester_{wb_state.working_schedule.semester_id}_edited.json",
            mime="application/json",
            width="stretch",
        )

    if auto_clean_clicked:
        with st.spinner("Running CP-SAT Auto-Clean on live working schedule..."):
            cleaned_state = run_auto_clean(
                wb_state,
                time_limit_seconds=time_limit,
                seed=seed,
            )
        _commit_state(cleaned_state, "success", cleaned_state.change_log[-1])

    if undo_clicked:
        reverted = undo_edit(wb_state)
        _commit_state(reverted, "info", "Reverted last schedule edit.")

    if reset_clicked:
        reset_state = reset_workbench(wb_state)
        _commit_state(reset_state, "info", reset_state.change_log[-1])

    if save_clicked:
        saved_path = save_schedule_json(
            wb_state.working_schedule,
            _REPO_ROOT / "data" / "edited_schedule.json",
        )
        st.session_state["workbench_flash"] = ("success", f"Saved edited schedule to {saved_path}.")

    flash = st.session_state.pop("workbench_flash", None)
    if flash is not None:
        level, msg = flash
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        elif level == "error":
            st.error(msg)
        else:
            st.info(msg)

    schedule = wb_state.working_schedule
    live = build_live_status_metrics(schedule)

    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("Hard Errors", live["hard_error_count"])
    k2.metric("Soft Errors", live["soft_error_count"])
    k3.metric(
        "Active Instructors",
        f"{live['active_instructors']}/{live['total_instructors']}",
    )
    k4.metric("Dropped Students", live["dropped_students"])
    k5.metric("Pinned Sections", live["pinned_sections"])
    k6.metric("Avg Gap (h)", f"{live['avg_gap_hours']:.2f}")
    k7.metric("Room Utilization", f"{live['room_utilization'] * 100:.1f}%")

    disruption_alerts: list[str] = []
    if live["inactive_instructor_errors"] > 0:
        disruption_alerts.append(
            f"{live['inactive_instructor_errors']} unstaffed / inactive-instructor hard error(s)"
        )
    if live["dropped_student_errors"] > 0:
        disruption_alerts.append(
            f"{live['dropped_student_errors']} dropped-student stale enrollment hard error(s)"
        )
    if disruption_alerts:
        st.error(
            "Active disruption alerts: "
            + " and ".join(disruption_alerts)
            + ". Click **Auto-Clean Schedule** in the sidebar to repair automatically."
        )

    tab_builder, tab_floor, tab_errors, tab_util, tab_ml, tab_opt = st.tabs(
        [
            "Manual Builder",
            "2D Floor Plan",
            "Errors Table",
            "Utilization & Peak Hours",
            "Demand & Risk Scores",
            "Before / After Optimizer",
        ]
    )

    with tab_builder:
        _render_manual_builder_tab(wb_state)

    with tab_floor:
        _render_floor_plan_tab(wb_state)

    with tab_errors:
        st.subheader(f"Detected Constraint Violations — Semester {schedule.semester_id} ({variant})")
        errors_df = build_errors_dataframe(schedule)
        if errors_df.empty:
            st.success("No hard or soft constraint violations detected in the live schedule.")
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
        live_semesters = _replace_active_semester(semesters, schedule)
        demand_df, risk_df, ml_meta = build_ml_risk_dataframes(live_semesters, seed=seed)

        st.caption(
            f"Trained on semesters {ml_meta['train_semesters']} -> "
            f"evaluated on semester {ml_meta['test_semester']} (incorporating live edits)."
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
        if wb_state.last_opt_result is None or wb_state.last_before_clean is None:
            st.info(
                "Click **Auto-Clean Schedule** in the sidebar (or below) to repair hard errors, "
                "reassign laid-off teachers, prune dropped students, and compare Before vs After."
            )
            if st.button("Run Auto-Clean Now", type="primary", key="tab_opt_run_auto_clean"):
                with st.spinner("Running CP-SAT Auto-Clean on live working schedule..."):
                    cleaned_state = run_auto_clean(
                        wb_state,
                        time_limit_seconds=time_limit,
                        seed=seed,
                    )
                _commit_state(cleaned_state, "success", cleaned_state.change_log[-1])
        else:
            opt_result = wb_state.last_opt_result
            summary_df, changes_df = build_before_after_view(
                wb_state.last_before_clean,
                opt_result,
            )

            o1, o2, o3, o4, o5, o6 = st.columns(6)
            o1.metric("Solver Status", opt_result.status)
            o2.metric("Solve Time", f"{opt_result.solve_time_seconds:.2f}s")
            o3.metric("Moved Sections", len(opt_result.moved_sections))
            o4.metric("Reassigned Instructors", len(opt_result.reassigned_instructors))
            o5.metric("Dropped Enrollments", len(opt_result.dropped_enrollments))
            o6.metric("Unstaffable Sections", len(opt_result.unstaffable_sections))

            if opt_result.unstaffable_sections:
                st.warning(
                    "Unstaffable sections (no active instructors available): "
                    + ", ".join(opt_result.unstaffable_sections)
                )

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

            st.markdown("#### All Schedule Changes")
            if changes_df.empty:
                st.info("No section moves, instructor reassignments, or enrollment drops were required.")
            else:
                change_types = sorted(changes_df["change_type"].unique().tolist())
                sel_types = st.multiselect(
                    "Filter Change Type",
                    options=change_types,
                    default=change_types,
                    key="opt_change_type_filter",
                )
                st.dataframe(
                    changes_df[changes_df["change_type"].isin(sel_types)],
                    width="stretch",
                    hide_index=True,
                )

            if opt_result.reassigned_instructors:
                st.markdown("#### Reassigned Instructors")
                st.dataframe(
                    pd.DataFrame(opt_result.reassigned_instructors),
                    width="stretch",
                    hide_index=True,
                )

            if opt_result.dropped_enrollments:
                st.markdown("#### Dropped Enrollments (with Reason)")
                dropped_rows = [
                    {
                        "student_id": item["student_id"],
                        "section_id": item["section_id"],
                        "course_id": item["course_id"],
                        "reason": item.get("reason", "missing_prerequisite"),
                        "missing_prereqs": item.get("missing_prereqs", ""),
                    }
                    for item in opt_result.dropped_enrollments
                ]
                st.dataframe(pd.DataFrame(dropped_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()

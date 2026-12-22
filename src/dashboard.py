from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, datetime
import html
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

from src.admin_ux import (
    ADMIN_FRIENDLY_CSS,
    PLAIN_METRIC_LABELS,
    build_plain_errors_dataframe,
    build_schedule_health_banner,
    format_clean_summary_message,
    format_hour_12h,
    format_instructor_friendly,
    format_risk_band,
    format_room_friendly,
    format_section_friendly,
    format_student_friendly,
    format_time_range_12h,
)

from src.calendar_view import (
    CALENDAR_VIEW_MODES,
    DEFAULT_CALENDAR_EVENTS_PATH,
    SPECIAL_EVENT_TYPES,
    CalendarFilterState,
    CalendarOccurrence,
    SpecialDateEvent,
    build_calendar_occurrences,
    build_daily_calendar_figure,
    build_floorplan_link_target,
    build_monthly_calendar_figure,
    build_weekly_calendar_figure,
    default_special_events,
    get_view_date_range,
    inspect_calendar_occurrence,
    load_special_events,
    navigate_calendar,
    save_special_events,
    set_calendar_view_mode,
    summarize_calendar_period,
)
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
from src.floorplan_editor import (
    DEFAULT_CUSTOM_FLOORPLAN_PATH,
    FIXTURE_KINDS,
    ROOM_TYPES,
    VALID_ROTATIONS,
    CustomFloorPlan,
    FloorLayout,
    FloorPlanEditorState,
    add_fixture,
    add_room,
    apply_floorplan_edit,
    build_custom_floorplan_preview_figure,
    build_preview_statuses,
    create_building,
    create_editor_state,
    create_floor,
    delete_building,
    delete_fixture,
    delete_floor,
    delete_room,
    load_custom_floorplan,
    move_fixture,
    move_room,
    promote_room_to_working_schedule,
    redo_floorplan_edit,
    rename_building,
    reset_floorplan_editor,
    resize_room,
    rotate_room,
    save_custom_floorplan,
    seed_floorplan_from_schedule,
    undo_floorplan_edit,
    update_fixture,
    update_floor,
    update_room_properties,
    render_floorplan_canvas,
)
from src.generator import generate_dataset, load_dataset
from src.io_export import (
    export_printable_timetable_html,
    export_schedule_to_ics,
    export_sections_to_csv,
    import_sections_from_csv,
)
from src.irregular_resolver import (
    apply_replacement_course,
    reassign_irregular_sections,
    suggest_replacement_courses,
)
from src.ml_model import run_ml_pipeline
from src.models import DAYS, DatasetBundle, HOURS, Room, SemesterSchedule
from src.optimizer import OptimizationResult, optimize_schedule
from src.replacements import (
    apply_replacement_room,
    apply_substitute_teacher,
    find_replacement_rooms,
    find_substitute_teachers,
)
from src.section_ops import (
    WaitlistEntry,
    add_to_waitlist,
    merge_sections,
    process_waitlist_for_open_seats,
    remove_from_waitlist,
    split_section,
)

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

    for sw in getattr(opt_result, "switched_irregular_sections", []):
        from_sec = sw["from_section_id"]
        to_sec = sw["to_section_id"]
        from_slot = sw.get("from_slot", "")
        to_slot = sw.get("to_slot", "")
        before_val = f"{from_sec} ({from_slot})" if from_slot else from_sec
        after_val = f"{to_sec} ({to_slot})" if to_slot else to_sec
        reason = sw.get("reason", "Switched to a better-fitting section")
        change_rows.append(
            {
                "change_type": "irregular_section_switched",
                "section_id": to_sec,
                "course_id": sw["course_id"],
                "before": before_val,
                "after": after_val,
                "details": f"Student {sw['student_id']}: {from_sec} -> {to_sec} ({reason})",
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


def _get_student_waitlist() -> list[WaitlistEntry]:
    if "student_waitlist" not in st.session_state:
        st.session_state["student_waitlist"] = []
    return st.session_state["student_waitlist"]


def _render_quick_replacement_finder(
    wb_state: WorkbenchState,
    sec_id: str,
    *,
    key_prefix: str,
) -> None:
    schedule = wb_state.working_schedule
    sec = next((s for s in schedule.sections if s.section_id == sec_id), None)
    if sec is None:
        return

    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    friendly_sec = format_section_friendly(sec, course_by_id, room_by_id, inst_by_id)

    with st.expander("Quick Replacement Finder (1-Click Swap)", expanded=False):
        st.caption(f"Conflict-free replacements for: {friendly_sec}")
        sub_col, room_col = st.columns(2)

        with sub_col:
            st.markdown("##### Best Substitute Teachers")
            sub_candidates = find_substitute_teachers(schedule, sec_id, max_results=3)
            if not sub_candidates:
                st.info("No active, conflict-free substitute teachers are free during this time slot.")
            else:
                for cand in sub_candidates:
                    class_word = "class" if cand["current_sections"] == 1 else "classes"
                    info_c, btn_c = st.columns([2.2, 1.2])
                    with info_c:
                        st.markdown(
                            f"**{cand['name']}** ({cand['department']}) — "
                            f"{cand['current_sections']} {class_word}, {cand['current_hours']} hrs/wk"
                        )
                        st.caption(cand["reason"])
                    with btn_c:
                        if st.button(
                            "Assign Teacher",
                            key=f"{key_prefix}_assign_sub_{sec_id}_{cand['instructor_id']}",
                            width="stretch",
                        ):
                            try:
                                updated = apply_substitute_teacher(
                                    schedule,
                                    sec_id,
                                    cand["instructor_id"],
                                )
                                note = (
                                    f"Assigned substitute teacher {cand['name']} ({cand['instructor_id']}) "
                                    f"to {sec.course_id} ({sec_id})."
                                )
                                _commit_state(apply_edit(wb_state, updated, note), "success", note)
                            except ValueError as exc:
                                st.error(str(exc))

        with room_col:
            st.markdown("##### Best Replacement Rooms")
            room_candidates = find_replacement_rooms(schedule, sec_id, max_results=3)
            if not room_candidates:
                st.info("No open, suitable replacement rooms are free during this time slot.")
            else:
                for cand in room_candidates:
                    room_kind = "Lab" if cand["is_lab"] else "Classroom"
                    info_c, btn_c = st.columns([2.2, 1.2])
                    with info_c:
                        st.markdown(
                            f"**Room {cand['room_id']}** ({cand['building']}, Floor {cand['floor']}, "
                            f"{room_kind}, Seats {cand['capacity']})"
                        )
                        st.caption(cand["reason"])
                    with btn_c:
                        if st.button(
                            "Move to Room",
                            key=f"{key_prefix}_move_room_{sec_id}_{cand['room_id']}",
                            width="stretch",
                        ):
                            try:
                                updated = apply_replacement_room(
                                    schedule,
                                    sec_id,
                                    cand["room_id"],
                                )
                                note = (
                                    f"Moved {sec.course_id} ({sec_id}) to Room {cand['room_id']} "
                                    f"({cand['building']}, Floor {cand['floor']})."
                                )
                                _commit_state(apply_edit(wb_state, updated, note), "success", note)
                            except ValueError as exc:
                                st.error(str(exc))


def build_canvas_preview_statuses(
    floor_layout: FloorLayout,
    schedule: SemesterSchedule | None,
    *,
    day: str = "Mon",
    hour: int = 8,
) -> dict[str, dict[str, Any]]:
    """Build live room overlay statuses keyed by linked_room_id for the SVG canvas."""
    if schedule is None:
        return {}
    by_item_id = build_preview_statuses(floor_layout, schedule, day=day, hour=hour)
    overlays: dict[str, dict[str, Any]] = {}
    for room in floor_layout.rooms:
        if room.linked_room_id and room.item_id in by_item_id:
            overlays[room.linked_room_id] = by_item_id[room.item_id]
    return overlays


def process_floorplan_canvas_event(
    fp_state: FloorPlanEditorState,
    event: dict[str, Any] | None,
    last_event_id: str | None,
    *,
    building_id: str,
    floor_number: int,
    selected_item: tuple[str, str] | None,
) -> tuple[FloorPlanEditorState, str | None, tuple[str, str] | None, bool]:
    """Process a deduplicated SVG canvas event (select or drag-move) with Undo/Redo support."""
    if not isinstance(event, dict):
        return fp_state, last_event_id, selected_item, False
    event_id = event.get("event_id")
    if not isinstance(event_id, str) or not event_id or event_id == last_event_id:
        return fp_state, last_event_id, selected_item, False

    action = event.get("action")
    kind = event.get("kind")
    item_id = event.get("id")
    if kind not in ("room", "fixture") or not isinstance(item_id, str) or not item_id:
        return fp_state, event_id, selected_item, False

    if action == "select":
        return fp_state, event_id, (kind, item_id), True

    if action == "move":
        try:
            x = float(event["x"])
            y = float(event["y"])
            use_snap = bool(event.get("snap", True))
            if kind == "room":
                updated_plan = move_room(
                    fp_state.plan,
                    building_id,
                    floor_number,
                    item_id,
                    x=x,
                    y=y,
                    snap=use_snap,
                )
                note = f"Moved room {item_id} to ({x:.1f}, {y:.1f}) via canvas drag."
            else:
                updated_plan = move_fixture(
                    fp_state.plan,
                    building_id,
                    floor_number,
                    item_id,
                    x=x,
                    y=y,
                    snap=use_snap,
                )
                note = f"Moved fixture {item_id} to ({x:.1f}, {y:.1f}) via canvas drag."
        except (KeyError, TypeError, ValueError):
            return fp_state, event_id, selected_item, False
        new_fp_state = apply_floorplan_edit(fp_state, updated_plan, note)
        return new_fp_state, event_id, (kind, item_id), True

    if action == "resize":
        try:
            width = float(event["width"])
            height = float(event["height"])
            use_snap = bool(event.get("snap", True))
            if kind == "room":
                updated_plan = resize_room(
                    fp_state.plan,
                    building_id,
                    floor_number,
                    item_id,
                    width=width,
                    height=height,
                    snap=use_snap,
                )
                note = f"Resized room {item_id} to {width:.1f}x{height:.1f} via canvas handle."
            else:
                updated_plan = update_fixture(
                    fp_state.plan,
                    building_id,
                    floor_number,
                    item_id,
                    width=width,
                    height=height,
                    snap=use_snap,
                )
                note = f"Resized fixture {item_id} to {width:.1f}x{height:.1f} via canvas handle."
        except (KeyError, TypeError, ValueError):
            return fp_state, event_id, selected_item, False
        new_fp_state = apply_floorplan_edit(fp_state, updated_plan, note)
        return new_fp_state, event_id, (kind, item_id), True

    return fp_state, event_id, selected_item, False


def promote_floorplan_room_in_workbench(
    fp_state: FloorPlanEditorState,
    wb_state: WorkbenchState,
    *,
    building_id: str,
    floor_number: int,
    item_id: str,
) -> tuple[FloorPlanEditorState, WorkbenchState, Room]:
    """Opt-in promotion of a visual floor plan room into the live working schedule."""
    updated_plan, updated_schedule, created_room = promote_room_to_working_schedule(
        fp_state.plan,
        wb_state.working_schedule,
        building_id,
        floor_number,
        item_id,
    )
    fp_note = f"Promoted visual room {item_id} to working schedule as {created_room.room_id}."
    wb_note = (
        f"Added room {created_room.room_id} ({created_room.building} Floor {created_room.floor}, "
        f"cap {created_room.capacity}) from Floor Plan Editor."
    )
    new_fp_state = apply_floorplan_edit(fp_state, updated_plan, fp_note)
    new_wb_state = apply_edit(wb_state, updated_schedule, wb_note)
    return new_fp_state, new_wb_state, created_room


def _ensure_floorplan_editor_state(schedule: SemesterSchedule) -> FloorPlanEditorState:
    if "floorplan_editor_state" not in st.session_state:
        custom_path = _REPO_ROOT / DEFAULT_CUSTOM_FLOORPLAN_PATH
        if custom_path.exists():
            plan = load_custom_floorplan(custom_path)
        else:
            plan = seed_floorplan_from_schedule(schedule)
        st.session_state["floorplan_editor_state"] = create_editor_state(plan)
    return st.session_state["floorplan_editor_state"]


def _commit_floorplan_state(
    new_fp_state: FloorPlanEditorState,
    level: str,
    message: str,
) -> None:
    st.session_state["floorplan_editor_state"] = new_fp_state
    st.session_state["fpe_flash"] = (level, message)
    st.rerun()


def _render_tab_guide(message: str) -> None:
    st.markdown(
        f"<div class='tab-guide-box'>{html.escape(message)}</div>",
        unsafe_allow_html=True,
    )


def _render_health_banner(schedule: SemesterSchedule) -> dict[str, Any]:
    banner = build_schedule_health_banner(schedule)
    card_class = {
        "red": "health-card-red",
        "yellow": "health-card-yellow",
        "green": "health-card-green",
    }.get(banner["level"], "health-card-yellow")
    bullets = banner["issue_bullets"]
    bullets_html = ""
    if bullets:
        shown = bullets[:5]
        items = "".join(f"<li>{html.escape(b)}</li>" for b in shown)
        if len(bullets) > 5:
            items += (
                f"<li>And {len(bullets) - 5} more issue group(s) — "
                "see the Errors Table tab for the full list.</li>"
            )
        bullets_html = f"<ul style='margin: 8px 0 8px 20px; padding: 0;'>{items}</ul>"
    st.markdown(
        f"<div class='{card_class}'>"
        f"<div style='font-size: 19px; font-weight: 700; margin-bottom: 4px;'>"
        f"{html.escape(banner['headline'])}</div>"
        f"<div>{html.escape(banner['summary'])}</div>"
        f"{bullets_html}"
        f"<div style='margin-top: 6px;'><strong>Next step:</strong> "
        f"{html.escape(banner['recommended_action'])}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    return banner


def _run_and_commit_auto_clean(
    wb_state: WorkbenchState,
    time_limit: float,
    seed: int,
) -> None:
    with st.spinner("Fixing schedule problems automatically..."):
        cleaned_state = run_auto_clean(
            wb_state,
            time_limit_seconds=time_limit,
            seed=seed,
        )
    opt = cleaned_state.last_opt_result
    if opt is not None:
        msg = format_clean_summary_message(
            before_hard=int(opt.before_metrics["hard_error_count"]),
            after_hard=int(opt.after_metrics["hard_error_count"]),
            before_soft=int(opt.before_metrics["soft_error_count"]),
            after_soft=int(opt.after_metrics["soft_error_count"]),
            moved_count=len(opt.moved_sections),
            reassigned_count=len(opt.reassigned_instructors),
            dropped_count=len(opt.dropped_enrollments),
            unstaffable_count=len(opt.unstaffable_sections),
        )
        switched_count = len(getattr(opt, "switched_irregular_sections", []))
        rep_sug_count = len(getattr(opt, "replacement_suggestions", []))
        extra_notes: list[str] = []
        if switched_count > 0:
            seat_word = "seat" if switched_count == 1 else "seats"
            extra_notes.append(
                f"Switched {switched_count} irregular student {seat_word} to better sections"
            )
        if rep_sug_count > 0:
            extra_notes.append(
                "replacement class suggestions are ready in the Before / After Optimizer tab"
            )
        if extra_notes:
            note_text = "; ".join(extra_notes)
            note_text = note_text[0].upper() + note_text[1:] + "."
            msg = f"{msg} {note_text}"
        level = (
            "warning"
            if (opt.unstaffable_sections or int(opt.after_metrics["hard_error_count"]) > 0)
            else "success"
        )
    else:
        msg = cleaned_state.change_log[-1]
        level = "success"
    _commit_state(cleaned_state, level, msg)


def _render_manual_builder_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    _render_tab_guide(
        "Add or change classes, manage regular and irregular students, or update teacher staffing here. "
        "Every edit updates the Health Box right away, and you can always click Undo Last Change at the top."
    )
    st.subheader(f"Edit Classes, Students & Teachers — Semester {schedule.semester_id}")

    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    student_by_id = {s.student_id: s for s in schedule.students}
    sec_by_id = {s.section_id: s for s in schedule.sections}

    inst_class_counts: dict[str, int] = {}
    for sec in schedule.sections:
        if sec.instructor_id:
            inst_class_counts[sec.instructor_id] = inst_class_counts.get(sec.instructor_id, 0) + 1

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
        lab_tag = " [Lab Needed]" if c.requires_lab else ""
        return f"{c.course_id} — {c.name} ({c.units} units{lab_tag})"

    def _fmt_room(rid: str) -> str:
        return format_room_friendly(room_by_id[rid])

    def _fmt_inst(iid: str) -> str:
        if not iid:
            return "(No Teacher Assigned)"
        inst = inst_by_id.get(iid)
        if inst is None:
            return f"{iid} (Unknown)"
        return format_instructor_friendly(inst, inst_class_counts.get(iid, 0))

    def _fmt_student(sid: str) -> str:
        return format_student_friendly(student_by_id[sid])

    def _fmt_section(sec_id: str) -> str:
        return format_section_friendly(
            sec_by_id[sec_id],
            course_by_id,
            room_by_id,
            inst_by_id,
        )

    sec_col, stu_col, inst_col, io_col = st.tabs(
        [
            "Classes & Rooms",
            "Students (Regular & Irregular)",
            "Teachers & Staffing",
            "Import, Print & Export",
        ]
    )

    with sec_col:
        c_create, c_edit = st.columns(2)
        with c_create:
            st.markdown("#### Add a New Class")
            with st.form("create_section_form"):
                new_course = st.selectbox(
                    "Course",
                    options=course_options,
                    format_func=_fmt_course,
                )
                new_inst = st.selectbox(
                    "Teacher",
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
                    "Start Time",
                    options=list(HOURS),
                    format_func=format_hour_12h,
                )
                new_dur = tc3.selectbox(
                    "Class Length",
                    options=[1, 2, 3],
                    index=1,
                    format_func=lambda h: "1 hour" if h == 1 else f"{h} hours",
                )
                new_students = st.multiselect(
                    "Starting Students (optional)",
                    options=student_options,
                    format_func=_fmt_student,
                )
                new_pinned = st.checkbox(
                    "Lock this class time & room (Automatic Fixing will not move it)",
                    value=False,
                )
                submitted_create = st.form_submit_button("Add Class", type="primary")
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
                        time_str = format_time_range_12h(
                            int(new_start), int(new_start) + int(new_dur)
                        )
                        note = (
                            f"Added class {new_course} ({created_id}) on {new_day} "
                            f"{time_str} in Room {new_room}."
                        )
                        _commit_state(apply_edit(wb_state, updated, note), "success", note)
                    except ValueError as exc:
                        st.error(str(exc))

        with c_edit:
            st.markdown("#### Edit, Move, Lock, or Delete a Class")
            if not section_options:
                st.info("No classes exist in this semester yet.")
            else:
                target_sec_id = st.selectbox(
                    "Choose a Class",
                    options=section_options,
                    format_func=_fmt_section,
                    key="edit_target_section_id",
                )
                target_sec = sec_by_id[target_sec_id]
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
                        "Teacher",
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
                        "Start Time",
                        options=list(HOURS),
                        index=start_default_idx,
                        format_func=format_hour_12h,
                    )
                    ed_dur = ec3.selectbox(
                        "Class Length",
                        options=dur_options,
                        index=dur_options.index(current_dur),
                        format_func=lambda h: "1 hour" if h == 1 else f"{h} hours",
                    )
                    ed_pinned = st.checkbox(
                        "Lock this class time & room (Automatic Fixing will not move it)",
                        value=bool(target_sec.is_pinned),
                    )
                    submitted_update = st.form_submit_button("Save Class Changes", type="primary")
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
                            time_str = format_time_range_12h(
                                int(ed_start), int(ed_start) + int(ed_dur)
                            )
                            lock_note = " (Locked)" if ed_pinned else ""
                            note = (
                                f"Updated {target_sec.course_id} ({target_sec_id}) to "
                                f"{ed_day} {time_str} in Room {ed_room}{lock_note}."
                            )
                            _commit_state(apply_edit(wb_state, updated, note), "success", note)
                        except ValueError as exc:
                            st.error(str(exc))

                confirm_del_sec = st.checkbox(
                    f"Yes, I am sure I want to delete {target_sec.course_id} ({target_sec_id})",
                    value=False,
                    key="confirm_delete_section",
                )
                if st.button(
                    f"Delete Class ({target_sec.course_id})",
                    key=f"delete_sec_btn_{target_sec_id}",
                    disabled=not confirm_del_sec,
                ):
                    try:
                        updated = delete_section(schedule, target_sec_id)
                        note = f"Deleted class {target_sec.course_id} ({target_sec_id})."
                        _commit_state(apply_edit(wb_state, updated, note), "warning", note)
                    except ValueError as exc:
                        st.error(str(exc))

        if section_options:
            selected_for_swap = st.session_state.get("edit_target_section_id", section_options[0])
            if selected_for_swap not in sec_by_id:
                selected_for_swap = section_options[0]
            _render_quick_replacement_finder(wb_state, selected_for_swap, key_prefix="mb")

        with st.expander("Split an Overcrowded Class", expanded=False):
            st.caption(
                "Divide a large class evenly into two balanced classes and automatically find a free room and teacher for the second class."
            )
            splittable_ids = [
                sec.section_id
                for sec in sorted(
                    schedule.sections,
                    key=lambda s: (-len(set(s.student_ids)), s.section_id),
                )
                if len(set(sec.student_ids)) >= 2
            ]
            if not splittable_ids:
                st.info("No classes currently have 2 or more enrolled students to split.")
            else:
                if st.session_state.get("mb_split_section_id") not in splittable_ids:
                    st.session_state["mb_split_section_id"] = splittable_ids[0]
                split_sec_id = st.selectbox(
                    "Choose a Class to Split",
                    options=splittable_ids,
                    format_func=_fmt_section,
                    key="mb_split_section_id",
                )
                split_sec = sec_by_id[split_sec_id]
                split_room = room_by_id.get(split_sec.room_id)
                cap_str = str(split_room.capacity) if split_room is not None else "unknown"
                st.caption(
                    f"Currently {len(set(split_sec.student_ids))} students in Room {split_sec.room_id} (capacity {cap_str})."
                )
                if st.button(
                    "Split Into Two Balanced Classes",
                    key="mb_split_section_btn",
                    type="primary",
                ):
                    try:
                        updated_sched, created_sec, split_summary = split_section(
                            schedule,
                            split_sec_id,
                        )
                        msg = split_summary["message"]
                        waitlist = _get_student_waitlist()
                        if waitlist:
                            updated_sched, remaining_wl, enrolled_actions = (
                                process_waitlist_for_open_seats(
                                    updated_sched,
                                    waitlist,
                                    course_id=created_sec.course_id,
                                )
                            )
                            st.session_state["student_waitlist"] = remaining_wl
                            if enrolled_actions:
                                wl_text = "; ".join(a["message"] for a in enrolled_actions)
                                msg = f"{msg} Waitlist auto-fill: {wl_text}"
                        _commit_state(apply_edit(wb_state, updated_sched, msg), "success", msg)
                    except ValueError as exc:
                        st.error(str(exc))

        with st.expander("Merge Two Small Classes", expanded=False):
            st.caption(
                "Combine two classes of the same course into one class to free up a teacher and room."
            )
            sections_by_course: dict[str, list[str]] = {}
            for sec in sorted(schedule.sections, key=lambda s: s.section_id):
                sections_by_course.setdefault(sec.course_id, []).append(sec.section_id)
            mergeable_courses = sorted(
                cid for cid, sids in sections_by_course.items() if len(sids) >= 2
            )
            if not mergeable_courses:
                st.info("No courses currently have 2 or more classes available to merge.")
            else:
                if st.session_state.get("mb_merge_course_id") not in mergeable_courses:
                    st.session_state["mb_merge_course_id"] = mergeable_courses[0]
                merge_course_id = st.selectbox(
                    "Choose a Course",
                    options=mergeable_courses,
                    format_func=_fmt_course,
                    key="mb_merge_course_id",
                )
                course_sec_ids = sections_by_course[merge_course_id]
                if st.session_state.get("mb_merge_primary_id") not in course_sec_ids:
                    st.session_state["mb_merge_primary_id"] = course_sec_ids[0]
                mc1, mc2 = st.columns(2)
                primary_id = mc1.selectbox(
                    "Primary Class (Keep This Time & Teacher)",
                    options=course_sec_ids,
                    format_func=_fmt_section,
                    key="mb_merge_primary_id",
                )
                secondary_options = [sid for sid in course_sec_ids if sid != primary_id]
                if st.session_state.get("mb_merge_secondary_id") not in secondary_options:
                    st.session_state["mb_merge_secondary_id"] = secondary_options[0]
                secondary_id = mc2.selectbox(
                    "Secondary Class (Move Students From Here)",
                    options=secondary_options,
                    format_func=_fmt_section,
                    key="mb_merge_secondary_id",
                )
                confirm_merge = st.checkbox(
                    f"Yes, I am sure I want to merge {secondary_id} into {primary_id} and remove {secondary_id}",
                    value=False,
                    key="mb_confirm_merge",
                )
                if st.button(
                    "Merge Into One Class",
                    key="mb_merge_sections_btn",
                    type="primary",
                    disabled=not confirm_merge,
                ):
                    try:
                        updated_sched, merge_summary = merge_sections(
                            schedule,
                            primary_id,
                            secondary_id,
                        )
                        msg = merge_summary["message"]
                        _commit_state(apply_edit(wb_state, updated_sched, msg), "success", msg)
                    except ValueError as exc:
                        st.error(str(exc))

    with stu_col:
        sel_student = None
        s_add, s_manage = st.columns(2)
        with s_add:
            st.markdown("#### Add a New Student")
            with st.form("add_student_form"):
                stu_irregular = st.checkbox("Irregular student (custom course list)", value=True)
                stu_year = st.selectbox("Year Level", options=[1, 2, 3, 4], index=1)
                stu_completed = st.multiselect(
                    "Courses Already Completed",
                    options=course_options,
                    format_func=_fmt_course,
                )
                stu_block = st.text_input("Class Group / Block (optional)", value="")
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
            st.markdown("#### Enroll, Remove, Drop, or Reinstate a Student")
            if not student_options:
                st.info("No students exist in this semester yet.")
            else:
                sel_student_id = st.selectbox(
                    "Choose a Student",
                    options=student_options,
                    format_func=_fmt_student,
                    key="manage_student_id",
                )
                sel_student = student_by_id[sel_student_id]
                enrolled_secs = [
                    f"{sec.course_id} ({sec.section_id})"
                    for sec in schedule.sections
                    if sel_student_id in sec.student_ids
                ]
                st.caption(
                    f"Status: {'DROPPED' if sel_student.is_dropped else 'Active'} | "
                    f"Standing: {'Irregular' if sel_student.is_irregular else 'Regular'} | "
                    f"Enrolled classes ({len(enrolled_secs)}): "
                    f"{', '.join(enrolled_secs) if enrolled_secs else 'None'}"
                )

                if section_options:
                    enroll_sec_id = st.selectbox(
                        "Choose a Class for Enrollment",
                        options=section_options,
                        format_func=_fmt_section,
                        key="enroll_target_section_id",
                    )
                    eb1, eb2 = st.columns(2)
                    if eb1.button("Enroll in Class", key="btn_enroll_student", width="stretch"):
                        try:
                            updated = enroll_student(schedule, sel_student_id, enroll_sec_id)
                            note = f"Enrolled student {sel_student_id} in {sec_by_id[enroll_sec_id].course_id} ({enroll_sec_id})."
                            _commit_state(apply_edit(wb_state, updated, note), "success", note)
                        except ValueError as exc:
                            st.error(str(exc))
                    if eb2.button("Remove from Class", key="btn_unenroll_student", width="stretch"):
                        try:
                            updated = unenroll_student(schedule, sel_student_id, enroll_sec_id)
                            note = f"Removed student {sel_student_id} from {sec_by_id[enroll_sec_id].course_id} ({enroll_sec_id})."
                            _commit_state(apply_edit(wb_state, updated, note), "success", note)
                        except ValueError as exc:
                            st.error(str(exc))

                st.divider()
                remove_on_drop = st.checkbox(
                    "Remove student from all classes right away (leave unchecked to let Automatic Fixing clean up rosters)",
                    value=False,
                    key="drop_remove_immediately",
                )
                confirm_drop_stu = st.checkbox(
                    f"Yes, I am sure I want to drop student {sel_student_id}",
                    value=False,
                    key="confirm_drop_student",
                    disabled=sel_student.is_dropped,
                )
                db1, db2 = st.columns(2)
                if db1.button(
                    "Drop Student",
                    disabled=(sel_student.is_dropped or not confirm_drop_stu),
                    key="btn_drop_student",
                    width="stretch",
                ):
                    updated = drop_student(
                        schedule,
                        sel_student_id,
                        remove_from_sections=bool(remove_on_drop),
                    )
                    mode_text = (
                        "removed from classes right away"
                        if remove_on_drop
                        else "left on class rosters for Automatic Fixing to clear"
                    )
                    note = f"Dropped student {sel_student_id} ({mode_text})."
                    if remove_on_drop:
                        waitlist = _get_student_waitlist()
                        if waitlist:
                            updated, remaining_wl, enrolled_actions = (
                                process_waitlist_for_open_seats(updated, waitlist)
                            )
                            st.session_state["student_waitlist"] = remaining_wl
                            if enrolled_actions:
                                enrolled_text = "; ".join(
                                    a["message"] for a in enrolled_actions
                                )
                                note = f"{note} Auto-enrolled from waitlist: {enrolled_text}"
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

        with st.expander(
            "Irregular Student Helper (Smart Section Switch & Course Replacements)",
            expanded=False,
        ):
            st.caption(
                "Move irregular students into better-fitting open sections of their same courses "
                "without changing class times or regular block schedules, or find eligible replacement classes."
            )
            if st.button(
                "Smart-Switch Irregular Students to Better Sections",
                key="mb_smart_switch_irregular_btn",
                type="primary",
            ):
                updated_sched, switches = reassign_irregular_sections(schedule)
                if switches:
                    switched_students = len({sw["student_id"] for sw in switches})
                    stu_word = "student" if switched_students == 1 else "students"
                    sw_word = "switch" if len(switches) == 1 else "switches"
                    note = (
                        f"Switched {switched_students} irregular {stu_word} "
                        f"({len(switches)} section {sw_word}) to better open sections "
                        "without moving regular blocks."
                    )
                    _commit_state(apply_edit(wb_state, updated_sched, note), "success", note)
                else:
                    st.info("All irregular students are already in their best available sections.")

            st.divider()
            if sel_student is None:
                st.info("Select a student above to find eligible replacement or extra classes.")
            elif sel_student.is_dropped:
                st.info(
                    f"Student {sel_student.student_id} is currently dropped. "
                    "Reinstate them above before enrolling them in a class."
                )
            else:
                st.markdown(f"##### Course Suggestions for {format_student_friendly(sel_student)}")
                completed_set = set(sel_student.completed_courses)
                missing_prereq_secs: list[tuple[Any, list[str]]] = []
                for sec in sorted(schedule.sections, key=lambda s: (s.course_id, s.section_id)):
                    if sel_student.student_id not in sec.student_ids:
                        continue
                    c_obj = course_by_id.get(sec.course_id)
                    if c_obj is None or not c_obj.prereqs:
                        continue
                    missing = [p for p in c_obj.prereqs if p not in completed_set]
                    if missing:
                        missing_prereq_secs.append((sec, missing))

                remove_sec_id: str | None = None
                dropped_course_for_lookup: str | None = None

                if missing_prereq_secs:
                    issue_parts = [
                        f"{sec.course_id} ({sec.section_id}, missing {', '.join(missing)})"
                        for sec, missing in missing_prereq_secs
                    ]
                    st.warning(
                        f"Student {sel_student.student_id} is missing prerequisites for: "
                        + "; ".join(issue_parts)
                        + "."
                    )
                    missing_sec_by_id = {sec.section_id: (sec, missing) for sec, missing in missing_prereq_secs}
                    replace_options = [sec.section_id for sec, _ in missing_prereq_secs] + [""]
                    replace_key = f"mb_irreg_replace_sec_{sel_student.student_id}"
                    if st.session_state.get(replace_key) not in replace_options:
                        st.session_state[replace_key] = replace_options[0]
                    chosen_replace_id = st.selectbox(
                        "Class to Replace",
                        options=replace_options,
                        format_func=lambda sid: (
                            "Keep current classes — Find a Replacement / Extra Class instead"
                            if not sid
                            else (
                                f"Replace {missing_sec_by_id[sid][0].course_id} ({sid}) — "
                                f"missing {', '.join(missing_sec_by_id[sid][1])}"
                            )
                        ),
                        key=replace_key,
                    )
                    if chosen_replace_id:
                        remove_sec_id = chosen_replace_id
                        dropped_course_for_lookup = missing_sec_by_id[chosen_replace_id][0].course_id

                if remove_sec_id is None:
                    dropped_opts = [""] + course_options
                    dropped_key = f"mb_irreg_dropped_course_{sel_student.student_id}"
                    if st.session_state.get(dropped_key) not in dropped_opts:
                        st.session_state[dropped_key] = ""
                    chosen_dropped = st.selectbox(
                        "Find a Replacement / Extra Class",
                        options=dropped_opts,
                        format_func=lambda cid: (
                            "Any eligible open course (Extra Class)"
                            if not cid
                            else f"Replacing {_fmt_course(cid)}"
                        ),
                        key=dropped_key,
                    )
                    dropped_course_for_lookup = chosen_dropped or None

                suggestions = suggest_replacement_courses(
                    schedule,
                    sel_student.student_id,
                    dropped_course_id=dropped_course_for_lookup,
                    max_results=3,
                )
                if not suggestions:
                    st.info(
                        f"No open, conflict-free classes with satisfied prerequisites are currently "
                        f"available for student {sel_student.student_id}."
                    )
                else:
                    btn_label = "Switch to This Class" if remove_sec_id else "Enroll in This Class"
                    for sug_idx, sug in enumerate(suggestions):
                        seat_word = "seat" if sug["spare_seats"] == 1 else "seats"
                        info_c, btn_c = st.columns([3.0, 1.2])
                        with info_c:
                            st.markdown(
                                f"**{sug['course_id']} — {sug['course_name']}** ({sug['units']} units) | "
                                f"{sug['time_slot']} | Room {sug['room_id']} ({sug['building']}, Floor {sug['floor']}) | "
                                f"Teacher: {sug['instructor_name']} | {sug['spare_seats']} open {seat_word}"
                            )
                            st.caption(sug["reason"])
                        with btn_c:
                            if st.button(
                                btn_label,
                                key=f"mb_irreg_apply_{sel_student.student_id}_{sug['section_id']}_{sug_idx}",
                                width="stretch",
                            ):
                                try:
                                    updated = apply_replacement_course(
                                        schedule,
                                        sel_student.student_id,
                                        sug["section_id"],
                                        remove_from_section_id=remove_sec_id,
                                    )
                                    if remove_sec_id is not None:
                                        old_cid = sec_by_id[remove_sec_id].course_id
                                        note = (
                                            f"Switched student {sel_student.student_id} from "
                                            f"{old_cid} ({remove_sec_id}) to {sug['course_id']} ({sug['section_id']})."
                                        )
                                    else:
                                        note = (
                                            f"Enrolled student {sel_student.student_id} in "
                                            f"{sug['course_id']} ({sug['section_id']})."
                                        )
                                    _commit_state(apply_edit(wb_state, updated, note), "success", note)
                                except ValueError as exc:
                                    st.error(str(exc))

        with st.expander("Student Waitlist (Irregular Students Get Priority)", expanded=False):
            st.caption(
                "Keep track of students waiting for an open seat in a course. "
                "Irregular students are automatically given first priority whenever a seat opens."
            )
            waitlist = _get_student_waitlist()
            wl_add_col, wl_list_col = st.columns([1.15, 1.85])
            with wl_add_col:
                st.markdown("##### Add Student to Waitlist")
                active_student_options = [
                    s.student_id
                    for s in sorted(schedule.students, key=lambda s: s.student_id)
                    if not s.is_dropped
                ]
                if not active_student_options or not course_options:
                    st.info("Add at least one active student and course before using the waitlist.")
                else:
                    with st.form("wl_add_form"):
                        wl_stu = st.selectbox(
                            "Student",
                            options=active_student_options,
                            format_func=_fmt_student,
                        )
                        wl_course = st.selectbox(
                            "Course",
                            options=course_options,
                            format_func=_fmt_course,
                        )
                        wl_notes = st.text_input("Notes (optional)", value="")
                        submitted_wl = st.form_submit_button("Add to Waitlist", type="primary")
                        if submitted_wl:
                            try:
                                updated_wl = add_to_waitlist(
                                    waitlist,
                                    schedule,
                                    course_id=wl_course,
                                    student_id=wl_stu,
                                    notes=wl_notes,
                                )
                                st.session_state["student_waitlist"] = updated_wl
                                st.session_state["workbench_flash"] = (
                                    "success",
                                    f"Added student {wl_stu} to the waitlist for {wl_course}.",
                                )
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

            with wl_list_col:
                st.markdown("##### Current Waitlist (Highest Priority First)")
                if not waitlist:
                    st.info("No students are currently waiting for open seats.")
                else:
                    ordered_wl = sorted(
                        waitlist,
                        key=lambda entry: (not entry.is_irregular, entry.requested_order),
                    )
                    wl_rows = [
                        {
                            "Priority #": rank,
                            "Student": entry.student_id,
                            "Standing": "Irregular (Priority)" if entry.is_irregular else "Regular",
                            "Course": (
                                f"{entry.course_id} — {course_by_id[entry.course_id].name}"
                                if entry.course_id in course_by_id
                                else entry.course_id
                            ),
                            "Notes": entry.notes or "-",
                        }
                        for rank, entry in enumerate(ordered_wl, start=1)
                    ]
                    st.dataframe(pd.DataFrame(wl_rows), width="stretch", hide_index=True)

                    wl_keys = [f"{e.course_id}::{e.student_id}" for e in ordered_wl]
                    wl_label_by_key = {
                        f"{e.course_id}::{e.student_id}": (
                            f"{e.student_id} ({'Irregular' if e.is_irregular else 'Regular'}) -> {e.course_id}"
                        )
                        for e in ordered_wl
                    }
                    if st.session_state.get("wl_remove_select") not in wl_keys:
                        st.session_state["wl_remove_select"] = wl_keys[0]
                    chosen_wl_key = st.selectbox(
                        "Choose a Waitlist Entry",
                        options=wl_keys,
                        format_func=lambda k: wl_label_by_key[k],
                        key="wl_remove_select",
                    )
                    wb1, wb2 = st.columns(2)
                    if wb1.button(
                        "Remove from Waitlist",
                        key="wl_remove_btn",
                        width="stretch",
                    ):
                        rm_course, rm_stu = chosen_wl_key.split("::", 1)
                        st.session_state["student_waitlist"] = remove_from_waitlist(
                            waitlist,
                            course_id=rm_course,
                            student_id=rm_stu,
                        )
                        st.session_state["workbench_flash"] = (
                            "info",
                            f"Removed student {rm_stu} from the {rm_course} waitlist.",
                        )
                        st.rerun()
                    if wb2.button(
                        "Auto-Fill Open Seats from Waitlist",
                        key="wl_autofill_btn",
                        type="primary",
                        width="stretch",
                    ):
                        updated_sched, remaining_wl, enrolled_actions = (
                            process_waitlist_for_open_seats(schedule, waitlist)
                        )
                        if enrolled_actions:
                            st.session_state["student_waitlist"] = remaining_wl
                            wl_summary = "; ".join(a["message"] for a in enrolled_actions)
                            note = (
                                f"Auto-filled {len(enrolled_actions)} open seat(s) from waitlist: "
                                f"{wl_summary}"
                            )
                            _commit_state(apply_edit(wb_state, updated_sched, note), "success", note)
                        else:
                            st.info(
                                "No open, conflict-free seats are currently available for the students on the waitlist."
                            )

    with inst_col:
        i_add, i_manage = st.columns(2)
        with i_add:
            st.markdown("#### Hire / Add a Teacher")
            with st.form("add_instructor_form"):
                inst_name = st.text_input("Full Name", value="")
                inst_dept = st.text_input("Department", value="CS")
                submitted_inst = st.form_submit_button("Add Teacher", type="primary")
                if submitted_inst:
                    try:
                        updated, created_inst = add_instructor(
                            schedule,
                            name=inst_name,
                            department=inst_dept,
                        )
                        note = (
                            f"Added teacher {created_inst.name} "
                            f"({created_inst.department}, {created_inst.instructor_id})."
                        )
                        _commit_state(apply_edit(wb_state, updated, note), "success", note)
                    except ValueError as exc:
                        st.error(str(exc))

        with i_manage:
            st.markdown("#### Manage Teacher Status")
            real_inst_options = [i for i in inst_options if i]
            if not real_inst_options:
                st.info("No teachers exist in this semester yet.")
            else:
                sel_inst_id = st.selectbox(
                    "Choose a Teacher",
                    options=real_inst_options,
                    format_func=_fmt_inst,
                    key="manage_instructor_id",
                )
                sel_inst = inst_by_id[sel_inst_id]
                assigned_secs = [
                    f"{sec.course_id} ({sec.section_id})"
                    for sec in schedule.sections
                    if sec.instructor_id == sel_inst_id
                ]
                st.caption(
                    f"Status: {'Active' if sel_inst.is_active else 'LAID OFF'} | "
                    f"Department: {sel_inst.department} | "
                    f"Assigned classes ({len(assigned_secs)}): "
                    f"{', '.join(assigned_secs) if assigned_secs else 'None'}"
                )
                unassign_on_layoff = st.checkbox(
                    "Remove teacher from their classes right away",
                    value=False,
                    key="layoff_unassign_sections",
                )
                confirm_layoff_inst = st.checkbox(
                    f"Yes, I am sure I want to lay off / deactivate {sel_inst.name}",
                    value=False,
                    key="confirm_layoff_instructor",
                    disabled=not sel_inst.is_active,
                )
                lb1, lb2 = st.columns(2)
                if lb1.button(
                    "Lay Off / Deactivate Teacher",
                    disabled=(not sel_inst.is_active or not confirm_layoff_inst),
                    key="btn_layoff_instructor",
                    width="stretch",
                ):
                    updated = lay_off_instructor(
                        schedule,
                        sel_inst_id,
                        unassign_sections=bool(unassign_on_layoff),
                    )
                    note = (
                        f"Deactivated teacher {sel_inst.name} ({sel_inst_id}). "
                        "Click Fix All Problems Automatically at the top to assign a replacement."
                    )
                    _commit_state(apply_edit(wb_state, updated, note), "warning", note)

                if lb2.button(
                    "Bring Teacher Back (Active)",
                    disabled=sel_inst.is_active,
                    key="btn_reinstate_instructor",
                    width="stretch",
                ):
                    updated = reinstate_instructor(schedule, sel_inst_id)
                    note = f"Reinstated teacher {sel_inst.name} ({sel_inst_id})."
                    _commit_state(apply_edit(wb_state, updated, note), "success", note)

    with io_col:
        st.markdown("#### Download or Print Timetables")
        st.caption(
            "Download a spreadsheet for Excel, a printable timetable sheet (open it and choose Print -> Save as PDF), "
            "or a calendar file (.ics) for Google Calendar and Outlook."
        )
        export_scope_label = st.radio(
            "What would you like to download or print?",
            options=["Full Campus", "One Teacher", "One Room", "One Student"],
            horizontal=True,
            key="io_export_scope",
        )

        export_scope = "campus"
        export_entity_id: str | None = None
        exp_inst_id: str | None = None
        exp_room_id: str | None = None
        exp_stu_id: str | None = None
        file_slug = "campus"
        can_export = True

        real_inst_options_io = [i for i in inst_options if i]
        if export_scope_label == "One Teacher":
            export_scope = "instructor"
            if not real_inst_options_io:
                st.info("No teachers exist in this semester yet.")
                can_export = False
            else:
                if st.session_state.get("io_export_teacher") not in real_inst_options_io:
                    st.session_state["io_export_teacher"] = real_inst_options_io[0]
                exp_inst_id = st.selectbox(
                    "Choose a Teacher",
                    options=real_inst_options_io,
                    format_func=_fmt_inst,
                    key="io_export_teacher",
                )
                export_entity_id = exp_inst_id
                file_slug = f"teacher_{exp_inst_id}"
        elif export_scope_label == "One Room":
            export_scope = "room"
            if not room_options:
                st.info("No rooms exist in this semester yet.")
                can_export = False
            else:
                if st.session_state.get("io_export_room") not in room_options:
                    st.session_state["io_export_room"] = room_options[0]
                exp_room_id = st.selectbox(
                    "Choose a Room",
                    options=room_options,
                    format_func=_fmt_room,
                    key="io_export_room",
                )
                export_entity_id = exp_room_id
                file_slug = f"room_{exp_room_id}"
        elif export_scope_label == "One Student":
            export_scope = "student"
            if not student_options:
                st.info("No students exist in this semester yet.")
                can_export = False
            else:
                if st.session_state.get("io_export_student") not in student_options:
                    st.session_state["io_export_student"] = student_options[0]
                exp_stu_id = st.selectbox(
                    "Choose a Student",
                    options=student_options,
                    format_func=_fmt_student,
                    key="io_export_student",
                )
                export_entity_id = exp_stu_id
                file_slug = f"student_{exp_stu_id}"

        if can_export:
            csv_payload = export_sections_to_csv(
                schedule,
                instructor_id=exp_inst_id,
                room_id=exp_room_id,
                student_id=exp_stu_id,
            )
            html_payload = export_printable_timetable_html(
                schedule,
                scope=export_scope,
                entity_id=export_entity_id,
            )
            ics_payload = export_schedule_to_ics(
                schedule,
                instructor_id=exp_inst_id,
                room_id=exp_room_id,
                student_id=exp_stu_id,
            )

            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                "Download Spreadsheet (CSV for Excel)",
                data=csv_payload,
                file_name=f"semester_{schedule.semester_id}_{file_slug}.csv",
                mime="text/csv",
                key="io_dl_csv_btn",
                width="stretch",
            )
            dl2.download_button(
                "Download Printable Sheet (HTML / Print to PDF)",
                data=html_payload,
                file_name=f"semester_{schedule.semester_id}_{file_slug}_timetable.html",
                mime="text/html",
                key="io_dl_html_btn",
                width="stretch",
            )
            dl3.download_button(
                "Download Calendar File (.ics for Google / Outlook)",
                data=ics_payload,
                file_name=f"semester_{schedule.semester_id}_{file_slug}.ics",
                mime="text/calendar",
                key="io_dl_ics_btn",
                width="stretch",
            )

        st.divider()
        st.markdown("#### Upload Schedule Spreadsheet (CSV)")
        st.caption(
            "Tip: Download the CSV spreadsheet above to use as a template, edit it in Excel, and upload it here. "
            "You can always click Undo Last Change at the top to undo an import."
        )
        uploaded_csv = st.file_uploader(
            "Upload a CSV schedule file",
            type=["csv"],
            key="io_csv_uploader",
        )
        import_mode_label = st.radio(
            "Import Mode",
            options=[
                "Add or Update Classes (Keep Existing)",
                "Replace All Classes",
            ],
            index=0,
            key="io_csv_import_mode",
        )
        import_mode = "replace" if import_mode_label == "Replace All Classes" else "merge"
        confirm_replace_csv = True
        if import_mode == "replace":
            confirm_replace_csv = st.checkbox(
                "Yes, I am sure I want to replace all existing classes in this semester with the uploaded CSV",
                value=False,
                key="io_confirm_csv_replace",
            )

        if st.button(
            "Import Uploaded CSV",
            key="io_import_csv_btn",
            type="primary",
            disabled=(uploaded_csv is None or not confirm_replace_csv),
        ):
            try:
                raw_bytes = uploaded_csv.getvalue()
                try:
                    csv_text = raw_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    csv_text = raw_bytes.decode("latin-1")
                updated_sched, import_summary = import_sections_from_csv(
                    schedule,
                    csv_text,
                    mode=import_mode,
                )
                note = (
                    f"Imported CSV ({import_mode_label}): processed {import_summary['rows_processed']} row(s) "
                    f"({import_summary['added']} added, {import_summary['updated']} updated; "
                    f"{import_summary['total_sections']} total classes)."
                )
                _commit_state(apply_edit(wb_state, updated_sched, note), "success", note)
            except ValueError as exc:
                st.error(str(exc))

    st.divider()
    st.markdown("#### Recent Changes Made")
    recent_entries = list(reversed(wb_state.change_log[-15:]))
    if not recent_entries:
        st.caption("No changes recorded yet.")
    else:
        for idx, entry in enumerate(recent_entries, start=1):
            st.markdown(f"{idx}. {entry}")


_CAL_FILTER_FIELDS: tuple[tuple[str, str], ...] = (
    ("cal_filter_instructors", "instructor_ids"),
    ("cal_filter_students", "student_ids"),
    ("cal_filter_sections", "section_ids"),
    ("cal_filter_courses", "course_ids"),
    ("cal_filter_rooms", "room_ids"),
    ("cal_filter_buildings", "buildings"),
)


def _ensure_calendar_state() -> tuple[CalendarFilterState, list[SpecialDateEvent]]:
    if "calendar_filter_state" not in st.session_state:
        st.session_state["calendar_filter_state"] = CalendarFilterState(
            view_mode="Weekly",
            selected_date=date.today(),
        )
    if "calendar_special_events" not in st.session_state:
        events_path = _REPO_ROOT / DEFAULT_CALENDAR_EVENTS_PATH
        if events_path.exists():
            st.session_state["calendar_special_events"] = load_special_events(events_path)
        else:
            st.session_state["calendar_special_events"] = default_special_events(date.today())
    return (
        st.session_state["calendar_filter_state"],
        st.session_state["calendar_special_events"],
    )


def _sync_calendar_filters_from_widgets() -> None:
    cal_state: CalendarFilterState = st.session_state["calendar_filter_state"]
    st.session_state["calendar_filter_state"] = CalendarFilterState(
        view_mode=cal_state.view_mode,
        selected_date=cal_state.selected_date,
        instructor_ids=list(st.session_state.get("cal_filter_instructors", cal_state.instructor_ids)),
        student_ids=list(st.session_state.get("cal_filter_students", cal_state.student_ids)),
        section_ids=list(st.session_state.get("cal_filter_sections", cal_state.section_ids)),
        course_ids=list(st.session_state.get("cal_filter_courses", cal_state.course_ids)),
        room_ids=list(st.session_state.get("cal_filter_rooms", cal_state.room_ids)),
        buildings=list(st.session_state.get("cal_filter_buildings", cal_state.buildings)),
    )


def _on_cal_view_mode_change() -> None:
    cal_state: CalendarFilterState = st.session_state["calendar_filter_state"]
    chosen_mode = str(st.session_state.get("cal_view_mode", cal_state.view_mode))
    st.session_state["calendar_filter_state"] = set_calendar_view_mode(cal_state, chosen_mode)


def _on_cal_navigate(direction: str) -> None:
    cal_state: CalendarFilterState = st.session_state["calendar_filter_state"]
    st.session_state["calendar_filter_state"] = navigate_calendar(cal_state, direction)


def _on_cal_clear_filters() -> None:
    cal_state: CalendarFilterState = st.session_state["calendar_filter_state"]
    for widget_key, _ in _CAL_FILTER_FIELDS:
        st.session_state[widget_key] = []
    st.session_state["calendar_filter_state"] = CalendarFilterState(
        view_mode=cal_state.view_mode,
        selected_date=cal_state.selected_date,
    )


def _on_locate_floorplan(target: dict[str, Any]) -> None:
    st.session_state["floorplan_focus_target"] = copy.deepcopy(target)
    st.session_state.pop("fp_applied_focus_target", None)


def _on_clear_floorplan_focus() -> None:
    st.session_state.pop("floorplan_focus_target", None)
    st.session_state.pop("fp_applied_focus_target", None)


def _render_calendar_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    _render_tab_guide(
        "View classes by Day, Week, or Month. Filter by teacher, student, class, course, room, or building, "
        "and click Locate on 2D Floor Plan to see where a class meets."
    )
    st.subheader(f"Schedule Calendar — Semester {schedule.semester_id}")

    cal_state, special_events = _ensure_calendar_state()

    cal_flash = st.session_state.pop("cal_flash", None)
    if cal_flash is not None:
        level, msg = cal_flash
        getattr(st, level if level in ("success", "warning", "error") else "info")(msg)

    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    student_by_id = {s.student_id: s for s in schedule.students}
    sec_by_id = {s.section_id: s for s in schedule.sections}

    inst_class_counts: dict[str, int] = {}
    for sec in schedule.sections:
        if sec.instructor_id:
            inst_class_counts[sec.instructor_id] = inst_class_counts.get(sec.instructor_id, 0) + 1

    instructor_options = sorted(inst_by_id.keys())
    student_options = sorted(student_by_id.keys())
    section_options = sorted(sec_by_id.keys())
    course_options = sorted(course_by_id.keys())
    room_options = [
        r.room_id for r in sorted(schedule.rooms, key=lambda r: (r.building, int(r.floor), r.room_id))
    ]
    building_options = sorted({r.building for r in schedule.rooms})

    valid_options_by_widget: dict[str, set[str]] = {
        "cal_filter_instructors": set(instructor_options),
        "cal_filter_students": set(student_options),
        "cal_filter_sections": set(section_options),
        "cal_filter_courses": set(course_options),
        "cal_filter_rooms": set(room_options),
        "cal_filter_buildings": set(building_options),
    }

    # Sanitize filter values when switching semesters or after section deletions.
    sanitized_values: dict[str, list[str]] = {}
    state_changed = False
    for widget_key, attr in _CAL_FILTER_FIELDS:
        valid_set = valid_options_by_widget[widget_key]
        raw_vals = (
            list(st.session_state[widget_key])
            if widget_key in st.session_state
            else list(getattr(cal_state, attr))
        )
        cleaned = [v for v in raw_vals if v in valid_set]
        if widget_key not in st.session_state or st.session_state[widget_key] != cleaned:
            st.session_state[widget_key] = cleaned
        if list(getattr(cal_state, attr)) != cleaned:
            state_changed = True
        sanitized_values[attr] = cleaned

    if state_changed:
        cal_state = CalendarFilterState(
            view_mode=cal_state.view_mode,
            selected_date=cal_state.selected_date,
            **sanitized_values,
        )
        st.session_state["calendar_filter_state"] = cal_state

    if st.session_state.get("cal_view_mode") != cal_state.view_mode:
        st.session_state["cal_view_mode"] = cal_state.view_mode

    # Top bar: View switcher + Previous / Today / Next navigation
    nav_left, nav_mid, nav_right = st.columns([2, 2, 2])
    with nav_left:
        st.radio(
            "Calendar View",
            options=list(CALENDAR_VIEW_MODES),
            horizontal=True,
            key="cal_view_mode",
            on_change=_on_cal_view_mode_change,
            label_visibility="collapsed",
        )
    with nav_mid:
        b_prev, b_today, b_next = st.columns(3)
        b_prev.button(
            "Previous",
            key="cal_nav_prev",
            on_click=_on_cal_navigate,
            args=("prev",),
            width="stretch",
        )
        b_today.button(
            "Today",
            key="cal_nav_today",
            on_click=_on_cal_navigate,
            args=("today",),
            width="stretch",
        )
        b_next.button(
            "Next",
            key="cal_nav_next",
            on_click=_on_cal_navigate,
            args=("next",),
            width="stretch",
        )

    cal_state = st.session_state["calendar_filter_state"]
    start_date, end_date = get_view_date_range(cal_state.view_mode, cal_state.selected_date)
    with nav_right:
        if cal_state.view_mode == "Daily":
            period_label = f"{cal_state.selected_date.strftime('%A, %Y-%m-%d')}"
        elif cal_state.view_mode == "Weekly":
            period_label = f"Week: {start_date.isoformat()} to {end_date.isoformat()}"
        else:
            period_label = cal_state.selected_date.strftime("%B %Y")
        st.markdown(f"**{cal_state.view_mode} View** · {period_label}")

        cal_ics_inst = cal_state.instructor_ids[0] if len(cal_state.instructor_ids) == 1 else None
        cal_ics_room = cal_state.room_ids[0] if len(cal_state.room_ids) == 1 else None
        cal_ics_stu = cal_state.student_ids[0] if len(cal_state.student_ids) == 1 else None
        cal_slug_parts = [
            part
            for part in (
                f"teacher_{cal_ics_inst}" if cal_ics_inst else "",
                f"room_{cal_ics_room}" if cal_ics_room else "",
                f"student_{cal_ics_stu}" if cal_ics_stu else "",
            )
            if part
        ]
        cal_ics_slug = "_".join(cal_slug_parts) if cal_slug_parts else "campus"
        cal_ics_payload = export_schedule_to_ics(
            schedule,
            instructor_id=cal_ics_inst,
            room_id=cal_ics_room,
            student_id=cal_ics_stu,
        )
        st.download_button(
            "Download Calendar (.ics)",
            data=cal_ics_payload,
            file_name=f"semester_{schedule.semester_id}_{cal_ics_slug}.ics",
            mime="text/calendar",
            key="cal_download_ics_btn",
            width="stretch",
        )

    # Filter bar (6 multiselects + Clear Filters)
    f1, f2, f3 = st.columns(3)
    f1.multiselect(
        "Teacher",
        options=instructor_options,
        format_func=lambda iid: format_instructor_friendly(
            inst_by_id[iid], inst_class_counts.get(iid, 0)
        ),
        key="cal_filter_instructors",
        on_change=_sync_calendar_filters_from_widgets,
    )
    f2.multiselect(
        "Student",
        options=student_options,
        format_func=lambda sid: format_student_friendly(student_by_id[sid]),
        key="cal_filter_students",
        on_change=_sync_calendar_filters_from_widgets,
    )
    f3.multiselect(
        "Class",
        options=section_options,
        format_func=lambda sid: format_section_friendly(
            sec_by_id[sid], course_by_id, room_by_id, inst_by_id
        ),
        key="cal_filter_sections",
        on_change=_sync_calendar_filters_from_widgets,
    )

    f4, f5, f6, f7 = st.columns([3, 3, 3, 1.5])
    f4.multiselect(
        "Course",
        options=course_options,
        format_func=lambda cid: f"{cid} — {course_by_id[cid].name}",
        key="cal_filter_courses",
        on_change=_sync_calendar_filters_from_widgets,
    )
    f5.multiselect(
        "Room",
        options=room_options,
        format_func=lambda rid: format_room_friendly(room_by_id[rid]),
        key="cal_filter_rooms",
        on_change=_sync_calendar_filters_from_widgets,
    )
    f6.multiselect(
        "Building",
        options=building_options,
        format_func=lambda b: f"Building {b}" if not str(b).lower().startswith("bldg") else str(b),
        key="cal_filter_buildings",
        on_change=_sync_calendar_filters_from_widgets,
    )
    with f7:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button(
            "Clear Filters",
            key="cal_clear_filters",
            on_click=_on_cal_clear_filters,
            width="stretch",
        )

    cal_state = st.session_state["calendar_filter_state"]
    occurrences = build_calendar_occurrences(
        schedule,
        start_date=start_date,
        end_date=end_date,
        filters=cal_state,
        special_events=special_events,
    )
    summary = summarize_calendar_period(
        occurrences,
        start_date=start_date,
        end_date=end_date,
    )

    # Summary strip
    sm1, sm2, sm3, sm4, sm5, sm6 = st.columns(6)
    sm1.metric("Classes Shown", summary["total_classes"])
    sm2.metric("Urgent Conflicts", summary["conflict_classes"])
    sm3.metric("Needs a Teacher", summary["unstaffed_classes"])
    sm4.metric("Cancelled / Holidays", summary["cancelled_classes"])
    sm5.metric("Hours Scheduled", summary["scheduled_hours"])
    sm6.metric("Open Hours", summary["available_hours"])

    with st.expander("Daily Summary Table", expanded=False):
        st.dataframe(summary["daily_breakdown"], width="stretch", hide_index=True)

    # Main Plotly calendar chart
    now_dt = datetime.now()
    if cal_state.view_mode == "Daily":
        cal_fig = build_daily_calendar_figure(
            occurrences,
            selected_date=cal_state.selected_date,
            now=now_dt,
        )
    elif cal_state.view_mode == "Weekly":
        cal_fig = build_weekly_calendar_figure(
            occurrences,
            selected_date=cal_state.selected_date,
            now=now_dt,
        )
    else:
        cal_fig = build_monthly_calendar_figure(
            occurrences,
            selected_date=cal_state.selected_date,
            now=now_dt,
        )
    st.plotly_chart(cal_fig, width="stretch", theme=None)

    # Class Inspector & Quick Actions
    st.divider()
    st.markdown("#### Class Inspector & Quick Actions")
    if not occurrences:
        st.info("No visible classes or special events in this period with the active filters.")
    else:
        ordered_occs = sorted(
            occurrences,
            key=lambda o: (o.section_id is None, o.occurrence_date, o.start_hour, o.occurrence_id),
        )
        occ_by_id: dict[str, CalendarOccurrence] = {o.occurrence_id: o for o in ordered_occs}
        occ_ids = list(occ_by_id.keys())
        if st.session_state.get("cal_selected_occ_id") not in occ_by_id:
            st.session_state["cal_selected_occ_id"] = occ_ids[0]

        def _fmt_occ(oid: str) -> str:
            o = occ_by_id[oid]
            loc = f" in Room {o.room_id}" if o.room_id else ""
            return (
                f"{o.occurrence_date.isoformat()} ({o.day}) "
                f"{format_time_range_12h(o.start_hour, o.end_hour)} | "
                f"{o.title}{loc}"
            )

        selected_occ_id = st.selectbox(
            "Choose a Class or Event to Inspect",
            options=occ_ids,
            format_func=_fmt_occ,
            key="cal_selected_occ_id",
        )
        selected_occ = occ_by_id[selected_occ_id]
        details = inspect_calendar_occurrence(schedule, selected_occ)

        if details["is_special_event"]:
            st.info(
                f"**{details['status_label']}** — {details['title']} "
                f"({details['occurrence_date'].isoformat()}, {details['time_slot']})\n\n"
                f"{details['special_event_note']}"
            )
        else:
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                lab_tag = " [Lab]" if details["requires_lab"] else ""
                st.markdown(f"**Course:** {details['course_id']} — {details['course_name']}{lab_tag}")
                st.markdown(
                    f"**Class ID:** `{details['section_id']}`"
                    + (" (Locked)" if details["is_pinned"] else "")
                )
                st.markdown(
                    f"**Time:** {details['occurrence_date'].isoformat()} · "
                    f"{format_time_range_12h(selected_occ.start_hour, selected_occ.end_hour)}"
                )
            with ic2:
                inst_status = "Active" if details["instructor_active"] else "LAID OFF / Inactive"
                st.markdown(
                    f"**Teacher:** {details['instructor_name']} ({inst_status})"
                )
                room_kind = "Lab" if details["room_is_lab"] else "Classroom"
                st.markdown(
                    f"**Room:** `{details['room_id']}` ({details['building']}, Floor {details['floor']}, {room_kind})"
                )
                st.markdown(f"**Status:** {details['status_label']}")
            with ic3:
                st.markdown(
                    f"**Students Enrolled:** {details['enrolled_count']} of {details['capacity']} seats "
                    f"(Irregular: {details['irregular_student_count']}, Dropped: {details['dropped_student_count']})"
                )
                if details["special_event_note"]:
                    st.warning(f"Holiday / Special Event: {details['special_event_note']}")
                if details["conflicts"]:
                    conflict_msgs = "; ".join(c["details"] for c in details["conflicts"])
                    st.error(f"Urgent Conflicts ({len(details['conflicts'])}): {conflict_msgs}")
                else:
                    st.success("No urgent conflicts on this class.")

            target = build_floorplan_link_target(selected_occ)
            if target is not None:
                st.button(
                    "Locate on 2D Floor Plan",
                    key="cal_locate_floorplan_btn",
                    type="primary",
                    on_click=_on_locate_floorplan,
                    args=(target,),
                )

            # Quick Modify Schedule expander
            sec_obj = sec_by_id.get(details["section_id"])
            if sec_obj is not None:
                with st.expander(f"Quick Edit Class — {sec_obj.course_id} ({sec_obj.section_id})", expanded=False):
                    inst_opts_edit = [""] + instructor_options
                    inst_idx = (
                        inst_opts_edit.index(sec_obj.instructor_id)
                        if sec_obj.instructor_id in inst_opts_edit
                        else 0
                    )
                    room_idx = (
                        room_options.index(sec_obj.room_id)
                        if sec_obj.room_id in room_options
                        else 0
                    )
                    day_idx = list(DAYS).index(sec_obj.day) if sec_obj.day in DAYS else 0
                    start_idx = (
                        list(HOURS).index(int(sec_obj.start_hour))
                        if int(sec_obj.start_hour) in HOURS
                        else 0
                    )
                    sec_duration = max(1, int(sec_obj.end_hour) - int(sec_obj.start_hour))

                    with st.form(f"cal_quick_modify_form_{sec_obj.section_id}"):
                        qc1, qc2, qc3 = st.columns(3)
                        q_room = qc1.selectbox(
                            "Room",
                            options=room_options,
                            index=room_idx,
                            format_func=lambda rid: format_room_friendly(room_by_id[rid]),
                        )
                        q_day = qc2.selectbox("Day", options=list(DAYS), index=day_idx)
                        q_start = int(
                            qc3.selectbox(
                                "Start Time",
                                options=list(HOURS),
                                index=start_idx,
                                format_func=format_hour_12h,
                            )
                        )
                        qc4, qc5 = st.columns(2)
                        q_inst = qc4.selectbox(
                            "Teacher",
                            options=inst_opts_edit,
                            index=inst_idx,
                            format_func=lambda iid: (
                                "(No Teacher Assigned)"
                                if not iid
                                else format_instructor_friendly(
                                    inst_by_id[iid], inst_class_counts.get(iid, 0)
                                )
                            ),
                        )
                        q_pinned = qc5.checkbox(
                            "Lock this class time & room (Automatic Fixing will not move it)",
                            value=bool(sec_obj.is_pinned),
                        )
                        q_submit = st.form_submit_button("Save Quick Edit", type="primary")
                        if q_submit:
                            try:
                                q_end = min(HOURS[-1] + 1, q_start + sec_duration)
                                updated = update_section(
                                    schedule,
                                    sec_obj.section_id,
                                    room_id=q_room,
                                    day=q_day,
                                    start_hour=q_start,
                                    end_hour=q_end,
                                    instructor_id=q_inst,
                                    is_pinned=bool(q_pinned),
                                )
                                note = (
                                    f"Quick-edited {sec_obj.course_id} ({sec_obj.section_id}) to "
                                    f"{q_day} {format_time_range_12h(q_start, q_end)} in Room {q_room}."
                                )
                                _commit_state(apply_edit(wb_state, updated, note), "success", note)
                            except ValueError as exc:
                                st.error(str(exc))

                _render_quick_replacement_finder(wb_state, sec_obj.section_id, key_prefix="cal")

    # Compact live 2D Floor Plan preview when located from Calendar
    located_target = st.session_state.get("floorplan_focus_target")
    if located_target is not None:
        st.markdown(
            f"##### Located Room Preview — Room `{located_target['room_id']}` "
            f"({located_target['building']}, Floor {located_target['floor']}, "
            f"{located_target['day']} {format_hour_12h(int(located_target['hour']))})"
        )
        preview_cols = st.columns([5, 1])
        preview_cols[0].caption(
            "Open the **2D Floor Plan** tab to see this room's full daily schedule and find open rooms nearby."
        )
        preview_cols[1].button(
            "Clear Preview",
            key="cal_clear_located_preview",
            on_click=_on_clear_floorplan_focus,
            width="stretch",
        )
        if any(r.room_id == located_target["room_id"] for r in schedule.rooms):
            compact_fig = build_floor_plan_figure(
                schedule,
                building=located_target["building"],
                floor=int(located_target["floor"]),
                day=located_target["day"],
                hour=int(located_target["hour"]),
                selected_room_id=located_target["room_id"],
            )
            compact_fig.update_layout(height=380)
            st.plotly_chart(
                compact_fig,
                width="stretch",
                theme=None,
                key="cal_located_floorplan_preview",
            )

    # Special Events Manager expander
    st.divider()
    with st.expander("Holidays, Exams & Cancelled Days", expanded=False):
        events_path = _REPO_ROOT / DEFAULT_CALENDAR_EVENTS_PATH
        if special_events:
            ev_rows = [ev.to_dict() for ev in special_events]
            st.dataframe(pd.DataFrame(ev_rows), width="stretch", hide_index=True)
        else:
            st.info("No holidays, exams, or cancelled days configured yet.")

        ev_c1, ev_c2 = st.columns(2)
        with ev_c1:
            st.markdown("##### Add Holiday, Exam, or Cancelled Day")
            with st.form("cal_add_special_event_form"):
                ev_type = st.selectbox("Event Type", options=list(SPECIAL_EVENT_TYPES))
                ev_title = st.text_input("Event Title", value="")
                ev_date = st.date_input("Event Date", value=cal_state.selected_date)
                ev_all_day = st.checkbox("All-day event", value=(ev_type == "holiday"))
                ec_h1, ec_h2 = st.columns(2)
                ev_start = int(
                    ec_h1.selectbox(
                        "Start Time",
                        options=list(HOURS),
                        format_func=format_hour_12h,
                    )
                )
                ev_end = int(
                    ec_h2.selectbox(
                        "End Time",
                        options=list(range(HOURS[0] + 1, HOURS[-1] + 2)),
                        index=min(2, len(HOURS) - 1),
                        format_func=format_hour_12h,
                    )
                )
                ev_sections = st.multiselect(
                    "Affected Classes (leave empty for whole school)",
                    options=section_options,
                    format_func=lambda sid: format_section_friendly(
                        sec_by_id[sid], course_by_id, room_by_id, inst_by_id
                    ),
                )
                ev_notes = st.text_input("Notes (optional)", value="")
                ev_add_submit = st.form_submit_button("Add Event", type="primary")
                if ev_add_submit:
                    try:
                        existing_ids = {ev.event_id for ev in special_events}
                        idx = len(existing_ids) + 1
                        while f"EVT-{ev_type.upper()}-{idx}" in existing_ids:
                            idx += 1
                        new_ev = SpecialDateEvent(
                            event_id=f"EVT-{ev_type.upper()}-{idx}",
                            event_type=ev_type,
                            title=ev_title,
                            event_date=ev_date,
                            start_hour=None if ev_all_day else ev_start,
                            end_hour=None if ev_all_day else ev_end,
                            section_ids=list(ev_sections),
                            notes=ev_notes,
                        )
                        st.session_state["calendar_special_events"] = [*special_events, new_ev]
                        st.session_state["cal_flash"] = (
                            "success",
                            f"Added {ev_type} event '{new_ev.title}' on {new_ev.event_date.isoformat()}.",
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        with ev_c2:
            st.markdown("##### Remove, Save, or Reset Events")
            if special_events:
                del_ev_id = st.selectbox(
                    "Choose Event to Remove",
                    options=[ev.event_id for ev in special_events],
                    format_func=lambda eid: next(
                        f"{ev.event_date.isoformat()} | {ev.event_type.title()}: {ev.title}"
                        for ev in special_events
                        if ev.event_id == eid
                    ),
                    key="cal_delete_event_id",
                )
                if st.button("Remove Selected Event", key="cal_delete_event_btn", width="stretch"):
                    st.session_state["calendar_special_events"] = [
                        ev for ev in special_events if ev.event_id != del_ev_id
                    ]
                    st.session_state["cal_flash"] = ("warning", f"Removed event {del_ev_id}.")
                    st.rerun()

            st.divider()
            sb1, sb2, sb3 = st.columns(3)
            if sb1.button(
                "Save Events",
                key="cal_save_events_btn",
                width="stretch",
            ):
                saved = save_special_events(special_events, events_path)
                st.session_state["cal_flash"] = (
                    "success",
                    f"Saved {len(special_events)} event(s) safely to {saved}.",
                )
                st.rerun()
            if sb2.button(
                "Load Saved",
                key="cal_load_events_btn",
                disabled=not events_path.exists(),
                width="stretch",
            ):
                loaded = load_special_events(events_path)
                st.session_state["calendar_special_events"] = loaded
                st.session_state["cal_flash"] = (
                    "info",
                    f"Loaded {len(loaded)} saved event(s).",
                )
                st.rerun()
            if sb3.button(
                "Reset Defaults",
                key="cal_reset_events_btn",
                width="stretch",
            ):
                st.session_state["calendar_special_events"] = default_special_events(date.today())
                st.session_state["cal_flash"] = ("info", "Reset holidays and events to school defaults.")
                st.rerun()


def _render_floor_plan_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    _render_tab_guide(
        "Pick a building, floor, day, and time to see which rooms are open, in use, missing a teacher, "
        "or have a conflict. Use the Available Room Finder below to locate an open classroom fast."
    )
    st.subheader(f"Campus 2D Floor Plan — Semester {schedule.semester_id}")

    buildings_and_floors = list_buildings_and_floors(schedule)
    if not buildings_and_floors:
        st.info("No rooms are configured in this semester.")
        return

    buildings = list(buildings_and_floors.keys())
    room_by_id = {r.room_id: r for r in schedule.rooms}
    all_room_ids = [
        r.room_id for r in sorted(schedule.rooms, key=lambda r: (r.building, int(r.floor), r.room_id))
    ]

    focus_target = st.session_state.get("floorplan_focus_target")
    if isinstance(focus_target, dict):
        if st.session_state.get("fp_applied_focus_target") != focus_target:
            target_bldg = focus_target.get("building")
            if target_bldg in buildings_and_floors:
                st.session_state["fp_building"] = target_bldg
                target_floor = int(focus_target.get("floor", buildings_and_floors[target_bldg][0]))
                if target_floor in buildings_and_floors[target_bldg]:
                    st.session_state["fp_floor"] = target_floor
            target_day = focus_target.get("day")
            if target_day in DAYS:
                st.session_state["fp_day"] = target_day
            target_hour = focus_target.get("hour")
            if target_hour is not None and int(target_hour) in HOURS:
                st.session_state["fp_hour"] = int(target_hour)
            target_room = focus_target.get("room_id")
            if target_room in all_room_ids:
                st.session_state["fp_inspected_room"] = target_room
            st.session_state["fp_applied_focus_target"] = copy.deepcopy(focus_target)

        fc_msg, fc_btn = st.columns([5, 1.5])
        fc_msg.info(
            f"Showing room from Calendar: Room `{focus_target.get('room_id')}` "
            f"({focus_target.get('building')}, Floor {focus_target.get('floor')}) "
            f"on {focus_target.get('day')} at {format_hour_12h(int(focus_target.get('hour', HOURS[0])))}."
        )
        fc_btn.button(
            "Clear Calendar Focus",
            key="fp_clear_calendar_focus",
            on_click=_on_clear_floorplan_focus,
            width="stretch",
        )

    # Ensure existing widget keys stay valid if building or semester changed.
    if st.session_state.get("fp_building") not in buildings:
        st.session_state["fp_building"] = buildings[0]
    active_bldg_floors = buildings_and_floors[st.session_state["fp_building"]]
    if st.session_state.get("fp_floor") not in active_bldg_floors:
        st.session_state["fp_floor"] = active_bldg_floors[0]

    c1, c2, c3, c4 = st.columns(4)
    selected_building = c1.selectbox("Building", options=buildings, key="fp_building")
    floors = buildings_and_floors[selected_building]
    if st.session_state.get("fp_floor") not in floors:
        st.session_state["fp_floor"] = floors[0]
    selected_floor = int(
        c2.selectbox("Floor", options=floors, format_func=lambda f: f"Floor {f}", key="fp_floor")
    )
    selected_day = c3.selectbox("Day", options=list(DAYS), key="fp_day")
    selected_hour = int(
        c4.selectbox(
            "Time",
            options=list(HOURS),
            format_func=lambda h: format_time_range_12h(h, h + 1),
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
    m2.metric("Open", int(status_counts.get("available", 0)))
    m3.metric("Class in Session", int(status_counts.get("occupied", 0)))
    m4.metric("Needs a Teacher", int(status_counts.get("unstaffed", 0)))
    m5.metric("Room Problem", int(status_counts.get("conflict", 0)))

    floor_room_ids = snapshot["room_id"].tolist() if not snapshot.empty else []
    opt_c1, opt_c2 = st.columns(2)
    inspect_all_campus = opt_c1.checkbox(
        "Let me inspect rooms in any building or floor",
        value=False,
        key="fp_inspect_all_campus",
    )
    use_custom_overlay = opt_c2.checkbox(
        "Show my Custom Floor Plan drawing",
        value=False,
        key="fp_use_custom_overlay",
    )
    inspector_options = all_room_ids if inspect_all_campus else (floor_room_ids or all_room_ids)
    if st.session_state.get("fp_inspected_room") not in inspector_options:
        st.session_state["fp_inspected_room"] = inspector_options[0]
    inspected_room_id = st.selectbox(
        "Choose a Room to Highlight & Inspect",
        options=inspector_options,
        format_func=lambda rid: format_room_friendly(room_by_id[rid]) if rid in room_by_id else rid,
        key="fp_inspected_room",
    )

    st.markdown(
        "<div style='display:flex; flex-wrap:wrap; gap:18px; align-items:center; "
        "padding:10px 14px; margin:4px 0 10px 0; border-radius:8px; "
        "background-color:rgba(148,163,184,0.14); font-size:15.5px; font-weight:600;'>"
        "<span><span style='display:inline-block;width:13px;height:13px;border-radius:3px;"
        "background:#22C55E;margin-right:6px;vertical-align:middle;'></span>Green = Open</span>"
        "<span><span style='display:inline-block;width:13px;height:13px;border-radius:3px;"
        "background:#3B82F6;margin-right:6px;vertical-align:middle;'></span>Blue = Class in Session</span>"
        "<span><span style='display:inline-block;width:13px;height:13px;border-radius:3px;"
        "background:#F59E0B;margin-right:6px;vertical-align:middle;'></span>Orange = Needs a Teacher</span>"
        "<span><span style='display:inline-block;width:13px;height:13px;border-radius:3px;"
        "background:#EF4444;margin-right:6px;vertical-align:middle;'></span>Red = Room Problem</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    rendered_custom = False
    if use_custom_overlay:
        fp_state = _ensure_floorplan_editor_state(schedule)
        custom_bldg = next(
            (b for b in fp_state.plan.buildings if b.building_id == selected_building),
            None,
        )
        custom_floor = (
            next(
                (fl for fl in custom_bldg.floors if int(fl.floor_number) == selected_floor),
                None,
            )
            if custom_bldg is not None
            else None
        )
        if custom_floor is not None:
            matched_item = next(
                (r.item_id for r in custom_floor.rooms if r.linked_room_id == inspected_room_id),
                None,
            )
            custom_fig = build_custom_floorplan_preview_figure(
                fp_state.plan,
                building_id=selected_building,
                floor_number=selected_floor,
                schedule=schedule,
                day=selected_day,
                hour=selected_hour,
                selected_item_id=matched_item,
            )
            st.plotly_chart(custom_fig, width="stretch", theme=None, key="fp_custom_overlay_chart")
            rendered_custom = True
        else:
            st.caption(
                f"Your custom floor plan does not include {selected_building} Floor {selected_floor}; "
                "showing the standard campus map instead."
            )

    if not rendered_custom:
        floor_fig = build_floor_plan_figure(
            schedule,
            building=selected_building,
            floor=selected_floor,
            day=selected_day,
            hour=selected_hour,
            selected_room_id=inspected_room_id if inspected_room_id in floor_room_ids else None,
        )
        st.plotly_chart(floor_fig, width="stretch", theme=None)

    flagged = (
        snapshot[snapshot["has_conflict"] | snapshot["has_unstaffed"]]
        if not snapshot.empty
        else pd.DataFrame()
    )
    selected_slot_text = f"{selected_day} {format_time_range_12h(selected_hour, selected_hour + 1)}"
    if not flagged.empty:
        st.error(
            f"{len(flagged)} room(s) on {selected_building} Floor {selected_floor} have "
            f"a conflict or missing teacher on {selected_slot_text}."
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
            f"All rooms on {selected_building} Floor {selected_floor} look good on {selected_slot_text}."
        )

    st.divider()
    insp_col, finder_col = st.columns(2)
    with insp_col:
        st.markdown(f"#### Classroom Schedule — Room {inspected_room_id} ({selected_day})")
        room_summary, daily_df = inspect_room_daily_schedule(
            schedule,
            inspected_room_id,
            selected_day,
        )
        st.caption(
            f"{room_summary['building']}, Floor {room_summary['floor']} | "
            f"{'Lab' if room_summary['is_lab'] else 'Classroom'} | "
            f"Seats {room_summary['capacity']}"
        )
        im1, im2, im3 = st.columns(3)
        im1.metric("Classes Today", room_summary["total_sections_today"])
        im2.metric("Room Problems", room_summary["conflict_count"])
        im3.metric("Needs a Teacher", room_summary["unstaffed_count"])
        if daily_df.empty:
            st.info(f"Room {inspected_room_id} is open all day on {selected_day}.")
        else:
            daily_display = daily_df.copy()
            daily_display["Time"] = daily_display.apply(
                lambda r: format_time_range_12h(int(r["start_hour"]), int(r["end_hour"])),
                axis=1,
            )
            daily_display["Teacher"] = daily_display.apply(
                lambda r: (
                    f"{r['instructor_name']} ({'Active' if r['instructor_active'] else 'Inactive'})"
                ),
                axis=1,
            )
            daily_display["Status"] = daily_display["issues"].apply(
                lambda xs: ", ".join(xs) if xs else "All Good"
            )
            st.dataframe(
                daily_display[
                    [
                        "Time",
                        "course_id",
                        "Teacher",
                        "enrolled_count",
                        "capacity",
                        "is_pinned",
                        "Status",
                    ]
                ].rename(
                    columns={
                        "course_id": "Course",
                        "enrolled_count": "Students",
                        "capacity": "Seats",
                        "is_pinned": "Locked",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with finder_col:
        st.markdown("#### Find an Open Room")
        fc1, fc2, fc3 = st.columns(3)
        find_day = fc1.selectbox("Day", options=list(DAYS), index=list(DAYS).index(selected_day), key="finder_day")
        find_start = int(
            fc2.selectbox(
                "Start Time",
                options=list(HOURS),
                index=list(HOURS).index(selected_hour),
                format_func=format_hour_12h,
                key="finder_start",
            )
        )
        end_options = list(range(find_start + 1, HOURS[-1] + 2))
        find_end = int(
            fc3.selectbox(
                "End Time",
                options=end_options,
                index=0,
                format_func=format_hour_12h,
                key="finder_end",
            )
        )
        fc4, fc5, fc6 = st.columns(3)
        find_min_cap = int(
            fc4.number_input("Minimum Seats", min_value=1, max_value=300, value=25, step=5, key="finder_cap")
        )
        find_bldg = fc5.selectbox("Building", options=["All"] + buildings, key="finder_bldg")
        floor_filter_opts = (
            ["All"] + buildings_and_floors[find_bldg]
            if find_bldg != "All"
            else ["All"] + sorted({f for fls in buildings_and_floors.values() for f in fls})
        )
        find_floor = fc6.selectbox("Floor", options=floor_filter_opts, key="finder_floor")
        find_lab = st.checkbox("Must be a Lab room", value=False, key="finder_lab")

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
            f"Found {len(avail_df)} open room(s) on {find_day} "
            f"{format_time_range_12h(find_start, find_end)}."
        )
        if avail_df.empty:
            st.warning("No open rooms match your filters for that time.")
        else:
            st.dataframe(avail_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Floor Plan Before vs After Automatic Fixing")
    if wb_state.last_opt_result is None or wb_state.last_before_clean is None:
        st.info(
            "Click **Fix All Problems Automatically** at the top of the page to compare Before vs After 2D floor plans."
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
        cs1.metric("Room Changes", comp_summary["moved_room_count"])
        cs2.metric("Time Changes", comp_summary["moved_slot_count"])
        cs3.metric(
            "Rooms with Problems",
            comp_summary["after_conflict_rooms"],
            delta=comp_summary["after_conflict_rooms"] - comp_summary["before_conflict_rooms"],
            delta_color="inverse",
        )
        cs4.metric(
            "Rooms Needing a Teacher",
            comp_summary["after_unstaffed_rooms"],
            delta=comp_summary["after_unstaffed_rooms"] - comp_summary["before_unstaffed_rooms"],
            delta_color="inverse",
        )

        col_before, col_after = st.columns(2)
        with col_before:
            st.markdown("**Before Automatic Fixing**")
            st.plotly_chart(
                build_floor_plan_figure(
                    before_sched,
                    building=selected_building,
                    floor=selected_floor,
                    day=selected_day,
                    hour=selected_hour,
                ),
                width="stretch",
                theme=None,
            )
        with col_after:
            st.markdown("**After Automatic Fixing**")
            st.plotly_chart(
                build_floor_plan_figure(
                    after_sched,
                    building=selected_building,
                    floor=selected_floor,
                    day=selected_day,
                    hour=selected_hour,
                ),
                width="stretch",
                theme=None,
            )

        if comp_df.empty:
            st.caption("No classes were in this floor at the selected day and time before or after.")
        else:
            st.dataframe(comp_df, width="stretch", hide_index=True)


def _render_floorplan_editor_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    fp_state = _ensure_floorplan_editor_state(schedule)
    plan: CustomFloorPlan = fp_state.plan
    custom_path = _REPO_ROOT / DEFAULT_CUSTOM_FLOORPLAN_PATH

    _render_tab_guide(
        "Draw and arrange rooms, hallways, stairs, and doors on your campus map. "
        "Editing this drawing never changes your class schedules unless you explicitly add a new room to the schedule."
    )
    st.subheader(f"Floor Plan Drawing Editor — {plan.name}")
    st.caption(
        "Tip: Click a room box to select it, drag to move it, or drag its blue corner handle to resize it. "
        "Use Undo Drawing anytime if you want to step back."
    )

    fpe_flash = st.session_state.pop("fpe_flash", None)
    if fpe_flash is not None:
        level, msg = fpe_flash
        getattr(st, level if level in ("success", "warning", "error") else "info")(msg)

    # Top toolbar: Undo / Redo / Save / Load / Download / Preview Mode
    tb1, tb2, tb3, tb4, tb5, tb6 = st.columns([1.1, 1.0, 1.6, 1.2, 1.4, 1.6])
    if tb1.button(
        "Undo Drawing",
        key="fpe_undo_btn",
        disabled=len(fp_state.undo_stack) == 0,
        width="stretch",
    ):
        _commit_floorplan_state(
            undo_floorplan_edit(fp_state),
            "info",
            "Undid the last floor plan drawing edit.",
        )
    if tb2.button(
        "Redo",
        key="fpe_redo_btn",
        disabled=len(fp_state.redo_stack) == 0,
        width="stretch",
    ):
        _commit_floorplan_state(
            redo_floorplan_edit(fp_state),
            "info",
            "Reapplied the floor plan drawing edit.",
        )
    if tb3.button(
        "Save Drawing",
        key="fpe_save_btn",
        width="stretch",
    ):
        saved = save_custom_floorplan(plan, custom_path)
        st.session_state["fpe_flash"] = ("success", f"Saved your floor plan drawing safely to {saved}.")
        st.rerun()
    if tb4.button(
        "Load Saved",
        key="fpe_load_btn",
        disabled=not custom_path.exists(),
        width="stretch",
    ):
        loaded_plan = load_custom_floorplan(custom_path)
        st.session_state["fp_selected_item"] = None
        _commit_floorplan_state(
            create_editor_state(loaded_plan),
            "success",
            f"Loaded your saved floor plan drawing from {custom_path}.",
        )
    tb5.download_button(
        "Download Backup",
        data=json.dumps(plan.to_dict(), indent=2) + "\n",
        file_name="custom_floorplan.json",
        mime="application/json",
        key="fpe_download_json",
        width="stretch",
    )
    preview_mode = tb6.checkbox(
        "Preview Live Schedule",
        value=False,
        key="fpe_preview_mode",
    )

    rc_chk, rc_btn = st.columns([3.5, 1.5])
    confirm_fpe_reset = rc_chk.checkbox(
        "Yes, I am sure I want to reset this floor plan drawing to its starting layout",
        value=False,
        key="confirm_fpe_reset",
    )
    if rc_btn.button(
        "Reset Floor Plan",
        key="fpe_reset_btn",
        disabled=not confirm_fpe_reset,
        width="stretch",
    ):
        st.session_state["fp_selected_item"] = None
        _commit_floorplan_state(
            reset_floorplan_editor(fp_state),
            "info",
            "Reset the floor plan drawing to its starting layout.",
        )

    building_ids = [b.building_id for b in plan.buildings]
    bldg_by_id = {b.building_id: b for b in plan.buildings}

    sel_bldg_id: str | None = None
    sel_floor_num: int | None = None
    current_floor: FloorLayout | None = None

    if building_ids:
        if st.session_state.get("fpe_selected_building") not in building_ids:
            st.session_state["fpe_selected_building"] = building_ids[0]
        sel_c1, sel_c2, sel_c3, sel_c4 = st.columns([2, 2, 1.5, 1.5])
        sel_bldg_id = sel_c1.selectbox(
            "Building",
            options=building_ids,
            format_func=lambda bid: f"{bldg_by_id[bid].name} ({bid})",
            key="fpe_selected_building",
        )
        active_bldg = bldg_by_id[sel_bldg_id]
        floor_nums = [int(fl.floor_number) for fl in active_bldg.floors]
        if floor_nums:
            if st.session_state.get("fpe_selected_floor") not in floor_nums:
                st.session_state["fpe_selected_floor"] = floor_nums[0]
            sel_floor_num = int(
                sel_c2.selectbox(
                    "Floor",
                    options=floor_nums,
                    format_func=lambda f: f"Floor {f}",
                    key="fpe_selected_floor",
                )
            )
            current_floor = next(
                fl for fl in active_bldg.floors if int(fl.floor_number) == sel_floor_num
            )
        else:
            sel_c2.info("No floors in this building yet.")

        preview_day = sel_c3.selectbox(
            "Preview Day",
            options=list(DAYS),
            disabled=not preview_mode,
            key="fpe_preview_day",
        )
        preview_hour = int(
            sel_c4.selectbox(
                "Preview Time",
                options=list(HOURS),
                format_func=lambda h: format_time_range_12h(h, h + 1),
                disabled=not preview_mode,
                key="fpe_preview_hour",
            )
        )
    else:
        st.info("No buildings exist in this custom floor plan. Use **Building & Floor Management** below to add one.")
        preview_day = DAYS[0]
        preview_hour = HOURS[0]

    # Interactive Hybrid SVG Drag-and-Drop Canvas + Live Preview
    selected_item: tuple[str, str] | None = st.session_state.get("fp_selected_item")
    if current_floor is not None and sel_bldg_id is not None and sel_floor_num is not None:
        valid_room_ids = {r.item_id for r in current_floor.rooms}
        valid_fixture_ids = {f.fixture_id for f in current_floor.fixtures}
        if selected_item is not None:
            sel_kind, sel_id_val = selected_item
            if (sel_kind == "room" and sel_id_val not in valid_room_ids) or (
                sel_kind == "fixture" and sel_id_val not in valid_fixture_ids
            ):
                selected_item = None
                st.session_state["fp_selected_item"] = None

        selected_id_str = selected_item[1] if selected_item is not None else None
        canvas_preview_statuses = (
            build_canvas_preview_statuses(
                current_floor,
                schedule,
                day=preview_day,
                hour=preview_hour,
            )
            if preview_mode
            else {}
        )

        canvas_event = render_floorplan_canvas(
            floor_layout=current_floor,
            selected_id=selected_id_str,
            preview_statuses=canvas_preview_statuses,
            key=f"fpe_canvas_{sel_bldg_id}_{sel_floor_num}",
        )
        new_fp_state, new_last_id, new_selected, changed = process_floorplan_canvas_event(
            fp_state,
            canvas_event,
            st.session_state.get("fp_last_canvas_event_id"),
            building_id=sel_bldg_id,
            floor_number=sel_floor_num,
            selected_item=selected_item,
        )
        if new_last_id != st.session_state.get("fp_last_canvas_event_id"):
            st.session_state["fp_last_canvas_event_id"] = new_last_id
        if changed:
            st.session_state["floorplan_editor_state"] = new_fp_state
            st.session_state["fp_selected_item"] = new_selected
            st.rerun()

        if preview_mode:
            st.markdown(
                f"#### Live Schedule Preview — {bldg_by_id[sel_bldg_id].name} "
                f"Floor {sel_floor_num} ({preview_day} {format_time_range_12h(preview_hour, preview_hour + 1)})"
            )
            preview_fig = build_custom_floorplan_preview_figure(
                plan,
                building_id=sel_bldg_id,
                floor_number=sel_floor_num,
                schedule=schedule,
                day=preview_day,
                hour=preview_hour,
                selected_item_id=selected_id_str,
            )
            st.plotly_chart(preview_fig, width="stretch", theme=None, key="fpe_live_preview_chart")

    # Building & Floor Management expander
    with st.expander("Building & Floor Management", expanded=(current_floor is None)):
        bm_col, fm_col = st.columns(2)
        with bm_col:
            st.markdown("##### Buildings")
            with st.form("fpe_create_building_form"):
                new_bldg_id = st.text_input("New Building ID", value="")
                new_bldg_name = st.text_input("Display Name (optional)", value="")
                if st.form_submit_button("Create Building", type="primary"):
                    try:
                        updated = create_building(
                            plan,
                            building_id=new_bldg_id,
                            name=new_bldg_name.strip() or None,
                        )
                        _commit_floorplan_state(
                            apply_floorplan_edit(fp_state, updated, f"Created building {new_bldg_id}."),
                            "success",
                            f"Created building {new_bldg_id}.",
                        )
                    except ValueError as exc:
                        st.error(str(exc))

            if sel_bldg_id is not None:
                with st.form(f"fpe_rename_building_form_{sel_bldg_id}"):
                    rename_val = st.text_input(
                        f"Rename '{sel_bldg_id}'",
                        value=bldg_by_id[sel_bldg_id].name,
                    )
                    if st.form_submit_button("Rename Building"):
                        try:
                            updated = rename_building(plan, sel_bldg_id, rename_val)
                            _commit_floorplan_state(
                                apply_floorplan_edit(
                                    fp_state,
                                    updated,
                                    f"Renamed building {sel_bldg_id} to '{rename_val}'.",
                                ),
                                "success",
                                f"Renamed building {sel_bldg_id} to '{rename_val}'.",
                            )
                        except ValueError as exc:
                            st.error(str(exc))

                confirm_del_bldg = st.checkbox(
                    f"Yes, I am sure I want to delete building {sel_bldg_id} from the drawing",
                    value=False,
                    key="confirm_delete_building",
                )
                if st.button(
                    f"Delete Building {sel_bldg_id}",
                    key=f"fpe_delete_bldg_{sel_bldg_id}",
                    disabled=not confirm_del_bldg,
                ):
                    try:
                        updated = delete_building(plan, sel_bldg_id)
                        st.session_state["fp_selected_item"] = None
                        _commit_floorplan_state(
                            apply_floorplan_edit(fp_state, updated, f"Deleted building {sel_bldg_id}."),
                            "warning",
                            f"Deleted building {sel_bldg_id} from the floor plan drawing.",
                        )
                    except ValueError as exc:
                        st.error(str(exc))

        with fm_col:
            st.markdown("##### Floors")
            if sel_bldg_id is None:
                st.info("Create a building first to add floors.")
            else:
                existing_floors = [int(fl.floor_number) for fl in bldg_by_id[sel_bldg_id].floors]
                next_floor_default = (max(existing_floors) + 1) if existing_floors else 1
                with st.form(f"fpe_add_floor_form_{sel_bldg_id}"):
                    nf_num = int(
                        st.number_input("Floor Number", min_value=-5, max_value=99, value=next_floor_default, step=1)
                    )
                    nfc1, nfc2, nfc3 = st.columns(3)
                    nf_w = float(nfc1.number_input("Width", min_value=20.0, max_value=500.0, value=120.0, step=10.0))
                    nf_h = float(nfc2.number_input("Height", min_value=20.0, max_value=500.0, value=80.0, step=10.0))
                    nf_grid = float(nfc3.number_input("Grid Size", min_value=0.0, max_value=50.0, value=5.0, step=1.0))
                    if st.form_submit_button("Add Floor", type="primary"):
                        try:
                            updated = create_floor(
                                plan,
                                sel_bldg_id,
                                floor_number=nf_num,
                                width=nf_w,
                                height=nf_h,
                                grid_size=nf_grid,
                            )
                            _commit_floorplan_state(
                                apply_floorplan_edit(
                                    fp_state,
                                    updated,
                                    f"Added floor {nf_num} to building {sel_bldg_id}.",
                                ),
                                "success",
                                f"Added floor {nf_num} to {sel_bldg_id}.",
                            )
                        except ValueError as exc:
                            st.error(str(exc))

                if current_floor is not None and sel_floor_num is not None:
                    with st.form(f"fpe_update_floor_form_{sel_bldg_id}_{sel_floor_num}"):
                        st.caption(f"Update Active Floor {sel_floor_num}")
                        ufc1, ufc2, ufc3 = st.columns(3)
                        uf_w = float(
                            ufc1.number_input(
                                "Width",
                                min_value=20.0,
                                max_value=500.0,
                                value=float(current_floor.width),
                                step=10.0,
                            )
                        )
                        uf_h = float(
                            ufc2.number_input(
                                "Height",
                                min_value=20.0,
                                max_value=500.0,
                                value=float(current_floor.height),
                                step=10.0,
                            )
                        )
                        uf_grid = float(
                            ufc3.number_input(
                                "Grid Size",
                                min_value=0.0,
                                max_value=50.0,
                                value=float(current_floor.grid_size),
                                step=1.0,
                            )
                        )
                        if st.form_submit_button("Update Floor Canvas"):
                            try:
                                updated = update_floor(
                                    plan,
                                    sel_bldg_id,
                                    sel_floor_num,
                                    width=uf_w,
                                    height=uf_h,
                                    grid_size=uf_grid,
                                )
                                _commit_floorplan_state(
                                    apply_floorplan_edit(
                                        fp_state,
                                        updated,
                                        f"Updated floor {sel_floor_num} in {sel_bldg_id} "
                                        f"({uf_w:.0f}x{uf_h:.0f}, grid={uf_grid:.1f}).",
                                    ),
                                    "success",
                                    f"Updated floor {sel_floor_num} dimensions/grid.",
                                )
                            except ValueError as exc:
                                st.error(str(exc))

                    confirm_del_floor = st.checkbox(
                        f"Yes, I am sure I want to delete Floor {sel_floor_num} from the drawing",
                        value=False,
                        key="confirm_delete_floor",
                    )
                    if st.button(
                        f"Delete Floor {sel_floor_num}",
                        key=f"fpe_delete_floor_{sel_bldg_id}_{sel_floor_num}",
                        disabled=not confirm_del_floor,
                    ):
                        try:
                            updated = delete_floor(plan, sel_bldg_id, sel_floor_num)
                            st.session_state["fp_selected_item"] = None
                            _commit_floorplan_state(
                                apply_floorplan_edit(
                                    fp_state,
                                    updated,
                                    f"Deleted floor {sel_floor_num} from {sel_bldg_id}.",
                                ),
                                "warning",
                                f"Deleted floor {sel_floor_num} from {sel_bldg_id}.",
                            )
                        except ValueError as exc:
                            st.error(str(exc))

    # Room & Fixture Properties / CRUD Panel
    if current_floor is None or sel_bldg_id is None or sel_floor_num is None:
        return

    schedule_room_ids = sorted(r.room_id for r in schedule.rooms)
    schedule_room_set = set(schedule_room_ids)
    link_options = [""] + schedule_room_ids

    st.divider()
    room_select_key = f"fpe_edit_room_select_{sel_bldg_id}_{sel_floor_num}"
    fixture_select_key = f"fpe_edit_fixture_select_{sel_bldg_id}_{sel_floor_num}"
    room_ids_on_floor = [r.item_id for r in current_floor.rooms]
    fx_ids = [f.fixture_id for f in current_floor.fixtures]

    if selected_item != st.session_state.get("fpe_synced_selected_item"):
        if selected_item is not None:
            if selected_item[0] == "room" and selected_item[1] in room_ids_on_floor:
                st.session_state[room_select_key] = selected_item[1]
            elif selected_item[0] == "fixture" and selected_item[1] in fx_ids:
                st.session_state[fixture_select_key] = selected_item[1]
        st.session_state["fpe_synced_selected_item"] = selected_item

    room_tab, add_room_tab, fixture_tab = st.tabs(
        ["Edit Selected Room", "Add Room", "Fixtures (Add / Edit / Delete)"]
    )

    with room_tab:
        if not current_floor.rooms:
            st.info("No rooms on this floor yet. Switch to **Add Room** to create one.")
        else:
            room_by_item_id = {r.item_id: r for r in current_floor.rooms}
            if st.session_state.get(room_select_key) not in room_ids_on_floor:
                st.session_state[room_select_key] = room_ids_on_floor[0]

            chosen_room_id = st.selectbox(
                "Select Room Item",
                options=room_ids_on_floor,
                format_func=lambda iid: (
                    f"{room_by_item_id[iid].name} ({iid})"
                    + (
                        f" -> Linked: {room_by_item_id[iid].linked_room_id}"
                        if room_by_item_id[iid].linked_room_id
                        else " [Visual Only]"
                    )
                ),
                key=room_select_key,
            )
            sel_room = room_by_item_id[chosen_room_id]
            is_linked_to_schedule = (
                sel_room.linked_room_id is not None
                and sel_room.linked_room_id in schedule_room_set
            )
            st.caption(
                f"Item ID: `{sel_room.item_id}` | Rotation: {sel_room.rotation}° | "
                + (
                    f"Linked to schedule room `{sel_room.linked_room_id}`"
                    if is_linked_to_schedule
                    else "Visual Only (not linked to a working schedule room)"
                )
            )

            with st.form(f"fpe_edit_room_form_{sel_room.item_id}"):
                rc1, rc2, rc3 = st.columns(3)
                ed_name = rc1.text_input("Room Name", value=sel_room.name)
                ed_cap = int(
                    rc2.number_input("Capacity", min_value=1, max_value=500, value=int(sel_room.capacity), step=5)
                )
                ed_type = rc3.selectbox(
                    "Room Type",
                    options=list(ROOM_TYPES),
                    index=list(ROOM_TYPES).index(sel_room.room_type),
                )

                rc4, rc5, rc6, rc7 = st.columns(4)
                ed_x = float(rc4.number_input("X", value=float(sel_room.x), step=1.0))
                ed_y = float(rc5.number_input("Y", value=float(sel_room.y), step=1.0))
                ed_w = float(rc6.number_input("Width", min_value=1.0, value=float(sel_room.width), step=1.0))
                ed_h = float(rc7.number_input("Height", min_value=1.0, value=float(sel_room.height), step=1.0))

                curr_link = sel_room.linked_room_id or ""
                link_opts_with_curr = (
                    link_options if curr_link in link_options else ["", curr_link] + schedule_room_ids
                )
                ed_link = st.selectbox(
                    "Linked Schedule Room (optional)",
                    options=link_opts_with_curr,
                    index=link_opts_with_curr.index(curr_link),
                    format_func=lambda rid: "(Unlinked — Visual Only)" if not rid else rid,
                )
                ed_snap = st.checkbox("Snap coordinates & dimensions to grid", value=True)
                if st.form_submit_button("Save Room Properties", type="primary"):
                    try:
                        updated = move_room(
                            plan,
                            sel_bldg_id,
                            sel_floor_num,
                            sel_room.item_id,
                            x=ed_x,
                            y=ed_y,
                            snap=ed_snap,
                        )
                        updated = resize_room(
                            updated,
                            sel_bldg_id,
                            sel_floor_num,
                            sel_room.item_id,
                            width=ed_w,
                            height=ed_h,
                            snap=ed_snap,
                        )
                        updated = update_room_properties(
                            updated,
                            sel_bldg_id,
                            sel_floor_num,
                            sel_room.item_id,
                            name=ed_name,
                            capacity=ed_cap,
                            room_type=ed_type,
                            linked_room_id=ed_link if ed_link else None,
                        )
                        st.session_state["fp_selected_item"] = ("room", sel_room.item_id)
                        _commit_floorplan_state(
                            apply_floorplan_edit(fp_state, updated, f"Updated room {sel_room.item_id} ({ed_name})."),
                            "success",
                            f"Updated room '{ed_name}'.",
                        )
                    except ValueError as exc:
                        st.error(str(exc))

            act1, act2, act3 = st.columns(3)
            if act1.button(
                "Rotate 90°",
                key=f"fpe_rotate_room_{sel_room.item_id}",
                width="stretch",
            ):
                updated = rotate_room(plan, sel_bldg_id, sel_floor_num, sel_room.item_id, degrees=90)
                st.session_state["fp_selected_item"] = ("room", sel_room.item_id)
                _commit_floorplan_state(
                    apply_floorplan_edit(fp_state, updated, f"Rotated room {sel_room.item_id} by 90 deg."),
                    "info",
                    f"Rotated room {sel_room.name} by 90°.",
                )

            if act2.button(
                "Delete Room from Drawing",
                key=f"fpe_delete_room_{sel_room.item_id}",
                width="stretch",
            ):
                updated = delete_room(plan, sel_bldg_id, sel_floor_num, sel_room.item_id)
                st.session_state["fp_selected_item"] = None
                _commit_floorplan_state(
                    apply_floorplan_edit(fp_state, updated, f"Deleted visual room {sel_room.item_id}."),
                    "warning",
                    f"Removed room '{sel_room.name}' from the drawing (class schedules are untouched).",
                )

            if not is_linked_to_schedule:
                if act3.button(
                    "Add Room to Working Schedule",
                    key=f"fpe_promote_room_{sel_room.item_id}",
                    type="primary",
                    width="stretch",
                ):
                    try:
                        new_fp_state, new_wb_state, created_room = promote_floorplan_room_in_workbench(
                            fp_state,
                            wb_state,
                            building_id=sel_bldg_id,
                            floor_number=sel_floor_num,
                            item_id=sel_room.item_id,
                        )
                        st.session_state["floorplan_editor_state"] = new_fp_state
                        st.session_state["fp_selected_item"] = ("room", sel_room.item_id)
                        _commit_state(
                            new_wb_state,
                            "success",
                            f"Added drawn room '{sel_room.name}' to the working schedule as `{created_room.room_id}`.",
                        )
                    except ValueError as exc:
                        st.error(str(exc))
            st.caption(
                "Safe: only removes the box from this drawing; class schedules are untouched."
            )

    with add_room_tab:
        st.markdown(f"##### Add Visual Room to {bldg_by_id[sel_bldg_id].name} Floor {sel_floor_num}")
        with st.form(f"fpe_add_room_form_{sel_bldg_id}_{sel_floor_num}"):
            ar1, ar2, ar3 = st.columns(3)
            ar_name = ar1.text_input("Room Name", value="")
            ar_cap = int(ar2.number_input("Capacity", min_value=1, max_value=500, value=30, step=5))
            ar_type = ar3.selectbox("Room Type", options=list(ROOM_TYPES), index=0)

            ar4, ar5, ar6, ar7 = st.columns(4)
            ar_x = float(ar4.number_input("X", value=10.0, step=5.0))
            ar_y = float(ar5.number_input("Y", value=10.0, step=5.0))
            ar_w = float(ar6.number_input("Width", min_value=1.0, value=12.0, step=1.0))
            ar_h = float(ar7.number_input("Height", min_value=1.0, value=8.0, step=1.0))

            ar_link = st.selectbox(
                "Link to Existing Schedule Room (optional)",
                options=link_options,
                format_func=lambda rid: "(Unlinked — Visual Only)" if not rid else rid,
            )
            ar_snap = st.checkbox("Snap to grid", value=True)
            if st.form_submit_button("Add Room", type="primary"):
                try:
                    updated = add_room(
                        plan,
                        sel_bldg_id,
                        sel_floor_num,
                        name=ar_name,
                        x=ar_x,
                        y=ar_y,
                        width=ar_w,
                        height=ar_h,
                        capacity=ar_cap,
                        room_type=ar_type,
                        linked_room_id=ar_link if ar_link else None,
                        snap=ar_snap,
                    )
                    new_item = next(
                        fl
                        for b in updated.buildings
                        if b.building_id == sel_bldg_id
                        for fl in b.floors
                        if int(fl.floor_number) == sel_floor_num
                    ).rooms[-1]
                    st.session_state["fp_selected_item"] = ("room", new_item.item_id)
                    _commit_floorplan_state(
                        apply_floorplan_edit(fp_state, updated, f"Added room {new_item.item_id} ({new_item.name})."),
                        "success",
                        f"Added visual room '{new_item.name}' ({new_item.item_id}).",
                    )
                except ValueError as exc:
                    st.error(str(exc))

    with fixture_tab:
        fx_add_col, fx_edit_col = st.columns(2)
        with fx_add_col:
            st.markdown("##### Add Fixture")
            with st.form(f"fpe_add_fixture_form_{sel_bldg_id}_{sel_floor_num}"):
                fx_kind = st.selectbox("Fixture Kind", options=list(FIXTURE_KINDS))
                fx_label = st.text_input("Label", value="North Corridor")
                fxc1, fxc2 = st.columns(2)
                fx_x = float(fxc1.number_input("X", value=10.0, step=5.0))
                fx_y = float(fxc2.number_input("Y", value=55.0, step=5.0))
                fxc3, fxc4, fxc5 = st.columns(3)
                fx_w = float(fxc3.number_input("Width", min_value=1.0, value=16.0, step=1.0))
                fx_h = float(fxc4.number_input("Height", min_value=1.0, value=5.0, step=1.0))
                fx_rot = int(fxc5.selectbox("Rotation", options=list(VALID_ROTATIONS), index=0))
                fx_snap = st.checkbox("Snap to grid", value=True)
                if st.form_submit_button("Add Fixture", type="primary"):
                    try:
                        updated = add_fixture(
                            plan,
                            sel_bldg_id,
                            sel_floor_num,
                            kind=fx_kind,
                            label=fx_label,
                            x=fx_x,
                            y=fx_y,
                            width=fx_w,
                            height=fx_h,
                            rotation=fx_rot,
                            snap=fx_snap,
                        )
                        new_fx = next(
                            fl
                            for b in updated.buildings
                            if b.building_id == sel_bldg_id
                            for fl in b.floors
                            if int(fl.floor_number) == sel_floor_num
                        ).fixtures[-1]
                        st.session_state["fp_selected_item"] = ("fixture", new_fx.fixture_id)
                        _commit_floorplan_state(
                            apply_floorplan_edit(
                                fp_state,
                                updated,
                                f"Added {fx_kind} fixture {new_fx.fixture_id} ({new_fx.label}).",
                            ),
                            "success",
                            f"Added fixture '{new_fx.label}' ({new_fx.kind}).",
                        )
                    except ValueError as exc:
                        st.error(str(exc))

        with fx_edit_col:
            st.markdown("##### Edit / Delete Fixture")
            if not current_floor.fixtures:
                st.info("No fixtures on this floor yet.")
            else:
                fx_by_id = {f.fixture_id: f for f in current_floor.fixtures}
                if st.session_state.get(fixture_select_key) not in fx_ids:
                    st.session_state[fixture_select_key] = fx_ids[0]

                chosen_fx_id = st.selectbox(
                    "Select Fixture",
                    options=fx_ids,
                    format_func=lambda fid: f"{fx_by_id[fid].label} [{fx_by_id[fid].kind}] ({fid})",
                    key=fixture_select_key,
                )
                sel_fx = fx_by_id[chosen_fx_id]

                with st.form(f"fpe_edit_fixture_form_{sel_fx.fixture_id}"):
                    ef_kind = st.selectbox(
                        "Kind",
                        options=list(FIXTURE_KINDS),
                        index=list(FIXTURE_KINDS).index(sel_fx.kind),
                    )
                    ef_label = st.text_input("Label", value=sel_fx.label)
                    efc1, efc2 = st.columns(2)
                    ef_x = float(efc1.number_input("X", value=float(sel_fx.x), step=1.0))
                    ef_y = float(efc2.number_input("Y", value=float(sel_fx.y), step=1.0))
                    efc3, efc4, efc5 = st.columns(3)
                    ef_w = float(efc3.number_input("Width", min_value=1.0, value=float(sel_fx.width), step=1.0))
                    ef_h = float(efc4.number_input("Height", min_value=1.0, value=float(sel_fx.height), step=1.0))
                    ef_rot = int(
                        efc5.selectbox(
                            "Rotation",
                            options=list(VALID_ROTATIONS),
                            index=list(VALID_ROTATIONS).index(int(sel_fx.rotation)),
                        )
                    )
                    ef_snap = st.checkbox("Snap to grid", value=True)
                    if st.form_submit_button("Update Fixture", type="primary"):
                        try:
                            updated = move_fixture(
                                plan,
                                sel_bldg_id,
                                sel_floor_num,
                                sel_fx.fixture_id,
                                x=ef_x,
                                y=ef_y,
                                snap=ef_snap,
                            )
                            updated = update_fixture(
                                updated,
                                sel_bldg_id,
                                sel_floor_num,
                                sel_fx.fixture_id,
                                kind=ef_kind,
                                label=ef_label,
                                width=ef_w,
                                height=ef_h,
                                rotation=ef_rot,
                                snap=ef_snap,
                            )
                            st.session_state["fp_selected_item"] = ("fixture", sel_fx.fixture_id)
                            _commit_floorplan_state(
                                apply_floorplan_edit(fp_state, updated, f"Updated fixture {sel_fx.fixture_id}."),
                                "success",
                                f"Updated fixture '{ef_label}'.",
                            )
                        except ValueError as exc:
                            st.error(str(exc))

                if st.button(
                    f"Delete Fixture {sel_fx.fixture_id}",
                    key=f"fpe_delete_fixture_{sel_fx.fixture_id}",
                    width="stretch",
                ):
                    updated = delete_fixture(plan, sel_bldg_id, sel_floor_num, sel_fx.fixture_id)
                    st.session_state["fp_selected_item"] = None
                    _commit_floorplan_state(
                        apply_floorplan_edit(fp_state, updated, f"Deleted fixture {sel_fx.fixture_id}."),
                        "warning",
                        f"Deleted fixture '{sel_fx.label}'.",
                    )


def main() -> None:
    st.set_page_config(
        page_title="School Schedule Manager",
        layout="wide",
    )
    st.markdown(ADMIN_FRIENDLY_CSS, unsafe_allow_html=True)

    st.title("School Schedule Manager")
    st.caption(
        "View schedules, fix conflicts automatically, edit classes and rooms, and print or save backups safely."
    )
    with st.expander("Need Help? 3-Step Quick Guide", expanded=False):
        st.markdown(
            "1. **Look at the colored Health Box below** to see right away whether any urgent problems need attention.\n"
            "2. **Click Fix All Problems Automatically anytime** to let the system resolve room conflicts, replace laid-off teachers, and clean up rosters safely.\n"
            "3. **Click Undo Last Change** if you ever make a mistake — original school files are never overwritten."
        )

    with st.sidebar:
        st.header("Schedule Controls")
        top_sidebar = st.container()
        adv_expander = st.expander("Advanced / IT Settings", expanded=False)

        with adv_expander:
            data_source = st.radio(
                "Data Source",
                options=["Saved School Files (data/)", "Generate Test Cohort"],
                index=0,
                key="adv_data_source",
            )
            if data_source == "Saved School Files (data/)":
                source_key = "saved"
                bundle = _load_saved_bundle(str(_REPO_ROOT / "data"))
                seed = int(bundle.seed)
                num_semesters = len(bundle.dirty_semesters)
                num_students = len(bundle.dirty_semesters[0].students)
                irregular_ratio = sum(
                    1 for s in bundle.dirty_semesters[0].students if s.is_irregular
                ) / max(1, num_students)
                st.caption(
                    f"Using saved data (`data/`, seed {seed}, {num_semesters} semesters, {num_students} students)."
                )
            else:
                source_key = "synthetic"
                seed = int(st.number_input("Random Seed", min_value=1, max_value=99999, value=42))
                num_semesters = int(st.slider("Semesters", min_value=6, max_value=8, value=6))
                num_students = int(st.slider("Student Count", min_value=100, max_value=400, value=200, step=50))
                irregular_ratio = float(
                    st.slider("Irregular Student Share", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
                )
                bundle = _generate_cohort_bundle(seed, num_semesters, num_students, irregular_ratio)

            time_limit = float(
                st.slider(
                    "Optimizer Time Limit (seconds)",
                    min_value=2.0,
                    max_value=20.0,
                    value=10.0,
                    step=1.0,
                    key="adv_optimizer_time_limit",
                )
            )

        with top_sidebar:
            semester_ids = [s.semester_id for s in bundle.dirty_semesters]
            latest_sem_id = max(semester_ids)
            selected_sem_id = st.selectbox(
                "Choose Semester",
                options=semester_ids,
                index=len(semester_ids) - 1,
                format_func=lambda sid: (
                    f"Semester {sid} (Current)" if sid == latest_sem_id else f"Semester {sid}"
                ),
                key="sidebar_semester",
            )
            schedule_copy = st.radio(
                "Schedule Copy",
                options=[
                    "Working Draft (Has Issues to Fix)",
                    "Clean Reference Copy",
                ],
                index=0,
                key="sidebar_schedule_copy",
            )
            st.caption("Safe mode: original school files are never changed.")

        variant = "Dirty" if schedule_copy.startswith("Working Draft") else "Clean"
        semesters = bundle.dirty_semesters if variant == "Dirty" else bundle.clean_semesters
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
            st.session_state["student_waitlist"] = []
        if "student_waitlist" not in st.session_state:
            st.session_state["student_waitlist"] = []

        wb_state: WorkbenchState = st.session_state["workbench_state"]

        with adv_expander:
            st.divider()
            confirm_reset_all = st.checkbox(
                "Yes, I am sure I want to erase all my edits and reset to original",
                value=False,
                key="confirm_reset_all",
            )
            reset_clicked = st.button(
                "Reset Everything to Original",
                key="adv_reset_all_btn",
                disabled=not confirm_reset_all,
                width="stretch",
            )

    if reset_clicked:
        st.session_state["student_waitlist"] = []
        reset_state = reset_workbench(wb_state)
        _commit_state(
            reset_state,
            "info",
            f"Reset Semester {reset_state.working_schedule.semester_id} back to its original schedule.",
        )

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
    _render_health_banner(schedule)

    # Top Action Bar: 4 big, unmistakable buttons directly below the Health Box
    act_c1, act_c2, act_c3, act_c4 = st.columns(4)
    auto_clean_clicked = act_c1.button(
        "Fix All Problems Automatically",
        key="top_auto_clean_btn",
        type="primary",
        width="stretch",
    )
    undo_clicked = act_c2.button(
        f"Undo Last Change ({len(wb_state.history)})",
        key="top_undo_btn",
        disabled=len(wb_state.history) == 0,
        width="stretch",
    )
    save_clicked = act_c3.button(
        "Save My Work",
        key="top_save_btn",
        width="stretch",
    )
    export_payload = json.dumps(schedule.to_dict(), indent=2) + "\n"
    act_c4.download_button(
        "Download Backup Copy",
        data=export_payload,
        file_name=f"semester_{schedule.semester_id}_backup.json",
        mime="application/json",
        key="top_download_btn",
        width="stretch",
    )

    if auto_clean_clicked:
        _run_and_commit_auto_clean(wb_state, time_limit=time_limit, seed=seed)

    if undo_clicked:
        reverted = undo_edit(wb_state)
        _commit_state(reverted, "info", "Undid your last change and restored the previous schedule.")

    if save_clicked:
        saved_path = save_schedule_json(
            schedule,
            _REPO_ROOT / "data" / "edited_schedule.json",
        )
        st.session_state["workbench_flash"] = (
            "success",
            f"Saved your work safely to {saved_path}. Original school files were not changed.",
        )
        st.rerun()

    live = build_live_status_metrics(schedule)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Urgent Problems", live["hard_error_count"])
    k2.metric("Minor Warnings", live["soft_error_count"])
    k3.metric("Active Teachers", f"{live['active_instructors']} of {live['total_instructors']}")
    k4.metric("Dropped Students", live["dropped_students"])

    (
        tab_builder,
        tab_calendar,
        tab_floor,
        tab_floor_editor,
        tab_errors,
        tab_util,
        tab_ml,
        tab_opt,
    ) = st.tabs(
        [
            "Manual Builder",
            "Calendar",
            "2D Floor Plan",
            "Floor Plan Editor",
            "Errors Table",
            "Utilization & Peak Hours",
            "Demand & Risk Scores",
            "Before / After Optimizer",
        ]
    )

    with tab_builder:
        _render_manual_builder_tab(wb_state)

    with tab_calendar:
        _render_calendar_tab(wb_state)

    with tab_floor:
        _render_floor_plan_tab(wb_state)

    with tab_floor_editor:
        _render_floorplan_editor_tab(wb_state)

    with tab_errors:
        _render_tab_guide(
            "Every schedule problem is listed in plain English below, starting with Urgent items first. "
            "You can fix them one by one or click Fix All Problems Automatically at the top."
        )
        st.subheader(f"Schedule Problems & Warnings — Semester {schedule.semester_id}")
        plain_errors_df = build_plain_errors_dataframe(schedule)
        if plain_errors_df.empty:
            st.success("All clear! There are no urgent problems or comfort warnings in this schedule.")
        else:
            col_f1, col_f2 = st.columns(2)
            urgencies = list(dict.fromkeys(plain_errors_df["Urgency"].tolist()))
            selected_urg = col_f1.multiselect("Urgency", options=urgencies, default=urgencies)
            problems = sorted(plain_errors_df["Problem"].unique().tolist())
            selected_prob = col_f2.multiselect("Problem Type", options=problems, default=problems)

            filtered_plain = plain_errors_df[
                plain_errors_df["Urgency"].isin(selected_urg)
                & plain_errors_df["Problem"].isin(selected_prob)
            ]
            st.caption(f"Showing {len(filtered_plain)} of {len(plain_errors_df)} schedule items.")
            st.dataframe(filtered_plain, width="stretch", hide_index=True)

        show_technical = st.checkbox(
            "Show Technical Codes (For IT)",
            value=False,
            key="errors_show_technical",
        )
        if show_technical:
            tech_errors_df = build_errors_dataframe(schedule)
            st.dataframe(tech_errors_df, width="stretch", hide_index=True)

    with tab_util:
        _render_tab_guide(
            "Check which classrooms are used the most during the week and which days and hours are busiest across campus."
        )
        st.subheader(f"Classroom Usage & Busiest Campus Hours — Semester {schedule.semester_id}")
        util_fig, peak_fig = build_utilization_and_peak_figures(schedule)

        st.markdown("#### How Much Each Classroom Is Used")
        st.caption("Taller bars mean a room is used more hours each week.")
        st.plotly_chart(util_fig, width="stretch")

        st.markdown("#### Busiest Days and Hours on Campus")
        st.caption("Darker boxes show the busiest times on campus.")
        st.plotly_chart(peak_fig, width="stretch")

    with tab_ml:
        _render_tab_guide(
            "See which classes are likely to fill up next semester and which students may benefit from early advising support."
        )
        st.subheader(f"Upcoming Class Demand & Student Support — Semester {schedule.semester_id}")
        live_semesters = _replace_active_semester(semesters, schedule)
        demand_df, risk_df, ml_meta = build_ml_risk_dataframes(live_semesters, seed=seed)

        st.markdown("#### Classes Likely to Fill Up Next Semester")
        high_only = st.checkbox("Show likely full classes only", value=False, key="ml_high_only")
        shown_demand = demand_df[demand_df["high_demand_risk"]] if high_only else demand_df
        if not shown_demand.empty:
            demand_display = pd.DataFrame(
                {
                    "Course Code": shown_demand["course_id"],
                    "Course Name": shown_demand["course_name"],
                    "Expected Students": shown_demand["predicted_enrollment"].round(1),
                    "Room Capacity": shown_demand["capacity"],
                    "Expected Fullness (%)": (shown_demand["predicted_utilization"] * 100.0).round(1),
                    "Likely to Fill Up": shown_demand["high_demand_risk"].map(
                        lambda flag: "Yes — Watch Seats" if flag else "Comfortable"
                    ),
                }
            )
            st.dataframe(demand_display, width="stretch", hide_index=True)
        else:
            st.info("No classes are currently forecasted to fill up.")

        with st.expander("Quick Action: Split a High-Demand Class", expanded=False):
            st.caption(
                "Relieve overcrowding by splitting a high-demand class evenly into two balanced classes."
            )
            ml_course_by_id = {c.course_id: c for c in schedule.courses}
            ml_room_by_id = {r.room_id: r for r in schedule.rooms}
            ml_inst_by_id = {i.instructor_id: i for i in schedule.instructors}
            ml_sec_by_id = {s.section_id: s for s in schedule.sections}

            high_demand_courses = set(
                demand_df.loc[demand_df["high_demand_risk"], "course_id"].tolist()
            )
            high_demand_sec_ids = [
                sec.section_id
                for sec in sorted(
                    schedule.sections,
                    key=lambda s: (-len(set(s.student_ids)), s.section_id),
                )
                if sec.course_id in high_demand_courses and len(set(sec.student_ids)) >= 2
            ]
            if not high_demand_sec_ids:
                st.info("No high-demand courses currently have a class with 2 or more students to split.")
            else:
                if st.session_state.get("ml_split_high_demand_sec_id") not in high_demand_sec_ids:
                    st.session_state["ml_split_high_demand_sec_id"] = high_demand_sec_ids[0]
                chosen_hd_sec_id = st.selectbox(
                    "Choose a High-Demand Class to Split",
                    options=high_demand_sec_ids,
                    format_func=lambda sid: format_section_friendly(
                        ml_sec_by_id[sid],
                        ml_course_by_id,
                        ml_room_by_id,
                        ml_inst_by_id,
                    ),
                    key="ml_split_high_demand_sec_id",
                )
                if st.button(
                    "Split High-Demand Class",
                    key="ml_split_high_demand_btn",
                    type="primary",
                ):
                    try:
                        updated_sched, created_sec, split_summary = split_section(
                            schedule,
                            chosen_hd_sec_id,
                        )
                        msg = split_summary["message"]
                        waitlist = _get_student_waitlist()
                        if waitlist:
                            updated_sched, remaining_wl, enrolled_actions = (
                                process_waitlist_for_open_seats(
                                    updated_sched,
                                    waitlist,
                                    course_id=created_sec.course_id,
                                )
                            )
                            st.session_state["student_waitlist"] = remaining_wl
                            if enrolled_actions:
                                wl_text = "; ".join(a["message"] for a in enrolled_actions)
                                msg = f"{msg} Waitlist auto-fill: {wl_text}"
                        _commit_state(apply_edit(wb_state, updated_sched, msg), "success", msg)
                    except ValueError as exc:
                        st.error(str(exc))

        st.markdown("#### Students Who May Need Advising Help")
        rf1, rf2 = st.columns(2)
        irregular_only = rf1.checkbox("Show irregular students only", value=False, key="ml_irregular_only")
        min_risk = rf2.slider(
            "Minimum concern level",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="ml_min_risk",
        )

        shown_risk = risk_df[risk_df["risk_score"] >= min_risk].copy()
        if irregular_only:
            shown_risk = shown_risk[shown_risk["is_irregular"]]
        st.caption(
            f"Showing {len(shown_risk)} of {len(risk_df)} students "
            f"({int(risk_df['is_irregular'].sum())} irregular total)."
        )
        if not shown_risk.empty:
            risk_display = pd.DataFrame(
                {
                    "Student ID": shown_risk["student_id"],
                    "Priority": shown_risk["risk_score"].apply(format_risk_band),
                    "Standing": shown_risk["is_irregular"].map(
                        lambda flag: "Irregular" if flag else "Regular"
                    ),
                    "Concern Score": shown_risk["risk_score"].round(2),
                    "Total Units": shown_risk["total_units"],
                    "Urgent Issues": shown_risk["hard_error_count"],
                    "Minor Warnings": shown_risk["soft_error_count"],
                }
            )
            st.dataframe(risk_display, width="stretch", hide_index=True)
        else:
            st.info("No students match the selected concern filter.")

        with st.expander("Model Accuracy Details (For IT)", expanded=False):
            st.caption(
                f"Trained on semesters {ml_meta['train_semesters']} -> "
                f"evaluated on semester {ml_meta['test_semester']} (incorporating live edits)."
            )
            d_metrics = ml_meta["demand_metrics"]
            r_metrics = ml_meta["risk_metrics"]
            im1, im2, im3 = st.columns(3)
            im1.metric("Demand MAE", f"{d_metrics['mae']:.2f}")
            im2.metric("Demand RMSE", f"{d_metrics['rmse']:.2f}")
            im3.metric("Demand R2", f"{d_metrics['r2']:.3f}")

            rm1, rm2, rm3, rm4 = st.columns(4)
            rm1.metric("Risk Precision", f"{r_metrics['precision']:.3f}")
            rm2.metric("Risk Recall", f"{r_metrics['recall']:.3f}")
            rm3.metric("Risk F1", f"{r_metrics['f1']:.3f}")
            roc_auc = r_metrics.get("roc_auc")
            rm4.metric("Risk ROC-AUC", f"{roc_auc:.3f}" if roc_auc is not None else "N/A")

    with tab_opt:
        _render_tab_guide(
            "Review everything Automatic Fixing improved, including classes moved, replacement teachers assigned, "
            "and dropped students removed from rosters."
        )
        st.subheader(f"What Automatic Fixing Improved — Semester {schedule.semester_id}")
        if wb_state.last_opt_result is None or wb_state.last_before_clean is None:
            st.info(
                "You have not run automatic fixing on this schedule yet. "
                "Click **Fix All Problems Automatically** at the top of the page (or the button below) "
                "to resolve conflicts and see a full before-and-after report here."
            )
            if st.button("Fix All Problems Automatically", type="primary", key="tab_opt_run_auto_clean"):
                _run_and_commit_auto_clean(wb_state, time_limit=time_limit, seed=seed)
        else:
            opt_result = wb_state.last_opt_result
            summary_df, changes_df = build_before_after_view(
                wb_state.last_before_clean,
                opt_result,
            )

            status_plain = (
                "Completed" if opt_result.status in ("OPTIMAL", "FEASIBLE") else opt_result.status
            )
            switched_irreg_list = getattr(opt_result, "switched_irregular_sections", [])
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Result", status_plain)
            o2.metric("Time Taken", f"{opt_result.solve_time_seconds:.1f}s")
            o3.metric("Classes Moved", len(opt_result.moved_sections))
            o4.metric("Irregular Seat Switches", len(switched_irreg_list))

            o5, o6, o7 = st.columns(3)
            o5.metric("Teachers Reassigned", len(opt_result.reassigned_instructors))
            o6.metric("Roster Cleanups", len(opt_result.dropped_enrollments))
            o7.metric("Still Need Teacher", len(opt_result.unstaffable_sections))

            if opt_result.unstaffable_sections:
                st.warning(
                    "Classes that still need a new teacher hired (no active teachers were available): "
                    + ", ".join(opt_result.unstaffable_sections)
                )

            display_summary = summary_df.copy()
            display_summary["What Improved"] = display_summary["metric"].map(
                lambda m: PLAIN_METRIC_LABELS.get(m, str(m).replace("_", " ").title())
            )
            table_summary = display_summary[["What Improved", "before", "after", "delta"]].rename(
                columns={"before": "Before", "after": "After", "delta": "Change"}
            )

            st.markdown("#### Before vs After Summary")
            st.dataframe(table_summary, width="stretch", hide_index=True)

            comp_fig = go.Figure(
                data=[
                    go.Bar(name="Before", x=table_summary["What Improved"], y=table_summary["Before"]),
                    go.Bar(name="After", x=table_summary["What Improved"], y=table_summary["After"]),
                ]
            )
            comp_fig.update_layout(
                title="What Automatic Fixing Improved (Before vs After)",
                barmode="group",
                xaxis_title="",
                yaxis_title="Count / Value",
                margin=dict(l=40, r=20, t=50, b=80),
            )
            st.plotly_chart(comp_fig, width="stretch")

            st.markdown("#### List of Schedule Changes Made")
            if changes_df.empty:
                st.info("No class moves, teacher reassignments, or roster cleanups were needed.")
            else:
                change_label_map = {
                    "section_moved": "Class Moved",
                    "reassigned_instructor": "Teacher Reassigned",
                    "enrollment_dropped": "Student Removed from Roster",
                    "irregular_section_switched": "Irregular Student Switched Section",
                }
                change_types = sorted(changes_df["change_type"].unique().tolist())
                sel_types = st.multiselect(
                    "Show Change Types",
                    options=change_types,
                    default=change_types,
                    format_func=lambda ct: change_label_map.get(ct, ct.replace("_", " ").title()),
                    key="opt_change_type_filter",
                )
                filtered_changes = changes_df[changes_df["change_type"].isin(sel_types)].copy()
                filtered_changes["change_type"] = filtered_changes["change_type"].map(
                    lambda ct: change_label_map.get(ct, ct)
                )
                st.dataframe(
                    filtered_changes.rename(
                        columns={
                            "change_type": "Change Type",
                            "section_id": "Class ID",
                            "course_id": "Course",
                            "before": "Before",
                            "after": "After",
                            "details": "Details",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

            if opt_result.reassigned_instructors:
                st.markdown("#### Replacement Teachers Assigned")
                st.dataframe(
                    pd.DataFrame(opt_result.reassigned_instructors),
                    width="stretch",
                    hide_index=True,
                )

            if opt_result.dropped_enrollments:
                st.markdown("#### Roster Cleanups (With Reason)")
                dropped_rows = [
                    {
                        "Student ID": item["student_id"],
                        "Class ID": item["section_id"],
                        "Course": item["course_id"],
                        "Reason": (
                            "Student was dropped"
                            if item.get("reason") == "dropped_student"
                            else "Missing prerequisite"
                        ),
                        "Missing Prerequisites": item.get("missing_prereqs", ""),
                    }
                    for item in opt_result.dropped_enrollments
                ]
                st.dataframe(pd.DataFrame(dropped_rows), width="stretch", hide_index=True)

            rep_suggestions = getattr(opt_result, "replacement_suggestions", [])
            if rep_suggestions:
                st.markdown(
                    "#### Recommended Replacement Classes (For Students Removed Due to Missing Prerequisites)"
                )
                st.caption(
                    "These students were removed from a class because they had not finished a required prerequisite. "
                    "Click Enroll Student to place them into an eligible, conflict-free replacement class."
                )
                opt_course_by_id = {c.course_id: c for c in schedule.courses}
                opt_student_by_id = {s.student_id: s for s in schedule.students}
                opt_section_ids = {s.section_id for s in schedule.sections}
                enrolled_courses_by_student: dict[str, set[str]] = {}
                enrolled_sections_by_student: dict[str, set[str]] = {}
                for sec in schedule.sections:
                    for sid in sec.student_ids:
                        enrolled_courses_by_student.setdefault(sid, set()).add(sec.course_id)
                        enrolled_sections_by_student.setdefault(sid, set()).add(sec.section_id)

                for entry_idx, rep_entry in enumerate(rep_suggestions):
                    stu_id = rep_entry["student_id"]
                    dropped_cid = rep_entry["dropped_course_id"]
                    dropped_cname = (
                        opt_course_by_id[dropped_cid].name
                        if dropped_cid in opt_course_by_id
                        else dropped_cid
                    )
                    missing_list = rep_entry.get("missing_prereqs", [])
                    missing_text = ", ".join(missing_list) if missing_list else "unspecified"
                    stu_obj = opt_student_by_id.get(stu_id)
                    stu_label = (
                        format_student_friendly(stu_obj)
                        if stu_obj is not None
                        else f"Student {stu_id}"
                    )
                    st.markdown(
                        f"##### {stu_label} — Removed from {dropped_cid} ({dropped_cname})"
                    )
                    st.caption(f"Missing prerequisite(s): {missing_text}")

                    entry_sugs = rep_entry.get("suggestions", [])[:3]
                    if not entry_sugs:
                        st.info(
                            "No open, conflict-free replacement classes with satisfied prerequisites are available right now."
                        )
                        continue

                    stu_dropped = stu_obj is None or stu_obj.is_dropped
                    stu_courses = enrolled_courses_by_student.get(stu_id, set())
                    stu_sections = enrolled_sections_by_student.get(stu_id, set())

                    for sug_idx, sug in enumerate(entry_sugs):
                        already_enrolled = (
                            sug["course_id"] in stu_courses
                            or sug["section_id"] in stu_sections
                        )
                        sec_exists = sug["section_id"] in opt_section_ids
                        seat_word = "seat" if sug["spare_seats"] == 1 else "seats"
                        info_c, btn_c = st.columns([3.0, 1.2])
                        with info_c:
                            st.markdown(
                                f"**{sug['course_id']} — {sug['course_name']}** ({sug['units']} units) | "
                                f"{sug['time_slot']} | Room {sug['room_id']} ({sug['building']}, Floor {sug['floor']}) | "
                                f"Teacher: {sug['instructor_name']} | {sug['spare_seats']} open {seat_word}"
                            )
                            st.caption(sug["reason"])
                        with btn_c:
                            btn_key = f"opt_rep_enroll_{entry_idx}_{stu_id}_{sug['section_id']}_{sug_idx}"
                            if already_enrolled:
                                st.button(
                                    "Already enrolled",
                                    key=btn_key,
                                    disabled=True,
                                    width="stretch",
                                )
                            else:
                                if st.button(
                                    "Enroll Student",
                                    key=btn_key,
                                    disabled=(not sec_exists or stu_dropped),
                                    width="stretch",
                                ):
                                    try:
                                        updated = apply_replacement_course(
                                            schedule,
                                            stu_id,
                                            sug["section_id"],
                                        )
                                        note = (
                                            f"Enrolled student {stu_id} into replacement class "
                                            f"{sug['course_id']} ({sug['section_id']}) to replace {dropped_cid}."
                                        )
                                        _commit_state(
                                            apply_edit(wb_state, updated, note),
                                            "success",
                                            note,
                                        )
                                    except ValueError as exc:
                                        st.error(str(exc))


if __name__ == "__main__":
    main()

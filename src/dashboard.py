from __future__ import annotations

import copy, html, json, sys
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is on sys.path when invoked via `streamlit run src/dashboard.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import (
    admin_ux as ux, analytics_suite as anl, calendar_view as calv, campus_3d as c3d, campus_map as cmap, config as cfg,
    editor as ed, floorplan as fp, floorplan_editor as fpe, governance_suite as gov, io_export as iox,
    irregular_resolver as ir, planning_suite as pln, qr_code as qrc, replacements as rep,
    section_ops as sops, teacher_availability as tav,
)
from src.checker import check_schedule, summarize_schedule_metrics
from src.generator import generate_dataset, load_dataset, save_dataset
from src.ml_model import run_ml_pipeline
from src.models import DAYS, DatasetBundle, HOURS, Room, SemesterSchedule
from src.optimizer import OptimizationResult, optimize_schedule

ERROR_COLUMNS: list[str] = ["severity", "category", "entity_id", "section_ids", "details"]
DEMAND_COLUMNS: list[str] = ["course_id", "course_name", "predicted_enrollment", "capacity", "predicted_utilization", "high_demand_risk", "actual_enrollment"]
RISK_COLUMNS: list[str] = ["student_id", "is_irregular", "risk_score", "predicted_risk", "total_units", "hard_error_count", "soft_error_count"]
SUMMARY_METRICS_ORDER: tuple[str, ...] = ("hard_error_count", "soft_error_count", "avg_gap_hours", "overloaded_student_days", "far_back_to_back_count", "room_utilization")
SUMMARY_COLUMNS: list[str] = ["metric", "before", "after", "delta"]
CHANGES_COLUMNS: list[str] = ["change_type", "section_id", "course_id", "before", "after", "details"]
CHANGE_COLUMNS: list[str] = CHANGES_COLUMNS

_CHART_STYLE: dict[str, Any] = {"paper_bgcolor": "#FFFFFF", "plot_bgcolor": "#F8FAFC", "font": {"color": "#0F172A", "size": 13}}
_CAL_FILTER_FIELDS: tuple[tuple[str, str], ...] = (
    ("cal_filter_instructors", "instructor_ids"), ("cal_filter_students", "student_ids"),
    ("cal_filter_sections", "section_ids"), ("cal_filter_courses", "course_ids"),
    ("cal_filter_rooms", "room_ids"), ("cal_filter_buildings", "buildings"),
)
_CHANGE_LABEL_MAP: dict[str, str] = {
    "section_moved": "Class Moved", "reassigned_instructor": "Teacher Reassigned",
    "enrollment_dropped": "Student Removed from Roster", "irregular_section_switched": "Irregular Student Switched Section",
}
_SCHEDULES_MODES: tuple[str, ...] = ("Calendar View", "Teacher Availability", "Manage Classes", "Manage Students", "Manage Teachers")
_CAMPUS_MAP_MODES: tuple[str, ...] = ("View Live Schedule", "3D Campus View", "Edit Floor Layout")
_REPORTS_MODES: tuple[str, ...] = ("Problems & Fixes", "Room Use & Busy Hours", "Demand & Advising", "Exams & Audit", "Import, Print & Export")
_SUBMODE_KEYS: dict[str, str] = {"Schedules": "schedules_mode", "Campus Map": "campus_map_mode", "Reports & Export": "reports_mode"}


def allowed_sections_for_role(role: str) -> tuple[str, ...]:
    """Return top-level navigation sections permitted for the selected user role."""
    return ux.NAV_SECTIONS if role == "Administrator" else ("Schedules", "Campus Map")


def allowed_schedules_modes_for_role(role: str) -> tuple[str, ...]:
    """Return Schedules submodes permitted for the selected user role."""
    return _SCHEDULES_MODES if role == "Administrator" else ("Calendar View", "Teacher Availability")


def allowed_campus_map_modes_for_role(role: str) -> tuple[str, ...]:
    """Return Campus Map submodes permitted for the selected user role."""
    return _CAMPUS_MAP_MODES if role == "Administrator" else ("View Live Schedule", "3D Campus View")


def apply_room_query_param(schedule: SemesterSchedule, room_param: str | None) -> dict[str, Any] | None:
    """Resolve a ?room=<id> door QR deep-link against the active schedule."""
    return cmap.resolve_room_deep_link(schedule, room_param)

# --- Pure state, data, and figure helpers (exported & unit-tested) ---

@dataclass
class WorkbenchState:
    base_schedule: SemesterSchedule
    working_schedule: SemesterSchedule
    history: list[SemesterSchedule] = field(default_factory=list)
    redo_stack: list[SemesterSchedule] = field(default_factory=list)
    last_before_clean: SemesterSchedule | None = None
    last_opt_result: OptimizationResult | None = None
    change_log: list[str] = field(default_factory=list)
    audit_entries: list[gov.AuditEntry] = field(default_factory=list)

def create_workbench_state(schedule: SemesterSchedule) -> WorkbenchState:
    """Initialize an isolated workbench state from a base semester schedule."""
    base = copy.deepcopy(schedule)
    return WorkbenchState(base_schedule=base, working_schedule=copy.deepcopy(base), change_log=[f"Loaded semester {schedule.semester_id} base schedule."])

MAX_WORKBENCH_HISTORY: int = 50


def apply_edit(
    state: WorkbenchState,
    updated_schedule: SemesterSchedule,
    note: str,
    *,
    category: str = "Edit",
    actor_role: str = "Administrator",
) -> WorkbenchState:
    """Push current working schedule to undo history (capped), clear redo stack, and record an audit entry."""
    bm = summarize_schedule_metrics(state.working_schedule)
    am = summarize_schedule_metrics(updated_schedule)
    entry = gov.create_audit_entry(
        note, actor_role=actor_role, category=category,
        hard_before=int(bm["hard_error_count"]), hard_after=int(am["hard_error_count"]),
        soft_before=int(bm["soft_error_count"]), soft_after=int(am["soft_error_count"]),
    )
    return replace(
        state,
        working_schedule=copy.deepcopy(updated_schedule),
        history=[*state.history[-(MAX_WORKBENCH_HISTORY - 1) :], copy.deepcopy(state.working_schedule)],
        redo_stack=[],
        change_log=[*state.change_log[-199:], note],
        audit_entries=[*state.audit_entries[-199:], entry],
    )

def undo_edit(state: WorkbenchState) -> WorkbenchState:
    """Restore the most recent schedule from undo history and push current to redo stack."""
    if not state.history:
        return state
    restored = copy.deepcopy(state.history[-1])
    bm = summarize_schedule_metrics(state.working_schedule)
    am = summarize_schedule_metrics(restored)
    entry = gov.create_audit_entry(
        "Undo: reverted last change.", category="Undo",
        hard_before=int(bm["hard_error_count"]), hard_after=int(am["hard_error_count"]),
        soft_before=int(bm["soft_error_count"]), soft_after=int(am["soft_error_count"]),
    )
    return replace(
        state,
        working_schedule=restored,
        history=list(state.history[:-1]),
        redo_stack=[*state.redo_stack[-(MAX_WORKBENCH_HISTORY - 1) :], copy.deepcopy(state.working_schedule)],
        change_log=[*state.change_log[-199:], "Undo: reverted last change."],
        audit_entries=[*state.audit_entries[-199:], entry],
    )

def redo_edit(state: WorkbenchState) -> WorkbenchState:
    """Reapply the most recently undone schedule from the redo stack."""
    if not state.redo_stack:
        return state
    reapplied = copy.deepcopy(state.redo_stack[-1])
    bm = summarize_schedule_metrics(state.working_schedule)
    am = summarize_schedule_metrics(reapplied)
    entry = gov.create_audit_entry(
        "Redo: reapplied undone change.", category="Redo",
        hard_before=int(bm["hard_error_count"]), hard_after=int(am["hard_error_count"]),
        soft_before=int(bm["soft_error_count"]), soft_after=int(am["soft_error_count"]),
    )
    return replace(
        state,
        working_schedule=reapplied,
        history=[*state.history[-(MAX_WORKBENCH_HISTORY - 1) :], copy.deepcopy(state.working_schedule)],
        redo_stack=list(state.redo_stack[:-1]),
        change_log=[*state.change_log[-199:], "Redo: reapplied undone change."],
        audit_entries=[*state.audit_entries[-199:], entry],
    )

def reset_workbench(state: WorkbenchState) -> WorkbenchState:
    """Restore the base schedule, clear undo/redo history, and preserve audit trail with a Reset entry."""
    base = copy.deepcopy(state.base_schedule)
    bm = summarize_schedule_metrics(state.working_schedule)
    am = summarize_schedule_metrics(base)
    entry = gov.create_audit_entry(
        f"Reset semester {base.semester_id} to base schedule.", category="Reset",
        hard_before=int(bm["hard_error_count"]), hard_after=int(am["hard_error_count"]),
        soft_before=int(bm["soft_error_count"]), soft_after=int(am["soft_error_count"]),
    )
    return WorkbenchState(
        base_schedule=base,
        working_schedule=copy.deepcopy(base),
        change_log=[f"Reset semester {base.semester_id} to base schedule."],
        audit_entries=[*state.audit_entries[-199:], entry],
    )

def run_auto_clean(state: WorkbenchState, time_limit_seconds: float = 10.0, seed: int = 42) -> WorkbenchState:
    """Optimize the live working schedule with CP-SAT and record before/after snapshots."""
    before = copy.deepcopy(state.working_schedule)
    opt = optimize_schedule(before, time_limit_seconds=time_limit_seconds, seed=seed)
    note = (
        f"Auto-Clean ({opt.status}, {opt.solve_time_seconds:.2f}s): "
        f"hard errors {opt.before_metrics['hard_error_count']} -> {opt.after_metrics['hard_error_count']}, "
        f"moved {len(opt.moved_sections)}, reassigned {len(opt.reassigned_instructors)}, dropped {len(opt.dropped_enrollments)}."
    )
    entry = gov.create_audit_entry(
        note, category="Auto-Clean",
        hard_before=int(opt.before_metrics["hard_error_count"]), hard_after=int(opt.after_metrics["hard_error_count"]),
        soft_before=int(opt.before_metrics["soft_error_count"]), soft_after=int(opt.after_metrics["soft_error_count"]),
    )
    return replace(
        state,
        working_schedule=copy.deepcopy(opt.optimized_schedule),
        history=[*state.history[-(MAX_WORKBENCH_HISTORY - 1) :], before],
        redo_stack=[],
        last_before_clean=before,
        last_opt_result=opt,
        change_log=[*state.change_log[-199:], note],
        audit_entries=[*state.audit_entries[-199:], entry],
    )

def build_live_status_metrics(schedule: SemesterSchedule) -> dict[str, Any]:
    """Compute top-strip KPIs and disruption alert counts for a live schedule."""
    m = summarize_schedule_metrics(schedule)
    c = m["counts_by_category"]
    return {
        "hard_error_count": int(m["hard_error_count"]), "soft_error_count": int(m["soft_error_count"]),
        "active_instructors": sum(1 for i in schedule.instructors if i.is_active), "total_instructors": len(schedule.instructors),
        "dropped_students": sum(1 for s in schedule.students if s.is_dropped), "total_students": len(schedule.students),
        "pinned_sections": sum(1 for s in schedule.sections if s.is_pinned), "total_sections": len(schedule.sections),
        "avg_gap_hours": float(m["avg_gap_hours"]), "room_utilization": float(m["room_utilization"]),
        "inactive_instructor_errors": int(c.get("inactive_instructor", 0)), "dropped_student_errors": int(c.get("dropped_student_enrolled", 0)),
    }

def _replace_active_semester(semesters: list[SemesterSchedule], working: SemesterSchedule) -> list[SemesterSchedule]:
    return [working if int(s.semester_id) == int(working.semester_id) else s for s in semesters]

def build_errors_dataframe(schedule: SemesterSchedule) -> pd.DataFrame:
    """Return a sorted table of detected hard and soft errors for a semester."""
    detected = check_schedule(schedule)
    if not detected:
        return pd.DataFrame(columns=ERROR_COLUMNS)
    ordered = sorted(detected, key=lambda e: ({"hard": 0, "soft": 1}.get(e.severity, 2), e.category, e.entity_id, tuple(e.section_ids)))
    return pd.DataFrame(
        [{"severity": e.severity, "category": e.category, "entity_id": e.entity_id, "section_ids": ", ".join(e.section_ids), "details": e.details} for e in ordered],
        columns=ERROR_COLUMNS,
    )

def build_utilization_and_peak_figures(schedule: SemesterSchedule) -> tuple[go.Figure, go.Figure]:
    """Build Plotly room-utilization bar chart and DAYS x HOURS peak-load heatmap."""
    total_slots = len(DAYS) * len(HOURS)
    occupied: dict[str, set[tuple[str, int]]] = {r.room_id: set() for r in schedule.rooms}
    peak_counts: dict[tuple[str, int], int] = {(d, h): 0 for d in DAYS for h in HOURS}
    for sec in schedule.sections:
        for h in range(sec.start_hour, sec.end_hour):
            if sec.room_id in occupied:
                occupied[sec.room_id].add((sec.day, h))
            if (sec.day, h) in peak_counts:
                peak_counts[(sec.day, h)] += 1
    room_rows = sorted(
        [
            {"room_id": r.room_id, "building": r.building, "capacity": r.capacity, "room_type": "Lab" if r.is_lab else "Lecture",
             "occupied_hours": len(occupied[r.room_id]), "utilization_pct": round(100.0 * len(occupied[r.room_id]) / total_slots, 2) if total_slots else 0.0}
            for r in schedule.rooms
        ],
        key=lambda r: (-r["utilization_pct"], r["building"], r["room_id"]),
    )
    util_fig = go.Figure()
    for bldg in sorted({r["building"] for r in room_rows}):
        sub = [r for r in room_rows if r["building"] == bldg]
        util_fig.add_trace(go.Bar(
            name=bldg, x=[r["room_id"] for r in sub], y=[r["utilization_pct"] for r in sub],
            customdata=[[r["room_type"], r["capacity"], r["occupied_hours"], total_slots] for r in sub],
            hovertemplate=f"<b>%{{x}}</b> ({bldg})<br>Type: %{{customdata[0]}} | Cap: %{{customdata[1]}}<br>Occupied: %{{customdata[2]}}/%{{customdata[3]}} hrs (%{{y:.1f}}%)<extra></extra>",
        ))
    util_fig.update_layout(**_CHART_STYLE, title=f"Room Utilization (%) — Semester {schedule.semester_id}", xaxis_title="Room", yaxis_title="Utilization (%)", yaxis=dict(range=[0, 105], gridcolor="#ECEAE4"), barmode="group", legend_title="Building", margin=dict(l=40, r=20, t=50, b=60))
    z = [[peak_counts[(d, h)] for h in HOURS] for d in DAYS]
    peak_fig = go.Figure(data=go.Heatmap(
        z=z, x=[f"{h:02d}:00" for h in HOURS], y=list(DAYS), colorscale="Teal", text=z, texttemplate="%{text}",
        colorbar=dict(title="Sections"), hovertemplate="Day: %{y}<br>Hour: %{x}<br>Active Sections: %{z}<extra></extra>",
    ))
    peak_fig.update_layout(**_CHART_STYLE, title=f"Peak Class Hours (Active Sections) — Semester {schedule.semester_id}", xaxis_title="Hour of Day", yaxis_title="Day of Week", yaxis=dict(autorange="reversed"), margin=dict(l=50, r=20, t=50, b=50))
    return util_fig, peak_fig

def build_ml_risk_dataframes(semesters: list[SemesterSchedule], seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run temporal ML models and return demand DataFrame, student risk DataFrame, and metrics."""
    report = run_ml_pipeline(semesters, output_path=None, seed=seed)
    d_rep, r_rep = report["demand_model"], report["risk_model"]
    d_preds, r_preds = d_rep.get("predictions", []), r_rep.get("predictions", [])
    demand_df = pd.DataFrame(d_preds)[DEMAND_COLUMNS] if d_preds else pd.DataFrame(columns=DEMAND_COLUMNS)
    risk_df = pd.DataFrame(r_preds)[RISK_COLUMNS] if r_preds else pd.DataFrame(columns=RISK_COLUMNS)
    meta = {
        "seed": int(seed), "demand_model_name": d_rep["model_name"], "risk_model_name": r_rep["model_name"],
        "train_semesters": list(d_rep["train_semesters"]), "test_semester": int(d_rep["test_semester"]),
        "high_demand_threshold": float(d_rep["high_demand_threshold"]), "risk_threshold": float(r_rep["risk_threshold"]),
        "demand_metrics": dict(d_rep["metrics"]), "risk_metrics": dict(r_rep["metrics"]),
        "risk_feature_drivers": list(r_rep.get("feature_drivers", [])),
    }
    return demand_df, risk_df, meta

def build_before_after_view(dirty_schedule: SemesterSchedule, opt_result: OptimizationResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build before-vs-after metrics comparison and schedule changes DataFrames."""
    before = opt_result.before_metrics or summarize_schedule_metrics(dirty_schedule)
    after = opt_result.after_metrics or summarize_schedule_metrics(opt_result.optimized_schedule)
    summary_df = pd.DataFrame(
        [{"metric": m, "before": round(float(before.get(m, 0.0)), 4), "after": round(float(after.get(m, 0.0)), 4), "delta": round(float(after.get(m, 0.0)) - float(before.get(m, 0.0)), 4)} for m in SUMMARY_METRICS_ORDER],
        columns=SUMMARY_COLUMNS,
    )
    rows: list[dict[str, Any]] = []
    for mv in opt_result.moved_sections:
        b_s = f"{mv['from_day']} {mv['from_start_hour']:02d}:00-{mv['from_end_hour']:02d}:00 @ {mv['from_room_id']}"
        a_s = f"{mv['to_day']} {mv['to_start_hour']:02d}:00-{mv['to_end_hour']:02d}:00 @ {mv['to_room_id']}"
        rows.append({"change_type": "section_moved", "section_id": mv["section_id"], "course_id": mv["course_id"], "before": b_s, "after": a_s, "details": f"Reassigned from {b_s} to {a_s}"})
    for ri in opt_result.reassigned_instructors:
        oi, ni = ri.get("old_instructor_id") or "Unassigned", ri["new_instructor_id"]
        rows.append({"change_type": "reassigned_instructor", "section_id": ri["section_id"], "course_id": ri["course_id"], "before": oi, "after": ni, "details": f"Instructor reassigned from {oi} to {ni}"})
    for dr in opt_result.dropped_enrollments:
        det = f"Dropped student {dr['student_id']} removed from {dr['section_id']}" if dr.get("reason", "missing_prerequisite") == "dropped_student" else f"Student {dr['student_id']} removed due to missing prereqs: {dr.get('missing_prereqs', '')}"
        rows.append({"change_type": "enrollment_dropped", "section_id": dr["section_id"], "course_id": dr["course_id"], "before": f"Enrolled ({dr['student_id']})", "after": "Dropped", "details": det})
    for sw in getattr(opt_result, "switched_irregular_sections", []):
        fs, ts = sw["from_section_id"], sw["to_section_id"]
        f_sl, t_sl = sw.get("from_slot", ""), sw.get("to_slot", "")
        rows.append({
            "change_type": "irregular_section_switched", "section_id": ts, "course_id": sw["course_id"],
            "before": f"{fs} ({f_sl})" if f_sl else fs, "after": f"{ts} ({t_sl})" if t_sl else ts,
            "details": f"Student {sw['student_id']}: {fs} -> {ts} ({sw.get('reason', 'Switched to a better-fitting section')})",
        })
    return summary_df, (pd.DataFrame(rows, columns=CHANGES_COLUMNS) if rows else pd.DataFrame(columns=CHANGES_COLUMNS))

def build_canvas_preview_statuses(floor_layout: fpe.FloorLayout, schedule: SemesterSchedule | None, *, day: str = "Mon", hour: int = 8) -> dict[str, dict[str, Any]]:
    """Build live room overlay statuses keyed by linked_room_id for the SVG canvas."""
    if schedule is None:
        return {}
    by_item = fpe.build_preview_statuses(floor_layout, schedule, day=day, hour=hour)
    return {r.linked_room_id: by_item[r.item_id] for r in floor_layout.rooms if r.linked_room_id and r.item_id in by_item}

def process_floorplan_canvas_event(
    fp_state: fpe.FloorPlanEditorState, event: dict[str, Any] | None, last_event_id: str | None,
    *, building_id: str, floor_number: int, selected_item: tuple[str, str] | None,
) -> tuple[fpe.FloorPlanEditorState, str | None, tuple[str, str] | None, bool]:
    """Process a deduplicated SVG canvas event (select, drag-move, or resize) with Undo/Redo support."""
    if not isinstance(event, dict):
        return fp_state, last_event_id, selected_item, False
    event_id = event.get("event_id")
    if not isinstance(event_id, str) or not event_id or event_id == last_event_id:
        return fp_state, last_event_id, selected_item, False
    action, kind, item_id = event.get("action"), event.get("kind"), event.get("id")
    if kind not in ("room", "fixture") or not isinstance(item_id, str) or not item_id:
        return fp_state, event_id, selected_item, False
    if action == "select":
        return fp_state, event_id, (kind, item_id), True
    if action in ("move", "resize"):
        try:
            snap = bool(event.get("snap", True))
            if action == "move":
                x, y = float(event["x"]), float(event["y"])
                upd = (fpe.move_room if kind == "room" else fpe.move_fixture)(fp_state.plan, building_id, floor_number, item_id, x=x, y=y, snap=snap)
                note = f"Moved {kind} {item_id} to ({x:.1f}, {y:.1f}) via canvas drag."
            else:
                w, h = float(event["width"]), float(event["height"])
                upd = (fpe.resize_room if kind == "room" else fpe.update_fixture)(fp_state.plan, building_id, floor_number, item_id, width=w, height=h, snap=snap)
                note = f"Resized {kind} {item_id} to {w:.1f}x{h:.1f} via canvas handle."
        except (KeyError, TypeError, ValueError):
            return fp_state, event_id, selected_item, False
        return fpe.apply_floorplan_edit(fp_state, upd, note), event_id, (kind, item_id), True
    return fp_state, event_id, selected_item, False

def promote_floorplan_room_in_workbench(
    fp_state: fpe.FloorPlanEditorState, wb_state: WorkbenchState, *, building_id: str, floor_number: int, item_id: str
) -> tuple[fpe.FloorPlanEditorState, WorkbenchState, Room]:
    """Opt-in promotion of a visual floor plan room into the live working schedule."""
    upd_plan, upd_sched, room = fpe.promote_room_to_working_schedule(fp_state.plan, wb_state.working_schedule, building_id, floor_number, item_id)
    fp_note = f"Promoted visual room {item_id} to working schedule as {room.room_id}."
    wb_note = f"Added room {room.room_id} ({room.building} Floor {room.floor}, cap {room.capacity}) from Floor Plan Editor."
    return fpe.apply_floorplan_edit(fp_state, upd_plan, fp_note), apply_edit(wb_state, upd_sched, wb_note), room

# --- Shared UI, lookup, and action helpers ---

@st.cache_data(show_spinner="Loading dataset...")
def _load_saved_bundle(data_dir: str) -> DatasetBundle:
    d_path = Path(data_dir)
    needed = ("clean_schedule.json", "dirty_schedule.json", "ground_truth_errors.json")
    if not all((d_path / f).is_file() for f in needed):
        bundle = generate_dataset(seed=42, num_semesters=6, num_students=200, irregular_ratio=0.20)
        try:
            save_dataset(bundle, d_path)
        except OSError:
            pass
        return bundle
    return load_dataset(data_dir)

@st.cache_data(show_spinner="Generating synthetic cohort...")
def _generate_cohort_bundle(seed: int, num_semesters: int, num_students: int, irregular_ratio: float) -> DatasetBundle:
    return generate_dataset(seed=seed, num_semesters=num_semesters, num_students=num_students, irregular_ratio=irregular_ratio)

@dataclass(frozen=True)
class _ScheduleMaps:
    courses: dict[str, Any]
    rooms: dict[str, Any]
    instructors: dict[str, Any]
    students: dict[str, Any]
    sections: dict[str, Any]
    inst_counts: dict[str, int]
    course_ids: list[str]
    room_ids: list[str]
    inst_ids: list[str]
    real_inst_ids: list[str]
    student_ids: list[str]
    section_ids: list[str]
    buildings: list[str]

    def fmt_course(self, cid: str) -> str:
        c = self.courses[cid]
        return f"{c.course_id} — {c.name} ({c.units} units{' [Lab Needed]' if c.requires_lab else ''})"

    def fmt_room(self, rid: str) -> str:
        return ux.format_room_friendly(self.rooms[rid]) if rid in self.rooms else rid

    def fmt_inst(self, iid: str) -> str:
        if not iid:
            return "(No Teacher Assigned)"
        inst = self.instructors.get(iid)
        return f"{iid} (Unknown)" if inst is None else ux.format_instructor_friendly(inst, self.inst_counts.get(iid, 0))

    def fmt_student(self, sid: str) -> str:
        return ux.format_student_friendly(self.students[sid])

    def fmt_section(self, sec_id: str) -> str:
        return ux.format_section_friendly(self.sections[sec_id], self.courses, self.rooms, self.instructors)

def _schedule_maps(schedule: SemesterSchedule) -> _ScheduleMaps:
    inst_counts: dict[str, int] = {}
    for sec in schedule.sections:
        if sec.instructor_id:
            inst_counts[sec.instructor_id] = inst_counts.get(sec.instructor_id, 0) + 1
    real_insts = sorted(i.instructor_id for i in schedule.instructors)
    return _ScheduleMaps(
        courses={c.course_id: c for c in schedule.courses}, rooms={r.room_id: r for r in schedule.rooms},
        instructors={i.instructor_id: i for i in schedule.instructors}, students={s.student_id: s for s in schedule.students},
        sections={s.section_id: s for s in schedule.sections}, inst_counts=inst_counts,
        course_ids=sorted(c.course_id for c in schedule.courses),
        room_ids=[r.room_id for r in sorted(schedule.rooms, key=lambda r: (r.building, int(r.floor), r.room_id))],
        inst_ids=[""] + real_insts, real_inst_ids=real_insts,
        student_ids=sorted(s.student_id for s in schedule.students),
        section_ids=sorted(s.section_id for s in schedule.sections),
        buildings=sorted({r.building for r in schedule.rooms}),
    )

def _tab_guide(message: str) -> None:
    st.markdown(f"<div class='tab-guide-box'>{html.escape(message)}</div>", unsafe_allow_html=True)

def _chart(fig: go.Figure, key: str | None = None) -> None:
    dark = bool(st.session_state.get("ui_dark_mode", False))
    fig.update_layout(**ux.plotly_theme_layout(dark_mode=dark))
    st.plotly_chart(fig, width="stretch", theme=None, **({"key": key} if key else {}))

def _metric_row(items: list[tuple[str, Any]]) -> None:
    for col, (label, val) in zip(st.columns(len(items)), items):
        col.metric(label, val)

def _flash_banner(state_key: str) -> None:
    flash = st.session_state.pop(state_key, None)
    if flash is not None:
        lvl = flash[0] if flash[0] in ("success", "warning", "error") else "info"
        getattr(st, lvl)(flash[1])
        if hasattr(st, "toast"):
            try:
                st.toast(flash[1])
            except Exception:
                pass

def _flash_and_rerun(state_key: str, level: str, message: str) -> None:
    st.session_state[state_key] = (level, message)
    st.rerun()

def _commit_wb(new_state: WorkbenchState, level: str, message: str) -> None:
    st.session_state["workbench_state"] = new_state
    _flash_and_rerun("workbench_flash", level, message)

def _safe_load_sidecar(loader: Callable[[], Any], fallback: Callable[[], Any], label: str) -> Any:
    """Load an operational JSON sidecar safely, falling back on corruption without overwriting the file."""
    try:
        return loader()
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError) as exc:
        st.warning(f"Could not read saved {label} ({exc}). Loaded safe defaults without overwriting your file.")
        return fallback()

def _ensure_snapshots() -> list[pln.ScheduleSnapshot]:
    if "schedule_snapshots" not in st.session_state:
        sp = cfg.get_ops_dir() / pln.DEFAULT_SNAPSHOTS_PATH.name
        st.session_state["schedule_snapshots"] = _safe_load_sidecar(lambda: pln.load_snapshots(sp), list, "schedule snapshots")
    return st.session_state["schedule_snapshots"]

def _ensure_governance() -> tuple[list[gov.AuditEntry], list[gov.ApprovalRecord]]:
    if "governance_persisted_audit" not in st.session_state or "governance_approvals" not in st.session_state:
        gp = cfg.get_ops_dir() / gov.DEFAULT_GOVERNANCE_PATH.name
        aud, apr = _safe_load_sidecar(lambda: gov.load_governance_store(gp), lambda: ([], []), "audit log and approvals")
        st.session_state["governance_persisted_audit"] = aud
        st.session_state["governance_approvals"] = apr
    return st.session_state["governance_persisted_audit"], st.session_state["governance_approvals"]

def _get_cached_readiness(schedule: SemesterSchedule, *, pending_room_requests: int = 0, pending_meeting_requests: int = 0) -> dict[str, Any]:
    cache_key = (id(schedule), int(pending_room_requests), int(pending_meeting_requests))
    if st.session_state.get("_readiness_cache_key") != cache_key:
        st.session_state["_readiness_cache_val"] = gov.evaluate_publish_readiness(
            schedule,
            pending_room_requests=pending_room_requests,
            pending_meeting_requests=pending_meeting_requests,
        )
        st.session_state["_readiness_cache_key"] = cache_key
    return st.session_state["_readiness_cache_val"]

def _clear_global_search_cb() -> None:
    st.session_state["global_search_query"] = ""

def _apply_search_jump(hit: dict[str, Any]) -> None:
    """Navigate cleanly to the section and focused entity for a Global Search result."""
    jmp = dict(hit.get("jump", {}))
    sec_name = jmp.get("section", "Schedules")
    submode = jmp.get("submode")
    kind = hit.get("kind")
    if kind == "room":
        _on_locate_floorplan({
            "room_id": jmp["room_id"],
            "building": jmp["building"],
            "floor": int(jmp.get("floor", 1)),
            "day": st.session_state.get("fp_day", DAYS[0]),
            "hour": int(st.session_state.get("fp_hour", HOURS[0])),
        })
    elif kind == "teacher":
        st.session_state["ta_selected_teacher"] = jmp["teacher_id"]
    elif kind == "student":
        st.session_state["manage_student_id"] = jmp["student_id"]
    elif kind == "section":
        cal_state, _ = _ensure_calendar_state()
        for wkey, _ in _CAL_FILTER_FIELDS:
            st.session_state[wkey] = []
        st.session_state["cal_filter_sections"] = [jmp["section_id"]]
        st.session_state["calendar_filter_state"] = calv.CalendarFilterState(
            view_mode=cal_state.view_mode,
            selected_date=cal_state.selected_date,
            section_ids=[jmp["section_id"]],
        )
    st.session_state["_clear_global_search"] = True
    _request_nav(sec_name, submode)
    st.rerun()

def _render_global_search_bar(wb_state: WorkbenchState, role: str) -> None:
    """Render the persistent Global Instant Search & Quick-Jump palette."""
    sc1, sc2 = st.columns([5.2, 1.0], vertical_alignment="center")
    placeholder = (
        "Quick Search: type a course (CS101), room (A101), teacher, or student ID to jump..."
        if role == "Administrator"
        else "Quick Search: type a course (CS101), room (A101), building, or teacher name..."
    )
    query = sc1.text_input("Global Search", value="", placeholder=placeholder, key="global_search_query", label_visibility="collapsed")
    if query.strip():
        sc2.button("Clear", key="global_search_clear_btn", on_click=_clear_global_search_cb, width="stretch")
        hits = anl.global_search_schedule(wb_state.working_schedule, query, role=role, max_results=8)
        if not hits:
            st.info(f"No matches found for '{query.strip()}'.")
        else:
            st.caption(f"Quick Search matches for '{query.strip()}' ({len(hits)} shown):")
            for idx, h in enumerate(hits):
                hc1, hc2 = st.columns([4.6, 1.2], vertical_alignment="center")
                hc1.markdown(
                    ux.render_action_card_html(h["title"], h["subtitle"], badge=h["badge"], badge_tone=h["badge_tone"]),
                    unsafe_allow_html=True,
                )
                jump_lbl = {"room": "Open on Map", "teacher": "View Availability", "section": "Open Calendar", "student": "Inspect Student"}.get(h["kind"], "Jump")
                if hc2.button(jump_lbl, key=f"gsearch_jump_{idx}_{h['kind']}_{h['entity_id']}", width="stretch"):
                    _apply_search_jump(h)

def _commit_fp(new_fp: fpe.FloorPlanEditorState, level: str, message: str) -> None:
    st.session_state["floorplan_editor_state"] = new_fp
    _flash_and_rerun("fpe_flash", level, message)

def _try_wb(wb_state: WorkbenchState, fn: Callable[[], tuple[SemesterSchedule, str]], level: str = "success") -> None:
    try:
        updated, note = fn()
        _commit_wb(apply_edit(wb_state, updated, note), level, note)
    except ValueError as exc:
        st.error(str(exc))

def _try_fp(
    fp_state: fpe.FloorPlanEditorState, fn: Callable[[], tuple[fpe.CustomFloorPlan, str, str, tuple[str, str] | None]],
    *, level: str = "success", clear_sel: bool = False,
) -> None:
    try:
        upd, log_note, flash_msg, new_sel = fn()
        if clear_sel:
            st.session_state["fp_selected_item"] = None
        elif new_sel is not None:
            st.session_state["fp_selected_item"] = new_sel
        _commit_fp(fpe.apply_floorplan_edit(fp_state, upd, log_note), level, flash_msg)
    except ValueError as exc:
        st.error(str(exc))

def _ensure_option(key: str, options: list[Any]) -> None:
    if options and st.session_state.get(key) not in options:
        st.session_state[key] = options[0]

def _request_nav(section: str, submode: str | None = None) -> None:
    """Queue a section/submode navigation jump to be applied before nav widgets render."""
    st.session_state["_nav_jump"] = (section, submode)

def _apply_pending_nav() -> None:
    """Apply any pending navigation jump prior to instantiating st.radio nav widgets."""
    st.session_state.setdefault("active_section", ux.NAV_SECTIONS[0])
    st.session_state.setdefault("schedules_mode", _SCHEDULES_MODES[0])
    st.session_state.setdefault("campus_map_mode", _CAMPUS_MAP_MODES[0])
    st.session_state.setdefault("reports_mode", _REPORTS_MODES[0])
    if st.session_state.pop("_clear_global_search", False):
        st.session_state["global_search_query"] = ""
    jump = st.session_state.pop("_nav_jump", None)
    if isinstance(jump, tuple) and len(jump) == 2:
        section, submode = jump
        if section in ux.NAV_SECTIONS:
            st.session_state["active_section"] = section
            sub_key = _SUBMODE_KEYS.get(section)
            if sub_key and submode:
                st.session_state[sub_key] = submode

def _get_student_waitlist() -> list[sops.WaitlistEntry]:
    return st.session_state.setdefault("student_waitlist", [])

def _ensure_floorplan_editor_state(schedule: SemesterSchedule) -> fpe.FloorPlanEditorState:
    if "floorplan_editor_state" not in st.session_state:
        p = cfg.get_ops_dir() / fpe.DEFAULT_CUSTOM_FLOORPLAN_PATH.name
        plan = (
            _safe_load_sidecar(lambda: fpe.load_custom_floorplan(p), lambda: fpe.build_campus_multifloor_plan(schedule), "custom floor plan")
            if p.exists()
            else fpe.build_campus_multifloor_plan(schedule)
        )
        st.session_state["floorplan_editor_state"] = fpe.create_editor_state(plan)
    st.session_state.setdefault("fp_selected_item", None)
    st.session_state.setdefault("fp_last_canvas_event_id", None)
    return st.session_state["floorplan_editor_state"]


def _ensure_teacher_ops(schedule: SemesterSchedule) -> tav.TeacherOpsStore:
    if "teacher_ops_store" not in st.session_state:
        tp = cfg.get_ops_dir() / tav.DEFAULT_TEACHER_OPS_PATH.name
        st.session_state["teacher_ops_store"] = _safe_load_sidecar(
            lambda: tav.load_teacher_ops(tp, schedule),
            lambda: tav.seed_default_teacher_ops(schedule),
            "teacher availability settings",
        )
    else:
        st.session_state["teacher_ops_store"] = tav.ensure_teacher_ops_for_schedule(st.session_state["teacher_ops_store"], schedule)
    return st.session_state["teacher_ops_store"]


def _ensure_campus_ops(schedule: SemesterSchedule) -> cmap.CampusOpsStore:
    if "campus_ops_store" not in st.session_state:
        cp = cfg.get_ops_dir() / cmap.DEFAULT_CAMPUS_OPS_PATH.name
        st.session_state["campus_ops_store"] = _safe_load_sidecar(
            lambda: cmap.load_campus_ops(cp, schedule),
            lambda: cmap.seed_default_campus_ops(schedule),
            "campus room settings",
        )
    else:
        st.session_state["campus_ops_store"] = cmap.ensure_campus_ops_for_schedule(st.session_state["campus_ops_store"], schedule)
    return st.session_state["campus_ops_store"]


def _default_weekday_date(base: date | None = None) -> date:
    d = base or date.today()
    return d + timedelta(days=(7 - d.weekday())) if d.weekday() >= 5 else d


def _date_for_day_in_week(anchor: date, day_name: str) -> date:
    w_start, _ = calv.get_view_date_range("Weekly", anchor)
    return w_start + timedelta(days=list(DAYS).index(day_name)) if day_name in DAYS else anchor

def _render_suggestion_row(sug: dict[str, Any], btn_label: str, btn_key: str, *, disabled: bool = False) -> bool:
    seat_word = "seat" if sug["spare_seats"] == 1 else "seats"
    ic, bc = st.columns([3.0, 1.2])
    ic.markdown(
        f"**{sug['course_id']} — {sug['course_name']}** ({sug['units']} units) | {sug['time_slot']} | "
        f"Room {sug['room_id']} ({sug['building']}, Floor {sug['floor']}) | Teacher: {sug['instructor_name']} | {sug['spare_seats']} open {seat_word}"
    )
    ic.caption(sug["reason"])
    return bc.button(btn_label, key=btn_key, disabled=disabled, width="stretch")

def _render_section_edit_form(
    wb_state: WorkbenchState, maps: _ScheduleMaps, sec: Any,
    *, form_key: str, submit_label: str, include_duration: bool, note_prefix: str,
) -> None:
    schedule = wb_state.working_schedule
    cur_dur = max(1, min(3, int(sec.end_hour) - int(sec.start_hour)))
    with st.form(form_key):
        r1, r2 = st.columns(2)
        ed_inst = r1.selectbox("Teacher", options=maps.inst_ids, index=maps.inst_ids.index(sec.instructor_id) if sec.instructor_id in maps.inst_ids else 0, format_func=maps.fmt_inst)
        ed_room = r2.selectbox("Room", options=maps.room_ids, index=maps.room_ids.index(sec.room_id) if sec.room_id in maps.room_ids else 0, format_func=maps.fmt_room)
        cols = st.columns(3 if include_duration else 2)
        ed_day = cols[0].selectbox("Day", options=list(DAYS), index=list(DAYS).index(sec.day) if sec.day in DAYS else 0)
        ed_start = int(cols[1].selectbox("Start Time", options=list(HOURS), index=list(HOURS).index(int(sec.start_hour)) if int(sec.start_hour) in HOURS else 0, format_func=ux.format_hour_12h))
        ed_dur = int(cols[2].selectbox("Class Length", options=[1, 2, 3], index=[1, 2, 3].index(cur_dur), format_func=lambda h: "1 hour" if h == 1 else f"{h} hours")) if include_duration else max(1, int(sec.end_hour) - int(sec.start_hour))
        ed_pin = st.checkbox("Lock this class time & room (Automatic Fixing will not move it)", value=bool(sec.is_pinned))
        if st.form_submit_button(submit_label, type="primary"):
            end_h = (ed_start + ed_dur) if include_duration else min(HOURS[-1] + 1, ed_start + ed_dur)
            _try_wb(wb_state, lambda: (
                ed.update_section(schedule, sec.section_id, instructor_id=ed_inst, room_id=ed_room, day=ed_day, start_hour=ed_start, end_hour=end_h, is_pinned=bool(ed_pin)),
                f"{note_prefix} {sec.course_id} ({sec.section_id}) to {ed_day} {ux.format_time_range_12h(ed_start, end_h)} in Room {ed_room}{' (Locked)' if ed_pin and include_duration else ''}.",
            ))

def _run_split_with_waitlist(wb_state: WorkbenchState, sec_id: str) -> None:
    def _act() -> tuple[SemesterSchedule, str]:
        updated, created, summary = sops.split_section(wb_state.working_schedule, sec_id)
        msg = summary["message"]
        if _get_student_waitlist():
            updated, rem_wl, enrolled = sops.process_waitlist_for_open_seats(updated, _get_student_waitlist(), course_id=created.course_id)
            st.session_state["student_waitlist"] = rem_wl
            if enrolled:
                msg = f"{msg} Waitlist auto-fill: {'; '.join(a['message'] for a in enrolled)}"
        return updated, msg
    _try_wb(wb_state, _act)

def _render_health_banner(schedule: SemesterSchedule) -> dict[str, Any]:
    banner = ux.build_schedule_health_banner(schedule)
    card_cls = {"red": "health-card-red", "yellow": "health-card-yellow", "green": "health-card-green"}.get(banner["level"], "health-card-yellow")
    bullets = banner["issue_bullets"]
    b_html = ""
    if bullets:
        items = "".join(f"<li>{html.escape(b)}</li>" for b in bullets[:3])
        if len(bullets) > 3:
            items += f"<li>+{len(bullets) - 3} more issue group(s) — open Reports &amp; Export → Problems &amp; Fixes for the full list.</li>"
        b_html = f"<ul style='margin: 6px 0 6px 18px; padding: 0; font-size: 13.5px;'>{items}</ul>"
    st.markdown(
        f"<div class='{card_cls}'><div style='font-size: 16px; font-weight: 700; margin-bottom: 3px; letter-spacing: -0.015em;'>{html.escape(banner['headline'])}</div>"
        f"<div style='font-size: 13.5px;'>{html.escape(banner['summary'])}</div>{b_html}"
        f"<div style='margin-top: 5px; font-size: 13px;'><strong>Next step:</strong> {html.escape(banner['recommended_action'])}</div></div>",
        unsafe_allow_html=True,
    )
    return banner

def _run_and_commit_auto_clean(wb_state: WorkbenchState, time_limit: float, seed: int) -> None:
    try:
        with st.spinner("Fixing schedule problems automatically..."):
            cleaned = run_auto_clean(wb_state, time_limit_seconds=time_limit, seed=seed)
    except ValueError as exc:
        st.error(f"Automatic fixing could not run on the current schedule: {exc} Split any oversized classes in Schedules -> Manage Classes -> Split & Merge and try again.")
        return
    opt = cleaned.last_opt_result
    if opt is None:
        _commit_wb(cleaned, "success", cleaned.change_log[-1])
        return
    msg = ux.format_clean_summary_message(
        before_hard=int(opt.before_metrics["hard_error_count"]), after_hard=int(opt.after_metrics["hard_error_count"]),
        before_soft=int(opt.before_metrics["soft_error_count"]), after_soft=int(opt.after_metrics["soft_error_count"]),
        moved_count=len(opt.moved_sections), reassigned_count=len(opt.reassigned_instructors),
        dropped_count=len(opt.dropped_enrollments), unstaffable_count=len(opt.unstaffable_sections),
    )
    sw_n = len(getattr(opt, "switched_irregular_sections", []))
    extra = [t for cond, t in (
        (sw_n > 0, f"Switched {sw_n} irregular student {'seat' if sw_n == 1 else 'seats'} to better sections"),
        (bool(getattr(opt, "replacement_suggestions", [])), "replacement class suggestions are ready below in Home & Fix"),
    ) if cond]
    if extra:
        joined = "; ".join(extra)
        msg = f"{msg} {joined[0].upper() + joined[1:]}."
    level = "warning" if (opt.unstaffable_sections or int(opt.after_metrics["hard_error_count"]) > 0) else "success"
    _commit_wb(cleaned, level, msg)

def _render_quick_replacement_finder(wb_state: WorkbenchState, sec_id: str, *, key_prefix: str) -> None:
    schedule = wb_state.working_schedule
    maps = _schedule_maps(schedule)
    sec = maps.sections.get(sec_id)
    if sec is None:
        return
    with st.expander("Quick Replacement Finder (1-Click Swap)", expanded=False):
        st.caption(f"Conflict-free replacements for: {maps.fmt_section(sec_id)}")
        sub_col, room_col = st.columns(2)
        with sub_col:
            st.markdown("##### Best Substitute Teachers")
            subs = rep.find_substitute_teachers(schedule, sec_id, max_results=3)
            if not subs:
                st.info("No active, conflict-free substitute teachers are free during this time slot.")
            for c in subs:
                ic, bc = st.columns([2.2, 1.2])
                ic.markdown(f"**{c['name']}** ({c['department']}) — {c['current_sections']} {'class' if c['current_sections'] == 1 else 'classes'}, {c['current_hours']} hrs/wk")
                ic.caption(c["reason"])
                if bc.button("Assign Teacher", key=f"{key_prefix}_assign_sub_{sec_id}_{c['instructor_id']}", width="stretch"):
                    _try_wb(wb_state, lambda c=c: (rep.apply_substitute_teacher(schedule, sec_id, c["instructor_id"]), f"Assigned substitute teacher {c['name']} ({c['instructor_id']}) to {sec.course_id} ({sec_id})."))
        with room_col:
            st.markdown("##### Best Replacement Rooms")
            rooms = rep.find_replacement_rooms(schedule, sec_id, max_results=3)
            if not rooms:
                st.info("No open, suitable replacement rooms are free during this time slot.")
            for c in rooms:
                ic, bc = st.columns([2.2, 1.2])
                ic.markdown(f"**Room {c['room_id']}** ({c['building']}, Floor {c['floor']}, {'Lab' if c['is_lab'] else 'Classroom'}, Seats {c['capacity']})")
                ic.caption(c["reason"])
                if bc.button("Move to Room", key=f"{key_prefix}_move_room_{sec_id}_{c['room_id']}", width="stretch"):
                    _try_wb(wb_state, lambda c=c: (rep.apply_replacement_room(schedule, sec_id, c["room_id"]), f"Moved {sec.course_id} ({sec_id}) to Room {c['room_id']} ({c['building']}, Floor {c['floor']})."))

# --- Tab 1: Manual Builder ---

def _render_mb_classes_subtab(wb_state: WorkbenchState, maps: _ScheduleMaps) -> None:
    schedule = wb_state.working_schedule
    tab_edit, tab_batch, tab_sm = st.tabs(["Edit & Add Class", "Batch Operations", "Split & Merge"])

    with tab_edit:
        st.markdown("#### Edit, Move, Lock, or Delete a Class")
        if not maps.section_ids:
            st.info("No classes exist in this semester yet.")
        else:
            _ensure_option("edit_target_section_id", maps.section_ids)
            target_id = st.selectbox("Choose a Class", options=maps.section_ids, format_func=maps.fmt_section, key="edit_target_section_id")
            sec = maps.sections[target_id]
            _render_section_edit_form(wb_state, maps, sec, form_key=f"edit_section_form_{target_id}", submit_label="Save Class Changes", include_duration=True, note_prefix="Updated")
            dc1, dc2 = st.columns([3, 1.5])
            confirm_del = dc1.checkbox(f"Yes, I am sure I want to delete {sec.course_id} ({target_id})", value=False, key="confirm_delete_section")
            if dc2.button(f"Delete Class ({sec.course_id})", key=f"delete_sec_btn_{target_id}", disabled=not confirm_del, width="stretch"):
                _try_wb(wb_state, lambda: (ed.delete_section(schedule, target_id), f"Deleted class {sec.course_id} ({target_id})."), level="warning")
            _render_quick_replacement_finder(wb_state, target_id, key_prefix="mb")

        with st.expander("Add a New Class", expanded=False):
            with st.form("create_section_form"):
                c1, c2 = st.columns(2)
                new_c = c1.selectbox("Course", options=maps.course_ids, format_func=maps.fmt_course)
                new_i = c2.selectbox("Teacher", options=maps.inst_ids, index=1 if len(maps.inst_ids) > 1 else 0, format_func=maps.fmt_inst)
                new_r = st.selectbox("Room", options=maps.room_ids, format_func=maps.fmt_room)
                tc1, tc2, tc3 = st.columns(3)
                new_d = tc1.selectbox("Day", options=list(DAYS))
                new_s = int(tc2.selectbox("Start Time", options=list(HOURS), format_func=ux.format_hour_12h))
                new_l = int(tc3.selectbox("Class Length", options=[1, 2, 3], index=1, format_func=lambda h: "1 hour" if h == 1 else f"{h} hours"))
                new_stus = st.multiselect("Starting Students (optional)", options=maps.student_ids, format_func=maps.fmt_student)
                new_pin = st.checkbox("Lock this class time & room (Automatic Fixing will not move it)", value=False)
                if st.form_submit_button("Add Class", type="primary"):
                    def _create() -> tuple[SemesterSchedule, str]:
                        upd = ed.create_section(schedule, course_id=new_c, instructor_id=new_i, room_id=new_r, day=new_d, start_hour=new_s, end_hour=new_s + new_l, student_ids=list(new_stus), is_pinned=bool(new_pin))
                        return upd, f"Added class {new_c} ({upd.sections[-1].section_id}) on {new_d} {ux.format_time_range_12h(new_s, new_s + new_l)} in Room {new_r}."
                    _try_wb(wb_state, _create)

    with tab_batch:
        st.markdown("#### Batch Operations Console")
        st.caption("Filter classes and run bulk Lock/Unlock, Time Shifts (with live conflict preview), Auto-Staffing, or Room Resizing as a single undoable action.")
        bf1, bf2, bf3, bf4 = st.columns(4)
        b_bldg = bf1.selectbox("Building", options=["All"] + maps.buildings, key="batch_flt_bldg")
        b_day = bf2.selectbox("Day", options=["All"] + list(DAYS), key="batch_flt_day")
        b_course = bf3.selectbox("Course", options=["All"] + maps.course_ids, key="batch_flt_course")
        b_stat = bf4.selectbox("Status", options=list(gov.BATCH_STATUS_FILTERS), key="batch_flt_status")
        matched = gov.filter_sections_for_batch(
            schedule,
            building=None if b_bldg == "All" else b_bldg,
            day=None if b_day == "All" else b_day,
            course_id=None if b_course == "All" else b_course,
            status_filter=b_stat,
        )
        matched_ids = [s.section_id for s in matched]
        st.caption(f"Matched {len(matched_ids)} class(es).")
        sel_batch_ids = st.multiselect(
            "Select Classes for Batch Action (leave empty to apply to all matched classes)",
            options=matched_ids,
            default=[],
            format_func=maps.fmt_section,
            key="batch_selected_ids",
            placeholder=f"All {len(matched_ids)} matched class(es)",
        )
        eff_ids = sel_batch_ids if sel_batch_ids else matched_ids

        ba1, ba2, ba3, ba4 = st.columns(4)
        if ba1.button("Bulk Lock", key="batch_pin_btn", disabled=not eff_ids, width="stretch"):
            upd, info = gov.apply_batch_pin(schedule, eff_ids, pinned=True)
            _commit_wb(apply_edit(wb_state, upd, info["message"], category="Batch"), "success", info["message"])
        if ba2.button("Bulk Unlock", key="batch_unpin_btn", disabled=not eff_ids, width="stretch"):
            upd, info = gov.apply_batch_pin(schedule, eff_ids, pinned=False)
            _commit_wb(apply_edit(wb_state, upd, info["message"], category="Batch"), "info", info["message"])
        if ba3.button("Auto-Staff Unstaffed", key="batch_staff_btn", disabled=not eff_ids, type="primary", width="stretch"):
            upd, info = gov.apply_batch_auto_staff(schedule, eff_ids)
            if info["staffed_count"] > 0:
                _commit_wb(apply_edit(wb_state, upd, info["message"], category="Batch"), "success", info["message"])
            else:
                st.info(info["message"])
        if ba4.button("Auto-Fix Bad Rooms", key="batch_rooms_btn", disabled=not eff_ids, width="stretch"):
            upd, info = gov.apply_batch_auto_resize_rooms(schedule, eff_ids)
            if info["moved_count"] > 0:
                _commit_wb(apply_edit(wb_state, upd, info["message"], category="Batch"), "success", info["message"])
            else:
                st.info(info["message"])

        st.markdown("##### Bulk Time / Day Shift (With Live Conflict Preview)")
        bs1, bs2, bs3 = st.columns([1.4, 1.4, 1.4], vertical_alignment="bottom")
        sh_day = bs1.selectbox("Move to Day", options=["Keep Original Day"] + list(DAYS), key="batch_shift_day")
        sh_hr = int(bs2.selectbox("Shift Hours", options=[-2, -1, 0, 1, 2], index=3, format_func=lambda d: f"{d:+d} hour(s)" if d else "No hour shift", key="batch_shift_hour"))
        target_d = None if sh_day == "Keep Original Day" else sh_day
        if eff_ids and (target_d is not None or sh_hr != 0):
            prev = gov.preview_batch_shift(schedule, eff_ids, target_day=target_d, hour_delta=sh_hr)
            delta_color = "#1E7A56" if prev["hard_delta"] <= 0 else "#C24124"
            st.markdown(
                ux.render_kpi_strip_html([
                    ("Classes Moving", prev["moved_count"], "#0B6E6E"),
                    ("Skipped (Locked/Bounds)", prev["skipped_count"], "#626763"),
                    ("Urgent Before", prev["before_hard_errors"], "#626763"),
                    ("Urgent After Preview", prev["after_hard_errors"], delta_color),
                ]),
                unsafe_allow_html=True,
            )
            if bs3.button("Apply Batch Shift", key="batch_apply_shift_btn", type="primary", disabled=prev["moved_count"] == 0, width="stretch"):
                _commit_wb(apply_edit(wb_state, prev["proposed_schedule"], prev["message"], category="Batch"), "success" if prev["hard_delta"] <= 0 else "warning", prev["message"])
        else:
            bs3.button("Apply Batch Shift", key="batch_apply_shift_btn", disabled=True, width="stretch")

    with tab_sm:
        st.markdown("#### Split an Overcrowded Class")
        st.caption("Divide a large class evenly into two balanced classes and automatically find a free room and teacher.")
        splittable = [s.section_id for s in sorted(schedule.sections, key=lambda s: (-len(set(s.student_ids)), s.section_id)) if len(set(s.student_ids)) >= 2]
        if not splittable:
            st.info("No classes currently have 2 or more enrolled students to split.")
        else:
            _ensure_option("mb_split_section_id", splittable)
            sp_id = st.selectbox("Choose a Class to Split", options=splittable, format_func=maps.fmt_section, key="mb_split_section_id")
            sp_sec = maps.sections[sp_id]
            sp_rm = maps.rooms.get(sp_sec.room_id)
            st.caption(f"Currently {len(set(sp_sec.student_ids))} students in Room {sp_sec.room_id} (capacity {sp_rm.capacity if sp_rm else 'unknown'}).")
            if st.button("Split Into Two Balanced Classes", key="mb_split_section_btn", type="primary"):
                _run_split_with_waitlist(wb_state, sp_id)

        st.divider()
        st.markdown("#### Merge Two Small Classes")
        st.caption("Combine two classes of the same course into one class to free up a teacher and room.")
        by_course: dict[str, list[str]] = {}
        for sid in maps.section_ids:
            by_course.setdefault(maps.sections[sid].course_id, []).append(sid)
        mergeable = sorted(cid for cid, sids in by_course.items() if len(sids) >= 2)
        if not mergeable:
            st.info("No courses currently have 2 or more classes available to merge.")
        else:
            _ensure_option("mb_merge_course_id", mergeable)
            m_cid = st.selectbox("Choose a Course", options=mergeable, format_func=maps.fmt_course, key="mb_merge_course_id")
            c_secs = by_course[m_cid]
            _ensure_option("mb_merge_primary_id", c_secs)
            mc1, mc2 = st.columns(2)
            p_id = mc1.selectbox("Primary Class (Keep This Time & Teacher)", options=c_secs, format_func=maps.fmt_section, key="mb_merge_primary_id")
            s_opts = [sid for sid in c_secs if sid != p_id]
            _ensure_option("mb_merge_secondary_id", s_opts)
            s_id = mc2.selectbox("Secondary Class (Move Students From Here)", options=s_opts, format_func=maps.fmt_section, key="mb_merge_secondary_id")
            confirm_m = st.checkbox(f"Yes, I am sure I want to merge {s_id} into {p_id} and remove {s_id}", value=False, key="mb_confirm_merge")
            if st.button("Merge Into One Class", key="mb_merge_sections_btn", type="primary", disabled=not confirm_m):
                _try_wb(wb_state, lambda: (lambda res: (res[0], res[1]["message"]))(sops.merge_sections(schedule, p_id, s_id)))


def _render_mb_students_subtab(wb_state: WorkbenchState, maps: _ScheduleMaps) -> None:
    schedule = wb_state.working_schedule
    sel_student = None
    if maps.student_ids:
        _ensure_option("manage_student_id", maps.student_ids)
        sel_sid = st.selectbox("Choose a Student", options=maps.student_ids, format_func=maps.fmt_student, key="manage_student_id")
        sel_student = maps.students[sel_sid]

    tab_enr, tab_irreg, tab_deg = st.tabs(["Enroll & Status", "Irregular & Waitlist", "Degree & Prereq Audit"])

    with tab_enr:
        st.markdown("#### Enroll, Remove, Drop, or Reinstate a Student")
        if sel_student is None:
            st.info("No students exist in this semester yet.")
        else:
            sel_sid = sel_student.student_id
            enrolled = [f"{s.course_id} ({s.section_id})" for s in schedule.sections if sel_sid in s.student_ids]
            st.caption(
                f"Status: {'DROPPED' if sel_student.is_dropped else 'Active'} | "
                f"Standing: {'Irregular' if sel_student.is_irregular else 'Regular'} | "
                f"Enrolled classes ({len(enrolled)}): {', '.join(enrolled) if enrolled else 'None'}"
            )
            if maps.section_ids:
                _ensure_option("enroll_target_section_id", maps.section_ids)
                enr_sec = st.selectbox("Choose a Class for Enrollment", options=maps.section_ids, format_func=maps.fmt_section, key="enroll_target_section_id")
                eb1, eb2 = st.columns(2)
                if eb1.button("Enroll in Class", key="btn_enroll_student", width="stretch"):
                    _try_wb(wb_state, lambda: (ed.enroll_student(schedule, sel_sid, enr_sec), f"Enrolled student {sel_sid} in {maps.sections[enr_sec].course_id} ({enr_sec})."))
                if eb2.button("Remove from Class", key="btn_unenroll_student", width="stretch"):
                    _try_wb(wb_state, lambda: (ed.unenroll_student(schedule, sel_sid, enr_sec), f"Removed student {sel_sid} from {maps.sections[enr_sec].course_id} ({enr_sec})."))

            rm_now = st.checkbox("Remove student from all classes right away (leave unchecked to let Automatic Fixing clean up rosters)", value=False, key="drop_remove_immediately")
            confirm_drop = st.checkbox(f"Yes, I am sure I want to drop student {sel_sid}", value=False, key="confirm_drop_student", disabled=sel_student.is_dropped)
            db1, db2 = st.columns(2)
            if db1.button("Drop Student", disabled=(sel_student.is_dropped or not confirm_drop), key="btn_drop_student", width="stretch"):
                updated = ed.drop_student(schedule, sel_sid, remove_from_sections=bool(rm_now))
                note = f"Dropped student {sel_sid} ({'removed from classes right away' if rm_now else 'left on class rosters for Automatic Fixing to clear'})."
                if rm_now and _get_student_waitlist():
                    updated, rem_wl, acts = sops.process_waitlist_for_open_seats(updated, _get_student_waitlist())
                    st.session_state["student_waitlist"] = rem_wl
                    if acts:
                        note = f"{note} Auto-enrolled from waitlist: {'; '.join(a['message'] for a in acts)}"
                _commit_wb(apply_edit(wb_state, updated, note), "warning", note)
            if db2.button("Reinstate Student", disabled=not sel_student.is_dropped, key="btn_reinstate_student", width="stretch"):
                _commit_wb(apply_edit(wb_state, ed.reinstate_student(schedule, sel_sid), f"Reinstated student {sel_sid}."), "success", f"Reinstated student {sel_sid}.")

        with st.expander("Add a New Student", expanded=False):
            with st.form("add_student_form"):
                sc1, sc2 = st.columns(2)
                s_irreg = sc1.checkbox("Irregular student (custom course list)", value=True)
                s_yr = int(sc2.selectbox("Year Level", options=[1, 2, 3, 4], index=1))
                s_comp = st.multiselect("Courses Already Completed", options=maps.course_ids, format_func=maps.fmt_course)
                s_blk = st.text_input("Class Group / Block (optional)", value="")
                if st.form_submit_button("Add Student", type="primary"):
                    def _add_stu() -> tuple[SemesterSchedule, str]:
                        upd, stu = ed.add_student(schedule, is_irregular=bool(s_irreg), year_level=s_yr, completed_courses=list(s_comp), block_id=s_blk.strip() or None)
                        return upd, f"Added {'irregular' if stu.is_irregular else 'regular'} student {stu.student_id} (Year {stu.year_level})."
                    _try_wb(wb_state, _add_stu)

    with tab_irreg:
        st.markdown("#### Irregular Student Helper (Smart Section Switch & Replacements)")
        st.caption("Move irregular students into better-fitting open sections without changing regular block schedules, or find eligible replacement classes.")
        if st.button("Smart-Switch Irregular Students to Better Sections", key="mb_smart_switch_irregular_btn", type="primary"):
            upd_s, switches = ir.reassign_irregular_sections(schedule)
            if switches:
                n_stu = len({sw["student_id"] for sw in switches})
                note = f"Switched {n_stu} irregular {'student' if n_stu == 1 else 'students'} ({len(switches)} section {'switch' if len(switches) == 1 else 'switches'}) to better open sections without moving regular blocks."
                _commit_wb(apply_edit(wb_state, upd_s, note), "success", note)
            else:
                st.info("All irregular students are already in their best available sections.")

        st.divider()
        if sel_student is None:
            st.info("Select a student above to find eligible replacement or extra classes.")
        elif sel_student.is_dropped:
            st.info(f"Student {sel_student.student_id} is currently dropped. Reinstate them first.")
        else:
            st.markdown(f"##### Course Suggestions for {ux.format_student_friendly(sel_student)}")
            comp_set = set(sel_student.completed_courses)
            missing_secs = [
                (sec, [p for p in maps.courses[sec.course_id].prereqs if p not in comp_set])
                for sec in sorted(schedule.sections, key=lambda s: (s.course_id, s.section_id))
                if sel_student.student_id in sec.student_ids and sec.course_id in maps.courses
            ]
            missing_secs = [(s, m) for s, m in missing_secs if m]

            rm_sec_id: str | None = None
            lookup_cid: str | None = None
            if missing_secs:
                st.warning(f"Student {sel_student.student_id} is missing prerequisites for: " + "; ".join(f"{s.course_id} ({s.section_id}, missing {', '.join(m)})" for s, m in missing_secs) + ".")
                miss_map = {s.section_id: (s, m) for s, m in missing_secs}
                rep_opts = [s.section_id for s, _ in missing_secs] + [""]
                rep_key = f"mb_irreg_replace_sec_{sel_student.student_id}"
                _ensure_option(rep_key, rep_opts)
                chosen_rep = st.selectbox(
                    "Class to Replace", options=rep_opts, key=rep_key,
                    format_func=lambda sid: "Keep current classes — Find a Replacement / Extra Class instead" if not sid else f"Replace {miss_map[sid][0].course_id} ({sid}) — missing {', '.join(miss_map[sid][1])}",
                )
                if chosen_rep:
                    rm_sec_id, lookup_cid = chosen_rep, miss_map[chosen_rep][0].course_id

            if rm_sec_id is None:
                drop_opts = [""] + maps.course_ids
                drop_key = f"mb_irreg_dropped_course_{sel_student.student_id}"
                if st.session_state.get(drop_key) not in drop_opts:
                    st.session_state[drop_key] = ""
                chosen_drop = st.selectbox("Find a Replacement / Extra Class", options=drop_opts, key=drop_key, format_func=lambda cid: "Any eligible open course (Extra Class)" if not cid else f"Replacing {maps.fmt_course(cid)}")
                lookup_cid = chosen_drop or None

            sugs = ir.suggest_replacement_courses(schedule, sel_student.student_id, dropped_course_id=lookup_cid, max_results=3)
            if not sugs:
                st.info(f"No open, conflict-free classes with satisfied prerequisites are available for {sel_student.student_id}.")
            else:
                btn_lbl = "Switch to This Class" if rm_sec_id else "Enroll in This Class"
                for idx, sug in enumerate(sugs):
                    if _render_suggestion_row(sug, btn_lbl, f"mb_irreg_apply_{sel_student.student_id}_{sug['section_id']}_{idx}"):
                        note = (
                            f"Switched student {sel_student.student_id} from {maps.sections[rm_sec_id].course_id} ({rm_sec_id}) to {sug['course_id']} ({sug['section_id']})."
                            if rm_sec_id else f"Enrolled student {sel_student.student_id} in {sug['course_id']} ({sug['section_id']})."
                        )
                        _try_wb(wb_state, lambda sug=sug, note=note: (ir.apply_replacement_course(schedule, sel_student.student_id, sug["section_id"], remove_from_section_id=rm_sec_id), note))

        st.divider()
        st.markdown("#### Student Waitlist (Irregular Students Get Priority)")
        wl = _get_student_waitlist()
        wl_add, wl_list = st.columns([1.15, 1.85])
        with wl_add:
            st.markdown("##### Add Student to Waitlist")
            act_sids = [sid for sid in maps.student_ids if not maps.students[sid].is_dropped]
            if not act_sids or not maps.course_ids:
                st.info("Add at least one active student and course before using the waitlist.")
            else:
                with st.form("wl_add_form"):
                    wl_stu = st.selectbox("Student", options=act_sids, format_func=maps.fmt_student)
                    wl_cid = st.selectbox("Course", options=maps.course_ids, format_func=maps.fmt_course)
                    wl_notes = st.text_input("Notes (optional)", value="")
                    if st.form_submit_button("Add to Waitlist", type="primary"):
                        try:
                            st.session_state["student_waitlist"] = sops.add_to_waitlist(wl, schedule, course_id=wl_cid, student_id=wl_stu, notes=wl_notes)
                            _flash_and_rerun("workbench_flash", "success", f"Added student {wl_stu} to the waitlist for {wl_cid}.")
                        except ValueError as exc:
                            st.error(str(exc))
        with wl_list:
            st.markdown("##### Current Waitlist (Highest Priority First)")
            if not wl:
                st.info("No students are currently waiting for open seats.")
            else:
                ordered = sorted(wl, key=lambda e: (not e.is_irregular, e.requested_order))
                st.markdown(ux.render_html_table(pd.DataFrame([
                    {"Priority #": r, "Student": e.student_id, "Standing": "Irregular (Priority)" if e.is_irregular else "Regular",
                     "Course": f"{e.course_id} — {maps.courses[e.course_id].name}" if e.course_id in maps.courses else e.course_id, "Notes": e.notes or "-"}
                    for r, e in enumerate(ordered, start=1)
                ])), unsafe_allow_html=True)
                wl_keys = [f"{e.course_id}::{e.student_id}" for e in ordered]
                wl_lbls = {f"{e.course_id}::{e.student_id}": f"{e.student_id} ({'Irregular' if e.is_irregular else 'Regular'}) -> {e.course_id}" for e in ordered}
                _ensure_option("wl_remove_select", wl_keys)
                chosen = st.selectbox("Choose a Waitlist Entry", options=wl_keys, format_func=wl_lbls.__getitem__, key="wl_remove_select")
                wb1, wb2 = st.columns(2)
                if wb1.button("Remove from Waitlist", key="wl_remove_btn", width="stretch"):
                    rc, rs = chosen.split("::", 1)
                    st.session_state["student_waitlist"] = sops.remove_from_waitlist(wl, course_id=rc, student_id=rs)
                    _flash_and_rerun("workbench_flash", "info", f"Removed student {rs} from the {rc} waitlist.")
                if wb2.button("Auto-Fill Open Seats from Waitlist", key="wl_autofill_btn", type="primary", width="stretch"):
                    upd_s, rem_wl, acts = sops.process_waitlist_for_open_seats(schedule, wl)
                    if acts:
                        st.session_state["student_waitlist"] = rem_wl
                        note = f"Auto-filled {len(acts)} open seat(s) from waitlist: {'; '.join(a['message'] for a in acts)}"
                        _commit_wb(apply_edit(wb_state, upd_s, note), "success", note)
                    else:
                        st.info("No open, conflict-free seats are currently available for the students on the waitlist.")

    with tab_deg:
        st.markdown("#### Student Degree Progress & Prerequisite Tree")
        if sel_student is not None:
            aud = anl.audit_student_degree_progress(schedule, sel_student.student_id)
            tone = {"On Track": "navy", "Near Completion": "green", "Prereq Alert": "danger", "Needs Advising": "amber", "Dropped": "amber"}.get(aud["graduation_status"], "navy")
            st.markdown(
                ux.render_progress_bar_html(
                    f"Degree Completion — {aud['student_id']} ({aud['graduation_status']})",
                    aud["progress_pct"],
                    subtitle=f"Completed: {aud['completed_units']} units ({len(aud['completed_courses'])} courses) · In Progress: {aud['in_progress_units']} units ({len(aud['in_progress_courses'])} courses) · Catalog Total: {aud['total_catalog_units']} units",
                    tone=tone,
                ),
                unsafe_allow_html=True,
            )
            if aud["prereq_violations"]:
                st.error("Prerequisite Violation(s): " + "; ".join(f"{v['course_id']} ({v['section_id']}) missing {', '.join(v['missing_prereqs'])}" for v in aud["prereq_violations"]))
            with st.expander(f"Visual Weekly Timetable — {aud['student_id']}", expanded=False):
                w_start, w_end = calv.get_view_date_range("Weekly", _default_weekday_date())
                stu_occs = calv.build_calendar_occurrences(
                    schedule, start_date=w_start, end_date=w_end,
                    filters=calv.CalendarFilterState(view_mode="Weekly", selected_date=w_start, student_ids=[sel_student.student_id]),
                )
                if stu_occs:
                    st.markdown(
                        calv.build_schedule_grid_html(
                            stu_occs, view_mode="Weekly", selected_date=w_start, now=datetime.now(),
                            dark_mode=bool(st.session_state.get("ui_dark_mode", False)), light_tint=ux.DEFAULT_LIGHT_TINT,
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("This student is not enrolled in any classes this semester.")
            dc1, dc2 = st.columns(2)
            with dc1:
                st.markdown(f"##### Eligible Next Courses ({len(aud['eligible_next_courses'])})")
                if aud["eligible_next_courses"]:
                    st.markdown(ux.render_html_table(pd.DataFrame([
                        {"Course": f"{c['course_id']} — {c['name']}", "Year": c["year_level"], "Units": c["units"], "Open Sections": c["open_sections"]}
                        for c in aud["eligible_next_courses"]
                    ])), unsafe_allow_html=True)
                else:
                    st.info("All eligible catalog courses are completed or in progress.")
            with dc2:
                st.markdown(f"##### Blocked by Missing Prerequisites ({len(aud['blocked_courses'])})")
                if aud["blocked_courses"]:
                    st.markdown(ux.render_html_table(pd.DataFrame([
                        {"Course": f"{c['course_id']} — {c['name']}", "Year": c["year_level"], "Missing Prereqs": ", ".join(c["missing_prereqs"])}
                        for c in aud["blocked_courses"]
                    ])), unsafe_allow_html=True)
                else:
                    st.success("No courses are blocked by prerequisites for this student.")

        st.divider()
        st.markdown("#### Campus Course Prerequisite Chain & Gateway Bottlenecks")
        st.caption("Larger amber nodes show gateway courses that unlock the highest number of downstream courses.")
        pg = anl.build_course_prerequisite_graph(schedule, dark_mode=bool(st.session_state.get("ui_dark_mode", False)))
        _chart(pg["figure"], key="degree_prereq_dag_chart")
        top_bn = [b for b in pg["bottlenecks"] if b["total_unlocks"] > 0][:8]
        if top_bn:
            st.markdown(ux.render_html_table(pd.DataFrame([
                {"Course": f"{b['course_id']} — {b['name']}", "Year": b["year_level"], "Direct Unlocks": b["direct_unlocks"],
                 "Total Downstream Unlocks": b["total_unlocks"], "Blocked Student Dependencies": b["blocked_student_refs"]}
                for b in top_bn
            ])), unsafe_allow_html=True)


def _render_mb_teachers_subtab(wb_state: WorkbenchState, maps: _ScheduleMaps) -> None:
    schedule = wb_state.working_schedule
    tab_eq, tab_stat = st.tabs(["Workload Equity & Rebalancer", "Status & Hiring"])

    with tab_eq:
        st.markdown("#### Teacher Workload & Burnout Equity Analyzer")
        wl = anl.analyze_teacher_workloads(schedule)
        eq_tone = "green" if wl["equity_score"] >= 80 else ("amber" if wl["equity_score"] >= 60 else "danger")
        st.markdown(
            ux.render_progress_bar_html(
                "Faculty Workload Equity Score",
                wl["equity_score"],
                subtitle=f"Average {wl['avg_hours']} hrs/wk (spread ±{wl['std_hours']}h) across {wl['active_count']} active teachers.",
                tone=eq_tone,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            ux.render_kpi_strip_html([
                ("Active Teachers", wl["active_count"], "#0B6E6E"),
                ("Avg Hours / Wk", wl["avg_hours"], "#181A19"),
                ("High Load", wl["overloaded_count"], "#C24124" if wl["overloaded_count"] else "#1E7A56"),
                ("Back-to-Back Streaks", wl["streak_alert_count"], "#9A6300" if wl["streak_alert_count"] else "#1E7A56"),
                ("Underloaded (<3h)", wl["underloaded_count"], "#626763"),
            ]),
            unsafe_allow_html=True,
        )
        if not wl["df"].empty:
            disp_wl = wl["df"][["name", "department", "section_count", "weekly_hours", "total_students", "unique_courses", "max_consecutive_hours", "delta_vs_dept", "status"]].rename(columns={
                "name": "Teacher", "department": "Dept", "section_count": "Classes", "weekly_hours": "Hrs/Wk",
                "total_students": "Students", "unique_courses": "Preps", "max_consecutive_hours": "Max Streak (h)",
                "delta_vs_dept": "vs Dept Avg", "status": "Load Status",
            })
            st.markdown(ux.render_html_table(disp_wl), unsafe_allow_html=True)

        st.markdown("##### One-Click Load Rebalance Suggestions")
        transfers = anl.suggest_workload_transfers(schedule, max_results=6)
        if not transfers:
            st.success("Faculty workloads are well balanced — no conflict-free load transfers are needed right now.")
        else:
            for idx, tr in enumerate(transfers):
                tc1, tc2 = st.columns([4.4, 1.3], vertical_alignment="center")
                tc1.markdown(
                    ux.render_action_card_html(
                        f"Move {tr['course_id']} ({tr['section_id']}) · {tr['day']} {ux.format_time_range_12h(tr['start_hour'], tr['end_hour'])}",
                        tr["reason"],
                        badge="Same Dept" if tr["same_department"] else "Cross-Dept",
                        badge_tone="green" if tr["same_department"] else "blue",
                    ),
                    unsafe_allow_html=True,
                )
                if tc2.button("Transfer Class", key=f"wl_transfer_btn_{idx}_{tr['section_id']}_{tr['to_instructor_id']}", type="primary", width="stretch"):
                    note = f"Rebalanced workload: transferred {tr['course_id']} ({tr['section_id']}) from {tr['from_name']} to {tr['to_name']}."
                    _try_wb(wb_state, lambda tr=tr, note=note: (anl.apply_workload_transfer(schedule, tr["section_id"], tr["to_instructor_id"]), note))

    with tab_stat:
        st.markdown("#### Manage Teacher Status")
        if not maps.real_inst_ids:
            st.info("No teachers exist in this semester yet.")
        else:
            _ensure_option("manage_instructor_id", maps.real_inst_ids)
            sel_iid = st.selectbox("Choose a Teacher", options=maps.real_inst_ids, format_func=maps.fmt_inst, key="manage_instructor_id")
            inst = maps.instructors[sel_iid]
            assigned = [f"{s.course_id} ({s.section_id})" for s in schedule.sections if s.instructor_id == sel_iid]
            st.caption(f"Status: {'Active' if inst.is_active else 'LAID OFF'} | Department: {inst.department} | Assigned classes ({len(assigned)}): {', '.join(assigned) if assigned else 'None'}")
            unassign = st.checkbox("Remove teacher from their classes right away", value=False, key="layoff_unassign_sections")
            confirm_lo = st.checkbox(f"Yes, I am sure I want to lay off / deactivate {inst.name}", value=False, key="confirm_layoff_instructor", disabled=not inst.is_active)
            lb1, lb2 = st.columns(2)
            if lb1.button("Lay Off / Deactivate Teacher", disabled=(not inst.is_active or not confirm_lo), key="btn_layoff_instructor", width="stretch"):
                note = f"Deactivated teacher {inst.name} ({sel_iid}). Click Fix All Problems Automatically at the top to assign a replacement."
                _commit_wb(apply_edit(wb_state, ed.lay_off_instructor(schedule, sel_iid, unassign_sections=bool(unassign)), note), "warning", note)
            if lb2.button("Bring Teacher Back (Active)", disabled=inst.is_active, key="btn_reinstate_instructor", width="stretch"):
                note = f"Reinstated teacher {inst.name} ({sel_iid})."
                _commit_wb(apply_edit(wb_state, ed.reinstate_instructor(schedule, sel_iid), note), "success", note)

        with st.expander("Hire / Add a Teacher", expanded=False):
            with st.form("add_instructor_form"):
                tc1, tc2 = st.columns(2)
                i_name, i_dept = tc1.text_input("Full Name", value=""), tc2.text_input("Department", value="CS")
                if st.form_submit_button("Add Teacher", type="primary"):
                    def _add_inst() -> tuple[SemesterSchedule, str]:
                        upd, ci = ed.add_instructor(schedule, name=i_name, department=i_dept)
                        return upd, f"Added teacher {ci.name} ({ci.department}, {ci.instructor_id})."
                    _try_wb(wb_state, _add_inst)


def _render_mb_io_subtab(wb_state: WorkbenchState, maps: _ScheduleMaps) -> None:
    schedule = wb_state.working_schedule
    st.markdown("#### Download or Print Timetables")
    st.caption("Download a spreadsheet for Excel, a printable timetable sheet (Print -> Save as PDF), or a calendar file (.ics).")
    scope_lbl = st.radio("What would you like to download or print?", options=["Full Campus", "One Teacher", "One Room", "One Student"], horizontal=True, key="io_export_scope")

    scope_cfg = {
        "One Teacher": ("instructor", maps.real_inst_ids, "io_export_teacher", "Choose a Teacher", maps.fmt_inst, "teacher"),
        "One Room": ("room", maps.room_ids, "io_export_room", "Choose a Room", maps.fmt_room, "room"),
        "One Student": ("student", maps.student_ids, "io_export_student", "Choose a Student", maps.fmt_student, "student"),
    }
    scope, ent_id, slug, can_exp = "campus", None, "campus", True
    exp_i = exp_r = exp_s = None
    if scope_lbl in scope_cfg:
        scope, opts, wkey, lbl, fmt, pfx = scope_cfg[scope_lbl]
        if not opts:
            st.info(f"No {pfx}s exist in this semester yet.")
            can_exp = False
        else:
            _ensure_option(wkey, opts)
            ent_id = st.selectbox(lbl, options=opts, format_func=fmt, key=wkey)
            slug = f"{pfx}_{ent_id}"
            exp_i, exp_r, exp_s = (ent_id if scope == k else None for k in ("instructor", "room", "student"))

    if can_exp:
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button("Download Spreadsheet (CSV for Excel)", data=iox.export_sections_to_csv(schedule, instructor_id=exp_i, room_id=exp_r, student_id=exp_s), file_name=f"semester_{schedule.semester_id}_{slug}.csv", mime="text/csv", key="io_dl_csv_btn", width="stretch")
        dl2.download_button("Download Printable Sheet (HTML / Print to PDF)", data=iox.export_printable_timetable_html(schedule, scope=scope, entity_id=ent_id), file_name=f"semester_{schedule.semester_id}_{slug}_timetable.html", mime="text/html", key="io_dl_html_btn", width="stretch")
        dl3.download_button("Download Calendar File (.ics for Google / Outlook)", data=iox.export_schedule_to_ics(schedule, instructor_id=exp_i, room_id=exp_r, student_id=exp_s), file_name=f"semester_{schedule.semester_id}_{slug}.ics", mime="text/calendar", key="io_dl_ics_btn", width="stretch")

    st.divider()
    st.markdown("#### Upload Schedule Spreadsheet (CSV)")
    st.caption("Download the CSV above as a template, edit in Excel, and upload here. Click Undo Last Change anytime to revert.")
    up_csv = st.file_uploader("Upload a CSV schedule file", type=["csv"], key="io_csv_uploader")
    mode_lbl = st.radio("Import Mode", options=["Add or Update Classes (Keep Existing)", "Replace All Classes"], index=0, key="io_csv_import_mode")
    imp_mode = "replace" if mode_lbl == "Replace All Classes" else "merge"
    confirm_rep = True if imp_mode != "replace" else st.checkbox("Yes, I am sure I want to replace all existing classes in this semester with the uploaded CSV", value=False, key="io_confirm_csv_replace")
    if st.button("Import Uploaded CSV", key="io_import_csv_btn", type="primary", disabled=(up_csv is None or not confirm_rep)):
        def _imp() -> tuple[SemesterSchedule, str]:
            raw = up_csv.getvalue()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
            upd, sm = iox.import_sections_from_csv(schedule, text, mode=imp_mode)
            return upd, f"Imported CSV ({mode_lbl}): processed {sm['rows_processed']} row(s) ({sm['added']} added, {sm['updated']} updated; {sm['total_sections']} total classes)."
        _try_wb(wb_state, _imp)


def _render_recent_changes_expander(wb_state: WorkbenchState) -> None:
    with st.expander("Recent Changes Made", expanded=False):
        recent = list(reversed(wb_state.change_log[-15:]))
        if not recent:
            st.caption("No changes recorded yet.")
        else:
            for idx, entry in enumerate(recent, start=1):
                st.markdown(f"{idx}. {entry}")


# --- Tab 2: Calendar ---

def _ensure_calendar_state() -> tuple[calv.CalendarFilterState, list[calv.SpecialDateEvent]]:
    if "calendar_filter_state" not in st.session_state:
        st.session_state["calendar_filter_state"] = calv.CalendarFilterState(view_mode="Weekly", selected_date=date.today())
    if "calendar_special_events" not in st.session_state:
        ep = cfg.get_ops_dir() / calv.DEFAULT_CALENDAR_EVENTS_PATH.name
        st.session_state["calendar_special_events"] = (
            _safe_load_sidecar(lambda: calv.load_special_events(ep), lambda: calv.default_special_events(date.today()), "calendar events")
            if ep.exists()
            else calv.default_special_events(date.today())
        )
    return st.session_state["calendar_filter_state"], st.session_state["calendar_special_events"]

def _sync_calendar_filters_from_widgets() -> None:
    cal: calv.CalendarFilterState = st.session_state["calendar_filter_state"]
    st.session_state["calendar_filter_state"] = calv.CalendarFilterState(
        view_mode=cal.view_mode, selected_date=cal.selected_date,
        **{attr: list(st.session_state.get(wkey, getattr(cal, attr))) for wkey, attr in _CAL_FILTER_FIELDS},
    )

def _on_cal_view_mode_change() -> None:
    cal: calv.CalendarFilterState = st.session_state["calendar_filter_state"]
    st.session_state["calendar_filter_state"] = calv.set_calendar_view_mode(cal, str(st.session_state.get("cal_view_mode", cal.view_mode)))

def _on_cal_navigate(direction: str) -> None:
    st.session_state["calendar_filter_state"] = calv.navigate_calendar(st.session_state["calendar_filter_state"], direction)

def _on_cal_clear_filters() -> None:
    cal: calv.CalendarFilterState = st.session_state["calendar_filter_state"]
    for wkey, _ in _CAL_FILTER_FIELDS:
        st.session_state[wkey] = []
    st.session_state["calendar_filter_state"] = calv.CalendarFilterState(view_mode=cal.view_mode, selected_date=cal.selected_date)

def _on_locate_floorplan(target: dict[str, Any]) -> None:
    st.session_state["floorplan_focus_target"] = copy.deepcopy(target)
    st.session_state.pop("fp_applied_focus_target", None)

def _on_clear_floorplan_focus() -> None:
    st.session_state.pop("floorplan_focus_target", None)
    st.session_state.pop("fp_applied_focus_target", None)

def process_schedule_grid_event(
    event: dict[str, Any] | None,
    last_event_id: str | None,
) -> tuple[str | None, str | None]:
    """Deduplicate a schedule-grid card click event, returning (occurrence_id, new_last_event_id)."""
    if not isinstance(event, dict):
        return None, last_event_id
    eid = event.get("event_id")
    occ_id = event.get("occurrence_id")
    if not isinstance(eid, str) or not eid or eid == last_event_id:
        return None, last_event_id
    return (occ_id if isinstance(occ_id, str) and occ_id else None), eid


def _render_occurrence_detail_body(
    occ: calv.CalendarOccurrence,
    wb_state: WorkbenchState,
    *,
    key_prefix: str,
    locate_btn_key: str,
) -> None:
    schedule = wb_state.working_schedule
    maps = _schedule_maps(schedule)
    det = calv.inspect_calendar_occurrence(schedule, occ)
    if det["is_special_event"]:
        st.info(f"**{det['status_label']}** — {det['title']} ({det['occurrence_date'].isoformat()}, {det['time_slot']})\n\n{det['special_event_note']}")
        return
    is_admin = st.session_state.get("_effective_user_role", st.session_state.get("ui_user_role", "Administrator")) == "Administrator"
    ic1, ic2, ic3 = st.columns(3)
    ic1.markdown(f"**Course:** {det['course_id']} — {det['course_name']}{' [Lab]' if det['requires_lab'] else ''}\n\n**Class ID:** `{det['section_id']}`{' (Locked)' if det['is_pinned'] else ''}\n\n**Time:** {det['occurrence_date'].isoformat()} · {ux.format_time_range_12h(occ.start_hour, occ.end_hour)}")
    teacher_status_txt = f" ({'Active' if det['instructor_active'] else 'LAID OFF / Inactive'})" if is_admin else ""
    ic2.markdown(f"**Teacher:** {det['instructor_name']}{teacher_status_txt}\n\n**Room:** `{det['room_id']}` ({det['building']}, Floor {det['floor']}, {'Lab' if det['room_is_lab'] else 'Classroom'})\n\n**Status:** {det['status_label']}")
    if is_admin:
        ic3.markdown(f"**Students Enrolled:** {det['enrolled_count']} of {det['capacity']} seats (Irregular: {det['irregular_student_count']}, Dropped: {det['dropped_student_count']})")
    else:
        ic3.markdown(f"**Class Seating:** {det['enrolled_count']} of {det['capacity']} seats")
    if det["special_event_note"]:
        ic3.warning(f"Holiday / Special Event: {det['special_event_note']}")
    if det["conflicts"]:
        if is_admin:
            ic3.error(f"Urgent Conflicts ({len(det['conflicts'])}): {'; '.join(c['details'] for c in det['conflicts'])}")
        else:
            ic3.warning(f"Schedule Notice: {len(det['conflicts'])} scheduling conflict(s) under administrative review.")
    else:
        ic3.success("No urgent conflicts on this class.")
    target = calv.build_floorplan_link_target(occ)
    if target is not None:
        if st.button("Locate on Campus Map", key=locate_btn_key, type="primary"):
            _on_locate_floorplan(target)
            _request_nav("Campus Map", "View Live Schedule")
            st.rerun()
    sec_obj = maps.sections.get(det["section_id"])
    if sec_obj is not None and is_admin:
        with st.expander(f"Quick Edit Class — {sec_obj.course_id} ({sec_obj.section_id})", expanded=False):
            _render_section_edit_form(wb_state, maps, sec_obj, form_key=f"{key_prefix}_quick_modify_form_{sec_obj.section_id}", submit_label="Save Quick Edit", include_duration=False, note_prefix="Quick-edited")
        _render_quick_replacement_finder(wb_state, sec_obj.section_id, key_prefix=key_prefix)


@st.dialog("Class Schedule Details", width="large")
def _show_class_popup(occ: calv.CalendarOccurrence, wb_state: WorkbenchState) -> None:
    _render_occurrence_detail_body(occ, wb_state, key_prefix="cal_dlg", locate_btn_key="cal_dlg_locate_btn")


@st.dialog("Day Schedule", width="large")
def _show_day_schedule_popup(
    chosen_date: date,
    day_occs: list[calv.CalendarOccurrence],
    wb_state: WorkbenchState,
    cal_state: calv.CalendarFilterState,
) -> None:
    st.markdown(f"### {chosen_date.strftime('%A, %B %d, %Y')}")
    if not day_occs:
        st.info("No classes or special events scheduled on this day with the current filters.")
        return
    st.markdown(
        calv.build_schedule_grid_html(
            day_occs,
            view_mode="Daily",
            selected_date=chosen_date,
            now=datetime.now(),
            dark_mode=bool(st.session_state.get("ui_dark_mode", False)),
            light_tint=ux.DEFAULT_LIGHT_TINT,
        ),
        unsafe_allow_html=True,
    )
    ordered_day = sorted(day_occs, key=lambda o: (o.section_id is None, o.start_hour, o.end_hour, o.occurrence_id))
    day_map = {o.occurrence_id: o for o in ordered_day}
    sel_day_occ = day_map[st.selectbox(
        "Inspect or Edit a Class on This Day",
        options=list(day_map),
        key=f"cal_day_dlg_pick_{chosen_date.isoformat()}",
        format_func=lambda oid: f"{ux.format_time_range_12h(day_map[oid].start_hour, day_map[oid].end_hour)} | {day_map[oid].title}{f' in Room {day_map[oid].room_id}' if day_map[oid].room_id else ''}",
    )]
    _render_occurrence_detail_body(
        sel_day_occ,
        wb_state,
        key_prefix=f"cal_daydlg_{chosen_date.isoformat()}",
        locate_btn_key=f"cal_daydlg_locate_{chosen_date.isoformat()}",
    )
    if st.button("Switch Calendar to Full Daily View", key=f"cal_daydlg_open_daily_{chosen_date.isoformat()}"):
        st.session_state["calendar_filter_state"] = calv.CalendarFilterState(
            view_mode="Daily", selected_date=chosen_date,
            instructor_ids=list(cal_state.instructor_ids), student_ids=list(cal_state.student_ids),
            section_ids=list(cal_state.section_ids), course_ids=list(cal_state.course_ids),
            room_ids=list(cal_state.room_ids), buildings=list(cal_state.buildings),
        )
        st.rerun()


def _render_calendar_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    cal_state, special_events = _ensure_calendar_state()
    _flash_banner("cal_flash")
    maps = _schedule_maps(schedule)

    is_admin = st.session_state.get("_effective_user_role", st.session_state.get("ui_user_role", "Administrator")) == "Administrator"
    filter_specs = [
        ("Teacher", maps.real_inst_ids, maps.fmt_inst if is_admin else (lambda iid: f"{maps.instructors[iid].name} ({maps.instructors[iid].department})" if iid in maps.instructors else iid), "cal_filter_instructors", "instructor_ids"),
        *(
            [("Student", maps.student_ids, maps.fmt_student, "cal_filter_students", "student_ids")]
            if is_admin
            else []
        ),
        ("Class", maps.section_ids, maps.fmt_section, "cal_filter_sections", "section_ids"),
        ("Course", maps.course_ids, lambda cid: f"{cid} — {maps.courses[cid].name}", "cal_filter_courses", "course_ids"),
        ("Room", maps.room_ids, maps.fmt_room, "cal_filter_rooms", "room_ids"),
        ("Building", maps.buildings, lambda b: str(b) if str(b).lower().startswith("bldg") else f"Building {b}", "cal_filter_buildings", "buildings"),
    ]
    sanitized: dict[str, list[str]] = {"student_ids": []}
    changed = (not is_admin) and bool(cal_state.student_ids)
    for _, opts, _, wkey, attr in filter_specs:
        valid = set(opts)
        cleaned = [v for v in (list(st.session_state[wkey]) if wkey in st.session_state else list(getattr(cal_state, attr))) if v in valid]
        if wkey not in st.session_state or st.session_state[wkey] != cleaned:
            st.session_state[wkey] = cleaned
        changed = changed or (list(getattr(cal_state, attr)) != cleaned)
        sanitized[attr] = cleaned
    if changed:
        cal_state = calv.CalendarFilterState(view_mode=cal_state.view_mode, selected_date=cal_state.selected_date, **sanitized)
        st.session_state["calendar_filter_state"] = cal_state
    if st.session_state.get("cal_view_mode") != cal_state.view_mode:
        st.session_state["cal_view_mode"] = cal_state.view_mode

    # Single unified calendar toolbar (keeps the schedule grid directly above the fold)
    nl, nm, np, ne = st.columns([1.85, 1.85, 2.0, 1.3], vertical_alignment="center")
    nl.radio("Calendar View", options=list(calv.CALENDAR_VIEW_MODES), horizontal=True, key="cal_view_mode", on_change=_on_cal_view_mode_change, label_visibility="collapsed")
    with nm:
        for col, (lbl, k, d) in zip(st.columns(3), [("Prev", "cal_nav_prev", "prev"), ("Today", "cal_nav_today", "today"), ("Next", "cal_nav_next", "next")]):
            col.button(lbl, key=k, on_click=_on_cal_navigate, args=(d,), width="stretch")

    cal_state = st.session_state["calendar_filter_state"]
    start_date, end_date = calv.get_view_date_range(cal_state.view_mode, cal_state.selected_date)
    period = (
        cal_state.selected_date.strftime("%a, %b %d, %Y")
        if cal_state.view_mode == "Daily"
        else (f"{start_date.strftime('%b %d')} – {end_date.strftime('%b %d, %Y')}" if cal_state.view_mode == "Weekly" else cal_state.selected_date.strftime("%B %Y"))
    )
    np.markdown(f"<div style='font-size:15px;font-weight:700;text-align:center;'>{html.escape(period)}</div>", unsafe_allow_html=True)
    i_i = cal_state.instructor_ids[0] if len(cal_state.instructor_ids) == 1 else None
    i_r = cal_state.room_ids[0] if len(cal_state.room_ids) == 1 else None
    i_s = cal_state.student_ids[0] if (is_admin and len(cal_state.student_ids) == 1) else None
    raw_slug = "_".join(p for p in (f"teacher_{i_i}" if i_i else "", f"room_{i_r}" if i_r else "", f"student_{i_s}" if i_s else "") if p) or "campus"
    slug = cfg.safe_filename_slug(raw_slug, fallback="campus")
    ne.download_button("Export .ics", data=iox.export_schedule_to_ics(schedule, instructor_id=i_i, room_id=i_r, student_id=i_s), file_name=f"semester_{schedule.semester_id}_{slug}.ics", mime="text/calendar", key="cal_download_ics_btn", width="stretch")

    active_filter_cnt = sum(len(getattr(cal_state, attr)) for _, _, _, _, attr in filter_specs)
    flt_label = (
        f"Filter Schedule ({active_filter_cnt} active)"
        if active_filter_cnt
        else ("Filter Schedule (Teacher, Student, Class, Course, Room, Building)" if is_admin else "Filter Schedule (Teacher, Class, Course, Room, Building)")
    )
    with st.expander(flt_label, expanded=bool(active_filter_cnt)):
        r1_cols = st.columns(3)
        for col, (lbl, opts, fmt, wkey, _) in zip(r1_cols, filter_specs[:3]):
            col.multiselect(lbl, options=opts, format_func=fmt, key=wkey, on_change=_sync_calendar_filters_from_widgets)
        rem_specs = filter_specs[3:]
        if rem_specs:
            r2_cols = st.columns(len(rem_specs))
            for col, (lbl, opts, fmt, wkey, _) in zip(r2_cols, rem_specs):
                col.multiselect(lbl, options=opts, format_func=fmt, key=wkey, on_change=_sync_calendar_filters_from_widgets)
        _, clr_col = st.columns([4.5, 1.1])
        clr_col.button("Clear Filters", key="cal_clear_filters", on_click=_on_cal_clear_filters, width="stretch")

    cal_state = st.session_state["calendar_filter_state"]
    occurrences = calv.build_calendar_occurrences(schedule, start_date=start_date, end_date=end_date, filters=cal_state, special_events=special_events)
    preset_opts = ["All Classes", "Conflicts Only", "Needs Teacher", "Labs Only"]
    _ensure_option("cal_quick_preset", preset_opts)
    cal_preset = st.radio("Quick Focus", options=preset_opts, horizontal=True, key="cal_quick_preset", label_visibility="collapsed")
    if cal_preset == "Conflicts Only":
        occurrences = [o for o in occurrences if o.status == "conflict"]
    elif cal_preset == "Needs Teacher":
        occurrences = [o for o in occurrences if o.status == "unstaffed"]
    elif cal_preset == "Labs Only":
        lab_cids = {c.course_id for c in schedule.courses if c.requires_lab}
        occurrences = [o for o in occurrences if o.course_id in lab_cids]
    summary = calv.summarize_calendar_period(occurrences, start_date=start_date, end_date=end_date)
    st.markdown(
        ux.render_kpi_strip_html([
            ("Classes", summary["total_classes"], "#0B6E6E"),
            ("Conflicts", summary["conflict_classes"], "#C24124"),
            ("Needs Teacher", summary["unstaffed_classes"], "#9A6300"),
            ("Cancelled", summary["cancelled_classes"], "#626763"),
            ("Scheduled Hrs", summary["scheduled_hours"], "#1E7A56"),
            ("Open Hrs", summary["available_hours"], "#235669"),
        ]),
        unsafe_allow_html=True,
    )

    ordered = sorted(occurrences, key=lambda o: (o.section_id is None, o.occurrence_date, o.start_hour, o.occurrence_id))
    occ_map: dict[str, calv.CalendarOccurrence] = {o.occurrence_id: o for o in ordered}
    if occ_map:
        _ensure_option("cal_selected_occ_id", list(occ_map))

    popup_occ: calv.CalendarOccurrence | None = None
    popup_day: date | None = None
    grid_evt = calv.render_schedule_grid(
        occurrences,
        view_mode=cal_state.view_mode,
        selected_date=cal_state.selected_date,
        now=datetime.now(),
        dark_mode=bool(st.session_state.get("ui_dark_mode", False)),
        light_tint=ux.DEFAULT_LIGHT_TINT,
        selected_occurrence_id=st.session_state.get("cal_selected_occ_id"),
        key=f"cal_grid_{cal_state.view_mode}",
    )
    if isinstance(grid_evt, dict) and grid_evt.get("action") == "select_day":
        day_eid = grid_evt.get("event_id")
        jump_str = grid_evt.get("date")
        if isinstance(day_eid, str) and day_eid and day_eid != st.session_state.get("cal_last_grid_event_id") and isinstance(jump_str, str):
            st.session_state["cal_last_grid_event_id"] = day_eid
            try:
                popup_day = date.fromisoformat(jump_str)
            except ValueError:
                pass
    else:
        clicked_id, new_last_gid = process_schedule_grid_event(grid_evt, st.session_state.get("cal_last_grid_event_id"))
        if new_last_gid != st.session_state.get("cal_last_grid_event_id"):
            st.session_state["cal_last_grid_event_id"] = new_last_gid
        if clicked_id and clicked_id in occ_map:
            st.session_state["cal_selected_occ_id"] = clicked_id
            popup_occ = occ_map[clicked_id]

    if not occurrences:
        st.info("No visible classes or special events in this period with the active filters.")
    else:
        with st.expander("Or Select a Class from a List", expanded=False):
            lc1, lc2 = st.columns([4, 1], vertical_alignment="bottom")
            sel_occ = occ_map[lc1.selectbox(
                "Choose a Class or Event to Inspect", options=list(occ_map), key="cal_selected_occ_id",
                format_func=lambda oid: f"{occ_map[oid].occurrence_date.isoformat()} ({occ_map[oid].day}) {ux.format_time_range_12h(occ_map[oid].start_hour, occ_map[oid].end_hour)} | {occ_map[oid].title}{f' in Room {occ_map[oid].room_id}' if occ_map[oid].room_id else ''}",
            )]
            if lc2.button("Open Class Popup", key="cal_open_popup_btn", width="stretch"):
                popup_occ = sel_occ
            _render_occurrence_detail_body(sel_occ, wb_state, key_prefix="cal", locate_btn_key="cal_locate_floorplan_btn")

    with st.expander("Daily Summary Table", expanded=False):
        st.markdown(ux.render_html_table(summary["daily_breakdown"]), unsafe_allow_html=True)

    if popup_day is not None:
        day_list = [o for o in occurrences if o.occurrence_date == popup_day]
        _show_day_schedule_popup(popup_day, day_list, wb_state, cal_state)
    elif popup_occ is not None:
        _show_class_popup(popup_occ, wb_state)

    located = st.session_state.get("floorplan_focus_target")
    if located is not None:
        st.markdown(f"##### Located Room Preview — Room `{located['room_id']}` ({located['building']}, Floor {located['floor']}, {located['day']} {ux.format_hour_12h(int(located['hour']))})")
        pc1, pc2 = st.columns([5, 1])
        pc1.caption("Open **Campus Map → View Live Schedule** to see this room's full daily schedule and find open rooms nearby.")
        pc2.button("Clear Preview", key="cal_clear_located_preview", on_click=_on_clear_floorplan_focus, width="stretch")
        if located["room_id"] in maps.rooms:
            compact = fp.build_floor_plan_figure(schedule, building=located["building"], floor=int(located["floor"]), day=located["day"], hour=int(located["hour"]), selected_room_id=located["room_id"])
            compact.update_layout(height=380)
            _chart(compact, key="cal_located_floorplan_preview")

    with st.expander("Holidays, Exams & Cancelled Days", expanded=False):
        ep = _REPO_ROOT / calv.DEFAULT_CALENDAR_EVENTS_PATH
        if special_events:
            ev_df = pd.DataFrame([
                {"ID": ev.event_id, "Type": ev.event_type.title(), "Title": ev.title, "Date": ev.event_date.isoformat(),
                 "Time": "All Day" if ev.start_hour is None else ux.format_time_range_12h(int(ev.start_hour), int(ev.end_hour or ev.start_hour + 1)),
                 "Notes": ev.notes or "-"}
                for ev in special_events
            ])
            st.markdown(ux.render_html_table(ev_df), unsafe_allow_html=True)
        else:
            st.info("No holidays, exams, or cancelled days configured yet.")
        if st.session_state.get("ui_user_role", "Administrator") != "Administrator":
            st.caption("Read-only view. Switch to Administrator to add or edit school-wide holidays and exams.")
            return
        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown("##### Add Holiday, Exam, or Cancelled Day")
            with st.form("cal_add_special_event_form"):
                ev_t = st.selectbox("Event Type", options=list(calv.SPECIAL_EVENT_TYPES))
                ev_title, ev_dt = st.text_input("Event Title", value=""), st.date_input("Event Date", value=cal_state.selected_date)
                ev_all = st.checkbox("All-day event", value=(ev_t == "holiday"))
                h1, h2 = st.columns(2)
                ev_s = int(h1.selectbox("Start Time", options=list(HOURS), format_func=ux.format_hour_12h))
                ev_e = int(h2.selectbox("End Time", options=list(range(HOURS[0] + 1, HOURS[-1] + 2)), index=min(2, len(HOURS) - 1), format_func=ux.format_hour_12h))
                ev_secs = st.multiselect("Affected Classes (leave empty for whole school)", options=maps.section_ids, format_func=maps.fmt_section)
                ev_notes = st.text_input("Notes (optional)", value="")
                if st.form_submit_button("Add Event", type="primary"):
                    try:
                        ex = {ev.event_id for ev in special_events}
                        idx = len(ex) + 1
                        while f"EVT-{ev_t.upper()}-{idx}" in ex:
                            idx += 1
                        new_ev = calv.SpecialDateEvent(
                            event_id=f"EVT-{ev_t.upper()}-{idx}", event_type=ev_t, title=ev_title, event_date=ev_dt,
                            start_hour=None if ev_all else ev_s, end_hour=None if ev_all else ev_e, section_ids=list(ev_secs), notes=ev_notes,
                        )
                        st.session_state["calendar_special_events"] = [*special_events, new_ev]
                        _flash_and_rerun("cal_flash", "success", f"Added {ev_t} event '{new_ev.title}' on {new_ev.event_date.isoformat()}.")
                    except ValueError as exc:
                        st.error(str(exc))
        with ec2:
            st.markdown("##### Remove, Save, or Reset Events")
            if special_events:
                ev_map = {ev.event_id: ev for ev in special_events}
                del_id = st.selectbox("Choose Event to Remove", options=list(ev_map), key="cal_delete_event_id", format_func=lambda eid: f"{ev_map[eid].event_date.isoformat()} | {ev_map[eid].event_type.title()}: {ev_map[eid].title}")
                if st.button("Remove Selected Event", key="cal_delete_event_btn", width="stretch"):
                    st.session_state["calendar_special_events"] = [ev for ev in special_events if ev.event_id != del_id]
                    _flash_and_rerun("cal_flash", "warning", f"Removed event {del_id}.")
            st.divider()
            s1, s2, s3 = st.columns(3)
            if s1.button("Save Events", key="cal_save_events_btn", width="stretch"):
                _flash_and_rerun("cal_flash", "success", f"Saved {len(special_events)} event(s) safely to {calv.save_special_events(special_events, ep)}.")
            if s2.button("Load Saved", key="cal_load_events_btn", disabled=not ep.exists(), width="stretch"):
                loaded = calv.load_special_events(ep)
                st.session_state["calendar_special_events"] = loaded
                _flash_and_rerun("cal_flash", "info", f"Loaded {len(loaded)} saved event(s).")
            if s3.button("Reset Defaults", key="cal_reset_events_btn", width="stretch"):
                st.session_state["calendar_special_events"] = calv.default_special_events(date.today())
                _flash_and_rerun("cal_flash", "info", "Reset holidays and events to school defaults.")

# --- Task 23: Teacher Availability ---


@st.dialog("Request Office Hours Meeting", width="medium")
def _show_meeting_request_dialog(
    wb_state: WorkbenchState,
    teacher_id: str,
    teacher_name: str,
    event_date: date,
    start_min: int,
    end_min: int,
    role: str,
    default_requester: str,
) -> None:
    st.markdown(f"**Teacher:** {teacher_name}")
    st.caption(f"{event_date.strftime('%A, %B %d, %Y')} · {tav.format_minutes_12h(start_min)} - {tav.format_minutes_12h(end_min)}")
    with st.form(f"ta_mreq_form_{teacher_id}_{event_date.isoformat()}_{start_min}"):
        req_name = st.text_input("Your Name", value=default_requester)
        d1, d2 = st.columns(2)
        req_s = int(d1.slider("Start Time", min_value=start_min, max_value=max(start_min, end_min - 15), value=start_min, step=15, format="%d"))
        req_e = int(d2.slider("End Time", min_value=min(end_min, req_s + 15), max_value=end_min, value=min(end_min, req_s + 30), step=15, format="%d"))
        st.caption(f"Selected slot: {tav.format_minutes_12h(req_s)} - {tav.format_minutes_12h(req_e)}")
        topic = st.text_input("Meeting Topic", value="Course Advising / Questions")
        if st.form_submit_button("Send Meeting Request", type="primary"):
            try:
                _, special_events = _ensure_calendar_state()
                store = _ensure_teacher_ops(wb_state.working_schedule)
                new_store, created = tav.submit_meeting_request(
                    wb_state.working_schedule, store, instructor_id=teacher_id,
                    requester_name=req_name or default_requester, requester_role=role,
                    event_date=event_date, start_min=req_s, end_min=req_e, topic=topic,
                    special_events=special_events,
                )
                st.session_state["teacher_ops_store"] = new_store
                my_ids = list(st.session_state.get("my_meeting_request_ids", []))
                my_ids.append(created.request_id)
                st.session_state["my_meeting_request_ids"] = my_ids
                _flash_and_rerun("ta_flash", "success", f"Sent meeting request {created.request_id} to {teacher_name} (Pending approval).")
            except ValueError as exc:
                st.error(str(exc))


def _render_teacher_availability_view(wb_state: WorkbenchState, role: str, viewer_inst_id: str | None) -> None:
    schedule = wb_state.working_schedule
    store = _ensure_teacher_ops(schedule)
    _, special_events = _ensure_calendar_state()
    maps = _schedule_maps(schedule)
    dark_mode = bool(st.session_state.get("ui_dark_mode", False))
    light_tint = ux.DEFAULT_LIGHT_TINT

    _flash_banner("ta_flash")
    st.session_state.setdefault("ta_check_date", _default_weekday_date())
    st.session_state.setdefault("ta_check_min", 9 * 60)

    # Compact filter + date/time toolbar
    f1, f2, f3, f4 = st.columns([2.0, 1.3, 1.6, 1.5])
    q_txt = f1.text_input("Search Teacher", value="", placeholder="Name, department, or subject...", key="ta_search")
    depts = ["All"] + sorted({i.department for i in schedule.instructors})
    sel_dept = f2.selectbox("Department", options=depts, key="ta_filter_dept")
    sel_subj = f3.selectbox("Subject", options=["All"] + maps.course_ids, format_func=lambda c: "All Subjects" if c == "All" else f"{c} — {maps.courses[c].name}", key="ta_filter_subj")
    sel_stat = f4.selectbox("Status", options=["All", *tav.TEACHER_STATUSES], format_func=lambda s: "All Statuses" if s == "All" else tav.TEACHER_STATUS_STYLES[s]["label"], key="ta_filter_status")

    dt1, dt2 = st.columns([1.4, 3.6], vertical_alignment="bottom")
    check_date: date = dt1.date_input("Check Date", key="ta_check_date")
    check_min: int = int(dt2.select_slider(
        "Check Time (5-min steps)",
        options=list(range(HOURS[0] * 60, (HOURS[-1] + 1) * 60, 5)),
        format_func=tav.format_minutes_12h,
        key="ta_check_min",
    ))

    records = tav.list_teacher_availability(
        schedule, store, check_date, check_min,
        role=role, viewer_instructor_id=viewer_inst_id,
        department=sel_dept, subject=sel_subj, status_filter=sel_stat, search_query=q_txt,
        special_events=special_events,
    )
    counts = {k: sum(1 for r in records if r["status"] == k) for k in tav.TEACHER_STATUSES}
    st.markdown(
        ux.render_kpi_strip_html([
            ("Teachers", len(records), "#181A19"),
            ("Office Hours", counts["available"], "#1E7A56"),
            ("In Class", counts["in_class"], "#0B6E6E"),
            ("Private Meeting", counts["private_meeting"], "#9A6300"),
            ("Off Campus", counts["off_campus"], "#626763"),
        ]),
        unsafe_allow_html=True,
    )

    all_inst_ids = maps.real_inst_ids
    _ensure_option("ta_selected_teacher", all_inst_ids)
    cur_sel_tid = st.session_state.get("ta_selected_teacher")

    # Master-Detail Split Workspace (Directory on Left, Live Weekly Schedule immediately visible on Right!)
    dir_col, detail_col = st.columns([1.35, 2.55], gap="large")
    with dir_col:
        st.markdown(f"#### Faculty Directory ({len(records)})")
        if not records:
            st.info("No teachers match the active filters.")
        else:
            with st.container(height=580):
                for r in records:
                    st_s = tav.TEACHER_STATUS_STYLES[r["status"]]
                    pill_bg = st_s["dark_fill"] if dark_mode else st_s["fill"]
                    pill_fg = st_s["dark_text"] if dark_mode else st_s["color"]
                    pill_bd = st_s["dark_border"] if dark_mode else st_s["border"]
                    is_sel = r["instructor_id"] == cur_sel_tid
                    ring = f"box-shadow:0 0 0 2px {'#34B8AE' if dark_mode else '#0B6E6E'};" if is_sel else ""
                    room_tag = f" · Room {html.escape(r['room_id'])}" if r["room_id"] else ""
                    st.markdown(
                        f"<div style='padding:8px 11px;border-radius:10px;border:1px solid {pill_bd};background:{pill_bg};margin-bottom:4px;{ring}'>"
                        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:6px;'>"
                        f"<span style='font-weight:700;color:{pill_fg};font-size:13.5px;'>{st_s['badge']} {html.escape(r['name'])}</span>"
                        f"<span style='font-size:11.5px;font-weight:600;opacity:0.85;color:{pill_fg};'>{html.escape(r['department'])}</span></div>"
                        f"<div style='font-size:12.5px;font-weight:500;color:{pill_fg};opacity:0.92;margin-top:2px;'>{html.escape(r['summary'])}{room_tag}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if r["room_id"]:
                        b1, b2 = st.columns([1.2, 1.0])
                        if b1.button("Selected" if is_sel else "View Schedule", key=f"ta_pick_{r['instructor_id']}", disabled=is_sel, width="stretch"):
                            st.session_state["ta_selected_teacher"] = r["instructor_id"]
                            st.rerun()
                        if b2.button(f"Map {r['room_id']}", key=f"ta_map_{r['instructor_id']}", width="stretch"):
                            _on_locate_floorplan({
                                "room_id": r["room_id"], "building": r["building"], "floor": int(r["floor"] or 1),
                                "day": calv.DAY_NAME_BY_WEEKDAY[check_date.weekday()] if check_date.weekday() < 5 else "Mon",
                                "hour": check_min // 60, "time_min": check_min, "event_date": check_date.isoformat(),
                            })
                            _request_nav("Campus Map", "View Live Schedule")
                            st.rerun()
                    else:
                        if st.button("Selected" if is_sel else "View Schedule", key=f"ta_pick_{r['instructor_id']}", disabled=is_sel, width="stretch"):
                            st.session_state["ta_selected_teacher"] = r["instructor_id"]
                            st.rerun()

    with detail_col:
        if all_inst_ids:
            hc1, hc2 = st.columns([2.6, 1.4], vertical_alignment="bottom")
            sel_tid = hc1.selectbox(
                "Viewing Teacher Schedule",
                options=all_inst_ids,
                format_func=lambda tid: f"{maps.instructors[tid].name} ({maps.instructors[tid].department})",
                key="ta_selected_teacher",
            )
            sel_inst = maps.instructors[sel_tid]
            sel_rec = tav.evaluate_teacher_status(
                schedule, store, sel_tid, check_date, check_min,
                role=role, viewer_instructor_id=viewer_inst_id, special_events=special_events,
            )
            if sel_rec["room_id"]:
                if hc2.button(f"Locate Room {sel_rec['room_id']}", key="ta_sel_jump_map_btn", type="primary", width="stretch"):
                    _on_locate_floorplan({
                        "room_id": sel_rec["room_id"], "building": sel_rec["building"], "floor": int(sel_rec["floor"] or 1),
                        "day": calv.DAY_NAME_BY_WEEKDAY[check_date.weekday()] if check_date.weekday() < 5 else "Mon",
                        "hour": check_min // 60, "time_min": check_min, "event_date": check_date.isoformat(),
                    })
                    _request_nav("Campus Map", "View Live Schedule")
                    st.rerun()

            st_s = tav.TEACHER_STATUS_STYLES[sel_rec["status"]]
            s_bg = st_s["dark_fill"] if dark_mode else st_s["fill"]
            s_fg = st_s["dark_text"] if dark_mode else st_s["color"]
            s_bd = st_s["dark_border"] if dark_mode else st_s["border"]
            st.markdown(
                f"<div style='padding:10px 14px;border-radius:11px;border:1px solid {s_bd};background:{s_bg};margin:4px 0 8px;'>"
                f"<div style='font-size:14.5px;font-weight:800;color:{s_fg};'>{st_s['badge']} {html.escape(sel_inst.name)} · {html.escape(sel_rec['status_label'])}</div>"
                f"<div style='font-size:13.5px;font-weight:500;color:{s_fg};margin-top:2px;'>{html.escape(sel_rec['detail'])} ({check_date.strftime('%a %b %d')} at {tav.format_minutes_12h(check_min)})</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            grid_html, slot_meta = tav.build_teacher_weekly_schedule_html(
                schedule, store, sel_tid, selected_date=check_date,
                role=role, viewer_instructor_id=viewer_inst_id,
                dark_mode=dark_mode, light_tint=light_tint, special_events=special_events,
            )
            evt = calv.render_custom_schedule_grid(grid_html, key=f"ta_weekly_grid_{sel_tid}_{check_date.isoformat()}")
            clicked_slot, new_last = process_schedule_grid_event(evt, st.session_state.get("ta_last_grid_event_id"))
            if new_last != st.session_state.get("ta_last_grid_event_id"):
                st.session_state["ta_last_grid_event_id"] = new_last

            open_oh_meta: dict[str, Any] | None = None
            if clicked_slot and clicked_slot in slot_meta:
                meta = slot_meta[clicked_slot]
                if meta["kind"] == "office_hours":
                    open_oh_meta = meta
                elif meta["kind"] == "class" and meta.get("room_id"):
                    rm = maps.rooms.get(meta["room_id"])
                    if rm:
                        _on_locate_floorplan({
                            "room_id": rm.room_id, "building": rm.building, "floor": int(rm.floor),
                            "day": calv.DAY_NAME_BY_WEEKDAY[date.fromisoformat(meta["event_date"]).weekday()],
                            "hour": int(meta["start_min"]) // 60, "time_min": int(meta["start_min"]),
                            "event_date": meta["event_date"],
                        })
                        _request_nav("Campus Map", "View Live Schedule")
                        st.rerun()

            oh_slots = [m for m in slot_meta.values() if m["kind"] == "office_hours"]
            if oh_slots:
                oc1, oc2 = st.columns([3.0, 1.3], vertical_alignment="bottom")
                pick_idx = oc1.selectbox(
                    "Book an Open Office-Hour Slot",
                    options=list(range(len(oh_slots))),
                    format_func=lambda i: f"{oh_slots[i]['event_date']} · {tav.format_minutes_12h(oh_slots[i]['start_min'])} - {tav.format_minutes_12h(oh_slots[i]['end_min'])} ({oh_slots[i]['location']})",
                    key=f"ta_oh_pick_{sel_tid}",
                )
                if oc2.button("Request Meeting", key="ta_open_mreq_btn", type="primary", width="stretch"):
                    open_oh_meta = oh_slots[pick_idx]

            if open_oh_meta is not None:
                def_req = maps.instructors[viewer_inst_id].name if (role == "Teacher" and viewer_inst_id in maps.instructors) else ("Administrator" if role == "Administrator" else "Student")
                _show_meeting_request_dialog(
                    wb_state, sel_tid, sel_inst.name, date.fromisoformat(open_oh_meta["event_date"]),
                    int(open_oh_meta["start_min"]), int(open_oh_meta["end_min"]), role, def_req,
                )

            # Manual Status Override & Private Meeting tools cleanly placed under the active teacher panel
            override_target_id = viewer_inst_id if role == "Teacher" else sel_tid
            if role in ("Teacher", "Administrator") and override_target_id in maps.instructors:
                tgt_inst = maps.instructors[override_target_id]
                cur_ov = store.manual_overrides.get(override_target_id)
                with st.expander(
                    f"Manual Availability Status — {tgt_inst.name}" + (f" ({tav.TEACHER_STATUS_STYLES[cur_ov.status]['short']})" if cur_ov else " (Automatic)"),
                    expanded=(role == "Teacher"),
                ):
                    mc1, mc2, mc3 = st.columns([2.0, 1.8, 1.2], vertical_alignment="bottom")
                    mode_opts = ["auto", *tav.TEACHER_STATUSES]
                    cur_mode = cur_ov.status if cur_ov else "auto"
                    new_mode = mc1.selectbox(
                        "Status Override",
                        options=mode_opts,
                        index=mode_opts.index(cur_mode),
                        format_func=lambda k: "Automatic (Follow Schedule)" if k == "auto" else tav.TEACHER_STATUS_STYLES[k]["label"],
                        key=f"ta_manual_status_sel_{override_target_id}",
                    )
                    ov_note = mc2.text_input("Optional Note", value=cur_ov.note if cur_ov else "", key=f"ta_manual_note_{override_target_id}")
                    if mc3.button("Apply", key=f"ta_apply_manual_btn_{override_target_id}", type="primary", width="stretch"):
                        if new_mode == "auto":
                            st.session_state["teacher_ops_store"] = tav.clear_manual_status(store, override_target_id)
                            _flash_and_rerun("ta_flash", "info", f"Restored automatic schedule status for {tgt_inst.name}.")
                        else:
                            st.session_state["teacher_ops_store"] = tav.set_manual_status(store, override_target_id, new_mode, note=ov_note)
                            _flash_and_rerun("ta_flash", "success", f"Updated {tgt_inst.name}'s status to {tav.TEACHER_STATUS_STYLES[new_mode]['label']}.")

            if role == "Administrator" or (role == "Teacher" and viewer_inst_id == sel_tid):
                with st.expander("Schedule a Private Meeting Block", expanded=False):
                    with st.form(f"ta_add_priv_mtg_{sel_tid}"):
                        pm_title = st.text_input("Meeting Label (hidden from students)", value="Department Meeting")
                        pm_dt = st.date_input("Date", value=check_date)
                        p1, p2 = st.columns(2)
                        pm_s = int(p1.selectbox("Start", options=list(range(HOURS[0] * 60, HOURS[-1] * 60 + 1, 30)), index=2, format_func=tav.format_minutes_12h))
                        pm_e = int(p2.selectbox("End", options=list(range(HOURS[0] * 60 + 30, (HOURS[-1] + 1) * 60 + 1, 30)), index=3, format_func=tav.format_minutes_12h))
                        if st.form_submit_button("Add Private Meeting", type="primary"):
                            try:
                                new_store, created = tav.add_private_meeting(store, sel_tid, event_date=pm_dt, start_min=pm_s, end_min=pm_e, title=pm_title)
                                st.session_state["teacher_ops_store"] = new_store
                                _flash_and_rerun("ta_flash", "success", f"Added private meeting {created.meeting_id}; teacher status updated immediately.")
                            except ValueError as exc:
                                st.error(str(exc))

    # Meeting Request Queue + subtle local persistence actions
    st.divider()
    rq_hdr, rq_save, rq_load = st.columns([3.6, 1.1, 1.1], vertical_alignment="center")
    rq_hdr.markdown("#### Office-Hour Meeting Requests")
    if role in ("Administrator", "Teacher"):
        ops_path = _REPO_ROOT / tav.DEFAULT_TEACHER_OPS_PATH
        if rq_save.button("Save Changes", key="ta_save_ops_btn", width="stretch"):
            tav.save_teacher_ops(store, ops_path)
            _flash_and_rerun("ta_flash", "success", "Saved availability overrides and meeting requests.")
        if rq_load.button("Reload Saved", key="ta_load_ops_btn", disabled=not ops_path.exists(), width="stretch"):
            st.session_state["teacher_ops_store"] = _safe_load_sidecar(
                lambda: tav.load_teacher_ops(ops_path, schedule),
                lambda: store,
                "teacher availability settings",
            )
            _flash_and_rerun("ta_flash", "info", "Reloaded saved availability overrides and meeting requests.")

    my_req_ids = set(st.session_state.get("my_meeting_request_ids", []))
    visible_reqs = [
        req for req in store.meeting_requests
        if role == "Administrator"
        or (role == "Teacher" and req.instructor_id == viewer_inst_id)
        or (role == "Student" and req.request_id in my_req_ids)
    ]
    if not visible_reqs:
        st.caption("No meeting requests yet. Click any green Office Hours card to request an appointment.")
    else:
        for req in reversed(visible_reqs):
            t_name = maps.instructors[req.instructor_id].name if req.instructor_id in maps.instructors else req.instructor_id
            rng = f"{tav.format_minutes_12h(req.start_min)} - {tav.format_minutes_12h(req.end_min)}"
            can_decide = req.status == "pending" and (role == "Administrator" or (role == "Teacher" and req.instructor_id == viewer_inst_id))
            rc1, rc2, rc3 = st.columns([4.0, 1.0, 1.0], vertical_alignment="center")
            rc1.markdown(f"**{req.request_id}** `{req.status.upper()}` · **{req.requester_name}** with **{t_name}** on `{req.event_date}` ({rng}) — *{req.topic}*")
            if can_decide:
                if rc2.button("Approve", key=f"ta_approve_{req.request_id}", type="primary", width="stretch"):
                    try:
                        ns, _ = tav.decide_meeting_request(schedule, store, req.request_id, approve=True, special_events=special_events)
                        st.session_state["teacher_ops_store"] = ns
                        _flash_and_rerun("ta_flash", "success", f"Approved {req.request_id} and booked an Amber private meeting block.")
                    except ValueError as exc:
                        st.error(str(exc))
                if rc3.button("Decline", key=f"ta_decline_{req.request_id}", width="stretch"):
                    ns, _ = tav.decide_meeting_request(schedule, store, req.request_id, approve=False, special_events=special_events)
                    st.session_state["teacher_ops_store"] = ns
                    _flash_and_rerun("ta_flash", "info", f"Declined meeting request {req.request_id}.")


# --- Section 3: Campus Map (Task 24 Live SVG Map & Classroom Schedules + Edit Floor Layout) ---


@st.dialog("Request Classroom", width="medium")
def _show_classroom_request_dialog(
    wb_state: WorkbenchState,
    room_id: str,
    default_date: date,
    default_start_min: int,
    role: str,
    default_requester: str,
) -> None:
    st.markdown(f"**Classroom:** Room `{room_id}`")
    with st.form(f"cm_req_form_{room_id}"):
        req_name = st.text_input("Requester Name", value=default_requester)
        purpose = st.radio("Request Type", options=["class", "event"], format_func=lambda k: "Class / Make-up Session" if k == "class" else "Campus Event / Meeting", horizontal=True)
        title = st.text_input("Course Code or Event Title", value="Make-up Class" if purpose == "class" else "Department Workshop")
        req_dt = st.date_input("Date", value=default_date)
        t1, t2 = st.columns(2)
        slots = list(range(HOURS[0] * 60, (HOURS[-1] + 1) * 60 + 1, 30))
        def_s = min(slots[:-1], key=lambda v: abs(v - default_start_min))
        s_idx = slots[:-1].index(def_s)
        req_s = int(t1.selectbox("Start Time", options=slots[:-1], index=s_idx, format_func=tav.format_minutes_12h))
        end_opts = [v for v in slots if v > req_s]
        req_e = int(t2.selectbox("End Time", options=end_opts, index=min(1, len(end_opts) - 1), format_func=tav.format_minutes_12h))
        if st.form_submit_button("Submit Classroom Request", type="primary"):
            try:
                _, special_events = _ensure_calendar_state()
                c_store = _ensure_campus_ops(wb_state.working_schedule)
                new_cstore, created = cmap.submit_classroom_request(
                    wb_state.working_schedule, c_store, room_id=room_id,
                    requester_name=req_name or default_requester, requester_role=role,
                    event_date=req_dt, start_min=req_s, end_min=req_e,
                    purpose_kind=purpose, title=title, special_events=special_events,
                )
                st.session_state["campus_ops_store"] = new_cstore
                _flash_and_rerun("cm_flash", "success", f"Submitted classroom request {created.request_id} for Room {room_id} (Pending admin approval).")
            except ValueError as exc:
                st.error(str(exc))


def _render_floor_plan_view(
    wb_state: WorkbenchState, bldg_floors: dict[str, list[int]],
    sel_bldg: str, sel_floor: int, sel_day: str, sel_hour: int,
    *, sel_min: int | None = None, sel_date: date | None = None,
    role: str = "Administrator", viewer_inst_id: str | None = None,
) -> None:
    schedule = wb_state.working_schedule
    maps = _schedule_maps(schedule)
    buildings = list(bldg_floors)
    c_store = _ensure_campus_ops(schedule)
    _, special_events = _ensure_calendar_state()
    dark_mode = bool(st.session_state.get("ui_dark_mode", False))
    light_tint = ux.DEFAULT_LIGHT_TINT
    target_min = int(sel_min if sel_min is not None else sel_hour * 60)
    target_date = sel_date if sel_date is not None else _date_for_day_in_week(_default_weekday_date(), sel_day)

    _flash_banner("cm_flash")
    if st.session_state.get("cm_qr_banner"):
        qb1, qb2 = st.columns([5, 1.2])
        qb1.success(st.session_state["cm_qr_banner"])
        if qb2.button("Dismiss", key="cm_dismiss_qr_banner", width="stretch"):
            st.session_state.pop("cm_qr_banner", None)
            st.rerun()

    focus = st.session_state.get("floorplan_focus_target")
    if isinstance(focus, dict):
        fm, fb = st.columns([5, 1.5])
        fm.info(f"Focused Room: Room `{focus.get('room_id')}` ({focus.get('building')}, Floor {focus.get('floor')}) on {focus.get('day')} at {tav.format_minutes_12h(int(focus.get('time_min', int(focus.get('hour', HOURS[0])) * 60)))}.")
        fb.button("Clear Calendar Focus", key="fp_clear_calendar_focus", on_click=_on_clear_floorplan_focus, width="stretch")

    o1, o2 = st.columns(2)
    insp_all = o1.checkbox("Inspect rooms across all buildings", value=False, key="fp_inspect_all_campus")
    use_custom = o2.checkbox("Use my custom floor layout", value=False, key="fp_use_custom_overlay")

    # Resolve multi-floor SVG layout (GF, 1st Floor, 2nd Floor)
    fp_state = _ensure_floorplan_editor_state(schedule)
    seeded_plan = fpe.build_campus_multifloor_plan(schedule)
    active_plan = fp_state.plan if use_custom else seeded_plan
    cb = next((b for b in active_plan.buildings if b.building_id == sel_bldg), None)
    cf = next((fl for fl in cb.floors if int(fl.floor_number) == sel_floor), None) if cb else None
    if cf is None and use_custom:
        st.caption(f"Your custom floor plan does not include {sel_bldg} {fpe.format_floor_label(sel_floor)}; showing the standard architectural floor plan.")
        cb = next((b for b in seeded_plan.buildings if b.building_id == sel_bldg), None)
        cf = next((fl for fl in cb.floors if int(fl.floor_number) == sel_floor), None) if cb else None

    # Multi-floor Building Pulse Strip (GF / 1st Floor / 2nd Floor live overview)
    floor_summaries = cmap.summarize_building_floors(
        schedule, c_store, sel_bldg, target_date, target_min,
        plan=active_plan, special_events=special_events,
    )
    if floor_summaries:
        stack_cards: list[str] = []
        for fs in floor_summaries:
            act_cls = " active" if fs["floor"] == sel_floor else ""
            badge_tone = "navy" if fs["floor"] == sel_floor else ("blue" if fs["in_class"] > 0 else "green")
            badge_txt = f"{fs['in_class']} in class" if fs["classroom_count"] > 0 else f"{fs['facility_count']} spaces"
            meta_txt = (
                f"{fs['classroom_count']} classrooms · {fs['empty']} empty · {fs['in_class']} active"
                if fs["classroom_count"] > 0
                else f"Concourse · {fs['facility_count']} open campus facilities"
            )
            occ_pct = (100.0 * fs["in_class"] / fs["classroom_count"]) if fs["classroom_count"] > 0 else 0.0
            bar_html = f"<div class='ux-floor-bar'><div class='ux-floor-bar-fill' style='width:{max(4.0, occ_pct):.0f}%;'></div></div>" if fs["classroom_count"] > 0 else "<div class='ux-floor-bar'><div class='ux-floor-bar-fill' style='width:100%;background:#1E7A56;opacity:0.45;'></div></div>"
            stack_cards.append(
                f"<div class='ux-floor-card{act_cls}'>"
                f"<div class='ux-floor-head'><span class='ux-floor-name'>{html.escape(fs['label'])}</span>"
                f"{ux.render_badge_html(badge_txt, badge_tone)}</div>"
                f"<div class='ux-floor-meta'>{html.escape(meta_txt)}</div>{bar_html}</div>"
            )
        st.markdown(f"<div class='ux-floor-stack'>{''.join(stack_cards)}</div>", unsafe_allow_html=True)

    # Floor live statuses (Sage Empty / Petrol In-Class / Ochre Ending Soon / Stone Locked)
    floor_rooms = sorted(
        [r for r in schedule.rooms if r.building == sel_bldg and int(r.floor) == sel_floor],
        key=lambda r: r.room_id,
    )
    floor_rids = [r.room_id for r in floor_rooms]
    live_by_room = {
        r.room_id: cmap.evaluate_room_live_status(schedule, c_store, r.room_id, target_date, target_min, special_events=special_events)
        for r in floor_rooms
    }
    counts = {k: sum(1 for info in live_by_room.values() if info["status"] == k) for k in cmap.ROOM_LIVE_STATUSES}
    fac_count = sum(1 for rm in (cf.rooms if cf else []) if not rm.linked_room_id)
    st.markdown(
        ux.render_kpi_strip_html([
            ("Classrooms" if floor_rooms else "Floor Spaces", len(floor_rooms) if floor_rooms else fac_count, "#181A19"),
            ("Empty / Open", counts["empty"] if floor_rooms else fac_count, "#1E7A56"),
            ("In Class", counts["in_class"], "#0B6E6E"),
            ("Ends < 15 min", counts["ending_soon"], "#9A6300"),
            ("Locked / Closed", counts["locked"], "#626763"),
        ]),
        unsafe_allow_html=True,
    )

    insp_opts = maps.room_ids if insp_all else (floor_rids or maps.room_ids)
    _ensure_option("fp_inspected_room", insp_opts)

    insp_id = st.session_state.get("fp_inspected_room", insp_opts[0])
    sel_fac_id = st.session_state.get("cm_selected_facility_id")
    if cf is not None:
        overlays = cmap.build_campus_svg_overlays(schedule, c_store, cf, target_date, target_min, special_events=special_events)
        matched_item_id = (
            sel_fac_id
            if (sel_fac_id and any(r.item_id == sel_fac_id for r in cf.rooms))
            else next((r.item_id for r in cf.rooms if (r.linked_room_id or r.name) == insp_id), None)
        )
        svg_evt = fpe.render_floorplan_canvas(
            floor_layout=cf,
            selected_id=matched_item_id,
            preview_statuses=overlays,
            dark_mode=dark_mode,
            read_only=True,
            palette_mode="campus_live",
            light_palette=ux.get_light_tint_spec(light_tint),
            building_name=sel_bldg,
            key=f"cm_live_svg_{sel_bldg}_{sel_floor}_{'custom' if use_custom else 'std'}",
        )
        if isinstance(svg_evt, dict) and svg_evt.get("action") == "select":
            eid = svg_evt.get("event_id")
            clicked_rid = svg_evt.get("room_id")
            clicked_item = svg_evt.get("item_id") or svg_evt.get("id")
            if isinstance(eid, str) and eid and eid != st.session_state.get("cm_last_svg_event_id"):
                st.session_state["cm_last_svg_event_id"] = eid
                if clicked_rid in maps.rooms:
                    st.session_state["cm_selected_facility_id"] = None
                    st.session_state["fp_inspected_room"] = clicked_rid
                    st.rerun()
                elif clicked_item:
                    st.session_state["cm_selected_facility_id"] = str(clicked_item)
                    st.rerun()

        # Ground Floor / Common Facility inspector card when a visual facility is clicked or on GF with no scheduled classrooms yet
        fac_rooms = [r for r in cf.rooms if not r.linked_room_id]
        chosen_fac = next((r for r in fac_rooms if r.item_id == st.session_state.get("cm_selected_facility_id")), None)
        if chosen_fac is None and not floor_rooms and fac_rooms:
            chosen_fac = fac_rooms[0]
        if chosen_fac is not None:
            fc1, fc2 = st.columns([3.8, 1.5], vertical_alignment="center")
            fc1.markdown(
                ux.render_action_card_html(
                    f"{chosen_fac.name} ({fpe.format_floor_label(sel_floor)})",
                    f"Common {chosen_fac.room_type.title()} facility · {chosen_fac.capacity} seats · {sel_bldg}. Click Promote to make it a bookable classroom in the working schedule.",
                    badge="Open Facility",
                    badge_tone="green",
                ),
                unsafe_allow_html=True,
            )
            if role == "Administrator":
                if fc2.button("Promote to Classroom", key=f"cm_promote_fac_{sel_bldg}_{sel_floor}_{chosen_fac.item_id}", type="primary", width="stretch"):
                    try:
                        # Ensure the active floor exists inside fp_state before promotion
                        cur_plan = fp_state.plan
                        if not any(b.building_id == sel_bldg and any(int(fl.floor_number) == sel_floor and any(rm.item_id == chosen_fac.item_id for rm in fl.rooms) for fl in b.floors) for b in cur_plan.buildings):
                            fp_state = fpe.create_editor_state(seeded_plan)
                        n_fp, n_wb, created = promote_floorplan_room_in_workbench(
                            fp_state, wb_state, building_id=sel_bldg, floor_number=sel_floor, item_id=chosen_fac.item_id,
                        )
                        st.session_state["floorplan_editor_state"] = n_fp
                        st.session_state["cm_selected_facility_id"] = None
                        st.session_state["fp_inspected_room"] = created.room_id
                        _commit_wb(n_wb, "success", f"Promoted '{chosen_fac.name}' on {fpe.format_floor_label(sel_floor)} to schedulable classroom `{created.room_id}`.")
                    except ValueError as exc:
                        st.error(str(exc))

    insp_id = st.selectbox("Choose a Classroom to Inspect", options=insp_opts, format_func=maps.fmt_room, key="fp_inspected_room")
    room_info = cmap.evaluate_room_live_status(schedule, c_store, insp_id, target_date, target_min, special_events=special_events)

    # Classroom Schedule Panel (Day tab + Week tab + Capacity/Equipment + Door QR + Request Classroom)
    st.divider()
    panel_l, panel_r = st.columns([3.2, 1.6])
    with panel_l:
        st.markdown(f"#### Classroom Schedule Panel — Room {insp_id}")
        st_s = cmap.CAMPUS_LIVE_STYLES[room_info["status"]]
        p_bg = st_s["dark_fill"] if dark_mode else st_s["fill"]
        p_fg = st_s["dark_text"] if dark_mode else st_s["color"]
        p_bd = st_s["dark_border"] if dark_mode else st_s["border"]
        st.markdown(
            f"<div style='padding:11px 14px;border-radius:10px;border:1.5px solid {p_bd};background:{p_bg};margin-bottom:10px;'>"
            f"<div style='font-size:15.5px;font-weight:800;color:{p_fg};'>{html.escape(st_s['label'])} · {target_date.strftime('%a %b %d')} at {tav.format_minutes_12h(target_min)}</div>"
            f"<div style='font-size:14.5px;font-weight:600;color:{p_fg};margin-top:2px;'>{html.escape(room_info['headline'])}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        eq_pills = "".join(f"<span class='ux-eq-pill'>{html.escape(eq)}</span>" for eq in room_info["equipment"])
        st.markdown(
            f"**Location:** {html.escape(str(room_info['building']))}, Floor {int(room_info['floor'])} · **Type:** {'Lab' if room_info['is_lab'] else 'Classroom'} · **Seat Capacity:** {int(room_info['capacity'])}<br>"
            f"**Available Equipment:** {eq_pills or 'None listed'}",
            unsafe_allow_html=True,
        )
        day_tab, week_tab = st.tabs(["Day", "Week"])
        with day_tab:
            st.markdown(
                cmap.build_room_schedule_grid_html(
                    schedule, c_store, insp_id, view_mode="Daily", selected_date=target_date,
                    target_min=target_min, dark_mode=dark_mode, light_tint=light_tint, special_events=special_events,
                ),
                unsafe_allow_html=True,
            )
        with week_tab:
            st.markdown(
                cmap.build_room_schedule_grid_html(
                    schedule, c_store, insp_id, view_mode="Weekly", selected_date=target_date,
                    target_min=target_min, dark_mode=dark_mode, light_tint=light_tint, special_events=special_events,
                ),
                unsafe_allow_html=True,
            )

    with panel_r:
        st.markdown("#### Actions & Door QR")
        if st.button("Request Classroom", key=f"cm_request_room_btn_{insp_id}", type="primary", width="stretch"):
            def_req = maps.instructors[viewer_inst_id].name if (role == "Teacher" and viewer_inst_id in maps.instructors) else ("Administrator" if role == "Administrator" else "Student")
            _show_classroom_request_dialog(wb_state, insp_id, target_date, target_min, role, def_req)

        st.markdown("##### Classroom Door QR Code")
        base_url = c_store.base_url
        if role == "Administrator":
            edited_base = st.text_input("Campus Map Base URL", value=c_store.base_url, key="cm_qr_base_url")
            if edited_base.strip() and edited_base.strip() != c_store.base_url:
                try:
                    cand_link = qrc.build_room_deep_link(insp_id, base_url=edited_base.strip())
                    qrc.encode_qr_matrix(cand_link)
                    c_store.base_url = cfg.validate_http_url(edited_base.strip())
                    base_url = c_store.base_url
                except ValueError as exc:
                    st.warning(f"Invalid QR Base URL ({exc}). Keeping previous URL.")
        try:
            deep_link = qrc.build_room_deep_link(insp_id, base_url=base_url)
            qr_svg = qrc.render_qr_svg(deep_link, module_px=5, border_modules=3, light_color="#FFFFFF")
        except ValueError:
            deep_link = qrc.build_room_deep_link(insp_id, base_url=cfg.get_public_base_url())
            qr_svg = qrc.render_qr_svg(deep_link, module_px=5, border_modules=3, light_color="#FFFFFF")
        st.markdown(
            f"<div class='ux-qr-box'>{qr_svg}<div class='ux-qr-url'>{html.escape(deep_link)}</div></div>",
            unsafe_allow_html=True,
        )
        door_sign_html = qrc.build_printable_door_sign_html(
            insp_id, building=room_info["building"], floor=room_info["floor"],
            capacity=room_info["capacity"], is_lab=room_info["is_lab"],
            equipment=room_info["equipment"], deep_link_url=deep_link,
        )
        st.download_button(
            "Download Printable Door QR Sign",
            data=door_sign_html,
            file_name=f"door_qr_{cfg.safe_filename_slug(insp_id, fallback='room')}.html",
            mime="text/html",
            key=f"cm_dl_door_qr_{insp_id}",
            width="stretch",
        )

    # Empty Classroom Filter (capacity, equipment, time)
    st.divider()
    st.markdown("#### Find an Empty Classroom (by Seats, Equipment & Time)")
    fc1, fc2, fc3, fc4 = st.columns([1.3, 1.3, 1.3, 1.5])
    f_date = fc1.date_input("Date", value=target_date, key="finder_date")
    f_slots = list(range(HOURS[0] * 60, (HOURS[-1] + 1) * 60 + 1, 30))
    def_fs = min(f_slots[:-1], key=lambda v: abs(v - target_min))
    f_s_min = int(fc2.selectbox("Start Time", options=f_slots[:-1], index=f_slots[:-1].index(def_fs), format_func=tav.format_minutes_12h, key="finder_start_min"))
    f_e_opts = [v for v in f_slots if v > f_s_min]
    f_e_min = int(fc3.selectbox("End Time", options=f_e_opts, index=min(1, len(f_e_opts) - 1), format_func=tav.format_minutes_12h, key="finder_end_min"))
    f_cap = int(fc4.number_input("Minimum Seats", min_value=1, max_value=300, value=25, step=5, key="finder_cap"))

    fe1, fe2, fe3 = st.columns([2.6, 1.2, 1.2])
    f_eq = fe1.multiselect("Required Equipment", options=list(cmap.STANDARD_EQUIPMENT), default=[], key="finder_equipment")
    f_bldg = fe2.selectbox("Building", options=["All"] + buildings, key="finder_bldg")
    f_fl = fe3.selectbox("Floor", options=["All"] + (bldg_floors[f_bldg] if f_bldg != "All" else sorted({f for fs in bldg_floors.values() for f in fs})), key="finder_floor")
    avail = cmap.filter_empty_classrooms(
        schedule, c_store, target_date=f_date, start_min=f_s_min, end_min=f_e_min,
        min_capacity=f_cap, required_equipment=f_eq,
        building=None if f_bldg == "All" else f_bldg, floor=None if f_fl == "All" else int(f_fl),
        special_events=special_events,
    )
    st.caption(f"Found {len(avail)} empty unlocked classroom(s) on {f_date.isoformat()} ({tav.format_minutes_12h(f_s_min)} - {tav.format_minutes_12h(f_e_min)}).")
    if avail.empty:
        st.warning("No empty rooms match your capacity, equipment, and time filters.")
    else:
        avail_disp = avail.rename(columns={"room_id": "Room", "building": "Building", "floor": "Floor", "capacity": "Seats", "room_type": "Type", "equipment": "Equipment", "next_class": "Next Class"})
        st.markdown(ux.render_html_table(avail_disp), unsafe_allow_html=True)

    # Classroom Requests Queue
    st.divider()
    st.markdown("#### Classroom Requests")
    if not c_store.classroom_requests:
        st.caption("No classroom requests yet. Click **Request Classroom** in the classroom panel to submit one.")
    else:
        for req in reversed(c_store.classroom_requests):
            rng = f"{tav.format_minutes_12h(req.start_min)} - {tav.format_minutes_12h(req.end_min)}"
            rc1, rc2, rc3 = st.columns([4.0, 1.0, 1.0])
            req_by = f" by {req.requester_name}" if role == "Administrator" else ""
            rc1.markdown(f"**{req.request_id}** [{req.status.upper()}] — Room `{req.room_id}` on `{req.event_date}` ({rng}) · **{req.title}** ({req.purpose_kind.title()}{req_by})")
            if role == "Administrator" and req.status == "pending":
                if rc2.button("Approve", key=f"cm_approve_{req.request_id}", type="primary", width="stretch"):
                    try:
                        ns, _ = cmap.decide_classroom_request(schedule, c_store, req.request_id, approve=True, special_events=special_events)
                        st.session_state["campus_ops_store"] = ns
                        _flash_and_rerun("cm_flash", "success", f"Approved {req.request_id} and added a dated daily booking for Room {req.room_id}.")
                    except ValueError as exc:
                        st.error(str(exc))
                if rc3.button("Decline", key=f"cm_decline_{req.request_id}", width="stretch"):
                    ns, _ = cmap.decide_classroom_request(schedule, c_store, req.request_id, approve=False, special_events=special_events)
                    st.session_state["campus_ops_store"] = ns
                    _flash_and_rerun("cm_flash", "info", f"Declined classroom request {req.request_id}.")

    # Admin-only room equipment / locks / daily overrides + legacy conflict & Before/After diagnostics
    if role == "Administrator":
        with st.expander("Admin: Manage Room Equipment, Locks & Daily Schedule Overrides", expanded=False):
            c_ops_path = _REPO_ROOT / cmap.DEFAULT_CAMPUS_OPS_PATH
            sb1, sb2, sb3 = st.columns([1.4, 1.4, 3.2], vertical_alignment="center")
            if sb1.button("Save Changes", key="cm_save_ops_btn", width="stretch"):
                cmap.save_campus_ops(c_store, c_ops_path)
                _flash_and_rerun("cm_flash", "success", "Saved room equipment, locks, and daily overrides.")
            if sb2.button("Reload Saved", key="cm_load_ops_btn", disabled=not c_ops_path.exists(), width="stretch"):
                st.session_state["campus_ops_store"] = _safe_load_sidecar(
                    lambda: cmap.load_campus_ops(c_ops_path, schedule),
                    lambda: c_store,
                    "campus room settings",
                )
                _flash_and_rerun("cm_flash", "info", "Reloaded saved classroom settings and daily overrides.")
            sb3.caption("Daily changes and room locks stay separate from the regular semester schedule.")

            ac1, ac2 = st.columns(2)
            with ac1:
                st.markdown(f"##### Room {insp_id} Equipment & Lock Status")
                cur_eq = c_store.room_equipment.get(insp_id, room_info["equipment"])
                new_eq = st.multiselect("Available Equipment", options=list(dict.fromkeys([*cmap.STANDARD_EQUIPMENT, *cur_eq])), default=cur_eq, key=f"cm_eq_edit_{insp_id}")
                if st.button("Update Equipment", key=f"cm_eq_save_{insp_id}"):
                    st.session_state["campus_ops_store"] = cmap.set_room_equipment(c_store, insp_id, new_eq)
                    _flash_and_rerun("cm_flash", "success", f"Updated equipment for Room {insp_id}.")
                with st.form(f"cm_lock_form_{insp_id}"):
                    lk_reason = st.selectbox("Mark Room Unavailable (Gray)", options=list(cmap.ROOM_LOCK_REASONS), format_func=lambda k: {"locked": "Locked", "maintenance": "Closed for Maintenance", "restricted": "Restricted Access"}[k])
                    lk_note = st.text_input("Reason Note", value="Scheduled HVAC / AV maintenance")
                    lk_dated = st.checkbox("Limit to selected date & time window", value=True)
                    lm1, lm2 = st.columns(2)
                    lk_s = int(lm1.selectbox("Start", options=f_slots[:-1], index=2, format_func=tav.format_minutes_12h, key=f"cm_lk_s_{insp_id}"))
                    lk_e = int(lm2.selectbox("End", options=f_slots[1:], index=3, format_func=tav.format_minutes_12h, key=f"cm_lk_e_{insp_id}"))
                    if st.form_submit_button("Apply Room Lock / Maintenance Block"):
                        try:
                            ns, created_lk = cmap.set_room_lock(
                                c_store, insp_id, reason=lk_reason, note=lk_note,
                                event_date=target_date if lk_dated else None,
                                start_min=lk_s if lk_dated else None,
                                end_min=lk_e if lk_dated else None,
                            )
                            st.session_state["campus_ops_store"] = ns
                            _flash_and_rerun("cm_flash", "warning", f"Scheduled {lk_reason} block ({created_lk.lock_id}) on Room {insp_id}.")
                        except ValueError as exc:
                            st.error(str(exc))
                room_lks = [lk for lk in c_store.room_locks if lk.room_id == insp_id]
                if room_lks:
                    for lk in room_lks:
                        lr1, lr2 = st.columns([3.5, 1.2], vertical_alignment="center")
                        win = f"{lk.event_date} {tav.format_minutes_12h(lk.start_min)}-{tav.format_minutes_12h(lk.end_min)}" if (lk.event_date and lk.start_min is not None and lk.end_min is not None) else (lk.event_date or "All dates")
                        lr1.caption(f"{lk.lock_id} · {lk.reason.title()} ({win}) — {lk.note or '-'}")
                        if lr2.button("Clear", key=f"cm_rm_lk_{lk.lock_id}", width="stretch"):
                            st.session_state["campus_ops_store"] = cmap.remove_room_lock(c_store, lk.lock_id)
                            _flash_and_rerun("cm_flash", "success", f"Removed {lk.lock_id} on Room {insp_id}.")
                    if st.button(f"Clear All Locks on Room {insp_id}", key=f"cm_clear_lock_{insp_id}"):
                        st.session_state["campus_ops_store"] = cmap.clear_room_locks(c_store, insp_id)
                        _flash_and_rerun("cm_flash", "success", f"Cleared lock/maintenance overrides on Room {insp_id}.")
            with ac2:
                st.markdown(f"##### Add Daily Schedule Override for Room {insp_id}")
                with st.form(f"cm_add_daily_ev_{insp_id}"):
                    de_kind = st.selectbox("Override Type", options=["event", "exam", "class_change"], format_func=lambda k: {"event": "Campus Event", "exam": "Examination", "class_change": "One-Day Classroom Change"}[k])
                    de_title = st.text_input("Title / Course", value="Midterm Exam")
                    de_inst = st.text_input("Host / Teacher", value="Proctor")
                    de_dt = st.date_input("Date", value=target_date)
                    d_s, d_e = st.columns(2)
                    de_start = int(d_s.selectbox("Start", options=f_slots[:-1], index=2, format_func=tav.format_minutes_12h, key=f"cm_de_s_{insp_id}"))
                    de_end = int(d_e.selectbox("End", options=f_slots[1:], index=3, format_func=tav.format_minutes_12h, key=f"cm_de_e_{insp_id}"))
                    if st.form_submit_button("Add Daily Override", type="primary"):
                        try:
                            ns, created = cmap.add_daily_room_event(
                                c_store, room_id=insp_id, event_date=de_dt, start_min=de_start, end_min=de_end,
                                title=de_title, course_code=de_title, instructor_name=de_inst, kind=de_kind,
                            )
                            st.session_state["campus_ops_store"] = ns
                            _flash_and_rerun("cm_flash", "success", f"Added daily override {created.override_id} on {de_dt.isoformat()}.")
                        except ValueError as exc:
                            st.error(str(exc))

        with st.expander("Admin: Room Efficiency Scorecard & Right-Size Swaps", expanded=False):
            eff = anl.build_room_efficiency_scorecard(schedule)
            st.markdown(
                ux.render_kpi_strip_html([
                    ("Avg Time Used", f"{eff['avg_time_util_pct']}%", "#0B6E6E"),
                    ("Avg Seat Fill", f"{eff['avg_seat_fill_pct']}%", "#1E7A56" if eff["avg_seat_fill_pct"] >= 65 else "#9A6300"),
                    ("Oversized Classes", eff["oversized_total"], "#9A6300" if eff["oversized_total"] else "#1E7A56"),
                    ("Idle Rooms", eff["idle_room_count"], "#626763"),
                ]),
                unsafe_allow_html=True,
            )
            swaps = anl.suggest_room_rightsizing(schedule, max_results=5)
            if swaps:
                st.markdown("##### 1-Click Right-Size Room Swaps (Free Large Rooms)")
                for idx, sw in enumerate(swaps):
                    rc1, rc2 = st.columns([4.4, 1.3], vertical_alignment="center")
                    rc1.markdown(
                        ux.render_action_card_html(
                            f"{sw['course_id']} ({sw['section_id']}) · {sw['day']} {ux.format_time_range_12h(sw['start_hour'], sw['end_hour'])} ({sw['enrolled']} students)",
                            sw["reason"],
                            badge=f"+{sw['seats_freed']} seats freed",
                            badge_tone="green",
                        ),
                        unsafe_allow_html=True,
                    )
                    if rc2.button("Right-Size Room", key=f"cm_rightsize_{idx}_{sw['section_id']}_{sw['to_room_id']}", type="primary", width="stretch"):
                        note = f"Right-sized {sw['course_id']} ({sw['section_id']}) from Room {sw['from_room_id']} to Room {sw['to_room_id']}."
                        _try_wb(wb_state, lambda sw=sw, note=note: (rep.apply_replacement_room(schedule, sw["section_id"], sw["to_room_id"]), note))
            else:
                st.success("All rooms are currently right-sized for their class enrollments.")
            if not eff["building_df"].empty:
                st.markdown("##### Building Efficiency Rollup")
                st.markdown(ux.render_html_table(eff["building_df"]), unsafe_allow_html=True)

        with st.expander("Admin: Conflict Alerts & Before / After Auto-Fix Comparison", expanded=False):
            snap = fp.get_floor_plan_snapshot(schedule, building=sel_bldg, floor=sel_floor, day=sel_day, hour=sel_hour)
            flagged = snap[snap["has_conflict"] | snap["has_unstaffed"]] if not snap.empty else pd.DataFrame()
            slot_txt = f"{sel_day} {ux.format_time_range_12h(sel_hour, sel_hour + 1)}"
            if not flagged.empty:
                st.error(f"{len(flagged)} room(s) on {sel_bldg} Floor {sel_floor} have a schedule conflict or missing teacher on {slot_txt}.")
                adf = flagged[["room_id", "status", "room_type", "enrolled_count", "capacity", "conflict_categories", "details"]].copy()
                adf["conflict_categories"] = adf["conflict_categories"].apply(lambda cs: ", ".join(cs) if cs else "-")
                st.markdown(ux.render_html_table(adf.rename(columns={"room_id": "Room", "status": "Status", "room_type": "Type", "enrolled_count": "Students", "capacity": "Seats", "conflict_categories": "Issues", "details": "Details"})), unsafe_allow_html=True)
            else:
                st.success(f"No schedule conflicts or unstaffed rooms on {sel_bldg} Floor {sel_floor} at {slot_txt}.")
            if wb_state.last_opt_result is None or wb_state.last_before_clean is None:
                st.info("Click **Fix All Problems** at the top of the page to compare Before vs After floor plans.")
            else:
                b_s, a_s = wb_state.last_before_clean, wb_state.last_opt_result.optimized_schedule
                csum, cdf = fp.compare_floor_plans_before_after(b_s, a_s, building=sel_bldg, floor=sel_floor, day=sel_day, hour=sel_hour)
                _metric_row([
                    ("Room Changes", csum["moved_room_count"]),
                    ("Time Changes", csum["moved_slot_count"]),
                    ("Rooms with Problems", csum["after_conflict_rooms"]),
                    ("Rooms Needing Teacher", csum["after_unstaffed_rooms"]),
                ])
                for ba_idx, (col, lbl, sch) in enumerate(zip(st.columns(2), ("**Before Automatic Fixing**", "**After Automatic Fixing**"), (b_s, a_s))):
                    with col:
                        st.markdown(lbl)
                        _chart(fp.build_floor_plan_figure(sch, building=sel_bldg, floor=sel_floor, day=sel_day, hour=sel_hour), key=f"cm_ba_fp_{ba_idx}_{sel_bldg}_{sel_floor}")
                if not cdf.empty:
                    st.markdown(ux.render_html_table(cdf), unsafe_allow_html=True)

def _render_campus_3d_view(
    wb_state: WorkbenchState,
    bldg_floors: dict[str, list[int]],
    *,
    sel_day: str,
    sel_min: int,
    sel_date: date,
    role: str = "Administrator",
    viewer_inst_id: str | None = None,
) -> None:
    schedule = wb_state.working_schedule
    maps = _schedule_maps(schedule)
    c_store = _ensure_campus_ops(schedule)
    _, special_events = _ensure_calendar_state()
    dark_mode = bool(st.session_state.get("ui_dark_mode", False))
    light_tint = ux.DEFAULT_LIGHT_TINT

    _flash_banner("cm_flash")

    fp_state = _ensure_floorplan_editor_state(schedule)
    seeded_plan = fpe.build_campus_multifloor_plan(schedule)
    bldg_opts = ["All Campus", *list(bldg_floors)]
    _ensure_option("c3d_focus_building", bldg_opts)

    f1, f2, f3 = st.columns([1.6, 2.5, 1.5], vertical_alignment="bottom")
    focus_bldg = f1.selectbox("Focus Building", options=bldg_opts, key="c3d_focus_building")
    all_floors = sorted({int(fl) for fs in bldg_floors.values() for fl in fs})
    floor_opts: list[int | str] = ["All Floors", *all_floors]
    _ensure_option("c3d_floor_filter", floor_opts)
    sel_floor_filter = f2.radio(
        "Floor Slice",
        options=floor_opts,
        format_func=lambda v: "All Floors" if v == "All Floors" else fpe.format_floor_label(int(v)),
        horizontal=True,
        key="c3d_floor_filter",
    )
    use_custom_3d = f3.checkbox("Use my custom layout", value=False, key="c3d_use_custom_layout")

    active_plan = fp_state.plan if use_custom_3d else seeded_plan
    vis_floors = None if sel_floor_filter == "All Floors" else [int(sel_floor_filter)]
    selected_target = st.session_state.get("c3d_selected_room_id") or st.session_state.get("fp_inspected_room")

    scene = c3d.build_campus_3d_scene(
        schedule,
        c_store,
        sel_date,
        sel_min,
        plan=active_plan,
        special_events=special_events,
        dark_mode=dark_mode,
        focus_building=None if focus_bldg == "All Campus" else focus_bldg,
        visible_floors=vis_floors,
        explode_gap=0.25,
        selected_room_id=selected_target,
        role=role,
    )
    s_tot = scene["summary"]
    st.markdown(
        ux.render_kpi_strip_html([
            ("Buildings", s_tot["buildings"], "#181A19"),
            ("Empty / Open", s_tot["empty"], "#1E7A56"),
            ("In Class", s_tot["in_class"], "#0B6E6E"),
            ("Ends < 15 min", s_tot["ending_soon"], "#9A6300"),
            ("Conflicts", s_tot["conflicts"], "#C24124" if s_tot["conflicts"] else "#1E7A56"),
            ("Campus Occupancy", f"{s_tot['occupancy_pct']:.0f}%", "#0B6E6E"),
        ]),
        unsafe_allow_html=True,
    )

    c3d_evt = c3d.render_campus_3d(scene, key="cm_campus_3d_canvas")
    if isinstance(c3d_evt, dict) and c3d_evt.get("action") == "select_room":
        eid = c3d_evt.get("event_id")
        if isinstance(eid, str) and eid and eid != st.session_state.get("c3d_last_event_id"):
            st.session_state["c3d_last_event_id"] = eid
            clicked_rid = c3d_evt.get("room_id")
            clicked_item = c3d_evt.get("item_id")
            clicked_bldg = c3d_evt.get("building")
            clicked_fl = c3d_evt.get("floor")
            if clicked_rid and clicked_rid in maps.rooms:
                st.session_state["c3d_selected_room_id"] = clicked_rid
                st.session_state["c3d_selected_facility"] = None
                st.session_state["fp_inspected_room"] = clicked_rid
                st.rerun()
            elif clicked_item:
                st.session_state["c3d_selected_room_id"] = str(clicked_item)
                st.session_state["c3d_selected_facility"] = {
                    "item_id": str(clicked_item),
                    "building": str(clicked_bldg or ""),
                    "floor": int(clicked_fl if clicked_fl is not None else 0),
                }
                st.rerun()

    # Building overview strip with micro-occupancy bars
    b_summaries = scene.get("building_summaries", [])
    if b_summaries:
        b_cards: list[str] = []
        for bs in b_summaries:
            act_cls = " active" if focus_bldg == bs["building_id"] else ""
            b_tone = "danger" if bs["conflicts"] > 0 else ("navy" if bs["in_class"] > 0 else "green")
            b_badge = f"{bs['conflicts']} conflict(s)" if bs["conflicts"] > 0 else f"{bs['in_class']} active"
            occ_w = max(4.0, float(bs["occupancy_pct"])) if bs["in_class"] > 0 else 4.0
            bar_col = "#C24124" if bs["conflicts"] > 0 else ("#0B6E6E" if bs["in_class"] > 0 else "#1E7A56")
            b_cards.append(
                f"<div class='ux-floor-card{act_cls}'>"
                f"<div class='ux-floor-head'><span class='ux-floor-name'>{html.escape(bs['building_id'])}</span>"
                f"{ux.render_badge_html(b_badge, b_tone)}</div>"
                f"<div class='ux-floor-meta'>{bs['floor_count']} floors · {bs['classrooms']} rooms · {bs['empty']} empty · {bs['active_students']} students</div>"
                f"<div class='ux-floor-bar'><div class='ux-floor-bar-fill' style='width:{occ_w:.0f}%;background:{bar_col};'></div></div>"
                f"</div>"
            )
        st.markdown(f"<div class='ux-floor-stack'>{''.join(b_cards)}</div>", unsafe_allow_html=True)

    # Selected Room or Ground Floor Facility Inspector
    st.divider()
    sel_fac_info = st.session_state.get("c3d_selected_facility")
    if isinstance(sel_fac_info, dict) and sel_fac_info.get("item_id"):
        fb_obj = next((b for b in active_plan.buildings if b.building_id == sel_fac_info.get("building")), None)
        ff_obj = next((fl for fl in fb_obj.floors if int(fl.floor_number) == int(sel_fac_info.get("floor", 0))), None) if fb_obj else None
        fac_rm = next((r for r in ff_obj.rooms if r.item_id == sel_fac_info.get("item_id")), None) if ff_obj else None
        if fac_rm is not None:
            ic1, ic2, ic3 = st.columns([3.4, 1.3, 1.3], vertical_alignment="center")
            ic1.markdown(
                ux.render_action_card_html(
                    f"{fac_rm.name} ({sel_fac_info['building']} · {fpe.format_floor_label(int(sel_fac_info['floor']))})",
                    f"Common {fac_rm.room_type.title()} facility · {fac_rm.capacity} seats. Switch to 2D Floor Plan to inspect the concourse or promote to a classroom.",
                    badge="Open Facility",
                    badge_tone="green",
                ),
                unsafe_allow_html=True,
            )
            if ic2.button("Open in 2D Plan", key="c3d_fac_open_2d", width="stretch"):
                st.session_state["cm_selected_facility_id"] = fac_rm.item_id
                st.session_state["floorplan_focus_target"] = {
                    "building": sel_fac_info["building"],
                    "floor": int(sel_fac_info["floor"]),
                    "day": sel_day,
                    "hour": sel_min // 60,
                    "time_min": sel_min,
                    "event_date": sel_date.isoformat(),
                }
                st.session_state.pop("fp_applied_focus_target", None)
                _request_nav("Campus Map", "View Live Schedule")
                st.rerun()
            if role == "Administrator" and ic3.button("Promote to Classroom", key="c3d_fac_promote", type="primary", width="stretch"):
                try:
                    cur_plan = fp_state.plan
                    sb, sf = sel_fac_info["building"], int(sel_fac_info["floor"])
                    if not any(b.building_id == sb and any(int(fl.floor_number) == sf and any(rm.item_id == fac_rm.item_id for rm in fl.rooms) for fl in b.floors) for b in cur_plan.buildings):
                        fp_state = fpe.create_editor_state(seeded_plan)
                    n_fp, n_wb, created = promote_floorplan_room_in_workbench(
                        fp_state, wb_state, building_id=sb, floor_number=sf, item_id=fac_rm.item_id,
                    )
                    st.session_state["floorplan_editor_state"] = n_fp
                    st.session_state["c3d_selected_facility"] = None
                    st.session_state["c3d_selected_room_id"] = created.room_id
                    st.session_state["fp_inspected_room"] = created.room_id
                    _commit_wb(n_wb, "success", f"Promoted '{fac_rm.name}' to bookable classroom `{created.room_id}`.")
                except ValueError as exc:
                    st.error(str(exc))
            if st.button("Back to Classrooms", key="c3d_clear_fac"):
                st.session_state["c3d_selected_facility"] = None
                st.session_state["c3d_selected_room_id"] = None
                st.rerun()
            return

    if not maps.room_ids:
        st.info("No scheduled classrooms in this semester yet.")
        return

    _ensure_option("fp_inspected_room", maps.room_ids)
    insp_id = st.selectbox("Selected Classroom from 3D Model", options=maps.room_ids, format_func=maps.fmt_room, key="fp_inspected_room")
    st.session_state["c3d_selected_room_id"] = insp_id
    room_info = cmap.evaluate_room_live_status(schedule, c_store, insp_id, sel_date, sel_min, special_events=special_events)
    st_s = cmap.CAMPUS_LIVE_STYLES[room_info["status"]]
    p_bg = st_s["dark_fill"] if dark_mode else st_s["fill"]
    p_fg = st_s["dark_text"] if dark_mode else st_s["color"]
    p_bd = st_s["dark_border"] if dark_mode else st_s["border"]

    hc1, hc2, hc3 = st.columns([3.4, 1.3, 1.3], vertical_alignment="center")
    hc1.markdown(
        f"<div style='padding:11px 14px;border-radius:10px;border:1.5px solid {p_bd};background:{p_bg};'>"
        f"<div style='font-size:15px;font-weight:700;color:{p_fg};'>Room {html.escape(insp_id)} ({html.escape(str(room_info['building']))} · {html.escape(fpe.format_floor_label(int(room_info['floor'])))}) — {html.escape(st_s['label'])}</div>"
        f"<div style='font-size:13.5px;font-weight:500;color:{p_fg};margin-top:2px;'>{html.escape(room_info['headline'])} · {int(room_info['capacity'])} seats</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    if hc2.button("Open in 2D Floor Plan", key=f"c3d_open_2d_{insp_id}", width="stretch"):
        st.session_state["floorplan_focus_target"] = {
            "room_id": insp_id,
            "building": str(room_info["building"]),
            "floor": int(room_info["floor"]),
            "day": sel_day,
            "hour": sel_min // 60,
            "time_min": sel_min,
            "event_date": sel_date.isoformat(),
        }
        st.session_state.pop("fp_applied_focus_target", None)
        _request_nav("Campus Map", "View Live Schedule")
        st.rerun()
    if hc3.button("Request Classroom", key=f"c3d_req_room_{insp_id}", type="primary", width="stretch"):
        def_req = maps.instructors[viewer_inst_id].name if (role == "Teacher" and viewer_inst_id in maps.instructors) else ("Administrator" if role == "Administrator" else "Student")
        _show_classroom_request_dialog(wb_state, insp_id, sel_date, sel_min, role, def_req)

    d_tab, w_tab = st.tabs(["Day Schedule", "Week Schedule"])
    with d_tab:
        st.markdown(
            cmap.build_room_schedule_grid_html(
                schedule, c_store, insp_id, view_mode="Daily", selected_date=sel_date,
                target_min=sel_min, dark_mode=dark_mode, light_tint=light_tint, special_events=special_events,
            ),
            unsafe_allow_html=True,
        )
    with w_tab:
        st.markdown(
            cmap.build_room_schedule_grid_html(
                schedule, c_store, insp_id, view_mode="Weekly", selected_date=sel_date,
                target_min=sel_min, dark_mode=dark_mode, light_tint=light_tint, special_events=special_events,
            ),
            unsafe_allow_html=True,
        )


# --- Tab 4: Floor Plan Editor ---

def _find_floor(plan: fpe.CustomFloorPlan, bldg_id: str, floor_num: int) -> fpe.FloorLayout:
    return next(fl for b in plan.buildings if b.building_id == bldg_id for fl in b.floors if int(fl.floor_number) == floor_num)

def _floor_dim_fields(w: float = 120.0, h: float = 80.0, grid: float = 5.0) -> tuple[float, float, float]:
    c1, c2, c3 = st.columns(3)
    return (
        float(c1.number_input("Width", min_value=20.0, max_value=500.0, value=float(w), step=10.0)),
        float(c2.number_input("Height", min_value=20.0, max_value=500.0, value=float(h), step=10.0)),
        float(c3.number_input("Grid Size", min_value=0.0, max_value=50.0, value=float(grid), step=1.0)),
    )

def _room_form_fields(
    *, name: str, cap: int, rtype: str, x: float, y: float, w: float, h: float,
    link: str, link_opts: list[str], step_xy: float = 1.0, link_label: str = "Linked Schedule Room (optional)",
) -> tuple[str, int, str, float, float, float, float, str, bool]:
    r1, r2, r3 = st.columns(3)
    out_name = r1.text_input("Room Name", value=name)
    out_cap = int(r2.number_input("Capacity", min_value=1, max_value=500, value=int(cap), step=5))
    out_type = r3.selectbox("Room Type", options=list(fpe.ROOM_TYPES), index=list(fpe.ROOM_TYPES).index(rtype))
    g1, g2, g3, g4 = st.columns(4)
    out_x = float(g1.number_input("X", value=float(x), step=step_xy))
    out_y = float(g2.number_input("Y", value=float(y), step=step_xy))
    out_w = float(g3.number_input("Width", min_value=1.0, value=float(w), step=1.0))
    out_h = float(g4.number_input("Height", min_value=1.0, value=float(h), step=1.0))
    opts = link_opts if link in link_opts else ["", link] + [o for o in link_opts if o]
    out_link = st.selectbox(link_label, options=opts, index=opts.index(link), format_func=lambda rid: "(Unlinked — Visual Only)" if not rid else rid)
    out_snap = st.checkbox("Snap coordinates & dimensions to grid", value=True)
    return out_name, out_cap, out_type, out_x, out_y, out_w, out_h, out_link, out_snap


def _fixture_form_fields(
    *, kind: str, label: str, x: float, y: float, w: float, h: float, rot: int, step_xy: float = 1.0
) -> tuple[str, str, float, float, float, float, int, bool]:
    out_kind = st.selectbox("Fixture Kind", options=list(fpe.FIXTURE_KINDS), index=list(fpe.FIXTURE_KINDS).index(kind))
    out_lbl = st.text_input("Label", value=label)
    p1, p2 = st.columns(2)
    out_x = float(p1.number_input("X", value=float(x), step=step_xy))
    out_y = float(p2.number_input("Y", value=float(y), step=step_xy))
    d1, d2, d3 = st.columns(3)
    out_w = float(d1.number_input("Width", min_value=1.0, value=float(w), step=1.0))
    out_h = float(d2.number_input("Height", min_value=1.0, value=float(h), step=1.0))
    out_rot = int(d3.selectbox("Rotation", options=list(fpe.VALID_ROTATIONS), index=list(fpe.VALID_ROTATIONS).index(int(rot))))
    out_snap = st.checkbox("Snap to grid", value=True)
    return out_kind, out_lbl, out_x, out_y, out_w, out_h, out_rot, out_snap


def _render_floorplan_editor_view(
    wb_state: WorkbenchState, fp_state: fpe.FloorPlanEditorState,
    sel_bldg: str | None, sel_floor: int | None, prev_day: str, prev_hour: int,
) -> None:
    schedule = wb_state.working_schedule
    plan: fpe.CustomFloorPlan = fp_state.plan
    custom_path = _REPO_ROOT / fpe.DEFAULT_CUSTOM_FLOORPLAN_PATH

    st.caption("Tip: Click a room box to select it, drag to move it, or drag its corner handle to resize it. Editing this drawing never changes class schedules unless you explicitly add a room.")
    _flash_banner("fpe_flash")

    tb1, tb2, tb3, tb4, tb5, tb6 = st.columns([1.1, 1.0, 1.5, 1.2, 1.4, 1.6])
    if tb1.button("Undo Drawing", key="fpe_undo_btn", disabled=not fp_state.undo_stack, width="stretch"):
        _commit_fp(fpe.undo_floorplan_edit(fp_state), "info", "Undid the last floor plan drawing edit.")
    if tb2.button("Redo", key="fpe_redo_btn", disabled=not fp_state.redo_stack, width="stretch"):
        _commit_fp(fpe.redo_floorplan_edit(fp_state), "info", "Reapplied the floor plan drawing edit.")
    if tb3.button("Save Drawing", key="fpe_save_btn", width="stretch"):
        saved = fpe.save_custom_floorplan(plan, custom_path)
        st.session_state["fpe_flash"] = ("success", f"Saved your floor plan drawing safely to {saved}.")
        st.rerun()
    if tb4.button("Load Saved", key="fpe_load_btn", disabled=not custom_path.exists(), width="stretch"):
        st.session_state["fp_selected_item"] = None
        _commit_fp(fpe.create_editor_state(fpe.load_custom_floorplan(custom_path)), "success", f"Loaded drawing from {custom_path}.")
    tb5.download_button("Download Backup", data=json.dumps(plan.to_dict(), indent=2) + "\n", file_name="custom_floorplan.json", mime="application/json", key="fpe_download_json", width="stretch")
    preview_mode = tb6.checkbox("Preview Live Schedule", value=False, key="fpe_preview_mode")

    bldg_map = {b.building_id: b for b in plan.buildings}
    cur_floor: fpe.FloorLayout | None = None
    if sel_bldg is not None and sel_bldg in bldg_map and sel_floor is not None:
        cur_floor = next((fl for fl in bldg_map[sel_bldg].floors if int(fl.floor_number) == sel_floor), None)
    elif not bldg_map:
        st.info("No buildings exist yet. Use **Building, Floor & Reset Management** below to add one.")

    sel_item: tuple[str, str] | None = st.session_state.get("fp_selected_item")
    if cur_floor is not None and sel_bldg is not None and sel_floor is not None:
        valid_r, valid_f = {r.item_id for r in cur_floor.rooms}, {f.fixture_id for f in cur_floor.fixtures}
        if sel_item and ((sel_item[0] == "room" and sel_item[1] not in valid_r) or (sel_item[0] == "fixture" and sel_item[1] not in valid_f)):
            sel_item = None
            st.session_state["fp_selected_item"] = None

        sel_id = sel_item[1] if sel_item else None
        p_stats = build_canvas_preview_statuses(cur_floor, schedule, day=prev_day, hour=prev_hour) if preview_mode else {}
        evt = fpe.render_floorplan_canvas(
            floor_layout=cur_floor, selected_id=sel_id, preview_statuses=p_stats,
            dark_mode=bool(st.session_state.get("ui_dark_mode", False)),
            light_palette=ux.get_light_tint_spec(),
            building_name=bldg_map[sel_bldg].name,
            key=f"fpe_canvas_{sel_bldg}_{sel_floor}",
        )
        new_fp, new_last, new_sel, changed = process_floorplan_canvas_event(
            fp_state, evt, st.session_state.get("fp_last_canvas_event_id"),
            building_id=sel_bldg, floor_number=sel_floor, selected_item=sel_item,
        )
        if new_last != st.session_state.get("fp_last_canvas_event_id"):
            st.session_state["fp_last_canvas_event_id"] = new_last
        if changed:
            st.session_state["floorplan_editor_state"] = new_fp
            st.session_state["fp_selected_item"] = new_sel
            st.rerun()

        if preview_mode:
            st.markdown(f"#### Live Schedule Preview — {bldg_map[sel_bldg].name} Floor {sel_floor} ({prev_day} {ux.format_time_range_12h(prev_hour, prev_hour + 1)})")
            _chart(fpe.build_custom_floorplan_preview_figure(plan, building_id=sel_bldg, floor_number=sel_floor, schedule=schedule, day=prev_day, hour=prev_hour, selected_item_id=sel_id), key="fpe_live_preview_chart")

    with st.expander("Building, Floor & Reset Management", expanded=(cur_floor is None)):
        bm_col, fm_col = st.columns(2)
        with bm_col:
            st.markdown("##### Buildings")
            with st.form("fpe_create_building_form"):
                nb_id, nb_name = st.text_input("New Building ID", value=""), st.text_input("Display Name (optional)", value="")
                if st.form_submit_button("Create Building", type="primary"):
                    _try_fp(fp_state, lambda: (fpe.create_building(plan, building_id=nb_id, name=nb_name.strip() or None), f"Created building {nb_id}.", f"Created building {nb_id}.", None))
            if sel_bldg is not None:
                with st.form(f"fpe_rename_building_form_{sel_bldg}"):
                    rn = st.text_input(f"Rename '{sel_bldg}'", value=bldg_map[sel_bldg].name)
                    if st.form_submit_button("Rename Building"):
                        _try_fp(fp_state, lambda: (fpe.rename_building(plan, sel_bldg, rn), f"Renamed building {sel_bldg} to '{rn}'.", f"Renamed {sel_bldg} to '{rn}'.", None))
                confirm_db = st.checkbox(f"Yes, I am sure I want to delete building {sel_bldg} from the drawing", value=False, key="confirm_delete_building")
                if st.button(f"Delete Building {sel_bldg}", key=f"fpe_delete_bldg_{sel_bldg}", disabled=not confirm_db):
                    _try_fp(fp_state, lambda: (fpe.delete_building(plan, sel_bldg), f"Deleted building {sel_bldg}.", f"Deleted building {sel_bldg} from the drawing.", None), level="warning", clear_sel=True)

        with fm_col:
            st.markdown("##### Floors")
            if sel_bldg is None:
                st.info("Create a building first to add floors.")
            else:
                ex_fl = [int(fl.floor_number) for fl in bldg_map[sel_bldg].floors]
                with st.form(f"fpe_add_floor_form_{sel_bldg}"):
                    nf_n = int(st.number_input("Floor Number", min_value=-5, max_value=99, value=(max(ex_fl) + 1 if ex_fl else 1), step=1))
                    nf_w, nf_h, nf_g = _floor_dim_fields()
                    if st.form_submit_button("Add Floor", type="primary"):
                        _try_fp(fp_state, lambda: (fpe.create_floor(plan, sel_bldg, floor_number=nf_n, width=nf_w, height=nf_h, grid_size=nf_g), f"Added floor {nf_n} to {sel_bldg}.", f"Added floor {nf_n} to {sel_bldg}.", None))
                if cur_floor is not None and sel_floor is not None:
                    with st.form(f"fpe_update_floor_form_{sel_bldg}_{sel_floor}"):
                        st.caption(f"Update Active Floor {sel_floor}")
                        uf_w, uf_h, uf_g = _floor_dim_fields(cur_floor.width, cur_floor.height, cur_floor.grid_size)
                        if st.form_submit_button("Update Floor Canvas"):
                            _try_fp(fp_state, lambda: (fpe.update_floor(plan, sel_bldg, sel_floor, width=uf_w, height=uf_h, grid_size=uf_g), f"Updated floor {sel_floor} in {sel_bldg}.", f"Updated floor {sel_floor} dimensions/grid.", None))
                    confirm_df = st.checkbox(f"Yes, I am sure I want to delete Floor {sel_floor} from the drawing", value=False, key="confirm_delete_floor")
                    if st.button(f"Delete Floor {sel_floor}", key=f"fpe_delete_floor_{sel_bldg}_{sel_floor}", disabled=not confirm_df):
                        _try_fp(fp_state, lambda: (fpe.delete_floor(plan, sel_bldg, sel_floor), f"Deleted floor {sel_floor} from {sel_bldg}.", f"Deleted floor {sel_floor}.", None), level="warning", clear_sel=True)

        st.divider()
        rc1, rc2 = st.columns([3.5, 1.5])
        confirm_rst = rc1.checkbox("Yes, I am sure I want to reset this floor plan drawing to its starting layout", value=False, key="confirm_fpe_reset")
        if rc2.button("Reset Floor Plan", key="fpe_reset_btn", disabled=not confirm_rst, width="stretch"):
            st.session_state["fp_selected_item"] = None
            _commit_fp(fpe.reset_floorplan_editor(fp_state), "info", "Reset the floor plan drawing to its starting layout.")

    if cur_floor is None or sel_bldg is None or sel_floor is None:
        return

    sched_rids = sorted(r.room_id for r in schedule.rooms)
    sched_rset, link_opts = set(sched_rids), [""] + sched_rids
    r_sel_key, f_sel_key = f"fpe_edit_room_select_{sel_bldg}_{sel_floor}", f"fpe_edit_fixture_select_{sel_bldg}_{sel_floor}"
    r_ids_fl, fx_ids = [r.item_id for r in cur_floor.rooms], [f.fixture_id for f in cur_floor.fixtures]

    if sel_item != st.session_state.get("fpe_synced_selected_item"):
        if sel_item and sel_item[0] == "room" and sel_item[1] in r_ids_fl:
            st.session_state[r_sel_key] = sel_item[1]
        elif sel_item and sel_item[0] == "fixture" and sel_item[1] in fx_ids:
            st.session_state[f_sel_key] = sel_item[1]
        st.session_state["fpe_synced_selected_item"] = sel_item

    st.divider()
    t_ed_r, t_add_r, t_fx = st.tabs(["Edit Selected Room", "Add Room", "Fixtures (Add / Edit / Delete)"])

    with t_ed_r:
        if not cur_floor.rooms:
            st.info("No rooms on this floor yet. Switch to **Add Room** to create one.")
        else:
            r_map = {r.item_id: r for r in cur_floor.rooms}
            _ensure_option(r_sel_key, r_ids_fl)
            sr = r_map[st.selectbox("Select Room Item", options=r_ids_fl, key=r_sel_key, format_func=lambda iid: f"{r_map[iid].name} ({iid})" + (f" -> Linked: {r_map[iid].linked_room_id}" if r_map[iid].linked_room_id else " [Visual Only]"))]
            is_linked = bool(sr.linked_room_id and sr.linked_room_id in sched_rset)
            st.caption(f"Item ID: `{sr.item_id}` | Rotation: {sr.rotation}° | " + (f"Linked to schedule room `{sr.linked_room_id}`" if is_linked else "Visual Only (not linked to schedule)"))
            with st.form(f"fpe_edit_room_form_{sr.item_id}"):
                en, ec, et, ex, ey, ew, eh, el, es = _room_form_fields(name=sr.name, cap=sr.capacity, rtype=sr.room_type, x=sr.x, y=sr.y, w=sr.width, h=sr.height, link=sr.linked_room_id or "", link_opts=link_opts)
                if st.form_submit_button("Save Room Properties", type="primary"):
                    def _save_r() -> tuple[fpe.CustomFloorPlan, str, str, tuple[str, str]]:
                        u = fpe.move_room(plan, sel_bldg, sel_floor, sr.item_id, x=ex, y=ey, snap=es)
                        u = fpe.resize_room(u, sel_bldg, sel_floor, sr.item_id, width=ew, height=eh, snap=es)
                        u = fpe.update_room_properties(u, sel_bldg, sel_floor, sr.item_id, name=en, capacity=ec, room_type=et, linked_room_id=el or None)
                        return u, f"Updated room {sr.item_id} ({en}).", f"Updated room '{en}'.", ("room", sr.item_id)
                    _try_fp(fp_state, _save_r)

            a1, a2, a3 = st.columns(3)
            if a1.button("Rotate 90°", key=f"fpe_rotate_room_{sr.item_id}", width="stretch"):
                _try_fp(fp_state, lambda: (fpe.rotate_room(plan, sel_bldg, sel_floor, sr.item_id, degrees=90), f"Rotated room {sr.item_id} by 90 deg.", f"Rotated room {sr.name} by 90°.", ("room", sr.item_id)), level="info")
            if a2.button("Delete Room from Drawing", key=f"fpe_delete_room_{sr.item_id}", width="stretch"):
                _try_fp(fp_state, lambda: (fpe.delete_room(plan, sel_bldg, sel_floor, sr.item_id), f"Deleted visual room {sr.item_id}.", f"Removed room '{sr.name}' from the drawing (class schedules are untouched).", None), level="warning", clear_sel=True)
            if not is_linked and a3.button("Add Room to Working Schedule", key=f"fpe_promote_room_{sr.item_id}", type="primary", width="stretch"):
                try:
                    n_fp, n_wb, created = promote_floorplan_room_in_workbench(fp_state, wb_state, building_id=sel_bldg, floor_number=sel_floor, item_id=sr.item_id)
                    st.session_state["floorplan_editor_state"] = n_fp
                    st.session_state["fp_selected_item"] = ("room", sr.item_id)
                    _commit_wb(n_wb, "success", f"Added drawn room '{sr.name}' to the working schedule as `{created.room_id}`.")
                except ValueError as exc:
                    st.error(str(exc))
            st.caption("Safe: deleting only removes the box from this drawing; class schedules are untouched.")

    with t_add_r:
        st.markdown(f"##### Add Visual Room to {bldg_map[sel_bldg].name} Floor {sel_floor}")
        with st.form(f"fpe_add_room_form_{sel_bldg}_{sel_floor}"):
            an, ac, at, ax, ay, aw, ah, al, asnap = _room_form_fields(name="", cap=30, rtype=fpe.ROOM_TYPES[0], x=10.0, y=10.0, w=12.0, h=8.0, link="", link_opts=link_opts, step_xy=5.0, link_label="Link to Existing Schedule Room (optional)")
            if st.form_submit_button("Add Room", type="primary"):
                def _add_r() -> tuple[fpe.CustomFloorPlan, str, str, tuple[str, str]]:
                    u = fpe.add_room(plan, sel_bldg, sel_floor, name=an, x=ax, y=ay, width=aw, height=ah, capacity=ac, room_type=at, linked_room_id=al or None, snap=asnap)
                    ni = _find_floor(u, sel_bldg, sel_floor).rooms[-1]
                    return u, f"Added room {ni.item_id} ({ni.name}).", f"Added visual room '{ni.name}'.", ("room", ni.item_id)
                _try_fp(fp_state, _add_r)

    with t_fx:
        fa, fe = st.columns(2)
        with fa:
            st.markdown("##### Add Fixture")
            with st.form(f"fpe_add_fixture_form_{sel_bldg}_{sel_floor}"):
                fk, flbl, fx, fy, fw, fh, frot, fsnap = _fixture_form_fields(kind=fpe.FIXTURE_KINDS[0], label="North Corridor", x=10.0, y=55.0, w=16.0, h=5.0, rot=fpe.VALID_ROTATIONS[0], step_xy=5.0)
                if st.form_submit_button("Add Fixture", type="primary"):
                    def _add_fx() -> tuple[fpe.CustomFloorPlan, str, str, tuple[str, str]]:
                        u = fpe.add_fixture(plan, sel_bldg, sel_floor, kind=fk, label=flbl, x=fx, y=fy, width=fw, height=fh, rotation=frot, snap=fsnap)
                        nf = _find_floor(u, sel_bldg, sel_floor).fixtures[-1]
                        return u, f"Added {fk} fixture {nf.fixture_id}.", f"Added fixture '{nf.label}'.", ("fixture", nf.fixture_id)
                    _try_fp(fp_state, _add_fx)
        with fe:
            st.markdown("##### Edit / Delete Fixture")
            if not cur_floor.fixtures:
                st.info("No fixtures on this floor yet.")
            else:
                fx_map = {f.fixture_id: f for f in cur_floor.fixtures}
                _ensure_option(f_sel_key, fx_ids)
                sf = fx_map[st.selectbox("Select Fixture", options=fx_ids, key=f_sel_key, format_func=lambda fid: f"{fx_map[fid].label} [{fx_map[fid].kind}] ({fid})")]
                with st.form(f"fpe_edit_fixture_form_{sf.fixture_id}"):
                    ek, elbl, ex, ey, ew, eh, erot, esnap = _fixture_form_fields(kind=sf.kind, label=sf.label, x=sf.x, y=sf.y, w=sf.width, h=sf.height, rot=sf.rotation)
                    if st.form_submit_button("Update Fixture", type="primary"):
                        def _upd_fx() -> tuple[fpe.CustomFloorPlan, str, str, tuple[str, str]]:
                            u = fpe.move_fixture(plan, sel_bldg, sel_floor, sf.fixture_id, x=ex, y=ey, snap=esnap)
                            u = fpe.update_fixture(u, sel_bldg, sel_floor, sf.fixture_id, kind=ek, label=elbl, width=ew, height=eh, rotation=erot, snap=esnap)
                            return u, f"Updated fixture {sf.fixture_id}.", f"Updated fixture '{elbl}'.", ("fixture", sf.fixture_id)
                        _try_fp(fp_state, _upd_fx)
                if st.button(f"Delete Fixture {sf.fixture_id}", key=f"fpe_delete_fixture_{sf.fixture_id}", width="stretch"):
                    _try_fp(fp_state, lambda: (fpe.delete_fixture(plan, sel_bldg, sel_floor, sf.fixture_id), f"Deleted fixture {sf.fixture_id}.", f"Deleted fixture '{sf.label}'.", None), level="warning", clear_sel=True)


# ---------------------------------------------------------------------------
# Tabs 5-8: Errors, Utilization, Demand & Risk Scores, Before / After Optimizer
# ---------------------------------------------------------------------------

def _render_errors_tab(wb_state: WorkbenchState) -> None:
    schedule = wb_state.working_schedule
    st.subheader(f"Schedule Problems & Surgical Fixes — Semester {schedule.semester_id}")
    fixes = gov.build_surgical_fix_queue(schedule, max_fixes=12)
    if fixes:
        with st.expander(f"Smart Surgical Fix Queue ({len(fixes)} 1-Click Fixes Ready)", expanded=True):
            sh1, sh2 = st.columns([3.0, 1.9], vertical_alignment="center")
            sh1.caption("Fix urgent conflicts one at a time without reshuffling the rest of the schedule, or resolve all safe micro-fixes at once.")
            if sh2.button("Apply All Safe Fixes", key="surg_apply_all_btn", type="primary", width="stretch"):
                upd_all, s_info = gov.apply_all_safe_surgical_fixes(schedule)
                if s_info["applied_count"] > 0:
                    _commit_wb(apply_edit(wb_state, upd_all, s_info["message"], category="Surgical Fix"), "success", s_info["message"])
                else:
                    st.info("No additional safe single-step surgical fixes could reduce urgent errors further. Click Fix All Problems at the top for full CP-SAT optimization.")
            for idx, fx in enumerate(fixes[:8]):
                fc1, fc2 = st.columns([4.3, 1.4], vertical_alignment="center")
                fc1.markdown(
                    ux.render_action_card_html(
                        f"{fx['problem_title']} — {fx['section_id']}",
                        f"{fx['problem_summary']} → {fx['action_label']}",
                        badge=fx["fix_id"],
                        badge_tone="danger",
                    ),
                    unsafe_allow_html=True,
                )
                if fc2.button("Apply Fix", key=f"surg_fix_btn_{idx}_{fx['fix_id']}_{fx['section_id']}", type="primary", width="stretch"):
                    def _run_fx(fx: dict[str, Any] = fx) -> tuple[SemesterSchedule, str]:
                        return gov.apply_surgical_fix(schedule, fx)
                    try:
                        upd, note = _run_fx()
                        _commit_wb(apply_edit(wb_state, upd, note, category="Surgical Fix"), "success", note)
                    except ValueError as exc:
                        st.error(str(exc))

    plain_df = ux.build_plain_errors_dataframe(schedule)
    if plain_df.empty:
        st.success("All clear! There are no urgent problems or comfort warnings in this schedule.")
    else:
        c1, c2 = st.columns(2)
        urgs = list(dict.fromkeys(plain_df["Urgency"].tolist()))
        sel_u = c1.multiselect("Filter by Urgency", options=urgs, default=[], placeholder="All urgencies")
        probs = sorted(plain_df["Problem"].unique().tolist())
        sel_p = c2.multiselect("Filter by Problem Type", options=probs, default=[], placeholder="All problem types")
        eff_u = sel_u if sel_u else urgs
        eff_p = sel_p if sel_p else probs
        filt = plain_df[plain_df["Urgency"].isin(eff_u) & plain_df["Problem"].isin(eff_p)]
        st.caption(f"Showing {len(filt)} of {len(plain_df)} schedule items.")
        st.markdown(ux.render_html_table(filt, max_rows=200), unsafe_allow_html=True)
    if st.checkbox("Show Technical Codes (For IT)", value=False, key="errors_show_technical"):
        st.markdown(ux.render_html_table(build_errors_dataframe(schedule), max_rows=200), unsafe_allow_html=True)


def _render_utilization_tab(schedule: SemesterSchedule) -> None:
    st.subheader(f"Classroom Usage & Busiest Campus Hours — Semester {schedule.semester_id}")
    eff = anl.build_room_efficiency_scorecard(schedule)
    st.markdown(
        ux.render_kpi_strip_html([
            ("Avg Room Time Used", f"{eff['avg_time_util_pct']}%", "#0B6E6E"),
            ("Avg Seat Fill Rate", f"{eff['avg_seat_fill_pct']}%", "#1E7A56" if eff["avg_seat_fill_pct"] >= 65 else "#9A6300"),
            ("Oversized Classes", eff["oversized_total"], "#9A6300" if eff["oversized_total"] else "#1E7A56"),
            ("Idle Rooms", eff["idle_room_count"], "#626763"),
        ]),
        unsafe_allow_html=True,
    )
    util_fig, peak_fig = build_utilization_and_peak_figures(schedule)
    st.markdown("#### How Much Each Classroom Is Used")
    st.caption("Taller bars mean a room is used more hours each week.")
    _chart(util_fig)
    st.markdown("#### Busiest Days and Hours on Campus")
    st.caption("Darker boxes show the busiest times on campus.")
    _chart(peak_fig)
    if not eff["df"].empty:
        st.markdown("#### Room Efficiency Scorecard")
        disp_eff = eff["df"][["room_id", "building", "floor", "room_type", "capacity", "scheduled_hours", "time_util_pct", "avg_enrolled", "seat_fill_pct", "efficiency_grade"]].rename(columns={
            "room_id": "Room", "building": "Building", "floor": "Floor", "room_type": "Type", "capacity": "Seats",
            "scheduled_hours": "Hrs/Wk", "time_util_pct": "Time Used (%)", "avg_enrolled": "Avg Students",
            "seat_fill_pct": "Seat Fill (%)", "efficiency_grade": "Efficiency Grade",
        })
        st.markdown(ux.render_html_table(disp_eff), unsafe_allow_html=True)


def _render_exams_and_audit_tab(wb_state: WorkbenchState, role: str) -> None:
    schedule = wb_state.working_schedule
    tab_exam, tab_audit = st.tabs(["Final Exam Timetable Generator", "Audit Trail & Readiness Exports"])

    with tab_exam:
        st.subheader(f"Automated Final Exam Timetable — Semester {schedule.semester_id}")
        st.caption("Generate a conflict-free exam schedule guaranteeing zero student double-bookings and zero room overlaps across 3 daily exam blocks.")
        ec1, ec2, ec3 = st.columns([1.4, 1.2, 1.4], vertical_alignment="bottom")
        ex_start = ec1.date_input("Exam Week Start Date", value=date.today() + timedelta(days=7), key="exam_gen_start_date")
        ex_days = int(ec2.slider("Number of Exam Weekdays", min_value=3, max_value=10, value=5, key="exam_gen_num_days"))
        if ec3.button("Generate Exam Timetable", key="exam_gen_run_btn", type="primary", width="stretch"):
            st.session_state["last_exam_result"] = pln.generate_exam_timetable(schedule, exam_start_date=ex_start, num_days=ex_days)
        exam_res: pln.ExamScheduleResult | None = st.session_state.get("last_exam_result")
        if exam_res is None or exam_res.semester_id != schedule.semester_id:
            exam_res = pln.generate_exam_timetable(schedule, exam_start_date=ex_start, num_days=ex_days)
            st.session_state["last_exam_result"] = exam_res

        st.markdown(
            ux.render_kpi_strip_html([
                ("Scheduled Exams", len(exam_res.slots), "#0B6E6E"),
                ("Unscheduled", len(exam_res.unscheduled_section_ids), "#C24124" if exam_res.unscheduled_section_ids else "#1E7A56"),
                ("Student Overlaps", exam_res.student_conflict_count, "#C24124" if exam_res.student_conflict_count else "#1E7A56"),
                ("Room Overlaps", exam_res.room_conflict_count, "#C24124" if exam_res.room_conflict_count else "#1E7A56"),
                ("Students w/ 3+ Exams/Day", exam_res.students_with_heavy_exam_day, "#9A6300" if exam_res.students_with_heavy_exam_day else "#1E7A56"),
            ]),
            unsafe_allow_html=True,
        )
        eb1, eb2, eb3 = st.columns(3)
        if eb1.button("Publish Exams to Schedule Calendar", key="exam_publish_cal_btn", type="primary", width="stretch"):
            _, cur_evs = _ensure_calendar_state()
            sem_prefix = f"EVT-EXAM-{schedule.semester_id}-"
            kept = [ev for ev in cur_evs if not ev.event_id.startswith(sem_prefix)]
            new_evs = pln.exam_result_to_special_events(exam_res)
            st.session_state["calendar_special_events"] = [*kept, *new_evs]
            _flash_and_rerun("workbench_flash", "success", f"Published {len(new_evs)} final exam event(s) for Semester {schedule.semester_id} to the Schedule Calendar.")
        eb2.download_button("Download Exam CSV", data=pln.export_exam_timetable_csv(exam_res), file_name=f"semester_{schedule.semester_id}_final_exams.csv", mime="text/csv", key="exam_dl_csv_btn", width="stretch")
        eb3.download_button("Download Printable Exam Sheet (HTML)", data=pln.export_exam_timetable_html(exam_res), file_name=f"semester_{schedule.semester_id}_final_exams.html", mime="text/html", key="exam_dl_html_btn", width="stretch")
        if not exam_res.df.empty:
            st.markdown(ux.render_html_table(exam_res.df, max_rows=200), unsafe_allow_html=True)
        else:
            st.info("No sections available to schedule exams.")

    with tab_audit:
        st.subheader(f"Timestamped Audit Trail & Approval Log — Semester {schedule.semester_id}")
        persisted_aud, approvals = _ensure_governance()
        all_aud = [*persisted_aud, *wb_state.audit_entries]
        t_store = _ensure_teacher_ops(schedule)
        c_store = _ensure_campus_ops(schedule)
        pend_rm = sum(1 for r in c_store.classroom_requests if r.status == "pending")
        pend_mt = sum(1 for r in t_store.meeting_requests if r.status == "pending")
        readiness = _get_cached_readiness(schedule, pending_room_requests=pend_rm, pending_meeting_requests=pend_mt)

        ab1, ab2, ab3 = st.columns(3)
        if ab1.button("Save Audit & Approvals to Disk", key="gov_save_disk_btn", width="stretch"):
            saved_p = gov.save_governance_store(all_aud, approvals, _REPO_ROOT / gov.DEFAULT_GOVERNANCE_PATH)
            st.session_state["governance_persisted_audit"] = list(all_aud)
            st.session_state["workbench_state"] = replace(wb_state, audit_entries=[])
            _flash_and_rerun("workbench_flash", "success", f"Saved {len(all_aud)} audit entry(s) and {len(approvals)} approval(s) to {saved_p}.")
        ab2.download_button("Download Audit Log (CSV)", data=gov.export_audit_log_csv(all_aud), file_name=f"semester_{schedule.semester_id}_audit_log.csv", mime="text/csv", key="gov_dl_audit_csv", width="stretch")
        ab3.download_button(
            "Download Readiness & Sign-Off Report (HTML)",
            data=gov.export_readiness_signoff_html(schedule, readiness, approvals, all_aud),
            file_name=f"semester_{schedule.semester_id}_readiness_report.html",
            mime="text/html",
            key="gov_dl_readiness_html",
            width="stretch",
        )
        st.markdown(f"##### Audit Entries ({len(all_aud)})")
        if all_aud:
            aud_df = pd.DataFrame([
                {"Timestamp": e.timestamp, "Role": e.actor_role, "Category": e.category, "Summary": e.summary,
                 "Urgent": f"{e.hard_before} -> {e.hard_after}", "Warnings": f"{e.soft_before} -> {e.soft_after}"}
                for e in reversed(all_aud[-100:])
            ])
            st.markdown(ux.render_html_table(aud_df, max_rows=100), unsafe_allow_html=True)
        else:
            st.info("No edits recorded yet in this session.")
        st.markdown(f"##### Recorded Approvals ({len(approvals)})")
        if approvals:
            apr_df = pd.DataFrame([
                {"ID": a.approval_id, "Timestamp": a.approved_at, "Approver": f"{a.approver_name} ({a.approver_role})",
                 "Score": f"{a.readiness_score:.1f}%", "Schedule Hash": a.schedule_fingerprint, "Notes": a.notes or "-"}
                for a in reversed(approvals)
            ])
            st.markdown(ux.render_html_table(apr_df), unsafe_allow_html=True)
        else:
            st.caption("No formal publish sign-offs recorded yet. Go to Home & Fix → Publish Readiness & Sign-Off once urgent problems reach 0.")


def _render_ml_tab(wb_state: WorkbenchState, semesters: list[SemesterSchedule], seed: int) -> None:
    schedule = wb_state.working_schedule
    st.subheader(f"Upcoming Class Demand & Student Support — Semester {schedule.semester_id}")
    active_sems = _replace_active_semester(semesters, schedule)
    ml_key = (int(seed), tuple(id(s) for s in active_sems))
    try:
        if st.session_state.get("_ml_cache_key") != ml_key:
            st.session_state["_ml_cache_val"] = build_ml_risk_dataframes(active_sems, seed=seed)
            st.session_state["_ml_cache_key"] = ml_key
        demand_df, risk_df, ml_meta = st.session_state["_ml_cache_val"]
    except ValueError as exc:
        st.warning(f"Demand and advising forecasts are currently unavailable for this dataset: {exc}")
        return

    st.markdown("#### Classes Likely to Fill Up Next Semester")
    high_only = st.checkbox("Show likely full classes only", value=False, key="ml_high_only")
    shown_d = demand_df[demand_df["high_demand_risk"]] if high_only else demand_df
    if not shown_d.empty:
        st.markdown(ux.render_html_table(pd.DataFrame({
            "Course Code": shown_d["course_id"], "Course Name": shown_d["course_name"],
            "Expected Students": shown_d["predicted_enrollment"].round(1), "Room Capacity": shown_d["capacity"],
            "Expected Fullness (%)": (shown_d["predicted_utilization"] * 100.0).round(1),
            "Likely to Fill Up": shown_d["high_demand_risk"].map(lambda f: "Yes — Watch Seats" if f else "Comfortable"),
        })), unsafe_allow_html=True)
    else:
        st.info("No classes are currently forecasted to fill up.")

    with st.expander("Quick Action: Split a High-Demand Class", expanded=False):
        st.caption("Relieve overcrowding by splitting a high-demand class evenly into two balanced classes.")
        maps = _schedule_maps(schedule)
        hd_courses = set(demand_df.loc[demand_df["high_demand_risk"], "course_id"].tolist())
        hd_secs = [s.section_id for s in sorted(schedule.sections, key=lambda s: (-len(set(s.student_ids)), s.section_id)) if s.course_id in hd_courses and len(set(s.student_ids)) >= 2]
        if not hd_secs:
            st.info("No high-demand courses currently have a class with 2 or more students to split.")
        else:
            _ensure_option("ml_split_high_demand_sec_id", hd_secs)
            chosen_hd = st.selectbox("Choose a High-Demand Class to Split", options=hd_secs, format_func=maps.fmt_section, key="ml_split_high_demand_sec_id")
            if st.button("Split High-Demand Class", key="ml_split_high_demand_btn", type="primary"):
                _run_split_with_waitlist(wb_state, chosen_hd)

    st.markdown("#### Students Who May Need Advising Help")
    drivers = ml_meta.get("risk_feature_drivers", [])
    if drivers:
        drv_bars = [
            (f"{d['label']} ({d['direction']})", float(d["importance_pct"]), f"{d['importance_pct']:.0f}%", "#C24124" if d["direction"] == "Increases Risk" else "#1E7A56")
            for d in drivers[:5]
        ]
        st.markdown(ux.render_mini_bar_list_html("Top ML Student Risk Drivers (Explainable Model Weights)", drv_bars), unsafe_allow_html=True)
    rf1, rf2 = st.columns(2, vertical_alignment="bottom")
    irreg_only = rf1.checkbox("Show irregular students only", value=False, key="ml_irregular_only")
    min_risk = rf2.slider("Minimum concern level", min_value=0.0, max_value=1.0, value=0.0, step=0.05, key="ml_min_risk")
    shown_r = risk_df[risk_df["risk_score"] >= min_risk]
    if irreg_only:
        shown_r = shown_r[shown_r["is_irregular"]]
    st.caption(f"Showing {len(shown_r)} of {len(risk_df)} students ({int(risk_df['is_irregular'].sum())} irregular total).")
    if not shown_r.empty:
        st.markdown(ux.render_html_table(pd.DataFrame({
            "Student ID": shown_r["student_id"], "Priority": shown_r["risk_score"].apply(ux.format_risk_band),
            "Standing": shown_r["is_irregular"].map(lambda f: "Irregular" if f else "Regular"),
            "Concern Score": shown_r["risk_score"].round(2), "Total Units": shown_r["total_units"],
            "Urgent Issues": shown_r["hard_error_count"], "Minor Warnings": shown_r["soft_error_count"],
        }), max_rows=100), unsafe_allow_html=True)
    else:
        st.info("No students match the selected concern filter.")

    with st.expander("Model Accuracy Details (For IT)", expanded=False):
        st.caption(f"Trained on semesters {ml_meta['train_semesters']} -> evaluated on semester {ml_meta['test_semester']} (incorporating live edits).")
        dm, rm = ml_meta["demand_metrics"], ml_meta["risk_metrics"]
        _metric_row([("Demand MAE", f"{dm['mae']:.2f}"), ("Demand RMSE", f"{dm['rmse']:.2f}"), ("Demand R2", f"{dm['r2']:.3f}")])
        roc = rm.get("roc_auc")
        _metric_row([("Risk Precision", f"{rm['precision']:.3f}"), ("Risk Recall", f"{rm['recall']:.3f}"), ("Risk F1", f"{rm['f1']:.3f}"), ("Risk ROC-AUC", f"{roc:.3f}" if roc is not None else "N/A")])


def _render_optimizer_tab(wb_state: WorkbenchState, time_limit: float, seed: int) -> None:
    schedule = wb_state.working_schedule
    if wb_state.last_opt_result is None or wb_state.last_before_clean is None:
        st.markdown(
            "<div class='surface-card'>"
            "<div style='font-size:16px;font-weight:700;margin-bottom:4px;'>Before / After Optimization Summary</div>"
            "<div style='font-size:13.5px;opacity:0.85;'>Click <strong>Fix All Problems</strong> above to automatically resolve room overlaps, reassign missing teachers, switch irregular students into open conflict-free sections, and inspect every change side by side.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    st.subheader(f"What Automatic Fixing Improved — Semester {schedule.semester_id}")
    opt = wb_state.last_opt_result
    summary_df, changes_df = build_before_after_view(wb_state.last_before_clean, opt)
    switched = getattr(opt, "switched_irregular_sections", [])
    st.markdown(
        ux.render_kpi_strip_html([
            ("Status", "Completed" if opt.status in ("OPTIMAL", "FEASIBLE") else opt.status, "#1E7A56"),
            ("Solve Time", f"{opt.solve_time_seconds:.1f}s", "#0B6E6E"),
            ("Classes Moved", len(opt.moved_sections), "#0B6E6E"),
            ("Irregular Switches", len(switched), "#235669"),
            ("Teachers Reassigned", len(opt.reassigned_instructors), "#9A6300"),
            ("Roster Cleanups", len(opt.dropped_enrollments), "#626763"),
        ]),
        unsafe_allow_html=True,
    )
    if opt.unstaffable_sections:
        st.warning("Classes that still need a new teacher hired (no active teachers available): " + ", ".join(opt.unstaffable_sections))

    disp = summary_df.copy()
    disp["What Improved"] = disp["metric"].map(lambda m: ux.PLAIN_METRIC_LABELS.get(m, str(m).replace("_", " ").title()))
    table_sum = disp[["What Improved", "before", "after", "delta"]].rename(columns={"before": "Before", "after": "After", "delta": "Change"})
    st.markdown("#### Before vs After Summary")
    st.markdown(ux.render_html_table(table_sum), unsafe_allow_html=True)

    comp_fig = go.Figure(data=[
        go.Bar(name="Before", x=table_sum["What Improved"], y=table_sum["Before"], marker_color="#8A867A"),
        go.Bar(name="After", x=table_sum["What Improved"], y=table_sum["After"], marker_color="#0B6E6E"),
    ])
    comp_fig.update_layout(**_CHART_STYLE, title="What Automatic Fixing Improved (Before vs After)", barmode="group", xaxis_title="", yaxis_title="Count / Value", yaxis=dict(gridcolor="#E6E4DD"), margin=dict(l=40, r=20, t=50, b=80))
    _chart(comp_fig)

    st.markdown("#### List of Schedule Changes Made")
    if changes_df.empty:
        st.info("No class moves, teacher reassignments, or roster cleanups were needed.")
    else:
        c_types = sorted(changes_df["change_type"].unique().tolist())
        sel_t = st.multiselect("Show Change Types", options=c_types, default=c_types, format_func=lambda ct: _CHANGE_LABEL_MAP.get(ct, ct.replace("_", " ").title()), key="opt_change_type_filter")
        filt = changes_df[changes_df["change_type"].isin(sel_t)].copy()
        filt["change_type"] = filt["change_type"].map(lambda ct: _CHANGE_LABEL_MAP.get(ct, ct))
        st.markdown(ux.render_html_table(filt.rename(columns={"change_type": "Change Type", "section_id": "Class ID", "course_id": "Course", "before": "Before", "after": "After", "details": "Details"}), max_rows=200), unsafe_allow_html=True)

    if opt.reassigned_instructors:
        with st.expander(f"Replacement Teachers Assigned ({len(opt.reassigned_instructors)})", expanded=False):
            st.markdown(ux.render_html_table(pd.DataFrame(opt.reassigned_instructors)), unsafe_allow_html=True)
    if opt.dropped_enrollments:
        with st.expander(f"Roster Cleanups With Reason ({len(opt.dropped_enrollments)})", expanded=False):
            st.markdown(ux.render_html_table(pd.DataFrame([
                {"Student ID": i["student_id"], "Class ID": i["section_id"], "Course": i["course_id"],
                 "Reason": "Student was dropped" if i.get("reason") == "dropped_student" else "Missing prerequisite",
                 "Missing Prerequisites": i.get("missing_prereqs", "")}
                for i in opt.dropped_enrollments
            ])), unsafe_allow_html=True)

    rep_sugs = getattr(opt, "replacement_suggestions", [])
    if rep_sugs:
        st.markdown("#### Recommended Replacement Classes (For Students Removed Due to Missing Prerequisites)")
        st.caption("Click Enroll Student to place students removed for missing prerequisites into an eligible, conflict-free replacement class.")
        maps = _schedule_maps(schedule)
        enr_c: dict[str, set[str]] = {}
        enr_s: dict[str, set[str]] = {}
        for sec in schedule.sections:
            for sid in sec.student_ids:
                enr_c.setdefault(sid, set()).add(sec.course_id)
                enr_s.setdefault(sid, set()).add(sec.section_id)

        for e_idx, entry in enumerate(rep_sugs):
            stu_id, d_cid = entry["student_id"], entry["dropped_course_id"]
            d_name = maps.courses[d_cid].name if d_cid in maps.courses else d_cid
            stu_obj = maps.students.get(stu_id)
            st.markdown(f"##### {ux.format_student_friendly(stu_obj) if stu_obj else f'Student {stu_id}'} — Removed from {d_cid} ({d_name})")
            st.caption(f"Missing prerequisite(s): {', '.join(entry.get('missing_prereqs', [])) or 'unspecified'}")
            sugs = entry.get("suggestions", [])[:3]
            if not sugs:
                st.info("No open, conflict-free replacement classes with satisfied prerequisites are available right now.")
                continue
            stu_dropped = stu_obj is None or stu_obj.is_dropped
            for s_idx, sug in enumerate(sugs):
                already = sug["course_id"] in enr_c.get(stu_id, set()) or sug["section_id"] in enr_s.get(stu_id, set())
                bkey = f"opt_rep_enroll_{e_idx}_{stu_id}_{sug['section_id']}_{s_idx}"
                if _render_suggestion_row(sug, "Already enrolled" if already else "Enroll Student", bkey, disabled=(already or sug["section_id"] not in maps.sections or stu_dropped)) and not already:
                    note = f"Enrolled student {stu_id} into replacement class {sug['course_id']} ({sug['section_id']}) to replace {d_cid}."
                    _try_wb(wb_state, lambda stu_id=stu_id, sug=sug, note=note: (ir.apply_replacement_course(schedule, stu_id, sug["section_id"]), note))

# --- 4-Section Page Renderers & App Entry Point ---

def _render_home_section(wb_state: WorkbenchState, live: dict[str, Any], time_limit: float, seed: int) -> None:
    schedule = wb_state.working_schedule
    health = _render_health_banner(schedule)
    guided = health.get("guided_actions", [])
    if guided:
        st.markdown("##### Guided 1-Click Fixes")
        for col, act in zip(st.columns(len(guided)), guided):
            if col.button(f"{act['label']} ({act['count']})", key=f"guided_jump_{act['category']}", width="stretch"):
                _request_nav(act["section"], act["submode"])
                st.rerun()

    st.markdown(
        ux.render_kpi_strip_html([
            ("Urgent Problems", live["hard_error_count"], "#C24124" if live["hard_error_count"] else "#1E7A56"),
            ("Minor Warnings", live["soft_error_count"], "#9A6300" if live["soft_error_count"] else "#1E7A56"),
            ("Active Teachers", f"{live['active_instructors']} / {live['total_instructors']}", "#0B6E6E"),
            ("Dropped Students", live["dropped_students"], "#626763"),
            ("Locked Classes", live["pinned_sections"], "#235669"),
        ]),
        unsafe_allow_html=True,
    )

    t_opt, t_ready, t_snap, t_whatif = st.tabs([
        "Before / After & Fixes",
        "Readiness & Sign-Off",
        "Snapshots & Diff",
        "What-If Simulator",
    ])

    with t_opt:
        dark_now = bool(st.session_state.get("ui_dark_mode", False))
        t_st_h = _ensure_teacher_ops(schedule)
        c_st_h = _ensure_campus_ops(schedule)
        p_rm_h = sum(1 for r in c_st_h.classroom_requests if r.status == "pending")
        p_mt_h = sum(1 for r in t_st_h.meeting_requests if r.status == "pending")
        rd_h = _get_cached_readiness(schedule, pending_room_requests=p_rm_h, pending_meeting_requests=p_mt_h)
        wl_h = anl.analyze_teacher_workloads(schedule)
        eff_h = anl.build_room_efficiency_scorecard(schedule)

        gauge_html = ux.render_readiness_gauge_svg(rd_h["readiness_score"], rd_h["status_label"], rd_h["passed_count"], rd_h["total_gates"], dark_mode=dark_now)
        dept_bars: list[tuple[str, float, str, str]] = []
        if not wl_h["df"].empty:
            for dname, grp in wl_h["df"].groupby("department", sort=True):
                avg_d = float(grp["weekly_hours"].mean())
                dept_bars.append((str(dname), min(100.0, avg_d / 12.0 * 100.0), f"{avg_d:.1f}h avg", "#9A6300" if avg_d > 10 else "#0B6E6E"))
        dept_html = ux.render_mini_bar_list_html(f"Faculty Load by Dept (Equity {wl_h['equity_score']:.0f}%)", dept_bars)
        bldg_bars: list[tuple[str, float, str, str]] = []
        if not eff_h["building_df"].empty:
            for _, row in eff_h["building_df"].iterrows():
                sf = float(row["Avg Seat Fill (%)"])
                bldg_bars.append((str(row["Building"]), min(100.0, sf), f"{sf:.0f}% fill · {row['Rooms']} rms", "#C24124" if sf > 100 else ("#1E7A56" if sf >= 60 else "#0B6E6E")))
        bldg_html = ux.render_mini_bar_list_html("Building Seat-Fill Efficiency", bldg_bars)
        st.markdown(f"<div class='ux-pulse-grid'>{gauge_html}{dept_html}{bldg_html}</div>", unsafe_allow_html=True)

        ap1, ap2 = st.columns([3.4, 1.8], vertical_alignment="center")
        ap1.caption("**Smart Auto-Pilot** resolves all conflicts with CP-SAT, balances faculty workloads, and right-sizes rooms in one undoable click.")
        if ap2.button("Run Smart Auto-Pilot (1-Click)", key="home_smart_autopilot_btn", type="primary", width="stretch"):
            try:
                with st.spinner("Running Smart Auto-Pilot (CP-SAT repair + faculty rebalance + room right-sizing)..."):
                    ap_res = gov.run_smart_autopilot(schedule, time_limit_seconds=time_limit, seed=seed)
                new_wb = apply_edit(wb_state, ap_res["optimized_schedule"], ap_res["summary"], category="Auto-Pilot")
                new_wb = replace(new_wb, last_before_clean=copy.deepcopy(schedule), last_opt_result=ap_res["opt_result"])
                _commit_wb(new_wb, "success", ap_res["summary"])
            except ValueError as exc:
                st.error(f"Smart Auto-Pilot could not complete: {exc}")

        with st.expander("Quick Start Guide (3 Steps)", expanded=False):
            st.markdown(
                "1. **Review the Health Card & Executive Pulse above** to see urgent conflicts, readiness score, faculty balance, and building fill.\n"
                "2. **Click Run Smart Auto-Pilot** (or **Fix All Problems**) to resolve overlaps, balance teacher loads, and right-size rooms safely.\n"
                "3. **Click Undo or Redo** anytime to step backward or forward — original school files are never overwritten."
            )
        _render_optimizer_tab(wb_state, time_limit, seed)

    with t_ready:
        t_store = _ensure_teacher_ops(schedule)
        c_store = _ensure_campus_ops(schedule)
        pend_rm = sum(1 for r in c_store.classroom_requests if r.status == "pending")
        pend_mt = sum(1 for r in t_store.meeting_requests if r.status == "pending")
        readiness = _get_cached_readiness(schedule, pending_room_requests=pend_rm, pending_meeting_requests=pend_mt)
        r_tone = "green" if readiness["all_passed"] else ("amber" if readiness["can_publish"] else "danger")
        st.markdown(
            ux.render_progress_bar_html(
                f"Publish Readiness Gate — {readiness['status_label']}",
                readiness["readiness_score"],
                subtitle=f"{readiness['passed_count']} of {readiness['total_gates']} gates passed · Schedule fingerprint: {readiness['fingerprint']}",
                tone=r_tone,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(ux.render_readiness_gates_html(readiness), unsafe_allow_html=True)

        persisted_aud, approvals = _ensure_governance()
        all_aud = [*persisted_aud, *wb_state.audit_entries]
        st.markdown("##### Record Formal Approval Sign-Off")
        if not readiness["can_publish"]:
            st.warning(f"Sign-off is locked until {readiness['critical_failed']} critical readiness gate(s) pass. Click **Fix All Problems** above or resolve items in **Reports & Export → Problems & Fixes**.")
        with st.form("home_signoff_form"):
            sc1, sc2 = st.columns([1.4, 2.6])
            ap_name = sc1.text_input("Approver Name", value="Dean / Registrar")
            ap_notes = sc2.text_input("Sign-Off Notes", value="Verified conflict-free schedule ready for publication.")
            if st.form_submit_button("Sign Off & Stamp Schedule", type="primary", disabled=not readiness["can_publish"]):
                try:
                    rec = gov.record_approval_signoff(
                        schedule, ap_name, approver_role="Administrator", notes=ap_notes,
                        pending_room_requests=pend_rm, pending_meeting_requests=pend_mt, existing_approvals=approvals,
                    )
                    new_aprs = [*approvals, rec]
                    st.session_state["governance_approvals"] = new_aprs
                    st.session_state["governance_persisted_audit"] = list(all_aud)
                    st.session_state["workbench_state"] = replace(wb_state, audit_entries=[])
                    gov.save_governance_store(all_aud, new_aprs, cfg.get_ops_dir() / gov.DEFAULT_GOVERNANCE_PATH.name)
                    _flash_and_rerun("workbench_flash", "success", f"Recorded official sign-off {rec.approval_id} by {rec.approver_name} (hash {rec.schedule_fingerprint}).")
                except ValueError as exc:
                    st.error(str(exc))

        st.download_button(
            "Download Readiness & Audit Sign-Off Report (HTML)",
            data=gov.export_readiness_signoff_html(schedule, readiness, approvals, all_aud),
            file_name=f"semester_{schedule.semester_id}_readiness_signoff.html",
            mime="text/html",
            key="home_dl_readiness_html",
        )

    with t_snap:
        st.markdown("#### Named Schedule Snapshots & Version Diff")
        st.caption("Save named drafts, restore any saved version with Undo protection, and compare two schedules side by side.")
        snaps = _ensure_snapshots()
        with st.form("snap_create_form"):
            sn1, sn2 = st.columns([1.5, 2.5])
            sn_name = sn1.text_input("Snapshot Name", value=f"Draft Sem {schedule.semester_id} ({len(snaps) + 1})")
            sn_notes = sn2.text_input("Notes (optional)", value="")
            if st.form_submit_button("Save Snapshot", type="primary"):
                try:
                    new_snap = pln.create_snapshot(schedule, sn_name, notes=sn_notes, existing_ids={s.snapshot_id for s in snaps})
                    upd_snaps = [*snaps, new_snap]
                    st.session_state["schedule_snapshots"] = upd_snaps
                    pln.save_snapshots(upd_snaps, _REPO_ROOT / pln.DEFAULT_SNAPSHOTS_PATH)
                    _flash_and_rerun("workbench_flash", "success", f"Saved snapshot '{new_snap.name}' ({new_snap.snapshot_id}).")
                except ValueError as exc:
                    st.error(str(exc))

        if not snaps:
            st.info("No saved snapshots yet. Save your first snapshot above to compare drafts over time.")
        else:
            st.markdown(ux.render_html_table(pd.DataFrame([
                {"ID": s.snapshot_id, "Name": s.name, "Sem": s.semester_id, "Saved At": s.created_at,
                 "Urgent": s.hard_error_count, "Warnings": s.soft_error_count, "Classes": s.section_count, "Notes": s.notes or "-"}
                for s in reversed(snaps)
            ])), unsafe_allow_html=True)

            snap_map = {s.snapshot_id: s for s in snaps}
            snap_ids = list(snap_map)
            _ensure_option("snap_action_id", snap_ids)
            sa1, sa2, sa3 = st.columns([2.6, 1.2, 1.0], vertical_alignment="bottom")
            chosen_sid = sa1.selectbox("Choose Snapshot", options=snap_ids, format_func=lambda sid: f"{snap_map[sid].name} ({sid})", key="snap_action_id")
            if sa2.button("Restore Snapshot", key="snap_restore_btn", type="primary", width="stretch"):
                target_snap = snap_map[chosen_sid]
                if int(target_snap.semester_id) != int(schedule.semester_id):
                    st.warning(f"Snapshot '{target_snap.name}' belongs to Semester {target_snap.semester_id}. Switch to Semester {target_snap.semester_id} in the sidebar before restoring it.")
                else:
                    _commit_wb(apply_edit(wb_state, target_snap.to_schedule(), f"Restored snapshot '{target_snap.name}' ({chosen_sid}).", category="Snapshot"), "info", f"Restored snapshot '{target_snap.name}'.")
            if sa3.button("Delete", key="snap_delete_btn", width="stretch"):
                rem = [s for s in snaps if s.snapshot_id != chosen_sid]
                st.session_state["schedule_snapshots"] = rem
                pln.save_snapshots(rem, _REPO_ROOT / pln.DEFAULT_SNAPSHOTS_PATH)
                _flash_and_rerun("workbench_flash", "warning", f"Deleted snapshot {chosen_sid}.")

            st.divider()
            st.markdown("##### Compare Two Schedule Versions (Visual Diff)")
            cmp_opts = ["__LIVE__", "__BASE__", *snap_ids]
            cmp_lbl = lambda k: "Current Live Working Schedule" if k == "__LIVE__" else ("Original Semester Base" if k == "__BASE__" else f"{snap_map[k].name} ({k})")
            dc1, dc2 = st.columns(2)
            key_a = dc1.selectbox("Version A (Before)", options=cmp_opts, index=min(2, len(cmp_opts) - 1), format_func=cmp_lbl, key="snap_cmp_a")
            key_b = dc2.selectbox("Version B (After)", options=cmp_opts, index=0, format_func=cmp_lbl, key="snap_cmp_b")
            sch_a = schedule if key_a == "__LIVE__" else (wb_state.base_schedule if key_a == "__BASE__" else snap_map[key_a].to_schedule())
            sch_b = schedule if key_b == "__LIVE__" else (wb_state.base_schedule if key_b == "__BASE__" else snap_map[key_b].to_schedule())
            diff = pln.compare_schedules_diff(sch_a, sch_b, label_a=cmp_lbl(key_a), label_b=cmp_lbl(key_b))
            st.markdown(
                ux.render_kpi_strip_html([
                    ("Classes Added", diff["added_count"], "#1E7A56"),
                    ("Classes Removed", diff["removed_count"], "#C24124"),
                    ("Classes Changed", diff["modified_count"], "#0B6E6E"),
                    ("Urgent Delta", f"{diff['hard_delta']:+d}", "#1E7A56" if diff["hard_delta"] <= 0 else "#C24124"),
                ]),
                unsafe_allow_html=True,
            )
            st.markdown(ux.render_html_table(diff["metrics_df"]), unsafe_allow_html=True)
            if not diff["changes_df"].empty:
                st.markdown(ux.render_html_table(diff["changes_df"], max_rows=100), unsafe_allow_html=True)
            else:
                st.success("These two schedule versions are identical.")

    with t_whatif:
        st.markdown("#### Interactive 'What-If' Disruption & Emergency Simulator")
        st.caption("Test emergency scenarios safely on a sandbox copy. Your live schedule is never altered unless you click Apply Simulation.")
        maps = _schedule_maps(schedule)
        sc_type = st.radio(
            "Scenario Type",
            options=["Building / Floor Closure", "Teacher Absences", "Enrollment Surge", "Weekday Suspension"],
            horizontal=True,
            key="whatif_scenario_type",
        )
        sim_res: dict[str, Any] | None = None
        if sc_type == "Building / Floor Closure":
            wc1, wc2, wc3 = st.columns([1.4, 1.4, 1.2], vertical_alignment="bottom")
            wb_b = wc1.selectbox("Building to Close", options=maps.buildings or ["Bldg-A"], key="whatif_bldg")
            b_floors = sorted({int(r.floor) for r in schedule.rooms if r.building == wb_b})
            wb_f = wc2.selectbox("Scope", options=["All Floors", *[f"Floor {f}" for f in b_floors]], key="whatif_floor")
            if wc3.button("Run Simulation", key="whatif_run_closure", type="primary", width="stretch"):
                fl_num = None if wb_f == "All Floors" else int(wb_f.split()[-1])
                st.session_state["last_whatif_res"] = pln.simulate_building_closure(schedule, wb_b, floor=fl_num)
        elif sc_type == "Teacher Absences":
            active_i = [i.instructor_id for i in schedule.instructors if i.is_active]
            wc1, wc2 = st.columns([3.2, 1.2], vertical_alignment="bottom")
            abs_ids = wc1.multiselect("Select Absent Teachers", options=active_i, default=active_i[:2], format_func=maps.fmt_inst, key="whatif_absent_teachers")
            if wc2.button("Run Simulation", key="whatif_run_abs", type="primary", disabled=not abs_ids, width="stretch"):
                st.session_state["last_whatif_res"] = pln.simulate_teacher_absences(schedule, abs_ids)
        elif sc_type == "Enrollment Surge":
            wc1, wc2, wc3 = st.columns([2.2, 1.2, 1.2], vertical_alignment="bottom")
            sg_courses = wc1.multiselect("Courses With Surge (empty = all)", options=maps.course_ids, default=maps.course_ids[:3], format_func=maps.fmt_course, key="whatif_surge_courses")
            sg_pct = int(wc2.slider("Surge (%)", min_value=10, max_value=50, value=25, step=5, key="whatif_surge_pct"))
            if wc3.button("Run Simulation", key="whatif_run_surge", type="primary", width="stretch"):
                st.session_state["last_whatif_res"] = pln.simulate_enrollment_surge(schedule, sg_courses, surge_pct=sg_pct)
        else:
            wc1, wc2 = st.columns([2.2, 1.2], vertical_alignment="bottom")
            susp_day = wc1.selectbox("Weekday to Suspend", options=list(DAYS), key="whatif_susp_day")
            if wc2.button("Run Simulation", key="whatif_run_susp", type="primary", width="stretch"):
                st.session_state["last_whatif_res"] = pln.simulate_day_suspension(schedule, susp_day)

        sim_res = st.session_state.get("last_whatif_res")
        if isinstance(sim_res, dict):
            st.info(f"**{sim_res['scenario_title']}** — {sim_res['summary']}")
            st.markdown(
                ux.render_kpi_strip_html([
                    ("Impacted Classes", sim_res["impacted_sections_count"], "#0B6E6E"),
                    ("Impacted Students", sim_res["impacted_students_count"], "#181A19"),
                    ("Auto-Recovered", sim_res["auto_resolved_count"], "#1E7A56"),
                    ("Needs Manual Action", sim_res["unresolved_count"], "#C24124" if sim_res["unresolved_count"] else "#1E7A56"),
                    ("Urgent Before -> After", f"{sim_res['before_hard_errors']} -> {sim_res['after_hard_errors']}", "#9A6300"),
                ]),
                unsafe_allow_html=True,
            )
            if not sim_res["plan_df"].empty:
                st.markdown(ux.render_html_table(sim_res["plan_df"], max_rows=100), unsafe_allow_html=True)
            if st.button("Apply Simulated Recovery Plan to Live Schedule", key="whatif_apply_live_btn", type="primary"):
                _commit_wb(
                    apply_edit(wb_state, sim_res["proposed_schedule"], f"Applied What-If recovery: {sim_res['scenario_title']}.", category="What-If"),
                    "warning",
                    f"Applied {sim_res['scenario_title']} to the working schedule (Undo available).",
                )


def _render_schedules_section(wb_state: WorkbenchState, role: str = "Administrator", viewer_inst_id: str | None = None) -> None:
    modes = list(allowed_schedules_modes_for_role(role))
    _ensure_option("schedules_mode", modes)
    mode = st.radio("Schedules Mode", modes, key="schedules_mode", horizontal=True, label_visibility="collapsed")
    if mode == "Calendar View":
        _render_calendar_tab(wb_state)
        return
    if mode == "Teacher Availability":
        _render_teacher_availability_view(wb_state, role, viewer_inst_id)
        return
    maps = _schedule_maps(wb_state.working_schedule)
    {"Manage Classes": _render_mb_classes_subtab, "Manage Students": _render_mb_students_subtab, "Manage Teachers": _render_mb_teachers_subtab}[mode](wb_state, maps)
    _render_recent_changes_expander(wb_state)

def _render_campus_map_section(wb_state: WorkbenchState, role: str = "Administrator", viewer_inst_id: str | None = None) -> None:
    schedule = wb_state.working_schedule
    map_modes = list(allowed_campus_map_modes_for_role(role))
    _ensure_option("campus_map_mode", map_modes)
    map_mode = st.radio("Campus Map Mode", map_modes, key="campus_map_mode", horizontal=True, label_visibility="collapsed")
    bldg_floors = cmap.list_campus_buildings_and_floors(schedule)
    fp_state = _ensure_floorplan_editor_state(schedule) if map_mode == "Edit Floor Layout" else None

    focus = st.session_state.get("floorplan_focus_target")
    if isinstance(focus, dict) and st.session_state.get("fp_applied_focus_target") != focus:
        if focus.get("building") in bldg_floors:
            st.session_state["fp_building"] = focus["building"]
            tf = int(focus.get("floor", bldg_floors[focus["building"]][0]))
            if tf in bldg_floors[focus["building"]]:
                st.session_state["fp_floor"] = tf
        if focus.get("day") in DAYS:
            st.session_state["fp_day"] = focus["day"]
        if focus.get("event_date"):
            try:
                st.session_state["fp_date"] = date.fromisoformat(str(focus["event_date"]))
            except ValueError:
                pass
        if focus.get("hour") is not None and int(focus["hour"]) in HOURS:
            st.session_state["fp_hour"] = int(focus["hour"])
            st.session_state["fp_time_min"] = int(focus.get("time_min", int(focus["hour"]) * 60))
        if focus.get("room_id") in {r.room_id for r in schedule.rooms}:
            st.session_state["fp_inspected_room"] = focus["room_id"]
        st.session_state["fp_applied_focus_target"] = copy.deepcopy(focus)

    is_3d = map_mode == "3D Campus View"
    is_live = map_mode == "View Live Schedule"
    if (is_live or is_3d) and not bldg_floors:
        st.info("No rooms are configured in this semester.")
        return

    if is_3d:
        td1, td2 = st.columns([1.4, 3.2])
        sel_day = td1.selectbox("Day of Week", options=list(DAYS), key="fp_day")
        st.session_state.setdefault("fp_time_min", int(st.session_state.get("fp_hour", HOURS[0])) * 60)
        sel_min = int(td2.select_slider(
            "Time Slider (5-min steps)",
            options=list(range(HOURS[0] * 60, (HOURS[-1] + 1) * 60, 5)),
            format_func=tav.format_minutes_12h,
            key="fp_time_min",
        ))
        st.session_state["fp_hour"] = min(HOURS[-1], max(HOURS[0], sel_min // 60))
        anchor_date = st.session_state.get("fp_date") or _default_weekday_date()
        sel_date = _date_for_day_in_week(anchor_date, sel_day)
        st.session_state["fp_date"] = sel_date
        _render_campus_3d_view(
            wb_state,
            bldg_floors,
            sel_day=sel_day,
            sel_min=sel_min,
            sel_date=sel_date,
            role=role,
            viewer_inst_id=viewer_inst_id,
        )
        return

    bldg_map = {} if is_live else {b.building_id: b for b in fp_state.plan.buildings}
    bldg_ids = list(bldg_floors) if is_live else list(bldg_map)
    sel_bldg: str | None = None
    sel_floor: int | None = None
    c1, c3, c4 = st.columns([1.4, 1.3, 2.4])
    if bldg_ids:
        _ensure_option("fp_building", bldg_ids)
        fmt_b = (lambda bid: bid) if is_live else (lambda bid: f"{bldg_map[bid].name} ({bid})")
        sel_bldg = c1.selectbox("Building", options=bldg_ids, format_func=fmt_b, key="fp_building")
        fl_nums = bldg_floors[sel_bldg] if is_live else sorted(int(fl.floor_number) for fl in bldg_map[sel_bldg].floors)
    else:
        c1.info("No buildings yet.")
        fl_nums = []
    sel_day = c3.selectbox("Day of Week", options=list(DAYS), key="fp_day")
    if is_live:
        st.session_state.setdefault("fp_time_min", int(st.session_state.get("fp_hour", HOURS[0])) * 60)
        sel_min = int(c4.select_slider(
            "Time Slider (5-min steps)",
            options=list(range(HOURS[0] * 60, (HOURS[-1] + 1) * 60, 5)),
            format_func=tav.format_minutes_12h,
            key="fp_time_min",
        ))
        sel_hour = min(HOURS[-1], max(HOURS[0], sel_min // 60))
        st.session_state["fp_hour"] = sel_hour
    else:
        sel_min = None
        sel_hour = int(c4.selectbox("Time", options=list(HOURS), format_func=lambda h: ux.format_time_range_12h(h, h + 1), key="fp_hour"))

    if fl_nums:
        if "fp_floor" not in st.session_state or st.session_state.get("fp_floor") not in fl_nums:
            st.session_state["fp_floor"] = 1 if 1 in fl_nums else fl_nums[0]
        sel_floor = int(st.radio(
            "Floor Level",
            options=fl_nums,
            format_func=fpe.format_floor_label,
            horizontal=True,
            key="fp_floor",
        ))
    else:
        st.info("No floors configured yet for this building.")

    if is_live:
        anchor_date = st.session_state.get("fp_date") or _default_weekday_date()
        sel_date = _date_for_day_in_week(anchor_date, sel_day)
        st.session_state["fp_date"] = sel_date
        if sel_bldg is not None and sel_floor is not None:
            _render_floor_plan_view(
                wb_state, bldg_floors, sel_bldg, sel_floor, sel_day, sel_hour,
                sel_min=sel_min, sel_date=sel_date, role=role, viewer_inst_id=viewer_inst_id,
            )
    else:
        if fp_state is not None:
            _render_floorplan_editor_view(wb_state, fp_state, sel_bldg, sel_floor, sel_day, sel_hour)


def _render_reports_section(wb_state: WorkbenchState, semesters: list[SemesterSchedule], seed: int, role: str = "Administrator") -> None:
    schedule = wb_state.working_schedule
    _ensure_option("reports_mode", list(_REPORTS_MODES))
    mode = st.radio("Reports Mode", list(_REPORTS_MODES), key="reports_mode", horizontal=True, label_visibility="collapsed")
    {
        "Problems & Fixes": lambda: _render_errors_tab(wb_state),
        "Room Use & Busy Hours": lambda: _render_utilization_tab(schedule),
        "Demand & Advising": lambda: _render_ml_tab(wb_state, semesters, seed),
        "Exams & Audit": lambda: _render_exams_and_audit_tab(wb_state, role),
        "Import, Print & Export": lambda: _render_mb_io_subtab(wb_state, _schedule_maps(schedule)),
    }[mode]()

def main() -> None:
    st.set_page_config(page_title="School Schedule Manager", layout="wide")
    _apply_pending_nav()

    with st.sidebar:
        st.markdown(
            "<div class='sb-brand'><div class='sb-brand-mark'>S</div>"
            "<div><div class='sb-brand-title'>Schedule Manager</div><div class='sb-brand-sub'>Academic Operations</div></div></div>",
            unsafe_allow_html=True,
        )
        nav_slot = st.container()
        st.markdown("<div class='sb-section-lbl'>Semester &amp; Access</div>", unsafe_allow_html=True)
        requested_role = str(st.selectbox("View As Role", list(tav.USER_ROLES), index=0, key="ui_user_role"))
        role_slot = st.container()
        user_role = requested_role
        if requested_role == "Administrator" and cfg.get_admin_passcode():
            if not st.session_state.get("_admin_unlocked", False):
                pass_val = role_slot.text_input("Admin Passcode", type="password", placeholder="Enter passcode...", key="ui_admin_passcode_input")
                if role_slot.button("Unlock Admin", key="ui_admin_unlock_btn", type="primary", width="stretch"):
                    if cfg.verify_admin_passcode(pass_val):
                        st.session_state["_admin_unlocked"] = True
                        st.rerun()
                    else:
                        role_slot.error("Incorrect passcode.")
                role_slot.caption("Read-only Student mode is active until Admin unlocks.")
                user_role = "Student"
            else:
                if role_slot.button("Lock Admin Session", key="ui_admin_lock_btn", width="stretch"):
                    st.session_state["_admin_unlocked"] = False
                    st.rerun()
        st.session_state["_effective_user_role"] = user_role

        top_sb = st.container()
        st.markdown("<div class='sb-section-lbl'>Appearance</div>", unsafe_allow_html=True)
        dark_mode = st.toggle("Dark Mode (Carbon Studio)", value=False, key="ui_dark_mode")
        st.markdown(ux.get_admin_css(dark_mode), unsafe_allow_html=True)

        data_dir_str = str(cfg.get_data_dir())
        time_limit = 10.0
        reset_clicked = False
        if user_role == "Administrator":
            adv_exp = st.expander("Advanced / IT Settings", expanded=False)
            with adv_exp:
                data_src = st.radio("Data Source", options=["Saved School Files (data/)", "Generate Test Cohort"], index=0, key="adv_data_source")
                if data_src == "Saved School Files (data/)":
                    src_key = "saved"
                    bundle = _load_saved_bundle(data_dir_str)
                    seed, n_sem, n_stu = int(bundle.seed), len(bundle.dirty_semesters), len(bundle.dirty_semesters[0].students)
                    irreg_ratio = sum(1 for s in bundle.dirty_semesters[0].students if s.is_irregular) / max(1, n_stu)
                    st.caption(f"Seed {seed} · {n_sem} semesters · {n_stu} students.")
                else:
                    src_key = "synthetic"
                    seed = int(st.number_input("Random Seed", min_value=1, max_value=99999, value=42))
                    n_sem = int(st.slider("Semesters", min_value=6, max_value=8, value=6))
                    n_stu = int(st.slider("Student Count", min_value=100, max_value=400, value=200, step=50))
                    irreg_ratio = float(st.slider("Irregular Student Share", min_value=0.10, max_value=0.40, value=0.20, step=0.05))
                    bundle = _generate_cohort_bundle(seed, n_sem, n_stu, irreg_ratio)
                time_limit = float(st.slider("Optimizer Time Limit (seconds)", min_value=2.0, max_value=20.0, value=10.0, step=1.0, key="adv_optimizer_time_limit"))
        else:
            src_key = "saved"
            bundle = _load_saved_bundle(data_dir_str)
            seed, n_sem, n_stu = int(bundle.seed), len(bundle.dirty_semesters), len(bundle.dirty_semesters[0].students)
            irreg_ratio = sum(1 for s in bundle.dirty_semesters[0].students if s.is_irregular) / max(1, n_stu)

        with top_sb:
            sem_ids = [s.semester_id for s in bundle.dirty_semesters]
            latest_sem = max(sem_ids)
            sel_sem = st.selectbox("Semester", options=sem_ids, index=len(sem_ids) - 1, format_func=lambda sid: f"Sem {sid} · Current" if sid == latest_sem else f"Semester {sid}", key="sidebar_semester")
            if user_role == "Administrator":
                sched_copy = st.radio("Schedule Copy", options=["Working Draft (Has Issues to Fix)", "Clean Reference Copy"], index=0, key="sidebar_schedule_copy")
                st.caption("Safe mode: original files are never modified.")
            else:
                sched_copy = "Working Draft (Has Issues to Fix)"

        variant = "Dirty" if sched_copy.startswith("Working Draft") else "Clean"
        semesters = bundle.dirty_semesters if variant == "Dirty" else bundle.clean_semesters
        base_schedule = semesters[sem_ids.index(sel_sem)]
        ctx_key = (src_key, variant, int(sel_sem), int(seed), int(n_sem), int(n_stu), round(float(irreg_ratio), 4))
        if "workbench_state" not in st.session_state or st.session_state.get("workbench_context_key") != ctx_key:
            st.session_state["workbench_state"] = create_workbench_state(base_schedule)
            st.session_state["workbench_context_key"] = ctx_key
            st.session_state["student_waitlist"] = []
        st.session_state.setdefault("student_waitlist", [])
        wb_state: WorkbenchState = st.session_state["workbench_state"]

        # Classroom door QR deep-link (?room=<room_id>) resolved before nav widget renders
        raw_qr_room = st.query_params.get("room")
        if isinstance(raw_qr_room, list):
            raw_qr_room = raw_qr_room[0] if raw_qr_room else None
        if raw_qr_room and str(raw_qr_room).strip().lower() != str(st.session_state.get("_applied_qr_room") or "").lower():
            qr_target = apply_room_query_param(wb_state.working_schedule, str(raw_qr_room))
            if qr_target is not None:
                st.session_state["_applied_qr_room"] = qr_target["room_id"]
                st.session_state["active_section"] = "Campus Map"
                st.session_state["campus_map_mode"] = "View Live Schedule"
                st.session_state["fp_building"] = qr_target["building"]
                st.session_state["fp_floor"] = int(qr_target["floor"])
                st.session_state["fp_inspected_room"] = qr_target["room_id"]
                st.session_state["cm_qr_banner"] = f"Opened Room {qr_target['room_id']} ({qr_target['building']}, Floor {qr_target['floor']}) from classroom door QR link."

        with nav_slot:
            st.markdown("<div class='sb-section-lbl' style='margin-top:2px;'>Workspace</div>", unsafe_allow_html=True)
            nav_sections = list(allowed_sections_for_role(user_role))
            _ensure_option("active_section", nav_sections)
            active_section = st.radio("Section", nav_sections, key="active_section", label_visibility="collapsed")

        viewer_inst_id: str | None = None
        if user_role == "Teacher":
            active_insts = sorted([i for i in wb_state.working_schedule.instructors if i.is_active], key=lambda i: i.name)
            inst_opts = [i.instructor_id for i in active_insts]
            inst_map = {i.instructor_id: i for i in active_insts}
            if inst_opts:
                _ensure_option("ui_teacher_profile", inst_opts)
                viewer_inst_id = role_slot.selectbox(
                    "My Teacher Profile",
                    options=inst_opts,
                    format_func=lambda iid: f"{inst_map[iid].name} ({inst_map[iid].department})",
                    key="ui_teacher_profile",
                )

        if user_role == "Administrator":
            with adv_exp:
                st.divider()
                st.caption(
                    f"Data: `{cfg.get_data_dir().name}/` · QR Base: `{cfg.get_public_base_url()}` · "
                    f"Passcode Lock: **{'Active' if cfg.get_admin_passcode() else 'Off'}** · "
                    f"Undo/Redo: {len(wb_state.history)}/{len(wb_state.redo_stack)}"
                )
                if st.button("Run System Self-Check", key="adv_self_check_btn", width="stretch"):
                    from src.healthcheck import run_preflight_checks

                    chk = run_preflight_checks(data_dir=cfg.get_data_dir(), ops_dir=cfg.get_ops_dir())
                    if chk["ok"]:
                        st.success(f"All {len(chk['checks'])} deployment checks passed.")
                    else:
                        failed = [c["name"] for c in chk["checks"] if not c["ok"]]
                        st.error(f"Checks failed: {', '.join(failed)}")
                st.divider()
                confirm_rst = st.checkbox("Yes, I am sure I want to erase all my edits and reset to original", value=False, key="confirm_reset_all")
                reset_clicked = st.button("Reset Everything to Original", key="adv_reset_all_btn", disabled=not confirm_rst, width="stretch")

    if reset_clicked and user_role == "Administrator":
        st.session_state["student_waitlist"] = []
        rs = reset_workbench(wb_state)
        _commit_wb(rs, "info", f"Reset Semester {rs.working_schedule.semester_id} back to its original schedule.")

    schedule = wb_state.working_schedule
    live = build_live_status_metrics(schedule)

    role_chip = (
        f"Teacher · {next((i.name for i in schedule.instructors if i.instructor_id == viewer_inst_id), viewer_inst_id)}"
        if user_role == "Teacher" and viewer_inst_id
        else user_role
    )
    readiness_chip = ""
    if user_role == "Administrator":
        _t_st = _ensure_teacher_ops(schedule)
        _c_st = _ensure_campus_ops(schedule)
        _pr = sum(1 for r in _c_st.classroom_requests if r.status == "pending")
        _pm = sum(1 for r in _t_st.meeting_requests if r.status == "pending")
        _rd = _get_cached_readiness(schedule, pending_room_requests=_pr, pending_meeting_requests=_pm)
        readiness_chip = f"<span class='hdr-chip hdr-chip-accent'>Readiness {_rd['readiness_score']:.0f}%</span>"
    sec_sub = {
        "Home & Fix": "Operations overview, automated conflict repair, publish readiness & what-if simulations.",
        "Schedules": "Interactive calendar views, teacher availability, class rosters, and irregular student tools.",
        "Campus Map": "Live architectural 2D floor plans, room schedules, door QR codes, and visual layout editor.",
        "Reports & Export": "Surgical conflict queue, room efficiency, ML risk advising, exam timetable & exports.",
    }.get(active_section, "Campus academic scheduling and operations suite.")
    st.markdown(
        f"<div class='app-navy-header'>"
        f"<div><div class='app-hdr-title'>School Schedule Manager</div>"
        f"<div class='app-hdr-sub'>{html.escape(active_section)} · {html.escape(sec_sub)}</div></div>"
        f"<div class='app-hdr-meta'>{readiness_chip}<span class='hdr-chip'>Sem {schedule.semester_id}</span>"
        f"<span class='hdr-chip'>{html.escape(role_chip)}</span></div></div>",
        unsafe_allow_html=True,
    )

    if user_role == "Administrator":
        hc, sc = live["hard_error_count"], live["soft_error_count"]
        pill_html = (
            f"<span class='status-pill pill-red'>{hc} Urgent {'Problem' if hc == 1 else 'Problems'}</span>" if hc > 0 else
            (f"<span class='status-pill pill-amber'>{sc} Minor {'Warning' if sc == 1 else 'Warnings'}</span>" if sc > 0 else
             "<span class='status-pill pill-green'>All Clear · Ready</span>")
        )
        s0, a1, a2, a2r, a3, a4 = st.columns([1.75, 1.55, 1.05, 1.05, 1.05, 1.25], vertical_alignment="center")
        s0.markdown(f"<div class='slim-status-bar' style='margin:0;padding:7px 11px;'>{pill_html}<span>Sem {schedule.semester_id}</span></div>", unsafe_allow_html=True)
        auto_clicked = a1.button("Fix All Problems", key="top_auto_clean_btn", type="primary", width="stretch")
        undo_clicked = a2.button(f"Undo ({len(wb_state.history)})", key="top_undo_btn", disabled=not wb_state.history, width="stretch")
        redo_clicked = a2r.button(f"Redo ({len(wb_state.redo_stack)})", key="top_redo_btn", disabled=not wb_state.redo_stack, width="stretch")
        save_clicked = a3.button("Save Work", key="top_save_btn", width="stretch")
        a4.download_button("Backup JSON", data=json.dumps(schedule.to_dict(), indent=2) + "\n", file_name=f"semester_{schedule.semester_id}_backup.json", mime="application/json", key="top_download_btn", width="stretch")
        if auto_clicked:
            _run_and_commit_auto_clean(wb_state, time_limit=time_limit, seed=seed)
        if undo_clicked:
            _commit_wb(undo_edit(wb_state), "info", "Undid your last change and restored the previous schedule.")
        if redo_clicked:
            _commit_wb(redo_edit(wb_state), "info", "Reapplied your previously undone schedule change.")
        if save_clicked:
            saved = ed.save_schedule_json(schedule, _REPO_ROOT / "data" / "edited_schedule.json")
            _flash_and_rerun("workbench_flash", "success", f"Saved your work safely to {saved}. Original school files were not changed.")
    else:
        st.markdown(
            f"<div class='slim-status-bar'><span class='status-pill pill-navy'>{html.escape(role_chip)}</span>"
            f"<span>Semester {schedule.semester_id} · Role-filtered view active</span></div>",
            unsafe_allow_html=True,
        )

    _flash_banner("workbench_flash")
    _render_global_search_bar(wb_state, user_role)
    {
        "Home & Fix": lambda: _render_home_section(wb_state, live, time_limit, seed),
        "Schedules": lambda: _render_schedules_section(wb_state, user_role, viewer_inst_id),
        "Campus Map": lambda: _render_campus_map_section(wb_state, user_role, viewer_inst_id),
        "Reports & Export": lambda: _render_reports_section(wb_state, semesters, seed, user_role),
    }[active_section]()

if __name__ == "__main__":
    main()

from __future__ import annotations

import importlib

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.generator import load_dataset
from src.models import DAYS, HOURS
from src.optimizer import optimize_schedule


@pytest.fixture(scope="module")
def saved_bundle():
    return load_dataset("data")


def test_dashboard_imports_cleanly() -> None:
    mod = importlib.import_module("src.dashboard")
    assert hasattr(mod, "main")
    assert hasattr(mod, "build_errors_dataframe")
    assert hasattr(mod, "build_utilization_and_peak_figures")
    assert hasattr(mod, "build_ml_risk_dataframes")
    assert hasattr(mod, "build_before_after_view")


def test_build_errors_dataframe(saved_bundle) -> None:
    from src.dashboard import build_errors_dataframe

    latest_dirty = saved_bundle.dirty_semesters[-1]
    df = build_errors_dataframe(latest_dirty)

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert list(df.columns) == [
        "severity",
        "category",
        "entity_id",
        "section_ids",
        "details",
    ]
    assert set(df["severity"].unique()) == {"hard", "soft"}


def test_build_utilization_and_peak_figures(saved_bundle) -> None:
    from src.dashboard import build_utilization_and_peak_figures

    latest_dirty = saved_bundle.dirty_semesters[-1]
    util_fig, peak_fig = build_utilization_and_peak_figures(latest_dirty)

    assert isinstance(util_fig, go.Figure)
    assert isinstance(peak_fig, go.Figure)
    assert len(util_fig.data) > 0
    assert len(peak_fig.data) == 1

    heatmap = peak_fig.data[0]
    assert len(heatmap.y) == len(DAYS)
    assert len(heatmap.x) == len(HOURS)
    assert sum(sum(row) for row in heatmap.z) > 0


def test_build_ml_risk_dataframes(saved_bundle) -> None:
    from src.dashboard import build_ml_risk_dataframes

    demand_df, risk_df, meta = build_ml_risk_dataframes(
        saved_bundle.dirty_semesters, seed=42
    )

    assert isinstance(demand_df, pd.DataFrame)
    assert isinstance(risk_df, pd.DataFrame)
    assert not demand_df.empty
    assert not risk_df.empty

    expected_demand_cols = {
        "course_id",
        "course_name",
        "predicted_enrollment",
        "capacity",
        "predicted_utilization",
        "high_demand_risk",
    }
    assert expected_demand_cols.issubset(set(demand_df.columns))

    expected_risk_cols = {
        "student_id",
        "is_irregular",
        "risk_score",
        "predicted_risk",
        "total_units",
        "hard_error_count",
        "soft_error_count",
    }
    assert expected_risk_cols.issubset(set(risk_df.columns))

    irregular_df = risk_df[risk_df["is_irregular"]]
    assert not irregular_df.empty
    assert len(irregular_df) < len(risk_df)

    assert "demand_metrics" in meta
    assert "risk_metrics" in meta


def test_build_before_after_view(saved_bundle) -> None:
    from src.dashboard import build_before_after_view

    latest_dirty = saved_bundle.dirty_semesters[-1]
    opt_result = optimize_schedule(latest_dirty, time_limit_seconds=10.0, seed=42)
    summary_df, changes_df = build_before_after_view(latest_dirty, opt_result)

    assert isinstance(summary_df, pd.DataFrame)
    assert isinstance(changes_df, pd.DataFrame)
    assert not summary_df.empty
    assert not changes_df.empty

    expected_metrics = {
        "hard_error_count",
        "soft_error_count",
        "avg_gap_hours",
        "overloaded_student_days",
        "far_back_to_back_count",
        "room_utilization",
    }
    assert set(summary_df["metric"]) == expected_metrics

    hard_row = summary_df.loc[summary_df["metric"] == "hard_error_count"].iloc[0]
    assert hard_row["before"] > 0
    assert hard_row["after"] == 0


def test_workbench_manual_edits_undo_reset_and_auto_clean(saved_bundle) -> None:
    from src.dashboard import (
        WorkbenchState,
        apply_edit,
        build_before_after_view,
        build_errors_dataframe,
        build_live_status_metrics,
        create_workbench_state,
        reset_workbench,
        run_auto_clean,
        undo_edit,
    )
    from src.editor import (
        add_student,
        create_section,
        drop_student,
        lay_off_instructor,
        update_section,
    )
    from src.floorplan import compare_floor_plans_before_after, get_floor_plan_snapshot

    base_clean = saved_bundle.clean_semesters[-1]
    state = create_workbench_state(base_clean)
    assert isinstance(state, WorkbenchState)
    assert state.history == []
    assert state.last_before_clean is None
    assert state.last_opt_result is None

    # Undo on empty history is a safe no-op.
    assert undo_edit(state) is state

    # Pick distinct sections so each disruption and pin target is unambiguous.
    room_by_id = {r.room_id: r for r in state.working_schedule.rooms}
    course_by_id = {c.course_id: c for c in state.working_schedule.courses}

    layoff_sec = next(sec for sec in state.working_schedule.sections if sec.instructor_id)
    layoff_inst_id = layoff_sec.instructor_id

    conflict_target_sec = next(
        sec
        for sec in state.working_schedule.sections
        if sec.section_id != layoff_sec.section_id
        and sec.instructor_id != layoff_inst_id
        and sec.room_id != layoff_sec.room_id
    )
    conflict_course_id = next(
        c.course_id
        for c in state.working_schedule.courses
        if (not c.requires_lab) or room_by_id[conflict_target_sec.room_id].is_lab
    )
    alt_inst_id = next(
        inst.instructor_id
        for inst in state.working_schedule.instructors
        if inst.is_active
        and inst.instructor_id not in {layoff_inst_id, conflict_target_sec.instructor_id}
    )

    pin_target_sec = next(
        sec
        for sec in state.working_schedule.sections
        if sec.section_id not in {layoff_sec.section_id, conflict_target_sec.section_id}
        and sec.instructor_id != layoff_inst_id
    )
    enrolled_student_id = next(
        sid
        for sec in state.working_schedule.sections
        for sid in sec.student_ids
    )

    # 1. Lay off an active instructor -> triggers inactive_instructor + unstaffed floor room.
    state = apply_edit(
        state,
        lay_off_instructor(state.working_schedule, layoff_inst_id, unassign_sections=False),
        f"Laid off {layoff_inst_id}",
    )
    layoff_room = room_by_id[layoff_sec.room_id]
    unstaffed_snap = get_floor_plan_snapshot(
        state.working_schedule,
        building=layoff_room.building,
        floor=layoff_room.floor,
        day=layoff_sec.day,
        hour=layoff_sec.start_hour,
    )
    layoff_room_row = unstaffed_snap.loc[unstaffed_snap["room_id"] == layoff_room.room_id].iloc[0]
    assert layoff_room_row["has_unstaffed"]
    assert layoff_room_row["status"] == "unstaffed"

    # 2. Drop an enrolled student leaving stale enrollments -> dropped_student_enrolled hard error.
    state = apply_edit(
        state,
        drop_student(state.working_schedule, enrolled_student_id, remove_from_sections=False),
        f"Dropped {enrolled_student_id}",
    )

    # 3. Add a new irregular student.
    sched_with_irreg, new_student = add_student(
        state.working_schedule,
        is_irregular=True,
        year_level=3,
        completed_courses=[course_by_id[layoff_sec.course_id].course_id],
    )
    state = apply_edit(state, sched_with_irreg, f"Added irregular {new_student.student_id}")
    assert any(
        s.student_id == new_student.student_id and s.is_irregular
        for s in state.working_schedule.students
    )

    # 4. Create an overlapping section in conflict_target_sec's room/time -> room_time_overlap + conflict room.
    sched_with_overlap = create_section(
        state.working_schedule,
        course_id=conflict_course_id,
        instructor_id=alt_inst_id,
        room_id=conflict_target_sec.room_id,
        day=conflict_target_sec.day,
        start_hour=conflict_target_sec.start_hour,
        end_hour=conflict_target_sec.end_hour,
    )
    overlap_sec_id = sched_with_overlap.sections[-1].section_id
    state = apply_edit(state, sched_with_overlap, f"Created overlapping {overlap_sec_id}")

    conflict_room = room_by_id[conflict_target_sec.room_id]
    conflict_snap = get_floor_plan_snapshot(
        state.working_schedule,
        building=conflict_room.building,
        floor=conflict_room.floor,
        day=conflict_target_sec.day,
        hour=conflict_target_sec.start_hour,
    )
    conflict_room_row = conflict_snap.loc[
        conflict_snap["room_id"] == conflict_room.room_id
    ].iloc[0]
    assert conflict_room_row["has_conflict"]
    assert conflict_room_row["status"] == "conflict"

    # 5. Pin a valid section -> update_section(is_pinned=True).
    state = apply_edit(
        state,
        update_section(state.working_schedule, pin_target_sec.section_id, is_pinned=True),
        f"Pinned {pin_target_sec.section_id}",
    )
    assert len(state.history) == 5

    # Verify errors table and live status metrics reflect every edit immediately.
    err_df = build_errors_dataframe(state.working_schedule)
    err_categories = set(err_df["category"].unique())
    assert "inactive_instructor" in err_categories
    assert "dropped_student_enrolled" in err_categories
    assert "room_time_overlap" in err_categories

    live_before = build_live_status_metrics(state.working_schedule)
    assert live_before["hard_error_count"] > 0
    assert live_before["inactive_instructor_errors"] > 0
    assert live_before["dropped_student_errors"] > 0
    assert live_before["dropped_students"] == 1
    assert live_before["pinned_sections"] == 1
    assert live_before["active_instructors"] == live_before["total_instructors"] - 1

    # Verify undo_edit reverts the pin cleanly, then re-apply it before Auto-Clean.
    undone = undo_edit(state)
    assert len(undone.history) == 4
    reverted_pin_sec = next(
        s for s in undone.working_schedule.sections if s.section_id == pin_target_sec.section_id
    )
    assert not reverted_pin_sec.is_pinned

    state = apply_edit(
        undone,
        update_section(undone.working_schedule, pin_target_sec.section_id, is_pinned=True),
        f"Re-pinned {pin_target_sec.section_id}",
    )

    # 6. Run Auto-Clean -> repairs all hard errors, preserves pin, clears floor plan conflicts/unstaffed.
    cleaned = run_auto_clean(state, time_limit_seconds=10.0, seed=42)
    assert cleaned.last_before_clean is not None
    assert cleaned.last_opt_result is not None
    assert cleaned.last_opt_result.after_metrics["hard_error_count"] == 0

    after_errors = build_errors_dataframe(cleaned.working_schedule)
    after_hard = after_errors[after_errors["severity"] == "hard"]
    assert after_hard.empty

    # Pinned section kept its exact day, time, and room.
    after_pin_sec = next(
        s for s in cleaned.working_schedule.sections if s.section_id == pin_target_sec.section_id
    )
    assert after_pin_sec.day == pin_target_sec.day
    assert after_pin_sec.start_hour == pin_target_sec.start_hour
    assert after_pin_sec.end_hour == pin_target_sec.end_hour
    assert after_pin_sec.room_id == pin_target_sec.room_id

    # Floor plan snapshots and before/after floor plan comparison show 0 conflicts and 0 unstaffed.
    after_layoff_snap = get_floor_plan_snapshot(
        cleaned.working_schedule,
        building=layoff_room.building,
        floor=layoff_room.floor,
        day=layoff_sec.day,
        hour=layoff_sec.start_hour,
    )
    assert not after_layoff_snap["has_conflict"].any()
    assert not after_layoff_snap["has_unstaffed"].any()

    after_conflict_snap = get_floor_plan_snapshot(
        cleaned.working_schedule,
        building=conflict_room.building,
        floor=conflict_room.floor,
        day=conflict_target_sec.day,
        hour=conflict_target_sec.start_hour,
    )
    assert not after_conflict_snap["has_conflict"].any()
    assert not after_conflict_snap["has_unstaffed"].any()

    fp_summary, _ = compare_floor_plans_before_after(
        cleaned.last_before_clean,
        cleaned.working_schedule,
    )
    assert fp_summary["before_conflict_rooms"] >= 1
    assert fp_summary["before_unstaffed_rooms"] >= 1
    assert fp_summary["after_conflict_rooms"] == 0
    assert fp_summary["after_unstaffed_rooms"] == 0

    # build_before_after_view includes reassigned_instructor and enrollment_dropped rows.
    summary_df, changes_df = build_before_after_view(
        cleaned.last_before_clean,
        cleaned.last_opt_result,
    )
    hard_row = summary_df.loc[summary_df["metric"] == "hard_error_count"].iloc[0]
    assert hard_row["before"] > 0
    assert hard_row["after"] == 0

    change_types = set(changes_df["change_type"].unique())
    assert "reassigned_instructor" in change_types
    assert "enrollment_dropped" in change_types
    assert any(
        "dropped student" in detail.lower()
        for detail in changes_df.loc[
            changes_df["change_type"] == "enrollment_dropped", "details"
        ]
    )

    # 7. Reset workbench restores exact base state and clears history & optimization snapshots.
    reset_state = reset_workbench(cleaned)
    assert reset_state.history == []
    assert reset_state.last_before_clean is None
    assert reset_state.last_opt_result is None
    assert len(reset_state.working_schedule.sections) == len(base_clean.sections)
    assert len(reset_state.working_schedule.students) == len(base_clean.students)
    assert all(inst.is_active for inst in reset_state.working_schedule.instructors)
    assert all(not stu.is_dropped for stu in reset_state.working_schedule.students)

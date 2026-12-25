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


def _dashboard_script_path():
    from pathlib import Path

    return Path(__file__).resolve().parent.parent / "src" / "dashboard.py"


def _snapshot_data_json_hashes() -> dict[str, str]:
    import hashlib
    from pathlib import Path

    data_dir = Path(__file__).resolve().parent.parent / "data"
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(data_dir.glob("*.json"))
    }


def test_dashboard_apptest_renders_all_four_sections_and_guided_jumps() -> None:
    from streamlit.testing.v1 import AppTest

    from src.admin_ux import NAV_SECTIONS, build_schedule_health_banner

    before_hashes = _snapshot_data_json_hashes()

    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=45)
    at.run()

    assert len(at.exception) == 0
    assert list(at.radio(key="active_section").options) == list(NAV_SECTIONS)
    assert at.session_state["active_section"] == "Home & Fix"
    assert "workbench_state" in at.session_state

    # Clicking a Guided Action jump button in Home & Fix switches section and submode cleanly.
    health = build_schedule_health_banner(at.session_state["workbench_state"].working_schedule)
    assert health["guided_actions"]
    first_act = health["guided_actions"][0]
    at.button(key=f"guided_jump_{first_act['category']}").click().run()
    assert len(at.exception) == 0
    assert at.session_state["active_section"] == first_act["section"]
    submode_keys = {
        "Schedules": "schedules_mode",
        "Campus Map": "campus_map_mode",
        "Reports & Export": "reports_mode",
    }
    expected_sub_key = submode_keys.get(first_act["section"])
    if expected_sub_key:
        assert at.session_state[expected_sub_key] == first_act["submode"]

    # Visit all 4 top sections and their key submodes with 0 exceptions.
    at.radio(key="active_section").set_value("Schedules").run()
    assert len(at.exception) == 0
    for smode in ("Calendar View", "Manage Classes", "Manage Students", "Manage Teachers"):
        at.radio(key="schedules_mode").set_value(smode).run()
        assert len(at.exception) == 0
    assert "calendar_filter_state" in at.session_state
    assert "calendar_special_events" in at.session_state

    at.radio(key="active_section").set_value("Campus Map").run()
    assert len(at.exception) == 0
    for mmode in ("View Live Schedule", "Edit Floor Layout"):
        at.radio(key="campus_map_mode").set_value(mmode).run()
        assert len(at.exception) == 0
    assert "floorplan_editor_state" in at.session_state

    at.radio(key="active_section").set_value("Reports & Export").run()
    assert len(at.exception) == 0
    for rmode in ("Problems & Fixes", "Room Use & Busy Hours", "Demand & Advising", "Import, Print & Export"):
        at.radio(key="reports_mode").set_value(rmode).run()
        assert len(at.exception) == 0

    assert _snapshot_data_json_hashes() == before_hashes


def test_dashboard_calendar_navigation_view_switch_filters_and_live_edits() -> None:
    from datetime import date, timedelta
    from streamlit.testing.v1 import AppTest

    from src.calendar_view import build_calendar_occurrences, get_view_date_range
    from src.dashboard import apply_edit
    from src.editor import lay_off_instructor

    before_hashes = _snapshot_data_json_hashes()

    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    at.radio(key="active_section").set_value("Schedules").run()
    at.radio(key="schedules_mode").set_value("Calendar View").run()
    assert len(at.exception) == 0

    wb_state = at.session_state["workbench_state"]
    sched = wb_state.working_schedule
    room_by_id = {r.room_id: r for r in sched.rooms}
    active_inst_ids = {i.instructor_id for i in sched.instructors if i.is_active}
    target_sec = next(
        sec
        for sec in sched.sections
        if sec.instructor_id in active_inst_ids and sec.student_ids and sec.room_id in room_by_id
    )
    target_room = room_by_id[target_sec.room_id]
    target_student = target_sec.student_ids[0]

    # Set all 6 Calendar filters.
    at.multiselect(key="cal_filter_instructors").select(target_sec.instructor_id).run()
    at.multiselect(key="cal_filter_students").select(target_student).run()
    at.multiselect(key="cal_filter_sections").select(target_sec.section_id).run()
    at.multiselect(key="cal_filter_courses").select(target_sec.course_id).run()
    at.multiselect(key="cal_filter_rooms").select(target_sec.room_id).run()
    at.multiselect(key="cal_filter_buildings").select(target_room.building).run()
    assert len(at.exception) == 0

    def _assert_all_six_filters_preserved() -> None:
        st_cal = at.session_state["calendar_filter_state"]
        assert st_cal.instructor_ids == [target_sec.instructor_id]
        assert st_cal.student_ids == [target_student]
        assert st_cal.section_ids == [target_sec.section_id]
        assert st_cal.course_ids == [target_sec.course_id]
        assert st_cal.room_ids == [target_sec.room_id]
        assert st_cal.buildings == [target_room.building]

    _assert_all_six_filters_preserved()
    initial_date = at.session_state["calendar_filter_state"].selected_date

    # Weekly navigation: Next (+7d), Prev (-7d), and Locate on 2D Floor Plan.
    at.button(key="cal_nav_next").click().run()
    assert len(at.exception) == 0
    assert at.session_state["calendar_filter_state"].selected_date == initial_date + timedelta(days=7)
    _assert_all_six_filters_preserved()

    at.button(key="cal_nav_prev").click().run()
    assert len(at.exception) == 0
    assert at.session_state["calendar_filter_state"].selected_date == initial_date
    _assert_all_six_filters_preserved()

    # Locate on Campus Map sets focus target AND jumps straight to Campus Map -> View Live Schedule.
    at.button(key="cal_locate_floorplan_btn").click().run()
    assert len(at.exception) == 0
    assert at.session_state["active_section"] == "Campus Map"
    assert at.session_state["campus_map_mode"] == "View Live Schedule"
    focus = at.session_state["floorplan_focus_target"]
    assert focus["room_id"] == target_sec.room_id
    assert focus["building"] == target_room.building
    assert focus["floor"] == int(target_room.floor)
    assert focus["day"] == target_sec.day
    assert focus["hour"] == int(target_sec.start_hour)
    assert at.session_state["fp_building"] == target_room.building
    assert int(at.session_state["fp_floor"]) == int(target_room.floor)
    assert at.session_state["fp_day"] == target_sec.day
    assert int(at.session_state["fp_hour"]) == int(target_sec.start_hour)
    assert at.session_state["fp_inspected_room"] == target_sec.room_id

    at.button(key="fp_clear_calendar_focus").click().run()
    assert len(at.exception) == 0
    assert "floorplan_focus_target" not in at.session_state

    # Return to Schedules -> Calendar View for Daily/Monthly view switching tests.
    at.radio(key="active_section").set_value("Schedules").run()
    at.radio(key="schedules_mode").set_value("Calendar View").run()
    assert len(at.exception) == 0

    # View switching: Daily -> Next (+1d) -> Monthly -> Next (+1m) -> Today.
    at.radio(key="cal_view_mode").set_value("Daily").run()
    assert len(at.exception) == 0
    assert at.session_state["calendar_filter_state"].view_mode == "Daily"
    _assert_all_six_filters_preserved()

    at.button(key="cal_nav_next").click().run()
    assert len(at.exception) == 0
    assert at.session_state["calendar_filter_state"].selected_date == initial_date + timedelta(days=1)
    _assert_all_six_filters_preserved()

    at.radio(key="cal_view_mode").set_value("Monthly").run()
    assert len(at.exception) == 0
    assert at.session_state["calendar_filter_state"].view_mode == "Monthly"
    _assert_all_six_filters_preserved()

    month_before = at.session_state["calendar_filter_state"].selected_date.month
    at.button(key="cal_nav_next").click().run()
    assert len(at.exception) == 0
    assert at.session_state["calendar_filter_state"].selected_date.month != month_before
    _assert_all_six_filters_preserved()

    at.button(key="cal_nav_today").click().run()
    assert len(at.exception) == 0
    assert at.session_state["calendar_filter_state"].selected_date == date.today()
    _assert_all_six_filters_preserved()

    # Live working_schedule edit immediately reflects in Calendar occurrences.
    at.radio(key="cal_view_mode").set_value("Weekly").run()
    edited_sched = lay_off_instructor(
        at.session_state["workbench_state"].working_schedule,
        target_sec.instructor_id,
        unassign_sections=False,
    )
    at.session_state["workbench_state"] = apply_edit(
        at.session_state["workbench_state"],
        edited_sched,
        f"Laid off {target_sec.instructor_id}",
    )
    at.run()
    assert len(at.exception) == 0

    cal_state = at.session_state["calendar_filter_state"]
    w_start, w_end = get_view_date_range("Weekly", cal_state.selected_date)
    occs = build_calendar_occurrences(
        at.session_state["workbench_state"].working_schedule,
        start_date=w_start,
        end_date=w_end,
        filters=cal_state,
        special_events=[],
    )
    sec_occs = [o for o in occs if o.section_id == target_sec.section_id]
    assert len(sec_occs) == 1
    assert not sec_occs[0].instructor_active
    assert sec_occs[0].status in ("unstaffed", "conflict")

    assert _snapshot_data_json_hashes() == before_hashes


def test_dashboard_floorplan_editor_state_canvas_events_and_promotion(saved_bundle) -> None:
    from streamlit.testing.v1 import AppTest

    from src.dashboard import (
        build_canvas_preview_statuses,
        create_workbench_state,
        process_floorplan_canvas_event,
        promote_floorplan_room_in_workbench,
    )
    from src.floorplan_editor import (
        add_fixture,
        add_room,
        apply_floorplan_edit,
        create_building,
        create_editor_state,
        create_floor,
        delete_room,
        redo_floorplan_edit,
        seed_floorplan_from_schedule,
        undo_floorplan_edit,
    )

    before_hashes = _snapshot_data_json_hashes()

    base_sched = saved_bundle.clean_semesters[-1]
    wb_state = create_workbench_state(base_sched)
    fp_state = create_editor_state(seed_floorplan_from_schedule(wb_state.working_schedule))
    orig_sched_room_ids = {r.room_id for r in wb_state.working_schedule.rooms}

    # 1. Independent CRUD + Undo/Redo never mutates WorkbenchState.working_schedule.
    plan1 = create_building(fp_state.plan, building_id="Annex-Z", name="Innovation Annex")
    plan1 = create_floor(plan1, "Annex-Z", floor_number=1, width=120.0, height=80.0, grid_size=5.0)
    plan1 = add_room(
        plan1,
        "Annex-Z",
        1,
        name="Studio-101",
        x=12.0,
        y=14.0,
        width=15.0,
        height=10.0,
        capacity=35,
        room_type="lab",
        linked_room_id=None,
        snap=True,
    )
    plan1 = add_fixture(
        plan1,
        "Annex-Z",
        1,
        kind="stairs",
        label="East Stairs",
        x=60.0,
        y=55.0,
        width=10.0,
        height=5.0,
    )
    fp_state = apply_floorplan_edit(fp_state, plan1, "Created Annex-Z floor 1 with studio and stairs")
    assert {r.room_id for r in wb_state.working_schedule.rooms} == orig_sched_room_ids

    annex_floor = next(b for b in fp_state.plan.buildings if b.building_id == "Annex-Z").floors[0]
    studio_item = annex_floor.rooms[0]
    stairs_fx = annex_floor.fixtures[0]

    # 2. Canvas event processing: select, deduplication, drag-move, Undo/Redo.
    fp_state, last_id, sel, changed = process_floorplan_canvas_event(
        fp_state,
        {"event_id": "evt-1", "action": "select", "kind": "room", "id": studio_item.item_id},
        None,
        building_id="Annex-Z",
        floor_number=1,
        selected_item=None,
    )
    assert changed is True
    assert last_id == "evt-1"
    assert sel == ("room", studio_item.item_id)

    # Duplicate event_id is ignored.
    fp_dup, last_dup, sel_dup, changed_dup = process_floorplan_canvas_event(
        fp_state,
        {"event_id": "evt-1", "action": "select", "kind": "room", "id": studio_item.item_id},
        last_id,
        building_id="Annex-Z",
        floor_number=1,
        selected_item=sel,
    )
    assert changed_dup is False
    assert last_dup == "evt-1"
    assert sel_dup == sel
    assert len(fp_dup.undo_stack) == len(fp_state.undo_stack)

    # Drag-move room commits an undoable edit and snaps to grid.
    fp_moved, last_id, sel, changed = process_floorplan_canvas_event(
        fp_state,
        {
            "event_id": "evt-2",
            "action": "move",
            "kind": "room",
            "id": studio_item.item_id,
            "x": 31.4,
            "y": 24.6,
        },
        last_id,
        building_id="Annex-Z",
        floor_number=1,
        selected_item=sel,
    )
    assert changed is True
    moved_room = next(b for b in fp_moved.plan.buildings if b.building_id == "Annex-Z").floors[0].rooms[0]
    assert (moved_room.x, moved_room.y) == (30.0, 25.0)
    assert len(fp_moved.undo_stack) == len(fp_state.undo_stack) + 1

    # Replaying evt-2 does not double-commit.
    fp_replay, _, _, changed_replay = process_floorplan_canvas_event(
        fp_moved,
        {
            "event_id": "evt-2",
            "action": "move",
            "kind": "room",
            "id": studio_item.item_id,
            "x": 31.4,
            "y": 24.6,
        },
        last_id,
        building_id="Annex-Z",
        floor_number=1,
        selected_item=sel,
    )
    assert changed_replay is False
    assert len(fp_replay.undo_stack) == len(fp_moved.undo_stack)

    # Drag-move fixture + Undo/Redo round-trip.
    fp_fx_moved, last_id, sel, changed = process_floorplan_canvas_event(
        fp_moved,
        {
            "event_id": "evt-3",
            "action": "move",
            "kind": "fixture",
            "id": stairs_fx.fixture_id,
            "x": 71.0,
            "y": 49.0,
        },
        last_id,
        building_id="Annex-Z",
        floor_number=1,
        selected_item=sel,
    )
    assert changed is True
    fp_undone = undo_floorplan_edit(fp_fx_moved)
    undone_fx = next(b for b in fp_undone.plan.buildings if b.building_id == "Annex-Z").floors[0].fixtures[0]
    assert (undone_fx.x, undone_fx.y) == (stairs_fx.x, stairs_fx.y)
    fp_redone = redo_floorplan_edit(fp_undone)
    redone_fx = next(b for b in fp_redone.plan.buildings if b.building_id == "Annex-Z").floors[0].fixtures[0]
    assert (redone_fx.x, redone_fx.y) == (70.0, 50.0)

    # 2b. Freeform drag (snap=False) preserves sub-grid coordinates, and canvas resize updates dimensions.
    fp_free, last_id, sel, changed = process_floorplan_canvas_event(
        fp_redone,
        {
            "event_id": "evt-4-free",
            "action": "move",
            "kind": "room",
            "id": studio_item.item_id,
            "x": 33.25,
            "y": 27.5,
            "snap": False,
        },
        last_id,
        building_id="Annex-Z",
        floor_number=1,
        selected_item=sel,
    )
    assert changed is True
    free_room = next(b for b in fp_free.plan.buildings if b.building_id == "Annex-Z").floors[0].rooms[0]
    assert (free_room.x, free_room.y) == (33.25, 27.5)

    fp_resized, last_id, sel, changed = process_floorplan_canvas_event(
        fp_free,
        {
            "event_id": "evt-5-resize",
            "action": "resize",
            "kind": "room",
            "id": studio_item.item_id,
            "width": 24.0,
            "height": 16.0,
            "snap": True,
        },
        last_id,
        building_id="Annex-Z",
        floor_number=1,
        selected_item=sel,
    )
    assert changed is True
    resized_room = next(b for b in fp_resized.plan.buildings if b.building_id == "Annex-Z").floors[0].rooms[0]
    assert (resized_room.width, resized_room.height) == (25.0, 15.0)
    fp_redone = fp_resized

    # 3. Preview overlay dict is keyed by linked_room_id for seeded rooms.
    seeded_floor = fp_redone.plan.buildings[0].floors[0]
    preview_map = build_canvas_preview_statuses(
        seeded_floor,
        wb_state.working_schedule,
        day=DAYS[0],
        hour=HOURS[0],
    )
    linked_ids = {r.linked_room_id for r in seeded_floor.rooms if r.linked_room_id}
    assert linked_ids.issubset(set(preview_map.keys()))

    # 4. Deleting a visual room preserves schedule rooms.
    first_bldg_id = fp_redone.plan.buildings[0].building_id
    first_floor_num = seeded_floor.floor_number
    first_seeded_room = seeded_floor.rooms[0]
    fp_after_del = apply_floorplan_edit(
        fp_redone,
        delete_room(fp_redone.plan, first_bldg_id, first_floor_num, first_seeded_room.item_id),
        "Deleted visual room only",
    )
    assert first_seeded_room.linked_room_id in {r.room_id for r in wb_state.working_schedule.rooms}

    # 5. Opt-in promotion adds unlinked visual room into WorkbenchState.working_schedule.
    fp_promoted, wb_promoted, created_room = promote_floorplan_room_in_workbench(
        fp_after_del,
        wb_state,
        building_id="Annex-Z",
        floor_number=1,
        item_id=studio_item.item_id,
    )
    assert created_room.room_id in {r.room_id for r in wb_promoted.working_schedule.rooms}
    assert created_room.room_id not in orig_sched_room_ids
    assert len(wb_promoted.history) == 1
    promoted_visual = next(
        b for b in fp_promoted.plan.buildings if b.building_id == "Annex-Z"
    ).floors[0].rooms[0]
    assert promoted_visual.linked_room_id == created_room.room_id

    # 6. AppTest smoke: Preview Mode & Custom Floor Plan Overlay toggle with 0 exceptions.
    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    at.radio(key="active_section").set_value("Campus Map").run()
    at.radio(key="campus_map_mode").set_value("Edit Floor Layout").run()
    assert len(at.exception) == 0
    at.checkbox(key="fpe_preview_mode").check().run()
    assert len(at.exception) == 0
    at.radio(key="campus_map_mode").set_value("View Live Schedule").run()
    assert len(at.exception) == 0
    at.checkbox(key="fp_use_custom_overlay").check().run()
    assert len(at.exception) == 0

    assert _snapshot_data_json_hashes() == before_hashes


def test_dashboard_senior_admin_health_banner_auto_fix_and_undo() -> None:
    from streamlit.testing.v1 import AppTest

    from src.dashboard import build_live_status_metrics

    before_hashes = _snapshot_data_json_hashes()

    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=45)
    at.run()

    assert len(at.exception) == 0

    # Deep Navy header and red health banner on the default Working Draft with urgent problems.
    initial_md = "\n".join(
        m.value for m in at.markdown if not m.value.lstrip().startswith("<style")
    )
    assert "app-navy-header" in initial_md
    assert "School Schedule Manager" in initial_md
    assert "status-pill" in initial_md
    assert "class='health-card-red'" in initial_md
    assert "Action Needed:" in initial_md

    # Top action buttons are present and Undo starts disabled with empty history.
    auto_fix_btn = at.button(key="top_auto_clean_btn")
    undo_btn = at.button(key="top_undo_btn")
    save_btn = at.button(key="top_save_btn")
    assert auto_fix_btn.label == "Fix All Problems"
    assert undo_btn.disabled is True
    assert save_btn.label == "Save Work"

    initial_live = build_live_status_metrics(at.session_state["workbench_state"].working_schedule)
    assert initial_live["hard_error_count"] > 0

    # Clicking Fix All Problems Automatically resolves all urgent issues cleanly.
    at.button(key="top_auto_clean_btn").click().run()
    assert len(at.exception) == 0

    after_fix_live = build_live_status_metrics(at.session_state["workbench_state"].working_schedule)
    assert after_fix_live["hard_error_count"] == 0
    assert at.button(key="top_undo_btn").disabled is False

    after_fix_md = "\n".join(
        m.value for m in at.markdown if not m.value.lstrip().startswith("<style")
    )
    assert (
        "class='health-card-green'" in after_fix_md
        or "class='health-card-yellow'" in after_fix_md
    )
    assert "class='health-card-red'" not in after_fix_md
    assert "Action Needed:" not in after_fix_md

    # Clicking Undo Last Change restores the prior working schedule with urgent problems.
    at.button(key="top_undo_btn").click().run()
    assert len(at.exception) == 0

    after_undo_live = build_live_status_metrics(at.session_state["workbench_state"].working_schedule)
    assert after_undo_live["hard_error_count"] == initial_live["hard_error_count"]
    assert after_undo_live["hard_error_count"] > 0
    assert at.button(key="top_undo_btn").disabled is True

    after_undo_md = "\n".join(
        m.value for m in at.markdown if not m.value.lstrip().startswith("<style")
    )
    assert "class='health-card-red'" in after_undo_md
    assert "Action Needed:" in after_undo_md

    assert _snapshot_data_json_hashes() == before_hashes


def test_dashboard_replacements_split_waitlist_and_exports(saved_bundle) -> None:
    from streamlit.testing.v1 import AppTest

    from src.dashboard import apply_edit, create_workbench_state, undo_edit
    from src.editor import add_student
    from src.io_export import (
        export_printable_timetable_html,
        export_schedule_to_ics,
        export_sections_to_csv,
        import_sections_from_csv,
    )
    from src.replacements import (
        apply_replacement_room,
        apply_substitute_teacher,
        find_replacement_rooms,
        find_substitute_teachers,
    )
    from src.section_ops import (
        WaitlistEntry,
        add_to_waitlist,
        process_waitlist_for_open_seats,
        split_section,
    )

    before_hashes = _snapshot_data_json_hashes()

    # 1. AppTest verifies 4-section nav, Reports & Export -> Import, Print & Export, and student_waitlist state.
    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=45)
    at.run()

    assert len(at.exception) == 0
    assert list(at.radio(key="active_section").options) == [
        "Home & Fix",
        "Schedules",
        "Campus Map",
        "Reports & Export",
    ]
    assert "student_waitlist" in at.session_state
    assert at.session_state["student_waitlist"] == []

    # Switching export scopes in Reports & Export -> Import, Print & Export renders cleanly.
    at.radio(key="active_section").set_value("Reports & Export").run()
    at.radio(key="reports_mode").set_value("Import, Print & Export").run()
    assert len(at.exception) == 0
    for scope_label in ("One Teacher", "One Room", "One Student", "Full Campus"):
        at.radio(key="io_export_scope").set_value(scope_label).run()
        assert len(at.exception) == 0

    # 2. WorkbenchState integration with exports, CSV import, 1-click swaps, split, waitlist, and undo.
    base_sched = saved_bundle.clean_semesters[-1]
    wb = create_workbench_state(base_sched)

    csv_text = export_sections_to_csv(wb.working_schedule)
    html_text = export_printable_timetable_html(wb.working_schedule, scope="campus")
    ics_text = export_schedule_to_ics(wb.working_schedule)
    assert "section_id,course_id" in csv_text
    assert "<!DOCTYPE html>" in html_text
    assert "BEGIN:VCALENDAR" in ics_text and "BEGIN:VEVENT" in ics_text

    # CSV round-trip import integrates cleanly with apply_edit + undo_edit.
    imported_sched, import_summary = import_sections_from_csv(
        wb.working_schedule,
        csv_text,
        mode="merge",
    )
    assert import_summary["rows_processed"] == len(wb.working_schedule.sections)
    wb = apply_edit(wb, imported_sched, "Imported round-trip CSV")
    assert len(wb.history) == 1
    wb = undo_edit(wb)
    assert len(wb.history) == 0

    # Find a section that has both a substitute teacher candidate and replacement room candidate.
    swap_sec = next(
        sec
        for sec in wb.working_schedule.sections
        if len(set(sec.student_ids)) >= 2
        and find_substitute_teachers(wb.working_schedule, sec.section_id, max_results=3)
        and find_replacement_rooms(wb.working_schedule, sec.section_id, max_results=3)
    )
    orig_inst_id = swap_sec.instructor_id
    orig_room_id = swap_sec.room_id

    sub_cand = find_substitute_teachers(wb.working_schedule, swap_sec.section_id, max_results=3)[0]
    wb = apply_edit(
        wb,
        apply_substitute_teacher(wb.working_schedule, swap_sec.section_id, sub_cand["instructor_id"]),
        f"Assigned substitute {sub_cand['instructor_id']}",
    )
    after_sub = next(
        s for s in wb.working_schedule.sections if s.section_id == swap_sec.section_id
    )
    assert after_sub.instructor_id == sub_cand["instructor_id"]
    wb = undo_edit(wb)
    reverted_sub = next(
        s for s in wb.working_schedule.sections if s.section_id == swap_sec.section_id
    )
    assert reverted_sub.instructor_id == orig_inst_id

    room_cand = find_replacement_rooms(wb.working_schedule, swap_sec.section_id, max_results=3)[0]
    wb = apply_edit(
        wb,
        apply_replacement_room(wb.working_schedule, swap_sec.section_id, room_cand["room_id"]),
        f"Moved to room {room_cand['room_id']}",
    )
    after_room = next(
        s for s in wb.working_schedule.sections if s.section_id == swap_sec.section_id
    )
    assert after_room.room_id == room_cand["room_id"]
    wb = undo_edit(wb)
    reverted_room = next(
        s for s in wb.working_schedule.sections if s.section_id == swap_sec.section_id
    )
    assert reverted_room.room_id == orig_room_id

    # Split section + waitlist auto-fill + undo round-trip.
    course_obj = next(c for c in wb.working_schedule.courses if c.course_id == swap_sec.course_id)
    sched_with_stu, wl_student = add_student(
        wb.working_schedule,
        is_irregular=True,
        year_level=3,
        completed_courses=list(course_obj.prereqs),
    )
    wb = apply_edit(wb, sched_with_stu, f"Added irregular student {wl_student.student_id}")

    waitlist: list[WaitlistEntry] = add_to_waitlist(
        [],
        wb.working_schedule,
        course_id=swap_sec.course_id,
        student_id=wl_student.student_id,
        notes="Needs seat",
    )
    assert len(waitlist) == 1 and waitlist[0].is_irregular is True

    split_sched, created_sec, split_summary = split_section(
        wb.working_schedule,
        swap_sec.section_id,
    )
    assert split_summary["new_section_id"] == created_sec.section_id
    filled_sched, remaining_wl, enrolled_actions = process_waitlist_for_open_seats(
        split_sched,
        waitlist,
        course_id=swap_sec.course_id,
    )
    assert len(enrolled_actions) == 1
    assert enrolled_actions[0]["student_id"] == wl_student.student_id
    assert remaining_wl == []

    wb = apply_edit(wb, filled_sched, split_summary["message"])
    assert any(s.section_id == created_sec.section_id for s in wb.working_schedule.sections)
    assert any(
        s.course_id == swap_sec.course_id and wl_student.student_id in s.student_ids
        for s in wb.working_schedule.sections
    )

    wb = undo_edit(wb)
    assert not any(s.section_id == created_sec.section_id for s in wb.working_schedule.sections)

    assert _snapshot_data_json_hashes() == before_hashes


def test_dashboard_irregular_helper_and_replacement_suggestions(saved_bundle) -> None:
    from streamlit.testing.v1 import AppTest

    from src.dashboard import (
        apply_edit,
        build_before_after_view,
        build_live_status_metrics,
    )
    from src.irregular_resolver import apply_replacement_course

    before_hashes = _snapshot_data_json_hashes()

    # 1. build_before_after_view emits irregular_section_switched rows when populated.
    latest_dirty = saved_bundle.dirty_semesters[-1]
    opt_result = optimize_schedule(latest_dirty, time_limit_seconds=10.0, seed=42)
    assert len(opt_result.switched_irregular_sections) > 0

    _, changes_df = build_before_after_view(latest_dirty, opt_result)
    irreg_rows = changes_df[changes_df["change_type"] == "irregular_section_switched"]
    assert len(irreg_rows) == len(opt_result.switched_irregular_sections)

    first_sw = opt_result.switched_irregular_sections[0]
    first_row = irreg_rows.iloc[0]
    assert first_row["section_id"] == first_sw["to_section_id"]
    assert first_row["course_id"] == first_sw["course_id"]
    expected_prefix = (
        f"Student {first_sw['student_id']}: "
        f"{first_sw['from_section_id']} -> {first_sw['to_section_id']}"
    )
    assert expected_prefix in first_row["details"]

    # 2. AppTest: smart-switch button + Fix All Problems + replacement enrollment in Home & Fix.
    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=45)
    at.run()
    assert len(at.exception) == 0

    at.radio(key="active_section").set_value("Schedules").run()
    at.radio(key="schedules_mode").set_value("Manage Students").run()
    assert len(at.exception) == 0
    at.button(key="mb_smart_switch_irregular_btn").click().run()
    assert len(at.exception) == 0
    wb_after_switch = at.session_state["workbench_state"]
    assert len(wb_after_switch.history) == 1
    assert _snapshot_data_json_hashes() == before_hashes

    at.radio(key="active_section").set_value("Home & Fix").run()
    assert len(at.exception) == 0
    at.button(key="top_auto_clean_btn").click().run()
    assert len(at.exception) == 0
    wb_after_clean = at.session_state["workbench_state"]
    assert wb_after_clean.last_opt_result is not None
    assert wb_after_clean.last_opt_result.after_metrics["hard_error_count"] == 0
    assert build_live_status_metrics(wb_after_clean.working_schedule)["hard_error_count"] == 0

    rep_entries = wb_after_clean.last_opt_result.replacement_suggestions
    assert len(rep_entries) > 0
    chosen_entry = next(entry for entry in rep_entries if entry.get("suggestions"))
    chosen_sug = chosen_entry["suggestions"][0]
    target_student_id = chosen_entry["student_id"]
    target_section_id = chosen_sug["section_id"]

    # Enrolling a recommended replacement keeps hard_error_count == 0 and updates UI cleanly.
    updated_sched = apply_replacement_course(
        wb_after_clean.working_schedule,
        target_student_id,
        target_section_id,
    )
    wb_enrolled = apply_edit(
        wb_after_clean,
        updated_sched,
        f"Enrolled {target_student_id} into replacement {target_section_id}",
    )
    assert build_live_status_metrics(wb_enrolled.working_schedule)["hard_error_count"] == 0
    enrolled_sec = next(
        s for s in wb_enrolled.working_schedule.sections if s.section_id == target_section_id
    )
    assert target_student_id in enrolled_sec.student_ids

    at.session_state["workbench_state"] = wb_enrolled
    at.run()
    assert len(at.exception) == 0
    entry_idx = rep_entries.index(chosen_entry)
    rep_btn = at.button(key=f"opt_rep_enroll_{entry_idx}_{target_student_id}_{target_section_id}_0")
    assert rep_btn.label == "Already enrolled"
    assert rep_btn.disabled is True

    assert _snapshot_data_json_hashes() == before_hashes


def test_dashboard_dark_mode_toggle_and_chart_sync() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=45)
    at.run()
    assert len(at.exception) == 0
    assert at.session_state["ui_dark_mode"] is False
    assert at.session_state["ui_light_tint"] == "Pure White"

    # Switch Light Surface Tints (Warm Paper & Soft Ice-Navy) cleanly in Light Mode.
    at.selectbox(key="ui_light_tint").set_value("Warm Paper").run()
    assert len(at.exception) == 0
    assert "#FAF7F2" in "\n".join(m.value for m in at.markdown if "<style>" in m.value)
    at.selectbox(key="ui_light_tint").set_value("Soft Ice-Navy").run()
    assert len(at.exception) == 0
    assert "#F2F6FB" in "\n".join(m.value for m in at.markdown if "<style>" in m.value)

    # Enable Midnight Navy Dark Mode and traverse Calendar and Campus Map with 0 exceptions.
    at.toggle(key="ui_dark_mode").set_value(True).run()
    assert len(at.exception) == 0
    assert at.session_state["ui_dark_mode"] is True
    style_blocks = "\n".join(m.value for m in at.markdown if "<style>" in m.value)
    assert "#0B1526" in style_blocks
    assert "#13233D" in style_blocks

    at.radio(key="active_section").set_value("Schedules").run()
    assert len(at.exception) == 0
    at.radio(key="active_section").set_value("Campus Map").run()
    assert len(at.exception) == 0

    # Toggle back to Clean Light Navy/White mode cleanly.
    at.toggle(key="ui_dark_mode").set_value(False).run()
    assert len(at.exception) == 0
    assert at.session_state["ui_dark_mode"] is False

    # Clickable schedule-grid event deduplication and modal popup trigger.
    from src.dashboard import process_schedule_grid_event

    clicked, last_id = process_schedule_grid_event({"event_id": "sg-1", "occurrence_id": "2026-04-15:SEC-1"}, None)
    assert (clicked, last_id) == ("2026-04-15:SEC-1", "sg-1")
    dup_clicked, dup_last = process_schedule_grid_event({"event_id": "sg-1", "occurrence_id": "2026-04-15:SEC-1"}, last_id)
    assert (dup_clicked, dup_last) == (None, "sg-1")

    at.radio(key="active_section").set_value("Schedules").run()
    at.button(key="cal_open_popup_btn").click().run()
    assert len(at.exception) == 0


def test_dashboard_roles_teacher_availability_and_live_campus_map() -> None:
    from streamlit.testing.v1 import AppTest

    from src.dashboard import (
        allowed_campus_map_modes_for_role,
        allowed_schedules_modes_for_role,
        allowed_sections_for_role,
        apply_room_query_param,
    )

    before_hashes = _snapshot_data_json_hashes()

    assert allowed_sections_for_role("Administrator") == ("Home & Fix", "Schedules", "Campus Map", "Reports & Export")
    assert allowed_sections_for_role("Teacher") == ("Schedules", "Campus Map")
    assert allowed_sections_for_role("Student") == ("Schedules", "Campus Map")
    assert "Teacher Availability" in allowed_schedules_modes_for_role("Administrator")
    assert allowed_schedules_modes_for_role("Student") == ("Calendar View", "Teacher Availability")
    assert allowed_campus_map_modes_for_role("Student") == ("View Live Schedule",)

    at = AppTest.from_file(str(_dashboard_script_path()), default_timeout=45)
    at.run()
    assert len(at.exception) == 0
    assert at.session_state["ui_user_role"] == "Administrator"

    sched = at.session_state["workbench_state"].working_schedule
    first_room = sched.rooms[0]
    assert apply_room_query_param(sched, first_room.room_id) == {
        "room_id": first_room.room_id,
        "building": first_room.building,
        "floor": int(first_room.floor),
    }

    # Admin visits Teacher Availability and Live Campus Map.
    at.radio(key="active_section").set_value("Schedules").run()
    at.radio(key="schedules_mode").set_value("Teacher Availability").run()
    assert len(at.exception) == 0
    assert "teacher_ops_store" in at.session_state

    at.radio(key="active_section").set_value("Campus Map").run()
    assert len(at.exception) == 0
    assert "campus_ops_store" in at.session_state

    # Switch to Teacher role: restricted to Schedules + Campus Map and shows teacher profile picker.
    at.selectbox(key="ui_user_role").set_value("Teacher").run()
    assert len(at.exception) == 0
    assert list(at.radio(key="active_section").options) == ["Schedules", "Campus Map"]
    assert "ui_teacher_profile" in at.session_state
    at.radio(key="active_section").set_value("Schedules").run()
    at.radio(key="schedules_mode").set_value("Teacher Availability").run()
    assert len(at.exception) == 0

    # Switch to Student role: read-only Schedules (Calendar + Teacher Availability) & Live Campus Map.
    at.selectbox(key="ui_user_role").set_value("Student").run()
    assert len(at.exception) == 0
    assert list(at.radio(key="active_section").options) == ["Schedules", "Campus Map"]
    at.radio(key="active_section").set_value("Campus Map").run()
    assert len(at.exception) == 0
    assert list(at.radio(key="campus_map_mode").options) == ["View Live Schedule"]

    assert _snapshot_data_json_hashes() == before_hashes

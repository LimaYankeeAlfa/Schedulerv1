from __future__ import annotations

import copy
from datetime import date, datetime, timedelta
import hashlib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.calendar_view import (
    CALENDAR_STATUS_STYLES,
    CALENDAR_VIEW_MODES,
    DAILY_BREAKDOWN_COLUMNS,
    DEFAULT_CALENDAR_EVENTS_PATH,
    OCCURRENCE_COLUMNS,
    SPECIAL_EVENT_TYPES,
    CalendarFilterState,
    SpecialDateEvent,
    build_calendar_occurrences,
    build_daily_calendar_figure,
    build_floorplan_link_target,
    build_monthly_calendar_figure,
    build_weekly_calendar_figure,
    default_special_events,
    default_term_window,
    get_view_date_range,
    inspect_calendar_occurrence,
    load_special_events,
    navigate_calendar,
    occurrences_to_dataframe,
    save_special_events,
    set_calendar_view_mode,
    summarize_calendar_period,
)
from src.editor import (
    create_section,
    delete_section,
    lay_off_instructor,
    update_section,
)
from src.floorplan import get_floor_plan_snapshot
from src.generator import load_dataset
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student
from src.optimizer import optimize_schedule

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_synthetic_schedule() -> SemesterSchedule:
    courses = [
        Course("CS101", "Intro to Programming", 3, False, [], 1),
        Course("CS102", "Discrete Math", 3, False, [], 1),
        Course("CS201", "Data Structures Lab", 3, True, [], 2),
        Course("CS202", "Operating Systems", 3, False, [], 2),
    ]
    rooms = [
        Room("A101", "Bldg-A", 10.0, 10.0, 30, False, floor=1),
        Room("A201", "Bldg-A", 10.0, 10.0, 25, False, floor=2),
        Room("A-LAB1", "Bldg-A", 25.0, 10.0, 20, True, floor=1),
        Room("B101", "Bldg-B", 350.0, 350.0, 40, False, floor=1),
    ]
    instructors = [
        Instructor("I1", "Prof. Ada Lovelace", "CS", is_active=True),
        Instructor("I2", "Prof. Alan Turing", "CS", is_active=True),
        Instructor("I3", "Prof. Grace Hopper", "CS", is_active=True),
    ]
    students = [
        Student("S1", False, 1, [], "Y1-B1"),
        Student("S2", True, 1, [], None),
        Student("S3", False, 2, [], "Y2-B1"),
        Student("S4", True, 2, [], None),
    ]
    sections = [
        Section("SEC-MON-1", "CS101", "I1", "A101", "Mon", 9, 11, ["S1", "S2"], is_pinned=True),
        Section("SEC-MON-2", "CS201", "I2", "A-LAB1", "Mon", 13, 15, ["S3"]),
        Section("SEC-TUE-1", "CS102", "I2", "A201", "Tue", 10, 12, ["S1", "S4"]),
        Section("SEC-WED-1", "CS202", "I3", "B101", "Wed", 14, 16, ["S2", "S3", "S4"]),
        Section("SEC-FRI-1", "CS101", "I1", "B101", "Fri", 8, 10, ["S1"]),
    ]
    return SemesterSchedule(
        semester_id=1,
        courses=courses,
        rooms=rooms,
        instructors=instructors,
        students=students,
        sections=sections,
        student_outcomes={"S1": 0, "S2": 0, "S3": 0, "S4": 0},
    )


def _hash_data_json_files() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(DATA_DIR.glob("*.json")):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def test_constants_and_distinct_status_styles() -> None:
    assert CALENDAR_VIEW_MODES == ("Daily", "Weekly", "Monthly")
    assert SPECIAL_EVENT_TYPES == ("holiday", "examination", "suspended")
    assert DEFAULT_CALENDAR_EVENTS_PATH == Path("data") / "calendar_events.json"

    expected_statuses = {
        "scheduled",
        "conflict",
        "unstaffed",
        "cancelled",
        "examination",
        "holiday",
    }
    assert set(CALENDAR_STATUS_STYLES.keys()) == expected_statuses

    colors = [style["color"] for style in CALENDAR_STATUS_STYLES.values()]
    fills = [style["fill"] for style in CALENDAR_STATUS_STYLES.values()]
    labels = [style["label"] for style in CALENDAR_STATUS_STYLES.values()]
    symbols = [style["symbol"] for style in CALENDAR_STATUS_STYLES.values()]
    badges = [style["badge"] for style in CALENDAR_STATUS_STYLES.values()]

    assert len(set(colors)) == len(expected_statuses)
    assert len(set(fills)) == len(expected_statuses)
    assert len(set(labels)) == len(expected_statuses)
    assert len(set(symbols)) == len(expected_statuses)
    assert len(set(badges)) == len(expected_statuses)
    assert all(c.startswith("#") and len(c) == 7 for c in colors)


def test_term_window_default_special_events_and_persistence(tmp_path: Path) -> None:
    for ref in (date(2026, 4, 15), date(2026, 5, 1), date(2026, 1, 3)):
        term_start, term_end = default_term_window(ref)
        assert term_start.weekday() == 0
        assert (term_end - term_start).days == 16 * 7 - 1
        assert term_start <= ref <= term_end

        events = default_special_events(ref)
        event_types = {e.event_type for e in events}
        assert event_types == {"holiday", "examination", "suspended"}
        assert all(term_start <= e.event_date <= term_end for e in events)

        week_start, week_end = get_view_date_range("Weekly", ref)
        week_types = {e.event_type for e in events if week_start <= e.event_date <= week_end}
        assert week_types == {"holiday", "examination", "suspended"}

        month_start, month_end = get_view_date_range("Monthly", ref)
        month_types = {
            e.event_type for e in events if month_start <= e.event_date <= month_end
        }
        assert month_types == {"holiday", "examination", "suspended"}

    missing = tmp_path / "does_not_exist.json"
    assert load_special_events(missing) == []

    sample_events = default_special_events(date(2026, 4, 15))
    saved_path = save_special_events(sample_events, tmp_path / "calendar_events.json")
    assert saved_path.exists()
    reloaded = load_special_events(saved_path)
    assert reloaded == sample_events

    with pytest.raises(ValueError):
        SpecialDateEvent("E-BAD", "unknown", "Bad", date(2026, 4, 15))
    with pytest.raises(ValueError):
        SpecialDateEvent("E-HALF", "examination", "Half", date(2026, 4, 15), start_hour=9)
    with pytest.raises(ValueError):
        SpecialDateEvent("E-RANGE", "suspended", "Bad Hours", date(2026, 4, 15), 12, 10)


def test_date_ranges_and_daily_weekly_monthly_occurrences() -> None:
    schedule = _make_synthetic_schedule()

    # Daily: Monday 2026-04-13
    d_start, d_end = get_view_date_range("Daily", date(2026, 4, 13))
    assert (d_start, d_end) == (date(2026, 4, 13), date(2026, 4, 13))
    daily_occs = build_calendar_occurrences(schedule, start_date=d_start, end_date=d_end)
    assert [o.section_id for o in daily_occs] == ["SEC-MON-1", "SEC-MON-2"]

    # Weekly: Wed 2026-04-15 -> Mon 2026-04-13 through Sun 2026-04-19
    w_start, w_end = get_view_date_range("Weekly", date(2026, 4, 15))
    assert (w_start, w_end) == (date(2026, 4, 13), date(2026, 4, 19))
    weekly_occs = build_calendar_occurrences(schedule, start_date=w_start, end_date=w_end)
    assert {o.section_id for o in weekly_occs} == {sec.section_id for sec in schedule.sections}
    assert len(weekly_occs) == len(schedule.sections)

    # Monthly: April 2026 has 4 Mondays, 4 Tuesdays, 5 Wednesdays, 4 Fridays
    m_start, m_end = get_view_date_range("Monthly", date(2026, 4, 15))
    assert (m_start, m_end) == (date(2026, 4, 1), date(2026, 4, 30))
    monthly_occs = build_calendar_occurrences(schedule, start_date=m_start, end_date=m_end)
    # Mon(4)*2 + Tue(4)*1 + Wed(5)*1 + Fri(4)*1 = 8 + 4 + 5 + 4 = 21
    assert len(monthly_occs) == 21

    # Leap year month end check
    assert get_view_date_range("Monthly", date(2024, 2, 10)) == (
        date(2024, 2, 1),
        date(2024, 2, 29),
    )

    # Term window excludes dates outside the term
    restricted = build_calendar_occurrences(
        schedule,
        start_date=m_start,
        end_date=m_end,
        term_window=(date(2026, 4, 13), date(2026, 4, 19)),
    )
    assert len(restricted) == len(weekly_occs)

    df = occurrences_to_dataframe(weekly_occs)
    assert list(df.columns) == OCCURRENCE_COLUMNS
    assert len(df) == len(weekly_occs)
    empty_df = occurrences_to_dataframe([])
    assert list(empty_df.columns) == OCCURRENCE_COLUMNS
    assert empty_df.empty


def test_all_six_filters_individually_and_combined() -> None:
    schedule = _make_synthetic_schedule()
    w_start, w_end = get_view_date_range("Weekly", date(2026, 4, 15))

    # 1. instructor_ids
    by_inst = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(instructor_ids=["I2"]),
    )
    assert {o.section_id for o in by_inst} == {"SEC-MON-2", "SEC-TUE-1"}

    # 2. student_ids
    by_student = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(student_ids=["S4"]),
    )
    assert {o.section_id for o in by_student} == {"SEC-TUE-1", "SEC-WED-1"}

    # 3. section_ids
    by_section = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(section_ids=["SEC-MON-1", "SEC-FRI-1"]),
    )
    assert {o.section_id for o in by_section} == {"SEC-MON-1", "SEC-FRI-1"}

    # 4. course_ids
    by_course = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(course_ids=["CS101"]),
    )
    assert {o.section_id for o in by_course} == {"SEC-MON-1", "SEC-FRI-1"}

    # 5. room_ids
    by_room = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(room_ids=["B101"]),
    )
    assert {o.section_id for o in by_room} == {"SEC-WED-1", "SEC-FRI-1"}

    # 6. buildings
    by_building = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(buildings=["Bldg-A"]),
    )
    assert {o.section_id for o in by_building} == {"SEC-MON-1", "SEC-MON-2", "SEC-TUE-1"}

    # Combined AND across multiple filter dimensions
    combined = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(
            instructor_ids=["I1"],
            student_ids=["S1"],
            course_ids=["CS101"],
            buildings=["Bldg-B"],
        ),
    )
    assert [o.section_id for o in combined] == ["SEC-FRI-1"]

    # Combined filters with no intersection
    empty = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        filters=CalendarFilterState(instructor_ids=["I3"], buildings=["Bldg-A"]),
    )
    assert empty == []


def test_navigation_and_view_switching_preserve_all_active_filters() -> None:
    initial = CalendarFilterState(
        view_mode="Daily",
        selected_date=date(2026, 1, 31),
        instructor_ids=["I1", "I2"],
        student_ids=["S1"],
        section_ids=["SEC-MON-1"],
        course_ids=["CS101"],
        room_ids=["A101"],
        buildings=["Bldg-A"],
    )

    def assert_filters_preserved(state: CalendarFilterState) -> None:
        assert state.instructor_ids == ["I1", "I2"]
        assert state.student_ids == ["S1"]
        assert state.section_ids == ["SEC-MON-1"]
        assert state.course_ids == ["CS101"]
        assert state.room_ids == ["A101"]
        assert state.buildings == ["Bldg-A"]

    # Daily navigation
    next_day = navigate_calendar(initial, "next")
    assert next_day.selected_date == date(2026, 2, 1)
    assert next_day.view_mode == "Daily"
    assert_filters_preserved(next_day)

    prev_day = navigate_calendar(initial, "prev")
    assert prev_day.selected_date == date(2026, 1, 30)
    assert_filters_preserved(prev_day)

    # Switch to Weekly and navigate
    weekly = set_calendar_view_mode(initial, "Weekly")
    assert weekly.view_mode == "Weekly"
    assert weekly.selected_date == date(2026, 1, 31)
    assert_filters_preserved(weekly)

    next_week = navigate_calendar(weekly, "next")
    assert next_week.selected_date == date(2026, 2, 7)
    assert_filters_preserved(next_week)

    prev_week = navigate_calendar(weekly, "prev")
    assert prev_week.selected_date == date(2026, 1, 24)
    assert_filters_preserved(prev_week)

    # Switch to Monthly and test clamping + year boundaries
    monthly = set_calendar_view_mode(weekly, "Monthly")
    assert monthly.view_mode == "Monthly"
    assert_filters_preserved(monthly)

    feb_clamped = navigate_calendar(monthly, "next")
    assert feb_clamped.selected_date == date(2026, 2, 28)
    assert_filters_preserved(feb_clamped)

    dec_prev_year = navigate_calendar(monthly, "prev")
    assert dec_prev_year.selected_date == date(2025, 12, 31)
    assert_filters_preserved(dec_prev_year)

    jan_next_year = navigate_calendar(dec_prev_year, "next")
    assert jan_next_year.selected_date == date(2026, 1, 31)
    assert_filters_preserved(jan_next_year)

    # Leap year clamping
    leap_jan = CalendarFilterState(view_mode="Monthly", selected_date=date(2024, 1, 31))
    assert navigate_calendar(leap_jan, "next").selected_date == date(2024, 2, 29)

    # Today jump preserves all filters and view mode
    jumped = navigate_calendar(monthly, "today", today=date(2026, 4, 15))
    assert jumped.selected_date == date(2026, 4, 15)
    assert jumped.view_mode == "Monthly"
    assert_filters_preserved(jumped)

    # Original state was never mutated
    assert initial.view_mode == "Daily"
    assert initial.selected_date == date(2026, 1, 31)


def test_conflicts_and_unstaffed_highlighting() -> None:
    schedule = _make_synthetic_schedule()

    # Introduce room + student overlap on Monday 9-10 in A101 with S1
    with_conflict = create_section(
        schedule,
        course_id="CS102",
        instructor_id="I3",
        room_id="A101",
        day="Mon",
        start_hour=9,
        end_hour=10,
        student_ids=["S1"],
        section_id="SEC-CONFLICT",
    )
    # Lay off I2 so SEC-MON-2 and SEC-TUE-1 become unstaffed
    with_both = lay_off_instructor(with_conflict, "I2", unassign_sections=False)

    w_start, w_end = get_view_date_range("Weekly", date(2026, 4, 15))
    occs = build_calendar_occurrences(with_both, start_date=w_start, end_date=w_end)
    by_sec = {o.section_id: o for o in occs if o.section_id is not None}

    for sec_id in ("SEC-MON-1", "SEC-CONFLICT"):
        occ = by_sec[sec_id]
        assert occ.status == "conflict"
        assert occ.color == CALENDAR_STATUS_STYLES["conflict"]["color"]
        assert occ.symbol == CALENDAR_STATUS_STYLES["conflict"]["symbol"]
        assert "room_time_overlap" in occ.conflict_categories
        assert "student_time_overlap" in occ.conflict_categories

    for sec_id in ("SEC-MON-2", "SEC-TUE-1"):
        occ = by_sec[sec_id]
        assert occ.status == "unstaffed"
        assert occ.instructor_active is False
        assert occ.color == CALENDAR_STATUS_STYLES["unstaffed"]["color"]
        assert occ.symbol == CALENDAR_STATUS_STYLES["unstaffed"]["symbol"]
        assert occ.conflict_categories == ["inactive_instructor"]

    # Unaffected section stays scheduled
    assert by_sec["SEC-WED-1"].status == "scheduled"
    assert by_sec["SEC-WED-1"].conflict_categories == []

    # Unassigning sections also marks them unstaffed
    unassigned = lay_off_instructor(schedule, "I2", unassign_sections=True)
    unassigned_occs = build_calendar_occurrences(unassigned, start_date=w_start, end_date=w_end)
    unassigned_by_sec = {o.section_id: o for o in unassigned_occs if o.section_id is not None}
    assert unassigned_by_sec["SEC-MON-2"].status == "unstaffed"
    assert unassigned_by_sec["SEC-MON-2"].instructor_name == "Unassigned"


def test_special_events_holidays_exams_and_suspensions() -> None:
    schedule = _make_synthetic_schedule()
    w_start, w_end = get_view_date_range("Weekly", date(2026, 4, 15))
    # Week: Mon 2026-04-13, Tue 2026-04-14, Wed 2026-04-15, Thu 2026-04-16, Fri 2026-04-17
    events = [
        # Whole-day holiday on Friday -> cancels SEC-FRI-1 + emits holiday banner
        SpecialDateEvent(
            event_id="HOL-1",
            event_type="holiday",
            title="National Holiday",
            event_date=date(2026, 4, 17),
        ),
        # Partial suspension on Monday 13-15 -> cancels SEC-MON-2 only, NOT SEC-MON-1 (9-11)
        SpecialDateEvent(
            event_id="SUSP-1",
            event_type="suspended",
            title="Storm Suspension",
            event_date=date(2026, 4, 13),
            start_hour=13,
            end_hour=15,
        ),
        # Examination on Wednesday 14-16 -> marks SEC-WED-1 as examination + emits banner
        SpecialDateEvent(
            event_id="EXAM-1",
            event_type="examination",
            title="Midterm Exam",
            event_date=date(2026, 4, 15),
            start_hour=14,
            end_hour=16,
        ),
        # Holiday on Thursday (no scheduled classes) -> still emits banner
        SpecialDateEvent(
            event_id="HOL-EMPTY",
            event_type="holiday",
            title="Reading Day",
            event_date=date(2026, 4, 16),
        ),
    ]

    occs = build_calendar_occurrences(
        schedule,
        start_date=w_start,
        end_date=w_end,
        special_events=events,
    )
    class_by_sec = {o.section_id: o for o in occs if o.section_id is not None}
    banners = [o for o in occs if o.section_id is None]

    assert class_by_sec["SEC-MON-1"].status == "scheduled"
    assert class_by_sec["SEC-MON-1"].special_event_title is None

    assert class_by_sec["SEC-MON-2"].status == "cancelled"
    assert class_by_sec["SEC-MON-2"].special_event_title == "Storm Suspension"

    assert class_by_sec["SEC-WED-1"].status == "examination"
    assert class_by_sec["SEC-WED-1"].special_event_title == "Midterm Exam"

    assert class_by_sec["SEC-FRI-1"].status == "cancelled"
    assert class_by_sec["SEC-FRI-1"].special_event_title == "National Holiday"

    banner_statuses = {b.special_event_title: b.status for b in banners}
    assert banner_statuses == {
        "National Holiday": "holiday",
        "Storm Suspension": "cancelled",
        "Midterm Exam": "examination",
        "Reading Day": "holiday",
    }

    # Section-scoped suspension only cancels the specified section
    scoped_event = [
        SpecialDateEvent(
            event_id="SUSP-SCOPED",
            event_type="suspended",
            title="Lab Maintenance",
            event_date=date(2026, 4, 13),
            section_ids=["SEC-MON-2"],
        )
    ]
    scoped_occs = build_calendar_occurrences(
        schedule,
        start_date=date(2026, 4, 13),
        end_date=date(2026, 4, 13),
        special_events=scoped_event,
    )
    scoped_classes = {o.section_id: o for o in scoped_occs if o.section_id is not None}
    assert scoped_classes["SEC-MON-1"].status == "scheduled"
    assert scoped_classes["SEC-MON-2"].status == "cancelled"


def test_editor_mutations_and_optimizer_reflect_immediately_without_mutating_dataset() -> None:
    before_hashes = _hash_data_json_files()

    bundle = load_dataset(DATA_DIR)
    original_clean = bundle.clean_semesters[-1]
    original_snapshot = copy.deepcopy(original_clean.to_dict())

    ref_date = date(2026, 4, 13)  # Monday
    d_start, d_end = get_view_date_range("Daily", ref_date)
    w_start, w_end = get_view_date_range("Weekly", ref_date)
    m_start, m_end = get_view_date_range("Monthly", ref_date)

    # 1. Pick a conflict-free (course, room, instructor) pair with two open Monday hours
    first_course = next(c for c in original_clean.courses if not c.requires_lab)
    open_slot: tuple[str, str, int, int] | None = None
    for room in original_clean.rooms:
        if room.is_lab:
            continue
        room_busy = {
            h
            for sec in original_clean.sections
            if sec.room_id == room.room_id and sec.day == "Mon"
            for h in range(sec.start_hour, sec.end_hour)
        }
        for inst in original_clean.instructors:
            if not inst.is_active:
                continue
            inst_busy = {
                h
                for sec in original_clean.sections
                if sec.instructor_id == inst.instructor_id and sec.day == "Mon"
                for h in range(sec.start_hour, sec.end_hour)
            }
            free_hours = [h for h in range(8, 18) if h not in room_busy and h not in inst_busy]
            if len(free_hours) >= 2:
                open_slot = (room.room_id, inst.instructor_id, free_hours[0], free_hours[1])
                break
        if open_slot is not None:
            break
    assert open_slot is not None
    free_room_id, free_inst_id, start_h1, start_h2 = open_slot

    edited = create_section(
        original_clean,
        course_id=first_course.course_id,
        instructor_id=free_inst_id,
        room_id=free_room_id,
        day="Mon",
        start_hour=start_h1,
        end_hour=start_h1 + 1,
        student_ids=[],
        section_id="SEC-LIVE-NEW",
    )
    for start, end in ((d_start, d_end), (w_start, w_end), (m_start, m_end)):
        ids = {
            o.section_id
            for o in build_calendar_occurrences(edited, start_date=start, end_date=end)
            if o.section_id is not None
        }
        assert "SEC-LIVE-NEW" in ids

    # 2. Update section time to second open Monday slot
    updated = update_section(edited, "SEC-LIVE-NEW", start_hour=start_h2, end_hour=start_h2 + 1)
    updated_daily = [
        o
        for o in build_calendar_occurrences(updated, start_date=d_start, end_date=d_end)
        if o.section_id == "SEC-LIVE-NEW"
    ]
    assert len(updated_daily) == 1
    assert (updated_daily[0].start_hour, updated_daily[0].end_hour) == (start_h2, start_h2 + 1)
    assert updated_daily[0].status == "scheduled"

    # 3. Lay off instructor -> section immediately shows as unstaffed
    laid_off = lay_off_instructor(updated, free_inst_id)
    laid_off_occ = next(
        o
        for o in build_calendar_occurrences(laid_off, start_date=w_start, end_date=w_end)
        if o.section_id == "SEC-LIVE-NEW"
    )
    assert laid_off_occ.status == "unstaffed"

    # 4. Delete section -> disappears from Daily, Weekly, and Monthly views
    deleted = delete_section(laid_off, "SEC-LIVE-NEW")
    for start, end in ((d_start, d_end), (w_start, w_end), (m_start, m_end)):
        ids = {
            o.section_id
            for o in build_calendar_occurrences(deleted, start_date=start, end_date=end)
            if o.section_id is not None
        }
        assert "SEC-LIVE-NEW" not in ids

    # 5. Optimize a conflicted + unstaffed schedule -> calendar reflects resolved schedule
    dirty = _make_synthetic_schedule()
    dirty = create_section(
        dirty,
        course_id="CS102",
        instructor_id="I3",
        room_id="A101",
        day="Mon",
        start_hour=9,
        end_hour=10,
        student_ids=["S1"],
        section_id="SEC-OPT-CONFLICT",
    )
    dirty = lay_off_instructor(dirty, "I2")

    before_opt_occs = build_calendar_occurrences(dirty, start_date=w_start, end_date=w_end)
    assert any(o.status == "conflict" for o in before_opt_occs)
    assert any(o.status == "unstaffed" for o in before_opt_occs)

    opt_result = optimize_schedule(dirty, time_limit_seconds=5.0, seed=42)
    assert opt_result.status in ("OPTIMAL", "FEASIBLE")
    for start, end in ((w_start, w_end), (m_start, m_end)):
        after_opt_occs = build_calendar_occurrences(
            opt_result.optimized_schedule, start_date=start, end_date=end
        )
        class_statuses = {o.status for o in after_opt_occs if o.section_id is not None}
        assert class_statuses == {"scheduled"}

    # Original in-memory schedule and on-disk data/*.json remain untouched
    assert original_clean.to_dict() == original_snapshot
    assert _hash_data_json_files() == before_hashes


def test_inspector_and_floorplan_link_target() -> None:
    schedule = _make_synthetic_schedule()
    # Add a room conflict on SEC-MON-1
    conflicted = create_section(
        schedule,
        course_id="CS102",
        instructor_id="I3",
        room_id="A101",
        day="Mon",
        start_hour=9,
        end_hour=10,
        student_ids=["S3"],
        section_id="SEC-DUP",
    )
    holiday = SpecialDateEvent(
        event_id="HOL-TEST",
        event_type="holiday",
        title="Campus Holiday",
        event_date=date(2026, 4, 17),
    )

    occs = build_calendar_occurrences(
        conflicted,
        start_date=date(2026, 4, 13),
        end_date=date(2026, 4, 19),
        special_events=[holiday],
    )
    mon_occ = next(o for o in occs if o.section_id == "SEC-MON-1")
    info = inspect_calendar_occurrence(conflicted, mon_occ)

    assert info["section_id"] == "SEC-MON-1"
    assert info["course_id"] == "CS101"
    assert info["course_name"] == "Intro to Programming"
    assert info["instructor_id"] == "I1"
    assert info["instructor_name"] == "Prof. Ada Lovelace"
    assert info["instructor_active"] is True
    assert info["room_id"] == "A101"
    assert info["building"] == "Bldg-A"
    assert info["floor"] == 1
    assert info["capacity"] == 30
    assert info["enrolled_students"] == ["S1", "S2"]
    assert info["enrolled_count"] == 2
    assert info["irregular_student_count"] == 1  # S2 is irregular
    assert info["is_pinned"] is True
    assert len(info["conflicts"]) >= 1
    assert "room_time_overlap" in info["conflict_categories"]

    target = build_floorplan_link_target(mon_occ)
    assert target == {
        "building": "Bldg-A",
        "floor": 1,
        "day": "Mon",
        "hour": 9,
        "room_id": "A101",
    }
    assert info["floorplan_target"] == target

    # Floorplan target resolves directly to a valid room in get_floor_plan_snapshot
    fp_snapshot = get_floor_plan_snapshot(
        conflicted,
        building=target["building"],
        floor=target["floor"],
        day=target["day"],
        hour=target["hour"],
    )
    room_row = fp_snapshot[fp_snapshot["room_id"] == target["room_id"]]
    assert len(room_row) == 1
    assert "SEC-MON-1" in room_row.iloc[0]["section_ids"]

    # Campus-wide holiday banner returns None for floorplan target
    holiday_banner = next(o for o in occs if o.section_id is None and o.status == "holiday")
    assert build_floorplan_link_target(holiday_banner) is None
    hol_info = inspect_calendar_occurrence(conflicted, holiday_banner)
    assert hol_info["is_special_event"] is True
    assert hol_info["floorplan_target"] is None
    assert hol_info["special_event_title"] == "Campus Holiday"


def test_summarize_calendar_period_counts_and_hours() -> None:
    schedule = _make_synthetic_schedule()
    # Lay off I3 (teaches SEC-WED-1: Wed 14-16) and add conflict on Tue 10-12
    modified = lay_off_instructor(schedule, "I3")
    modified = create_section(
        modified,
        course_id="CS202",
        instructor_id="I1",
        room_id="A201",
        day="Tue",
        start_hour=10,
        end_hour=11,
        student_ids=["S2"],
        section_id="SEC-TUE-CONFLICT",
    )
    events = [
        SpecialDateEvent(
            event_id="HOL-FRI",
            event_type="holiday",
            title="Friday Holiday",
            event_date=date(2026, 4, 17),
        ),
        SpecialDateEvent(
            event_id="EXAM-MON",
            event_type="examination",
            title="Monday Exam",
            event_date=date(2026, 4, 13),
            start_hour=13,
            end_hour=15,
        ),
    ]
    w_start, w_end = get_view_date_range("Weekly", date(2026, 4, 15))
    occs = build_calendar_occurrences(
        modified,
        start_date=w_start,
        end_date=w_end,
        special_events=events,
    )
    summary = summarize_calendar_period(
        occs,
        start_date=w_start,
        end_date=w_end,
        operating_hours_per_day=10,
    )

    # Classes: SEC-MON-1 (scheduled, 2h), SEC-MON-2 (examination, 2h),
    # SEC-TUE-1 (conflict, 10-12), SEC-TUE-CONFLICT (conflict, 10-11),
    # SEC-WED-1 (unstaffed, 2h), SEC-FRI-1 (cancelled by holiday, 0h active)
    assert summary["total_classes"] == 6
    assert summary["scheduled_classes"] == 1
    assert summary["conflict_classes"] == 2
    assert summary["unstaffed_classes"] == 1
    assert summary["cancelled_classes"] == 1
    assert summary["examination_events"] == 1
    assert summary["holiday_events"] == 1

    # Active hours: Mon=4h (9-11 & 13-15), Tue=2h (10-12), Wed=2h (14-16), Thu=0, Fri=0 (cancelled), Sat=0, Sun=0 => 8h
    assert summary["scheduled_hours"] == 8
    assert summary["available_hours"] == 7 * 10 - 8

    breakdown = summary["daily_breakdown"]
    assert isinstance(breakdown, pd.DataFrame)
    assert list(breakdown.columns) == DAILY_BREAKDOWN_COLUMNS
    assert len(breakdown) == 7
    assert int(breakdown["scheduled_hours"].sum()) == summary["scheduled_hours"]
    assert int(breakdown["available_hours"].sum()) == summary["available_hours"]
    assert int(breakdown["classes"].sum()) == summary["total_classes"]
    assert int(breakdown["cancelled"].sum()) == summary["cancelled_classes"]

    # Friday holiday cancelled classes consume 0 scheduled hours
    fri_row = breakdown[breakdown["date"] == date(2026, 4, 17)].iloc[0]
    assert int(fri_row["cancelled"]) == 1
    assert int(fri_row["scheduled_hours"]) == 0
    assert int(fri_row["available_hours"]) == 10


def test_plotly_figures_daily_weekly_monthly_and_current_time_highlights() -> None:
    schedule = _make_synthetic_schedule()
    events = default_special_events(date(2026, 4, 15))
    now_dt = datetime(2026, 4, 15, 10, 30)

    # Daily figure on now.date() -> includes red dashed Now line and annotation
    d_start, d_end = get_view_date_range("Daily", date(2026, 4, 15))
    daily_occs = build_calendar_occurrences(
        schedule, start_date=d_start, end_date=d_end, special_events=events
    )
    daily_fig = build_daily_calendar_figure(
        daily_occs, selected_date=date(2026, 4, 15), now=now_dt
    )
    assert isinstance(daily_fig, go.Figure)
    assert len(daily_fig.data) >= 1
    daily_shapes = list(daily_fig.layout.shapes or [])
    assert any(
        s.type == "line" and s.line.color == "#D32F2F" and s.line.dash == "dash"
        for s in daily_shapes
    )
    assert any("Now" in str(a.text) for a in (daily_fig.layout.annotations or []))

    # Daily figure on a different date -> no red dashed Now line
    other_day_fig = build_daily_calendar_figure(
        daily_occs, selected_date=date(2026, 4, 13), now=now_dt
    )
    assert not any(
        s.type == "line" and s.line.color == "#D32F2F"
        for s in (other_day_fig.layout.shapes or [])
    )

    # Weekly figure containing now.date() -> today column highlight + Now line
    w_start, w_end = get_view_date_range("Weekly", date(2026, 4, 15))
    weekly_occs = build_calendar_occurrences(
        schedule, start_date=w_start, end_date=w_end, special_events=events
    )
    weekly_fig = build_weekly_calendar_figure(
        weekly_occs, selected_date=date(2026, 4, 15), now=now_dt
    )
    assert isinstance(weekly_fig, go.Figure)
    assert len(weekly_fig.data) >= 1
    weekly_shapes = list(weekly_fig.layout.shapes or [])
    assert any(
        s.type == "line" and s.line.color == "#D32F2F" and s.line.dash == "dash"
        for s in weekly_shapes
    )
    assert any("(Today)" in str(lbl) for lbl in weekly_fig.layout.xaxis.ticktext)

    # Weekly figure for a different week -> no Now line
    other_week_fig = build_weekly_calendar_figure(
        [], selected_date=date(2026, 4, 15) + timedelta(days=14), now=now_dt
    )
    assert isinstance(other_week_fig, go.Figure)
    assert len(other_week_fig.data) >= 1
    assert not any(
        s.type == "line" and s.line.color == "#D32F2F"
        for s in (other_week_fig.layout.shapes or [])
    )

    # Monthly figure containing now.date() -> today highlight border & badge
    m_start, m_end = get_view_date_range("Monthly", date(2026, 4, 15))
    monthly_occs = build_calendar_occurrences(
        schedule, start_date=m_start, end_date=m_end, special_events=events
    )
    monthly_fig = build_monthly_calendar_figure(
        monthly_occs, selected_date=date(2026, 4, 15), now=now_dt
    )
    assert isinstance(monthly_fig, go.Figure)
    assert len(monthly_fig.data) >= 1
    monthly_shapes = list(monthly_fig.layout.shapes or [])
    assert any(
        s.type == "rect" and s.line.color == "#D32F2F" and s.line.width >= 3.0
        for s in monthly_shapes
    )
    all_texts = [
        str(t) for trace in monthly_fig.data for t in (getattr(trace, "text", None) or [])
    ]
    assert any("Today" in text for text in all_texts)

    # All three calendar figures keep an explicit, bottom-docked legend that never collides with top headers
    for fig in (daily_fig, weekly_fig, monthly_fig):
        assert fig.layout.showlegend is True
        assert fig.layout.legend.orientation == "h"
        assert float(fig.layout.legend.y) < 0.0
        assert int(fig.layout.margin.b) >= 75

    # HTML pastel schedule grid renders rounded cards, 12-hour labels, and Light/Dark Navy tones
    from src.calendar_view import build_schedule_grid_html

    light_html = build_schedule_grid_html(
        weekly_occs,
        view_mode="Weekly",
        selected_date=date(2026, 4, 15),
        now=now_dt,
        dark_mode=False,
        selected_occurrence_id=weekly_occs[0].occurrence_id,
    )
    assert "sg-frame" in light_html and "sg-card" in light_html and "MON" in light_html and "9 AM" in light_html
    assert "data-occ-id=" in light_html and "sg-selected" in light_html and "sg-day-ticker" in light_html
    assert "#E1F0EE" in light_html or "#E2F3EB" in light_html or "#EAE8E2" in light_html

    comp_html = (Path(__file__).resolve().parent.parent / "src" / "components" / "schedule_grid" / "index.html").read_text(encoding="utf-8")
    assert "streamlit:componentReady" in comp_html and "streamlit:setComponentValue" in comp_html and "data-occ-id" in comp_html

    dark_html = build_schedule_grid_html(
        weekly_occs, view_mode="Daily", selected_date=date(2026, 4, 15), now=now_dt, dark_mode=True
    )
    assert "#1C201E" in dark_html and "#161918" in dark_html and "sg-legend" in dark_html

    monthly_html = build_schedule_grid_html(
        monthly_occs,
        view_mode="Monthly",
        selected_date=date(2026, 4, 15),
        now=now_dt,
        dark_mode=False,
        selected_occurrence_id=monthly_occs[0].occurrence_id,
    )
    assert "April 2026" in monthly_html and "sg-m-grid" in monthly_html and "SUN" in monthly_html
    assert "data-occ-id=" in monthly_html and "data-jump-date=" in monthly_html and "sg-selected" in monthly_html

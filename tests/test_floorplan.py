from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.editor import create_section, lay_off_instructor, update_section
from src.floorplan import (
    AVAILABLE_ROOM_COLUMNS,
    BEFORE_AFTER_COLUMNS,
    DAILY_SCHEDULE_COLUMNS,
    ROOM_CONFLICT_CATEGORIES,
    ROOM_STATUS_STYLES,
    SNAPSHOT_COLUMNS,
    build_floor_plan_figure,
    compare_floor_plans_before_after,
    find_available_rooms,
    get_floor_plan_snapshot,
    inspect_room_daily_schedule,
    list_buildings_and_floors,
)
from src.generator import generate_dataset, load_dataset
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student
from src.optimizer import optimize_schedule

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_synthetic_schedule() -> SemesterSchedule:
    courses = [
        Course("CS101", "Intro to Programming", 3, False, [], 1),
        Course("CS102", "Discrete Math", 3, False, [], 1),
        Course("CS201", "Data Structures Lab", 3, True, [], 2),
        Course("CS202", "Systems Lab", 3, True, [], 2),
    ]
    rooms = [
        Room("A101", "Bldg-A", 10.0, 10.0, 30, False, floor=1),
        Room("A102", "Bldg-A", 25.0, 10.0, 2, False, floor=1),
        Room("A-LAB1", "Bldg-A", 10.0, 25.0, 25, True, floor=1),
        Room("A201", "Bldg-A", 10.0, 10.0, 30, False, floor=2),
        Room("A-LAB2", "Bldg-A", 25.0, 10.0, 25, True, floor=2),
        Room("B101", "Bldg-B", 350.0, 350.0, 40, False, floor=1),
        Room("B-LAB1", "Bldg-B", 350.0, 350.0, 35, True, floor=2),
    ]
    instructors = [
        Instructor("I1", "Prof. Ada Lovelace", "CS", is_active=True),
        Instructor("I2", "Prof. Alan Turing", "CS", is_active=True),
        Instructor("I3", "Prof. Grace Hopper", "CS", is_active=True),
    ]
    students = [
        Student("S1", False, 1, [], "Y1-B1"),
        Student("S2", False, 1, [], "Y1-B1"),
        Student("S3", False, 1, [], "Y1-B1"),
        Student("S4", False, 2, [], "Y2-B1"),
    ]
    sections = [
        Section("SEC-1", "CS101", "I1", "A101", "Mon", 9, 10, ["S1", "S2"]),
        Section("SEC-2", "CS201", "I2", "A-LAB1", "Mon", 9, 11, ["S3"]),
        Section("SEC-3", "CS102", "I3", "A201", "Mon", 11, 12, ["S4"]),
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


def _extract_room_points(fig: go.Figure) -> dict[str, tuple[float, float]]:
    points: dict[str, tuple[float, float]] = {}
    for trace in fig.data:
        if getattr(trace, "name", "").startswith("Selected:"):
            continue
        custom = list(trace.customdata or [])
        xs = list(trace.x or [])
        ys = list(trace.y or [])
        for rid, x, y in zip(custom, xs, ys):
            points[str(rid)] = (float(x), float(y))
    return points


def test_multifloor_dataset_coordinates_and_distance_invariants() -> None:
    bundle = load_dataset(DATA_DIR)
    schedule = bundle.clean_semesters[-1]

    bldg_floors = list_buildings_and_floors(schedule)
    assert bldg_floors == {
        "Bldg-A": [1, 2],
        "Bldg-B": [1, 2],
        "Bldg-C": [1, 2],
        "Bldg-D": [1, 2],
    }

    # Verify non-overlapping 2D grid coordinates within every (building, floor).
    seen_coords: dict[tuple[str, int], set[tuple[float, float]]] = {}
    for room in schedule.rooms:
        key = (room.building, room.floor)
        coord = (room.x, room.y)
        bucket = seen_coords.setdefault(key, set())
        assert coord not in bucket, f"Overlapping coordinates {coord} on {key}"
        bucket.add(coord)

    # Verify intra-building distances < 100 and inter-building distances > 250.
    for i, room_a in enumerate(schedule.rooms):
        for room_b in schedule.rooms[i + 1 :]:
            dist = room_a.distance_to(room_b)
            if room_a.building == room_b.building:
                assert dist < 100.0, f"Intra-building {room_a.room_id}-{room_b.room_id}: {dist}"
            else:
                assert dist > 250.0, f"Inter-building {room_a.room_id}-{room_b.room_id}: {dist}"

    # Larger cohorts expand onto floor 3+ cleanly.
    large_bundle = generate_dataset(seed=42, num_semesters=6, num_students=500)
    large_floors = list_buildings_and_floors(large_bundle.clean_semesters[0])
    assert 3 in large_floors["Bldg-A"]
    assert 3 in large_floors["Bldg-B"]


def test_snapshot_and_figure_plot_every_room_at_exact_coordinates() -> None:
    bundle = load_dataset(DATA_DIR)
    schedule = bundle.clean_semesters[-1]

    full_snap = get_floor_plan_snapshot(schedule, day="Mon", hour=9)
    assert list(full_snap.columns) == SNAPSHOT_COLUMNS
    assert len(full_snap) == len(schedule.rooms)

    room_by_id = {r.room_id: r for r in schedule.rooms}
    for _, row in full_snap.iterrows():
        room = room_by_id[row["room_id"]]
        assert row["building"] == room.building
        assert row["floor"] == room.floor
        assert row["x"] == room.x
        assert row["y"] == room.y

    for building, floors in list_buildings_and_floors(schedule).items():
        for floor in floors:
            expected_rooms = {
                r.room_id: (float(r.x), float(r.y))
                for r in schedule.rooms
                if r.building == building and r.floor == floor
            }
            selected_id = sorted(expected_rooms)[0]
            fig = build_floor_plan_figure(
                schedule,
                building=building,
                floor=floor,
                day="Mon",
                hour=9,
                selected_room_id=selected_id,
            )
            assert isinstance(fig, go.Figure)
            assert len(fig.data) >= 2
            plotted = _extract_room_points(fig)
            assert plotted == expected_rooms
            assert any(t.name == f"Selected: {selected_id}" for t in fig.data)


def test_status_classification_priority_symbols_and_empty_figure() -> None:
    assert ROOM_CONFLICT_CATEGORIES == frozenset(
        {"room_time_overlap", "room_under_capacity", "lab_in_non_lab_room"}
    )
    assert set(ROOM_STATUS_STYLES.keys()) == {"available", "occupied", "conflict", "unstaffed"}

    # All 8 (status, is_lab) combinations map to distinct valid symbols.
    symbols = {
        style[key]
        for style in ROOM_STATUS_STYLES.values()
        for key in ("symbol", "lab_symbol")
    }
    assert len(symbols) == 8

    sched = _make_synthetic_schedule()
    # Lay off I2 (teaching lab SEC-2 in A-LAB1) -> unstaffed lab.
    sched = lay_off_instructor(sched, "I2", unassign_sections=False)
    # Create an under-capacity section in A102 with an inactive instructor I2:
    # conflict priority MUST beat unstaffed priority.
    sched = create_section(
        sched,
        course_id="CS101",
        instructor_id="I2",
        room_id="A102",
        day="Mon",
        start_hour=9,
        end_hour=10,
        student_ids=["S1", "S2", "S3"],
        section_id="SEC-OVERCAP",
    )

    snap = get_floor_plan_snapshot(sched, building="Bldg-A", floor=1, day="Mon", hour=9)
    by_room = snap.set_index("room_id")

    assert by_room.loc["A101", "status"] == "occupied"
    assert by_room.loc["A101", "symbol"] == ROOM_STATUS_STYLES["occupied"]["symbol"]
    assert by_room.loc["A101", "has_conflict"] == False
    assert by_room.loc["A101", "has_unstaffed"] == False

    assert by_room.loc["A-LAB1", "status"] == "unstaffed"
    assert by_room.loc["A-LAB1", "symbol"] == ROOM_STATUS_STYLES["unstaffed"]["lab_symbol"]
    assert by_room.loc["A-LAB1", "has_conflict"] == False
    assert by_room.loc["A-LAB1", "has_unstaffed"] == True

    assert by_room.loc["A102", "status"] == "conflict"
    assert by_room.loc["A102", "symbol"] == ROOM_STATUS_STYLES["conflict"]["symbol"]
    assert by_room.loc["A102", "has_conflict"] == True
    assert by_room.loc["A102", "has_unstaffed"] == True
    assert "room_under_capacity" in by_room.loc["A102", "conflict_categories"]

    # Floor 2 rooms are available at Mon 09:00.
    snap_f2 = get_floor_plan_snapshot(sched, building="Bldg-A", floor=2, day="Mon", hour=9)
    by_room_f2 = snap_f2.set_index("room_id")
    assert by_room_f2.loc["A201", "status"] == "available"
    assert by_room_f2.loc["A201", "symbol"] == ROOM_STATUS_STYLES["available"]["symbol"]
    assert by_room_f2.loc["A-LAB2", "status"] == "available"
    assert by_room_f2.loc["A-LAB2", "symbol"] == ROOM_STATUS_STYLES["available"]["lab_symbol"]

    # Empty floor returns a valid Plotly figure with an annotation.
    empty_fig = build_floor_plan_figure(
        sched, building="Unknown-Bldg", floor=9, day="Mon", hour=9
    )
    assert isinstance(empty_fig, go.Figure)
    assert len(empty_fig.data) == 0
    assert len(empty_fig.layout.annotations) == 1

    with pytest.raises(ValueError):
        get_floor_plan_snapshot(sched, day="Sun", hour=9)
    with pytest.raises(ValueError):
        get_floor_plan_snapshot(sched, day="Mon", hour=20)


def test_detects_all_room_conflict_types_and_unstaffed_in_snapshot_and_daily_inspection() -> None:
    sched = _make_synthetic_schedule()

    # 1. Partial room_time_overlap in A101: SEC-1 is 9-10, add SEC-OVL at 9-11.
    sched = create_section(
        sched,
        course_id="CS102",
        instructor_id="I3",
        room_id="A101",
        day="Mon",
        start_hour=9,
        end_hour=11,
        student_ids=["S4"],
        section_id="SEC-OVL",
    )
    # 2. room_under_capacity in A102 (capacity 2, 3 students).
    sched = create_section(
        sched,
        course_id="CS101",
        instructor_id="I3",
        room_id="A102",
        day="Mon",
        start_hour=13,
        end_hour=14,
        student_ids=["S1", "S2", "S3"],
        section_id="SEC-UNDERCAP",
    )
    # 3. lab_in_non_lab_room in A201 (non-lab room hosting CS202 lab).
    sched = create_section(
        sched,
        course_id="CS202",
        instructor_id="I1",
        room_id="A201",
        day="Mon",
        start_hour=13,
        end_hour=15,
        student_ids=["S1"],
        section_id="SEC-NONLAB",
    )
    # 4. inactive_instructor via lay_off_instructor (unassign_sections=True) on I2 -> A-LAB1 unstaffed.
    sched = lay_off_instructor(sched, "I2", unassign_sections=True)

    # At Mon 09:00, A101 has room_time_overlap; at Mon 10:00, only SEC-OVL is active so A101 is occupied.
    snap_09 = get_floor_plan_snapshot(sched, building="Bldg-A", day="Mon", hour=9).set_index("room_id")
    assert snap_09.loc["A101", "status"] == "conflict"
    assert snap_09.loc["A101", "conflict_categories"] == ["room_time_overlap"]
    assert snap_09.loc["A-LAB1", "status"] == "unstaffed"
    assert snap_09.loc["A-LAB1", "has_unstaffed"] == True

    snap_10 = get_floor_plan_snapshot(sched, building="Bldg-A", day="Mon", hour=10).set_index("room_id")
    assert snap_10.loc["A101", "status"] == "occupied"
    assert snap_10.loc["A101", "conflict_categories"] == []

    # At Mon 13:00, A102 has room_under_capacity and A201 has lab_in_non_lab_room.
    snap_13 = get_floor_plan_snapshot(sched, building="Bldg-A", day="Mon", hour=13).set_index("room_id")
    assert snap_13.loc["A102", "status"] == "conflict"
    assert snap_13.loc["A102", "conflict_categories"] == ["room_under_capacity"]
    assert snap_13.loc["A102", "utilization_pct"] == 150.0
    assert snap_13.loc["A201", "status"] == "conflict"
    assert snap_13.loc["A201", "conflict_categories"] == ["lab_in_non_lab_room"]

    # Daily inspection for A101, A201, and A-LAB1.
    summary_a101, daily_a101 = inspect_room_daily_schedule(sched, "A101", "Mon")
    assert list(daily_a101.columns) == DAILY_SCHEDULE_COLUMNS
    assert summary_a101["room_id"] == "A101"
    assert summary_a101["building"] == "Bldg-A"
    assert summary_a101["floor"] == 1
    assert summary_a101["total_sections_today"] == 2
    assert summary_a101["conflict_count"] == 1
    assert summary_a101["unstaffed_count"] == 0
    assert daily_a101["section_id"].tolist() == ["SEC-1", "SEC-OVL"]
    assert all("room_time_overlap" in issues for issues in daily_a101["issues"])

    summary_a201, daily_a201 = inspect_room_daily_schedule(sched, "A201", "Mon")
    assert summary_a201["total_sections_today"] == 2
    assert summary_a201["conflict_count"] == 1
    assert daily_a201["section_id"].tolist() == ["SEC-3", "SEC-NONLAB"]
    assert daily_a201.loc[daily_a201["section_id"] == "SEC-3", "issues"].iloc[0] == []
    assert daily_a201.loc[daily_a201["section_id"] == "SEC-NONLAB", "issues"].iloc[0] == [
        "lab_in_non_lab_room"
    ]

    summary_lab, daily_lab = inspect_room_daily_schedule(sched, "A-LAB1", "Mon")
    assert summary_lab["total_sections_today"] == 1
    assert summary_lab["conflict_count"] == 0
    assert summary_lab["unstaffed_count"] == 1
    assert daily_lab.iloc[0]["instructor_active"] == False
    assert daily_lab.iloc[0]["issues"] == ["inactive_instructor"]

    with pytest.raises(ValueError):
        inspect_room_daily_schedule(sched, "NO-SUCH-ROOM", "Mon")


def test_find_available_rooms_filters_and_sorting() -> None:
    sched = _make_synthetic_schedule()

    # At Mon 09:00-11:00, A101 (9-10) and A-LAB1 (9-11) are occupied; A201 (11-12) is free.
    avail = find_available_rooms(sched, day="Mon", start_hour=9, end_hour=11, min_capacity=20)
    assert list(avail.columns) == AVAILABLE_ROOM_COLUMNS
    assert avail["room_id"].tolist() == ["A-LAB2", "A201", "B101", "B-LAB1"]

    # Lab-only filter excludes lecture rooms.
    avail_labs = find_available_rooms(
        sched, day="Mon", start_hour=9, end_hour=11, min_capacity=20, requires_lab=True
    )
    assert avail_labs["room_id"].tolist() == ["A-LAB2", "B-LAB1"]

    # Building + floor filter narrows precisely.
    avail_bldg_a_f1 = find_available_rooms(
        sched,
        day="Mon",
        start_hour=9,
        end_hour=11,
        min_capacity=1,
        building="Bldg-A",
        floor=1,
    )
    assert avail_bldg_a_f1["room_id"].tolist() == ["A102"]

    # Adjacent non-overlapping window Mon 10:00-11:00 includes A101 (ends at 10) and excludes A-LAB1 (9-11).
    avail_10 = find_available_rooms(
        sched, day="Mon", start_hour=10, end_hour=11, min_capacity=20, building="Bldg-A"
    )
    assert "A101" in avail_10["room_id"].tolist()
    assert "A-LAB1" not in avail_10["room_id"].tolist()

    with pytest.raises(ValueError):
        find_available_rooms(sched, day="Mon", start_hour=11, end_hour=10)


def test_manual_edits_and_optimization_update_floorplan_and_before_after_comparison() -> None:
    bundle = load_dataset(DATA_DIR)
    clean = copy.deepcopy(bundle.clean_semesters[-1])

    # 1. Manual edit via create_section -> room becomes occupied, then double-booked conflict.
    free_bldg_a = find_available_rooms(
        clean, day="Fri", start_hour=16, end_hour=17, min_capacity=30, building="Bldg-A"
    )
    assert not free_bldg_a.empty
    target_room = free_bldg_a.iloc[0]["room_id"]
    target_floor = int(free_bldg_a.iloc[0]["floor"])

    snap_before = get_floor_plan_snapshot(
        clean, building="Bldg-A", floor=target_floor, day="Fri", hour=16
    ).set_index("room_id")
    assert snap_before.loc[target_room, "status"] == "available"

    edited = create_section(
        clean,
        course_id="CS102",
        instructor_id=clean.instructors[0].instructor_id,
        room_id=target_room,
        day="Fri",
        start_hour=16,
        end_hour=17,
        student_ids=[],
        section_id="MANUAL-1",
    )
    snap_occupied = get_floor_plan_snapshot(
        edited, building="Bldg-A", floor=target_floor, day="Fri", hour=16
    ).set_index("room_id")
    assert snap_occupied.loc[target_room, "status"] == "occupied"

    # Lay off the assigned instructor -> room immediately flips to unstaffed.
    laid_off = lay_off_instructor(edited, clean.instructors[0].instructor_id, unassign_sections=False)
    snap_unstaffed = get_floor_plan_snapshot(
        laid_off, building="Bldg-A", floor=target_floor, day="Fri", hour=16
    ).set_index("room_id")
    assert snap_unstaffed.loc[target_room, "status"] == "unstaffed"

    # Move MANUAL-1 to another available room via update_section -> old room becomes available again.
    alt_room = free_bldg_a.iloc[1]["room_id"] if len(free_bldg_a) > 1 else "B201"
    moved = update_section(edited, "MANUAL-1", room_id=alt_room)
    snap_moved = get_floor_plan_snapshot(
        moved, building="Bldg-A", floor=target_floor, day="Fri", hour=16
    ).set_index("room_id")
    assert snap_moved.loc[target_room, "status"] == "available"

    # 2. Automatic optimization on dirty schedule + laid-off instructor -> conflicts & unstaffed drop to 0.
    dirty = copy.deepcopy(bundle.dirty_semesters[-1])
    teaching_inst = next(sec.instructor_id for sec in dirty.sections if sec.instructor_id)
    dirty_disrupted = lay_off_instructor(dirty, teaching_inst, unassign_sections=False)

    opt_result = optimize_schedule(dirty_disrupted, time_limit_seconds=15.0, seed=42)
    assert opt_result.status in ("OPTIMAL", "FEASIBLE")
    optimized = opt_result.optimized_schedule

    summary, changes_df = compare_floor_plans_before_after(dirty_disrupted, optimized)
    assert list(changes_df.columns) == BEFORE_AFTER_COLUMNS
    assert summary["before_conflict_rooms"] > 0
    assert summary["after_conflict_rooms"] == 0
    assert summary["before_unstaffed_rooms"] > 0
    assert summary["after_unstaffed_rooms"] == 0
    assert summary["moved_room_count"] == int(changes_df["room_changed"].sum())
    assert summary["moved_slot_count"] == int(changes_df["slot_changed"].sum())
    assert summary["moved_room_count"] > 0 or summary["moved_slot_count"] > 0

    # Verify build_floor_plan_figure also reflects zero conflict/unstaffed rooms after optimization.
    for building, floors in list_buildings_and_floors(optimized).items():
        for floor in floors:
            snap_after = get_floor_plan_snapshot(
                optimized, building=building, floor=floor, day="Mon", hour=9
            )
            assert not snap_after["has_conflict"].any()
            assert not snap_after["has_unstaffed"].any()
            fig_after = build_floor_plan_figure(
                optimized, building=building, floor=floor, day="Mon", hour=9
            )
            trace_names = [t.name for t in fig_after.data]
            assert not any(name.startswith("Conflict") for name in trace_names)
            assert not any(name.startswith("Unstaffed") for name in trace_names)

    # Filtered before/after comparison matches snapshot counts for a specific (building, floor, day, hour).
    # Pick a slot where the disrupted schedule has at least one flagged room.
    flagged_slot: tuple[str, int, str, int] | None = None
    room_by_id = {r.room_id: r for r in dirty_disrupted.rooms}
    for sec in dirty_disrupted.sections:
        if sec.instructor_id == teaching_inst:
            r = room_by_id[sec.room_id]
            flagged_slot = (r.building, r.floor, sec.day, sec.start_hour)
            break
    assert flagged_slot is not None
    bldg, flr, day, hr = flagged_slot
    slot_summary, slot_changes = compare_floor_plans_before_after(
        dirty_disrupted, optimized, building=bldg, floor=flr, day=day, hour=hr
    )
    snap_slot_before = get_floor_plan_snapshot(
        dirty_disrupted, building=bldg, floor=flr, day=day, hour=hr
    )
    assert slot_summary["before_conflict_rooms"] == int(snap_slot_before["has_conflict"].sum())
    assert slot_summary["before_unstaffed_rooms"] == int(snap_slot_before["has_unstaffed"].sum())
    assert slot_summary["after_conflict_rooms"] == 0
    assert slot_summary["after_unstaffed_rooms"] == 0
    assert not slot_changes.empty

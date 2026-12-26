from __future__ import annotations

import plotly.graph_objects as go
import pytest

from src.analytics_suite import (
    analyze_teacher_workloads,
    apply_workload_transfer,
    audit_student_degree_progress,
    build_course_prerequisite_graph,
    build_room_efficiency_scorecard,
    global_search_schedule,
    suggest_room_rightsizing,
    suggest_workload_transfers,
)
from src.checker import check_schedule
from src.generator import load_dataset
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student
from src.replacements import apply_replacement_room


@pytest.fixture(scope="module")
def clean_schedule() -> SemesterSchedule:
    return load_dataset("data").clean_semesters[-1]


def test_global_search_ranks_entities_and_enforces_student_privacy(clean_schedule: SemesterSchedule) -> None:
    assert global_search_schedule(clean_schedule, "   ") == []

    first_room = clean_schedule.rooms[0]
    room_hits = global_search_schedule(clean_schedule, first_room.room_id, role="Administrator")
    assert room_hits
    assert room_hits[0]["kind"] == "room"
    assert room_hits[0]["entity_id"] == first_room.room_id
    assert room_hits[0]["jump"]["section"] == "Campus Map"

    first_inst = clean_schedule.instructors[0]
    inst_hits = global_search_schedule(clean_schedule, first_inst.name.split()[-1], role="Student")
    assert any(h["kind"] == "teacher" and h["entity_id"] == first_inst.instructor_id for h in inst_hits)

    # Students must NEVER appear in search results when role is Student or Teacher
    first_stu = clean_schedule.students[0]
    admin_stu_hits = global_search_schedule(clean_schedule, first_stu.student_id, role="Administrator")
    assert any(h["kind"] == "student" and h["entity_id"] == first_stu.student_id for h in admin_stu_hits)

    student_role_hits = global_search_schedule(clean_schedule, first_stu.student_id, role="Student")
    assert all(h["kind"] != "student" for h in student_role_hits)

    teacher_role_hits = global_search_schedule(clean_schedule, first_stu.student_id, role="Teacher")
    assert all(h["kind"] != "student" for h in teacher_role_hits)


def test_teacher_workload_equity_and_one_click_transfer() -> None:
    sched = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro CS", 3, False, [], 1),
            Course("CS102", "Data Structures", 3, False, ["CS101"], 1),
            Course("CS201", "Algorithms", 3, False, ["CS102"], 2),
        ],
        rooms=[Room("A101", "Bldg-A", 10.0, 10.0, 40, False, floor=1)],
        instructors=[
            Instructor("I1", "Prof. Heavy", "CS", is_active=True),
            Instructor("I2", "Prof. Light", "CS", is_active=True),
        ],
        students=[Student("S1", False, 1, [], "B1")],
        sections=[
            Section("SEC1", "CS101", "I1", "A101", "Mon", 8, 10, ["S1"]),
            Section("SEC2", "CS102", "I1", "A101", "Mon", 10, 12, ["S1"]),
            Section("SEC3", "CS201", "I1", "A101", "Tue", 9, 11, ["S1"]),
            Section("SEC4", "CS101", "I1", "A101", "Wed", 9, 11, ["S1"]),
            Section("SEC5", "CS102", "I1", "A101", "Thu", 9, 11, ["S1"]),
            Section("SEC6", "CS201", "I1", "A101", "Fri", 9, 11, ["S1"]),
            Section("SEC7", "CS101", "I1", "A101", "Tue", 13, 15, ["S1"]),
        ],
        student_outcomes={"S1": 1},
    )
    before = analyze_teacher_workloads(sched)
    assert before["overloaded_count"] == 1
    assert before["underloaded_count"] == 1
    assert before["streak_alert_count"] == 1  # Mon 8-10 + 10-12 = 4 consecutive hours
    assert before["equity_score"] < 60.0

    proposals = suggest_workload_transfers(sched, max_results=5)
    assert proposals
    top = proposals[0]
    assert top["from_instructor_id"] == "I1"
    assert top["to_instructor_id"] == "I2"
    assert top["same_department"] is True

    updated = apply_workload_transfer(sched, top["section_id"], top["to_instructor_id"])
    after = analyze_teacher_workloads(updated)
    assert after["equity_score"] > before["equity_score"]
    assert not any(e.severity == "hard" and e.category == "instructor_time_overlap" for e in check_schedule(updated))


def test_student_degree_audit_and_prerequisite_dag(clean_schedule: SemesterSchedule) -> None:
    stu = clean_schedule.students[0]
    aud = audit_student_degree_progress(clean_schedule, stu.student_id)
    assert aud["student_id"] == stu.student_id
    assert 0.0 <= aud["progress_pct"] <= 100.0
    assert aud["total_catalog_courses"] == len(clean_schedule.courses)
    assert aud["graduation_status"] in ("On Track", "Near Completion", "Prereq Alert", "Needs Advising", "Dropped")

    graph = build_course_prerequisite_graph(clean_schedule, dark_mode=True)
    assert len(graph["nodes"]) == len(clean_schedule.courses)
    assert isinstance(graph["figure"], go.Figure)
    assert not graph["df"].empty
    # Verify topological prereq edges exist on the catalog
    assert len(graph["edges"]) > 0
    assert graph["bottlenecks"][0]["total_unlocks"] >= graph["bottlenecks"][-1]["total_unlocks"]


def test_room_efficiency_scorecard_and_rightsizing() -> None:
    sched = SemesterSchedule(
        semester_id=1,
        courses=[Course("CS101", "Intro CS", 3, False, [], 1)],
        rooms=[
            Room("BIG1", "Bldg-A", 10.0, 10.0, 80, False, floor=1),
            Room("FIT1", "Bldg-A", 15.0, 10.0, 20, False, floor=1),
        ],
        instructors=[Instructor("I1", "Prof. Alpha", "CS", is_active=True)],
        students=[Student(f"S{k}", False, 1, [], "B1") for k in range(15)],
        sections=[
            Section("SEC1", "CS101", "I1", "BIG1", "Mon", 9, 11, [f"S{k}" for k in range(15)]),
        ],
        student_outcomes={f"S{k}": 1 for k in range(15)},
    )
    scorecard = build_room_efficiency_scorecard(sched)
    assert scorecard["oversized_total"] == 1
    assert scorecard["idle_room_count"] == 1
    assert not scorecard["building_df"].empty

    swaps = suggest_room_rightsizing(sched)
    assert len(swaps) == 1
    assert swaps[0]["from_room_id"] == "BIG1"
    assert swaps[0]["to_room_id"] == "FIT1"
    assert swaps[0]["seats_freed"] == 60
    assert swaps[0]["to_fill_pct"] > swaps[0]["from_fill_pct"]

    swapped = apply_replacement_room(sched, swaps[0]["section_id"], swaps[0]["to_room_id"])
    after = build_room_efficiency_scorecard(swapped)
    assert after["oversized_total"] == 0
    assert after["avg_seat_fill_pct"] == 75.0

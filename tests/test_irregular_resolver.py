from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from src.admin_ux import format_time_range_12h
from src.checker import check_schedule
from src.generator import load_dataset
from src.irregular_resolver import (
    _student_schedule_penalty,
    apply_replacement_course,
    reassign_irregular_sections,
    suggest_replacement_courses,
)
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student


def _sha256_data_json_files(data_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for path in sorted(data_dir.glob("*.json")):
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def test_reassign_resolves_irregular_overlap_without_touching_sections_or_regulars() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro to Programming", 3, False, [], 1),
            Course("MATH101", "Calculus I", 3, False, [], 1),
        ],
        rooms=[
            Room("A101", "Bldg-A", 10.0, 10.0, 10, False, floor=1),
            Room("A102", "Bldg-A", 20.0, 10.0, 10, False, floor=1),
            Room("A103", "Bldg-A", 30.0, 10.0, 10, False, floor=1),
        ],
        instructors=[
            Instructor("INST001", "Prof. Ada", "CS", is_active=True),
            Instructor("INST002", "Prof. Alan", "CS", is_active=True),
            Instructor("INST003", "Prof. Grace", "MATH", is_active=True),
        ],
        students=[
            Student("REG-01", False, 1, [], "B1", is_dropped=False),
            Student("REG-02", False, 1, [], "B2", is_dropped=False),
            Student("IRREG-01", True, 2, [], None, is_dropped=False),
        ],
        sections=[
            Section("S1-CS101-01", "CS101", "INST001", "A101", "Mon", 9, 11, ["REG-01", "IRREG-01"], is_pinned=True),
            Section("S1-CS101-02", "CS101", "INST002", "A102", "Tue", 10, 12, ["REG-02"], is_pinned=True),
            Section("S1-MATH101-01", "MATH101", "INST003", "A103", "Mon", 9, 11, ["IRREG-01"], is_pinned=True),
        ],
        student_outcomes={},
    )
    original_snapshot = copy.deepcopy(schedule.to_dict())

    updated, switches = reassign_irregular_sections(schedule)

    # Input schedule must not be mutated.
    assert schedule.to_dict() == original_snapshot

    # Irregular student is switched from S1-CS101-01 to S1-CS101-02.
    assert len(switches) == 1
    sw = switches[0]
    assert sw["student_id"] == "IRREG-01"
    assert sw["course_id"] == "CS101"
    assert sw["from_section_id"] == "S1-CS101-01"
    assert sw["to_section_id"] == "S1-CS101-02"
    assert format_time_range_12h(9, 11) in sw["from_slot"]
    assert format_time_range_12h(10, 12) in sw["to_slot"]
    assert "overlap" in sw["reason"].lower()

    # All section times, rooms, instructors, and regular students remain completely untouched.
    orig_by_id = {sec.section_id: sec for sec in schedule.sections}
    upd_by_id = {sec.section_id: sec for sec in updated.sections}
    for sec_id, orig_sec in orig_by_id.items():
        upd_sec = upd_by_id[sec_id]
        assert (upd_sec.day, upd_sec.start_hour, upd_sec.end_hour, upd_sec.room_id, upd_sec.instructor_id) == (
            orig_sec.day,
            orig_sec.start_hour,
            orig_sec.end_hour,
            orig_sec.room_id,
            orig_sec.instructor_id,
        )

    assert upd_by_id["S1-CS101-01"].student_ids == ["REG-01"]
    assert upd_by_id["S1-CS101-02"].student_ids == ["IRREG-01", "REG-02"]
    assert upd_by_id["S1-MATH101-01"].student_ids == ["IRREG-01"]

    # Zero hard errors remain.
    assert [err for err in check_schedule(updated) if err.severity == "hard"] == []


def test_reassign_improves_soft_comfort_and_respects_room_capacity() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("CS102", "Discrete", 3, False, [], 1),
            Course("ENG101", "Writing", 3, False, [], 1),
        ],
        rooms=[
            Room("A101", "Bldg-A", 10.0, 10.0, 10, False, floor=1),
            Room("A102", "Bldg-A", 20.0, 10.0, 10, False, floor=1),
            Room("A103", "Bldg-A", 25.0, 10.0, 1, False, floor=1),  # full room!
            Room("B201", "Bldg-B", 350.0, 350.0, 10, False, floor=1),  # far from Bldg-A
        ],
        instructors=[
            Instructor("INST001", "Prof. One", "CS", is_active=True),
            Instructor("INST002", "Prof. Two", "CS", is_active=True),
            Instructor("INST003", "Prof. Three", "ENG", is_active=True),
            Instructor("INST004", "Prof. Four", "ENG", is_active=True),
        ],
        students=[
            Student("REG-01", False, 1, [], "B1", is_dropped=False),
            Student("IRREG-GAP", True, 2, [], None, is_dropped=False),
            Student("IRREG-WALK", True, 2, [], None, is_dropped=False),
        ],
        sections=[
            # IRREG-GAP has Mon 8-10 (A101) and Mon 14-16 (A102) -> 4-hour long empty gap.
            # Alternative CS102-02 is Mon 10-12 in A102 (0 gap, close room, open seats).
            # Alternative CS102-03 is Mon 10-12 in A103 (capacity 1, already full with REG-01).
            Section("S1-CS101-01", "CS101", "INST001", "A101", "Mon", 8, 10, ["IRREG-GAP", "IRREG-WALK"]),
            Section("S1-CS102-01", "CS102", "INST002", "A102", "Mon", 14, 16, ["IRREG-GAP"]),
            Section("S1-CS102-02", "CS102", "INST002", "A102", "Mon", 10, 12, []),
            Section("S1-CS102-03", "CS102", "INST002", "A103", "Mon", 10, 12, ["REG-01"]),
            # IRREG-WALK has Mon 8-10 (A101) and back-to-back Mon 10-12 in B201 (far walk!).
            # Alternative ENG101-02 is Mon 10-12 in A103 (capacity 1, FULL with REG-01) -> MUST NOT SWITCH!
            Section("S1-ENG101-01", "ENG101", "INST003", "B201", "Mon", 10, 12, ["IRREG-WALK"]),
            Section("S1-ENG101-02", "ENG101", "INST004", "A103", "Mon", 10, 12, ["REG-01"]),
        ],
        student_outcomes={},
    )

    updated, switches = reassign_irregular_sections(schedule)
    upd_by_id = {sec.section_id: sec for sec in updated.sections}

    # IRREG-GAP switched out of the 4-hour gap into open S1-CS102-02 (NOT full S1-CS102-03).
    assert len(switches) == 1
    assert switches[0]["student_id"] == "IRREG-GAP"
    assert switches[0]["from_section_id"] == "S1-CS102-01"
    assert switches[0]["to_section_id"] == "S1-CS102-02"
    assert "IRREG-GAP" in upd_by_id["S1-CS102-02"].student_ids
    assert "IRREG-GAP" not in upd_by_id["S1-CS102-03"].student_ids

    # IRREG-WALK stayed in S1-ENG101-01 because S1-ENG101-02's room (capacity 1) is full.
    assert upd_by_id["S1-ENG101-01"].student_ids == ["IRREG-WALK"]
    assert upd_by_id["S1-ENG101-02"].student_ids == ["REG-01"]

    # Never created any room_under_capacity error.
    assert [
        err for err in check_schedule(updated) if err.category == "room_under_capacity"
    ] == []


def test_reassign_moves_out_of_over_capacity_section_and_ignores_dropped_students() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[Course("CS101", "Intro", 3, False, [], 1)],
        rooms=[
            Room("A-SM", "Bldg-A", 10.0, 10.0, 1, False, floor=1),
            Room("A-LG", "Bldg-A", 20.0, 10.0, 5, False, floor=1),
        ],
        instructors=[
            Instructor("INST001", "Prof. One", "CS", is_active=True),
            Instructor("INST002", "Prof. Two", "CS", is_active=True),
        ],
        students=[
            Student("REG-01", False, 1, [], "B1", is_dropped=False),
            Student("IRREG-01", True, 1, [], None, is_dropped=False),
            Student("IRREG-DROP", True, 1, [], None, is_dropped=True),
        ],
        sections=[
            Section("S1-CS101-01", "CS101", "INST001", "A-SM", "Mon", 9, 11, ["REG-01", "IRREG-01", "IRREG-DROP"]),
            Section("S1-CS101-02", "CS101", "INST002", "A-LG", "Tue", 9, 11, []),
        ],
        student_outcomes={},
    )

    updated, switches = reassign_irregular_sections(schedule)
    upd_by_id = {sec.section_id: sec for sec in updated.sections}

    assert len(switches) == 1
    assert switches[0]["student_id"] == "IRREG-01"
    assert switches[0]["to_section_id"] == "S1-CS101-02"
    assert "IRREG-01" in upd_by_id["S1-CS101-02"].student_ids
    # Dropped irregular student is untouched by section reassignment.
    assert "IRREG-DROP" in upd_by_id["S1-CS101-01"].student_ids


def test_suggest_replacement_courses_filters_and_ranks_correctly() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("CS201", "Data Structures", 3, False, ["CS101"], 2),
            Course("CS301", "Algorithms", 3, False, ["CS201"], 3),  # dropped course
            Course("CS202", "Comp Org", 3, False, ["CS101"], 2),  # ideal: 0 soft issues, 3 units, year 2
            Course("ENG201", "Adv Writing", 2, False, [], 2),  # 0 soft issues, 2 units (non-match)
            Course("MATH201", "Linear Algebra", 3, False, [], 2),  # long gap on Mon (14-16 vs 8-10)
            Course("PHYS101", "Physics", 3, False, [], 1),  # overlaps with student's Mon 8-10
            Course("STAT201", "Stats", 3, False, [], 2),  # full section
            Course("HIST101", "History", 3, False, [], 1),  # inactive instructor
            Course("CS401", "Machine Learning", 3, False, ["CS301"], 4),  # missing prereq CS301
            Course("ENG101", "Writing", 3, False, [], 1),  # already enrolled
        ],
        rooms=[
            Room("A101", "Bldg-A", 10.0, 10.0, 20, False, floor=1),
            Room("A102", "Bldg-A", 20.0, 10.0, 20, False, floor=2),
            Room("A-FULL", "Bldg-A", 30.0, 10.0, 1, False, floor=1),
        ],
        instructors=[
            Instructor("INST-ACT", "Dr. Active", "CS", is_active=True),
            Instructor("INST-OFF", "Dr. LaidOff", "HIST", is_active=False),
        ],
        students=[
            Student("STU-01", True, 2, ["CS101"], None, is_dropped=False),
            Student("STU-OTHER", False, 2, [], "B1", is_dropped=False),
            Student("STU-DROP", True, 2, ["CS101"], None, is_dropped=True),
        ],
        sections=[
            # Student's current class: Mon 8-10 in A101
            Section("S1-ENG101-01", "ENG101", "INST-ACT", "A101", "Mon", 8, 10, ["STU-01"]),
            # Already completed course -> excluded
            Section("S1-CS101-01", "CS101", "INST-ACT", "A101", "Tue", 10, 12, []),
            # Dropped course itself -> excluded
            Section("S1-CS301-01", "CS301", "INST-ACT", "A101", "Wed", 10, 12, []),
            # Missing prereq (CS301) -> excluded
            Section("S1-CS401-01", "CS401", "INST-ACT", "A101", "Thu", 10, 12, []),
            # Full room -> excluded
            Section("S1-STAT201-01", "STAT201", "INST-ACT", "A-FULL", "Thu", 10, 12, ["STU-OTHER"]),
            # Inactive instructor -> excluded
            Section("S1-HIST101-01", "HIST101", "INST-OFF", "A101", "Fri", 10, 12, []),
            # Overlapping slot (Mon 9-11 overlaps Mon 8-10) -> excluded
            Section("S1-PHYS101-01", "PHYS101", "INST-ACT", "A102", "Mon", 9, 11, []),
            # Valid #1: CS202 on Tue 10-12 -> 0 soft issues, 3 units (matches CS301), year 2
            Section("S1-CS202-01", "CS202", "INST-ACT", "A102", "Tue", 10, 12, ["STU-OTHER"]),
            # Valid #2: ENG201 on Wed 10-12 -> 0 soft issues, 2 units (differs from 3)
            Section("S1-ENG201-01", "ENG201", "INST-ACT", "A101", "Wed", 10, 12, []),
            # Valid #3: MATH201 on Mon 14-16 -> adds 1 long empty gap (4h after Mon 8-10)
            Section("S1-MATH201-01", "MATH201", "INST-ACT", "A101", "Mon", 14, 16, []),
        ],
        student_outcomes={},
    )

    suggestions = suggest_replacement_courses(
        schedule,
        student_id="STU-01",
        dropped_course_id="CS301",
        max_results=5,
    )

    assert [s["course_id"] for s in suggestions] == ["CS202", "ENG201", "MATH201"]

    top = suggestions[0]
    required_keys = {
        "section_id",
        "course_id",
        "course_name",
        "units",
        "day",
        "start_hour",
        "end_hour",
        "time_slot",
        "room_id",
        "building",
        "floor",
        "instructor_id",
        "instructor_name",
        "spare_seats",
        "added_soft_issues",
        "reason",
    }
    assert required_keys.issubset(top.keys())
    assert top["section_id"] == "S1-CS202-01"
    assert top["units"] == 3
    assert top["spare_seats"] == 19
    assert top["added_soft_issues"] == 0
    assert format_time_range_12h(10, 12) in top["time_slot"]
    assert suggestions[2]["added_soft_issues"] == 1

    # Dropped student gets empty list; unknown student raises ValueError.
    assert suggest_replacement_courses(schedule, "STU-DROP", "CS301") == []
    with pytest.raises(ValueError):
        suggest_replacement_courses(schedule, "STU-NO-SUCH", "CS301")


def test_apply_replacement_course_swaps_cleanly_and_rejects_invalid_moves() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("CS201", "Data Structures", 3, False, ["CS101"], 2),
            Course("ENG101", "Writing", 3, False, [], 1),
            Course("MATH101", "Calc", 3, False, [], 1),
        ],
        rooms=[
            Room("A101", "Bldg-A", 10.0, 10.0, 10, False, floor=1),
            Room("A-FULL", "Bldg-A", 20.0, 10.0, 1, False, floor=1),
        ],
        instructors=[Instructor("INST-1", "Prof. One", "CS", is_active=True)],
        students=[
            Student("STU-1", True, 2, [], None, is_dropped=False),
            Student("STU-2", False, 1, [], "B1", is_dropped=False),
            Student("STU-DROP", True, 1, [], None, is_dropped=True),
        ],
        sections=[
            # STU-1 is currently in CS201 (missing prereq CS101) at Mon 9-11
            Section("S1-CS201-01", "CS201", "INST-1", "A101", "Mon", 9, 11, ["STU-1"]),
            # ENG101 is ALSO at Mon 9-11 -> valid ONLY when S1-CS201-01 is removed first!
            Section("S1-ENG101-01", "ENG101", "INST-1", "A101", "Mon", 9, 11, []),
            # MATH101 is full (capacity 1)
            Section("S1-MATH101-01", "MATH101", "INST-1", "A-FULL", "Tue", 9, 11, ["STU-2"]),
            # CS101 is open and conflict-free
            Section("S1-CS101-01", "CS101", "INST-1", "A101", "Wed", 9, 11, []),
        ],
        student_outcomes={},
    )
    original_snapshot = copy.deepcopy(schedule.to_dict())

    # Swapping S1-CS201-01 -> S1-ENG101-01 succeeds without mutating original schedule.
    swapped = apply_replacement_course(
        schedule,
        student_id="STU-1",
        replacement_section_id="S1-ENG101-01",
        remove_from_section_id="S1-CS201-01",
    )
    assert schedule.to_dict() == original_snapshot
    swapped_by_id = {sec.section_id: sec for sec in swapped.sections}
    assert "STU-1" not in swapped_by_id["S1-CS201-01"].student_ids
    assert "STU-1" in swapped_by_id["S1-ENG101-01"].student_ids

    # Without removing S1-CS201-01, enrolling in S1-ENG101-01 creates an overlap -> ValueError.
    with pytest.raises(ValueError):
        apply_replacement_course(schedule, "STU-1", "S1-ENG101-01")

    # Full room -> ValueError.
    with pytest.raises(ValueError):
        apply_replacement_course(schedule, "STU-1", "S1-MATH101-01")

    # Missing prerequisite (STU-2 has not completed CS101) -> ValueError.
    with pytest.raises(ValueError):
        apply_replacement_course(schedule, "STU-2", "S1-CS201-01")

    # Dropped student -> ValueError.
    with pytest.raises(ValueError):
        apply_replacement_course(schedule, "STU-DROP", "S1-CS101-01")

    # Original schedule still completely unchanged after all errors.
    assert schedule.to_dict() == original_snapshot


def test_student_schedule_penalty_exact_tuple() -> None:
    courses = {
        "C1": Course("C1", "One", 4, False, [], 1),
        "C2": Course("C2", "Two", 4, False, [], 1),
        "C3": Course("C3", "Three", 4, False, [], 1),
    }
    rooms = {
        "R1": Room("R1", "A", 0.0, 0.0, 20, False),
        "R2": Room("R2", "B", 300.0, 0.0, 20, False),
    }
    secs = [
        Section("S1", "C1", "I1", "R1", "Mon", 8, 10, []),
        Section("S2", "C2", "I2", "R2", "Mon", 10, 12, []),  # far b2b with S1
        Section("S3", "C3", "I3", "R1", "Mon", 15, 17, []),  # 3h long gap after S2, total 12 units > 9
    ]
    assert _student_schedule_penalty(secs, courses, rooms) == (0, 1, 1, 1, 3)


def test_irregular_resolver_is_streamlit_free_and_leaves_data_json_unchanged() -> None:
    # Verify importing src.irregular_resolver in a clean Python process does NOT load streamlit.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.irregular_resolver; assert 'streamlit' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    data_dir = Path("data")
    before_digests = _sha256_data_json_files(data_dir)
    assert before_digests

    bundle = load_dataset(data_dir)
    schedule = bundle.dirty_semesters[-1]
    updated, _ = reassign_irregular_sections(schedule)
    irreg = next(s for s in updated.students if s.is_irregular and not s.is_dropped)
    suggestions = suggest_replacement_courses(updated, irreg.student_id, max_results=3)
    if suggestions:
        apply_replacement_course(updated, irreg.student_id, suggestions[0]["section_id"])

    after_digests = _sha256_data_json_files(data_dir)
    assert after_digests == before_digests

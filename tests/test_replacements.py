from __future__ import annotations

import copy
import subprocess
import sys

import pytest

from src.checker import check_schedule
from src.editor import lay_off_instructor
from src.models import (
    Course,
    Instructor,
    Room,
    Section,
    SemesterSchedule,
    Student,
)
from src.replacements import (
    apply_replacement_room,
    apply_substitute_teacher,
    find_replacement_rooms,
    find_substitute_teachers,
)


def _make_teacher_test_schedule() -> SemesterSchedule:
    return SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro to Programming", 3, False, [], 1),
            Course("CS102", "Discrete Structures", 3, False, [], 1),
            Course("MATH101", "Calculus I", 3, False, [], 1),
        ],
        rooms=[
            Room("A101", "Bldg-A", 10.0, 10.0, 30, False, floor=1),
            Room("A102", "Bldg-A", 25.0, 10.0, 30, False, floor=1),
            Room("A103", "Bldg-A", 40.0, 10.0, 30, False, floor=1),
        ],
        instructors=[
            Instructor("INST-01", "Prof. LaidOff", "CS", is_active=True),
            Instructor("INST-02", "Prof. BusyCS", "CS", is_active=True),
            Instructor("INST-03", "Prof. HeavyCS", "CS", is_active=True),
            Instructor("INST-04", "Prof. LightCS", "CS", is_active=True),
            Instructor("INST-05", "Prof. FreeMath", "MATH", is_active=True),
            Instructor("INST-06", "Prof. TieCS-A", "CS", is_active=True),
            Instructor("INST-07", "Prof. InactiveOther", "CS", is_active=False),
        ],
        students=[
            Student("S-001", False, 1, [], "B1"),
            Student("S-002", False, 1, [], "B1"),
        ],
        sections=[
            # Target section: Mon 9-11, taught by INST-01 (will be laid off).
            Section("SEC-TARGET", "CS101", "INST-01", "A101", "Mon", 9, 11, ["S-001"]),
            # Busy CS instructor overlaps Mon 10-12 with SEC-TARGET.
            Section("SEC-BUSY", "CS102", "INST-02", "A102", "Mon", 10, 12, ["S-002"]),
            # Heavy CS instructor has 2 classes (4 hrs/wk), free Mon 9-11.
            Section("SEC-H1", "CS102", "INST-03", "A101", "Tue", 9, 11, ["S-001"]),
            Section("SEC-H2", "CS102", "INST-03", "A102", "Wed", 9, 11, ["S-001"]),
            # Light CS instructor has 1 class (2 hrs/wk), free Mon 9-11.
            Section("SEC-L1", "CS101", "INST-04", "A103", "Thu", 9, 11, ["S-002"]),
            # TieCS-A has 1 class (3 hrs/wk) so INST-04 (2 hrs) must beat INST-06 (3 hrs).
            Section("SEC-T1", "CS101", "INST-06", "A103", "Fri", 9, 12, ["S-002"]),
            # FreeMath has 0 classes (0 hrs/wk), different department.
        ],
        student_outcomes={"S-001": 1, "S-002": 1},
    )


def _make_room_test_schedule() -> SemesterSchedule:
    students = [Student(f"S-{i:03d}", False, 1, [], "B1") for i in range(1, 21)]
    student_ids = [s.student_id for s in students]
    return SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro to Programming", 3, False, [], 1),
            Course("CS102L", "Programming Lab", 3, True, [], 1),
            Course("MATH101", "Calculus I", 3, False, [], 1),
        ],
        rooms=[
            # Bldg-A (x ~ 10..40, y ~ 10..25), intra-building distances <= 35 (<= 200)
            Room("A101", "Bldg-A", 10.0, 10.0, 25, False, floor=1),
            Room("A102", "Bldg-A", 20.0, 10.0, 22, False, floor=1),
            Room("A103", "Bldg-A", 30.0, 10.0, 40, False, floor=1),
            Room("A201", "Bldg-A", 10.0, 10.0, 21, False, floor=2),
            Room("A-SM", "Bldg-A", 15.0, 10.0, 10, False, floor=1),
            Room("A-BUSY", "Bldg-A", 12.0, 10.0, 20, False, floor=1),
            Room("A-LAB1", "Bldg-A", 15.0, 20.0, 25, True, floor=1),
            Room("A-LAB-SM", "Bldg-A", 20.0, 20.0, 10, True, floor=1),
            # Bldg-C (x=100, y=10): distance 90 from A101 (<= 200, no far walks, diff building)
            Room("C101", "Bldg-C", 100.0, 10.0, 20, False, floor=1),
            # Bldg-B (x=350, y=350): distance > 450 from Bldg-A (> 200 -> far_apart_back_to_back)
            Room("B201", "Bldg-B", 350.0, 350.0, 20, False, floor=1),
            Room("B-LAB1", "Bldg-B", 350.0, 360.0, 25, True, floor=1),
        ],
        instructors=[
            Instructor("INST-01", "Prof. One", "CS", is_active=True),
            Instructor("INST-02", "Prof. Two", "CS", is_active=True),
            Instructor("INST-03", "Prof. Three", "MATH", is_active=True),
            Instructor("INST-04", "Prof. Four", "CS", is_active=True),
        ],
        students=students,
        sections=[
            # Back-to-back anchor class on Mon 9-11 in A101 for all 20 students.
            Section("SEC-PREV", "MATH101", "INST-03", "A101", "Mon", 9, 11, student_ids),
            # Target regular section on Mon 11-13 in A101 (overlapping SEC-OVERLAP).
            Section("SEC-REG", "CS101", "INST-01", "A101", "Mon", 11, 13, student_ids),
            # Another section double-booked in A101 on Mon 11-13 (creates room_time_overlap).
            Section("SEC-OVERLAP", "MATH101", "INST-02", "A101", "Mon", 11, 13, []),
            # Busy room occupant in A-BUSY on Mon 12-14 (overlaps Mon 11-13).
            Section("SEC-OCCUPY", "MATH101", "INST-04", "A-BUSY", "Mon", 12, 14, []),
            # Lab section placed in a non-lab room A101 on Tue 9-11 (lab_in_non_lab_room).
            Section("SEC-LAB", "CS102L", "INST-01", "A101", "Tue", 9, 11, student_ids),
            # Under-capacity section placed in A-SM (cap 10, 20 students) on Wed 9-11.
            Section("SEC-SMALL", "CS101", "INST-01", "A-SM", "Wed", 9, 11, student_ids),
        ],
        student_outcomes={sid: 1 for sid in student_ids},
    )


def test_find_and_apply_substitute_teacher_after_layoff() -> None:
    base = _make_teacher_test_schedule()
    after_layoff = lay_off_instructor(base, "INST-01")
    before_snapshot = after_layoff.to_dict()

    errors_before = check_schedule(after_layoff)
    assert any(
        err.category == "inactive_instructor" and "SEC-TARGET" in err.section_ids
        for err in errors_before
    )

    candidates = find_substitute_teachers(after_layoff, "SEC-TARGET", max_results=10)
    candidate_ids = [c["instructor_id"] for c in candidates]

    # Laid-off (INST-01), other inactive (INST-07), and overlapping (INST-02) must be excluded.
    assert "INST-01" not in candidate_ids
    assert "INST-07" not in candidate_ids
    assert "INST-02" not in candidate_ids

    # Expected deterministic order:
    # 1. INST-04 (same dept CS, 1 section, 2 hrs)
    # 2. INST-06 (same dept CS, 1 section, 3 hrs)
    # 3. INST-03 (same dept CS, 2 sections, 4 hrs)
    # 4. INST-05 (other dept MATH, 0 sections, 0 hrs)
    assert candidate_ids == ["INST-04", "INST-06", "INST-03", "INST-05"]

    top = candidates[0]
    assert set(top.keys()) == {
        "instructor_id",
        "name",
        "department",
        "same_department",
        "current_sections",
        "current_hours",
        "score",
        "reason",
    }
    assert top["same_department"] is True
    assert top["current_sections"] == 1
    assert top["current_hours"] == 2
    assert isinstance(top["score"], float)
    assert "Same department (CS)" in top["reason"]
    assert "Mon 9:00 AM - 11:00 AM" in top["reason"]
    assert candidates[0]["score"] > candidates[1]["score"] > candidates[2]["score"] > candidates[3]["score"]
    assert candidates[-1]["same_department"] is False

    # Respects max_results limit.
    assert len(find_substitute_teachers(after_layoff, "SEC-TARGET", max_results=2)) == 2
    assert find_substitute_teachers(after_layoff, "SEC-TARGET", max_results=0) == []

    # Apply top substitute and verify inactive_instructor is cleared with 0 new conflicts.
    fixed = apply_substitute_teacher(after_layoff, "SEC-TARGET", top["instructor_id"])
    assert after_layoff.to_dict() == before_snapshot  # input immutability

    errors_after = check_schedule(fixed)
    assert errors_after == []

    # Every other section must remain untouched.
    before_others = {
        s.section_id: s.to_dict()
        for s in after_layoff.sections
        if s.section_id != "SEC-TARGET"
    }
    after_others = {
        s.section_id: s.to_dict()
        for s in fixed.sections
        if s.section_id != "SEC-TARGET"
    }
    assert after_others == before_others


def test_find_substitute_teacher_falls_back_to_course_prefix_when_unassigned() -> None:
    base = _make_teacher_test_schedule()
    unassigned = lay_off_instructor(base, "INST-01", unassign_sections=True)

    candidates = find_substitute_teachers(unassigned, "SEC-TARGET", max_results=5)
    assert [c["instructor_id"] for c in candidates] == ["INST-04", "INST-06", "INST-03", "INST-05"]
    assert candidates[0]["same_department"] is True
    assert candidates[-1]["same_department"] is False


def test_apply_substitute_teacher_rejects_invalid_swaps() -> None:
    schedule = lay_off_instructor(_make_teacher_test_schedule(), "INST-01")
    snapshot = copy.deepcopy(schedule).to_dict()

    # Inactive instructor
    with pytest.raises(ValueError):
        apply_substitute_teacher(schedule, "SEC-TARGET", "INST-01")

    # Another inactive instructor
    with pytest.raises(ValueError):
        apply_substitute_teacher(schedule, "SEC-TARGET", "INST-07")

    # Busy/overlapping instructor
    with pytest.raises(ValueError):
        apply_substitute_teacher(schedule, "SEC-TARGET", "INST-02")

    # Unknown instructor or empty ID
    with pytest.raises(ValueError):
        apply_substitute_teacher(schedule, "SEC-TARGET", "INST-999")
    with pytest.raises(ValueError):
        apply_substitute_teacher(schedule, "SEC-TARGET", "")

    # Unknown section
    with pytest.raises(ValueError):
        apply_substitute_teacher(schedule, "SEC-NOPE", "INST-04")

    assert schedule.to_dict() == snapshot


def test_find_and_apply_replacement_room_for_overlap_and_walking_impact() -> None:
    schedule = _make_room_test_schedule()
    before_snapshot = schedule.to_dict()

    errors_before = check_schedule(schedule)
    assert any(
        err.category == "room_time_overlap" and "SEC-REG" in err.section_ids
        for err in errors_before
    )

    candidates = find_replacement_rooms(schedule, "SEC-REG", max_results=10)
    room_ids = [c["room_id"] for c in candidates]

    # Excluded: current/overlapping A101, busy A-BUSY, too-small A-SM and A-LAB-SM.
    assert "A101" not in room_ids
    assert "A-BUSY" not in room_ids
    assert "A-SM" not in room_ids
    assert "A-LAB-SM" not in room_ids

    # Expected deterministic ranking for SEC-REG (current room A101: Bldg-A Floor 1, 20 students,
    # back-to-back with SEC-PREV in A101):
    # 0 far walks, same building & floor:
    #   1. A102 (cap 22, spare 2)
    #   2. A-LAB1 (cap 25, spare 5)
    #   3. A103 (cap 40, spare 20)
    # 0 far walks, same building, diff floor:
    #   4. A201 (cap 21, spare 1, floor 2)
    # 0 far walks, diff building (Bldg-C, dist=90 <= 200):
    #   5. C101 (cap 20, spare 0)
    # 20 far walks, diff building (Bldg-B, dist > 450):
    #   6. B201 (cap 20, spare 0)
    #   7. B-LAB1 (cap 25, spare 5)
    assert room_ids == ["A102", "A-LAB1", "A103", "A201", "C101", "B201", "B-LAB1"]

    top = candidates[0]
    assert set(top.keys()) == {
        "room_id",
        "building",
        "floor",
        "capacity",
        "enrolled_count",
        "spare_seats",
        "is_lab",
        "same_building",
        "same_floor",
        "far_walk_students",
        "avg_walk_distance",
        "score",
        "reason",
    }
    assert top["same_building"] is True
    assert top["same_floor"] is True
    assert top["spare_seats"] == 2
    assert top["far_walk_students"] == 0
    assert top["avg_walk_distance"] == 10.0
    assert "Same building (Bldg-A, Floor 1)" in top["reason"]
    assert "seats 22 for 20 students" in top["reason"]
    assert "no far walks" in top["reason"]

    far_room = next(c for c in candidates if c["room_id"] == "B201")
    assert far_room["far_walk_students"] == 20
    assert far_room["avg_walk_distance"] > 200.0
    assert top["score"] > far_room["score"]

    # Apply top replacement room and verify room_time_overlap on SEC-REG disappears.
    fixed = apply_replacement_room(schedule, "SEC-REG", top["room_id"])
    assert schedule.to_dict() == before_snapshot

    errors_after = check_schedule(fixed)
    assert not any(
        err.category == "room_time_overlap" and "SEC-REG" in err.section_ids
        for err in errors_after
    )
    assert not any(
        err.category == "far_apart_back_to_back" and "SEC-REG" in err.section_ids
        for err in errors_after
    )

    before_others = {
        s.section_id: s.to_dict() for s in schedule.sections if s.section_id != "SEC-REG"
    }
    after_others = {
        s.section_id: s.to_dict() for s in fixed.sections if s.section_id != "SEC-REG"
    }
    assert after_others == before_others


def test_find_and_apply_replacement_room_for_lab_and_under_capacity() -> None:
    schedule = _make_room_test_schedule()

    # 1. Lab course in non-lab room (SEC-LAB, 20 students, requires_lab=True).
    assert any(
        err.category == "lab_in_non_lab_room" and "SEC-LAB" in err.section_ids
        for err in check_schedule(schedule)
    )
    lab_candidates = find_replacement_rooms(schedule, "SEC-LAB", max_results=10)
    lab_ids = [c["room_id"] for c in lab_candidates]
    # Only lab rooms with capacity >= 20 qualify; A-LAB-SM (cap 10) and non-labs are excluded.
    assert lab_ids == ["A-LAB1", "B-LAB1"]
    assert all(c["is_lab"] for c in lab_candidates)

    fixed_lab = apply_replacement_room(schedule, "SEC-LAB", lab_ids[0])
    assert not any(
        err.category == "lab_in_non_lab_room" and "SEC-LAB" in err.section_ids
        for err in check_schedule(fixed_lab)
    )

    # 2. Under-capacity section (SEC-SMALL in A-SM cap 10, 20 students).
    assert any(
        err.category == "room_under_capacity" and "SEC-SMALL" in err.section_ids
        for err in check_schedule(fixed_lab)
    )
    cap_candidates = find_replacement_rooms(fixed_lab, "SEC-SMALL", max_results=5)
    assert cap_candidates
    assert all(c["capacity"] >= 20 for c in cap_candidates)
    # Closest fit on same building (Bldg-A) & floor 1 is A-BUSY (cap 20, free on Wed) before A102 (cap 22).
    assert cap_candidates[0]["room_id"] == "A-BUSY"
    assert cap_candidates[0]["spare_seats"] == 0

    fixed_both = apply_replacement_room(fixed_lab, "SEC-SMALL", cap_candidates[0]["room_id"])
    assert not any(
        err.category == "room_under_capacity" and "SEC-SMALL" in err.section_ids
        for err in check_schedule(fixed_both)
    )


def test_apply_replacement_room_rejects_invalid_swaps() -> None:
    schedule = _make_room_test_schedule()
    snapshot = copy.deepcopy(schedule).to_dict()

    # Non-lab room for a lab course
    with pytest.raises(ValueError):
        apply_replacement_room(schedule, "SEC-LAB", "A102")

    # Under-capacity room
    with pytest.raises(ValueError):
        apply_replacement_room(schedule, "SEC-SMALL", "A-SM")

    # Busy/overlapping room
    with pytest.raises(ValueError):
        apply_replacement_room(schedule, "SEC-REG", "A-BUSY")

    # Unknown room or section
    with pytest.raises(ValueError):
        apply_replacement_room(schedule, "SEC-REG", "NO-ROOM")
    with pytest.raises(ValueError):
        apply_replacement_room(schedule, "NO-SEC", "A102")

    assert schedule.to_dict() == snapshot


def test_replacements_pure_import_without_streamlit() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.replacements; assert 'streamlit' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

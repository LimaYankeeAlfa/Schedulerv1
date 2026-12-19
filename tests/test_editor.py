from __future__ import annotations

import copy
from pathlib import Path

import pytest

from src.checker import check_schedule, summarize_schedule_metrics
from src.editor import (
    add_instructor,
    add_student,
    create_section,
    delete_section,
    drop_student,
    enroll_student,
    lay_off_instructor,
    load_schedule_json,
    reinstate_instructor,
    reinstate_student,
    save_schedule_json,
    unenroll_student,
    update_section,
)
from src.generator import load_dataset
from src.models import (
    Course,
    DISRUPTION_HARD_ERROR_TYPES,
    Instructor,
    Room,
    Section,
    SemesterSchedule,
    Student,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_clean_schedule() -> SemesterSchedule:
    return SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro to Programming", 3, False, [], 1),
            Course("CS201", "Data Structures", 3, True, ["CS101"], 2),
            Course("CS301", "Algorithms", 3, False, ["CS201"], 3),
        ],
        rooms=[
            Room("A101", "Bldg-A", 10.0, 10.0, 30, False, floor=1),
            Room("A202", "Bldg-A", 20.0, 10.0, 30, True, floor=2),
        ],
        instructors=[
            Instructor("I1", "Prof. Ada", "CS"),
            Instructor("I2", "Prof. Alan", "CS"),
        ],
        students=[
            Student("S1", False, 2, ["CS101"], "Y2-B1"),
            Student("S2", False, 3, ["CS101", "CS201"], "Y3-B1"),
        ],
        sections=[
            Section("SEC-1", "CS101", "I1", "A101", "Mon", 9, 10, ["S1", "S2"]),
            Section("SEC-2", "CS201", "I1", "A202", "Tue", 10, 12, ["S1", "S2"]),
            Section("SEC-3", "CS301", "I2", "A101", "Wed", 13, 14, ["S2"]),
        ],
        student_outcomes={"S1": 1, "S2": 1},
    )


def _load_realistic_clean_schedule() -> SemesterSchedule:
    bundle = load_dataset(DATA_DIR)
    return copy.deepcopy(bundle.clean_semesters[-1])


def test_disruption_hard_error_types_constant() -> None:
    assert DISRUPTION_HARD_ERROR_TYPES == (
        "inactive_instructor",
        "dropped_student_enrolled",
    )


def test_mutations_never_mutate_input_schedule() -> None:
    base = _make_clean_schedule()
    snapshot = copy.deepcopy(base)

    s1 = create_section(
        base,
        course_id="CS101",
        instructor_id="I2",
        room_id="A101",
        day="Thu",
        start_hour=8,
        end_hour=9,
        student_ids=["S1"],
        is_pinned=True,
    )
    assert s1 is not base
    assert base == snapshot

    s2 = update_section(base, "SEC-1", day="Fri", start_hour=14, end_hour=15, is_pinned=True)
    assert s2 is not base
    assert base == snapshot

    s3 = delete_section(base, "SEC-1")
    assert s3 is not base
    assert base == snapshot

    s4 = enroll_student(base, "S1", "SEC-3")
    assert s4 is not base
    assert base == snapshot

    s5 = unenroll_student(base, "S1", "SEC-1")
    assert s5 is not base
    assert base == snapshot

    s6, new_stu = add_student(base, is_irregular=True, year_level=2, completed_courses=[])
    assert s6 is not base
    assert new_stu.student_id not in {s.student_id for s in base.students}
    assert base == snapshot

    s7 = drop_student(base, "S1", remove_from_sections=True)
    assert s7 is not base
    assert base == snapshot

    s8 = reinstate_student(s7, "S1")
    assert s8 is not s7
    assert next(s for s in s7.students if s.student_id == "S1").is_dropped is True
    assert next(s for s in s8.students if s.student_id == "S1").is_dropped is False

    s9, new_inst = add_instructor(base, name="Prof. Grace", department="CS")
    assert s9 is not base
    assert new_inst.instructor_id not in {i.instructor_id for i in base.instructors}
    assert base == snapshot

    s10 = lay_off_instructor(base, "I1", unassign_sections=True)
    assert s10 is not base
    assert base == snapshot

    s11 = reinstate_instructor(s10, "I1")
    assert s11 is not s10
    assert next(i for i in s10.instructors if i.instructor_id == "I1").is_active is False
    assert next(i for i in s11.instructors if i.instructor_id == "I1").is_active is True


def test_create_update_pin_and_delete_section() -> None:
    sched = _load_realistic_clean_schedule()
    course_id = sched.courses[0].course_id
    instructor_id = sched.instructors[0].instructor_id
    room_id = sched.rooms[0].room_id
    initial_count = len(sched.sections)

    with_new = create_section(
        sched,
        course_id=course_id,
        instructor_id=instructor_id,
        room_id=room_id,
        day="Fri",
        start_hour=16,
        end_hour=18,
        is_pinned=True,
    )
    assert len(with_new.sections) == initial_count + 1
    created = with_new.sections[-1]
    assert created.section_id not in {s.section_id for s in sched.sections}
    assert created.is_pinned is True
    assert created.start_hour == 16
    assert created.end_hour == 18

    alt_room = sched.rooms[1].room_id
    updated = update_section(
        with_new,
        created.section_id,
        room_id=alt_room,
        day="Thu",
        start_hour=15,
        end_hour=17,
        is_pinned=False,
    )
    edited = next(s for s in updated.sections if s.section_id == created.section_id)
    assert edited.room_id == alt_room
    assert edited.day == "Thu"
    assert edited.start_hour == 15
    assert edited.end_hour == 17
    assert edited.is_pinned is False

    unassigned = update_section(updated, created.section_id, instructor_id="")
    unassigned_sec = next(s for s in unassigned.sections if s.section_id == created.section_id)
    assert unassigned_sec.instructor_id == ""

    deleted = delete_section(unassigned, created.section_id)
    assert len(deleted.sections) == initial_count
    assert created.section_id not in {s.section_id for s in deleted.sections}


def test_create_and_update_section_validation() -> None:
    sched = _make_clean_schedule()

    with pytest.raises(ValueError):
        create_section(
            sched,
            course_id="NOPE",
            instructor_id="I1",
            room_id="A101",
            day="Mon",
            start_hour=8,
            end_hour=9,
        )
    with pytest.raises(ValueError):
        create_section(
            sched,
            course_id="CS101",
            instructor_id="I1",
            room_id="NO-ROOM",
            day="Mon",
            start_hour=8,
            end_hour=9,
        )
    with pytest.raises(ValueError):
        create_section(
            sched,
            course_id="CS101",
            instructor_id="I1",
            room_id="A101",
            day="Sat",
            start_hour=8,
            end_hour=9,
        )
    with pytest.raises(ValueError):
        create_section(
            sched,
            course_id="CS101",
            instructor_id="I1",
            room_id="A101",
            day="Mon",
            start_hour=10,
            end_hour=10,
        )
    with pytest.raises(ValueError):
        create_section(
            sched,
            course_id="CS101",
            instructor_id="I1",
            room_id="A101",
            day="Mon",
            start_hour=7,
            end_hour=9,
        )
    with pytest.raises(ValueError):
        create_section(
            sched,
            course_id="CS101",
            instructor_id="I1",
            room_id="A101",
            day="Mon",
            start_hour=17,
            end_hour=19,
        )
    with pytest.raises(ValueError):
        create_section(
            sched,
            course_id="CS101",
            instructor_id="I1",
            room_id="A101",
            day="Mon",
            start_hour=11,
            end_hour=12,
            section_id="SEC-1",
        )
    with pytest.raises(ValueError):
        update_section(sched, "MISSING-SEC", day="Tue")
    with pytest.raises(ValueError):
        update_section(sched, "SEC-1", day="Sun")
    with pytest.raises(ValueError):
        update_section(sched, "SEC-1", start_hour=12, end_hour=11)
    with pytest.raises(ValueError):
        delete_section(sched, "MISSING-SEC")


def test_add_irregular_student_and_enroll_unenroll_with_prereq_violation() -> None:
    sched = _make_clean_schedule()
    assert check_schedule(sched) == []

    sched_with_stu, irregular = add_student(
        sched,
        is_irregular=True,
        year_level=2,
        completed_courses=[],
        block_id=None,
    )
    assert irregular.is_irregular is True
    assert irregular.block_id is None
    assert irregular.is_dropped is False
    assert irregular.student_id not in {s.student_id for s in sched.students}

    enrolled = enroll_student(sched_with_stu, irregular.student_id, "SEC-2")
    # Idempotent repeat enrollment does not duplicate student_id.
    enrolled_twice = enroll_student(enrolled, irregular.student_id, "SEC-2")
    sec2 = next(s for s in enrolled_twice.sections if s.section_id == "SEC-2")
    assert sec2.student_ids.count(irregular.student_id) == 1

    # Enrolling without CS101 triggers missing_prerequisite hard error.
    errs = check_schedule(enrolled_twice)
    prereq_errs = [e for e in errs if e.category == "missing_prerequisite"]
    assert len(prereq_errs) == 1
    assert prereq_errs[0].entity_id == irregular.student_id
    assert prereq_errs[0].section_ids == ["SEC-2"]

    # Unenrolling clears the prerequisite violation and is idempotent.
    unenrolled = unenroll_student(enrolled_twice, irregular.student_id, "SEC-2")
    unenrolled_twice = unenroll_student(unenrolled, irregular.student_id, "SEC-2")
    assert check_schedule(unenrolled_twice) == []

    with pytest.raises(ValueError):
        enroll_student(sched, "UNKNOWN-STU", "SEC-1")
    with pytest.raises(ValueError):
        enroll_student(sched, "S1", "UNKNOWN-SEC")
    with pytest.raises(ValueError):
        unenroll_student(sched, "UNKNOWN-STU", "SEC-1")
    with pytest.raises(ValueError):
        unenroll_student(sched, "S1", "UNKNOWN-SEC")


def test_drop_student_remove_vs_keep_and_reinstate() -> None:
    sched = _make_clean_schedule()
    assert check_schedule(sched) == []

    # remove_from_sections=True cleanly removes student with 0 dropped_student_enrolled errors.
    dropped_clean = drop_student(sched, "S1", remove_from_sections=True)
    s1_clean = next(s for s in dropped_clean.students if s.student_id == "S1")
    assert s1_clean.is_dropped is True
    assert all("S1" not in sec.student_ids for sec in dropped_clean.sections)
    clean_errs = check_schedule(dropped_clean)
    assert [e for e in clean_errs if e.category == "dropped_student_enrolled"] == []

    # remove_from_sections=False leaves enrollments intact and triggers hard errors.
    dropped_dirty = drop_student(sched, "S1", remove_from_sections=False)
    dirty_errs = check_schedule(dropped_dirty)
    dropped_errs = [e for e in dirty_errs if e.category == "dropped_student_enrolled"]
    assert len(dropped_errs) == 2
    assert all(e.severity == "hard" and e.entity_id == "S1" for e in dropped_errs)
    assert {tuple(e.section_ids) for e in dropped_errs} == {("SEC-1",), ("SEC-2",)}

    metrics = summarize_schedule_metrics(dropped_dirty)
    assert metrics["hard_error_count"] == 2
    assert metrics["counts_by_category"]["dropped_student_enrolled"] == 2

    # Reinstating clears dropped_student_enrolled hard errors.
    reinstated = reinstate_student(dropped_dirty, "S1")
    assert next(s for s in reinstated.students if s.student_id == "S1").is_dropped is False
    assert check_schedule(reinstated) == []


def test_lay_off_instructor_reinstate_unassign_and_replace() -> None:
    sched = _make_clean_schedule()
    assert check_schedule(sched) == []

    # Lay off I1 (teaches SEC-1 and SEC-2).
    laid_off = lay_off_instructor(sched, "I1", unassign_sections=False)
    errs = check_schedule(laid_off)
    inactive_errs = [e for e in errs if e.category == "inactive_instructor"]
    assert len(inactive_errs) == 2
    assert all(e.severity == "hard" and e.entity_id == "I1" for e in inactive_errs)
    assert {tuple(e.section_ids) for e in inactive_errs} == {("SEC-1",), ("SEC-2",)}

    metrics = summarize_schedule_metrics(laid_off)
    assert metrics["hard_error_count"] == 2
    assert metrics["counts_by_category"]["inactive_instructor"] == 2

    # Reinstating I1 clears all inactive_instructor errors.
    reinstated = reinstate_instructor(laid_off, "I1")
    assert check_schedule(reinstated) == []

    # Adding a replacement instructor and reassigning clears inactive_instructor errors.
    with_replacement, replacement = add_instructor(
        laid_off, name="Prof. Barbara", department="CS"
    )
    assert replacement.is_active is True
    reassigned = update_section(with_replacement, "SEC-1", instructor_id=replacement.instructor_id)
    reassigned = update_section(reassigned, "SEC-2", instructor_id=replacement.instructor_id)
    assert check_schedule(reassigned) == []

    # unassign_sections=True clears instructor_id to "" and does not cause spurious instructor_time_overlap.
    overlapping = create_section(
        sched,
        course_id="CS101",
        instructor_id="I2",
        room_id="A202",
        day="Mon",
        start_hour=9,
        end_hour=10,
        section_id="SEC-OVERLAP",
    )
    unassigned_both = lay_off_instructor(overlapping, "I1", unassign_sections=True)
    unassigned_both = lay_off_instructor(unassigned_both, "I2", unassign_sections=True)
    both_errs = check_schedule(unassigned_both)
    assert [e for e in both_errs if e.category == "instructor_time_overlap"] == []
    inactive_unassigned = [e for e in both_errs if e.category == "inactive_instructor"]
    assert len(inactive_unassigned) == 4
    assert {e.entity_id for e in inactive_unassigned} == {
        "SEC-1",
        "SEC-2",
        "SEC-3",
        "SEC-OVERLAP",
    }


def test_save_and_load_schedule_json_round_trip_and_legacy_from_dict(tmp_path: Path) -> None:
    sched = _load_realistic_clean_schedule()
    sched.rooms[0].floor = 3
    first_inst_id = sched.instructors[0].instructor_id
    first_stu_id = sched.students[0].student_id
    first_sec_id = sched.sections[0].section_id

    modified = lay_off_instructor(sched, first_inst_id, unassign_sections=False)
    modified = drop_student(modified, first_stu_id, remove_from_sections=False)
    modified = update_section(modified, first_sec_id, is_pinned=True)

    json_path = tmp_path / "edited" / "semester.json"
    saved_path = save_schedule_json(modified, json_path)
    assert saved_path == json_path
    assert json_path.exists()

    reloaded = load_schedule_json(json_path)
    assert reloaded == modified
    assert reloaded.rooms[0].floor == 3
    assert next(i for i in reloaded.instructors if i.instructor_id == first_inst_id).is_active is False
    assert next(s for s in reloaded.students if s.student_id == first_stu_id).is_dropped is True
    assert next(sec for sec in reloaded.sections if sec.section_id == first_sec_id).is_pinned is True

    # Legacy JSON dictionaries missing the new optional keys must deserialize with defaults.
    legacy_room = Room.from_dict(
        {
            "room_id": "R1",
            "building": "Bldg-A",
            "x": 1.0,
            "y": 2.0,
            "capacity": 40,
            "is_lab": False,
        }
    )
    assert legacy_room.floor == 1

    legacy_inst = Instructor.from_dict(
        {
            "instructor_id": "I1",
            "name": "Prof. Legacy",
            "department": "CS",
        }
    )
    assert legacy_inst.is_active is True

    legacy_stu = Student.from_dict(
        {
            "student_id": "S1",
            "is_irregular": False,
            "year_level": 1,
            "completed_courses": [],
            "block_id": "Y1-B1",
        }
    )
    assert legacy_stu.is_dropped is False

    legacy_sec = Section.from_dict(
        {
            "section_id": "SEC-1",
            "course_id": "CS101",
            "instructor_id": "I1",
            "room_id": "R1",
            "day": "Mon",
            "start_hour": 8,
            "end_hour": 9,
            "student_ids": ["S1"],
        }
    )
    assert legacy_sec.is_pinned is False

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from src.checker import check_schedule
from src.editor import drop_student
from src.generator import load_dataset
from src.models import (
    Course,
    Instructor,
    Room,
    Section,
    SemesterSchedule,
    Student,
)
from src.section_ops import (
    WaitlistEntry,
    add_to_waitlist,
    merge_sections,
    process_waitlist_for_open_seats,
    remove_from_waitlist,
    split_section,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_base_schedule() -> SemesterSchedule:
    students = [
        Student(
            student_id=f"S{i}",
            is_irregular=(i % 3 == 0),
            year_level=2,
            completed_courses=["CS101"],
            block_id=None if (i % 3 == 0) else "Y2-B1",
            is_dropped=False,
        )
        for i in range(1, 11)
    ]
    return SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro to Programming", 3, False, [], 1),
            Course("CS201", "Data Structures", 3, False, ["CS101"], 2),
            Course("CS202L", "Systems Lab", 3, True, ["CS101"], 2),
            Course("MATH101", "Calculus I", 3, False, [], 1),
        ],
        rooms=[
            Room("R-SMALL", "Bldg-A", 10.0, 10.0, 5, False, floor=1),
            Room("R-MED", "Bldg-A", 15.0, 10.0, 8, False, floor=1),
            Room("R-LARGE", "Bldg-A", 20.0, 10.0, 15, False, floor=1),
            Room("LAB-1", "Bldg-B", 50.0, 10.0, 6, True, floor=1),
            Room("LAB-2", "Bldg-B", 60.0, 10.0, 12, True, floor=1),
        ],
        instructors=[
            Instructor("I-CS1", "Prof. Ada", "CS", is_active=True),
            Instructor("I-CS2", "Prof. Alan", "CS", is_active=True),
            Instructor("I-CS3", "Prof. Grace", "CS", is_active=True),
            Instructor("I-MATH", "Prof. Emmy", "MATH", is_active=True),
            Instructor("I-OFF", "Prof. Retired", "CS", is_active=False),
        ],
        students=students,
        sections=[
            Section(
                section_id="SEC-OVER",
                course_id="CS201",
                instructor_id="I-CS1",
                room_id="R-SMALL",
                day="Mon",
                start_hour=9,
                end_hour=11,
                student_ids=["S1", "S2", "S3", "S4", "S5", "S6", "S7"],
            ),
            Section(
                section_id="SEC-LOAD",
                course_id="CS101",
                instructor_id="I-CS2",
                room_id="R-MED",
                day="Tue",
                start_hour=9,
                end_hour=11,
                student_ids=["S8"],
            ),
            Section(
                section_id="SEC-MATH",
                course_id="MATH101",
                instructor_id="I-MATH",
                room_id="R-LARGE",
                day="Wed",
                start_hour=13,
                end_hour=15,
                student_ids=["S8", "S9"],
            ),
        ],
        student_outcomes={s.student_id: 1 for s in students},
    )


def test_waitlist_entry_round_trip() -> None:
    entry = WaitlistEntry(
        course_id="CS201",
        student_id="S3",
        requested_order=4,
        is_irregular=True,
        notes="Needs for graduation",
    )
    restored = WaitlistEntry.from_dict(entry.to_dict())
    assert restored == entry

    minimal = WaitlistEntry.from_dict(
        {"course_id": "CS101", "student_id": "S1", "requested_order": 1}
    )
    assert minimal.is_irregular is False
    assert minimal.notes == ""


def test_split_section_balances_overcrowded_section_and_clears_capacity_error() -> None:
    schedule = _make_base_schedule()
    snapshot = copy.deepcopy(schedule)

    before_hard = [e for e in check_schedule(schedule) if e.severity == "hard"]
    assert [e.category for e in before_hard] == ["room_under_capacity"]

    updated, created, summary = split_section(schedule, "SEC-OVER")

    # Original schedule is untouched.
    assert schedule == snapshot
    assert updated is not schedule

    orig_sec = next(s for s in updated.sections if s.section_id == "SEC-OVER")
    new_sec = next(s for s in updated.sections if s.section_id == created.section_id)

    # Evenly balanced ceiling/floor split: 7 -> 4 kept, 3 moved.
    assert orig_sec.student_ids == ["S1", "S2", "S3", "S4"]
    assert new_sec.student_ids == ["S5", "S6", "S7"]
    assert created.student_ids == ["S5", "S6", "S7"]
    assert new_sec.course_id == "CS201"
    assert (new_sec.end_hour - new_sec.start_hour) == 2

    # Same slot preferred because move_students are already free there;
    # lowest-load same-department active instructor (I-CS3 has 0 classes vs I-CS2 with 1).
    assert new_sec.day == "Mon"
    assert new_sec.start_hour == 9
    assert new_sec.end_hour == 11
    assert new_sec.instructor_id == "I-CS3"
    assert new_sec.room_id != orig_sec.room_id
    assigned_room = next(r for r in updated.rooms if r.room_id == new_sec.room_id)
    assert assigned_room.capacity >= 3

    # Hard errors dropped from 1 (room_under_capacity) to 0.
    after_hard = [e for e in check_schedule(updated) if e.severity == "hard"]
    assert after_hard == []

    # Summary contract.
    assert summary["original_section_id"] == "SEC-OVER"
    assert summary["new_section_id"] == created.section_id
    assert summary["course_id"] == "CS201"
    assert summary["kept_count"] == 4
    assert summary["moved_count"] == 3
    assert summary["room_id"] == new_sec.room_id
    assert summary["instructor_id"] == "I-CS3"
    assert summary["day"] == "Mon"
    assert summary["start_hour"] == 9
    assert summary["end_hour"] == 11
    assert "SEC-OVER" in summary["message"]
    assert created.section_id in summary["message"]


def test_split_section_respects_lab_requirement_and_slot_fallback() -> None:
    schedule = _make_base_schedule()
    # Keep only ONE lab room so the original slot cannot host a second lab section simultaneously.
    schedule.rooms = [r for r in schedule.rooms if r.room_id != "LAB-2"]
    schedule.sections.append(
        Section(
            section_id="SEC-LAB",
            course_id="CS202L",
            instructor_id="I-CS1",
            room_id="LAB-1",
            day="Thu",
            start_hour=10,
            end_hour=12,
            student_ids=["S1", "S2", "S3", "S4", "S5", "S6"],
        )
    )

    updated, created, summary = split_section(
        schedule, "SEC-LAB", new_section_id="SEC-LAB-SPLIT"
    )
    assert created.section_id == "SEC-LAB-SPLIT"
    assert created.room_id == "LAB-1"
    assert (created.day, created.start_hour, created.end_hour) != ("Thu", 10, 12)
    assert len(created.student_ids) == 3
    assert summary["new_section_id"] == "SEC-LAB-SPLIT"

    # Splitting the lab section introduces zero hard conflicts of its own.
    lab_hard_errors = [
        e
        for e in check_schedule(updated)
        if e.severity == "hard"
        and ("SEC-LAB" in e.section_ids or "SEC-LAB-SPLIT" in e.section_ids)
    ]
    assert lab_hard_errors == []

    # Duplicate custom ID raises ValueError.
    with pytest.raises(ValueError, match="already exists"):
        split_section(updated, "SEC-LAB", new_section_id="SEC-LAB-SPLIT")


def test_split_section_validation_and_missing_resource_errors() -> None:
    schedule = _make_base_schedule()

    with pytest.raises(ValueError, match="not found"):
        split_section(schedule, "DOES-NOT-EXIST")

    with pytest.raises(ValueError, match="at least 2 students"):
        split_section(schedule, "SEC-LOAD")

    # All instructors inactive -> clear plain-English error.
    no_teachers = copy.deepcopy(schedule)
    for inst in no_teachers.instructors:
        inst.is_active = False
    with pytest.raises(ValueError, match="active teacher"):
        split_section(no_teachers, "SEC-OVER")

    # Lab course with no lab room large enough -> clear plain-English error.
    no_lab = copy.deepcopy(schedule)
    no_lab.rooms = [r for r in no_lab.rooms if not r.is_lab]
    no_lab.sections.append(
        Section(
            section_id="SEC-NOLAB",
            course_id="CS202L",
            instructor_id="I-CS1",
            room_id="R-MED",
            day="Fri",
            start_hour=9,
            end_hour=11,
            student_ids=["S1", "S2", "S3", "S4"],
        )
    )
    with pytest.raises(ValueError, match="lab room"):
        split_section(no_lab, "SEC-NOLAB")


def test_merge_sections_combines_roster_and_auto_upgrades_room() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro to Programming", 3, False, [], 1),
            Course("CS201", "Data Structures", 3, False, ["CS101"], 2),
        ],
        rooms=[
            Room("R4", "Bldg-A", 0.0, 0.0, 4, False, floor=1),
            Room("R6", "Bldg-A", 10.0, 0.0, 6, False, floor=1),
            Room("R12", "Bldg-A", 20.0, 0.0, 12, False, floor=1),
        ],
        instructors=[
            Instructor("I1", "Prof. Ada", "CS", is_active=True),
            Instructor("I2", "Prof. Alan", "CS", is_active=True),
        ],
        students=[
            Student(f"S{i}", False, 2, ["CS101"], "B1") for i in range(1, 7)
        ],
        sections=[
            Section("SEC-A", "CS201", "I1", "R4", "Mon", 9, 11, ["S1", "S2", "S3"]),
            # S3 overlaps roster-wise (tests deduplication): unique total = 5 > R4 (4), fits R6 (6).
            Section("SEC-B", "CS201", "I2", "R4", "Tue", 13, 15, ["S3", "S4", "S5"]),
        ],
        student_outcomes={f"S{i}": 1 for i in range(1, 7)},
    )
    snapshot = copy.deepcopy(schedule)

    updated, summary = merge_sections(schedule, "SEC-A", "SEC-B")

    assert schedule == snapshot
    assert [s.section_id for s in updated.sections] == ["SEC-A"]

    merged = updated.sections[0]
    assert merged.student_ids == ["S1", "S2", "S3", "S4", "S5"]
    # Automatically upgraded to smallest sufficient room (R6, not R12).
    assert merged.room_id == "R6"
    assert summary["upgraded_room_id"] == "R6"
    assert summary["original_room_id"] == "R4"
    assert summary["combined_count"] == 5
    assert summary["student_overlap_warnings"] == []
    assert [e for e in check_schedule(updated) if e.severity == "hard"] == []


def test_merge_sections_validation_lab_room_and_student_conflicts() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("CS202L", "Lab", 3, True, [], 2),
        ],
        rooms=[
            Room("LAB-4", "Bldg-B", 0.0, 0.0, 4, True, floor=1),
            Room("CLASS-20", "Bldg-A", 10.0, 0.0, 20, False, floor=1),
            Room("LAB-8", "Bldg-B", 20.0, 0.0, 8, True, floor=1),
        ],
        instructors=[
            Instructor("I1", "Prof. Ada", "CS", is_active=True),
            Instructor("I2", "Prof. Alan", "CS", is_active=True),
        ],
        students=[Student(f"S{i}", False, 2, [], "B1") for i in range(1, 7)],
        sections=[
            Section("LAB-A", "CS202L", "I1", "LAB-4", "Mon", 9, 11, ["S1", "S2", "S3"]),
            Section("LAB-B", "CS202L", "I2", "LAB-4", "Tue", 9, 11, ["S4", "S5"]),
            Section("LEC-1", "CS101", "I2", "CLASS-20", "Mon", 10, 12, ["S5"]),
        ],
        student_outcomes={f"S{i}": 1 for i in range(1, 7)},
    )

    # Same section -> ValueError.
    with pytest.raises(ValueError, match="different sections"):
        merge_sections(schedule, "LAB-A", "LAB-A")

    # Mismatched courses -> ValueError.
    with pytest.raises(ValueError, match="different courses"):
        merge_sections(schedule, "LAB-A", "LEC-1")

    # Student S5 is in LEC-1 Mon 10-12, overlapping LAB-A Mon 9-11 -> blocked by default.
    with pytest.raises(ValueError, match="time conflict"):
        merge_sections(schedule, "LAB-A", "LAB-B")

    # Allowing conflicts succeeds, records warning, and upgrades ONLY to LAB-8 (not CLASS-20).
    merged_sched, summary = merge_sections(
        schedule, "LAB-A", "LAB-B", allow_student_conflicts=True
    )
    assert len(summary["student_overlap_warnings"]) == 1
    assert "S5" in summary["student_overlap_warnings"][0]
    assert summary["upgraded_room_id"] == "LAB-8"
    primary = next(s for s in merged_sched.sections if s.section_id == "LAB-A")
    assert primary.room_id == "LAB-8"

    # If no lab room fits combined students, raise ValueError.
    no_big_lab = copy.deepcopy(schedule)
    no_big_lab.rooms = [r for r in no_big_lab.rooms if r.room_id != "LAB-8"]
    no_big_lab.sections = [s for s in no_big_lab.sections if s.section_id != "LEC-1"]
    with pytest.raises(ValueError, match="lab room"):
        merge_sections(no_big_lab, "LAB-A", "LAB-B")


def test_waitlist_add_remove_idempotency_and_validation() -> None:
    schedule = _make_base_schedule()
    schedule = drop_student(schedule, "S10", remove_from_sections=True)

    wl0: list[WaitlistEntry] = []
    wl1 = add_to_waitlist(wl0, schedule, course_id="CS201", student_id="S8", notes="Regular")
    assert wl0 == []
    assert len(wl1) == 1
    assert wl1[0].requested_order == 1
    assert wl1[0].is_irregular is False

    # Idempotent on duplicate (course_id, student_id).
    wl1_dup = add_to_waitlist(wl1, schedule, course_id="CS201", student_id="S8")
    assert wl1_dup == wl1

    # Irregular student gets is_irregular=True and monotonic order=2.
    wl2 = add_to_waitlist(wl1, schedule, course_id="CS201", student_id="S9")
    assert len(wl2) == 2
    assert wl2[1].requested_order == 2
    assert wl2[1].is_irregular is True

    # Validation errors.
    with pytest.raises(ValueError, match="Course"):
        add_to_waitlist(wl2, schedule, course_id="NOPE", student_id="S8")
    with pytest.raises(ValueError, match="Student"):
        add_to_waitlist(wl2, schedule, course_id="CS201", student_id="NOPE")
    with pytest.raises(ValueError, match="dropped"):
        add_to_waitlist(wl2, schedule, course_id="CS201", student_id="S10")

    # Remove is immutable and idempotent.
    wl3 = remove_from_waitlist(wl2, course_id="CS201", student_id="S8")
    assert len(wl2) == 2
    assert [e.student_id for e in wl3] == ["S9"]
    assert remove_from_waitlist(wl3, course_id="CS201", student_id="S8") == wl3


def test_process_waitlist_prioritizes_irregular_and_skips_ineligible() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("CS201", "Data Structures", 3, False, ["CS101"], 2),
            Course("MATH101", "Calculus", 3, False, [], 1),
        ],
        rooms=[
            Room("R-CAP2", "Bldg-A", 0.0, 0.0, 2, False, floor=1),
            Room("R-CAP5", "Bldg-A", 10.0, 0.0, 5, False, floor=1),
        ],
        instructors=[
            Instructor("I1", "Prof. Ada", "CS", is_active=True),
            Instructor("I2", "Prof. Emmy", "MATH", is_active=True),
        ],
        students=[
            Student("S-IN", False, 2, ["CS101"], "B1"),
            Student("S-REG", False, 2, ["CS101"], "B1"),
            Student("S-IRR-OK", True, 2, ["CS101"], None),
            Student("S-IRR-NOPREREQ", True, 2, [], None),
            Student("S-IRR-BUSY", True, 2, ["CS101"], None),
        ],
        sections=[
            # 1 of 2 seats used -> exactly 1 open seat!
            Section("SEC-DS", "CS201", "I1", "R-CAP2", "Mon", 9, 11, ["S-IN"]),
            # S-IRR-BUSY overlaps Mon 9-11.
            Section("SEC-CALC", "MATH101", "I2", "R-CAP5", "Mon", 10, 12, ["S-IRR-BUSY"]),
        ],
        student_outcomes={
            "S-IN": 1,
            "S-REG": 1,
            "S-IRR-OK": 1,
            "S-IRR-NOPREREQ": 1,
            "S-IRR-BUSY": 1,
        },
    )

    wl: list[WaitlistEntry] = []
    # Regular student joins FIRST, irregular students join AFTER.
    wl = add_to_waitlist(wl, schedule, course_id="CS201", student_id="S-REG")
    wl = add_to_waitlist(wl, schedule, course_id="CS201", student_id="S-IRR-NOPREREQ")
    wl = add_to_waitlist(wl, schedule, course_id="CS201", student_id="S-IRR-BUSY")
    wl = add_to_waitlist(wl, schedule, course_id="CS201", student_id="S-IRR-OK")

    sched_snap = copy.deepcopy(schedule)
    wl_snap = copy.deepcopy(wl)

    updated, remaining, actions = process_waitlist_for_open_seats(schedule, wl)

    # Inputs untouched.
    assert schedule == sched_snap
    assert wl == wl_snap

    # S-IRR-NOPREREQ and S-IRR-BUSY skipped safely; S-IRR-OK beats S-REG for the 1 open seat!
    assert len(actions) == 1
    assert actions[0]["student_id"] == "S-IRR-OK"
    assert actions[0]["course_id"] == "CS201"
    assert actions[0]["section_id"] == "SEC-DS"
    assert actions[0]["is_irregular"] is True
    assert "S-IRR-OK" in actions[0]["message"]

    sec_ds = next(s for s in updated.sections if s.section_id == "SEC-DS")
    assert sec_ds.student_ids == ["S-IN", "S-IRR-OK"]
    assert [e.student_id for e in remaining] == [
        "S-REG",
        "S-IRR-NOPREREQ",
        "S-IRR-BUSY",
    ]

    # Zero hard errors introduced.
    assert [e for e in check_schedule(updated) if e.severity == "hard"] == []

    # Re-running is idempotent.
    updated2, remaining2, actions2 = process_waitlist_for_open_seats(updated, remaining)
    assert actions2 == []
    assert remaining2 == remaining
    assert updated2 == updated


def test_drop_student_opens_seat_and_waitlist_fills_it() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("MATH101", "Calculus", 3, False, [], 1),
        ],
        rooms=[
            Room("R-CAP2", "Bldg-A", 0.0, 0.0, 2, False, floor=1),
            Room("R-CAP3", "Bldg-A", 10.0, 0.0, 3, False, floor=1),
        ],
        instructors=[Instructor("I1", "Prof. Ada", "CS", is_active=True)],
        students=[
            Student("S1", False, 1, [], "B1"),
            Student("S2", False, 1, [], "B1"),
            Student("S3", False, 1, [], "B1"),
        ],
        sections=[
            Section("SEC-CS", "CS101", "I1", "R-CAP2", "Mon", 9, 11, ["S1", "S2"]),
            Section("SEC-MATH", "MATH101", "I1", "R-CAP3", "Tue", 9, 11, ["S1"]),
        ],
        student_outcomes={"S1": 1, "S2": 1, "S3": 1},
    )

    wl = add_to_waitlist([], schedule, course_id="CS101", student_id="S3")
    wl = add_to_waitlist(wl, schedule, course_id="MATH101", student_id="S3")

    # Section CS101 is full right now -> course-filtered run enrolls nobody.
    _, rem_before, actions_before = process_waitlist_for_open_seats(
        schedule, wl, course_id="CS101"
    )
    assert actions_before == []
    assert len(rem_before) == 2

    # Drop S2 -> opens 1 seat in SEC-CS.
    after_drop = drop_student(schedule, "S2", remove_from_sections=True)
    after_fill, rem_after, actions_after = process_waitlist_for_open_seats(
        after_drop, wl, course_id="CS101"
    )

    assert len(actions_after) == 1
    assert actions_after[0]["student_id"] == "S3"
    assert actions_after[0]["section_id"] == "SEC-CS"

    # Course filter kept MATH101 waitlist entry untouched.
    assert [(e.course_id, e.student_id) for e in rem_after] == [("MATH101", "S3")]

    sec_cs = next(s for s in after_fill.sections if s.section_id == "SEC-CS")
    assert sec_cs.student_ids == ["S1", "S3"]
    assert [e for e in check_schedule(after_fill) if e.severity == "hard"] == []


def test_pure_import_without_streamlit_and_data_json_untouched() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.section_ops; assert 'streamlit' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    json_files = sorted(DATA_DIR.glob("*.json"))
    before_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in json_files
    }

    bundle = load_dataset(DATA_DIR)
    sem = copy.deepcopy(bundle.clean_semesters[-1])
    target_sec = next(sec for sec in sem.sections if len(sec.student_ids) >= 4)
    split_sched, created_sec, _ = split_section(sem, target_sec.section_id)
    assert [e for e in check_schedule(split_sched) if e.severity == "hard"] == []

    # Merging the newly split pair back restores a valid schedule.
    merged_sched, _ = merge_sections(
        split_sched, target_sec.section_id, created_sec.section_id
    )
    assert [e for e in check_schedule(merged_sched) if e.severity == "hard"] == []

    after_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA_DIR.glob("*.json"))
    }
    assert after_hashes == before_hashes

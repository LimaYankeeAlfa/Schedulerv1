from __future__ import annotations

import copy
import json

from src.checker import check_schedule
from src.editor import (
    add_student,
    create_section,
    drop_student,
    enroll_student,
    lay_off_instructor,
    update_section,
)
from src.generator import generate_dataset, load_dataset
from src.irregular_resolver import apply_replacement_course
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student
from src.optimizer import (
    OptimizationResult,
    _build_weighted_student_groups,
    optimize_schedule,
)


def test_optimize_latest_dirty_semester_from_saved_dataset() -> None:
    bundle = load_dataset("data")
    dirty_schedule = bundle.dirty_semesters[-1]
    original_snapshot = copy.deepcopy(dirty_schedule.to_dict())

    result = optimize_schedule(dirty_schedule, time_limit_seconds=15.0, seed=42)

    assert isinstance(result, OptimizationResult)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.solve_time_seconds > 0.0

    # Input schedule must not be mutated.
    assert dirty_schedule.to_dict() == original_snapshot

    # Hard errors must drop from > 0 to 0.
    assert result.before_metrics["hard_error_count"] > 0
    assert result.after_metrics["hard_error_count"] == 0

    direct_errors = check_schedule(result.optimized_schedule)
    assert [err for err in direct_errors if err.severity == "hard"] == []

    # Soft errors must strictly decrease, and gap / overload metrics must improve without regression.
    assert result.after_metrics["soft_error_count"] < result.before_metrics["soft_error_count"]
    gap_improved = result.after_metrics["avg_gap_hours"] < result.before_metrics["avg_gap_hours"]
    overload_improved = (
        result.after_metrics["overloaded_student_days"]
        < result.before_metrics["overloaded_student_days"]
    )
    assert gap_improved or overload_improved
    assert result.after_metrics["avg_gap_hours"] <= result.before_metrics["avg_gap_hours"]
    assert (
        result.after_metrics["overloaded_student_days"]
        <= result.before_metrics["overloaded_student_days"]
    )

    # Dropped enrollments and moved sections should be populated and summary must serialize.
    expected_prereq_drops = result.before_metrics["counts_by_category"]["missing_prerequisite"]
    assert len(result.dropped_enrollments) == expected_prereq_drops
    assert len(result.moved_sections) > 0

    summary = result.to_dict()
    assert summary["status"] == result.status
    assert summary["dropped_count"] == len(result.dropped_enrollments)
    assert summary["moved_count"] == len(result.moved_sections)
    json.dumps(summary)


def test_optimize_scaling_300_students() -> None:
    bundle = generate_dataset(seed=42, num_semesters=6, num_students=300)
    dirty_schedule = bundle.dirty_semesters[-1]

    result = optimize_schedule(dirty_schedule, time_limit_seconds=10.0, seed=42)

    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.before_metrics["hard_error_count"] > 0
    assert result.after_metrics["hard_error_count"] == 0
    assert result.after_metrics["soft_error_count"] < result.before_metrics["soft_error_count"]
    assert result.solve_time_seconds < 10.0


def test_optimize_recovers_from_layoff_student_drop_prereq_and_manual_conflict() -> None:
    bundle = load_dataset("data")
    schedule = copy.deepcopy(bundle.clean_semesters[-1])

    # Lay off two active instructors who currently teach sections.
    teaching_inst_ids: list[str] = []
    for sec in schedule.sections:
        if sec.instructor_id and sec.instructor_id not in teaching_inst_ids:
            teaching_inst_ids.append(sec.instructor_id)
        if len(teaching_inst_ids) == 2:
            break
    assert len(teaching_inst_ids) == 2
    for inst_id in teaching_inst_ids:
        schedule = lay_off_instructor(schedule, inst_id, unassign_sections=False)

    # Drop an enrolled student without removing them from sections.
    enrolled_student_id = next(
        sid for sec in schedule.sections for sid in sec.student_ids
    )
    schedule = drop_student(schedule, enrolled_student_id, remove_from_sections=False)

    # Add an irregular student with no completed courses and enroll them in a prereq-gated course.
    course_by_id = {c.course_id: c for c in schedule.courses}
    prereq_sec = next(sec for sec in schedule.sections if course_by_id[sec.course_id].prereqs)
    schedule, irregular = add_student(
        schedule,
        is_irregular=True,
        year_level=3,
        completed_courses=[],
    )
    schedule = enroll_student(schedule, irregular.student_id, prereq_sec.section_id)

    # Create a manual section that directly collides in room & time with an existing section.
    anchor = schedule.sections[0]
    active_inst = next(
        inst.instructor_id
        for inst in schedule.instructors
        if inst.is_active and inst.instructor_id != anchor.instructor_id
    )
    schedule = create_section(
        schedule,
        course_id=anchor.course_id,
        instructor_id=active_inst,
        room_id=anchor.room_id,
        day=anchor.day,
        start_hour=anchor.start_hour,
        end_hour=anchor.end_hour,
        student_ids=[],
    )

    result = optimize_schedule(schedule, time_limit_seconds=15.0, seed=42)

    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.before_metrics["hard_error_count"] > 0
    assert result.before_metrics["counts_by_category"].get("inactive_instructor", 0) > 0
    assert result.before_metrics["counts_by_category"].get("dropped_student_enrolled", 0) > 0
    assert result.before_metrics["counts_by_category"].get("missing_prerequisite", 0) > 0
    assert result.before_metrics["counts_by_category"].get("room_time_overlap", 0) > 0

    assert result.after_metrics["hard_error_count"] == 0
    assert [err for err in check_schedule(result.optimized_schedule) if err.severity == "hard"] == []

    assert len(result.reassigned_instructors) > 0
    inst_by_id = {inst.instructor_id: inst for inst in result.optimized_schedule.instructors}
    for record in result.reassigned_instructors:
        new_inst = inst_by_id[record["new_instructor_id"]]
        assert new_inst.is_active is True
        assert record["old_instructor_id"] in teaching_inst_ids

    drop_reasons = {entry["reason"] for entry in result.dropped_enrollments}
    assert "dropped_student" in drop_reasons
    assert "missing_prerequisite" in drop_reasons
    assert result.unstaffable_sections == []

    summary = result.to_dict()
    assert summary["reassigned_instructors"] == result.reassigned_instructors
    assert summary["unstaffable_sections"] == []
    json.dumps(summary)


def test_optimize_preserves_pinned_section_slot_and_room() -> None:
    bundle = load_dataset("data")
    schedule = copy.deepcopy(bundle.clean_semesters[-1])

    course_by_id = {c.course_id: c for c in schedule.courses}
    pinned_sec = schedule.sections[0]
    original_placement = (
        pinned_sec.day,
        pinned_sec.start_hour,
        pinned_sec.end_hour,
        pinned_sec.room_id,
    )

    schedule = update_section(schedule, pinned_sec.section_id, is_pinned=True)

    # Collide a different unpinned section with the pinned section's exact room and time,
    # and also lay off the pinned section's instructor to verify reassignment respects the pin.
    collider = next(
        sec
        for sec in schedule.sections[1:]
        if not course_by_id[sec.course_id].requires_lab
    )
    schedule = update_section(
        schedule,
        collider.section_id,
        room_id=pinned_sec.room_id,
        day=pinned_sec.day,
        start_hour=pinned_sec.start_hour,
        end_hour=pinned_sec.end_hour,
    )
    schedule = lay_off_instructor(schedule, pinned_sec.instructor_id, unassign_sections=False)

    result = optimize_schedule(schedule, time_limit_seconds=15.0, seed=42)

    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.before_metrics["counts_by_category"].get("room_time_overlap", 0) > 0
    assert result.after_metrics["hard_error_count"] == 0

    optimized_by_id = {sec.section_id: sec for sec in result.optimized_schedule.sections}
    after_pinned = optimized_by_id[pinned_sec.section_id]
    assert (
        after_pinned.day,
        after_pinned.start_hour,
        after_pinned.end_hour,
        after_pinned.room_id,
    ) == original_placement

    inst_by_id = {inst.instructor_id: inst for inst in result.optimized_schedule.instructors}
    assert inst_by_id[after_pinned.instructor_id].is_active is True
    assert any(
        rec["section_id"] == pinned_sec.section_id for rec in result.reassigned_instructors
    )


def test_optimize_all_instructors_laid_off_reports_unstaffable_without_crashing() -> None:
    tiny = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("MATH101", "Calc", 3, False, [], 1),
        ],
        rooms=[
            Room("A101", "Bldg-A", 0.0, 0.0, 30, False),
        ],
        instructors=[
            Instructor("INST001", "Prof. One", "CS", is_active=True),
            Instructor("INST002", "Prof. Two", "MATH", is_active=True),
        ],
        students=[
            Student("STU-0001", False, 1, [], "B1", is_dropped=False),
        ],
        sections=[
            Section("S1-CS101-01", "CS101", "INST001", "A101", "Mon", 9, 11, ["STU-0001"]),
            Section("S1-MATH101-01", "MATH101", "INST002", "A101", "Mon", 9, 11, ["STU-0001"]),
        ],
        student_outcomes={},
    )

    for inst in tiny.instructors:
        tiny = lay_off_instructor(tiny, inst.instructor_id, unassign_sections=False)

    result = optimize_schedule(tiny, time_limit_seconds=5.0, seed=42)

    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert sorted(result.unstaffable_sections) == ["S1-CS101-01", "S1-MATH101-01"]
    assert result.reassigned_instructors == []
    assert all(sec.instructor_id == "" for sec in result.optimized_schedule.sections)
    # Non-instructor conflicts (room & student time overlap) are still resolved.
    assert result.after_metrics["counts_by_category"]["room_time_overlap"] == 0
    assert result.after_metrics["counts_by_category"]["student_time_overlap"] == 0
    assert result.to_dict()["unstaffable_sections"] == result.unstaffable_sections


def test_optimize_resolves_irregular_overlap_by_switching_without_moving_pinned_sections() -> None:
    schedule = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("MATH101", "Calc", 3, False, [], 1),
        ],
        rooms=[
            Room("A101", "Bldg-A", 10.0, 10.0, 20, False, floor=1),
            Room("A102", "Bldg-A", 20.0, 10.0, 20, False, floor=1),
            Room("A103", "Bldg-A", 30.0, 10.0, 20, False, floor=1),
        ],
        instructors=[
            Instructor("INST001", "Prof. One", "CS", is_active=True),
            Instructor("INST002", "Prof. Two", "CS", is_active=True),
            Instructor("INST003", "Prof. Three", "MATH", is_active=True),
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

    result = optimize_schedule(schedule, time_limit_seconds=5.0, seed=42)

    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.before_metrics["counts_by_category"]["student_time_overlap"] == 1
    assert result.after_metrics["hard_error_count"] == 0
    assert len(result.switched_irregular_sections) == 1
    assert result.switched_irregular_sections[0]["student_id"] == "IRREG-01"
    assert result.switched_irregular_sections[0]["from_section_id"] == "S1-CS101-01"
    assert result.switched_irregular_sections[0]["to_section_id"] == "S1-CS101-02"
    # No pinned/regular block section had to move at all!
    assert result.moved_sections == []

    summary = result.to_dict()
    assert summary["switched_irregular_count"] == 1
    assert summary["switched_irregular_sections"] == result.switched_irregular_sections
    json.dumps(summary)


def test_optimize_populates_valid_enrollable_replacement_suggestions_for_missing_prereq() -> None:
    bundle = load_dataset("data")
    schedule = copy.deepcopy(bundle.clean_semesters[-1])

    course_by_id = {c.course_id: c for c in schedule.courses}
    prereq_sec = next(sec for sec in schedule.sections if course_by_id[sec.course_id].prereqs)

    schedule, irregular = add_student(
        schedule,
        is_irregular=True,
        year_level=2,
        completed_courses=[],
    )
    schedule = enroll_student(schedule, irregular.student_id, prereq_sec.section_id)

    result = optimize_schedule(schedule, time_limit_seconds=15.0, seed=42)

    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.after_metrics["hard_error_count"] == 0

    matching_entries = [
        entry
        for entry in result.replacement_suggestions
        if entry["student_id"] == irregular.student_id
        and entry["dropped_course_id"] == prereq_sec.course_id
        and entry["dropped_section_id"] == prereq_sec.section_id
    ]
    assert len(matching_entries) == 1
    entry = matching_entries[0]
    assert entry["missing_prereqs"] == list(course_by_id[prereq_sec.course_id].prereqs)
    assert len(entry["suggestions"]) > 0

    # Every suggested replacement must be valid and enrollable with 0 resulting hard errors.
    for sug in entry["suggestions"]:
        enrolled = apply_replacement_course(
            result.optimized_schedule,
            student_id=irregular.student_id,
            replacement_section_id=sug["section_id"],
        )
        hard_errors = [err for err in check_schedule(enrolled) if err.severity == "hard"]
        assert hard_errors == []

    summary = result.to_dict()
    assert summary["replacement_suggestion_count"] == len(result.replacement_suggestions)
    assert summary["replacement_suggestions"] == result.replacement_suggestions
    json.dumps(summary)


def test_irregular_weight_multiplier_prioritizes_irregular_students_and_preserves_scaling() -> None:
    students = {
        "REG-01": Student("REG-01", False, 1, [], "B1"),
        "IRREG-01": Student("IRREG-01", True, 2, [], None),
    }
    sections = [
        Section("S1", "CS101", "I1", "R1", "Mon", 8, 10, ["REG-01"]),
        Section("S2", "CS102", "I2", "R2", "Mon", 10, 12, ["IRREG-01"]),
    ]

    weighted_default = _build_weighted_student_groups(
        sections,
        student_by_id=students,
        irregular_weight_multiplier=3,
    )
    assert dict(weighted_default) == {(0,): 1, (1,): 3}

    # Verify default irregular_weight_multiplier=3 preserves 0 hard errors & lower soft errors.
    bundle = load_dataset("data")
    dirty_schedule = bundle.dirty_semesters[-1]
    result = optimize_schedule(
        dirty_schedule,
        time_limit_seconds=15.0,
        seed=42,
        irregular_weight_multiplier=3,
    )
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.after_metrics["hard_error_count"] == 0
    assert result.after_metrics["soft_error_count"] < result.before_metrics["soft_error_count"]

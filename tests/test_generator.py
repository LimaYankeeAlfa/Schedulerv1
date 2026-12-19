from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.generator import generate_dataset, load_dataset, save_dataset
from src.models import (
    DAYS,
    GroundTruthError,
    HARD_ERROR_TYPES,
    HOURS,
    MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS,
    MAX_GAP_HOURS,
    SOFT_ERROR_TYPES,
    SemesterSchedule,
)


def _overlaps(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _detect_hard_errors(schedule: SemesterSchedule) -> list[tuple[str, str, tuple[str, ...]]]:
    """Independent hard-constraint verifier returning (category, entity_id, sorted_section_ids)."""
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    student_by_id = {s.student_id: s for s in schedule.students}

    found: list[tuple[str, str, tuple[str, ...]]] = []

    for sec in schedule.sections:
        room = room_by_id[sec.room_id]
        course = course_by_id[sec.course_id]
        if len(sec.student_ids) > room.capacity:
            found.append(("room_under_capacity", room.room_id, (sec.section_id,)))
        if course.requires_lab and not room.is_lab:
            found.append(("lab_in_non_lab_room", sec.section_id, (sec.section_id,)))
        for sid in sec.student_ids:
            completed = set(student_by_id[sid].completed_courses)
            if any(p not in completed for p in course.prereqs):
                found.append(("missing_prerequisite", sid, (sec.section_id,)))

    for i, sec_a in enumerate(schedule.sections):
        for sec_b in schedule.sections[i + 1 :]:
            if sec_a.day != sec_b.day or not _overlaps(
                sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour
            ):
                continue
            pair = tuple(sorted([sec_a.section_id, sec_b.section_id]))
            if sec_a.room_id == sec_b.room_id:
                found.append(("room_time_overlap", sec_a.room_id, pair))
            if sec_a.instructor_id == sec_b.instructor_id:
                found.append(("instructor_time_overlap", sec_a.instructor_id, pair))
            for sid in sorted(set(sec_a.student_ids).intersection(sec_b.student_ids)):
                found.append(("student_time_overlap", sid, pair))

    return found


def _verify_error_present(error: GroundTruthError, schedule: SemesterSchedule) -> None:
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    student_by_id = {s.student_id: s for s in schedule.students}
    sec_by_id = {s.section_id: s for s in schedule.sections}

    secs = [sec_by_id[sid] for sid in error.section_ids]

    if error.category == "student_time_overlap":
        assert len(secs) == 2
        a, b = secs
        assert error.entity_id in a.student_ids and error.entity_id in b.student_ids
        assert a.day == b.day and _overlaps(a.start_hour, a.end_hour, b.start_hour, b.end_hour)
    elif error.category == "instructor_time_overlap":
        assert len(secs) == 2
        a, b = secs
        assert a.instructor_id == error.entity_id and b.instructor_id == error.entity_id
        assert a.day == b.day and _overlaps(a.start_hour, a.end_hour, b.start_hour, b.end_hour)
    elif error.category == "room_time_overlap":
        assert len(secs) == 2
        a, b = secs
        assert a.room_id == error.entity_id and b.room_id == error.entity_id
        assert a.day == b.day and _overlaps(a.start_hour, a.end_hour, b.start_hour, b.end_hour)
    elif error.category == "room_under_capacity":
        assert len(secs) == 1
        sec = secs[0]
        room = room_by_id[sec.room_id]
        assert room.room_id == error.entity_id
        assert len(sec.student_ids) > room.capacity
    elif error.category == "lab_in_non_lab_room":
        assert len(secs) == 1
        sec = secs[0]
        assert course_by_id[sec.course_id].requires_lab
        assert not room_by_id[sec.room_id].is_lab
    elif error.category == "missing_prerequisite":
        assert len(secs) == 1
        sec = secs[0]
        student = student_by_id[error.entity_id]
        assert student.student_id in sec.student_ids
        course = course_by_id[sec.course_id]
        assert any(p not in set(student.completed_courses) for p in course.prereqs)
    elif error.category == "long_empty_gap":
        assert len(secs) == 2
        sid = error.entity_id
        a, b = sorted(secs, key=lambda s: (s.start_hour, s.end_hour))
        assert sid in a.student_ids and sid in b.student_ids
        assert a.day == b.day
        assert b.start_hour - a.end_hour >= MAX_GAP_HOURS
    elif error.category == "far_apart_back_to_back":
        assert len(secs) == 2
        sid = error.entity_id
        a, b = sorted(secs, key=lambda s: (s.start_hour, s.end_hour))
        assert sid in a.student_ids and sid in b.student_ids
        assert a.day == b.day and a.end_hour == b.start_hour
        room_a, room_b = room_by_id[a.room_id], room_by_id[b.room_id]
        dist = math.hypot(room_a.x - room_b.x, room_a.y - room_b.y)
        assert dist > MAX_BACK_TO_BACK_DIST
    elif error.category == "excessive_daily_units":
        sid = error.entity_id
        assert len(secs) >= 2
        days = {s.day for s in secs}
        assert len(days) == 1
        for sec in secs:
            assert sid in sec.student_ids
        total_units = sum(course_by_id[s.course_id].units for s in secs)
        assert total_units > MAX_DAILY_UNITS
    else:
        pytest.fail(f"Unexpected error category: {error.category}")


def test_deterministic_reproducibility_byte_identical_json(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    bundle_a = generate_dataset(seed=42)
    bundle_b = generate_dataset(seed=42)

    paths_a = save_dataset(bundle_a, dir_a)
    paths_b = save_dataset(bundle_b, dir_b)

    for key in ("clean_schedule", "dirty_schedule", "ground_truth_errors"):
        assert paths_a[key].read_bytes() == paths_b[key].read_bytes()

    reloaded = load_dataset(dir_a)
    assert reloaded.seed == bundle_a.seed
    assert len(reloaded.clean_semesters) == len(bundle_a.clean_semesters)
    assert len(reloaded.ground_truth_errors) == len(bundle_a.ground_truth_errors)


def test_semester_count_and_entity_completeness() -> None:
    with pytest.raises(ValueError):
        generate_dataset(num_semesters=5)
    with pytest.raises(ValueError):
        generate_dataset(num_semesters=9)

    bundle = generate_dataset(seed=42, num_semesters=6, num_students=200, irregular_ratio=0.2)
    assert 6 <= len(bundle.clean_semesters) <= 8
    assert len(bundle.dirty_semesters) == len(bundle.clean_semesters)

    sem = bundle.clean_semesters[0]
    course_by_id = {c.course_id: c for c in sem.courses}
    assert 16 <= len(sem.courses) <= 24
    assert any(c.requires_lab for c in sem.courses)
    assert any(not c.requires_lab for c in sem.courses)
    assert any(len(c.prereqs) > 0 for c in sem.courses)
    for course in sem.courses:
        for prereq_id in course.prereqs:
            assert course_by_id[prereq_id].year_level < course.year_level

    assert any(r.is_lab for r in sem.rooms)
    assert any(not r.is_lab for r in sem.rooms)
    distances = [
        sem.rooms[i].distance_to(sem.rooms[j])
        for i in range(len(sem.rooms))
        for j in range(i + 1, len(sem.rooms))
    ]
    assert any(d < 100.0 for d in distances)
    assert any(d > 250.0 for d in distances)

    assert len(sem.instructors) >= 15
    assert len(sem.students) == 200
    assert any(s.is_irregular and s.block_id is None for s in sem.students)
    assert any(not s.is_irregular and s.block_id is not None for s in sem.students)

    assert set(sem.student_outcomes.keys()) == {s.student_id for s in sem.students}
    assert set(sem.student_outcomes.values()).issubset({0, 1})

    for sec in sem.sections:
        assert sec.day in DAYS
        assert sec.start_hour in HOURS
        assert sec.start_hour < sec.end_hour <= 18


def test_clean_semesters_have_zero_hard_errors() -> None:
    bundle = generate_dataset(seed=42, num_semesters=6, num_students=200)
    for sem in bundle.clean_semesters:
        hard_errors = _detect_hard_errors(sem)
        assert hard_errors == [], f"Semester {sem.semester_id} had hard errors: {hard_errors}"


def test_all_nine_error_categories_present_and_verified_in_dirty_schedule() -> None:
    bundle = generate_dataset(seed=42, num_semesters=6, num_students=200)
    dirty_by_sem = {s.semester_id: s for s in bundle.dirty_semesters}
    latest_sem_id = bundle.dirty_semesters[-1].semester_id

    latest_categories = {
        e.category for e in bundle.ground_truth_errors if e.semester_id == latest_sem_id
    }
    assert set(HARD_ERROR_TYPES).issubset(latest_categories)
    assert set(SOFT_ERROR_TYPES).issubset(latest_categories)

    # Every recorded ground-truth error must actually hold in the dirty schedule.
    for err in bundle.ground_truth_errors:
        _verify_error_present(err, dirty_by_sem[err.semester_id])

    # Verify zero unintended hard errors: detected hard errors match recorded hard errors exactly.
    for sem in bundle.dirty_semesters:
        detected = set(_detect_hard_errors(sem))
        recorded = {
            (e.category, e.entity_id, tuple(sorted(e.section_ids)))
            for e in bundle.ground_truth_errors
            if e.semester_id == sem.semester_id and e.severity == "hard"
        }
        assert detected == recorded


def test_save_dataset_writes_ground_truth_errors_json(tmp_path: Path) -> None:
    bundle = generate_dataset(seed=7, num_semesters=6, num_students=100)
    paths = save_dataset(bundle, tmp_path / "data")
    gt_path = paths["ground_truth_errors"]
    assert gt_path.exists()

    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    assert payload["seed"] == 7
    categories = {e["category"] for e in payload["errors"]}
    assert set(HARD_ERROR_TYPES).issubset(categories)
    assert set(SOFT_ERROR_TYPES).issubset(categories)

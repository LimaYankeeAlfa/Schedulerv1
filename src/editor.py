from __future__ import annotations

import copy
import json
from pathlib import Path

from src.models import (
    DAYS,
    HOURS,
    Instructor,
    Section,
    SemesterSchedule,
    Student,
)

_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1


def _validate_day(day: str) -> str:
    if day not in DAYS:
        raise ValueError(f"Invalid day {day!r}; expected one of {DAYS}.")
    return day


def _validate_hours(start_hour: int, end_hour: int) -> tuple[int, int]:
    if isinstance(start_hour, bool) or isinstance(end_hour, bool):
        raise ValueError("start_hour and end_hour must be integers, not booleans.")
    start = int(start_hour)
    end = int(end_hour)
    if not (_MIN_START_HOUR <= start < end <= _MAX_END_HOUR):
        raise ValueError(
            f"Invalid time window ({start}, {end}); expected "
            f"{_MIN_START_HOUR} <= start_hour < end_hour <= {_MAX_END_HOUR}."
        )
    return start, end


def _find_section(schedule: SemesterSchedule, section_id: str) -> Section:
    for sec in schedule.sections:
        if sec.section_id == section_id:
            return sec
    raise ValueError(f"Unknown section_id: {section_id!r}.")


def _find_student(schedule: SemesterSchedule, student_id: str) -> Student:
    for student in schedule.students:
        if student.student_id == student_id:
            return student
    raise ValueError(f"Unknown student_id: {student_id!r}.")


def _find_instructor(schedule: SemesterSchedule, instructor_id: str) -> Instructor:
    for instructor in schedule.instructors:
        if instructor.instructor_id == instructor_id:
            return instructor
    raise ValueError(f"Unknown instructor_id: {instructor_id!r}.")


def _next_section_id(schedule: SemesterSchedule, course_id: str) -> str:
    existing = {sec.section_id for sec in schedule.sections}
    idx = 1
    while True:
        candidate = f"S{schedule.semester_id}-{course_id}-{idx:02d}"
        if candidate not in existing:
            return candidate
        idx += 1


def _next_student_id(schedule: SemesterSchedule) -> str:
    existing = {s.student_id for s in schedule.students}
    idx = len(schedule.students) + 1
    while True:
        candidate = f"STU-{idx:04d}"
        if candidate not in existing:
            return candidate
        idx += 1


def _next_instructor_id(schedule: SemesterSchedule) -> str:
    existing = {i.instructor_id for i in schedule.instructors}
    idx = len(schedule.instructors) + 1
    while True:
        candidate = f"INST-{idx:03d}"
        if candidate not in existing:
            return candidate
        idx += 1


def create_section(
    schedule: SemesterSchedule,
    *,
    course_id: str,
    instructor_id: str,
    room_id: str,
    day: str,
    start_hour: int,
    end_hour: int,
    student_ids: list[str] | None = None,
    section_id: str | None = None,
    is_pinned: bool = False,
) -> SemesterSchedule:
    """Create a new section on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)

    course_ids = {c.course_id for c in updated.courses}
    if course_id not in course_ids:
        raise ValueError(f"Unknown course_id: {course_id!r}.")

    room_ids = {r.room_id for r in updated.rooms}
    if room_id not in room_ids:
        raise ValueError(f"Unknown room_id: {room_id!r}.")

    instructor_ids = {i.instructor_id for i in updated.instructors}
    if instructor_id != "" and instructor_id not in instructor_ids:
        raise ValueError(f"Unknown instructor_id: {instructor_id!r}.")

    valid_day = _validate_day(day)
    valid_start, valid_end = _validate_hours(start_hour, end_hour)

    known_students = {s.student_id for s in updated.students}
    enrolled: list[str] = []
    if student_ids is not None:
        for sid in student_ids:
            if sid not in known_students:
                raise ValueError(f"Unknown student_id: {sid!r}.")
            if sid not in enrolled:
                enrolled.append(sid)

    existing_sec_ids = {sec.section_id for sec in updated.sections}
    if section_id is None:
        resolved_section_id = _next_section_id(updated, course_id)
    else:
        if not section_id.strip():
            raise ValueError("section_id must be non-empty.")
        if section_id in existing_sec_ids:
            raise ValueError(f"Duplicate section_id: {section_id!r}.")
        resolved_section_id = section_id

    updated.sections.append(
        Section(
            section_id=resolved_section_id,
            course_id=course_id,
            instructor_id=instructor_id,
            room_id=room_id,
            day=valid_day,
            start_hour=valid_start,
            end_hour=valid_end,
            student_ids=enrolled,
            is_pinned=bool(is_pinned),
        )
    )
    return updated


def update_section(
    schedule: SemesterSchedule,
    section_id: str,
    *,
    instructor_id: str | None = None,
    room_id: str | None = None,
    day: str | None = None,
    start_hour: int | None = None,
    end_hour: int | None = None,
    is_pinned: bool | None = None,
) -> SemesterSchedule:
    """Update fields of an existing section on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    sec = _find_section(updated, section_id)

    if instructor_id is not None:
        instructor_ids = {i.instructor_id for i in updated.instructors}
        if instructor_id != "" and instructor_id not in instructor_ids:
            raise ValueError(f"Unknown instructor_id: {instructor_id!r}.")
        sec.instructor_id = instructor_id

    if room_id is not None:
        room_ids = {r.room_id for r in updated.rooms}
        if room_id not in room_ids:
            raise ValueError(f"Unknown room_id: {room_id!r}.")
        sec.room_id = room_id

    if day is not None:
        sec.day = _validate_day(day)

    if start_hour is not None or end_hour is not None:
        new_start = sec.start_hour if start_hour is None else start_hour
        new_end = sec.end_hour if end_hour is None else end_hour
        sec.start_hour, sec.end_hour = _validate_hours(new_start, new_end)

    if is_pinned is not None:
        sec.is_pinned = bool(is_pinned)

    return updated


def delete_section(schedule: SemesterSchedule, section_id: str) -> SemesterSchedule:
    """Remove an existing section on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    _find_section(updated, section_id)
    updated.sections = [sec for sec in updated.sections if sec.section_id != section_id]
    return updated


def enroll_student(
    schedule: SemesterSchedule,
    student_id: str,
    section_id: str,
) -> SemesterSchedule:
    """Enroll a student into a section idempotently on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    _find_student(updated, student_id)
    sec = _find_section(updated, section_id)
    if student_id not in sec.student_ids:
        sec.student_ids.append(student_id)
    return updated


def unenroll_student(
    schedule: SemesterSchedule,
    student_id: str,
    section_id: str,
) -> SemesterSchedule:
    """Unenroll a student from a section idempotently on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    _find_student(updated, student_id)
    sec = _find_section(updated, section_id)
    sec.student_ids = [sid for sid in sec.student_ids if sid != student_id]
    return updated


def add_student(
    schedule: SemesterSchedule,
    *,
    is_irregular: bool = True,
    year_level: int = 2,
    completed_courses: list[str] | None = None,
    block_id: str | None = None,
    student_id: str | None = None,
) -> tuple[SemesterSchedule, Student]:
    """Add a new regular or irregular student on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    if isinstance(year_level, bool) or int(year_level) < 1:
        raise ValueError(f"year_level must be >= 1, got {year_level!r}.")

    existing_ids = {s.student_id for s in updated.students}
    if student_id is None:
        resolved_id = _next_student_id(updated)
    else:
        if not student_id.strip():
            raise ValueError("student_id must be non-empty.")
        if student_id in existing_ids:
            raise ValueError(f"Duplicate student_id: {student_id!r}.")
        resolved_id = student_id

    completed = list(dict.fromkeys(str(c) for c in (completed_courses or [])))
    student = Student(
        student_id=resolved_id,
        is_irregular=bool(is_irregular),
        year_level=int(year_level),
        completed_courses=completed,
        block_id=None if block_id is None else str(block_id),
        is_dropped=False,
    )
    updated.students.append(student)
    return updated, copy.deepcopy(student)


def drop_student(
    schedule: SemesterSchedule,
    student_id: str,
    *,
    remove_from_sections: bool = True,
) -> SemesterSchedule:
    """Mark a student as dropped, optionally removing them from all enrolled sections."""
    updated = copy.deepcopy(schedule)
    student = _find_student(updated, student_id)
    student.is_dropped = True
    if remove_from_sections:
        for sec in updated.sections:
            sec.student_ids = [sid for sid in sec.student_ids if sid != student_id]
    return updated


def reinstate_student(schedule: SemesterSchedule, student_id: str) -> SemesterSchedule:
    """Reinstate a previously dropped student on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    student = _find_student(updated, student_id)
    student.is_dropped = False
    return updated


def add_instructor(
    schedule: SemesterSchedule,
    *,
    name: str,
    department: str = "CS",
    instructor_id: str | None = None,
) -> tuple[SemesterSchedule, Instructor]:
    """Add a new active instructor on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    if not str(name).strip():
        raise ValueError("Instructor name must be non-empty.")
    if not str(department).strip():
        raise ValueError("Instructor department must be non-empty.")

    existing_ids = {i.instructor_id for i in updated.instructors}
    if instructor_id is None:
        resolved_id = _next_instructor_id(updated)
    else:
        if not instructor_id.strip():
            raise ValueError("instructor_id must be non-empty.")
        if instructor_id in existing_ids:
            raise ValueError(f"Duplicate instructor_id: {instructor_id!r}.")
        resolved_id = instructor_id

    instructor = Instructor(
        instructor_id=resolved_id,
        name=str(name).strip(),
        department=str(department).strip(),
        is_active=True,
    )
    updated.instructors.append(instructor)
    return updated, copy.deepcopy(instructor)


def lay_off_instructor(
    schedule: SemesterSchedule,
    instructor_id: str,
    *,
    unassign_sections: bool = False,
) -> SemesterSchedule:
    """Mark an instructor inactive, optionally clearing instructor_id on their sections."""
    updated = copy.deepcopy(schedule)
    instructor = _find_instructor(updated, instructor_id)
    instructor.is_active = False
    if unassign_sections:
        for sec in updated.sections:
            if sec.instructor_id == instructor_id:
                sec.instructor_id = ""
    return updated


def reinstate_instructor(schedule: SemesterSchedule, instructor_id: str) -> SemesterSchedule:
    """Mark an instructor active again on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    instructor = _find_instructor(updated, instructor_id)
    instructor.is_active = True
    return updated


def save_schedule_json(schedule: SemesterSchedule, path: str | Path) -> Path:
    """Persist a SemesterSchedule to JSON atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(schedule.to_dict(), indent=2) + "\n"
    tmp_path = target.parent / f".{target.name}.tmp"
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def load_schedule_json(path: str | Path) -> SemesterSchedule:
    """Load a SemesterSchedule from a JSON file."""
    src_path = Path(path)
    payload = json.loads(src_path.read_text(encoding="utf-8"))
    return SemesterSchedule.from_dict(payload)

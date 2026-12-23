from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TypeVar

from src.models import DAYS, HOURS, Instructor, Section, SemesterSchedule, Student

_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1
_T = TypeVar("_T")

def _validate_day(day: str) -> str:
    if day not in DAYS:
        raise ValueError(f"Invalid day {day!r}; expected one of {DAYS}.")
    return day

def _validate_hours(start_hour: int, end_hour: int) -> tuple[int, int]:
    if isinstance(start_hour, bool) or isinstance(end_hour, bool):
        raise ValueError("start_hour and end_hour must be integers, not booleans.")
    start, end = int(start_hour), int(end_hour)
    if not (_MIN_START_HOUR <= start < end <= _MAX_END_HOUR):
        raise ValueError(f"Invalid time window ({start}, {end}); expected {_MIN_START_HOUR} <= start_hour < end_hour <= {_MAX_END_HOUR}.")
    return start, end

def _find_by_id(items: list[_T], attr: str, value: str) -> _T:
    for item in items:
        if getattr(item, attr) == value:
            return item
    raise ValueError(f"Unknown {attr}: {value!r}.")

def _check_instructor_id(schedule: SemesterSchedule, instructor_id: str) -> None:
    if instructor_id != "":
        _find_by_id(schedule.instructors, "instructor_id", instructor_id)

def _resolve_new_id(
    requested: str | None, existing: set[str], label: str, prefix: str, width: int, start: int
) -> str:
    if requested is not None:
        if not requested.strip():
            raise ValueError(f"{label} must be non-empty.")
        if requested in existing:
            raise ValueError(f"Duplicate {label}: {requested!r}.")
        return requested
    idx = start
    while (candidate := f"{prefix}{idx:0{width}d}") in existing:
        idx += 1
    return candidate


def create_section(
    schedule: SemesterSchedule, *, course_id: str, instructor_id: str, room_id: str, day: str,
    start_hour: int, end_hour: int, student_ids: list[str] | None = None,
    section_id: str | None = None, is_pinned: bool = False,
) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.courses, "course_id", course_id)
    _find_by_id(updated.rooms, "room_id", room_id)
    _check_instructor_id(updated, instructor_id)
    valid_day = _validate_day(day)
    valid_start, valid_end = _validate_hours(start_hour, end_hour)

    known_students = {s.student_id for s in updated.students}
    enrolled = list(dict.fromkeys(student_ids or []))
    for sid in enrolled:
        if sid not in known_students:
            raise ValueError(f"Unknown student_id: {sid!r}.")

    resolved_id = _resolve_new_id(section_id, {s.section_id for s in updated.sections}, "section_id", f"S{updated.semester_id}-{course_id}-", 2, 1)
    updated.sections.append(Section(resolved_id, course_id, instructor_id, room_id, valid_day, valid_start, valid_end, enrolled, bool(is_pinned)))
    return updated

def update_section(
    schedule: SemesterSchedule, section_id: str, *, instructor_id: str | None = None, room_id: str | None = None,
    day: str | None = None, start_hour: int | None = None, end_hour: int | None = None, is_pinned: bool | None = None,
) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    sec = _find_by_id(updated.sections, "section_id", section_id)
    if instructor_id is not None:
        _check_instructor_id(updated, instructor_id)
        sec.instructor_id = instructor_id
    if room_id is not None:
        _find_by_id(updated.rooms, "room_id", room_id)
        sec.room_id = room_id
    if day is not None:
        sec.day = _validate_day(day)
    if start_hour is not None or end_hour is not None:
        s = sec.start_hour if start_hour is None else start_hour
        e = sec.end_hour if end_hour is None else end_hour
        sec.start_hour, sec.end_hour = _validate_hours(s, e)
    if is_pinned is not None:
        sec.is_pinned = bool(is_pinned)
    return updated

def delete_section(schedule: SemesterSchedule, section_id: str) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.sections, "section_id", section_id)
    updated.sections = [sec for sec in updated.sections if sec.section_id != section_id]
    return updated


def enroll_student(schedule: SemesterSchedule, student_id: str, section_id: str) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.students, "student_id", student_id)
    sec = _find_by_id(updated.sections, "section_id", section_id)
    if student_id not in sec.student_ids:
        sec.student_ids.append(student_id)
    return updated

def unenroll_student(schedule: SemesterSchedule, student_id: str, section_id: str) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.students, "student_id", student_id)
    sec = _find_by_id(updated.sections, "section_id", section_id)
    sec.student_ids = [sid for sid in sec.student_ids if sid != student_id]
    return updated

def add_student(
    schedule: SemesterSchedule, *, is_irregular: bool = True, year_level: int = 2,
    completed_courses: list[str] | None = None, block_id: str | None = None, student_id: str | None = None,
) -> tuple[SemesterSchedule, Student]:
    updated = copy.deepcopy(schedule)
    if isinstance(year_level, bool) or int(year_level) < 1:
        raise ValueError(f"year_level must be >= 1, got {year_level!r}.")
    resolved_id = _resolve_new_id(student_id, {s.student_id for s in updated.students}, "student_id", "STU-", 4, len(updated.students) + 1)
    completed = list(dict.fromkeys(str(c) for c in (completed_courses or [])))
    student = Student(resolved_id, bool(is_irregular), int(year_level), completed, None if block_id is None else str(block_id), False)
    updated.students.append(student)
    return updated, copy.deepcopy(student)

def drop_student(schedule: SemesterSchedule, student_id: str, *, remove_from_sections: bool = True) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.students, "student_id", student_id).is_dropped = True
    if remove_from_sections:
        for sec in updated.sections:
            sec.student_ids = [sid for sid in sec.student_ids if sid != student_id]
    return updated

def reinstate_student(schedule: SemesterSchedule, student_id: str) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.students, "student_id", student_id).is_dropped = False
    return updated


def add_instructor(
    schedule: SemesterSchedule, *, name: str, department: str = "CS", instructor_id: str | None = None,
) -> tuple[SemesterSchedule, Instructor]:
    updated = copy.deepcopy(schedule)
    clean_name, clean_dept = str(name).strip(), str(department).strip()
    if not clean_name:
        raise ValueError("Instructor name must be non-empty.")
    if not clean_dept:
        raise ValueError("Instructor department must be non-empty.")
    resolved_id = _resolve_new_id(instructor_id, {i.instructor_id for i in updated.instructors}, "instructor_id", "INST-", 3, len(updated.instructors) + 1)
    instructor = Instructor(resolved_id, clean_name, clean_dept, True)
    updated.instructors.append(instructor)
    return updated, copy.deepcopy(instructor)

def lay_off_instructor(schedule: SemesterSchedule, instructor_id: str, *, unassign_sections: bool = False) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.instructors, "instructor_id", instructor_id).is_active = False
    if unassign_sections:
        for sec in updated.sections:
            if sec.instructor_id == instructor_id:
                sec.instructor_id = ""
    return updated

def reinstate_instructor(schedule: SemesterSchedule, instructor_id: str) -> SemesterSchedule:
    updated = copy.deepcopy(schedule)
    _find_by_id(updated.instructors, "instructor_id", instructor_id).is_active = True
    return updated


def save_schedule_json(schedule: SemesterSchedule, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp"
    try:
        tmp_path.write_text(json.dumps(schedule.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target

def load_schedule_json(path: str | Path) -> SemesterSchedule:
    return SemesterSchedule.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

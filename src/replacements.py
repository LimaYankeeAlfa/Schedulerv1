from __future__ import annotations

from typing import Any

from src.editor import update_section
from src.models import (
    Course,
    Instructor,
    MAX_BACK_TO_BACK_DIST,
    Room,
    Section,
    SemesterSchedule,
)


def _times_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _format_hour_12h(hour: int) -> str:
    normalized = int(hour) % 24
    period = "AM" if normalized < 12 else "PM"
    display_hour = normalized % 12
    if display_hour == 0:
        display_hour = 12
    return f"{display_hour}:00 {period}"


def _format_time_range_12h(start_hour: int, end_hour: int) -> str:
    return f"{_format_hour_12h(start_hour)} - {_format_hour_12h(end_hour)}"


def _validate_max_results(max_results: int) -> int:
    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 0:
        raise ValueError(f"max_results must be a non-negative integer, got {max_results!r}.")
    return max_results


def _find_section(schedule: SemesterSchedule, section_id: str) -> Section:
    for sec in schedule.sections:
        if sec.section_id == section_id:
            return sec
    raise ValueError(f"Unknown section_id: {section_id!r}.")


def _find_course(schedule: SemesterSchedule, course_id: str) -> Course:
    for course in schedule.courses:
        if course.course_id == course_id:
            return course
    raise ValueError(f"Unknown course_id: {course_id!r}.")


def _course_department_prefix(course_id: str) -> str:
    chars: list[str] = []
    for ch in course_id.strip():
        if ch.isalpha():
            chars.append(ch)
        else:
            break
    return "".join(chars).upper()


def _infer_target_department(
    sec: Section,
    instructor_by_id: dict[str, Instructor],
) -> str:
    if sec.instructor_id:
        current_inst = instructor_by_id.get(sec.instructor_id)
        if current_inst is not None and current_inst.department.strip():
            return current_inst.department.strip().upper()
    return _course_department_prefix(sec.course_id)


def _overlapping_instructor_sections(
    schedule: SemesterSchedule,
    target_sec: Section,
    instructor_id: str,
) -> list[Section]:
    conflicts: list[Section] = []
    for other in schedule.sections:
        if other.section_id == target_sec.section_id:
            continue
        if other.instructor_id != instructor_id:
            continue
        if other.day != target_sec.day:
            continue
        if _times_overlap(
            other.start_hour,
            other.end_hour,
            target_sec.start_hour,
            target_sec.end_hour,
        ):
            conflicts.append(other)
    return conflicts


def _overlapping_room_sections(
    schedule: SemesterSchedule,
    target_sec: Section,
    room_id: str,
) -> list[Section]:
    conflicts: list[Section] = []
    for other in schedule.sections:
        if other.section_id == target_sec.section_id:
            continue
        if other.room_id != room_id:
            continue
        if other.day != target_sec.day:
            continue
        if _times_overlap(
            other.start_hour,
            other.end_hour,
            target_sec.start_hour,
            target_sec.end_hour,
        ):
            conflicts.append(other)
    return conflicts


def _compute_student_walk_impact(
    schedule: SemesterSchedule,
    target_sec: Section,
    candidate_room: Room,
    room_by_id: dict[str, Room],
) -> tuple[int, float]:
    enrolled_students = sorted(set(target_sec.student_ids))
    if not enrolled_students:
        return 0, 0.0

    enrolled_set = set(enrolled_students)
    day_sections_by_student: dict[str, list[Section]] = {sid: [] for sid in enrolled_students}
    for sec in schedule.sections:
        if sec.day != target_sec.day:
            continue
        for sid in set(sec.student_ids):
            if sid in enrolled_set:
                day_sections_by_student[sid].append(sec)

    far_walk_students = 0
    all_distances: list[float] = []

    for sid in enrolled_students:
        day_secs = sorted(
            day_sections_by_student[sid],
            key=lambda s: (s.start_hour, s.end_hour, s.section_id),
        )
        student_has_far_walk = False
        for idx in range(len(day_secs) - 1):
            prev_sec = day_secs[idx]
            next_sec = day_secs[idx + 1]
            if next_sec.start_hour - prev_sec.end_hour != 0:
                continue
            if prev_sec.section_id == target_sec.section_id:
                other_room = room_by_id.get(next_sec.room_id)
            elif next_sec.section_id == target_sec.section_id:
                other_room = room_by_id.get(prev_sec.room_id)
            else:
                continue
            if other_room is None:
                continue
            dist = candidate_room.distance_to(other_room)
            all_distances.append(dist)
            if dist > MAX_BACK_TO_BACK_DIST:
                student_has_far_walk = True
        if student_has_far_walk:
            far_walk_students += 1

    avg_distance = round(sum(all_distances) / len(all_distances), 2) if all_distances else 0.0
    return far_walk_students, float(avg_distance)


def _teacher_load_label(section_count: int) -> str:
    if section_count <= 2:
        return "light load"
    if section_count <= 4:
        return "moderate load"
    return "heavy load"


def find_substitute_teachers(
    schedule: SemesterSchedule,
    section_id: str,
    *,
    max_results: int = 5,
) -> list[dict[str, Any]]:
    """Return ranked, conflict-free active substitute teachers for a section."""
    limit = _validate_max_results(max_results)
    target_sec = _find_section(schedule, section_id)
    if limit == 0:
        return []

    instructor_by_id = {inst.instructor_id: inst for inst in schedule.instructors}
    target_dept = _infer_target_department(target_sec, instructor_by_id)

    section_counts: dict[str, int] = {}
    hour_counts: dict[str, int] = {}
    for sec in schedule.sections:
        if not sec.instructor_id:
            continue
        section_counts[sec.instructor_id] = section_counts.get(sec.instructor_id, 0) + 1
        hour_counts[sec.instructor_id] = (
            hour_counts.get(sec.instructor_id, 0) + (sec.end_hour - sec.start_hour)
        )

    time_range = _format_time_range_12h(target_sec.start_hour, target_sec.end_hour)
    ranked: list[tuple[tuple[int, int, int, str], dict[str, Any]]] = []

    for inst in schedule.instructors:
        if not inst.is_active:
            continue
        if inst.instructor_id == target_sec.instructor_id:
            continue
        if _overlapping_instructor_sections(schedule, target_sec, inst.instructor_id):
            continue

        same_department = bool(
            target_dept and inst.department.strip().upper() == target_dept
        )
        current_sections = section_counts.get(inst.instructor_id, 0)
        current_hours = hour_counts.get(inst.instructor_id, 0)

        score = round(
            (60.0 if same_department else 0.0)
            + (39.0 / (1.0 + current_sections))
            + (1.0 / (1.0 + current_hours)),
            2,
        )

        dept_phrase = (
            f"Same department ({inst.department})"
            if same_department
            else f"Other department ({inst.department})"
        )
        load_label = _teacher_load_label(current_sections)
        class_word = "class" if current_sections == 1 else "classes"
        hour_word = "hr/wk" if current_hours == 1 else "hrs/wk"
        reason = (
            f"{dept_phrase}, {load_label} "
            f"({current_sections} {class_word}, {current_hours} {hour_word}), "
            f"free {target_sec.day} {time_range}"
        )

        entry = {
            "instructor_id": inst.instructor_id,
            "name": inst.name,
            "department": inst.department,
            "same_department": same_department,
            "current_sections": int(current_sections),
            "current_hours": int(current_hours),
            "score": float(score),
            "reason": reason,
        }
        sort_key = (
            0 if same_department else 1,
            current_sections,
            current_hours,
            inst.instructor_id,
        )
        ranked.append((sort_key, entry))

    ranked.sort(key=lambda item: item[0])
    return [entry for _, entry in ranked[:limit]]


def apply_substitute_teacher(
    schedule: SemesterSchedule,
    section_id: str,
    new_instructor_id: str,
) -> SemesterSchedule:
    """Validate and assign a conflict-free active substitute teacher to a section."""
    target_sec = _find_section(schedule, section_id)
    if not new_instructor_id or not str(new_instructor_id).strip():
        raise ValueError("new_instructor_id must be a non-empty active instructor ID.")

    instructor_by_id = {inst.instructor_id: inst for inst in schedule.instructors}
    inst = instructor_by_id.get(new_instructor_id)
    if inst is None:
        raise ValueError(f"Unknown instructor_id: {new_instructor_id!r}.")
    if not inst.is_active:
        raise ValueError(
            f"Instructor {new_instructor_id!r} ({inst.name}) is inactive and cannot be assigned."
        )

    conflicts = _overlapping_instructor_sections(schedule, target_sec, new_instructor_id)
    if conflicts:
        conflict_ids = ", ".join(sorted(sec.section_id for sec in conflicts))
        raise ValueError(
            f"Instructor {new_instructor_id!r} has a time overlap on {target_sec.day} "
            f"{_format_time_range_12h(target_sec.start_hour, target_sec.end_hour)} "
            f"with section(s): {conflict_ids}."
        )

    return update_section(schedule, section_id, instructor_id=new_instructor_id)


def find_replacement_rooms(
    schedule: SemesterSchedule,
    section_id: str,
    *,
    max_results: int = 5,
    include_current: bool = False,
) -> list[dict[str, Any]]:
    """Return ranked, conflict-free replacement rooms for a section."""
    limit = _validate_max_results(max_results)
    target_sec = _find_section(schedule, section_id)
    course = _find_course(schedule, target_sec.course_id)
    if limit == 0:
        return []

    room_by_id = {room.room_id: room for room in schedule.rooms}
    current_room = room_by_id.get(target_sec.room_id)
    enrolled_count = len(target_sec.student_ids)

    ranked: list[tuple[tuple[int, int, int, int, str], dict[str, Any]]] = []

    for room in schedule.rooms:
        if not include_current and room.room_id == target_sec.room_id:
            continue
        if room.capacity < enrolled_count:
            continue
        if course.requires_lab and not room.is_lab:
            continue
        if _overlapping_room_sections(schedule, target_sec, room.room_id):
            continue

        same_building = bool(
            current_room is not None and room.building == current_room.building
        )
        same_floor = bool(
            same_building and current_room is not None and room.floor == current_room.floor
        )
        spare_seats = room.capacity - enrolled_count
        far_walk_students, avg_walk_distance = _compute_student_walk_impact(
            schedule,
            target_sec,
            room,
            room_by_id,
        )

        score = round(
            (76.0 / (1.0 + far_walk_students))
            + (15.0 if same_building else 0.0)
            + (5.0 if same_floor else 0.0)
            + (4.0 / (1.0 + spare_seats)),
            2,
        )

        location_phrase = (
            f"Same building ({room.building}, Floor {room.floor})"
            if same_building
            else f"{room.building}, Floor {room.floor}"
        )
        student_word = "student" if enrolled_count == 1 else "students"
        if far_walk_students == 0:
            walk_phrase = "no far walks"
        else:
            walk_word = "student" if far_walk_students == 1 else "students"
            walk_phrase = f"{far_walk_students} {walk_word} with far back-to-back walk"
        reason = (
            f"{location_phrase}, seats {room.capacity} for {enrolled_count} "
            f"{student_word}, {walk_phrase}"
        )

        entry = {
            "room_id": room.room_id,
            "building": room.building,
            "floor": int(room.floor),
            "capacity": int(room.capacity),
            "enrolled_count": int(enrolled_count),
            "spare_seats": int(spare_seats),
            "is_lab": bool(room.is_lab),
            "same_building": same_building,
            "same_floor": same_floor,
            "far_walk_students": int(far_walk_students),
            "avg_walk_distance": float(avg_walk_distance),
            "score": float(score),
            "reason": reason,
        }
        sort_key = (
            far_walk_students,
            0 if same_building else 1,
            0 if same_floor else 1,
            spare_seats,
            room.room_id,
        )
        ranked.append((sort_key, entry))

    ranked.sort(key=lambda item: item[0])
    return [entry for _, entry in ranked[:limit]]


def apply_replacement_room(
    schedule: SemesterSchedule,
    section_id: str,
    new_room_id: str,
) -> SemesterSchedule:
    """Validate and move a section to a conflict-free replacement room."""
    target_sec = _find_section(schedule, section_id)
    course = _find_course(schedule, target_sec.course_id)

    room_by_id = {room.room_id: room for room in schedule.rooms}
    room = room_by_id.get(new_room_id)
    if room is None:
        raise ValueError(f"Unknown room_id: {new_room_id!r}.")

    enrolled_count = len(target_sec.student_ids)
    if room.capacity < enrolled_count:
        raise ValueError(
            f"Room {new_room_id!r} capacity ({room.capacity}) is too small for "
            f"section {section_id!r} ({enrolled_count} enrolled students)."
        )

    if course.requires_lab and not room.is_lab:
        raise ValueError(
            f"Room {new_room_id!r} is not a lab room, required for course {course.course_id!r}."
        )

    conflicts = _overlapping_room_sections(schedule, target_sec, new_room_id)
    if conflicts:
        conflict_ids = ", ".join(sorted(sec.section_id for sec in conflicts))
        raise ValueError(
            f"Room {new_room_id!r} has a time overlap on {target_sec.day} "
            f"{_format_time_range_12h(target_sec.start_hour, target_sec.end_hour)} "
            f"with section(s): {conflict_ids}."
        )

    return update_section(schedule, section_id, room_id=new_room_id)

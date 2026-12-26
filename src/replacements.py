from __future__ import annotations

from itertools import takewhile
from typing import Any

from src.editor import update_section
from src.models import Course, Instructor, MAX_BACK_TO_BACK_DIST, Room, Section, SemesterSchedule


def _fmt_range_12h(start: int, end: int) -> str:
    return " - ".join(f"{(int(h) % 24) % 12 or 12}:00 {'AM' if int(h) % 24 < 12 else 'PM'}" for h in (start, end))


def _validate_max_results(max_results: int) -> int:
    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 0:
        raise ValueError(f"max_results must be a non-negative integer, got {max_results!r}.")
    return max_results


def _find(items: list[Any], attr: str, value: str) -> Any:
    item = next((x for x in items if getattr(x, attr) == value), None)
    if item is None:
        raise ValueError(f"Unknown {attr}: {value!r}.")
    return item


def _infer_target_department(sec: Section, instructor_by_id: dict[str, Instructor]) -> str:
    inst = instructor_by_id.get(sec.instructor_id) if sec.instructor_id else None
    if inst is not None and inst.department.strip():
        return inst.department.strip().upper()
    return "".join(takewhile(str.isalpha, sec.course_id.strip())).upper()


def _overlapping_sections(schedule: SemesterSchedule, target: Section, attr: str, value: str) -> list[Section]:
    return [
        s for s in schedule.sections
        if s.section_id != target.section_id and getattr(s, attr) == value
        and s.day == target.day and s.start_hour < target.end_hour and target.start_hour < s.end_hour
    ]


def _check_no_overlap(schedule: SemesterSchedule, target: Section, attr: str, value: str, label: str) -> None:
    conflicts = _overlapping_sections(schedule, target, attr, value)
    if conflicts:
        ids = ", ".join(sorted(s.section_id for s in conflicts))
        raise ValueError(
            f"{label} {value!r} has a time overlap on {target.day} "
            f"{_fmt_range_12h(target.start_hour, target.end_hour)} with section(s): {ids}."
        )


def _compute_student_walk_impact(
    schedule: SemesterSchedule, target_sec: Section, candidate_room: Room, room_by_id: dict[str, Room]
) -> tuple[int, float]:
    enrolled = sorted(set(target_sec.student_ids))
    if not enrolled:
        return 0, 0.0
    day_secs_by_stu: dict[str, list[Section]] = {sid: [] for sid in enrolled}
    for sec in schedule.sections:
        if sec.day == target_sec.day:
            for sid in set(sec.student_ids):
                if sid in day_secs_by_stu:
                    day_secs_by_stu[sid].append(sec)

    far_walks = 0
    distances: list[float] = []
    for sid in enrolled:
        ordered = sorted(day_secs_by_stu[sid], key=lambda s: (s.start_hour, s.end_hour, s.section_id))
        has_far = False
        for prev_s, next_s in zip(ordered, ordered[1:]):
            if next_s.start_hour != prev_s.end_hour:
                continue
            other = next_s if prev_s.section_id == target_sec.section_id else (prev_s if next_s.section_id == target_sec.section_id else None)
            if other is not None and (other_room := room_by_id.get(other.room_id)) is not None:
                dist = candidate_room.distance_to(other_room)
                distances.append(dist)
                has_far = has_far or dist > MAX_BACK_TO_BACK_DIST
        far_walks += has_far
    avg_dist = round(sum(distances) / len(distances), 2) if distances else 0.0
    return far_walks, float(avg_dist)


def find_substitute_teachers(
    schedule: SemesterSchedule, section_id: str, *, max_results: int = 5
) -> list[dict[str, Any]]:
    """Return ranked, conflict-free active substitute teachers for a section."""
    limit = _validate_max_results(max_results)
    target_sec: Section = _find(schedule.sections, "section_id", section_id)
    if limit == 0:
        return []

    instructor_by_id = {i.instructor_id: i for i in schedule.instructors}
    target_dept = _infer_target_department(target_sec, instructor_by_id)
    sec_counts: dict[str, int] = {}
    hr_counts: dict[str, int] = {}
    for sec in schedule.sections:
        if sec.instructor_id:
            sec_counts[sec.instructor_id] = sec_counts.get(sec.instructor_id, 0) + 1
            hr_counts[sec.instructor_id] = hr_counts.get(sec.instructor_id, 0) + (sec.end_hour - sec.start_hour)

    time_range = _fmt_range_12h(target_sec.start_hour, target_sec.end_hour)
    ranked: list[tuple[tuple[int, int, int, str], dict[str, Any]]] = []
    for inst in schedule.instructors:
        if not inst.is_active or inst.instructor_id == target_sec.instructor_id or _overlapping_sections(schedule, target_sec, "instructor_id", inst.instructor_id):
            continue
        same_dept = bool(target_dept and inst.department.strip().upper() == target_dept)
        c_secs, c_hrs = sec_counts.get(inst.instructor_id, 0), hr_counts.get(inst.instructor_id, 0)
        score = round((60.0 if same_dept else 0.0) + (39.0 / (1.0 + c_secs)) + (1.0 / (1.0 + c_hrs)), 2)
        load_label = "light load" if c_secs <= 2 else ("moderate load" if c_secs <= 4 else "heavy load")
        reason = (
            f"{'Same' if same_dept else 'Other'} department ({inst.department}), {load_label} "
            f"({c_secs} {'class' if c_secs == 1 else 'classes'}, {c_hrs} {'hr/wk' if c_hrs == 1 else 'hrs/wk'}), "
            f"free {target_sec.day} {time_range}"
        )
        ranked.append((
            (0 if same_dept else 1, c_secs, c_hrs, inst.instructor_id),
            {
                "instructor_id": inst.instructor_id, "name": inst.name, "department": inst.department,
                "same_department": same_dept, "current_sections": int(c_secs),
                "current_hours": int(c_hrs), "score": float(score), "reason": reason,
            },
        ))
    return [entry for _, entry in sorted(ranked, key=lambda item: item[0])[:limit]]


def apply_substitute_teacher(
    schedule: SemesterSchedule, section_id: str, new_instructor_id: str
) -> SemesterSchedule:
    """Validate and assign a conflict-free active substitute teacher to a section."""
    target_sec: Section = _find(schedule.sections, "section_id", section_id)
    if not new_instructor_id or not str(new_instructor_id).strip():
        raise ValueError("new_instructor_id must be a non-empty active instructor ID.")
    inst: Instructor = _find(schedule.instructors, "instructor_id", new_instructor_id)
    if not inst.is_active:
        raise ValueError(f"Instructor {new_instructor_id!r} ({inst.name}) is inactive and cannot be assigned.")
    _check_no_overlap(schedule, target_sec, "instructor_id", new_instructor_id, "Instructor")
    return update_section(schedule, section_id, instructor_id=new_instructor_id)


def find_replacement_rooms(
    schedule: SemesterSchedule, section_id: str, *, max_results: int = 5, include_current: bool = False,
    exclude_room_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return ranked, conflict-free replacement rooms for a section."""
    limit = _validate_max_results(max_results)
    target_sec: Section = _find(schedule.sections, "section_id", section_id)
    course: Course = _find(schedule.courses, "course_id", target_sec.course_id)
    if limit == 0:
        return []

    room_by_id = {r.room_id: r for r in schedule.rooms}
    cur_room = room_by_id.get(target_sec.room_id)
    enrolled = len(set(target_sec.student_ids))
    excluded = set(exclude_room_ids or ())
    ranked: list[tuple[tuple[int, int, int, int, str], dict[str, Any]]] = []
    for room in schedule.rooms:
        if (
            room.room_id in excluded
            or (not include_current and room.room_id == target_sec.room_id)
            or room.capacity < enrolled
            or (course.requires_lab and not room.is_lab)
            or _overlapping_sections(schedule, target_sec, "room_id", room.room_id)
        ):
            continue
        same_bldg = bool(cur_room is not None and room.building == cur_room.building)
        same_floor = bool(same_bldg and cur_room is not None and room.floor == cur_room.floor)
        spare = room.capacity - enrolled
        far_walks, avg_dist = _compute_student_walk_impact(schedule, target_sec, room, room_by_id)
        score = round(
            (76.0 / (1.0 + far_walks)) + (15.0 if same_bldg else 0.0) + (5.0 if same_floor else 0.0) + (4.0 / (1.0 + spare)), 2
        )
        loc = f"Same building ({room.building}, Floor {room.floor})" if same_bldg else f"{room.building}, Floor {room.floor}"
        walk_txt = "no far walks" if far_walks == 0 else f"{far_walks} {'student' if far_walks == 1 else 'students'} with far back-to-back walk"
        ranked.append((
            (far_walks, 0 if same_bldg else 1, 0 if same_floor else 1, spare, room.room_id),
            {
                "room_id": room.room_id, "building": room.building, "floor": int(room.floor),
                "capacity": int(room.capacity), "enrolled_count": int(enrolled), "spare_seats": int(spare),
                "is_lab": bool(room.is_lab), "same_building": same_bldg, "same_floor": same_floor,
                "far_walk_students": int(far_walks), "avg_walk_distance": float(avg_dist),
                "score": float(score),
                "reason": f"{loc}, seats {room.capacity} for {enrolled} {'student' if enrolled == 1 else 'students'}, {walk_txt}",
            },
        ))
    return [entry for _, entry in sorted(ranked, key=lambda item: item[0])[:limit]]


def apply_replacement_room(schedule: SemesterSchedule, section_id: str, new_room_id: str) -> SemesterSchedule:
    """Validate and move a section to a conflict-free replacement room."""
    target_sec: Section = _find(schedule.sections, "section_id", section_id)
    course: Course = _find(schedule.courses, "course_id", target_sec.course_id)
    room: Room = _find(schedule.rooms, "room_id", new_room_id)
    enrolled = len(set(target_sec.student_ids))
    if room.capacity < enrolled:
        raise ValueError(f"Room {new_room_id!r} capacity ({room.capacity}) is too small for section {section_id!r} ({enrolled} enrolled students).")
    if course.requires_lab and not room.is_lab:
        raise ValueError(f"Room {new_room_id!r} is not a lab room, required for course {course.course_id!r}.")
    _check_no_overlap(schedule, target_sec, "room_id", new_room_id, "Room")
    return update_section(schedule, section_id, room_id=new_room_id)

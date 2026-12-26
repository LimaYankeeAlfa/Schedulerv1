from __future__ import annotations

import copy
from typing import Any

from src.admin_ux import format_time_range_12h
from src.models import (
    Course, Instructor, MAX_BACK_TO_BACK_DIST, MAX_DAILY_UNITS, MAX_GAP_HOURS, Room, Section, SemesterSchedule,
)


def _format_slot_12h(sec: Section) -> str:
    return f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}"


def _check_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")


def _effective_room_capacity(course: Course, room: Room, max_lab_cap: int) -> int:
    return min(room.capacity, max_lab_cap) if (course.requires_lab and max_lab_cap > 0) else room.capacity


def _find(items: list[Any], attr: str, value: str, label: str | None = None) -> Any:
    item = next((x for x in items if getattr(x, attr) == value), None)
    if item is None:
        raise ValueError(f"Unknown {label or attr}: {value!r}.")
    return item


def _build_indexes(schedule: SemesterSchedule) -> tuple[dict[str, Course], dict[str, Room], dict[str, Instructor], int]:
    return (
        {c.course_id: c for c in schedule.courses}, {r.room_id: r for r in schedule.rooms},
        {i.instructor_id: i for i in schedule.instructors}, max((r.capacity for r in schedule.rooms if r.is_lab), default=0),
    )


def _student_schedule_penalty(
    student_sections: list[Section], course_by_id: dict[str, Course], room_by_id: dict[str, Room]
) -> tuple[int, int, int, int, int]:
    """Return exact student lexicographic cost: (overlaps, overload_days, long_gaps, far_b2b, gap_hours)."""
    overlaps = overloads = long_gaps = far_b2b = gap_hours = 0
    by_day: dict[str, list[Section]] = {}
    for sec in student_sections:
        by_day.setdefault(sec.day, []).append(sec)
    for day_secs in by_day.values():
        ordered = sorted(day_secs, key=lambda s: (s.start_hour, s.end_hour, s.section_id))
        overlaps += sum(
            a.start_hour < b.end_hour and b.start_hour < a.end_hour
            for i, a in enumerate(ordered) for b in ordered[i + 1 :]
        )
        overloads += sum(course_by_id[s.course_id].units for s in ordered if s.course_id in course_by_id) > MAX_DAILY_UNITS
        for prev_s, next_s in zip(ordered, ordered[1:]):
            gap = next_s.start_hour - prev_s.end_hour
            if gap > 0:
                gap_hours += gap
            if gap >= MAX_GAP_HOURS:
                long_gaps += 1
            elif (
                gap == 0
                and prev_s.room_id in room_by_id
                and next_s.room_id in room_by_id
                and room_by_id[prev_s.room_id].distance_to(room_by_id[next_s.room_id]) > MAX_BACK_TO_BACK_DIST
            ):
                far_b2b += 1
    return (overlaps, overloads, long_gaps, far_b2b, gap_hours)


def _describe_switch_reason(
    course_id: str, curr: tuple[int, int, int, int, int, int], alt: tuple[int, int, int, int, int, int]
) -> str:
    if alt[0] < curr[0]:
        d = curr[0] - alt[0]
        return f"Resolved {d} schedule time {'overlap' if d == 1 else 'overlaps'} by switching to an open {course_id} section."
    if curr[1] > 0:
        return f"Moved out of an over-capacity {course_id} section into an open section with available seats."
    for idx, sg, pl, tpl in (
        (2, "day", "days", "Reduced daily unit overload on {d} {u} by switching to a better-fitting {c} section."),
        (3, "gap", "gaps", "Eliminated {d} long empty wait {u} by switching to a better-fitting {c} section."),
        (4, "walk", "walks", "Avoided {d} far back-to-back {u} by switching to a closer {c} section."),
    ):
        if alt[idx] < curr[idx]:
            d = curr[idx] - alt[idx]
            return tpl.format(d=d, u=sg if d == 1 else pl, c=course_id)
    d = curr[5] - alt[5]
    return f"Shortened daily wait time by {d} {'hour' if d == 1 else 'hours'} by switching {course_id} sections."


def reassign_irregular_sections(
    schedule: SemesterSchedule, *, max_passes: int = 2
) -> tuple[SemesterSchedule, list[dict[str, Any]]]:
    """Switch active irregular students to better-fitting open sections of the same course."""
    _check_non_negative_int("max_passes", max_passes)
    updated = copy.deepcopy(schedule)
    if max_passes == 0:
        return updated, []

    course_by_id, room_by_id, inst_by_id, max_lab_cap = _build_indexes(updated)
    sections_by_course: dict[str, list[Section]] = {}
    sections_by_student: dict[str, list[Section]] = {}
    for sec in updated.sections:
        sections_by_course.setdefault(sec.course_id, []).append(sec)
        for sid in set(sec.student_ids):
            sections_by_student.setdefault(sid, []).append(sec)
    for sec_list in sections_by_course.values():
        sec_list.sort(key=lambda s: s.section_id)

    irregular_students = sorted((s for s in updated.students if s.is_irregular and not s.is_dropped), key=lambda s: s.student_id)
    switches: list[dict[str, Any]] = []
    for _ in range(max_passes):
        pass_switches = 0
        for student in irregular_students:
            sid = student.student_id
            for curr_sec in sorted(sections_by_student.get(sid, []), key=lambda s: (s.course_id, s.section_id)):
                student_secs = sections_by_student.get(sid, [])
                ov, od, lg, fb, gh = _student_schedule_penalty(student_secs, course_by_id, room_by_id)
                curr_room = room_by_id.get(curr_sec.room_id)
                curr_score = (ov, int(curr_room is not None and len(curr_sec.student_ids) > curr_room.capacity), od, lg, fb, gh)
                curr_inst_active = (ci := inst_by_id.get(curr_sec.instructor_id)) is not None and ci.is_active
                course = course_by_id[curr_sec.course_id]

                best_key: tuple[tuple[int, int, int, int, int, int], str] | None = None
                best_sec: Section | None = None
                for alt_sec in sections_by_course.get(curr_sec.course_id, ()):
                    if alt_sec.section_id == curr_sec.section_id or sid in alt_sec.student_ids:
                        continue
                    alt_room = room_by_id.get(alt_sec.room_id)
                    if alt_room is None or len(alt_sec.student_ids) >= _effective_room_capacity(course, alt_room, max_lab_cap):
                        continue
                    if curr_inst_active and not ((ai := inst_by_id.get(alt_sec.instructor_id)) is not None and ai.is_active):
                        continue
                    cand_secs = [alt_sec if s.section_id == curr_sec.section_id else s for s in student_secs]
                    aov, aod, alg, afb, agh = _student_schedule_penalty(cand_secs, course_by_id, room_by_id)
                    alt_score = (aov, 0, aod, alg, afb, agh)
                    if alt_score < curr_score and (best_key is None or (alt_score, alt_sec.section_id) < best_key):
                        best_key, best_sec = (alt_score, alt_sec.section_id), alt_sec

                if best_sec is not None and best_key is not None:
                    curr_sec.student_ids = sorted(x for x in curr_sec.student_ids if x != sid)
                    best_sec.student_ids = sorted(best_sec.student_ids + [sid])
                    sections_by_student[sid] = [best_sec if s.section_id == curr_sec.section_id else s for s in student_secs]
                    switches.append({
                        "student_id": sid, "course_id": curr_sec.course_id,
                        "from_section_id": curr_sec.section_id, "to_section_id": best_sec.section_id,
                        "from_slot": _format_slot_12h(curr_sec), "to_slot": _format_slot_12h(best_sec),
                        "reason": _describe_switch_reason(curr_sec.course_id, curr_score, best_key[0]),
                    })
                    pass_switches += 1
        if pass_switches == 0:
            break
    return updated, switches


def suggest_replacement_courses(
    schedule: SemesterSchedule, student_id: str, dropped_course_id: str | None = None, *, max_results: int = 3
) -> list[dict[str, Any]]:
    """Suggest ranked conflict-free, prerequisite-valid open sections for a student."""
    _check_non_negative_int("max_results", max_results)
    student = _find(schedule.students, "student_id", student_id)
    if student.is_dropped or max_results == 0:
        return []

    course_by_id, room_by_id, inst_by_id, max_lab_cap = _build_indexes(schedule)
    completed = set(student.completed_courses)
    current_sections = [s for s in schedule.sections if student_id in s.student_ids]
    enrolled_courses = {s.course_id for s in current_sections}
    dropped_course = course_by_id.get(dropped_course_id) if dropped_course_id is not None else None
    _, base_od, base_lg, base_fb, base_gh = _student_schedule_penalty(current_sections, course_by_id, room_by_id)

    ranked: list[tuple[tuple[int, int, int, int, int, int, str, str], dict[str, Any]]] = []
    for sec in schedule.sections:
        if (dropped_course_id is not None and sec.course_id == dropped_course_id) or sec.course_id in completed or sec.course_id in enrolled_courses:
            continue
        course, room, inst = course_by_id.get(sec.course_id), room_by_id.get(sec.room_id), inst_by_id.get(sec.instructor_id)
        if course is None or room is None or inst is None or not inst.is_active or any(p not in completed for p in course.prereqs):
            continue
        eff_cap = _effective_room_capacity(course, room, max_lab_cap)
        if len(sec.student_ids) >= eff_cap or any(
            ex.day == sec.day and ex.start_hour < sec.end_hour and sec.start_hour < ex.end_hour for ex in current_sections
        ):
            continue

        _, c_od, c_lg, c_fb, c_gh = _student_schedule_penalty(current_sections + [sec], course_by_id, room_by_id)
        add_od, add_lg, add_fb, add_gh = max(0, c_od - base_od), max(0, c_lg - base_lg), max(0, c_fb - base_fb), max(0, c_gh - base_gh)
        soft_issues = add_od + add_lg + add_fb
        spare = eff_cap - len(sec.student_ids)
        seat_noun = "seat" if spare == 1 else "seats"
        if soft_issues == 0:
            unit_note = f" and matches the {course.units}-unit load" if (dropped_course is not None and course.units == dropped_course.units) else ""
            reason = f"Fits cleanly with zero conflicts or comfort warnings{unit_note} ({spare} open {seat_noun} in Room {room.room_id})."
        else:
            reason = f"Conflict-free option ({spare} open {seat_noun} in Room {room.room_id}) that adds {soft_issues} minor comfort {'warning' if soft_issues == 1 else 'warnings'}."

        sort_key = (
            add_od, add_lg, add_fb, add_gh, int(dropped_course is not None and course.units != dropped_course.units),
            abs(course.year_level - student.year_level), sec.course_id, sec.section_id,
        )
        ranked.append((sort_key, {
            "section_id": sec.section_id, "course_id": sec.course_id, "course_name": course.name,
            "units": int(course.units), "day": sec.day, "start_hour": int(sec.start_hour),
            "end_hour": int(sec.end_hour), "time_slot": _format_slot_12h(sec),
            "room_id": room.room_id, "building": room.building, "floor": int(room.floor),
            "instructor_id": inst.instructor_id, "instructor_name": inst.name,
            "spare_seats": int(spare), "added_soft_issues": int(soft_issues), "reason": reason,
        }))
    return [entry for _, entry in sorted(ranked, key=lambda item: item[0])[:max_results]]


def apply_replacement_course(
    schedule: SemesterSchedule, student_id: str, replacement_section_id: str, *, remove_from_section_id: str | None = None
) -> SemesterSchedule:
    """Safely enroll a student into a replacement section on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    student = _find(updated.students, "student_id", student_id)
    if student.is_dropped:
        raise ValueError(f"Cannot enroll dropped student {student_id!r}.")
    rep_sec: Section = _find(updated.sections, "section_id", replacement_section_id, "replacement_section_id")
    if remove_from_section_id is not None:
        remove_sec: Section = _find(updated.sections, "section_id", remove_from_section_id, "remove_from_section_id")
        remove_sec.student_ids = sorted(x for x in remove_sec.student_ids if x != student_id)
    if student_id in rep_sec.student_ids:
        raise ValueError(f"Student {student_id!r} is already enrolled in section {replacement_section_id!r}.")
    course: Course = _find(updated.courses, "course_id", rep_sec.course_id)
    if course.course_id in set(student.completed_courses):
        raise ValueError(f"Student {student_id!r} has already completed {course.course_id!r}.")
    if any(student_id in ex.student_ids and ex.course_id == course.course_id for ex in updated.sections):
        raise ValueError(f"Student {student_id!r} is already enrolled in another section of {course.course_id!r}.")
    missing = [p for p in course.prereqs if p not in set(student.completed_courses)]
    if missing:
        raise ValueError(f"Student {student_id!r} is missing prerequisites {missing} for {course.course_id!r}.")
    room: Room = _find(updated.rooms, "room_id", rep_sec.room_id)
    if course.requires_lab and not room.is_lab:
        raise ValueError(f"Lab course {course.course_id!r} in section {replacement_section_id!r} is not in a lab room.")
    inst = next((i for i in updated.instructors if i.instructor_id == rep_sec.instructor_id), None)
    if inst is None or not inst.is_active:
        raise ValueError(f"Section {replacement_section_id!r} does not have an active instructor.")
    if len(set(rep_sec.student_ids)) >= room.capacity:
        raise ValueError(f"Section {replacement_section_id!r} in room {room.room_id!r} has no open seats ({len(set(rep_sec.student_ids))}/{room.capacity}).")
    for ex in updated.sections:
        if student_id in ex.student_ids and ex.day == rep_sec.day and ex.start_hour < rep_sec.end_hour and rep_sec.start_hour < ex.end_hour:
            raise ValueError(f"Section {replacement_section_id!r} overlaps in time with {ex.section_id!r} on {ex.day}.")
    rep_sec.student_ids = sorted(rep_sec.student_ids + [student_id])
    return updated

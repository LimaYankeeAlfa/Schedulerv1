from __future__ import annotations

import copy
from typing import Any

from src.admin_ux import format_time_range_12h
from src.models import (
    Course,
    MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS,
    MAX_GAP_HOURS,
    Room,
    Section,
    SemesterSchedule,
)


def _times_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _format_slot_12h(sec: Section) -> str:
    return f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}"


def _effective_room_capacity(course: Course, room: Room, max_lab_cap: int) -> int:
    if course.requires_lab and max_lab_cap > 0:
        return min(room.capacity, max_lab_cap)
    return room.capacity


def _student_schedule_penalty(
    student_sections: list[Section],
    course_by_id: dict[str, Course],
    room_by_id: dict[str, Room],
) -> tuple[int, int, int, int, int]:
    """Compute exact student-level lexicographic cost tuple.

    Returns (overlap_count, overload_days, long_gap_count, far_b2b_count, total_gap_hours).
    Lower is strictly better.
    """
    overlap_count = 0
    overload_days = 0
    long_gap_count = 0
    far_b2b_count = 0
    total_gap_hours = 0

    by_day: dict[str, list[Section]] = {}
    for sec in student_sections:
        by_day.setdefault(sec.day, []).append(sec)

    for day_secs in by_day.values():
        ordered = sorted(day_secs, key=lambda s: (s.start_hour, s.end_hour, s.section_id))

        for i in range(len(ordered)):
            sec_a = ordered[i]
            for j in range(i + 1, len(ordered)):
                sec_b = ordered[j]
                if _times_overlap(sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour):
                    overlap_count += 1

        day_units = sum(course_by_id[s.course_id].units for s in ordered)
        if day_units > MAX_DAILY_UNITS:
            overload_days += 1

        for idx in range(len(ordered) - 1):
            prev_sec = ordered[idx]
            next_sec = ordered[idx + 1]
            gap = next_sec.start_hour - prev_sec.end_hour
            if gap > 0:
                total_gap_hours += gap
            if gap >= MAX_GAP_HOURS:
                long_gap_count += 1
            elif gap == 0:
                room_a = room_by_id[prev_sec.room_id]
                room_b = room_by_id[next_sec.room_id]
                if room_a.distance_to(room_b) > MAX_BACK_TO_BACK_DIST:
                    far_b2b_count += 1

    return (
        overlap_count,
        overload_days,
        long_gap_count,
        far_b2b_count,
        total_gap_hours,
    )


def _describe_switch_reason(
    course_id: str,
    curr_score: tuple[int, int, int, int, int, int],
    alt_score: tuple[int, int, int, int, int, int],
) -> str:
    curr_ov, curr_oc, curr_od, curr_lg, curr_fb, curr_gh = curr_score
    alt_ov, _, alt_od, alt_lg, alt_fb, alt_gh = alt_score

    if alt_ov < curr_ov:
        diff = curr_ov - alt_ov
        noun = "overlap" if diff == 1 else "overlaps"
        return (
            f"Resolved {diff} schedule time {noun} by switching to an open "
            f"{course_id} section."
        )
    if curr_oc > 0:
        return (
            f"Moved out of an over-capacity {course_id} section into an open "
            "section with available seats."
        )
    if alt_od < curr_od:
        diff = curr_od - alt_od
        noun = "day" if diff == 1 else "days"
        return (
            f"Reduced daily unit overload on {diff} {noun} by switching to a "
            f"better-fitting {course_id} section."
        )
    if alt_lg < curr_lg:
        diff = curr_lg - alt_lg
        noun = "gap" if diff == 1 else "gaps"
        return (
            f"Eliminated {diff} long empty wait {noun} by switching to a "
            f"better-fitting {course_id} section."
        )
    if alt_fb < curr_fb:
        diff = curr_fb - alt_fb
        noun = "walk" if diff == 1 else "walks"
        return (
            f"Avoided {diff} far back-to-back {noun} by switching to a closer "
            f"{course_id} section."
        )
    saved = curr_gh - alt_gh
    unit = "hour" if saved == 1 else "hours"
    return f"Shortened daily wait time by {saved} {unit} by switching {course_id} sections."


def reassign_irregular_sections(
    schedule: SemesterSchedule,
    *,
    max_passes: int = 2,
) -> tuple[SemesterSchedule, list[dict[str, Any]]]:
    """Switch active irregular students to better-fitting open sections of the same course."""
    if isinstance(max_passes, bool) or not isinstance(max_passes, int) or max_passes < 0:
        raise ValueError(f"max_passes must be a non-negative integer, got {max_passes!r}.")

    updated = copy.deepcopy(schedule)
    if max_passes == 0:
        return updated, []

    course_by_id = {c.course_id: c for c in updated.courses}
    room_by_id = {r.room_id: r for r in updated.rooms}
    inst_by_id = {i.instructor_id: i for i in updated.instructors}
    max_lab_cap = max((r.capacity for r in updated.rooms if r.is_lab), default=0)

    sections_by_course: dict[str, list[Section]] = {}
    for sec in updated.sections:
        sections_by_course.setdefault(sec.course_id, []).append(sec)
    for sec_list in sections_by_course.values():
        sec_list.sort(key=lambda s: s.section_id)

    sections_by_student: dict[str, list[Section]] = {}
    for sec in updated.sections:
        for sid in set(sec.student_ids):
            sections_by_student.setdefault(sid, []).append(sec)

    irregular_students = sorted(
        (s for s in updated.students if s.is_irregular and not s.is_dropped),
        key=lambda s: s.student_id,
    )

    switches: list[dict[str, Any]] = []

    for _ in range(max_passes):
        pass_switches = 0
        for student in irregular_students:
            sid = student.student_id
            enrolled_snapshot = sorted(
                sections_by_student.get(sid, []),
                key=lambda s: (s.course_id, s.section_id),
            )

            for curr_sec in enrolled_snapshot:
                student_secs = sections_by_student.get(sid, [])
                curr_overlaps, curr_overload, curr_long_gap, curr_far_b2b, curr_gap_h = (
                    _student_schedule_penalty(student_secs, course_by_id, room_by_id)
                )
                curr_room = room_by_id.get(curr_sec.room_id)
                curr_over_cap = (
                    1
                    if (curr_room is not None and len(curr_sec.student_ids) > curr_room.capacity)
                    else 0
                )
                curr_score = (
                    curr_overlaps,
                    curr_over_cap,
                    curr_overload,
                    curr_long_gap,
                    curr_far_b2b,
                    curr_gap_h,
                )

                curr_inst = inst_by_id.get(curr_sec.instructor_id)
                curr_inst_active = bool(curr_inst is not None and curr_inst.is_active)
                course = course_by_id[curr_sec.course_id]

                best_key: tuple[tuple[int, int, int, int, int, int], str] | None = None
                best_sec: Section | None = None

                for alt_sec in sections_by_course.get(curr_sec.course_id, ()):
                    if alt_sec.section_id == curr_sec.section_id:
                        continue
                    if sid in alt_sec.student_ids:
                        continue

                    alt_room = room_by_id.get(alt_sec.room_id)
                    if alt_room is None:
                        continue
                    effective_cap = _effective_room_capacity(course, alt_room, max_lab_cap)
                    if len(alt_sec.student_ids) >= effective_cap:
                        continue

                    alt_inst = inst_by_id.get(alt_sec.instructor_id)
                    alt_inst_active = bool(alt_inst is not None and alt_inst.is_active)
                    if not (alt_inst_active or not curr_inst_active):
                        continue

                    cand_secs = [
                        alt_sec if s.section_id == curr_sec.section_id else s
                        for s in student_secs
                    ]
                    alt_ov, alt_od, alt_lg, alt_fb, alt_gh = _student_schedule_penalty(
                        cand_secs, course_by_id, room_by_id
                    )
                    alt_score = (alt_ov, 0, alt_od, alt_lg, alt_fb, alt_gh)

                    if alt_score < curr_score:
                        cand_key = (alt_score, alt_sec.section_id)
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            best_sec = alt_sec

                if best_sec is not None and best_key is not None:
                    curr_sec.student_ids = sorted(x for x in curr_sec.student_ids if x != sid)
                    best_sec.student_ids = sorted(best_sec.student_ids + [sid])
                    sections_by_student[sid] = [
                        best_sec if s.section_id == curr_sec.section_id else s
                        for s in student_secs
                    ]
                    switches.append(
                        {
                            "student_id": sid,
                            "course_id": curr_sec.course_id,
                            "from_section_id": curr_sec.section_id,
                            "to_section_id": best_sec.section_id,
                            "from_slot": _format_slot_12h(curr_sec),
                            "to_slot": _format_slot_12h(best_sec),
                            "reason": _describe_switch_reason(
                                curr_sec.course_id, curr_score, best_key[0]
                            ),
                        }
                    )
                    pass_switches += 1

        if pass_switches == 0:
            break

    return updated, switches


def suggest_replacement_courses(
    schedule: SemesterSchedule,
    student_id: str,
    dropped_course_id: str | None = None,
    *,
    max_results: int = 3,
) -> list[dict[str, Any]]:
    """Suggest ranked conflict-free, prerequisite-valid open sections for a student."""
    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 0:
        raise ValueError(f"max_results must be a non-negative integer, got {max_results!r}.")

    student_by_id = {s.student_id: s for s in schedule.students}
    student = student_by_id.get(student_id)
    if student is None:
        raise ValueError(f"Unknown student_id: {student_id!r}.")
    if student.is_dropped or max_results == 0:
        return []

    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    max_lab_cap = max((r.capacity for r in schedule.rooms if r.is_lab), default=0)

    completed = set(student.completed_courses)
    current_sections = [sec for sec in schedule.sections if student_id in sec.student_ids]
    enrolled_courses = {sec.course_id for sec in current_sections}
    dropped_course = (
        course_by_id.get(dropped_course_id) if dropped_course_id is not None else None
    )

    _, base_overload, base_long_gap, base_far_b2b, base_gap_h = _student_schedule_penalty(
        current_sections, course_by_id, room_by_id
    )

    ranked_candidates: list[tuple[tuple[int, int, int, int, int, int, str, str], dict[str, Any]]] = []

    for sec in schedule.sections:
        if dropped_course_id is not None and sec.course_id == dropped_course_id:
            continue
        if sec.course_id in completed or sec.course_id in enrolled_courses:
            continue

        course = course_by_id.get(sec.course_id)
        if course is None:
            continue
        if any(prereq not in completed for prereq in course.prereqs):
            continue

        room = room_by_id.get(sec.room_id)
        if room is None:
            continue
        effective_cap = _effective_room_capacity(course, room, max_lab_cap)
        if len(sec.student_ids) >= effective_cap:
            continue

        inst = inst_by_id.get(sec.instructor_id)
        if inst is None or not inst.is_active:
            continue

        if any(
            existing.day == sec.day
            and _times_overlap(existing.start_hour, existing.end_hour, sec.start_hour, sec.end_hour)
            for existing in current_sections
        ):
            continue

        _, cand_overload, cand_long_gap, cand_far_b2b, cand_gap_h = _student_schedule_penalty(
            current_sections + [sec], course_by_id, room_by_id
        )
        added_overload = max(0, cand_overload - base_overload)
        added_long_gap = max(0, cand_long_gap - base_long_gap)
        added_far_b2b = max(0, cand_far_b2b - base_far_b2b)
        added_gap_hours = max(0, cand_gap_h - base_gap_h)
        added_soft_issues = added_overload + added_long_gap + added_far_b2b

        units_mismatch = (
            0
            if (dropped_course is None or course.units == dropped_course.units)
            else 1
        )
        year_diff = abs(course.year_level - student.year_level)

        spare_seats = effective_cap - len(sec.student_ids)
        seat_noun = "seat" if spare_seats == 1 else "seats"
        if added_soft_issues == 0:
            unit_note = (
                f" and matches the {course.units}-unit load"
                if (dropped_course is not None and course.units == dropped_course.units)
                else ""
            )
            reason = (
                f"Fits cleanly with zero conflicts or comfort warnings{unit_note} "
                f"({spare_seats} open {seat_noun} in Room {room.room_id})."
            )
        else:
            warn_noun = "warning" if added_soft_issues == 1 else "warnings"
            reason = (
                f"Conflict-free option ({spare_seats} open {seat_noun} in Room {room.room_id}) "
                f"that adds {added_soft_issues} minor comfort {warn_noun}."
            )

        sort_key = (
            added_overload,
            added_long_gap,
            added_far_b2b,
            added_gap_hours,
            units_mismatch,
            year_diff,
            sec.course_id,
            sec.section_id,
        )
        entry = {
            "section_id": sec.section_id,
            "course_id": sec.course_id,
            "course_name": course.name,
            "units": int(course.units),
            "day": sec.day,
            "start_hour": int(sec.start_hour),
            "end_hour": int(sec.end_hour),
            "time_slot": _format_slot_12h(sec),
            "room_id": room.room_id,
            "building": room.building,
            "floor": int(room.floor),
            "instructor_id": inst.instructor_id,
            "instructor_name": inst.name,
            "spare_seats": int(spare_seats),
            "added_soft_issues": int(added_soft_issues),
            "reason": reason,
        }
        ranked_candidates.append((sort_key, entry))

    ranked_candidates.sort(key=lambda item: item[0])
    return [entry for _, entry in ranked_candidates[:max_results]]


def apply_replacement_course(
    schedule: SemesterSchedule,
    student_id: str,
    replacement_section_id: str,
    *,
    remove_from_section_id: str | None = None,
) -> SemesterSchedule:
    """Safely enroll a student into a replacement section on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)

    student = next((s for s in updated.students if s.student_id == student_id), None)
    if student is None:
        raise ValueError(f"Unknown student_id: {student_id!r}.")
    if student.is_dropped:
        raise ValueError(f"Cannot enroll dropped student {student_id!r}.")

    section_by_id = {sec.section_id: sec for sec in updated.sections}
    rep_sec = section_by_id.get(replacement_section_id)
    if rep_sec is None:
        raise ValueError(f"Unknown replacement_section_id: {replacement_section_id!r}.")

    if remove_from_section_id is not None:
        remove_sec = section_by_id.get(remove_from_section_id)
        if remove_sec is None:
            raise ValueError(f"Unknown remove_from_section_id: {remove_from_section_id!r}.")
        remove_sec.student_ids = sorted(x for x in remove_sec.student_ids if x != student_id)

    if student_id in rep_sec.student_ids:
        raise ValueError(
            f"Student {student_id!r} is already enrolled in section {replacement_section_id!r}."
        )

    course_by_id = {c.course_id: c for c in updated.courses}
    course = course_by_id.get(rep_sec.course_id)
    if course is None:
        raise ValueError(f"Unknown course_id: {rep_sec.course_id!r}.")

    completed = set(student.completed_courses)
    missing = [p for p in course.prereqs if p not in completed]
    if missing:
        raise ValueError(
            f"Student {student_id!r} is missing prerequisites {missing} for {course.course_id!r}."
        )

    room_by_id = {r.room_id: r for r in updated.rooms}
    room = room_by_id.get(rep_sec.room_id)
    if room is None:
        raise ValueError(f"Unknown room_id: {rep_sec.room_id!r}.")
    if len(rep_sec.student_ids) >= room.capacity:
        raise ValueError(
            f"Section {replacement_section_id!r} in room {room.room_id!r} has no open seats "
            f"({len(rep_sec.student_ids)}/{room.capacity})."
        )

    for existing in updated.sections:
        if student_id not in existing.student_ids:
            continue
        if existing.day == rep_sec.day and _times_overlap(
            existing.start_hour,
            existing.end_hour,
            rep_sec.start_hour,
            rep_sec.end_hour,
        ):
            raise ValueError(
                f"Section {replacement_section_id!r} overlaps in time with "
                f"{existing.section_id!r} on {existing.day}."
            )

    rep_sec.student_ids = sorted(rep_sec.student_ids + [student_id])
    return updated

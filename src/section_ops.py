from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
from typing import Any

from src.models import DAYS, HOURS, Instructor, Room, Section, SemesterSchedule

_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1


@dataclass
class WaitlistEntry:
    course_id: str
    student_id: str
    requested_order: int
    is_irregular: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "course_id": self.course_id, "student_id": self.student_id,
            "requested_order": int(self.requested_order), "is_irregular": bool(self.is_irregular), "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WaitlistEntry:
        return cls(
            str(data["course_id"]), str(data["student_id"]), int(data["requested_order"]),
            bool(data.get("is_irregular", False)), str(data.get("notes", "")),
        )


def _format_time_range(start_hour: int, end_hour: int) -> str:
    return " - ".join(f"{(int(h) % 24) % 12 or 12}:00 {'AM' if int(h) % 24 < 12 else 'PM'}" for h in (start_hour, end_hour))


def _require(items: list[Any], attr: str, value: str, label: str) -> Any:
    item = next((x for x in items if getattr(x, attr) == value), None)
    if item is None:
        raise ValueError(f"{label} was not found in this schedule.")
    return item


def _resolve_split_section_id(existing_ids: set[str], base_id: str, requested_id: str | None) -> str:
    if requested_id is not None:
        cleaned = requested_id.strip()
        if not cleaned:
            raise ValueError("New section ID must be non-empty.")
        if cleaned in existing_ids:
            raise ValueError(f"Section ID '{cleaned}' already exists in this schedule.")
        return cleaned
    for suffix in "BCDEFGHIJKLMNOPQRSTUVWXYZ":
        if (cand := f"{base_id}-{suffix}") not in existing_ids:
            return cand
    idx = 2
    while (cand := f"{base_id}-{idx}") in existing_ids:
        idx += 1
    return cand


def _student_busy_slots(
    sections: list[Section], exclude_ids: set[str] | None = None
) -> dict[str, list[tuple[str, int, int, str, str]]]:
    excluded = exclude_ids or set()
    busy: dict[str, list[tuple[str, int, int, str, str]]] = {}
    for sec in sections:
        if sec.section_id not in excluded:
            slot = (sec.day, int(sec.start_hour), int(sec.end_hour), sec.section_id, sec.course_id)
            for sid in set(sec.student_ids):
                busy.setdefault(sid, []).append(slot)
    return busy


def _resource_busy_slots(
    sections: list[Section], attr: str, exclude_ids: set[str] | None = None
) -> dict[str, list[tuple[str, int, int]]]:
    excluded = exclude_ids or set()
    busy: dict[str, list[tuple[str, int, int]]] = {}
    for sec in sections:
        key = getattr(sec, attr)
        if sec.section_id not in excluded and (attr != "instructor_id" or key):
            busy.setdefault(key, []).append((sec.day, int(sec.start_hour), int(sec.end_hour)))
    return busy


def _is_resource_free(slots: list[tuple[str, int, int]], day: str, start: int, end: int) -> bool:
    return not any(d == day and start < be and bs < end for d, bs, be in slots)


def _pick_room(
    rooms: list[Room], room_busy: dict[str, list[tuple[str, int, int]]],
    needed_seats: int, requires_lab: bool, day: str, start: int, end: int, *, capacity_first: bool = False,
) -> Room | None:
    cands = [
        r for r in rooms
        if r.capacity >= needed_seats and (not requires_lab or r.is_lab)
        and _is_resource_free(room_busy.get(r.room_id, []), day, start, end)
    ]
    return min(
        cands,
        key=lambda r: (
            (r.capacity, int(not requires_lab and r.is_lab), r.room_id) if capacity_first
            else (int(not requires_lab and r.is_lab), r.capacity, r.room_id)
        ),
    ) if cands else None


def split_section(
    schedule: SemesterSchedule, section_id: str, *, new_section_id: str | None = None
) -> tuple[SemesterSchedule, Section, dict[str, Any]]:
    """Split a section evenly into two balanced sections on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)
    sec: Section = _require(updated.sections, "section_id", section_id, f"Section '{section_id}'")
    course = _require(updated.courses, "course_id", sec.course_id, f"Course '{sec.course_id}' for section '{section_id}'")
    unique_students = list(dict.fromkeys(sec.student_ids))
    if len(unique_students) < 2:
        raise ValueError(f"Section '{section_id}' has only {len(unique_students)} student(s) and needs at least 2 students to split.")
    resolved_new_id = _resolve_split_section_id({s.section_id for s in updated.sections}, section_id, new_section_id)
    split_point = (len(unique_students) + 1) // 2
    keep_students, move_students = unique_students[:split_point], unique_students[split_point:]
    move_count = len(move_students)

    duration = int(sec.end_hour) - int(sec.start_hour)
    if duration < 1 or duration > (_MAX_END_HOUR - _MIN_START_HOUR):
        raise ValueError(f"Section '{section_id}' has an invalid duration ({duration} hours).")
    active_insts = [i for i in updated.instructors if i.is_active]
    if not active_insts:
        raise ValueError(f"Cannot split section '{section_id}': there are no active teachers available in this schedule.")
    room_kind = "lab room" if course.requires_lab else "room"
    if not any(r.capacity >= move_count and (not course.requires_lab or r.is_lab) for r in updated.rooms):
        raise ValueError(f"Cannot split section '{section_id}': no {room_kind} in this schedule has at least {move_count} seats.")

    curr_inst = next((i for i in updated.instructors if i.instructor_id == sec.instructor_id), None)
    pref_dept = (
        curr_inst.department if (curr_inst is not None and curr_inst.department)
        else "".join(ch for ch in sec.course_id if ch.isalpha()).upper()
    )
    sec_load: Counter[str] = Counter()
    hr_load: Counter[str] = Counter()
    for ex in updated.sections:
        if ex.instructor_id:
            sec_load[ex.instructor_id] += 1
            hr_load[ex.instructor_id] += max(1, int(ex.end_hour) - int(ex.start_hour))

    student_busy = _student_busy_slots(updated.sections, {sec.section_id})
    room_busy = _resource_busy_slots(updated.sections, "room_id")
    inst_busy = _resource_busy_slots(updated.sections, "instructor_id")

    orig_slot = (sec.day, int(sec.start_hour), int(sec.end_hour))
    candidate_slots = [orig_slot] if (orig_slot[0] in DAYS and _MIN_START_HOUR <= orig_slot[1] < orig_slot[2] <= _MAX_END_HOUR) else []
    candidate_slots.extend(
        (d, st, st + duration)
        for d in DAYS for st in range(_MIN_START_HOUR, _MAX_END_HOUR - duration + 1)
        if (d, st, st + duration) != orig_slot
    )

    chosen: tuple[tuple[str, int, int], Room, Instructor] | None = None
    stu_free = with_room = with_inst = 0
    for day, start, end in candidate_slots:
        if any(d == day and start < be and bs < end for sid in move_students for d, bs, be, _, _ in student_busy.get(sid, ())):
            continue
        stu_free += 1
        room = _pick_room(updated.rooms, room_busy, move_count, course.requires_lab, day, start, end)
        free_insts = [i for i in active_insts if _is_resource_free(inst_busy.get(i.instructor_id, []), day, start, end)]
        inst = min(
            free_insts,
            key=lambda i: (0 if (pref_dept and i.department == pref_dept) else 1, sec_load[i.instructor_id], hr_load[i.instructor_id], i.instructor_id),
        ) if free_insts else None
        with_room += room is not None
        with_inst += inst is not None
        if room is not None and inst is not None:
            chosen = ((day, start, end), room, inst)
            break

    if chosen is None:
        if stu_free == 0:
            reason = f"no conflict-free time slot is available for the {move_count} students being moved."
        elif with_room == 0:
            reason = f"no available {room_kind} with at least {move_count} seats is free at any time slot where the moved students are available."
        elif with_inst == 0:
            reason = "no active teacher is free at any time slot where the moved students are available."
        else:
            reason = f"no single conflict-free time slot has both an available {room_kind} ({move_count}+ seats) and a free active teacher."
        raise ValueError(f"Cannot split section '{section_id}': {reason}")

    (day, start, end), chosen_room, chosen_inst = chosen
    sec.student_ids = list(keep_students)
    created = Section(
        section_id=resolved_new_id, course_id=sec.course_id, instructor_id=chosen_inst.instructor_id,
        room_id=chosen_room.room_id, day=day, start_hour=start, end_hour=end,
        student_ids=list(move_students), is_pinned=False,
    )
    updated.sections.append(created)
    summary: dict[str, Any] = {
        "original_section_id": sec.section_id, "new_section_id": created.section_id, "course_id": sec.course_id,
        "kept_count": len(keep_students), "moved_count": move_count, "room_id": chosen_room.room_id,
        "instructor_id": chosen_inst.instructor_id, "day": day, "start_hour": start, "end_hour": end,
        "message": (
            f"Split {sec.course_id} ({sec.section_id}) into {sec.section_id} ({len(keep_students)} students) "
            f"and {created.section_id} ({move_count} students) in Room {chosen_room.room_id} "
            f"with {chosen_inst.name} on {day} {_format_time_range(start, end)}."
        ),
    }
    return updated, copy.deepcopy(created), summary


def merge_sections(
    schedule: SemesterSchedule, primary_section_id: str, secondary_section_id: str, *, allow_student_conflicts: bool = False
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Merge a secondary section into a primary section of the same course on a deep copy."""
    if primary_section_id == secondary_section_id:
        raise ValueError(f"Cannot merge section '{primary_section_id}' with itself; choose two different sections.")
    updated = copy.deepcopy(schedule)
    primary: Section = _require(updated.sections, "section_id", primary_section_id, f"Primary section '{primary_section_id}'")
    secondary: Section = _require(updated.sections, "section_id", secondary_section_id, f"Secondary section '{secondary_section_id}'")
    if primary.course_id != secondary.course_id:
        raise ValueError(
            f"Cannot merge sections from different courses: '{primary_section_id}' teaches "
            f"{primary.course_id}, while '{secondary_section_id}' teaches {secondary.course_id}."
        )
    course = _require(updated.courses, "course_id", primary.course_id, f"Course '{primary.course_id}'")
    primary_room: Room = _require(updated.rooms, "room_id", primary.room_id, f"Room '{primary.room_id}' for section '{primary_section_id}'")

    primary_unique = list(dict.fromkeys(primary.student_ids))
    secondary_unique = list(dict.fromkeys(secondary.student_ids))
    added_students = [sid for sid in secondary_unique if sid not in set(primary_unique)]
    combined_students = primary_unique + added_students

    exclude_ids = {primary.section_id, secondary.section_id}
    student_busy = _student_busy_slots(updated.sections, exclude_ids)
    warnings: list[str] = []
    conflicting_ids: list[str] = []
    for sid in added_students:
        for bday, bstart, bend, osec, ocrs in student_busy.get(sid, ()):
            if bday == primary.day and primary.start_hour < bend and bstart < primary.end_hour:
                if sid not in conflicting_ids:
                    conflicting_ids.append(sid)
                warnings.append(f"Student {sid} overlaps with {ocrs} ({osec}) on {bday} ({_format_time_range(bstart, bend)}).")

    time_label = f"{primary.day} {_format_time_range(primary.start_hour, primary.end_hour)}"
    if warnings and not allow_student_conflicts:
        raise ValueError(
            f"Cannot merge '{secondary_section_id}' into '{primary_section_id}': "
            f"{len(conflicting_ids)} student(s) have a time conflict at {time_label}. {' '.join(warnings[:3])}"
        )

    original_room_id, upgraded_room_id = primary.room_id, None
    if len(combined_students) > primary_room.capacity:
        room_busy = _resource_busy_slots(updated.sections, "room_id", exclude_ids)
        chosen_room = _pick_room(
            updated.rooms, room_busy, len(combined_students), course.requires_lab,
            primary.day, primary.start_hour, primary.end_hour, capacity_first=True,
        )
        if chosen_room is None:
            room_kind = "lab room" if course.requires_lab else "room"
            raise ValueError(
                f"Cannot merge '{secondary_section_id}' into '{primary_section_id}': combined enrollment of "
                f"{len(combined_students)} students exceeds Room {primary_room.room_id} (capacity {primary_room.capacity}), "
                f"and no larger conflict-free {room_kind} is available on {time_label}."
            )
        primary.room_id = upgraded_room_id = chosen_room.room_id

    primary.student_ids = combined_students
    updated.sections = [s for s in updated.sections if s.section_id != secondary_section_id]
    room_note = f" Upgraded room from {original_room_id} to {upgraded_room_id}." if upgraded_room_id else f" Kept Room {primary.room_id}."
    warn_note = f" Warning: {len(conflicting_ids)} student(s) have time overlap(s)." if warnings else ""
    summary: dict[str, Any] = {
        "primary_section_id": primary.section_id, "secondary_section_id": secondary.section_id,
        "course_id": primary.course_id, "primary_before_count": len(primary_unique),
        "secondary_before_count": len(secondary_unique), "added_student_count": len(added_students),
        "combined_count": len(combined_students), "original_room_id": original_room_id,
        "room_id": primary.room_id, "upgraded_room_id": upgraded_room_id, "student_overlap_warnings": warnings,
        "day": primary.day, "start_hour": primary.start_hour, "end_hour": primary.end_hour,
        "message": (
            f"Merged {secondary.section_id} into {primary.section_id} ({primary.course_id}) "
            f"for {len(combined_students)} total students.{room_note}{warn_note}"
        ),
    }
    return updated, summary


def add_to_waitlist(
    waitlist: list[WaitlistEntry], schedule: SemesterSchedule, *, course_id: str, student_id: str, notes: str = ""
) -> list[WaitlistEntry]:
    """Add a student to a course waitlist idempotently without mutating inputs."""
    _require(schedule.courses, "course_id", course_id, f"Course '{course_id}'")
    student = _require(schedule.students, "student_id", student_id, f"Student '{student_id}'")
    if student.is_dropped:
        raise ValueError(f"Cannot add student '{student_id}' to waitlist: student is marked as dropped.")
    updated = [copy.deepcopy(e) for e in waitlist]
    if any(e.course_id == course_id and e.student_id == student_id for e in updated):
        return updated
    next_order = max((e.requested_order for e in updated), default=0) + 1
    updated.append(WaitlistEntry(course_id, student_id, next_order, bool(student.is_irregular), str(notes).strip()))
    return updated


def remove_from_waitlist(waitlist: list[WaitlistEntry], *, course_id: str, student_id: str) -> list[WaitlistEntry]:
    """Remove a student from a course waitlist idempotently without mutating input."""
    return [copy.deepcopy(e) for e in waitlist if not (e.course_id == course_id and e.student_id == student_id)]


def process_waitlist_for_open_seats(
    schedule: SemesterSchedule, waitlist: list[WaitlistEntry], *, course_id: str | None = None
) -> tuple[SemesterSchedule, list[WaitlistEntry], list[dict[str, Any]]]:
    """Enroll eligible waitlisted students into open seats, prioritizing irregular students."""
    updated = copy.deepcopy(schedule)
    copied_wl = [copy.deepcopy(e) for e in waitlist]
    course_by_id = {c.course_id: c for c in updated.courses}
    room_by_id = {r.room_id: r for r in updated.rooms}
    student_by_id = {s.student_id: s for s in updated.students}

    targets = sorted(
        ((i, e) for i, e in enumerate(copied_wl) if course_id is None or e.course_id == course_id),
        key=lambda item: (not item[1].is_irregular, item[1].requested_order, item[0]),
    )
    fulfilled: set[int] = set()
    actions: list[dict[str, Any]] = []
    for idx, entry in targets:
        student, course = student_by_id.get(entry.student_id), course_by_id.get(entry.course_id)
        if (
            student is None or course is None or student.is_dropped
            or any(s.course_id == entry.course_id and entry.student_id in s.student_ids for s in updated.sections)
            or (course.prereqs and not set(course.prereqs).issubset(student.completed_courses))
        ):
            continue
        stu_secs = [s for s in updated.sections if entry.student_id in s.student_ids]
        best = min(
            (
                (-(room_by_id[s.room_id].capacity - len(s.student_ids)), s.section_id, s)
                for s in updated.sections
                if s.course_id == entry.course_id and s.room_id in room_by_id
                and room_by_id[s.room_id].capacity > len(s.student_ids)
                and not any(o.day == s.day and s.start_hour < o.end_hour and o.start_hour < s.end_hour for o in stu_secs)
            ),
            key=lambda item: (item[0], item[1]),
            default=None,
        )
        if best is None:
            continue
        sec = best[2]
        sec.student_ids.append(entry.student_id)
        fulfilled.add(idx)
        standing = "irregular " if entry.is_irregular else ""
        actions.append({
            "student_id": entry.student_id, "course_id": entry.course_id, "section_id": sec.section_id,
            "is_irregular": bool(entry.is_irregular),
            "message": (
                f"Enrolled {standing}student {entry.student_id} from waitlist into "
                f"{entry.course_id} ({sec.section_id}, {sec.day} {_format_time_range(sec.start_hour, sec.end_hour)})."
            ),
        })
    return updated, [e for i, e in enumerate(copied_wl) if i not in fulfilled], actions

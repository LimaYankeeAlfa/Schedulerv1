from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
from typing import Any

from src.models import (
    Course,
    DAYS,
    HOURS,
    Instructor,
    Room,
    Section,
    SemesterSchedule,
    Student,
)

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
            "course_id": self.course_id,
            "student_id": self.student_id,
            "requested_order": int(self.requested_order),
            "is_irregular": bool(self.is_irregular),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WaitlistEntry:
        return cls(
            course_id=str(data["course_id"]),
            student_id=str(data["student_id"]),
            requested_order=int(data["requested_order"]),
            is_irregular=bool(data.get("is_irregular", False)),
            notes=str(data.get("notes", "")),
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


def _format_time_range(start_hour: int, end_hour: int) -> str:
    return f"{_format_hour_12h(start_hour)} - {_format_hour_12h(end_hour)}"


def _preferred_department(
    sec: Section,
    instructor_by_id: dict[str, Instructor],
) -> str:
    inst = instructor_by_id.get(sec.instructor_id)
    if inst is not None and inst.department:
        return inst.department
    return "".join(ch for ch in sec.course_id if ch.isalpha()).upper()


def _resolve_split_section_id(
    existing_ids: set[str],
    base_section_id: str,
    requested_id: str | None,
) -> str:
    if requested_id is not None:
        cleaned = requested_id.strip()
        if not cleaned:
            raise ValueError("New section ID must be non-empty.")
        if cleaned in existing_ids:
            raise ValueError(
                f"Section ID '{cleaned}' already exists in this schedule."
            )
        return cleaned

    for suffix in "BCDEFGHIJKLMNOPQRSTUVWXYZ":
        candidate = f"{base_section_id}-{suffix}"
        if candidate not in existing_ids:
            return candidate

    idx = 2
    while True:
        candidate = f"{base_section_id}-{idx}"
        if candidate not in existing_ids:
            return candidate
        idx += 1


def _student_busy_slots(
    sections: list[Section],
    *,
    exclude_section_ids: set[str] | None = None,
) -> dict[str, list[tuple[str, int, int, str, str]]]:
    excluded = exclude_section_ids or set()
    busy: dict[str, list[tuple[str, int, int, str, str]]] = {}
    for sec in sections:
        if sec.section_id in excluded:
            continue
        slot = (sec.day, int(sec.start_hour), int(sec.end_hour), sec.section_id, sec.course_id)
        for sid in set(sec.student_ids):
            busy.setdefault(sid, []).append(slot)
    return busy


def _room_busy_slots(
    sections: list[Section],
    *,
    exclude_section_ids: set[str] | None = None,
) -> dict[str, list[tuple[str, int, int]]]:
    excluded = exclude_section_ids or set()
    busy: dict[str, list[tuple[str, int, int]]] = {}
    for sec in sections:
        if sec.section_id in excluded:
            continue
        busy.setdefault(sec.room_id, []).append(
            (sec.day, int(sec.start_hour), int(sec.end_hour))
        )
    return busy


def _instructor_busy_slots(
    sections: list[Section],
    *,
    exclude_section_ids: set[str] | None = None,
) -> dict[str, list[tuple[str, int, int]]]:
    excluded = exclude_section_ids or set()
    busy: dict[str, list[tuple[str, int, int]]] = {}
    for sec in sections:
        if sec.section_id in excluded or not sec.instructor_id:
            continue
        busy.setdefault(sec.instructor_id, []).append(
            (sec.day, int(sec.start_hour), int(sec.end_hour))
        )
    return busy


def _is_resource_free(
    slots: list[tuple[str, int, int]],
    day: str,
    start_hour: int,
    end_hour: int,
) -> bool:
    for busy_day, busy_start, busy_end in slots:
        if busy_day == day and _times_overlap(start_hour, end_hour, busy_start, busy_end):
            return False
    return True


def _has_student_overlap(
    student_busy: dict[str, list[tuple[str, int, int, str, str]]],
    student_ids: list[str],
    day: str,
    start_hour: int,
    end_hour: int,
) -> bool:
    for sid in student_ids:
        for busy_day, busy_start, busy_end, _, _ in student_busy.get(sid, ()):
            if busy_day == day and _times_overlap(start_hour, end_hour, busy_start, busy_end):
                return True
    return False


def _pick_room(
    rooms: list[Room],
    room_busy: dict[str, list[tuple[str, int, int]]],
    *,
    needed_seats: int,
    requires_lab: bool,
    day: str,
    start_hour: int,
    end_hour: int,
) -> Room | None:
    candidates = [
        room
        for room in rooms
        if room.capacity >= needed_seats
        and (not requires_lab or room.is_lab)
        and _is_resource_free(room_busy.get(room.room_id, []), day, start_hour, end_hour)
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda room: (
            1 if (not requires_lab and room.is_lab) else 0,
            room.capacity,
            room.room_id,
        )
    )
    return candidates[0]


def _pick_instructor(
    active_instructors: list[Instructor],
    inst_busy: dict[str, list[tuple[str, int, int]]],
    section_load: Counter[str],
    hour_load: Counter[str],
    *,
    preferred_dept: str,
    day: str,
    start_hour: int,
    end_hour: int,
) -> Instructor | None:
    candidates = [
        inst
        for inst in active_instructors
        if _is_resource_free(inst_busy.get(inst.instructor_id, []), day, start_hour, end_hour)
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda inst: (
            0 if (preferred_dept and inst.department == preferred_dept) else 1,
            section_load[inst.instructor_id],
            hour_load[inst.instructor_id],
            inst.instructor_id,
        )
    )
    return candidates[0]


def split_section(
    schedule: SemesterSchedule,
    section_id: str,
    *,
    new_section_id: str | None = None,
) -> tuple[SemesterSchedule, Section, dict[str, Any]]:
    """Split a section evenly into two balanced sections on a deep copy of the schedule."""
    updated = copy.deepcopy(schedule)

    section_by_id = {sec.section_id: sec for sec in updated.sections}
    if section_id not in section_by_id:
        raise ValueError(f"Section '{section_id}' was not found in this schedule.")
    sec = section_by_id[section_id]

    course_by_id: dict[str, Course] = {c.course_id: c for c in updated.courses}
    course = course_by_id.get(sec.course_id)
    if course is None:
        raise ValueError(
            f"Course '{sec.course_id}' for section '{section_id}' was not found in this schedule."
        )

    unique_students = list(dict.fromkeys(sec.student_ids))
    if len(unique_students) < 2:
        raise ValueError(
            f"Section '{section_id}' has only {len(unique_students)} student(s) and needs "
            "at least 2 students to split."
        )

    resolved_new_id = _resolve_split_section_id(
        set(section_by_id.keys()),
        section_id,
        new_section_id,
    )

    split_point = (len(unique_students) + 1) // 2
    keep_students = unique_students[:split_point]
    move_students = unique_students[split_point:]
    move_count = len(move_students)

    duration = int(sec.end_hour) - int(sec.start_hour)
    if duration < 1 or duration > (_MAX_END_HOUR - _MIN_START_HOUR):
        raise ValueError(
            f"Section '{section_id}' has an invalid duration ({duration} hours)."
        )

    active_instructors = [inst for inst in updated.instructors if inst.is_active]
    if not active_instructors:
        raise ValueError(
            f"Cannot split section '{section_id}': there are no active teachers available in this schedule."
        )

    suitable_rooms = [
        room
        for room in updated.rooms
        if room.capacity >= move_count and (not course.requires_lab or room.is_lab)
    ]
    room_kind = "lab room" if course.requires_lab else "room"
    if not suitable_rooms:
        raise ValueError(
            f"Cannot split section '{section_id}': no {room_kind} in this schedule has "
            f"at least {move_count} seats."
        )

    instructor_by_id = {inst.instructor_id: inst for inst in updated.instructors}
    preferred_dept = _preferred_department(sec, instructor_by_id)

    section_load: Counter[str] = Counter()
    hour_load: Counter[str] = Counter()
    for existing in updated.sections:
        if existing.instructor_id:
            section_load[existing.instructor_id] += 1
            hour_load[existing.instructor_id] += max(
                1, int(existing.end_hour) - int(existing.start_hour)
            )

    student_busy = _student_busy_slots(
        updated.sections,
        exclude_section_ids={sec.section_id},
    )
    room_busy = _room_busy_slots(updated.sections)
    inst_busy = _instructor_busy_slots(updated.sections)

    candidate_slots: list[tuple[str, int, int]] = []
    orig_slot = (sec.day, int(sec.start_hour), int(sec.end_hour))
    if (
        orig_slot[0] in DAYS
        and _MIN_START_HOUR <= orig_slot[1] < orig_slot[2] <= _MAX_END_HOUR
    ):
        candidate_slots.append(orig_slot)

    for day in DAYS:
        for start_hour in range(_MIN_START_HOUR, _MAX_END_HOUR - duration + 1):
            slot = (day, start_hour, start_hour + duration)
            if slot != orig_slot:
                candidate_slots.append(slot)

    chosen_slot: tuple[str, int, int] | None = None
    chosen_room: Room | None = None
    chosen_inst: Instructor | None = None

    student_free_slots = 0
    slots_with_room = 0
    slots_with_instructor = 0

    for day, start_hour, end_hour in candidate_slots:
        if _has_student_overlap(student_busy, move_students, day, start_hour, end_hour):
            continue
        student_free_slots += 1

        room = _pick_room(
            updated.rooms,
            room_busy,
            needed_seats=move_count,
            requires_lab=course.requires_lab,
            day=day,
            start_hour=start_hour,
            end_hour=end_hour,
        )
        inst = _pick_instructor(
            active_instructors,
            inst_busy,
            section_load,
            hour_load,
            preferred_dept=preferred_dept,
            day=day,
            start_hour=start_hour,
            end_hour=end_hour,
        )
        if room is not None:
            slots_with_room += 1
        if inst is not None:
            slots_with_instructor += 1

        if room is not None and inst is not None:
            chosen_slot = (day, start_hour, end_hour)
            chosen_room = room
            chosen_inst = inst
            break

    if chosen_slot is None or chosen_room is None or chosen_inst is None:
        if student_free_slots == 0:
            raise ValueError(
                f"Cannot split section '{section_id}': no conflict-free time slot is available "
                f"for the {move_count} students being moved."
            )
        if slots_with_room == 0:
            raise ValueError(
                f"Cannot split section '{section_id}': no available {room_kind} with at least "
                f"{move_count} seats is free at any time slot where the moved students are available."
            )
        if slots_with_instructor == 0:
            raise ValueError(
                f"Cannot split section '{section_id}': no active teacher is free at any time "
                "slot where the moved students are available."
            )
        raise ValueError(
            f"Cannot split section '{section_id}': no single conflict-free time slot has both "
            f"an available {room_kind} ({move_count}+ seats) and a free active teacher."
        )

    day, start_hour, end_hour = chosen_slot
    sec.student_ids = list(keep_students)
    created_section = Section(
        section_id=resolved_new_id,
        course_id=sec.course_id,
        instructor_id=chosen_inst.instructor_id,
        room_id=chosen_room.room_id,
        day=day,
        start_hour=start_hour,
        end_hour=end_hour,
        student_ids=list(move_students),
        is_pinned=False,
    )
    updated.sections.append(created_section)

    time_label = f"{day} {_format_time_range(start_hour, end_hour)}"
    summary: dict[str, Any] = {
        "original_section_id": sec.section_id,
        "new_section_id": created_section.section_id,
        "course_id": sec.course_id,
        "kept_count": len(keep_students),
        "moved_count": move_count,
        "room_id": chosen_room.room_id,
        "instructor_id": chosen_inst.instructor_id,
        "day": day,
        "start_hour": start_hour,
        "end_hour": end_hour,
        "message": (
            f"Split {sec.course_id} ({sec.section_id}) into {sec.section_id} "
            f"({len(keep_students)} students) and {created_section.section_id} "
            f"({move_count} students) in Room {chosen_room.room_id} with "
            f"{chosen_inst.name} on {time_label}."
        ),
    }
    return updated, copy.deepcopy(created_section), summary


def merge_sections(
    schedule: SemesterSchedule,
    primary_section_id: str,
    secondary_section_id: str,
    *,
    allow_student_conflicts: bool = False,
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Merge a secondary section into a primary section of the same course on a deep copy."""
    if primary_section_id == secondary_section_id:
        raise ValueError(
            f"Cannot merge section '{primary_section_id}' with itself; "
            "choose two different sections."
        )

    updated = copy.deepcopy(schedule)
    section_by_id = {sec.section_id: sec for sec in updated.sections}

    if primary_section_id not in section_by_id:
        raise ValueError(f"Primary section '{primary_section_id}' was not found in this schedule.")
    if secondary_section_id not in section_by_id:
        raise ValueError(
            f"Secondary section '{secondary_section_id}' was not found in this schedule."
        )

    primary = section_by_id[primary_section_id]
    secondary = section_by_id[secondary_section_id]

    if primary.course_id != secondary.course_id:
        raise ValueError(
            f"Cannot merge sections from different courses: '{primary_section_id}' "
            f"teaches {primary.course_id}, while '{secondary_section_id}' teaches "
            f"{secondary.course_id}."
        )

    course_by_id = {c.course_id: c for c in updated.courses}
    course = course_by_id.get(primary.course_id)
    if course is None:
        raise ValueError(
            f"Course '{primary.course_id}' was not found in this schedule."
        )

    room_by_id = {r.room_id: r for r in updated.rooms}
    primary_room = room_by_id.get(primary.room_id)
    if primary_room is None:
        raise ValueError(
            f"Room '{primary.room_id}' for section '{primary_section_id}' was not found in this schedule."
        )

    primary_unique = list(dict.fromkeys(primary.student_ids))
    primary_set = set(primary_unique)
    secondary_unique = list(dict.fromkeys(secondary.student_ids))
    added_students = [sid for sid in secondary_unique if sid not in primary_set]
    combined_students = primary_unique + added_students

    student_busy = _student_busy_slots(
        updated.sections,
        exclude_section_ids={primary.section_id, secondary.section_id},
    )
    student_overlap_warnings: list[str] = []
    conflicting_student_ids: list[str] = []
    for sid in added_students:
        for busy_day, busy_start, busy_end, other_sec_id, other_course_id in student_busy.get(
            sid, ()
        ):
            if busy_day == primary.day and _times_overlap(
                primary.start_hour,
                primary.end_hour,
                busy_start,
                busy_end,
            ):
                if sid not in conflicting_student_ids:
                    conflicting_student_ids.append(sid)
                student_overlap_warnings.append(
                    f"Student {sid} overlaps with {other_course_id} ({other_sec_id}) "
                    f"on {busy_day} ({_format_time_range(busy_start, busy_end)})."
                )

    if student_overlap_warnings and not allow_student_conflicts:
        time_label = f"{primary.day} {_format_time_range(primary.start_hour, primary.end_hour)}"
        preview = " ".join(student_overlap_warnings[:3])
        raise ValueError(
            f"Cannot merge '{secondary_section_id}' into '{primary_section_id}': "
            f"{len(conflicting_student_ids)} student(s) have a time conflict at {time_label}. "
            f"{preview}"
        )

    original_room_id = primary.room_id
    upgraded_room_id: str | None = None
    if len(combined_students) > primary_room.capacity:
        room_busy = _room_busy_slots(
            updated.sections,
            exclude_section_ids={primary.section_id, secondary.section_id},
        )
        candidates = [
            room
            for room in updated.rooms
            if room.capacity >= len(combined_students)
            and (not course.requires_lab or room.is_lab)
            and _is_resource_free(
                room_busy.get(room.room_id, []),
                primary.day,
                primary.start_hour,
                primary.end_hour,
            )
        ]
        if not candidates:
            room_kind = "lab room" if course.requires_lab else "room"
            time_label = (
                f"{primary.day} {_format_time_range(primary.start_hour, primary.end_hour)}"
            )
            raise ValueError(
                f"Cannot merge '{secondary_section_id}' into '{primary_section_id}': "
                f"combined enrollment of {len(combined_students)} students exceeds Room "
                f"{primary_room.room_id} (capacity {primary_room.capacity}), and no larger "
                f"conflict-free {room_kind} is available on {time_label}."
            )
        candidates.sort(
            key=lambda room: (
                room.capacity,
                1 if (not course.requires_lab and room.is_lab) else 0,
                room.room_id,
            )
        )
        chosen_room = candidates[0]
        primary.room_id = chosen_room.room_id
        upgraded_room_id = chosen_room.room_id

    primary.student_ids = combined_students
    updated.sections = [
        sec for sec in updated.sections if sec.section_id != secondary_section_id
    ]

    room_note = (
        f" Upgraded room from {original_room_id} to {upgraded_room_id}."
        if upgraded_room_id is not None
        else f" Kept Room {primary.room_id}."
    )
    warning_note = (
        f" Warning: {len(conflicting_student_ids)} student(s) have time overlap(s)."
        if student_overlap_warnings
        else ""
    )
    summary: dict[str, Any] = {
        "primary_section_id": primary.section_id,
        "secondary_section_id": secondary.section_id,
        "course_id": primary.course_id,
        "primary_before_count": len(primary_unique),
        "secondary_before_count": len(secondary_unique),
        "added_student_count": len(added_students),
        "combined_count": len(combined_students),
        "original_room_id": original_room_id,
        "room_id": primary.room_id,
        "upgraded_room_id": upgraded_room_id,
        "student_overlap_warnings": student_overlap_warnings,
        "day": primary.day,
        "start_hour": primary.start_hour,
        "end_hour": primary.end_hour,
        "message": (
            f"Merged {secondary.section_id} into {primary.section_id} ({primary.course_id}) "
            f"for {len(combined_students)} total students.{room_note}{warning_note}"
        ),
    }
    return updated, summary


def add_to_waitlist(
    waitlist: list[WaitlistEntry],
    schedule: SemesterSchedule,
    *,
    course_id: str,
    student_id: str,
    notes: str = "",
) -> list[WaitlistEntry]:
    """Add a student to a course waitlist idempotently without mutating inputs."""
    course_ids = {c.course_id for c in schedule.courses}
    if course_id not in course_ids:
        raise ValueError(f"Course '{course_id}' was not found in this schedule.")

    student_by_id: dict[str, Student] = {s.student_id: s for s in schedule.students}
    student = student_by_id.get(student_id)
    if student is None:
        raise ValueError(f"Student '{student_id}' was not found in this schedule.")
    if student.is_dropped:
        raise ValueError(
            f"Cannot add student '{student_id}' to waitlist: student is marked as dropped."
        )

    updated_waitlist = [copy.deepcopy(entry) for entry in waitlist]
    for existing in updated_waitlist:
        if existing.course_id == course_id and existing.student_id == student_id:
            return updated_waitlist

    next_order = max((entry.requested_order for entry in updated_waitlist), default=0) + 1
    updated_waitlist.append(
        WaitlistEntry(
            course_id=course_id,
            student_id=student_id,
            requested_order=next_order,
            is_irregular=bool(student.is_irregular),
            notes=str(notes).strip(),
        )
    )
    return updated_waitlist


def remove_from_waitlist(
    waitlist: list[WaitlistEntry],
    *,
    course_id: str,
    student_id: str,
) -> list[WaitlistEntry]:
    """Remove a student from a course waitlist idempotently without mutating input."""
    return [
        copy.deepcopy(entry)
        for entry in waitlist
        if not (entry.course_id == course_id and entry.student_id == student_id)
    ]


def process_waitlist_for_open_seats(
    schedule: SemesterSchedule,
    waitlist: list[WaitlistEntry],
    *,
    course_id: str | None = None,
) -> tuple[SemesterSchedule, list[WaitlistEntry], list[dict[str, Any]]]:
    """Enroll eligible waitlisted students into open seats, prioritizing irregular students."""
    updated = copy.deepcopy(schedule)
    copied_waitlist = [copy.deepcopy(entry) for entry in waitlist]

    course_by_id = {c.course_id: c for c in updated.courses}
    room_by_id = {r.room_id: r for r in updated.rooms}
    student_by_id = {s.student_id: s for s in updated.students}

    indexed_targets = [
        (idx, entry)
        for idx, entry in enumerate(copied_waitlist)
        if course_id is None or entry.course_id == course_id
    ]
    indexed_targets.sort(
        key=lambda item: (
            not item[1].is_irregular,
            item[1].requested_order,
            item[0],
        )
    )

    fulfilled_indices: set[int] = set()
    enrolled_actions: list[dict[str, Any]] = []

    for idx, entry in indexed_targets:
        student = student_by_id.get(entry.student_id)
        course = course_by_id.get(entry.course_id)
        if student is None or course is None or student.is_dropped:
            continue

        already_enrolled = any(
            sec.course_id == entry.course_id and entry.student_id in sec.student_ids
            for sec in updated.sections
        )
        if already_enrolled:
            continue

        if course.prereqs:
            completed = set(student.completed_courses)
            if any(prereq not in completed for prereq in course.prereqs):
                continue

        student_sections = [
            sec for sec in updated.sections if entry.student_id in sec.student_ids
        ]

        eligible_sections: list[tuple[int, str, Section]] = []
        for sec in updated.sections:
            if sec.course_id != entry.course_id:
                continue
            room = room_by_id.get(sec.room_id)
            if room is None:
                continue
            open_seats = room.capacity - len(sec.student_ids)
            if open_seats <= 0:
                continue
            overlaps = any(
                other.day == sec.day
                and _times_overlap(
                    sec.start_hour,
                    sec.end_hour,
                    other.start_hour,
                    other.end_hour,
                )
                for other in student_sections
            )
            if overlaps:
                continue
            eligible_sections.append((-open_seats, sec.section_id, sec))

        if not eligible_sections:
            continue

        eligible_sections.sort(key=lambda item: (item[0], item[1]))
        chosen_sec = eligible_sections[0][2]
        chosen_sec.student_ids.append(entry.student_id)
        fulfilled_indices.add(idx)

        standing = "irregular " if entry.is_irregular else ""
        time_label = (
            f"{chosen_sec.day} {_format_time_range(chosen_sec.start_hour, chosen_sec.end_hour)}"
        )
        enrolled_actions.append(
            {
                "student_id": entry.student_id,
                "course_id": entry.course_id,
                "section_id": chosen_sec.section_id,
                "is_irregular": bool(entry.is_irregular),
                "message": (
                    f"Enrolled {standing}student {entry.student_id} from waitlist into "
                    f"{entry.course_id} ({chosen_sec.section_id}, {time_label})."
                ),
            }
        )

    remaining_waitlist = [
        entry for idx, entry in enumerate(copied_waitlist) if idx not in fulfilled_indices
    ]
    return updated, remaining_waitlist, enrolled_actions

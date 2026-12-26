from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
from typing import Iterator

import numpy as np

from src.models import (
    Course, DAYS, DatasetBundle, GroundTruthError, HARD_ERROR_TYPES, HOURS,
    Instructor, MAX_BACK_TO_BACK_DIST, MAX_DAILY_UNITS, MAX_GAP_HOURS, Room,
    SOFT_ERROR_TYPES, Section, SemesterSchedule, Student,
)

TRENDING_COURSES: tuple[str, ...] = ("CS101", "CS201", "CS303", "CS401")

_COURSE_SPECS: tuple[tuple[str, str, int, bool, tuple[str, ...], int], ...] = (
    ("CS101", "Intro to Programming", 3, True, (), 1),
    ("CS102", "Discrete Structures", 3, False, (), 1),
    ("MATH101", "Calculus I", 3, False, (), 1),
    ("ENG101", "Technical Writing", 3, False, (), 1),
    ("PHYS101", "Physics I", 3, True, (), 1),
    ("CS201", "Data Structures", 3, True, ("CS101",), 2),
    ("CS202", "Computer Organization", 3, False, ("CS102",), 2),
    ("MATH201", "Linear Algebra", 3, False, ("MATH101",), 2),
    ("STAT201", "Probability and Statistics", 3, False, ("MATH101",), 2),
    ("CS203", "Digital Logic Lab", 3, True, ("CS101", "CS102"), 2),
    ("CS301", "Algorithms", 3, False, ("CS201",), 3),
    ("CS302", "Operating Systems", 3, True, ("CS201", "CS202"), 3),
    ("CS303", "Database Systems", 3, False, ("CS201",), 3),
    ("CS304", "Software Engineering", 3, False, ("CS201", "ENG101"), 3),
    ("CS401", "Machine Learning", 3, True, ("MATH201", "STAT201", "CS301"), 4),
    ("CS402", "Distributed Systems", 3, False, ("CS302", "CS303"), 4),
    ("CS403", "Compiler Design", 3, False, ("CS301", "CS202"), 4),
    ("CS404", "Capstone Project", 3, False, ("CS304",), 4),
)

# Multi-floor campus layout: intra-building distance < 100, inter-building > 250.
_BASE_ROOM_SPECS: tuple[tuple[str, str, float, float, int, bool, int], ...] = (
    ("A101", "Bldg-A", 10.0, 10.0, 45, False, 1),
    ("A102", "Bldg-A", 25.0, 10.0, 45, False, 1),
    ("A103", "Bldg-A", 40.0, 10.0, 50, False, 1),
    ("A104", "Bldg-A", 10.0, 10.0, 50, False, 2),
    ("A105", "Bldg-A", 25.0, 10.0, 40, False, 2),
    ("A-LAB1", "Bldg-A", 10.0, 25.0, 40, True, 1),
    ("A-LAB2", "Bldg-A", 10.0, 25.0, 40, True, 2),
    ("B201", "Bldg-B", 350.0, 350.0, 45, False, 1),
    ("B202", "Bldg-B", 365.0, 350.0, 50, False, 1),
    ("B203", "Bldg-B", 350.0, 350.0, 45, False, 2),
    ("B-LAB1", "Bldg-B", 350.0, 365.0, 40, True, 1),
    ("B-LAB2", "Bldg-B", 365.0, 350.0, 40, True, 2),
    ("C301", "Bldg-C", 350.0, 10.0, 45, False, 1),
    ("C302", "Bldg-C", 350.0, 10.0, 50, False, 2),
    ("C-LAB1", "Bldg-C", 365.0, 10.0, 40, True, 1),
    ("D401", "Bldg-D", 10.0, 350.0, 45, False, 1),
    ("D-LAB1", "Bldg-D", 10.0, 350.0, 40, True, 2),
    ("A-SM1", "Bldg-A", 25.0, 25.0, 12, False, 1),
    ("B-SM1", "Bldg-B", 350.0, 365.0, 4, False, 2),
    ("A-SMLAB1", "Bldg-A", 25.0, 25.0, 4, True, 2),
)

_EXTRA_ROOM_TEMPLATES: tuple[tuple[str, str, float, float, int, bool], ...] = (
    ("A{a}1", "Bldg-A", 10.0, 10.0, 50, False),
    ("A{a}2", "Bldg-A", 25.0, 10.0, 50, False),
    ("B{b}1", "Bldg-B", 350.0, 350.0, 50, False),
    ("A-LAB{l}", "Bldg-A", 10.0, 25.0, 45, True),
    ("B-LAB{l}", "Bldg-B", 365.0, 350.0, 45, True),
)


def _times_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _slot_free(intervals: list[tuple[str, int, int]], day: str, start: int, end: int) -> bool:
    return all(d != day or not _times_overlap(start, end, s, e) for d, s, e in intervals)


def _course_dept(course_id: str) -> str:
    if course_id.startswith("CS"):
        return "CS"
    if course_id.startswith(("MATH", "STAT")):
        return "MATH"
    return "ENG" if course_id.startswith("ENG") else "PHYS"


def _build_courses() -> list[Course]:
    return [Course(cid, name, units, lab, list(prereqs), yr) for cid, name, units, lab, prereqs, yr in _COURSE_SPECS]


def _build_rooms(num_students: int) -> list[Room]:
    rooms = [Room(rid, bldg, x, y, cap, lab, floor=flr) for rid, bldg, x, y, cap, lab, flr in _BASE_ROOM_SPECS]
    for batch in range(1, max(0, (num_students - 250) // 250) + 1):
        rooms.extend(
            Room(tpl.format(a=110 + batch, b=210 + batch, l=2 + batch), bldg, x, y, cap, lab, floor=2 + batch)
            for tpl, bldg, x, y, cap, lab in _EXTRA_ROOM_TEMPLATES
        )
    return rooms


def _build_instructors(num_students: int) -> list[Instructor]:
    depts = ("CS", "MATH", "ENG", "PHYS")
    firsts = ("Elena", "Marcus", "Priya", "David", "Sofia", "Kenji", "Nadia", "Lucas", "Amara", "Owen", "Hana", "Mateo")
    lasts = ("Vargas", "Chen", "Patel", "Okafor", "Lindqvist", "Tanaka", "Morales", "Kowalski", "Santos", "Alvarez", "Kim", "Bauer")
    return [
        Instructor(
            f"INST{i:03d}",
            f"Prof. {firsts[(i - 1) % len(firsts)]} {lasts[((i - 1) // len(firsts) + i) % len(lasts)]}",
            depts[(i - 1) % len(depts)],
        )
        for i in range(1, max(22, math.ceil(num_students / 10)) + 1)
    ]


def _build_students(num_students: int, irregular_ratio: float, courses: list[Course], rng: random.Random) -> list[Student]:
    by_year = {y: [c.course_id for c in courses if c.year_level == y] for y in range(1, 5)}
    num_irreg = max(4, min(num_students - 4, int(round(num_students * irregular_ratio))))
    irreg_idx = set(rng.sample(range(num_students), num_irreg))
    block_counts = {y: 0 for y in range(1, 5)}
    students: list[Student] = []
    for idx in range(num_students):
        year = (idx % 4) + 1
        is_irreg = idx in irreg_idx
        completed = [cid for prev in range(1, year) for cid in by_year[prev]]
        block_id = None if is_irreg else f"Y{year}-B{(block_counts[year] // 25) + 1}"
        if not is_irreg:
            block_counts[year] += 1
        students.append(Student(f"STU{idx + 1:04d}", is_irreg, year, completed, block_id))
    return students


def _select_student_enrollments(
    students: list[Student], courses: list[Course], sem_idx: int, rng: random.Random,
) -> dict[str, list[str]]:
    course_by_id = {c.course_id: c for c in courses}
    by_year = {y: [c for c in courses if c.year_level == y] for y in range(1, 5)}
    enrollments: dict[str, list[str]] = {c.course_id: [] for c in courses}

    for student in students:
        done = set(student.completed_courses)
        eligible = [c for c in courses if c.course_id not in done and all(p in done for p in c.prereqs)]
        chosen: list[str] = []
        if not student.is_irregular:
            chosen = [c.course_id for c in by_year[student.year_level] if c in eligible][:4]
            drift_prob = 0.04 + 0.06 * sem_idx
            for tid in TRENDING_COURSES:
                if tid not in chosen and tid not in done and all(p in done for p in course_by_id[tid].prereqs) and rng.random() < drift_prob:
                    chosen.append(tid)
                    break
        else:
            target = rng.choice([3, 4, 4, 5])
            trending = [c.course_id for c in eligible if c.course_id in TRENDING_COURSES]
            others = [c.course_id for c in eligible if c.course_id not in TRENDING_COURSES]
            rng.shuffle(trending)
            rng.shuffle(others)
            trending_prob = min(0.95, 0.35 + 0.12 * sem_idx)
            for cid in trending:
                if len(chosen) < target and rng.random() < trending_prob:
                    chosen.append(cid)
            chosen.extend(cid for cid in others + [c for c in trending if c not in chosen] if len(chosen) < target)
            chosen = chosen[:target]
        for cid in chosen:
            enrollments[cid].append(student.student_id)
    return enrollments


def _split_into_section_rosters(
    student_ids: list[str], student_by_id: dict[str, Student], max_size: int = 32,
) -> list[list[str]]:
    if not student_ids:
        return []
    by_block: dict[str, list[str]] = {}
    irregulars: list[str] = []
    for sid in sorted(student_ids):
        blk = student_by_id[sid].block_id
        (irregulars if blk is None else by_block.setdefault(blk, [])).append(sid)

    rosters = [by_block[b][i : i + max_size] for b in sorted(by_block) for i in range(0, len(by_block[b]), max_size)]
    for sid in irregulars:
        target = next((r for r in rosters if len(r) < max_size), None)
        target.append(sid) if target is not None else rosters.append([sid])
    return [sorted(r) for r in rosters]


def _generate_clean_semester(
    semester_id: int, sem_idx: int, courses: list[Course], rooms: list[Room],
    instructors: list[Instructor], students: list[Student],
    rng: random.Random, np_rng: np.random.Generator,
) -> SemesterSchedule:
    student_by_id = {s.student_id: s for s in students}
    enrollments = _select_student_enrollments(students, courses, sem_idx, rng)
    room_busy: dict[str, list[tuple[str, int, int]]] = {r.room_id: [] for r in rooms}
    inst_busy: dict[str, list[tuple[str, int, int]]] = {i.instructor_id: [] for i in instructors}
    student_sched: dict[str, dict[str, list[tuple[int, int, int]]]] = {s.student_id: {d: [] for d in DAYS} for s in students}

    candidate_rooms = sorted((r for r in rooms if r.capacity >= 35), key=lambda r: r.building not in {"Bldg-A", "Bldg-B"})
    pending = sorted(
        ((c, r) for c in courses for r in _split_into_section_rosters(enrollments[c.course_id], student_by_id)),
        key=lambda item: (-len(item[1]), item[0].course_id),
    )

    sections: list[Section] = []
    for sec_num, (course, roster) in enumerate(pending, start=1):
        duration = 2 if course.requires_lab else 1
        valid_rooms = [r for r in candidate_rooms if r.capacity >= len(roster) and r.is_lab == course.requires_lab]
        dept = _course_dept(course.course_id)
        ordered_insts = sorted(instructors, key=lambda i: i.department != dept)
        day_hour_pairs = [(d, h) for d in DAYS for h in HOURS if h + duration <= 18]
        rng.shuffle(day_hour_pairs)

        best: tuple[int, str, int, int, str, str] | None = None
        for day, start_h in day_hour_pairs:
            end_h = start_h + duration
            soft_penalty = 0
            conflict = False
            for sid in roster:
                day_classes = student_sched[sid][day]
                if any(_times_overlap(start_h, end_h, s, e) for s, e, _ in day_classes):
                    conflict = True
                    break
                if course.units + sum(u for _, _, u in day_classes) > MAX_DAILY_UNITS:
                    soft_penalty += 10
                if day_classes:
                    ivs = sorted([(s, e) for s, e, _ in day_classes] + [(start_h, end_h)])
                    soft_penalty += 2 * sum(b[0] - a[1] >= MAX_GAP_HOURS for a, b in zip(ivs, ivs[1:]))
            if conflict:
                continue

            room_id = next((r.room_id for r in valid_rooms if _slot_free(room_busy[r.room_id], day, start_h, end_h)), None)
            inst_id = None if room_id is None else next((i.instructor_id for i in ordered_insts if _slot_free(inst_busy[i.instructor_id], day, start_h, end_h)), None)
            if room_id is not None and inst_id is not None and (best is None or soft_penalty < best[0]):
                best = (soft_penalty, day, start_h, end_h, room_id, inst_id)
                if soft_penalty == 0:
                    break

        if best is None:
            raise RuntimeError(f"Failed to place clean section for {course.course_id} in semester {semester_id}")
        _, day, start_h, end_h, room_id, inst_id = best
        sections.append(Section(f"S{semester_id}-{course.course_id}-{sec_num:03d}", course.course_id, inst_id, room_id, day, start_h, end_h, list(roster)))
        room_busy[room_id].append((day, start_h, end_h))
        inst_busy[inst_id].append((day, start_h, end_h))
        for sid in roster:
            student_sched[sid][day].append((start_h, end_h, course.units))

    schedule = SemesterSchedule(semester_id, list(courses), list(rooms), list(instructors), list(students), sections, {})
    schedule.student_outcomes = _compute_student_outcomes(schedule, np_rng)
    return schedule


def _compute_student_outcomes(schedule: SemesterSchedule, np_rng: np.random.Generator) -> dict[str, int]:
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    secs_by_student: dict[str, list[Section]] = {s.student_id: [] for s in schedule.students}
    for sec in schedule.sections:
        for sid in sec.student_ids:
            if sid in secs_by_student:
                secs_by_student[sid].append(sec)

    outcomes: dict[str, int] = {}
    for student in schedule.students:
        enrolled = secs_by_student[student.student_id]
        done = set(student.completed_courses)
        total_units = sum(course_by_id[s.course_id].units for s in enrolled)
        has_prereq = any(any(p not in done for p in course_by_id[s.course_id].prereqs) for s in enrolled)
        by_day: dict[str, list[Section]] = {}
        for sec in enrolled:
            by_day.setdefault(sec.day, []).append(sec)

        has_overlap = has_excess = has_gap = has_b2b = False
        for day_secs in by_day.values():
            has_excess |= sum(course_by_id[s.course_id].units for s in day_secs) > MAX_DAILY_UNITS
            ordered = sorted(day_secs, key=lambda s: (s.start_hour, s.end_hour))
            for a, b in zip(ordered, ordered[1:]):
                has_overlap |= _times_overlap(a.start_hour, a.end_hour, b.start_hour, b.end_hour)
                gap = b.start_hour - a.end_hour
                has_gap |= gap >= MAX_GAP_HOURS
                has_b2b |= gap == 0 and room_by_id[a.room_id].distance_to(room_by_id[b.room_id]) > MAX_BACK_TO_BACK_DIST

        logit = (
            -2.5 + 1.4 * student.is_irregular + 0.25 * max(0, total_units - 12)
            + 1.1 * has_excess + 0.7 * has_gap + 0.6 * has_b2b + 1.6 * (has_overlap or has_prereq)
        )
        outcomes[student.student_id] = int(float(np_rng.random()) < 1.0 / (1.0 + math.exp(-logit)))
    return outcomes


def _inject_errors_into_semester(
    schedule: SemesterSchedule, error_counter: list[int], full_suite: bool,
) -> list[GroundTruthError]:
    """Inject known hard and soft errors into a copied semester without collateral hard errors."""
    errors: list[GroundTruthError] = []
    sem_id = schedule.semester_id
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    student_by_id = {s.student_id: s for s in schedule.students}
    locked_sections: set[str] = set()
    locked_students: set[str] = set()

    def record(
        sev: str, cat: str, ent: str, sids: list[str], details: str,
        *, lock_secs: tuple[str, ...] = (), lock_sid: str | None = None,
    ) -> None:
        eid = f"ERR-{sem_id}-{error_counter[0]:04d}"
        error_counter[0] += 1
        locked_sections.update(lock_secs)
        if lock_sid is not None:
            locked_students.add(lock_sid)
        errors.append(GroundTruthError(eid, sev, cat, sem_id, ent, sorted(sids), details))

    def sec_ovl(sec: Section, day: str, s: int, e: int) -> bool:
        return sec.day == day and _times_overlap(s, e, sec.start_hour, sec.end_hour)

    def student_secs(sid: str) -> list[Section]:
        return [s for s in schedule.sections if sid in s.student_ids]

    def has_prereqs(student: Student, cid: str) -> bool:
        return set(course_by_id[cid].prereqs).issubset(student.completed_courses)

    def has_cap(sec: Section, extra: int = 1) -> bool:
        return len(sec.student_ids) + extra <= room_by_id[sec.room_id].capacity

    def enroll(sec: Section, sid: str) -> None:
        sec.student_ids.append(sid)
        sec.student_ids.sort()

    def relocate(sec: Section, day: str, s: int, e: int, room_id: str) -> None:
        sec.day, sec.start_hour, sec.end_hour, sec.room_id = day, s, e, room_id

    def slot_clear(
        day: str, s: int, e: int, ignore: tuple[str, ...] = (),
        *, room: str | None = None, inst: str | None = None, sids: list[str] | None = None,
    ) -> bool:
        sid_set = set(sids) if sids is not None else None
        for x in schedule.sections:
            if x.section_id in ignore or not sec_ovl(x, day, s, e):
                continue
            if (room is not None and x.room_id == room) or (inst is not None and x.instructor_id == inst):
                return False
            if sid_set is not None and sid_set.intersection(x.student_ids):
                return False
        return True

    def find_room(
        course: Course, min_cap: int, day: str, s: int, e: int, ignore: tuple[str, ...] = (),
        pool: list[Room] | None = None, far_from: Room | None = None,
    ) -> Room | None:
        return next(
            (
                r for r in (pool if pool is not None else schedule.rooms)
                if r.capacity >= min_cap and r.is_lab == course.requires_lab
                and (far_from is None or far_from.distance_to(r) > MAX_BACK_TO_BACK_DIST)
                and slot_clear(day, s, e, ignore, room=r.room_id)
            ),
            None,
        )

    def try_reloc_room(
        sec: Section, day: str, s: int, e: int, *, extra_cap: int = 0, extra_sids: tuple[str, ...] = (),
        check_inst: bool = True, pool: list[Room] | None = None, far_from: Room | None = None,
    ) -> Room | None:
        if not slot_clear(day, s, e, (sec.section_id,), inst=sec.instructor_id if check_inst else None, sids=list(sec.student_ids) + list(extra_sids)):
            return None
        return find_room(course_by_id[sec.course_id], len(sec.student_ids) + extra_cap, day, s, e, (sec.section_id,), pool, far_from)

    def iter_pairs(reloc: bool) -> Iterator[tuple[Section, Section, str, int, int]]:
        for i, a in enumerate(schedule.sections):
            if a.section_id in locked_sections:
                continue
            for b in (schedule.sections if reloc else schedule.sections[i + 1 :]):
                if a.section_id in locked_sections:
                    break
                if b.section_id == a.section_id or b.section_id in locked_sections:
                    continue
                if not reloc and sec_ovl(b, a.day, a.start_hour, a.end_hour):
                    yield a, b, b.day, b.start_hour, b.end_hour
                elif reloc and (end_h := a.start_hour + (b.end_hour - b.start_hour)) <= 18:
                    yield a, b, a.day, a.start_hour, end_h

    # 1. student_time_overlap
    injected = 0
    for reloc in (False, True):
        if reloc and injected > 0:
            break
        for a, b, day, s_h, e_h in iter_pairs(reloc):
            if injected >= (1 if reloc else (2 if full_suite else 1)):
                break
            if a.course_id == b.course_id:
                continue
            free_room = try_reloc_room(b, day, s_h, e_h, extra_cap=1) if reloc else None
            if (reloc and free_room is None) or (not reloc and not has_cap(b, 1)):
                continue
            for sid in a.student_ids:
                if sid in locked_students or sid in b.student_ids or not has_prereqs(student_by_id[sid], b.course_id):
                    continue
                ovls = [s for s in student_secs(sid) if sec_ovl(s, day, s_h, e_h)]
                if len(ovls) == 1 and ovls[0].section_id == a.section_id:
                    if free_room is not None:
                        relocate(b, day, s_h, e_h, free_room.room_id)
                    enroll(b, sid)
                    record("hard", "student_time_overlap", sid, [a.section_id, b.section_id], f"Student {sid} overlaps between {a.section_id} and {b.section_id} on {day}.", lock_secs=(a.section_id, b.section_id), lock_sid=sid)
                    injected += 1
                    break

    # 2-5. instructor_time_overlap, room_time_overlap, room_under_capacity, lab_in_non_lab_room (full_suite)
    if full_suite:
        for mode in ("instructor", "room"):
            injected = 0
            for reloc in (False, True):
                if reloc and injected > 0:
                    break
                for a, b, day, s_h, e_h in iter_pairs(reloc):
                    if injected >= (1 if reloc else 2):
                        break
                    if mode == "instructor":
                        if (not reloc and a.instructor_id == b.instructor_id) or not slot_clear(day, s_h, e_h, (a.section_id, b.section_id), inst=a.instructor_id):
                            continue
                        if reloc:
                            if (free_room := try_reloc_room(b, day, s_h, e_h, check_inst=False)) is None:
                                continue
                            relocate(b, day, s_h, e_h, free_room.room_id)
                        b.instructor_id = a.instructor_id
                        ent, cat = a.instructor_id, "instructor_time_overlap"
                        msg = f"Instructor {ent} double-booked for {a.section_id} and {b.section_id} on {day}."
                    else:
                        room_a = room_by_id[a.room_id]
                        if (not reloc and a.room_id == b.room_id) or room_a.capacity < len(b.student_ids) or (course_by_id[b.course_id].requires_lab and not room_a.is_lab):
                            continue
                        if not slot_clear(day, s_h, e_h, (a.section_id, b.section_id), room=room_a.room_id):
                            continue
                        if reloc and not slot_clear(day, s_h, e_h, (b.section_id,), inst=b.instructor_id, sids=b.student_ids):
                            continue
                        relocate(b, day, s_h, e_h, room_a.room_id) if reloc else setattr(b, "room_id", room_a.room_id)
                        ent, cat = room_a.room_id, "room_time_overlap"
                        msg = f"Room {ent} double-booked for {a.section_id} and {b.section_id} on {day}."
                    record("hard", cat, ent, [a.section_id, b.section_id], msg, lock_secs=(a.section_id, b.section_id))
                    injected += 1

        injected = 0
        small_rooms = sorted(schedule.rooms, key=lambda r: r.capacity)
        for sec in sorted(schedule.sections, key=lambda s: -len(s.student_ids)):
            if injected >= 2:
                break
            if sec.section_id in locked_sections:
                continue
            room = next((r for r in small_rooms if r.capacity < len(sec.student_ids) and (not course_by_id[sec.course_id].requires_lab or r.is_lab) and slot_clear(sec.day, sec.start_hour, sec.end_hour, (sec.section_id,), room=r.room_id)), None)
            if room is not None:
                sec.room_id = room.room_id
                record("hard", "room_under_capacity", room.room_id, [sec.section_id], f"Section {sec.section_id} has {len(sec.student_ids)} students in room {room.room_id} (capacity {room.capacity}).", lock_secs=(sec.section_id,))
                injected += 1

        injected = 0
        non_lab = [r for r in schedule.rooms if not r.is_lab and r.capacity >= 35]
        for sec in schedule.sections:
            if injected >= 2:
                break
            if sec.section_id in locked_sections or not course_by_id[sec.course_id].requires_lab:
                continue
            room = next((r for r in non_lab if r.capacity >= len(sec.student_ids) and slot_clear(sec.day, sec.start_hour, sec.end_hour, (sec.section_id,), room=r.room_id)), None)
            if room is not None:
                sec.room_id = room.room_id
                record("hard", "lab_in_non_lab_room", sec.section_id, [sec.section_id], f"Lab course {sec.course_id} section {sec.section_id} placed in non-lab room {room.room_id}.", lock_secs=(sec.section_id,))
                injected += 1

    # 6. missing_prerequisite
    injected = 0
    for sec in schedule.sections:
        if injected >= (2 if full_suite else 1):
            break
        course = course_by_id[sec.course_id]
        if sec.section_id in locked_sections or not course.prereqs or not has_cap(sec, 1):
            continue
        for student in schedule.students:
            sid = student.student_id
            if sid in locked_students or sid in sec.student_ids or has_prereqs(student, sec.course_id):
                continue
            if any(sec_ovl(s, sec.day, sec.start_hour, sec.end_hour) for s in student_secs(sid)):
                continue
            enroll(sec, sid)
            missing = [p for p in course.prereqs if p not in set(student.completed_courses)]
            record("hard", "missing_prerequisite", sid, [sec.section_id], f"Student {sid} enrolled in {sec.section_id} ({course.course_id}) missing prereqs {missing}.", lock_secs=(sec.section_id,), lock_sid=sid)
            injected += 1
            break

    # 7. far_apart_back_to_back (soft: distance > MAX_BACK_TO_BACK_DIST)
    if full_suite:
        injected = 0
        far_rooms = [r for r in schedule.rooms if r.building in {"Bldg-C", "Bldg-D"} and r.capacity >= 35]
        for reloc in (False, True):
            if reloc and injected > 0:
                break
            for student in schedule.students:
                if injected >= (1 if reloc else 2):
                    break
                sid = student.student_id
                if sid in locked_students:
                    continue
                s_secs = student_secs(sid)
                for a, b in ((a, b) for a in s_secs if not reloc or a.end_hour <= 16 for b in schedule.sections):
                    if b.section_id in locked_sections or b.section_id == a.section_id or sid in b.student_ids or b.course_id == a.course_id or not has_prereqs(student, b.course_id):
                        continue
                    room_a = room_by_id[a.room_id]
                    if not reloc:
                        if b.day != a.day or b.start_hour != a.end_hour or not has_cap(b, 1) or any(sec_ovl(s, b.day, b.start_hour, b.end_hour) for s in s_secs):
                            continue
                        day, s_h, e_h = b.day, b.start_hour, b.end_hour
                        chosen_far = find_room(course_by_id[b.course_id], len(b.student_ids) + 1, day, s_h, e_h, (b.section_id,), far_rooms, far_from=room_a)
                    else:
                        day, s_h, e_h = a.day, a.end_hour, a.end_hour + (b.end_hour - b.start_hour)
                        chosen_far = None if e_h > 18 else try_reloc_room(b, day, s_h, e_h, extra_cap=1, extra_sids=(sid,), pool=far_rooms, far_from=room_a)
                    if chosen_far is None:
                        continue
                    relocate(b, day, s_h, e_h, chosen_far.room_id) if reloc else setattr(b, "room_id", chosen_far.room_id)
                    enroll(b, sid)
                    dist = room_a.distance_to(chosen_far)
                    record("soft", "far_apart_back_to_back", sid, [a.section_id, b.section_id], f"Student {sid} has back-to-back classes {a.section_id} ({room_a.room_id}) and {b.section_id} ({chosen_far.room_id}) on {day} (distance {dist:.1f} > {MAX_BACK_TO_BACK_DIST}).", lock_secs=(b.section_id,), lock_sid=sid)
                    injected += 1
                    break

    # 8. excessive_daily_units (soft: total units > MAX_DAILY_UNITS on a single day)
    injected = 0
    seniors = sorted(schedule.students, key=lambda s: (-s.year_level, s.student_id))
    for reloc in (False, True):
        if reloc and injected > 0:
            break
        for student in seniors:
            if injected >= (1 if reloc else (2 if full_suite else 1)):
                break
            sid = student.student_id
            if sid in locked_students:
                continue
            s_secs = student_secs(sid)
            for day in ([DAYS[0]] if reloc else list(DAYS)):
                existing = [s for s in s_secs if s.day == day]
                units = sum(course_by_id[s.course_id].units for s in existing)
                if not reloc and units > MAX_DAILY_UNITS:
                    continue
                occupied = [(s.start_hour, s.end_hour) for s in existing]
                taken = {s.course_id for s in s_secs}
                planned: list[tuple[Section, int, int, str, bool]] = []
                cands = schedule.sections if reloc else sorted(schedule.sections, key=lambda s: (s.section_id in locked_sections, s.start_hour))
                for cand in cands:
                    if sid in cand.student_ids or cand.course_id in taken or not has_prereqs(student, cand.course_id):
                        continue
                    choice: tuple[int, int, str, bool] | None = None
                    if cand.day == day and has_cap(cand, 1) and not any(_times_overlap(cand.start_hour, cand.end_hour, os_, oe) for os_, oe in occupied):
                        choice = (cand.start_hour, cand.end_hour, cand.room_id, False)
                    elif reloc and cand.section_id not in locked_sections:
                        dur = cand.end_hour - cand.start_hour
                        for start_h in HOURS:
                            end_h = start_h + dur
                            if end_h <= 18 and not any(_times_overlap(start_h, end_h, os_, oe) for os_, oe in occupied):
                                if (free_room := try_reloc_room(cand, day, start_h, end_h, extra_cap=1)) is not None:
                                    choice = (start_h, end_h, free_room.room_id, True)
                                    break
                    if choice is not None:
                        planned.append((cand, *choice))
                        occupied.append((choice[0], choice[1]))
                        taken.add(cand.course_id)
                        units += course_by_id[cand.course_id].units
                        if units > MAX_DAILY_UNITS:
                            break
                if units > MAX_DAILY_UNITS:
                    moved_ids: list[str] = []
                    for cand, s_h, e_h, rid, moved in planned:
                        if moved:
                            relocate(cand, day, s_h, e_h, rid)
                            moved_ids.append(cand.section_id)
                        enroll(cand, sid)
                    record("soft", "excessive_daily_units", sid, [s.section_id for s in existing] + [c.section_id for c, *_ in planned], f"Student {sid} has {units} units on {day} (> {MAX_DAILY_UNITS}).", lock_secs=tuple(moved_ids), lock_sid=sid)
                    injected += 1
                    break

    # 9. long_empty_gap (soft: gap >= MAX_GAP_HOURS; runs last so no later relocation breaks the gap)
    injected = 0
    gap_cands = sorted(schedule.sections, key=lambda s: s.section_id in locked_sections)
    for reloc in (False, True):
        if reloc and injected > 0:
            break
        for student in schedule.students:
            if injected >= (1 if reloc else (2 if full_suite else 1)):
                break
            sid = student.student_id
            if sid in locked_students:
                continue
            by_day: dict[str, list[Section]] = {}
            for s in student_secs(sid):
                by_day.setdefault(s.day, []).append(s)
            for day, day_secs in sorted(by_day.items()):
                if len(day_secs) != 1:
                    continue
                a = day_secs[0]
                match: tuple[Section, int, int, str, int] | None = None
                if not reloc:
                    b = next(
                        (s for s in gap_cands if s.day == day and s.section_id != a.section_id and sid not in s.student_ids and s.course_id != a.course_id and has_prereqs(student, s.course_id) and has_cap(s, 1) and max(s.start_hour - a.end_hour, a.start_hour - s.end_hour) >= MAX_GAP_HOURS),
                        None,
                    )
                    if b is not None:
                        match = (b, b.start_hour, b.end_hour, b.room_id, max(b.start_hour - a.end_hour, a.start_hour - b.end_hour))
                else:
                    for b in schedule.sections:
                        if b.section_id in locked_sections or b.section_id == a.section_id or sid in b.student_ids or b.course_id == a.course_id or not has_prereqs(student, b.course_id):
                            continue
                        dur = b.end_hour - b.start_hour
                        for s_h in HOURS:
                            e_h = s_h + dur
                            gap_val = max(s_h - a.end_hour, a.start_hour - e_h)
                            if e_h <= 18 and gap_val >= MAX_GAP_HOURS and (free_room := try_reloc_room(b, day, s_h, e_h, extra_cap=1, extra_sids=(sid,))) is not None:
                                match = (b, s_h, e_h, free_room.room_id, gap_val)
                                break
                        if match is not None:
                            break
                if match is not None:
                    b, s_h, e_h, rid, gap_val = match
                    if reloc:
                        relocate(b, day, s_h, e_h, rid)
                    enroll(b, sid)
                    record("soft", "long_empty_gap", sid, [a.section_id, b.section_id], f"Student {sid} has a {gap_val}-hour gap between {a.section_id} and {b.section_id} on {day}.", lock_secs=(b.section_id,) if reloc else (), lock_sid=sid)
                    injected += 1
                    break

    return errors


def _count_hard_errors(schedule: SemesterSchedule) -> int:
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    student_by_id = {s.student_id: s for s in schedule.students}
    count = 0
    for i, a in enumerate(schedule.sections):
        room_a, course_a = room_by_id[a.room_id], course_by_id[a.course_id]
        count += int(len(a.student_ids) > room_a.capacity) + int(course_a.requires_lab and not room_a.is_lab)
        count += sum(any(p not in set(student_by_id[sid].completed_courses) for p in course_a.prereqs) for sid in a.student_ids)
        for b in schedule.sections[i + 1 :]:
            if a.day == b.day and _times_overlap(a.start_hour, a.end_hour, b.start_hour, b.end_hour):
                count += int(a.room_id == b.room_id) + int(a.instructor_id == b.instructor_id) + len(set(a.student_ids).intersection(b.student_ids))
    return count


def generate_dataset(
    seed: int = 42,
    num_semesters: int = 6,
    num_students: int = 200,
    irregular_ratio: float = 0.2,
) -> DatasetBundle:
    if not (6 <= num_semesters <= 8):
        raise ValueError(f"num_semesters must be between 6 and 8 inclusive, got {num_semesters}")
    if num_students < 20:
        raise ValueError(f"num_students must be >= 20, got {num_students}")
    if not (0.0 <= irregular_ratio <= 1.0):
        raise ValueError(f"irregular_ratio must be between 0.0 and 1.0, got {irregular_ratio}")

    rng, np_rng = random.Random(seed), np.random.default_rng(seed)
    courses, rooms, instructors = _build_courses(), _build_rooms(num_students), _build_instructors(num_students)
    base_students = _build_students(num_students, irregular_ratio, courses, rng)

    clean_semesters: list[SemesterSchedule] = []
    for sem_idx in range(num_semesters):
        clean_sem = _generate_clean_semester(sem_idx + 1, sem_idx, courses, rooms, instructors, copy.deepcopy(base_students), rng, np_rng)
        if (hard_count := _count_hard_errors(clean_sem)) != 0:
            raise RuntimeError(f"Clean semester {sem_idx + 1} has {hard_count} hard errors; expected 0.")
        clean_semesters.append(clean_sem)

    dirty_semesters = copy.deepcopy(clean_semesters)
    ground_truth_errors: list[GroundTruthError] = []
    error_counter = [1]
    for idx, dirty_sem in enumerate(dirty_semesters):
        ground_truth_errors.extend(_inject_errors_into_semester(dirty_sem, error_counter, full_suite=(idx == len(dirty_semesters) - 1)))
        dirty_sem.student_outcomes = _compute_student_outcomes(dirty_sem, np_rng)

    latest_id = dirty_semesters[-1].semester_id
    missing = (set(HARD_ERROR_TYPES) | set(SOFT_ERROR_TYPES)) - {e.category for e in ground_truth_errors if e.semester_id == latest_id}
    if missing:
        raise RuntimeError(f"Missing injected error categories in latest semester {latest_id}: {sorted(missing)}")
    return DatasetBundle(seed, clean_semesters, dirty_semesters, ground_truth_errors)


def save_dataset(bundle: DatasetBundle, data_dir: str | Path = "data") -> dict[str, Path]:
    from src.config import atomic_write_text, get_data_dir

    out_dir = get_data_dir() if str(data_dir) == "data" and not Path(data_dir).is_absolute() else Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "clean_schedule": ("clean_schedule.json", {"seed": int(bundle.seed), "semesters": [s.to_dict() for s in bundle.clean_semesters]}),
        "dirty_schedule": ("dirty_schedule.json", {"seed": int(bundle.seed), "semesters": [s.to_dict() for s in bundle.dirty_semesters]}),
        "ground_truth_errors": ("ground_truth_errors.json", {"seed": int(bundle.seed), "errors": [e.to_dict() for e in bundle.ground_truth_errors]}),
    }
    paths: dict[str, Path] = {}
    for key, (filename, payload) in payloads.items():
        paths[key] = atomic_write_text(out_dir / filename, json.dumps(payload, indent=2) + "\n")
    return paths


def load_dataset(data_dir: str | Path = "data") -> DatasetBundle:
    from src.config import get_data_dir

    in_dir = Path(data_dir)
    if str(data_dir) == "data" and not in_dir.is_absolute() and not (in_dir / "clean_schedule.json").exists():
        in_dir = get_data_dir()
    clean, dirty, errs = (json.loads((in_dir / f).read_text(encoding="utf-8")) for f in ("clean_schedule.json", "dirty_schedule.json", "ground_truth_errors.json"))
    return DatasetBundle(
        seed=int(clean["seed"]),
        clean_semesters=[SemesterSchedule.from_dict(s) for s in clean["semesters"]],
        dirty_semesters=[SemesterSchedule.from_dict(s) for s in dirty["semesters"]],
        ground_truth_errors=[GroundTruthError.from_dict(e) for e in errs["errors"]],
    )


def main() -> None:
    bundle = generate_dataset()
    paths = save_dataset(bundle, "data")
    print(f"Generated dataset (seed={bundle.seed}, semesters={len(bundle.clean_semesters)}, errors={len(bundle.ground_truth_errors)}) -> {paths['ground_truth_errors'].parent}")


if __name__ == "__main__":
    main()

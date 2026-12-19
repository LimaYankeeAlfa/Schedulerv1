from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from src.models import (
    Course,
    DAYS,
    DatasetBundle,
    GroundTruthError,
    HARD_ERROR_TYPES,
    HOURS,
    Instructor,
    MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS,
    MAX_GAP_HOURS,
    Room,
    SOFT_ERROR_TYPES,
    Section,
    SemesterSchedule,
    Student,
)

TRENDING_COURSES: tuple[str, ...] = ("CS101", "CS201", "CS303", "CS401")


def _times_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _build_courses() -> list[Course]:
    return [
        # Year 1
        Course("CS101", "Intro to Programming", 3, True, [], 1),
        Course("CS102", "Discrete Structures", 3, False, [], 1),
        Course("MATH101", "Calculus I", 3, False, [], 1),
        Course("ENG101", "Technical Writing", 3, False, [], 1),
        Course("PHYS101", "Physics I", 3, True, [], 1),
        # Year 2
        Course("CS201", "Data Structures", 3, True, ["CS101"], 2),
        Course("CS202", "Computer Organization", 3, False, ["CS102"], 2),
        Course("MATH201", "Linear Algebra", 3, False, ["MATH101"], 2),
        Course("STAT201", "Probability and Statistics", 3, False, ["MATH101"], 2),
        Course("CS203", "Digital Logic Lab", 3, True, ["CS101", "CS102"], 2),
        # Year 3
        Course("CS301", "Algorithms", 3, False, ["CS201"], 3),
        Course("CS302", "Operating Systems", 3, True, ["CS201", "CS202"], 3),
        Course("CS303", "Database Systems", 3, False, ["CS201"], 3),
        Course("CS304", "Software Engineering", 3, False, ["CS201", "ENG101"], 3),
        # Year 4
        Course("CS401", "Machine Learning", 3, True, ["MATH201", "STAT201", "CS301"], 4),
        Course("CS402", "Distributed Systems", 3, False, ["CS302", "CS303"], 4),
        Course("CS403", "Compiler Design", 3, False, ["CS301", "CS202"], 4),
        Course("CS404", "Capstone Project", 3, False, ["CS304"], 4),
    ]


def _build_rooms(num_students: int) -> list[Room]:
    rooms: list[Room] = [
        # Bldg-A (Main Hall, floors 1-2, 2D grid around x=10..40, y=10..25; intra-bldg < 100)
        Room("A101", "Bldg-A", 10.0, 10.0, 45, False, floor=1),
        Room("A102", "Bldg-A", 25.0, 10.0, 45, False, floor=1),
        Room("A103", "Bldg-A", 40.0, 10.0, 50, False, floor=1),
        Room("A104", "Bldg-A", 10.0, 10.0, 50, False, floor=2),
        Room("A105", "Bldg-A", 25.0, 10.0, 40, False, floor=2),
        Room("A-LAB1", "Bldg-A", 10.0, 25.0, 40, True, floor=1),
        Room("A-LAB2", "Bldg-A", 10.0, 25.0, 40, True, floor=2),
        # Bldg-B (Science Wing, floors 1-2, far > 250 from Bldg-A, Bldg-C, Bldg-D)
        Room("B201", "Bldg-B", 350.0, 350.0, 45, False, floor=1),
        Room("B202", "Bldg-B", 365.0, 350.0, 50, False, floor=1),
        Room("B203", "Bldg-B", 350.0, 350.0, 45, False, floor=2),
        Room("B-LAB1", "Bldg-B", 350.0, 365.0, 40, True, floor=1),
        Room("B-LAB2", "Bldg-B", 365.0, 350.0, 40, True, floor=2),
        # Bldg-C (Engineering Annex, floors 1-2, far > 250 from Bldg-A, Bldg-B, Bldg-D)
        Room("C301", "Bldg-C", 350.0, 10.0, 45, False, floor=1),
        Room("C302", "Bldg-C", 350.0, 10.0, 50, False, floor=2),
        Room("C-LAB1", "Bldg-C", 365.0, 10.0, 40, True, floor=1),
        # Bldg-D (North Campus Lab, floors 1-2, far > 250 from Bldg-A, Bldg-B, Bldg-C)
        Room("D401", "Bldg-D", 10.0, 350.0, 45, False, floor=1),
        Room("D-LAB1", "Bldg-D", 10.0, 350.0, 40, True, floor=2),
        # Small rooms available for small sections or under-capacity error injection
        Room("A-SM1", "Bldg-A", 25.0, 25.0, 12, False, floor=1),
        Room("B-SM1", "Bldg-B", 350.0, 365.0, 4, False, floor=2),
        Room("A-SMLAB1", "Bldg-A", 25.0, 25.0, 4, True, floor=2),
    ]

    extra_batches = max(0, (num_students - 250) // 250)
    for batch in range(1, extra_batches + 1):
        floor_num = 2 + batch
        rooms.extend(
            [
                Room(f"A{110 + batch}1", "Bldg-A", 10.0, 10.0, 50, False, floor=floor_num),
                Room(f"A{110 + batch}2", "Bldg-A", 25.0, 10.0, 50, False, floor=floor_num),
                Room(f"B{210 + batch}1", "Bldg-B", 350.0, 350.0, 50, False, floor=floor_num),
                Room(f"A-LAB{2 + batch}", "Bldg-A", 10.0, 25.0, 45, True, floor=floor_num),
                Room(f"B-LAB{2 + batch}", "Bldg-B", 365.0, 350.0, 45, True, floor=floor_num),
            ]
        )
    return rooms


def _build_instructors(num_students: int) -> list[Instructor]:
    base_count = max(22, math.ceil(num_students / 10))
    departments = ("CS", "MATH", "ENG", "PHYS")
    first_names = (
        "Elena", "Marcus", "Priya", "David", "Sofia", "Kenji",
        "Nadia", "Lucas", "Amara", "Owen", "Hana", "Mateo",
    )
    last_names = (
        "Vargas", "Chen", "Patel", "Okafor", "Lindqvist", "Tanaka",
        "Morales", "Kowalski", "Santos", "Alvarez", "Kim", "Bauer",
    )
    instructors: list[Instructor] = []
    for idx in range(1, base_count + 1):
        dept = departments[(idx - 1) % len(departments)]
        first = first_names[(idx - 1) % len(first_names)]
        last = last_names[((idx - 1) // len(first_names) + idx) % len(last_names)]
        instructors.append(
            Instructor(
                instructor_id=f"INST{idx:03d}",
                name=f"Prof. {first} {last}",
                department=dept,
            )
        )
    return instructors


def _build_students(
    num_students: int,
    irregular_ratio: float,
    courses: list[Course],
    rng: random.Random,
) -> list[Student]:
    courses_by_year: dict[int, list[str]] = {y: [] for y in range(1, 5)}
    for course in courses:
        courses_by_year[course.year_level].append(course.course_id)

    num_irregular = max(4, min(num_students - 4, int(round(num_students * irregular_ratio))))
    irregular_indices = set(rng.sample(range(num_students), num_irregular))

    block_size = 25
    block_counters: dict[int, int] = {y: 0 for y in range(1, 5)}
    students: list[Student] = []

    for idx in range(num_students):
        year_level = (idx % 4) + 1
        is_irregular = idx in irregular_indices
        completed: list[str] = []
        for prev_year in range(1, year_level):
            completed.extend(courses_by_year[prev_year])

        if is_irregular:
            block_id = None
        else:
            block_num = (block_counters[year_level] // block_size) + 1
            block_counters[year_level] += 1
            block_id = f"Y{year_level}-B{block_num}"

        students.append(
            Student(
                student_id=f"STU{idx + 1:04d}",
                is_irregular=is_irregular,
                year_level=year_level,
                completed_courses=completed,
                block_id=block_id,
            )
        )
    return students


def _select_student_enrollments(
    students: list[Student],
    courses: list[Course],
    sem_idx: int,
    rng: random.Random,
) -> dict[str, list[str]]:
    course_by_id = {c.course_id: c for c in courses}
    courses_by_year: dict[int, list[Course]] = {y: [] for y in range(1, 5)}
    for course in courses:
        courses_by_year[course.year_level].append(course)

    course_enrollments: dict[str, list[str]] = {c.course_id: [] for c in courses}

    for student in students:
        completed_set = set(student.completed_courses)
        eligible = [
            c
            for c in courses
            if c.course_id not in completed_set
            and all(p in completed_set for p in c.prereqs)
        ]
        year_courses = [c for c in courses_by_year[student.year_level] if c in eligible]

        chosen: list[str] = []
        if not student.is_irregular:
            # Regular block students take 4 core courses of their year level.
            chosen = [c.course_id for c in year_courses[:4]]
            # Trending demand drift: in later semesters, a growing share of regular
            # students also enroll in an extra eligible trending elective.
            drift_prob = 0.04 + 0.06 * sem_idx
            for trending_id in TRENDING_COURSES:
                if (
                    trending_id not in chosen
                    and trending_id not in completed_set
                    and all(p in completed_set for p in course_by_id[trending_id].prereqs)
                    and rng.random() < drift_prob
                ):
                    chosen.append(trending_id)
                    break
        else:
            # Irregular students mix 3-5 eligible courses with growing preference for trending ones.
            target_count = rng.choice([3, 4, 4, 5])
            trending_eligible = [
                c.course_id for c in eligible if c.course_id in TRENDING_COURSES
            ]
            other_eligible = [
                c.course_id for c in eligible if c.course_id not in TRENDING_COURSES
            ]
            rng.shuffle(trending_eligible)
            rng.shuffle(other_eligible)

            trending_prob = min(0.95, 0.35 + 0.12 * sem_idx)
            for cid in trending_eligible:
                if len(chosen) < target_count and rng.random() < trending_prob:
                    chosen.append(cid)
            for cid in other_eligible:
                if len(chosen) < target_count:
                    chosen.append(cid)
            for cid in trending_eligible:
                if len(chosen) < target_count and cid not in chosen:
                    chosen.append(cid)

        for cid in chosen:
            course_enrollments[cid].append(student.student_id)

    return course_enrollments


def _split_into_section_rosters(
    course_id: str,
    student_ids: list[str],
    student_by_id: dict[str, Student],
    max_section_size: int = 32,
) -> list[list[str]]:
    if not student_ids:
        return []

    by_block: dict[str, list[str]] = {}
    irregulars: list[str] = []
    for sid in sorted(student_ids):
        block = student_by_id[sid].block_id
        if block is None:
            irregulars.append(sid)
        else:
            by_block.setdefault(block, []).append(sid)

    rosters: list[list[str]] = []
    for block in sorted(by_block):
        members = by_block[block]
        for start in range(0, len(members), max_section_size):
            rosters.append(members[start : start + max_section_size])

    # Place irregulars into existing sections with spare capacity, or create new sections.
    for sid in irregulars:
        placed = False
        for roster in rosters:
            if len(roster) < max_section_size:
                roster.append(sid)
                placed = True
                break
        if not placed:
            rosters.append([sid])

    for roster in rosters:
        roster.sort()
    return rosters


def _generate_clean_semester(
    semester_id: int,
    sem_idx: int,
    courses: list[Course],
    rooms: list[Room],
    instructors: list[Instructor],
    students: list[Student],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> SemesterSchedule:
    student_by_id = {s.student_id: s for s in students}
    course_by_id = {c.course_id: c for c in courses}

    course_enrollments = _select_student_enrollments(students, courses, sem_idx, rng)

    # Track occupied intervals for fast conflict-free scheduling.
    room_busy: dict[str, list[tuple[str, int, int]]] = {r.room_id: [] for r in rooms}
    inst_busy: dict[str, list[tuple[str, int, int]]] = {i.instructor_id: [] for i in instructors}
    student_sched: dict[str, dict[str, list[tuple[int, int, int]]]] = {
        s.student_id: {d: [] for d in DAYS} for s in students
    }

    # Prefer close buildings (Bldg-A, Bldg-B) for clean schedules so clean soft errors stay minimal.
    close_buildings = {"Bldg-A", "Bldg-B"}
    preferred_rooms = [r for r in rooms if r.building in close_buildings and r.capacity >= 35]
    fallback_rooms = [r for r in rooms if r not in preferred_rooms and r.capacity >= 35]
    all_candidate_rooms = preferred_rooms + fallback_rooms

    sections: list[Section] = []
    sec_counter = 1

    # Schedule largest rosters first for easier conflict-free placement.
    pending_rosters: list[tuple[Course, list[str]]] = []
    for course in courses:
        rosters = _split_into_section_rosters(
            course.course_id,
            course_enrollments[course.course_id],
            student_by_id,
            max_section_size=32,
        )
        for roster in rosters:
            pending_rosters.append((course, roster))

    pending_rosters.sort(key=lambda item: (-len(item[1]), item[0].course_id))

    for course, roster in pending_rosters:
        duration = 2 if course.requires_lab else 1
        valid_start_hours = [h for h in HOURS if h + duration <= 18]
        valid_rooms = [
            r
            for r in all_candidate_rooms
            if r.capacity >= len(roster)
            and (r.is_lab if course.requires_lab else not r.is_lab)
        ]

        # Build candidate (day, start_hour) slots and score by soft-constraint friendliness.
        day_hour_pairs = [(d, h) for d in DAYS for h in valid_start_hours]
        rng.shuffle(day_hour_pairs)

        best_choice: tuple[int, str, int, int, str, str] | None = None

        for day, start_hour in day_hour_pairs:
            end_hour = start_hour + duration

            # Check student hard overlap first.
            student_conflict = False
            soft_penalty = 0
            for sid in roster:
                day_classes = student_sched[sid][day]
                daily_units = course.units
                for s_start, s_end, s_units in day_classes:
                    if _times_overlap(start_hour, end_hour, s_start, s_end):
                        student_conflict = True
                        break
                    daily_units += s_units
                if student_conflict:
                    break
                if daily_units > MAX_DAILY_UNITS:
                    soft_penalty += 10
                # Check gap penalty with existing classes on this day.
                if day_classes:
                    intervals = sorted(
                        [(s_start, s_end) for s_start, s_end, _ in day_classes]
                        + [(start_hour, end_hour)]
                    )
                    for idx_i in range(len(intervals) - 1):
                        if intervals[idx_i + 1][0] - intervals[idx_i][1] >= MAX_GAP_HOURS:
                            soft_penalty += 2

            if student_conflict:
                continue

            # Find a free room.
            chosen_room: str | None = None
            for room in valid_rooms:
                if all(
                    d != day or not _times_overlap(start_hour, end_hour, rs, re)
                    for d, rs, re in room_busy[room.room_id]
                ):
                    chosen_room = room.room_id
                    break
            if chosen_room is None:
                continue

            # Find a free instructor (prefer matching department).
            course_dept = "CS" if course.course_id.startswith("CS") else (
                "MATH" if course.course_id.startswith(("MATH", "STAT")) else (
                    "ENG" if course.course_id.startswith("ENG") else "PHYS"
                )
            )
            dept_insts = [i for i in instructors if i.department == course_dept]
            other_insts = [i for i in instructors if i.department != course_dept]
            chosen_inst: str | None = None
            for inst in dept_insts + other_insts:
                if all(
                    d != day or not _times_overlap(start_hour, end_hour, is_, ie)
                    for d, is_, ie in inst_busy[inst.instructor_id]
                ):
                    chosen_inst = inst.instructor_id
                    break
            if chosen_inst is None:
                continue

            if best_choice is None or soft_penalty < best_choice[0]:
                best_choice = (soft_penalty, day, start_hour, end_hour, chosen_room, chosen_inst)
                if soft_penalty == 0:
                    break

        if best_choice is None:
            raise RuntimeError(
                f"Failed to place clean section for {course.course_id} in semester {semester_id}"
            )

        _, day, start_hour, end_hour, room_id, inst_id = best_choice
        section_id = f"S{semester_id}-{course.course_id}-{sec_counter:03d}"
        sec_counter += 1

        sections.append(
            Section(
                section_id=section_id,
                course_id=course.course_id,
                instructor_id=inst_id,
                room_id=room_id,
                day=day,
                start_hour=start_hour,
                end_hour=end_hour,
                student_ids=list(roster),
            )
        )
        room_busy[room_id].append((day, start_hour, end_hour))
        inst_busy[inst_id].append((day, start_hour, end_hour))
        for sid in roster:
            student_sched[sid][day].append((start_hour, end_hour, course.units))

    schedule = SemesterSchedule(
        semester_id=semester_id,
        courses=list(courses),
        rooms=list(rooms),
        instructors=list(instructors),
        students=list(students),
        sections=sections,
        student_outcomes={},
    )
    schedule.student_outcomes = _compute_student_outcomes(schedule, np_rng)
    return schedule


def _compute_student_outcomes(
    schedule: SemesterSchedule,
    np_rng: np.random.Generator,
) -> dict[str, int]:
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}

    sections_by_student: dict[str, list[Section]] = {s.student_id: [] for s in schedule.students}
    for sec in schedule.sections:
        for sid in sec.student_ids:
            if sid in sections_by_student:
                sections_by_student[sid].append(sec)

    outcomes: dict[str, int] = {}
    for student in schedule.students:
        enrolled = sections_by_student[student.student_id]
        completed_set = set(student.completed_courses)

        total_units = sum(course_by_id[s.course_id].units for s in enrolled)
        has_prereq_violation = any(
            any(p not in completed_set for p in course_by_id[s.course_id].prereqs)
            for s in enrolled
        )

        by_day: dict[str, list[Section]] = {}
        for sec in enrolled:
            by_day.setdefault(sec.day, []).append(sec)

        has_overlap = False
        has_excessive_units = False
        has_long_gap = False
        has_far_b2b = False

        for day_secs in by_day.values():
            day_units = sum(course_by_id[s.course_id].units for s in day_secs)
            if day_units > MAX_DAILY_UNITS:
                has_excessive_units = True

            ordered = sorted(day_secs, key=lambda s: (s.start_hour, s.end_hour))
            for i in range(len(ordered) - 1):
                a, b = ordered[i], ordered[i + 1]
                if _times_overlap(a.start_hour, a.end_hour, b.start_hour, b.end_hour):
                    has_overlap = True
                gap = b.start_hour - a.end_hour
                if gap >= MAX_GAP_HOURS:
                    has_long_gap = True
                if gap == 0:
                    dist = room_by_id[a.room_id].distance_to(room_by_id[b.room_id])
                    if dist > MAX_BACK_TO_BACK_DIST:
                        has_far_b2b = True

        logit = -2.5
        if student.is_irregular:
            logit += 1.4
        if total_units > 12:
            logit += 0.25 * (total_units - 12)
        if has_excessive_units:
            logit += 1.1
        if has_long_gap:
            logit += 0.7
        if has_far_b2b:
            logit += 0.6
        if has_overlap or has_prereq_violation:
            logit += 1.6

        prob = 1.0 / (1.0 + math.exp(-logit))
        outcomes[student.student_id] = 1 if float(np_rng.random()) < prob else 0

    return outcomes


def _inject_errors_into_semester(
    schedule: SemesterSchedule,
    rng: random.Random,
    error_counter: list[int],
    full_suite: bool,
) -> list[GroundTruthError]:
    """Inject known hard and soft errors into a copied semester without collateral hard errors."""
    errors: list[GroundTruthError] = []
    sem_id = schedule.semester_id
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    student_by_id = {s.student_id: s for s in schedule.students}

    # Keep track of sections whose room/time/instructor has been mutated so injectors do not clash.
    locked_sections: set[str] = set()
    # Keep track of students already mutated by student-level injectors.
    locked_students: set[str] = set()

    def next_error_id() -> str:
        eid = f"ERR-{sem_id}-{error_counter[0]:04d}"
        error_counter[0] += 1
        return eid

    def student_sections(sid: str) -> list[Section]:
        return [sec for sec in schedule.sections if sid in sec.student_ids]

    def room_is_free(room_id: str, day: str, start_h: int, end_h: int, ignore_sec_id: str = "") -> bool:
        for sec in schedule.sections:
            if sec.section_id == ignore_sec_id:
                continue
            if sec.room_id == room_id and sec.day == day and _times_overlap(start_h, end_h, sec.start_hour, sec.end_hour):
                return False
        return True

    def inst_is_free(inst_id: str, day: str, start_h: int, end_h: int, ignore_sec_id: str = "") -> bool:
        for sec in schedule.sections:
            if sec.section_id == ignore_sec_id:
                continue
            if sec.instructor_id == inst_id and sec.day == day and _times_overlap(start_h, end_h, sec.start_hour, sec.end_hour):
                return False
        return True

    def student_has_prereqs(student: Student, course_id: str) -> bool:
        completed = set(student.completed_courses)
        return all(p in completed for p in course_by_id[course_id].prereqs)

    def section_has_capacity(sec: Section, extra: int = 1) -> bool:
        return len(sec.student_ids) + extra <= room_by_id[sec.room_id].capacity

    def students_are_free(
        sids: list[str], day: str, start_h: int, end_h: int, ignore_sec_id: str = ""
    ) -> bool:
        sid_set = set(sids)
        for sec in schedule.sections:
            if sec.section_id == ignore_sec_id:
                continue
            if sec.day == day and _times_overlap(start_h, end_h, sec.start_hour, sec.end_hour):
                if sid_set.intersection(sec.student_ids):
                    return False
        return True

    def find_free_room(
        course: Course, min_cap: int, day: str, start_h: int, end_h: int, ignore_sec_id: str = ""
    ) -> Room | None:
        for room in schedule.rooms:
            if room.capacity < min_cap:
                continue
            if course.requires_lab and not room.is_lab:
                continue
            if not course.requires_lab and room.is_lab:
                continue
            if room_is_free(room.room_id, day, start_h, end_h, ignore_sec_id):
                return room
        return None

    # 1. student_time_overlap
    target_student_overlaps = 2 if full_suite else 1
    injected = 0
    sec_list = list(schedule.sections)
    for i, sec_a in enumerate(sec_list):
        if injected >= target_student_overlaps:
            break
        if sec_a.section_id in locked_sections:
            continue
        for sec_b in sec_list[i + 1 :]:
            if sec_b.section_id in locked_sections:
                continue
            if sec_a.day != sec_b.day or not _times_overlap(sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour):
                continue
            if sec_a.course_id == sec_b.course_id or not section_has_capacity(sec_b, 1):
                continue
            for sid in sec_a.student_ids:
                if sid in locked_students or sid in sec_b.student_ids:
                    continue
                student = student_by_id[sid]
                if not student_has_prereqs(student, sec_b.course_id):
                    continue
                s_secs = student_sections(sid)
                overlaps = [
                    s for s in s_secs
                    if s.day == sec_b.day and _times_overlap(s.start_hour, s.end_hour, sec_b.start_hour, sec_b.end_hour)
                ]
                if len(overlaps) == 1 and overlaps[0].section_id == sec_a.section_id:
                    sec_b.student_ids.append(sid)
                    sec_b.student_ids.sort()
                    locked_students.add(sid)
                    locked_sections.add(sec_a.section_id)
                    locked_sections.add(sec_b.section_id)
                    errors.append(
                        GroundTruthError(
                            error_id=next_error_id(),
                            severity="hard",
                            category="student_time_overlap",
                            semester_id=sem_id,
                            entity_id=sid,
                            section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                            details=f"Student {sid} overlaps between {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.",
                        )
                    )
                    injected += 1
                    break
            if injected >= target_student_overlaps:
                break

    # Fallback: relocate sec_b to sec_a's time slot if no existing overlap was available.
    if injected == 0:
        for sec_a in sec_list:
            if injected > 0 or sec_a.section_id in locked_sections:
                continue
            for sec_b in sec_list:
                if sec_b.section_id == sec_a.section_id or sec_b.section_id in locked_sections:
                    continue
                if sec_a.course_id == sec_b.course_id:
                    continue
                dur_b = sec_b.end_hour - sec_b.start_hour
                new_start = sec_a.start_hour
                new_end = new_start + dur_b
                if new_end > 18:
                    continue
                if not inst_is_free(sec_b.instructor_id, sec_a.day, new_start, new_end, sec_b.section_id):
                    continue
                if not students_are_free(sec_b.student_ids, sec_a.day, new_start, new_end, sec_b.section_id):
                    continue
                free_room = find_free_room(
                    course_by_id[sec_b.course_id],
                    len(sec_b.student_ids) + 1,
                    sec_a.day,
                    new_start,
                    new_end,
                    sec_b.section_id,
                )
                if free_room is None:
                    continue
                for sid in sec_a.student_ids:
                    if sid in locked_students or sid in sec_b.student_ids:
                        continue
                    if not student_has_prereqs(student_by_id[sid], sec_b.course_id):
                        continue
                    s_secs = student_sections(sid)
                    overlaps = [
                        s for s in s_secs
                        if s.day == sec_a.day and _times_overlap(s.start_hour, s.end_hour, new_start, new_end)
                    ]
                    if len(overlaps) == 1 and overlaps[0].section_id == sec_a.section_id:
                        sec_b.day = sec_a.day
                        sec_b.start_hour = new_start
                        sec_b.end_hour = new_end
                        sec_b.room_id = free_room.room_id
                        sec_b.student_ids.append(sid)
                        sec_b.student_ids.sort()
                        locked_students.add(sid)
                        locked_sections.add(sec_a.section_id)
                        locked_sections.add(sec_b.section_id)
                        errors.append(
                            GroundTruthError(
                                error_id=next_error_id(),
                                severity="hard",
                                category="student_time_overlap",
                                semester_id=sem_id,
                                entity_id=sid,
                                section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                                details=f"Student {sid} overlaps between {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.",
                            )
                        )
                        injected += 1
                        break
                if injected > 0:
                    break

    # 2. instructor_time_overlap (full_suite only)
    if full_suite:
        target_inst_overlaps = 2
        injected = 0
        for i, sec_a in enumerate(sec_list):
            if injected >= target_inst_overlaps:
                break
            if sec_a.section_id in locked_sections:
                continue
            for sec_b in sec_list[i + 1 :]:
                if sec_b.section_id in locked_sections:
                    continue
                if sec_a.day != sec_b.day or not _times_overlap(sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour):
                    continue
                if sec_a.instructor_id == sec_b.instructor_id:
                    continue
                other_overlaps = [
                    s for s in schedule.sections
                    if s.section_id not in (sec_a.section_id, sec_b.section_id)
                    and s.instructor_id == sec_a.instructor_id
                    and s.day == sec_b.day
                    and _times_overlap(s.start_hour, s.end_hour, sec_b.start_hour, sec_b.end_hour)
                ]
                if other_overlaps:
                    continue
                sec_b.instructor_id = sec_a.instructor_id
                locked_sections.add(sec_a.section_id)
                locked_sections.add(sec_b.section_id)
                errors.append(
                    GroundTruthError(
                        error_id=next_error_id(),
                        severity="hard",
                        category="instructor_time_overlap",
                        semester_id=sem_id,
                        entity_id=sec_a.instructor_id,
                        section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                        details=f"Instructor {sec_a.instructor_id} double-booked for {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.",
                    )
                )
                injected += 1
                break

        if injected == 0:
            for sec_a in sec_list:
                if injected > 0 or sec_a.section_id in locked_sections:
                    continue
                for sec_b in sec_list:
                    if sec_b.section_id == sec_a.section_id or sec_b.section_id in locked_sections:
                        continue
                    dur_b = sec_b.end_hour - sec_b.start_hour
                    new_start = sec_a.start_hour
                    new_end = new_start + dur_b
                    if new_end > 18:
                        continue
                    other_overlaps = [
                        s for s in schedule.sections
                        if s.section_id not in (sec_a.section_id, sec_b.section_id)
                        and s.instructor_id == sec_a.instructor_id
                        and s.day == sec_a.day
                        and _times_overlap(s.start_hour, s.end_hour, new_start, new_end)
                    ]
                    if other_overlaps:
                        continue
                    if not students_are_free(sec_b.student_ids, sec_a.day, new_start, new_end, sec_b.section_id):
                        continue
                    free_room = find_free_room(
                        course_by_id[sec_b.course_id],
                        len(sec_b.student_ids),
                        sec_a.day,
                        new_start,
                        new_end,
                        sec_b.section_id,
                    )
                    if free_room is None:
                        continue
                    sec_b.day = sec_a.day
                    sec_b.start_hour = new_start
                    sec_b.end_hour = new_end
                    sec_b.room_id = free_room.room_id
                    sec_b.instructor_id = sec_a.instructor_id
                    locked_sections.add(sec_a.section_id)
                    locked_sections.add(sec_b.section_id)
                    errors.append(
                        GroundTruthError(
                            error_id=next_error_id(),
                            severity="hard",
                            category="instructor_time_overlap",
                            semester_id=sem_id,
                            entity_id=sec_a.instructor_id,
                            section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                            details=f"Instructor {sec_a.instructor_id} double-booked for {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.",
                        )
                    )
                    injected += 1
                    break

    # 3. room_time_overlap
    if full_suite:
        target_room_overlaps = 2
        injected = 0
        for i, sec_a in enumerate(sec_list):
            if injected >= target_room_overlaps:
                break
            if sec_a.section_id in locked_sections:
                continue
            room_a = room_by_id[sec_a.room_id]
            for sec_b in sec_list[i + 1 :]:
                if sec_b.section_id in locked_sections:
                    continue
                if sec_a.day != sec_b.day or not _times_overlap(sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour):
                    continue
                if sec_a.room_id == sec_b.room_id:
                    continue
                course_b = course_by_id[sec_b.course_id]
                if course_b.requires_lab and not room_a.is_lab:
                    continue
                if room_a.capacity < len(sec_b.student_ids):
                    continue
                other_overlaps = [
                    s for s in schedule.sections
                    if s.section_id not in (sec_a.section_id, sec_b.section_id)
                    and s.room_id == room_a.room_id
                    and s.day == sec_b.day
                    and _times_overlap(s.start_hour, s.end_hour, sec_b.start_hour, sec_b.end_hour)
                ]
                if other_overlaps:
                    continue
                sec_b.room_id = room_a.room_id
                locked_sections.add(sec_a.section_id)
                locked_sections.add(sec_b.section_id)
                errors.append(
                    GroundTruthError(
                        error_id=next_error_id(),
                        severity="hard",
                        category="room_time_overlap",
                        semester_id=sem_id,
                        entity_id=room_a.room_id,
                        section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                        details=f"Room {room_a.room_id} double-booked for {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.",
                    )
                )
                injected += 1
                break

        if injected == 0:
            for sec_a in sec_list:
                if injected > 0 or sec_a.section_id in locked_sections:
                    continue
                room_a = room_by_id[sec_a.room_id]
                for sec_b in sec_list:
                    if sec_b.section_id == sec_a.section_id or sec_b.section_id in locked_sections:
                        continue
                    course_b = course_by_id[sec_b.course_id]
                    if course_b.requires_lab and not room_a.is_lab:
                        continue
                    if room_a.capacity < len(sec_b.student_ids):
                        continue
                    dur_b = sec_b.end_hour - sec_b.start_hour
                    new_start = sec_a.start_hour
                    new_end = new_start + dur_b
                    if new_end > 18:
                        continue
                    other_overlaps = [
                        s for s in schedule.sections
                        if s.section_id not in (sec_a.section_id, sec_b.section_id)
                        and s.room_id == room_a.room_id
                        and s.day == sec_a.day
                        and _times_overlap(s.start_hour, s.end_hour, new_start, new_end)
                    ]
                    if other_overlaps:
                        continue
                    if not inst_is_free(sec_b.instructor_id, sec_a.day, new_start, new_end, sec_b.section_id):
                        continue
                    if not students_are_free(sec_b.student_ids, sec_a.day, new_start, new_end, sec_b.section_id):
                        continue
                    sec_b.day = sec_a.day
                    sec_b.start_hour = new_start
                    sec_b.end_hour = new_end
                    sec_b.room_id = room_a.room_id
                    locked_sections.add(sec_a.section_id)
                    locked_sections.add(sec_b.section_id)
                    errors.append(
                        GroundTruthError(
                            error_id=next_error_id(),
                            severity="hard",
                            category="room_time_overlap",
                            semester_id=sem_id,
                            entity_id=room_a.room_id,
                            section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                            details=f"Room {room_a.room_id} double-booked for {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.",
                        )
                    )
                    injected += 1
                    break

    # 4. room_under_capacity
    if full_suite:
        target_under_cap = 2
        injected = 0
        small_rooms = sorted(schedule.rooms, key=lambda r: r.capacity)
        for sec in sorted(schedule.sections, key=lambda s: -len(s.student_ids)):
            if injected >= target_under_cap:
                break
            if sec.section_id in locked_sections:
                continue
            course = course_by_id[sec.course_id]
            for room in small_rooms:
                if room.capacity >= len(sec.student_ids):
                    continue
                if course.requires_lab and not room.is_lab:
                    continue
                if not room_is_free(room.room_id, sec.day, sec.start_hour, sec.end_hour, sec.section_id):
                    continue
                sec.room_id = room.room_id
                locked_sections.add(sec.section_id)
                errors.append(
                    GroundTruthError(
                        error_id=next_error_id(),
                        severity="hard",
                        category="room_under_capacity",
                        semester_id=sem_id,
                        entity_id=room.room_id,
                        section_ids=[sec.section_id],
                        details=f"Section {sec.section_id} has {len(sec.student_ids)} students in room {room.room_id} (capacity {room.capacity}).",
                    )
                )
                injected += 1
                break

    # 5. lab_in_non_lab_room
    if full_suite:
        target_lab_err = 2
        injected = 0
        non_lab_rooms = [r for r in schedule.rooms if not r.is_lab and r.capacity >= 35]
        for sec in schedule.sections:
            if injected >= target_lab_err:
                break
            if sec.section_id in locked_sections:
                continue
            course = course_by_id[sec.course_id]
            if not course.requires_lab:
                continue
            for room in non_lab_rooms:
                if room.capacity < len(sec.student_ids):
                    continue
                if not room_is_free(room.room_id, sec.day, sec.start_hour, sec.end_hour, sec.section_id):
                    continue
                sec.room_id = room.room_id
                locked_sections.add(sec.section_id)
                errors.append(
                    GroundTruthError(
                        error_id=next_error_id(),
                        severity="hard",
                        category="lab_in_non_lab_room",
                        semester_id=sem_id,
                        entity_id=sec.section_id,
                        section_ids=[sec.section_id],
                        details=f"Lab course {course.course_id} section {sec.section_id} placed in non-lab room {room.room_id}.",
                    )
                )
                injected += 1
                break

    # 6. missing_prerequisite
    target_prereq_err = 2 if full_suite else 1
    injected = 0
    for sec in schedule.sections:
        if injected >= target_prereq_err:
            break
        if sec.section_id in locked_sections:
            continue
        course = course_by_id[sec.course_id]
        if not course.prereqs or not section_has_capacity(sec, 1):
            continue
        for student in schedule.students:
            sid = student.student_id
            if sid in locked_students or sid in sec.student_ids:
                continue
            if student_has_prereqs(student, sec.course_id):
                continue
            # Ensure no time overlap with student's existing sections.
            s_secs = student_sections(sid)
            if any(
                s.day == sec.day and _times_overlap(s.start_hour, s.end_hour, sec.start_hour, sec.end_hour)
                for s in s_secs
            ):
                continue
            sec.student_ids.append(sid)
            sec.student_ids.sort()
            locked_students.add(sid)
            locked_sections.add(sec.section_id)
            missing = [p for p in course.prereqs if p not in set(student.completed_courses)]
            errors.append(
                GroundTruthError(
                    error_id=next_error_id(),
                    severity="hard",
                    category="missing_prerequisite",
                    semester_id=sem_id,
                    entity_id=sid,
                    section_ids=[sec.section_id],
                    details=f"Student {sid} enrolled in {sec.section_id} ({course.course_id}) missing prereqs {missing}.",
                )
            )
            injected += 1
            break

    # 7. long_empty_gap (soft: gap >= 3 hours between consecutive classes on the same day)
    target_gaps = 2 if full_suite else 1
    injected = 0
    for student in schedule.students:
        if injected >= target_gaps:
            break
        sid = student.student_id
        if sid in locked_students:
            continue
        s_secs = student_sections(sid)
        by_day: dict[str, list[Section]] = {}
        for s in s_secs:
            by_day.setdefault(s.day, []).append(s)

        placed_gap = False
        for day, day_secs in sorted(by_day.items()):
            if len(day_secs) != 1:
                continue
            sec_a = day_secs[0]
            # Find a section B on the same day with start_hour >= sec_a.end_hour + MAX_GAP_HOURS
            # (or end_hour <= sec_a.start_hour - MAX_GAP_HOURS).
            for sec_b in schedule.sections:
                if sec_b.day != day or sec_b.section_id == sec_a.section_id:
                    continue
                if sec_b.section_id in locked_sections or sid in sec_b.student_ids:
                    continue
                if sec_b.course_id == sec_a.course_id:
                    continue
                if not student_has_prereqs(student, sec_b.course_id) or not section_has_capacity(sec_b, 1):
                    continue
                gap_after = sec_b.start_hour - sec_a.end_hour
                gap_before = sec_a.start_hour - sec_b.end_hour
                if gap_after >= MAX_GAP_HOURS or gap_before >= MAX_GAP_HOURS:
                    gap_val = max(gap_after, gap_before)
                    sec_b.student_ids.append(sid)
                    sec_b.student_ids.sort()
                    locked_students.add(sid)
                    errors.append(
                        GroundTruthError(
                            error_id=next_error_id(),
                            severity="soft",
                            category="long_empty_gap",
                            semester_id=sem_id,
                            entity_id=sid,
                            section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                            details=f"Student {sid} has a {gap_val}-hour gap between {sec_a.section_id} and {sec_b.section_id} on {day}.",
                        )
                    )
                    injected += 1
                    placed_gap = True
                    break
            if placed_gap:
                break

    # 8. far_apart_back_to_back (soft: distance > 200.0 between back-to-back classes on same day)
    if full_suite:
        target_b2b = 2
        injected = 0
        far_rooms = [r for r in schedule.rooms if r.building in {"Bldg-C", "Bldg-D"} and r.capacity >= 35]

        for student in schedule.students:
            if injected >= target_b2b:
                break
            sid = student.student_id
            if sid in locked_students:
                continue
            s_secs = student_sections(sid)
            placed_b2b = False
            for sec_a in s_secs:
                room_a = room_by_id[sec_a.room_id]
                # Find a section B starting at sec_a.end_hour on the same day, or move a candidate B.
                for sec_b in schedule.sections:
                    if sec_b.section_id in locked_sections or sec_b.section_id == sec_a.section_id:
                        continue
                    if sec_b.day != sec_a.day or sec_b.start_hour != sec_a.end_hour:
                        continue
                    if sid in sec_b.student_ids or sec_b.course_id == sec_a.course_id:
                        continue
                    if not student_has_prereqs(student, sec_b.course_id) or not section_has_capacity(sec_b, 1):
                        continue
                    # Ensure sid has no overlap with sec_b.
                    if any(
                        s.day == sec_b.day and _times_overlap(s.start_hour, s.end_hour, sec_b.start_hour, sec_b.end_hour)
                        for s in s_secs
                    ):
                        continue
                    course_b = course_by_id[sec_b.course_id]
                    # Find a free far room (> 200 distance from room_a) matching lab & capacity.
                    chosen_far: Room | None = None
                    for froom in far_rooms:
                        if room_a.distance_to(froom) <= MAX_BACK_TO_BACK_DIST:
                            continue
                        if course_b.requires_lab and not froom.is_lab:
                            continue
                        if not course_b.requires_lab and froom.is_lab:
                            continue
                        if froom.capacity < len(sec_b.student_ids) + 1:
                            continue
                        if room_is_free(froom.room_id, sec_b.day, sec_b.start_hour, sec_b.end_hour, sec_b.section_id):
                            chosen_far = froom
                            break
                    if chosen_far is None:
                        continue

                    sec_b.room_id = chosen_far.room_id
                    sec_b.student_ids.append(sid)
                    sec_b.student_ids.sort()
                    locked_students.add(sid)
                    locked_sections.add(sec_b.section_id)
                    dist = room_a.distance_to(chosen_far)
                    errors.append(
                        GroundTruthError(
                            error_id=next_error_id(),
                            severity="soft",
                            category="far_apart_back_to_back",
                            semester_id=sem_id,
                            entity_id=sid,
                            section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                            details=(
                                f"Student {sid} has back-to-back classes {sec_a.section_id} ({room_a.room_id}) "
                                f"and {sec_b.section_id} ({chosen_far.room_id}) on {sec_a.day} "
                                f"(distance {dist:.1f} > {MAX_BACK_TO_BACK_DIST})."
                            ),
                        )
                    )
                    injected += 1
                    placed_b2b = True
                    break
                if placed_b2b:
                    break

        # Fallback if fewer than 1 far_apart_back_to_back found via existing back-to-back slots:
        # relocate a free section to sit right after sec_a in a far room.
        if injected == 0:
            for student in schedule.students:
                sid = student.student_id
                if sid in locked_students:
                    continue
                s_secs = student_sections(sid)
                for sec_a in s_secs:
                    if sec_a.end_hour > 16:
                        continue
                    room_a = room_by_id[sec_a.room_id]
                    for sec_b in schedule.sections:
                        if sec_b.section_id in locked_sections or sec_b.section_id == sec_a.section_id:
                            continue
                        if sid in sec_b.student_ids or sec_b.course_id == sec_a.course_id:
                            continue
                        if not student_has_prereqs(student, sec_b.course_id):
                            continue
                        course_b = course_by_id[sec_b.course_id]
                        dur_b = sec_b.end_hour - sec_b.start_hour
                        new_start = sec_a.end_hour
                        new_end = new_start + dur_b
                        if new_end > 18:
                            continue
                        if not inst_is_free(sec_b.instructor_id, sec_a.day, new_start, new_end, sec_b.section_id):
                            continue
                        # Check none of sec_b's students + sid overlap at (sec_a.day, new_start, new_end).
                        all_sids = list(sec_b.student_ids) + [sid]
                        conflict = False
                        for check_sid in all_sids:
                            for cs in student_sections(check_sid):
                                if cs.section_id == sec_b.section_id:
                                    continue
                                if cs.day == sec_a.day and _times_overlap(new_start, new_end, cs.start_hour, cs.end_hour):
                                    conflict = True
                                    break
                            if conflict:
                                break
                        if conflict:
                            continue
                        chosen_far = None
                        for froom in far_rooms:
                            if room_a.distance_to(froom) <= MAX_BACK_TO_BACK_DIST:
                                continue
                            if course_b.requires_lab != froom.is_lab:
                                continue
                            if froom.capacity < len(all_sids):
                                continue
                            if room_is_free(froom.room_id, sec_a.day, new_start, new_end, sec_b.section_id):
                                chosen_far = froom
                                break
                        if chosen_far is None:
                            continue

                        sec_b.day = sec_a.day
                        sec_b.start_hour = new_start
                        sec_b.end_hour = new_end
                        sec_b.room_id = chosen_far.room_id
                        sec_b.student_ids.append(sid)
                        sec_b.student_ids.sort()
                        locked_students.add(sid)
                        locked_sections.add(sec_b.section_id)
                        dist = room_a.distance_to(chosen_far)
                        errors.append(
                            GroundTruthError(
                                error_id=next_error_id(),
                                severity="soft",
                                category="far_apart_back_to_back",
                                semester_id=sem_id,
                                entity_id=sid,
                                section_ids=sorted([sec_a.section_id, sec_b.section_id]),
                                details=(
                                    f"Student {sid} has back-to-back classes {sec_a.section_id} ({room_a.room_id}) "
                                    f"and {sec_b.section_id} ({chosen_far.room_id}) on {sec_a.day} "
                                    f"(distance {dist:.1f} > {MAX_BACK_TO_BACK_DIST})."
                                ),
                            )
                        )
                        injected += 1
                        break
                    if injected > 0:
                        break
                if injected > 0:
                    break

    # 9. excessive_daily_units (soft: total units > 9 on a single day for a student)
    target_excess = 2 if full_suite else 1
    injected = 0
    for student in sorted(schedule.students, key=lambda s: (-s.year_level, s.student_id)):
        if injected >= target_excess:
            break
        sid = student.student_id
        if sid in locked_students:
            continue
        s_secs = student_sections(sid)
        by_day: dict[str, list[Section]] = {d: [] for d in DAYS}
        for s in s_secs:
            by_day[s.day].append(s)

        for day in DAYS:
            existing = list(by_day[day])
            current_units = sum(course_by_id[s.course_id].units for s in existing)
            if current_units > MAX_DAILY_UNITS:
                continue

            added: list[Section] = []
            occupied = [(s.start_hour, s.end_hour) for s in existing]
            taken_courses = {s.course_id for s in s_secs}

            candidates = [
                sec
                for sec in schedule.sections
                if sec.day == day
                and sid not in sec.student_ids
                and sec.course_id not in taken_courses
                and student_has_prereqs(student, sec.course_id)
                and section_has_capacity(sec, 1)
            ]
            candidates.sort(key=lambda s: (s.section_id in locked_sections, s.start_hour))

            for cand in candidates:
                if any(_times_overlap(cand.start_hour, cand.end_hour, os_, oe) for os_, oe in occupied):
                    continue
                added.append(cand)
                occupied.append((cand.start_hour, cand.end_hour))
                taken_courses.add(cand.course_id)
                current_units += course_by_id[cand.course_id].units
                if current_units > MAX_DAILY_UNITS:
                    break

            if current_units > MAX_DAILY_UNITS:
                for cand in added:
                    cand.student_ids.append(sid)
                    cand.student_ids.sort()
                locked_students.add(sid)
                all_day_secs = sorted([s.section_id for s in existing + added])
                errors.append(
                    GroundTruthError(
                        error_id=next_error_id(),
                        severity="soft",
                        category="excessive_daily_units",
                        semester_id=sem_id,
                        entity_id=sid,
                        section_ids=all_day_secs,
                        details=f"Student {sid} has {current_units} units on {day} (> {MAX_DAILY_UNITS}).",
                    )
                )
                injected += 1
                break

    # Fallback: if still 0 excessive_daily_units (e.g., very small num_students), relocate unlocked
    # sections onto a target day so a senior student reaches > MAX_DAILY_UNITS.
    if injected == 0:
        for student in sorted(schedule.students, key=lambda s: (-s.year_level, s.student_id)):
            sid = student.student_id
            if sid in locked_students:
                continue
            s_secs = student_sections(sid)
            day = DAYS[0]
            existing = [s for s in s_secs if s.day == day]
            current_units = sum(course_by_id[s.course_id].units for s in existing)
            occupied = [(s.start_hour, s.end_hour) for s in existing]
            taken_courses = {s.course_id for s in s_secs}
            relocated: list[tuple[Section, int, int, str]] = []

            for cand in schedule.sections:
                if sid in cand.student_ids:
                    continue
                if cand.course_id in taken_courses or not student_has_prereqs(student, cand.course_id):
                    continue
                if cand.day == day and section_has_capacity(cand, 1):
                    if not any(_times_overlap(cand.start_hour, cand.end_hour, os_, oe) for os_, oe in occupied):
                        relocated.append((cand, cand.start_hour, cand.end_hour, cand.room_id))
                        occupied.append((cand.start_hour, cand.end_hour))
                        taken_courses.add(cand.course_id)
                        current_units += course_by_id[cand.course_id].units
                        if current_units > MAX_DAILY_UNITS:
                            break
                        continue
                if cand.section_id in locked_sections:
                    continue
                dur = cand.end_hour - cand.start_hour
                for start_h in HOURS:
                    end_h = start_h + dur
                    if end_h > 18:
                        continue
                    if any(_times_overlap(start_h, end_h, os_, oe) for os_, oe in occupied):
                        continue
                    if not inst_is_free(cand.instructor_id, day, start_h, end_h, cand.section_id):
                        continue
                    if not students_are_free(cand.student_ids, day, start_h, end_h, cand.section_id):
                        continue
                    free_room = find_free_room(
                        course_by_id[cand.course_id],
                        len(cand.student_ids) + 1,
                        day,
                        start_h,
                        end_h,
                        cand.section_id,
                    )
                    if free_room is None:
                        continue
                    relocated.append((cand, start_h, end_h, free_room.room_id))
                    occupied.append((start_h, end_h))
                    taken_courses.add(cand.course_id)
                    current_units += course_by_id[cand.course_id].units
                    break
                if current_units > MAX_DAILY_UNITS:
                    break

            if current_units > MAX_DAILY_UNITS:
                for cand, start_h, end_h, room_id in relocated:
                    cand.day = day
                    cand.start_hour = start_h
                    cand.end_hour = end_h
                    cand.room_id = room_id
                    cand.student_ids.append(sid)
                    cand.student_ids.sort()
                    locked_sections.add(cand.section_id)
                locked_students.add(sid)
                all_day_secs = sorted([s.section_id for s in existing] + [c.section_id for c, _, _, _ in relocated])
                errors.append(
                    GroundTruthError(
                        error_id=next_error_id(),
                        severity="soft",
                        category="excessive_daily_units",
                        semester_id=sem_id,
                        entity_id=sid,
                        section_ids=all_day_secs,
                        details=f"Student {sid} has {current_units} units on {day} (> {MAX_DAILY_UNITS}).",
                    )
                )
                injected += 1
                break

    return errors


def _count_hard_errors(schedule: SemesterSchedule) -> int:
    """Internal sanity checker to guarantee clean schedules have 0 hard errors."""
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    student_by_id = {s.student_id: s for s in schedule.students}

    count = 0
    for i, sec_a in enumerate(schedule.sections):
        room_a = room_by_id[sec_a.room_id]
        course_a = course_by_id[sec_a.course_id]
        if len(sec_a.student_ids) > room_a.capacity:
            count += 1
        if course_a.requires_lab and not room_a.is_lab:
            count += 1
        for sid in sec_a.student_ids:
            completed = set(student_by_id[sid].completed_courses)
            if any(p not in completed for p in course_a.prereqs):
                count += 1
        for sec_b in schedule.sections[i + 1 :]:
            if sec_a.day != sec_b.day or not _times_overlap(sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour):
                continue
            if sec_a.room_id == sec_b.room_id:
                count += 1
            if sec_a.instructor_id == sec_b.instructor_id:
                count += 1
            shared = set(sec_a.student_ids).intersection(sec_b.student_ids)
            count += len(shared)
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

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    courses = _build_courses()
    rooms = _build_rooms(num_students)
    instructors = _build_instructors(num_students)
    base_students = _build_students(num_students, irregular_ratio, courses, rng)

    clean_semesters: list[SemesterSchedule] = []
    for sem_idx in range(num_semesters):
        semester_id = sem_idx + 1
        sem_students = copy.deepcopy(base_students)
        clean_sem = _generate_clean_semester(
            semester_id=semester_id,
            sem_idx=sem_idx,
            courses=courses,
            rooms=rooms,
            instructors=instructors,
            students=sem_students,
            rng=rng,
            np_rng=np_rng,
        )
        hard_count = _count_hard_errors(clean_sem)
        if hard_count != 0:
            raise RuntimeError(
                f"Clean semester {semester_id} has {hard_count} hard errors; expected 0."
            )
        clean_semesters.append(clean_sem)

    dirty_semesters = copy.deepcopy(clean_semesters)
    ground_truth_errors: list[GroundTruthError] = []
    error_counter = [1]

    for idx, dirty_sem in enumerate(dirty_semesters):
        is_latest = idx == len(dirty_semesters) - 1
        sem_errors = _inject_errors_into_semester(
            dirty_sem,
            rng=rng,
            error_counter=error_counter,
            full_suite=is_latest,
        )
        ground_truth_errors.extend(sem_errors)
        # Recompute outcomes on dirty semester so conflicts feed into ML risk signal.
        dirty_sem.student_outcomes = _compute_student_outcomes(dirty_sem, np_rng)

    # Verify all 9 categories exist in the latest semester ground truth.
    latest_sem_id = dirty_semesters[-1].semester_id
    latest_categories = {
        e.category for e in ground_truth_errors if e.semester_id == latest_sem_id
    }
    expected_categories = set(HARD_ERROR_TYPES) | set(SOFT_ERROR_TYPES)
    missing_categories = expected_categories - latest_categories
    if missing_categories:
        raise RuntimeError(
            f"Missing injected error categories in latest semester {latest_sem_id}: {sorted(missing_categories)}"
        )

    return DatasetBundle(
        seed=seed,
        clean_semesters=clean_semesters,
        dirty_semesters=dirty_semesters,
        ground_truth_errors=ground_truth_errors,
    )


def save_dataset(bundle: DatasetBundle, data_dir: str | Path = "data") -> dict[str, Path]:
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_path = out_dir / "clean_schedule.json"
    dirty_path = out_dir / "dirty_schedule.json"
    errors_path = out_dir / "ground_truth_errors.json"

    clean_payload: dict[str, Any] = {
        "seed": int(bundle.seed),
        "semesters": [s.to_dict() for s in bundle.clean_semesters],
    }
    dirty_payload: dict[str, Any] = {
        "seed": int(bundle.seed),
        "semesters": [s.to_dict() for s in bundle.dirty_semesters],
    }
    errors_payload: dict[str, Any] = {
        "seed": int(bundle.seed),
        "errors": [e.to_dict() for e in bundle.ground_truth_errors],
    }

    clean_path.write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")
    dirty_path.write_text(json.dumps(dirty_payload, indent=2) + "\n", encoding="utf-8")
    errors_path.write_text(json.dumps(errors_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "clean_schedule": clean_path,
        "dirty_schedule": dirty_path,
        "ground_truth_errors": errors_path,
    }


def load_dataset(data_dir: str | Path = "data") -> DatasetBundle:
    in_dir = Path(data_dir)
    clean_payload = json.loads((in_dir / "clean_schedule.json").read_text(encoding="utf-8"))
    dirty_payload = json.loads((in_dir / "dirty_schedule.json").read_text(encoding="utf-8"))
    errors_payload = json.loads((in_dir / "ground_truth_errors.json").read_text(encoding="utf-8"))

    return DatasetBundle(
        seed=int(clean_payload["seed"]),
        clean_semesters=[SemesterSchedule.from_dict(s) for s in clean_payload["semesters"]],
        dirty_semesters=[SemesterSchedule.from_dict(s) for s in dirty_payload["semesters"]],
        ground_truth_errors=[GroundTruthError.from_dict(e) for e in errors_payload["errors"]],
    )


def main() -> None:
    bundle = generate_dataset()
    paths = save_dataset(bundle, "data")
    print(
        f"Generated dataset (seed={bundle.seed}, semesters={len(bundle.clean_semesters)}, "
        f"errors={len(bundle.ground_truth_errors)}) -> {paths['ground_truth_errors'].parent}"
    )


if __name__ == "__main__":
    main()

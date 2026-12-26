from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.models import (
    DAYS, GroundTruthError, HARD_ERROR_TYPES, HOURS, MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS, MAX_GAP_HOURS, SOFT_ERROR_TYPES, Section, SemesterSchedule, hours_overlap,
)

ALL_ERROR_TYPES: tuple[str, ...] = HARD_ERROR_TYPES + SOFT_ERROR_TYPES
ErrorKey = tuple[int, str, str, tuple[str, ...]]


@dataclass
class DetectedError:
    severity: str
    category: str
    semester_id: int
    entity_id: str
    section_ids: list[str]
    details: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity, "category": self.category,
            "semester_id": int(self.semester_id), "entity_id": self.entity_id,
            "section_ids": sorted(self.section_ids), "details": self.details,
        }

    def key(self) -> ErrorKey:
        return _error_key(self)


def _error_key(err: DetectedError | GroundTruthError) -> ErrorKey:
    return (int(err.semester_id), err.category, err.entity_id, tuple(sorted(err.section_ids)))


def _score_sets(det: set[ErrorKey], gt: set[ErrorKey]) -> dict[str, Any]:
    tp, fp, fn = len(det & gt), len(det - gt), len(gt - det)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _sections_by_student_day(sections: list[Section]) -> dict[str, dict[str, list[Section]]]:
    grouped: dict[str, dict[str, list[Section]]] = {}
    for sec in sections:
        for sid in set(sec.student_ids):
            grouped.setdefault(sid, {}).setdefault(sec.day, []).append(sec)
    for by_day in grouped.values():
        for day_secs in by_day.values():
            day_secs.sort(key=lambda s: (s.start_hour, s.end_hour, s.section_id))
    return grouped


def check_schedule(schedule: SemesterSchedule) -> list[DetectedError]:
    """Detect all hard and soft constraint violations in a single semester schedule."""
    sem_id = int(schedule.semester_id)
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    instructor_by_id = {i.instructor_id: i for i in schedule.instructors}
    student_by_id = {s.student_id: s for s in schedule.students}

    errors: list[DetectedError] = []
    seen: set[ErrorKey] = set()

    def record(severity: str, category: str, entity_id: str, section_ids: list[str], details: str) -> None:
        err = DetectedError(severity, category, sem_id, entity_id, sorted(section_ids), details)
        err_key = err.key()
        if err_key not in seen:
            seen.add(err_key)
            errors.append(err)

    # 1. Per-section hard constraints.
    for sec in schedule.sections:
        course = course_by_id.get(sec.course_id)
        room = room_by_id.get(sec.room_id)
        sid_list = [sec.section_id]
        unique_sids = sorted(set(sec.student_ids))

        if room is not None and len(unique_sids) > room.capacity:
            record(
                "hard", "room_under_capacity", room.room_id, sid_list,
                f"Section {sec.section_id} has {len(unique_sids)} students in room {room.room_id} (capacity {room.capacity}).",
            )
        if course is not None and room is not None and course.requires_lab and not room.is_lab:
            record(
                "hard", "lab_in_non_lab_room", sec.section_id, sid_list,
                f"Lab course {course.course_id} section {sec.section_id} placed in non-lab room {room.room_id}.",
            )
        if not sec.instructor_id:
            record("hard", "inactive_instructor", sec.section_id, sid_list, f"Section {sec.section_id} has no assigned instructor.")
        elif (inst := instructor_by_id.get(sec.instructor_id)) is None or not inst.is_active:
            reason = "references unknown" if inst is None else "is assigned to inactive"
            record("hard", "inactive_instructor", sec.instructor_id, sid_list, f"Section {sec.section_id} {reason} instructor {sec.instructor_id}.")

        for sid in unique_sids:
            student = student_by_id.get(sid)
            if student is None:
                continue
            if student.is_dropped:
                record("hard", "dropped_student_enrolled", sid, sid_list, f"Dropped student {sid} is enrolled in section {sec.section_id}.")
            if course is not None and course.prereqs:
                completed = set(student.completed_courses)
                missing = [p for p in course.prereqs if p not in completed]
                if missing:
                    record(
                        "hard", "missing_prerequisite", sid, sid_list,
                        f"Student {sid} enrolled in {sec.section_id} ({course.course_id}) missing prereqs {missing}.",
                    )

    # 2. Pairwise hard constraints: room, instructor, and student time overlaps.
    sections = schedule.sections
    for i, sec_a in enumerate(sections):
        students_a = set(sec_a.student_ids)
        for sec_b in sections[i + 1 :]:
            if sec_a.day != sec_b.day or not hours_overlap(sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour):
                continue
            pair = [sec_a.section_id, sec_b.section_id]
            if sec_a.room_id == sec_b.room_id:
                record("hard", "room_time_overlap", sec_a.room_id, pair, f"Room {sec_a.room_id} double-booked for {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.")
            if sec_a.instructor_id and sec_a.instructor_id == sec_b.instructor_id:
                record("hard", "instructor_time_overlap", sec_a.instructor_id, pair, f"Instructor {sec_a.instructor_id} double-booked for {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.")
            for sid in sorted(students_a.intersection(sec_b.student_ids)):
                record("hard", "student_time_overlap", sid, pair, f"Student {sid} overlaps between {sec_a.section_id} and {sec_b.section_id} on {sec_a.day}.")

    # 3. Per-student, per-day soft constraints.
    grouped = _sections_by_student_day(sections)
    for sid in sorted(grouped):
        for day, day_secs in sorted(grouped[sid].items()):
            day_units = sum(course_by_id[s.course_id].units for s in day_secs if s.course_id in course_by_id)
            if day_units > MAX_DAILY_UNITS:
                record(
                    "soft", "excessive_daily_units", sid, [s.section_id for s in day_secs],
                    f"Student {sid} has {day_units} units on {day} (> {MAX_DAILY_UNITS}).",
                )
            for prev_sec, next_sec in zip(day_secs, day_secs[1:]):
                gap = next_sec.start_hour - prev_sec.end_hour
                pair = [prev_sec.section_id, next_sec.section_id]
                if gap >= MAX_GAP_HOURS:
                    record("soft", "long_empty_gap", sid, pair, f"Student {sid} has a {gap}-hour gap between {prev_sec.section_id} and {next_sec.section_id} on {day}.")
                elif gap == 0:
                    room_a, room_b = room_by_id.get(prev_sec.room_id), room_by_id.get(next_sec.room_id)
                    if room_a is not None and room_b is not None:
                        dist = room_a.distance_to(room_b)
                        if dist > MAX_BACK_TO_BACK_DIST:
                            record(
                                "soft", "far_apart_back_to_back", sid, pair,
                                f"Student {sid} has back-to-back classes {prev_sec.section_id} ({room_a.room_id}) and {next_sec.section_id} ({room_b.room_id}) on {day} (distance {dist:.1f} > {MAX_BACK_TO_BACK_DIST}).",
                            )

    return errors


def check_semesters(semesters: list[SemesterSchedule]) -> list[DetectedError]:
    return [err for schedule in semesters for err in check_schedule(schedule)]


def summarize_schedule_metrics(schedule: SemesterSchedule) -> dict[str, Any]:
    """Compute summary error counts, gap statistics, and room utilization for a semester."""
    detected = check_schedule(schedule)
    counts_by_category: dict[str, int] = {cat: 0 for cat in ALL_ERROR_TYPES}
    for err in detected:
        counts_by_category[err.category] = counts_by_category.get(err.category, 0) + 1

    daily_gaps = [
        sum(max(0, b.start_hour - a.end_hour) for a, b in zip(day_secs, day_secs[1:]))
        for by_day in _sections_by_student_day(schedule.sections).values()
        for day_secs in by_day.values()
        if len(day_secs) >= 2
    ]
    occupied = {(sec.room_id, sec.day, h) for sec in schedule.sections for h in range(sec.start_hour, sec.end_hour)}
    total_available = len(schedule.rooms) * len(DAYS) * len(HOURS)

    return {
        "hard_error_count": sum(1 for err in detected if err.severity == "hard"),
        "soft_error_count": sum(1 for err in detected if err.severity == "soft"),
        "counts_by_category": counts_by_category,
        "avg_gap_hours": float(sum(daily_gaps) / len(daily_gaps)) if daily_gaps else 0.0,
        "overloaded_student_days": counts_by_category["excessive_daily_units"],
        "far_back_to_back_count": counts_by_category["far_apart_back_to_back"],
        "room_utilization": float(len(occupied) / total_available) if total_available > 0 else 0.0,
    }


def evaluate_against_ground_truth(
    detected: list[DetectedError], ground_truth: list[GroundTruthError],
) -> dict[str, Any]:
    """Evaluate detected errors against ground truth using canonical error keys."""
    hard = _score_sets(
        {e.key() for e in detected if e.severity == "hard"},
        {_error_key(e) for e in ground_truth if e.severity == "hard"},
    )
    overall = _score_sets({e.key() for e in detected}, {_error_key(e) for e in ground_truth})
    per_category = {
        cat: _score_sets(
            {e.key() for e in detected if e.category == cat},
            {_error_key(e) for e in ground_truth if e.category == cat},
        )
        for cat in ALL_ERROR_TYPES
    }
    return {
        "hard_recall": hard["recall"],
        "hard_precision": hard["precision"],
        "overall_precision": overall["precision"],
        "overall_recall": overall["recall"],
        "overall_f1": overall["f1"],
        "per_category": per_category,
    }

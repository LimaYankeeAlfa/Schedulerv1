from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.models import (
    DAYS,
    GroundTruthError,
    HARD_ERROR_TYPES,
    HOURS,
    MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS,
    MAX_GAP_HOURS,
    SOFT_ERROR_TYPES,
    Section,
    SemesterSchedule,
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
            "severity": self.severity,
            "category": self.category,
            "semester_id": int(self.semester_id),
            "entity_id": self.entity_id,
            "section_ids": sorted(self.section_ids),
            "details": self.details,
        }

    def key(self) -> ErrorKey:
        return (
            int(self.semester_id),
            self.category,
            self.entity_id,
            tuple(sorted(self.section_ids)),
        )


def _times_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _gt_key(err: GroundTruthError) -> ErrorKey:
    return (
        int(err.semester_id),
        err.category,
        err.entity_id,
        tuple(sorted(err.section_ids)),
    )


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def check_schedule(schedule: SemesterSchedule) -> list[DetectedError]:
    """Detect all hard and soft constraint violations in a single semester schedule."""
    sem_id = int(schedule.semester_id)
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    instructor_by_id = {i.instructor_id: i for i in schedule.instructors}
    student_by_id = {s.student_id: s for s in schedule.students}

    errors: list[DetectedError] = []
    seen: set[ErrorKey] = set()

    def record(
        severity: str,
        category: str,
        entity_id: str,
        section_ids: list[str],
        details: str,
    ) -> None:
        sorted_sids = sorted(section_ids)
        err = DetectedError(
            severity=severity,
            category=category,
            semester_id=sem_id,
            entity_id=entity_id,
            section_ids=sorted_sids,
            details=details,
        )
        err_key = err.key()
        if err_key not in seen:
            seen.add(err_key)
            errors.append(err)

    # 1. Per-section hard constraints: capacity, lab room, prerequisites.
    for sec in schedule.sections:
        course = course_by_id[sec.course_id]
        room = room_by_id[sec.room_id]

        if len(sec.student_ids) > room.capacity:
            record(
                severity="hard",
                category="room_under_capacity",
                entity_id=room.room_id,
                section_ids=[sec.section_id],
                details=(
                    f"Section {sec.section_id} has {len(sec.student_ids)} students "
                    f"in room {room.room_id} (capacity {room.capacity})."
                ),
            )

        if course.requires_lab and not room.is_lab:
            record(
                severity="hard",
                category="lab_in_non_lab_room",
                entity_id=sec.section_id,
                section_ids=[sec.section_id],
                details=(
                    f"Lab course {course.course_id} section {sec.section_id} "
                    f"placed in non-lab room {room.room_id}."
                ),
            )

        if not sec.instructor_id:
            record(
                severity="hard",
                category="inactive_instructor",
                entity_id=sec.section_id,
                section_ids=[sec.section_id],
                details=f"Section {sec.section_id} has no assigned instructor.",
            )
        elif sec.instructor_id not in instructor_by_id:
            record(
                severity="hard",
                category="inactive_instructor",
                entity_id=sec.instructor_id,
                section_ids=[sec.section_id],
                details=(
                    f"Section {sec.section_id} references unknown instructor "
                    f"{sec.instructor_id}."
                ),
            )
        elif not instructor_by_id[sec.instructor_id].is_active:
            record(
                severity="hard",
                category="inactive_instructor",
                entity_id=sec.instructor_id,
                section_ids=[sec.section_id],
                details=(
                    f"Section {sec.section_id} is assigned to inactive instructor "
                    f"{sec.instructor_id}."
                ),
            )

        for sid in sorted(set(sec.student_ids)):
            student = student_by_id.get(sid)
            if student is not None and student.is_dropped:
                record(
                    severity="hard",
                    category="dropped_student_enrolled",
                    entity_id=sid,
                    section_ids=[sec.section_id],
                    details=(
                        f"Dropped student {sid} is enrolled in section {sec.section_id}."
                    ),
                )

        if course.prereqs:
            for sid in sorted(set(sec.student_ids)):
                student = student_by_id.get(sid)
                if student is None:
                    continue
                completed = set(student.completed_courses)
                missing = [p for p in course.prereqs if p not in completed]
                if missing:
                    record(
                        severity="hard",
                        category="missing_prerequisite",
                        entity_id=sid,
                        section_ids=[sec.section_id],
                        details=(
                            f"Student {sid} enrolled in {sec.section_id} ({course.course_id}) "
                            f"missing prereqs {missing}."
                        ),
                    )

    # 2. Pairwise hard constraints: room, instructor, and student time overlaps.
    sections = schedule.sections
    for i, sec_a in enumerate(sections):
        students_a = set(sec_a.student_ids)
        for sec_b in sections[i + 1 :]:
            if sec_a.day != sec_b.day:
                continue
            if not _times_overlap(sec_a.start_hour, sec_a.end_hour, sec_b.start_hour, sec_b.end_hour):
                continue

            pair = [sec_a.section_id, sec_b.section_id]

            if sec_a.room_id == sec_b.room_id:
                record(
                    severity="hard",
                    category="room_time_overlap",
                    entity_id=sec_a.room_id,
                    section_ids=pair,
                    details=(
                        f"Room {sec_a.room_id} double-booked for "
                        f"{sec_a.section_id} and {sec_b.section_id} on {sec_a.day}."
                    ),
                )

            if sec_a.instructor_id and sec_a.instructor_id == sec_b.instructor_id:
                record(
                    severity="hard",
                    category="instructor_time_overlap",
                    entity_id=sec_a.instructor_id,
                    section_ids=pair,
                    details=(
                        f"Instructor {sec_a.instructor_id} double-booked for "
                        f"{sec_a.section_id} and {sec_b.section_id} on {sec_a.day}."
                    ),
                )

            shared_students = sorted(students_a.intersection(sec_b.student_ids))
            for sid in shared_students:
                record(
                    severity="hard",
                    category="student_time_overlap",
                    entity_id=sid,
                    section_ids=pair,
                    details=(
                        f"Student {sid} overlaps between "
                        f"{sec_a.section_id} and {sec_b.section_id} on {sec_a.day}."
                    ),
                )

    # 3. Per-student, per-day soft constraints: excessive units, long gaps, far back-to-back.
    sections_by_student: dict[str, list[Section]] = {}
    for sec in sections:
        for sid in set(sec.student_ids):
            sections_by_student.setdefault(sid, []).append(sec)

    for sid in sorted(sections_by_student):
        by_day: dict[str, list[Section]] = {}
        for sec in sections_by_student[sid]:
            by_day.setdefault(sec.day, []).append(sec)

        for day in sorted(by_day):
            day_secs = sorted(by_day[day], key=lambda s: (s.start_hour, s.end_hour, s.section_id))

            day_units = sum(course_by_id[s.course_id].units for s in day_secs)
            if day_units > MAX_DAILY_UNITS:
                record(
                    severity="soft",
                    category="excessive_daily_units",
                    entity_id=sid,
                    section_ids=[s.section_id for s in day_secs],
                    details=f"Student {sid} has {day_units} units on {day} (> {MAX_DAILY_UNITS}).",
                )

            for idx in range(len(day_secs) - 1):
                prev_sec = day_secs[idx]
                next_sec = day_secs[idx + 1]
                gap = next_sec.start_hour - prev_sec.end_hour

                if gap >= MAX_GAP_HOURS:
                    record(
                        severity="soft",
                        category="long_empty_gap",
                        entity_id=sid,
                        section_ids=[prev_sec.section_id, next_sec.section_id],
                        details=(
                            f"Student {sid} has a {gap}-hour gap between "
                            f"{prev_sec.section_id} and {next_sec.section_id} on {day}."
                        ),
                    )
                elif gap == 0:
                    room_a = room_by_id[prev_sec.room_id]
                    room_b = room_by_id[next_sec.room_id]
                    dist = room_a.distance_to(room_b)
                    if dist > MAX_BACK_TO_BACK_DIST:
                        record(
                            severity="soft",
                            category="far_apart_back_to_back",
                            entity_id=sid,
                            section_ids=[prev_sec.section_id, next_sec.section_id],
                            details=(
                                f"Student {sid} has back-to-back classes "
                                f"{prev_sec.section_id} ({room_a.room_id}) and "
                                f"{next_sec.section_id} ({room_b.room_id}) on {day} "
                                f"(distance {dist:.1f} > {MAX_BACK_TO_BACK_DIST})."
                            ),
                        )

    return errors


def check_semesters(semesters: list[SemesterSchedule]) -> list[DetectedError]:
    """Run check_schedule across a list of semesters."""
    all_errors: list[DetectedError] = []
    for schedule in semesters:
        all_errors.extend(check_schedule(schedule))
    return all_errors


def summarize_schedule_metrics(schedule: SemesterSchedule) -> dict[str, Any]:
    """Compute summary error counts, gap statistics, and room utilization for a semester."""
    detected = check_schedule(schedule)
    counts_by_category: dict[str, int] = {cat: 0 for cat in ALL_ERROR_TYPES}
    for err in detected:
        counts_by_category[err.category] = counts_by_category.get(err.category, 0) + 1

    hard_error_count = sum(1 for err in detected if err.severity == "hard")
    soft_error_count = sum(1 for err in detected if err.severity == "soft")

    sections_by_student: dict[str, list[Section]] = {}
    for sec in schedule.sections:
        for sid in set(sec.student_ids):
            sections_by_student.setdefault(sid, []).append(sec)

    daily_gaps: list[int] = []
    for s_secs in sections_by_student.values():
        by_day: dict[str, list[Section]] = {}
        for sec in s_secs:
            by_day.setdefault(sec.day, []).append(sec)
        for day_secs in by_day.values():
            if len(day_secs) < 2:
                continue
            ordered = sorted(day_secs, key=lambda s: (s.start_hour, s.end_hour, s.section_id))
            total_gap = sum(
                max(0, ordered[i + 1].start_hour - ordered[i].end_hour)
                for i in range(len(ordered) - 1)
            )
            daily_gaps.append(total_gap)

    avg_gap_hours = (sum(daily_gaps) / len(daily_gaps)) if daily_gaps else 0.0

    occupied_room_hours: set[tuple[str, str, int]] = set()
    for sec in schedule.sections:
        for hour in range(sec.start_hour, sec.end_hour):
            occupied_room_hours.add((sec.room_id, sec.day, hour))

    total_available_room_hours = len(schedule.rooms) * len(DAYS) * len(HOURS)
    room_utilization = (
        len(occupied_room_hours) / total_available_room_hours
        if total_available_room_hours > 0
        else 0.0
    )

    return {
        "hard_error_count": hard_error_count,
        "soft_error_count": soft_error_count,
        "counts_by_category": counts_by_category,
        "avg_gap_hours": float(avg_gap_hours),
        "overloaded_student_days": counts_by_category["excessive_daily_units"],
        "far_back_to_back_count": counts_by_category["far_apart_back_to_back"],
        "room_utilization": float(room_utilization),
    }


def evaluate_against_ground_truth(
    detected: list[DetectedError],
    ground_truth: list[GroundTruthError],
) -> dict[str, Any]:
    """Evaluate detected errors against ground truth using canonical error keys."""
    det_keys = {e.key() for e in detected}
    gt_keys = {_gt_key(e) for e in ground_truth}

    hard_det_keys = {e.key() for e in detected if e.severity == "hard"}
    hard_gt_keys = {_gt_key(e) for e in ground_truth if e.severity == "hard"}

    hard_tp = len(hard_det_keys & hard_gt_keys)
    hard_fp = len(hard_det_keys - hard_gt_keys)
    hard_fn = len(hard_gt_keys - hard_det_keys)
    hard_precision, hard_recall, _ = _compute_prf(hard_tp, hard_fp, hard_fn)

    overall_tp = len(det_keys & gt_keys)
    overall_fp = len(det_keys - gt_keys)
    overall_fn = len(gt_keys - det_keys)
    overall_precision, overall_recall, overall_f1 = _compute_prf(
        overall_tp, overall_fp, overall_fn
    )

    per_category: dict[str, dict[str, Any]] = {}
    for cat in ALL_ERROR_TYPES:
        cat_det = {e.key() for e in detected if e.category == cat}
        cat_gt = {_gt_key(e) for e in ground_truth if e.category == cat}
        tp = len(cat_det & cat_gt)
        fp = len(cat_det - cat_gt)
        fn = len(cat_gt - cat_det)
        precision, recall, f1 = _compute_prf(tp, fp, fn)
        per_category[cat] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return {
        "hard_recall": hard_recall,
        "hard_precision": hard_precision,
        "overall_precision": overall_precision,
        "overall_recall": overall_recall,
        "overall_f1": overall_f1,
        "per_category": per_category,
    }

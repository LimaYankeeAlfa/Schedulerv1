from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from src.checker import check_schedule
from src.models import (
    Course,
    DISRUPTION_HARD_ERROR_TYPES,
    HARD_ERROR_TYPES,
    Instructor,
    Room,
    SOFT_ERROR_TYPES,
    Section,
    SemesterSchedule,
    Student,
)

ALL_CATALOG_ERROR_TYPES: tuple[str, ...] = (
    HARD_ERROR_TYPES + DISRUPTION_HARD_ERROR_TYPES + SOFT_ERROR_TYPES
)

URGENT_SEVERITY_LABEL: str = "Urgent (Must Fix)"
ADVISORY_SEVERITY_LABEL: str = "Advisory (Comfort)"

PLAIN_ERROR_CATALOG: dict[str, dict[str, str]] = {
    "room_time_overlap": {
        "title": "Room Double-Booked",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Move one of the overlapping classes to an open room or a different time slot.",
    },
    "instructor_time_overlap": {
        "title": "Teacher Double-Booked",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Reschedule one of the overlapping classes or assign another active teacher.",
    },
    "student_time_overlap": {
        "title": "Student Double-Booked",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Move one of the conflicting classes to another time so students can attend both.",
    },
    "room_under_capacity": {
        "title": "Room Too Small for Class",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Move this class to a larger room that has enough seats for all enrolled students.",
    },
    "lab_in_non_lab_room": {
        "title": "Lab Class in Regular Room",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Move this lab class into a designated laboratory room.",
    },
    "missing_prerequisite": {
        "title": "Student Missing Prerequisite",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Remove the student from this class until they complete the required prerequisite course.",
    },
    "inactive_instructor": {
        "title": "Class Has No Active Teacher",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Assign an active teacher to this class, or hire a replacement if none are available.",
    },
    "dropped_student_enrolled": {
        "title": "Dropped Student Still on Roster",
        "severity_label": URGENT_SEVERITY_LABEL,
        "how_to_fix": "Remove the dropped student from the class roster to free up the seat.",
    },
    "long_empty_gap": {
        "title": "Long Empty Wait Between Classes",
        "severity_label": ADVISORY_SEVERITY_LABEL,
        "how_to_fix": "Move one class closer to the student's other classes to shorten their daily wait.",
    },
    "far_apart_back_to_back": {
        "title": "Back-to-Back Classes Too Far Apart",
        "severity_label": ADVISORY_SEVERITY_LABEL,
        "how_to_fix": "Move one of the back-to-back classes to a closer room or add a break between them.",
    },
    "excessive_daily_units": {
        "title": "Too Many Units in One Day",
        "severity_label": ADVISORY_SEVERITY_LABEL,
        "how_to_fix": "Move one of the student's classes to a lighter day to balance their workload.",
    },
}

PLAIN_METRIC_LABELS: dict[str, str] = {
    "hard_error_count": "Urgent Problems",
    "soft_error_count": "Minor Comfort Warnings",
    "avg_gap_hours": "Average Student Wait (hours)",
    "overloaded_student_days": "Heavy Student Days",
    "far_back_to_back_count": "Far Back-to-Back Walks",
    "room_utilization": "Room Space Used",
}

PLAIN_ERROR_COLUMNS: list[str] = [
    "Urgency",
    "Problem",
    "Affected",
    "Classes",
    "What Happened",
    "How to Fix",
]

_CATEGORY_COUNT_NOUNS: dict[str, tuple[str, str]] = {
    "inactive_instructor": ("class", "classes"),
    "room_under_capacity": ("class", "classes"),
    "lab_in_non_lab_room": ("class", "classes"),
    "room_time_overlap": ("conflict", "conflicts"),
    "instructor_time_overlap": ("conflict", "conflicts"),
    "student_time_overlap": ("conflict", "conflicts"),
    "dropped_student_enrolled": ("student enrollment", "student enrollments"),
    "missing_prerequisite": ("student enrollment", "student enrollments"),
    "long_empty_gap": ("student warning", "student warnings"),
    "far_apart_back_to_back": ("student warning", "student warnings"),
    "excessive_daily_units": ("student warning", "student warnings"),
}

ADMIN_FRIENDLY_CSS: str = """<style>
/* Senior-friendly high-contrast layout styles for Streamlit (light & dark compatible) */
html, body, [class*="css"], .stMarkdown, .stMarkdown p, .stText, label, .stSelectbox label, .stTextInput label, .stNumberInput label, .stRadio label, .stCheckbox label {
    font-size: 16px !important;
    line-height: 1.5 !important;
}

.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    min-height: 44px !important;
    padding: 0.55rem 1.15rem !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem !important;
    padding-bottom: 4px !important;
}

.stTabs [data-baseweb="tab"] {
    min-height: 44px !important;
    padding: 0.55rem 1.05rem !important;
    font-size: 15.5px !important;
    font-weight: 600 !important;
    border-radius: 8px 8px 0 0 !important;
}

.health-card-red,
.health-card-yellow,
.health-card-green {
    border-radius: 10px;
    padding: 16px 20px;
    margin: 0 0 16px 0;
    font-size: 16px;
    line-height: 1.55;
}

.health-card-red {
    background-color: #FEF2F2;
    color: #7F1D1D;
    border: 1px solid #FCA5A5;
    border-left: 6px solid #DC2626;
}

.health-card-yellow {
    background-color: #FFFBEB;
    color: #78350F;
    border: 1px solid #FCD34D;
    border-left: 6px solid #D97706;
}

.health-card-green {
    background-color: #F0FDF4;
    color: #14532D;
    border: 1px solid #86EFAC;
    border-left: 6px solid #16A34A;
}

.health-card-red *,
.health-card-yellow *,
.health-card-green * {
    color: inherit !important;
}

.tab-guide-box {
    background-color: rgba(37, 99, 235, 0.10);
    border: 1px solid rgba(37, 99, 235, 0.30);
    border-left: 5px solid #2563EB;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 0 0 16px 0;
    font-size: 16px;
    line-height: 1.55;
}
</style>"""


def _catalog_entry(category: str, severity: str) -> dict[str, str]:
    entry = PLAIN_ERROR_CATALOG.get(category)
    if entry is not None:
        return entry
    fallback_title = category.replace("_", " ").strip().title() or "Schedule Issue"
    fallback_severity = (
        URGENT_SEVERITY_LABEL if severity == "hard" else ADVISORY_SEVERITY_LABEL
    )
    return {
        "title": fallback_title,
        "severity_label": fallback_severity,
        "how_to_fix": "Review this item and adjust the assigned room, time, teacher, or roster.",
    }


def format_hour_12h(hour: int) -> str:
    """Convert a 24-hour integer (e.g. 8..18) to a 12-hour clock label."""
    normalized = int(hour) % 24
    period = "AM" if normalized < 12 else "PM"
    display_hour = normalized % 12
    if display_hour == 0:
        display_hour = 12
    return f"{display_hour}:00 {period}"


def format_time_range_12h(start_hour: int, end_hour: int) -> str:
    """Format a start/end hour pair as a readable 12-hour range."""
    return f"{format_hour_12h(start_hour)} - {format_hour_12h(end_hour)}"


def format_section_friendly(
    sec: Section,
    course_by_id: dict[str, Course],
    room_by_id: dict[str, Room],
    instructor_by_id: dict[str, Instructor],
) -> str:
    """Format a class section into a plain-English single-line label."""
    course = course_by_id.get(sec.course_id)
    course_label = f"{sec.course_id} {course.name}" if course is not None else sec.course_id
    time_label = f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}"

    room = room_by_id.get(sec.room_id)
    room_label = f"Room {room.room_id}" if room is not None else f"Room {sec.room_id}"
    enrolled_count = len(sec.student_ids)
    seats_label = (
        f"({enrolled_count}/{room.capacity})"
        if room is not None
        else f"({enrolled_count})"
    )

    inst = instructor_by_id.get(sec.instructor_id) if sec.instructor_id else None
    teacher_label = (
        inst.name if (inst is not None and inst.is_active) else "NEEDS TEACHER"
    )

    prefix = "[LOCKED] " if sec.is_pinned else ""
    return f"{prefix}{course_label} | {time_label} | {room_label} | {teacher_label} {seats_label}"


def format_student_friendly(student: Student) -> str:
    """Format a student record for plain-English dropdowns and tables."""
    standing = "Irregular" if student.is_irregular else "Regular"
    status = "DROPPED" if student.is_dropped else "Active"
    return f"{student.student_id} | Year {student.year_level} | {standing} | {status}"


def format_instructor_friendly(inst: Instructor, class_count: int = 0) -> str:
    """Format a teacher record with load and active/laid-off status."""
    count = int(class_count)
    unit = "class" if count == 1 else "classes"
    status = "Active" if inst.is_active else "LAID OFF"
    return f"{inst.name} ({inst.department}) — {count} {unit} [{status}]"


def format_room_friendly(room: Room) -> str:
    """Format a room record with building, floor, type, and seating capacity."""
    room_kind = "Lab" if room.is_lab else "Classroom"
    return f"{room.room_id} ({room.building}, Floor {room.floor}, {room_kind}, Seats {room.capacity})"


def format_risk_band(risk_score: float) -> str:
    """Map a 0..1 risk probability score to a plain-English priority label."""
    score = float(risk_score)
    if score >= 0.65:
        return "High Priority (Check Soon)"
    if score >= 0.40:
        return "Watch"
    return "Low Risk"


def build_schedule_health_banner(schedule: SemesterSchedule) -> dict[str, Any]:
    """Compute traffic-light status and plain-English guidance for a semester schedule."""
    errors = check_schedule(schedule)
    urgent_errors = [err for err in errors if err.severity == "hard"]
    advisory_errors = [err for err in errors if err.severity != "hard"]
    urgent_count = len(urgent_errors)
    advisory_count = len(advisory_errors)

    grouped_counts: Counter[tuple[int, str]] = Counter(
        (0 if err.severity == "hard" else 1, err.category) for err in errors
    )
    issue_bullets: list[str] = []
    sorted_groups = sorted(
        grouped_counts.items(),
        key=lambda item: (
            item[0][0],
            -item[1],
            _catalog_entry(item[0][1], "hard" if item[0][0] == 0 else "soft")["title"],
        ),
    )
    for (severity_rank, category), count in sorted_groups:
        severity = "hard" if severity_rank == 0 else "soft"
        title = _catalog_entry(category, severity)["title"]
        singular, plural = _CATEGORY_COUNT_NOUNS.get(category, ("issue", "issues"))
        noun = singular if count == 1 else plural
        issue_bullets.append(f"{count} {noun}: {title}")

    if urgent_count > 0:
        level = "red"
        problem_word = "Problem" if urgent_count == 1 else "Problems"
        headline = f"Action Needed: {urgent_count} Urgent Schedule {problem_word}"
        verb = "is" if urgent_count == 1 else "are"
        lower_problem = "problem" if urgent_count == 1 else "problems"
        if advisory_count > 0:
            warn_word = "warning" if advisory_count == 1 else "warnings"
            summary = (
                f"There {verb} {urgent_count} urgent {lower_problem} to fix before publishing, "
                f"plus {advisory_count} minor comfort {warn_word}."
            )
        else:
            summary = (
                f"There {verb} {urgent_count} urgent {lower_problem} to fix before publishing."
            )
        recommended_action = (
            "Click 'Fix All Problems Automatically' above to resolve all urgent issues safely."
        )
    elif advisory_count > 0:
        level = "yellow"
        warn_title = "Warning" if advisory_count == 1 else "Warnings"
        warn_lower = "warning" if advisory_count == 1 else "warnings"
        headline = f"Almost Ready: {advisory_count} Minor Comfort {warn_title}"
        summary = (
            f"All urgent conflicts are cleared, with {advisory_count} minor comfort "
            f"{warn_lower} you can optionally improve."
        )
        recommended_action = (
            "You can publish as-is, or click 'Fix All Problems Automatically' to improve student comfort."
        )
    else:
        level = "green"
        headline = "All Clear: Schedule Ready to Publish"
        summary = (
            "Every class has an active teacher, a suitable room, and a conflict-free roster "
            "with zero comfort warnings."
        )
        recommended_action = "Your schedule is ready to share with teachers and students."

    return {
        "level": level,
        "headline": headline,
        "summary": summary,
        "issue_bullets": issue_bullets,
        "recommended_action": recommended_action,
        "urgent_count": urgent_count,
        "advisory_count": advisory_count,
    }


def _format_affected_entity(
    entity_id: str,
    room_by_id: dict[str, Room],
    instructor_by_id: dict[str, Instructor],
    student_by_id: dict[str, Student],
    section_by_id: dict[str, Section],
) -> str:
    if entity_id in instructor_by_id:
        inst = instructor_by_id[entity_id]
        return f"{inst.name} ({inst.instructor_id})"
    if entity_id in room_by_id:
        return f"Room {entity_id}"
    if entity_id in student_by_id:
        return f"Student {entity_id}"
    if entity_id in section_by_id:
        sec = section_by_id[entity_id]
        return f"{sec.course_id} ({sec.section_id})"
    return entity_id


def build_plain_errors_dataframe(schedule: SemesterSchedule) -> pd.DataFrame:
    """Return all detected schedule issues in a plain-English, urgency-sorted DataFrame."""
    errors = check_schedule(schedule)
    if not errors:
        return pd.DataFrame(columns=PLAIN_ERROR_COLUMNS)

    room_by_id = {r.room_id: r for r in schedule.rooms}
    instructor_by_id = {i.instructor_id: i for i in schedule.instructors}
    student_by_id = {s.student_id: s for s in schedule.students}
    section_by_id = {sec.section_id: sec for sec in schedule.sections}

    ranked_rows: list[tuple[int, str, str, str, dict[str, str]]] = []
    for err in errors:
        entry = _catalog_entry(err.category, err.severity)
        affected = _format_affected_entity(
            err.entity_id,
            room_by_id,
            instructor_by_id,
            student_by_id,
            section_by_id,
        )
        classes_str = ", ".join(
            f"{section_by_id[sid].course_id} ({sid})" if sid in section_by_id else sid
            for sid in err.section_ids
        )
        severity_rank = 0 if err.severity == "hard" else 1
        row = {
            "Urgency": entry["severity_label"],
            "Problem": entry["title"],
            "Affected": affected,
            "Classes": classes_str,
            "What Happened": err.details,
            "How to Fix": entry["how_to_fix"],
        }
        ranked_rows.append((severity_rank, entry["title"], affected, classes_str, row))

    ranked_rows.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return pd.DataFrame([item[4] for item in ranked_rows], columns=PLAIN_ERROR_COLUMNS)


def format_clean_summary_message(
    before_hard: int,
    after_hard: int,
    before_soft: int,
    after_soft: int,
    moved_count: int,
    reassigned_count: int,
    dropped_count: int,
    unstaffable_count: int,
) -> str:
    """Build a warm, plain-English summary of automatic schedule repair results."""
    actions: list[str] = []
    if moved_count > 0:
        unit = "class" if moved_count == 1 else "classes"
        actions.append(f"moved {moved_count} {unit} to better rooms or times")
    if reassigned_count > 0:
        unit = "class" if reassigned_count == 1 else "classes"
        actions.append(f"assigned active replacement teachers to {reassigned_count} {unit}")
    if dropped_count > 0:
        unit = "enrollment" if dropped_count == 1 else "enrollments"
        actions.append(f"removed {dropped_count} dropped student {unit}")

    if actions:
        if len(actions) == 1:
            action_sentence = f"Automatic repair {actions[0]}."
        elif len(actions) == 2:
            action_sentence = f"Automatic repair {actions[0]} and {actions[1]}."
        else:
            action_sentence = (
                f"Automatic repair {', '.join(actions[:-1])}, and {actions[-1]}."
            )
    else:
        action_sentence = "Automatic repair reviewed the schedule and no class moves were needed."

    metrics_sentence = (
        f"Urgent problems went from {before_hard} to {after_hard}, and minor comfort warnings "
        f"went from {before_soft} to {after_soft}."
    )

    if unstaffable_count > 0:
        class_phrase = (
            "1 class still needs"
            if unstaffable_count == 1
            else f"{unstaffable_count} classes still need"
        )
        closing = (
            f"Heads up: {class_phrase} a new teacher hired because all teachers are currently "
            "laid off or unavailable."
        )
    elif after_hard == 0:
        closing = "All urgent schedule problems are resolved and your schedule is ready to review."
    else:
        prob_word = "problem" if after_hard == 1 else "problems"
        closing = (
            f"Please review the remaining {after_hard} urgent {prob_word} in the list below."
        )

    return f"{action_sentence} {metrics_sentence} {closing}"

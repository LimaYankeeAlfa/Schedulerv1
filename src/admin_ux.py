from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from src.checker import check_schedule
from src.models import (
    Course, DISRUPTION_HARD_ERROR_TYPES, HARD_ERROR_TYPES, Instructor,
    Room, SOFT_ERROR_TYPES, Section, SemesterSchedule, Student,
)

ALL_CATALOG_ERROR_TYPES: tuple[str, ...] = HARD_ERROR_TYPES + DISRUPTION_HARD_ERROR_TYPES + SOFT_ERROR_TYPES
URGENT_SEVERITY_LABEL: str = "Urgent (Must Fix)"
ADVISORY_SEVERITY_LABEL: str = "Advisory (Comfort)"

_ERROR_SPECS: dict[str, tuple[bool, str, str, str, str]] = {
    "room_time_overlap": (True, "Room Double-Booked", "conflict", "conflicts", "Move one of the overlapping classes to an open room or a different time slot."),
    "instructor_time_overlap": (True, "Teacher Double-Booked", "conflict", "conflicts", "Reschedule one of the overlapping classes or assign another active teacher."),
    "student_time_overlap": (True, "Student Double-Booked", "conflict", "conflicts", "Move one of the conflicting classes to another time so students can attend both."),
    "room_under_capacity": (True, "Room Too Small for Class", "class", "classes", "Move this class to a larger room that has enough seats for all enrolled students."),
    "lab_in_non_lab_room": (True, "Lab Class in Regular Room", "class", "classes", "Move this lab class into a designated laboratory room."),
    "missing_prerequisite": (True, "Student Missing Prerequisite", "student enrollment", "student enrollments", "Remove the student from this class until they complete the required prerequisite course."),
    "inactive_instructor": (True, "Class Has No Active Teacher", "class", "classes", "Assign an active teacher to this class, or hire a replacement if none are available."),
    "dropped_student_enrolled": (True, "Dropped Student Still on Roster", "student enrollment", "student enrollments", "Remove the dropped student from the class roster to free up the seat."),
    "long_empty_gap": (False, "Long Empty Wait Between Classes", "student warning", "student warnings", "Move one class closer to the student's other classes to shorten their daily wait."),
    "far_apart_back_to_back": (False, "Back-to-Back Classes Too Far Apart", "student warning", "student warnings", "Move one of the back-to-back classes to a closer room or add a break between them."),
    "excessive_daily_units": (False, "Too Many Units in One Day", "student warning", "student warnings", "Move one of the student's classes to a lighter day to balance their workload."),
}

PLAIN_ERROR_CATALOG: dict[str, dict[str, str]] = {
    cat: {"title": title, "severity_label": URGENT_SEVERITY_LABEL if urgent else ADVISORY_SEVERITY_LABEL, "how_to_fix": fix}
    for cat, (urgent, title, _s, _p, fix) in _ERROR_SPECS.items()
}
_CATEGORY_COUNT_NOUNS: dict[str, tuple[str, str]] = {
    cat: (s, p) for cat, (_u, _t, s, p, _f) in _ERROR_SPECS.items()
}
PLAIN_METRIC_LABELS: dict[str, str] = {
    "hard_error_count": "Urgent Problems",
    "soft_error_count": "Minor Comfort Warnings",
    "avg_gap_hours": "Average Student Wait (hours)",
    "overloaded_student_days": "Heavy Student Days",
    "far_back_to_back_count": "Far Back-to-Back Walks",
    "room_utilization": "Room Space Used",
}
PLAIN_ERROR_COLUMNS: list[str] = ["Urgency", "Problem", "Affected", "Classes", "What Happened", "How to Fix"]
NAV_SECTIONS: tuple[str, ...] = ("Home & Fix", "Schedules", "Campus Map", "Reports & Export")
_GUIDED_ACTION_GROUPS: tuple[tuple[dict[str, str], tuple[str, ...]], ...] = (
    ({"label": "Fix Teacher Staffing", "section": "Schedules", "submode": "Manage Teachers"}, ("inactive_instructor", "instructor_time_overlap")),
    ({"label": "Inspect Rooms on Map", "section": "Campus Map", "submode": "View Live Schedule"}, ("room_time_overlap", "room_under_capacity", "lab_in_non_lab_room")),
    ({"label": "Fix Student Rosters", "section": "Schedules", "submode": "Manage Students"}, ("student_time_overlap", "missing_prerequisite", "dropped_student_enrolled")),
    ({"label": "Review in Problems Report", "section": "Reports & Export", "submode": "Problems & Fixes"}, ("long_empty_gap", "far_apart_back_to_back", "excessive_daily_units")),
)
_GUIDED_ACTIONS_BY_CATEGORY: dict[str, dict[str, str]] = {
    cat: action for action, cats in _GUIDED_ACTION_GROUPS for cat in cats
}

ADMIN_FRIENDLY_CSS: str = """<style>
/* Institutional Navy (#1B365D), Lighter-Navy highlights (#EBF1F8 / #D6E4F2 / #3B679E), Crisp White (#FFFFFF) */
.block-container { padding-top: 1.25rem !important; padding-bottom: 2.5rem !important; }
html, body, [class*="css"], .stMarkdown, .stMarkdown p, .stText, label,
.stSelectbox label, .stTextInput label, .stNumberInput label, .stRadio label, .stCheckbox label { font-size: 16px !important; line-height: 1.55 !important; }
h1, h2, h3, section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #1B365D !important; }
section[data-testid="stSidebar"] { background: #F8FAFC !important; border-right: 1px solid #CBD5E1 !important; }
.app-navy-header { background: linear-gradient(135deg, #1B365D 0%, #0F2544 100%); color: #FFFFFF; padding: 16px 22px; border-radius: 12px; margin: 0 0 14px; border-bottom: 4px solid #3B679E; box-shadow: 0 4px 14px rgba(15, 37, 68, 0.18); }
.app-navy-header * { color: #FFFFFF !important; }
.slim-status-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px; background: #F8FAFC; color: #0F2544; border: 1px solid #D6E4F2; border-radius: 10px; padding: 10px 16px; margin: 0 0 14px; font-size: 15px; font-weight: 500; }
.slim-status-bar .status-pill { display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 999px; font-size: 14px; font-weight: 700; }
.slim-status-bar .pill-navy { background: #1B365D; color: #FFFFFF; }
.slim-status-bar .pill-red { background: #FEF2F2; color: #B91C1C; border: 1px solid #FCA5A5; }
.slim-status-bar .pill-green { background: #F0FDF4; color: #166534; border: 1px solid #86EFAC; }
div[data-testid="stRadio"] > div[role="radiogroup"] { display: flex; flex-wrap: wrap; gap: 0.5rem !important; padding: 6px !important; background: #F8FAFC !important; border: 1px solid #D6E4F2 !important; border-radius: 12px !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] > label { min-height: 44px !important; padding: 0.45rem 1.05rem !important; margin: 0 !important; border-radius: 999px !important; background: #FFFFFF !important; border: 1.5px solid #3B679E !important; color: #1B365D !important; font-weight: 600 !important; cursor: pointer !important; transition: background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover { background: #EBF1F8 !important; border-color: #1B365D !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) { background: #1B365D !important; border-color: #3B679E !important; color: #FFFFFF !important; box-shadow: 0 2px 6px rgba(27, 54, 93, 0.25) !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) * { color: #FFFFFF !important; font-weight: 700 !important; }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { min-height: 44px !important; padding: 0.55rem 1.2rem !important; font-size: 16px !important; font-weight: 600 !important; border-radius: 10px !important; background: #FFFFFF !important; color: #1B365D !important; border: 1.5px solid #3B679E !important; transition: transform 0.12s ease, box-shadow 0.15s ease, background 0.15s ease !important; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover { background: #EBF1F8 !important; border-color: #1B365D !important; box-shadow: 0 3px 10px rgba(27, 54, 93, 0.14) !important; transform: translateY(-1px); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], button[data-testid="baseButton-primary"] { background: #1B365D !important; color: #FFFFFF !important; border: 1.5px solid #1B365D !important; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover, button[data-testid="baseButton-primary"]:hover { background: #2B5082 !important; border-color: #2B5082 !important; }
.stButton > button:focus-visible, input:focus, textarea:focus { outline: 2px solid #3B679E !important; box-shadow: 0 0 0 3px #D6E4F2 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 0.45rem !important; padding: 6px !important; margin-bottom: 0.75rem !important; flex-wrap: wrap !important; border-radius: 12px !important; border: 1px solid #D6E4F2 !important; background: #F8FAFC !important; }
.stTabs [data-baseweb="tab"] { min-height: 44px !important; padding: 0.5rem 1.1rem !important; font-size: 15.5px !important; font-weight: 600 !important; border-radius: 999px !important; border: 1px solid transparent !important; color: #1B365D !important; }
.stTabs [data-baseweb="tab"]:hover { background: #EBF1F8 !important; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { background: #1B365D !important; color: #FFFFFF !important; border-color: #3B679E !important; }
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
[data-testid="stMetric"] { padding: 14px 16px !important; border-radius: 12px !important; background: #FFFFFF !important; border: 1px solid #D6E4F2 !important; box-shadow: 0 1px 4px rgba(15, 37, 68, 0.06) !important; }
.health-card-red, .health-card-yellow, .health-card-green { border-radius: 12px; padding: 16px 20px; margin: 0 0 18px; font-size: 16px; line-height: 1.55; box-shadow: 0 2px 8px rgba(15, 37, 68, 0.06); }
.health-card-red { background: #FEF2F2; color: #7F1D1D; border: 1px solid #FCA5A5; border-left: 6px solid #B91C1C; }
.health-card-yellow { background: #FFFBEB; color: #78350F; border: 1px solid #FCD34D; border-left: 6px solid #D97706; }
.health-card-green { background: #F0FDF4; color: #14532D; border: 1px solid #86EFAC; border-left: 6px solid #16A34A; }
.health-card-red *, .health-card-yellow *, .health-card-green * { color: inherit !important; }
.tab-guide-box { background: #EBF1F8; color: #0F2544; border: 1px solid #D6E4F2; border-left: 5px solid #3B679E; border-radius: 10px; padding: 13px 18px; margin: 0 0 18px; font-size: 16px; line-height: 1.55; }
</style>"""

_DARK_MODE_CSS: str = """<style>
/* Midnight Navy Dark Mode (#0B1526 canvas, #13233D cards, #60A5FA / #93C5FD accents) */
[data-testid="stAppViewContainer"], [data-testid="stHeader"], body { background: #0B1526 !important; color: #F8FAFC !important; }
.stMarkdown, .stMarkdown p, .stText, label, .stSelectbox label, .stTextInput label, .stNumberInput label, .stRadio label, .stCheckbox label { color: #F8FAFC !important; }
h1, h2, h3 { color: #93C5FD !important; }
section[data-testid="stSidebar"] { background: #13233D !important; border-right: 1px solid #233B5E !important; color: #E2E8F0 !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #93C5FD !important; }
.app-navy-header { background: linear-gradient(135deg, #13233D 0%, #0F2544 100%) !important; border-bottom: 4px solid #60A5FA !important; }
[data-testid="stMetric"], [data-testid="stExpander"], .slim-status-bar, div[data-testid="stRadio"] > div[role="radiogroup"], .stTabs [data-baseweb="tab-list"] { background: #13233D !important; border-color: #233B5E !important; color: #F8FAFC !important; }
[data-testid="stMetric"] * { color: #F8FAFC !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] > label, .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { background: #1D3557 !important; border-color: #334E73 !important; color: #F8FAFC !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover, .stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover { background: #2B5082 !important; border-color: #60A5FA !important; color: #FFFFFF !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked), .stTabs [data-baseweb="tab"][aria-selected="true"] { background: #2B5082 !important; border-color: #93C5FD !important; color: #FFFFFF !important; }
.stTabs [data-baseweb="tab"] { color: #CBD5E1 !important; }
.stTabs [data-baseweb="tab"]:hover { background: #1D3557 !important; color: #93C5FD !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], button[data-testid="baseButton-primary"] { background: #3B679E !important; border-color: #60A5FA !important; color: #FFFFFF !important; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover, button[data-testid="baseButton-primary"]:hover { background: #4A7AB5 !important; border-color: #93C5FD !important; }
.tab-guide-box { background: #13233D !important; border: 1px solid #233B5E !important; border-left: 5px solid #60A5FA !important; color: #E2E8F0 !important; }
.health-card-red { background: #2A1215 !important; color: #FCA5A5 !important; border: 1px solid #7F1D1D !important; border-left: 6px solid #EF4444 !important; }
.health-card-yellow { background: #2B210E !important; color: #FDE68A !important; border: 1px solid #78350F !important; border-left: 6px solid #F59E0B !important; }
.health-card-green { background: #0D2818 !important; color: #86EFAC !important; border: 1px solid #14532D !important; border-left: 6px solid #22C55E !important; }
input, textarea, [data-baseweb="select"] > div { background: #1D3557 !important; border-color: #334E73 !important; color: #F8FAFC !important; }
</style>"""


LIGHT_SURFACE_TINTS: tuple[str, ...] = ("Pure White", "Warm Paper", "Soft Ice-Navy")
_LIGHT_TINT_SPECS: dict[str, tuple[str, str, str]] = {
    "Warm Paper": ("#FAF7F2", "#F3EDE2", "#DDD5C7"),
    "Soft Ice-Navy": ("#F2F6FB", "#E6EEF8", "#C8D8EC"),
}


def get_admin_css(dark_mode: bool = False, light_tint: str = "Pure White") -> str:
    """Return Light Mode CSS (with optional surface tint), or Light + Midnight Navy Dark Mode CSS."""
    if dark_mode:
        return f"{ADMIN_FRIENDLY_CSS}\n{_DARK_MODE_CSS}"
    spec = _LIGHT_TINT_SPECS.get(light_tint)
    if spec is None:
        return ADMIN_FRIENDLY_CSS
    page_bg, sidebar_bg, border_col = spec
    tint_css = (
        f"<style>\n"
        f'[data-testid="stAppViewContainer"], [data-testid="stHeader"], body {{ background: {page_bg} !important; }}\n'
        f'section[data-testid="stSidebar"] {{ background: {sidebar_bg} !important; border-right: 1px solid {border_col} !important; }}\n'
        f'.slim-status-bar, div[data-testid="stRadio"] > div[role="radiogroup"], .stTabs [data-baseweb="tab-list"] '
        f"{{ background: {sidebar_bg} !important; border-color: {border_col} !important; }}\n"
        f'[data-testid="stMetric"] {{ background: #FFFFFF !important; border-color: {border_col} !important; }}\n'
        f"</style>"
    )
    return f"{ADMIN_FRIENDLY_CSS}\n{tint_css}"


def plotly_theme_layout(dark_mode: bool = False, light_tint: str = "Pure White") -> dict[str, Any]:
    """Return Plotly update_layout kwargs matching Light (with optional tint) or Midnight Navy Dark Mode."""
    if not dark_mode:
        spec = _LIGHT_TINT_SPECS.get(light_tint)
        bg = spec[0] if spec else "#FFFFFF"
        return {"paper_bgcolor": bg, "plot_bgcolor": bg, "font": {"color": "#0F172A"}}
    return {
        "paper_bgcolor": "#13233D", "plot_bgcolor": "#0B1526", "font": {"color": "#F8FAFC"},
        "legend": {"bgcolor": "rgba(19, 35, 61, 0.94)", "bordercolor": "#334E73", "font": {"color": "#F8FAFC"}},
        "xaxis": {"gridcolor": "#233B5E", "tickfont": {"color": "#CBD5E1"}, "title_font": {"color": "#E2E8F0"}},
        "yaxis": {"gridcolor": "#233B5E", "tickfont": {"color": "#CBD5E1"}, "title_font": {"color": "#E2E8F0"}},
    }


def guided_action_for_category(category: str) -> dict[str, str]:
    """Return guided navigation metadata (label, section, submode) for an error category."""
    return dict(_GUIDED_ACTIONS_BY_CATEGORY.get(category, _GUIDED_ACTION_GROUPS[-1][0]))


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _catalog_entry(category: str, severity: str) -> dict[str, str]:
    if category in PLAIN_ERROR_CATALOG:
        return PLAIN_ERROR_CATALOG[category]
    return {
        "title": category.replace("_", " ").strip().title() or "Schedule Issue",
        "severity_label": URGENT_SEVERITY_LABEL if severity == "hard" else ADVISORY_SEVERITY_LABEL,
        "how_to_fix": "Review this item and adjust the assigned room, time, teacher, or roster.",
    }


def format_hour_12h(hour: int) -> str:
    """Convert a 24-hour integer (e.g. 8..18) to a 12-hour clock label."""
    normalized = int(hour) % 24
    return f"{normalized % 12 or 12}:00 {'AM' if normalized < 12 else 'PM'}"


def format_time_range_12h(start_hour: int, end_hour: int) -> str:
    """Format a start/end hour pair as a readable 12-hour range."""
    return f"{format_hour_12h(start_hour)} - {format_hour_12h(end_hour)}"


def format_section_friendly(
    sec: Section, course_by_id: dict[str, Course], room_by_id: dict[str, Room], instructor_by_id: dict[str, Instructor],
) -> str:
    """Format a class section into a plain-English single-line label."""
    course, room = course_by_id.get(sec.course_id), room_by_id.get(sec.room_id)
    inst = instructor_by_id.get(sec.instructor_id) if sec.instructor_id else None
    course_lbl = f"{sec.course_id} {course.name}" if course else sec.course_id
    room_lbl = f"Room {room.room_id}" if room else f"Room {sec.room_id}"
    seats_lbl = f"({len(sec.student_ids)}/{room.capacity})" if room else f"({len(sec.student_ids)})"
    teacher_lbl = inst.name if (inst and inst.is_active) else "NEEDS TEACHER"
    return f"{'[LOCKED] ' if sec.is_pinned else ''}{course_lbl} | {sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)} | {room_lbl} | {teacher_lbl} {seats_lbl}"


def format_student_friendly(student: Student) -> str:
    """Format a student record for plain-English dropdowns and tables."""
    return f"{student.student_id} | Year {student.year_level} | {'Irregular' if student.is_irregular else 'Regular'} | {'DROPPED' if student.is_dropped else 'Active'}"


def format_instructor_friendly(inst: Instructor, class_count: int = 0) -> str:
    """Format a teacher record with load and active/laid-off status."""
    return f"{inst.name} ({inst.department}) — {_plural(int(class_count), 'class', 'classes')} [{'Active' if inst.is_active else 'LAID OFF'}]"


def format_room_friendly(room: Room) -> str:
    """Format a room record with building, floor, type, and seating capacity."""
    return f"{room.room_id} ({room.building}, Floor {room.floor}, {'Lab' if room.is_lab else 'Classroom'}, Seats {room.capacity})"


def format_risk_band(risk_score: float) -> str:
    """Map a 0..1 risk probability score to a plain-English priority label."""
    score = float(risk_score)
    return "High Priority (Check Soon)" if score >= 0.65 else ("Watch" if score >= 0.40 else "Low Risk")


def build_schedule_health_banner(schedule: SemesterSchedule) -> dict[str, Any]:
    """Compute traffic-light status and plain-English guidance for a semester schedule."""
    errors = check_schedule(schedule)
    urgent = sum(1 for err in errors if err.severity == "hard")
    advisory = len(errors) - urgent

    grouped = Counter((0 if err.severity == "hard" else 1, err.category) for err in errors)
    sorted_groups = sorted(
        grouped.items(),
        key=lambda item: (item[0][0], -item[1], _catalog_entry(item[0][1], "hard" if item[0][0] == 0 else "soft")["title"]),
    )
    issue_bullets = [
        f"{_plural(count, *_CATEGORY_COUNT_NOUNS.get(cat, ('issue', 'issues')))}: {_catalog_entry(cat, 'hard' if rank == 0 else 'soft')['title']}"
        for (rank, cat), count in sorted_groups
    ]

    if urgent > 0:
        extra = f", plus {_plural(advisory, 'minor comfort warning')}" if advisory else ""
        level, headline = "red", f"Action Needed: {urgent} Urgent Schedule {'Problem' if urgent == 1 else 'Problems'}"
        summary = f"There {'is' if urgent == 1 else 'are'} {_plural(urgent, 'urgent problem')} to fix before publishing{extra}."
        action = "Click 'Fix All Problems Automatically' above to resolve all urgent issues safely."
    elif advisory > 0:
        level, headline = "yellow", f"Almost Ready: {advisory} Minor Comfort {'Warning' if advisory == 1 else 'Warnings'}"
        summary = f"All urgent conflicts are cleared, with {_plural(advisory, 'minor comfort warning')} you can optionally improve."
        action = "You can publish as-is, or click 'Fix All Problems Automatically' to improve student comfort."
    else:
        level, headline = "green", "All Clear: Schedule Ready to Publish"
        summary = "Every class has an active teacher, a suitable room, and a conflict-free roster with zero comfort warnings."
        action = "Your schedule is ready to share with teachers and students."

    guided_actions = [
        {"category": cat, "title": _catalog_entry(cat, "hard")["title"], "count": count, **guided_action_for_category(cat)}
        for (rank, cat), count in sorted_groups if rank == 0
    ][:3]

    return {
        "level": level, "headline": headline, "summary": summary,
        "issue_bullets": issue_bullets, "recommended_action": action,
        "urgent_count": urgent, "advisory_count": advisory,
        "guided_actions": guided_actions,
    }


def build_plain_errors_dataframe(schedule: SemesterSchedule) -> pd.DataFrame:
    """Return all detected schedule issues in a plain-English, urgency-sorted DataFrame."""
    errors = check_schedule(schedule)
    if not errors:
        return pd.DataFrame(columns=PLAIN_ERROR_COLUMNS)

    rooms = {r.room_id for r in schedule.rooms}
    instructors = {i.instructor_id: i for i in schedule.instructors}
    students = {s.student_id for s in schedule.students}
    sections = {s.section_id: s for s in schedule.sections}

    ranked: list[tuple[int, str, str, str, dict[str, str]]] = []
    for err in errors:
        entry, eid = _catalog_entry(err.category, err.severity), err.entity_id
        affected = (
            f"{instructors[eid].name} ({eid})" if eid in instructors else
            f"Room {eid}" if eid in rooms else
            f"Student {eid}" if eid in students else
            f"{sections[eid].course_id} ({eid})" if eid in sections else eid
        )
        classes_str = ", ".join(f"{sections[sid].course_id} ({sid})" if sid in sections else sid for sid in err.section_ids)
        row = {
            "Urgency": entry["severity_label"], "Problem": entry["title"], "Affected": affected,
            "Classes": classes_str, "What Happened": err.details, "How to Fix": entry["how_to_fix"],
        }
        ranked.append((0 if err.severity == "hard" else 1, entry["title"], affected, classes_str, row))

    ranked.sort(key=lambda item: item[:4])
    return pd.DataFrame([item[4] for item in ranked], columns=PLAIN_ERROR_COLUMNS)


def format_clean_summary_message(
    before_hard: int, after_hard: int, before_soft: int, after_soft: int,
    moved_count: int, reassigned_count: int, dropped_count: int, unstaffable_count: int,
) -> str:
    """Build a warm, plain-English summary of automatic schedule repair results."""
    actions = [
        text for count, text in (
            (moved_count, f"moved {_plural(moved_count, 'class', 'classes')} to better rooms or times"),
            (reassigned_count, f"assigned active replacement teachers to {_plural(reassigned_count, 'class', 'classes')}"),
            (dropped_count, f"removed {_plural(dropped_count, 'dropped student enrollment')}"),
        ) if count > 0
    ]
    if not actions:
        action_msg = "Automatic repair reviewed the schedule and no class moves were needed."
    else:
        joined = actions[0] if len(actions) == 1 else (
            f"{actions[0]} and {actions[1]}" if len(actions) == 2 else f"{', '.join(actions[:-1])}, and {actions[-1]}"
        )
        action_msg = f"Automatic repair {joined}."

    metrics_msg = f"Urgent problems went from {before_hard} to {after_hard}, and minor comfort warnings went from {before_soft} to {after_soft}."
    if unstaffable_count > 0:
        phrase = "1 class still needs" if unstaffable_count == 1 else f"{unstaffable_count} classes still need"
        closing = f"Heads up: {phrase} a new teacher hired because all teachers are currently laid off or unavailable."
    elif after_hard == 0:
        closing = "All urgent schedule problems are resolved and your schedule is ready to review."
    else:
        closing = f"Please review the remaining {_plural(after_hard, 'urgent problem')} in the list below."
    return f"{action_msg} {metrics_msg} {closing}"

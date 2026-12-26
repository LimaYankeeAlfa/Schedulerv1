from __future__ import annotations

import calendar
from dataclasses import asdict as _asdict, dataclass, field, replace as _replace
from datetime import date, datetime, timedelta
import html as _html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.admin_ux import DEFAULT_LIGHT_TINT, get_light_tint_spec
from src.checker import DetectedError, check_schedule
from src.models import DAYS, HOURS, Course, Instructor, Room, Section, SemesterSchedule, Student

CALENDAR_VIEW_MODES: tuple[str, ...] = ("Daily", "Weekly", "Monthly")
SPECIAL_EVENT_TYPES: tuple[str, ...] = ("holiday", "examination", "suspended")
WEEK_DAYS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
DAY_NAME_BY_WEEKDAY: dict[int, str] = {idx: name for idx, name in enumerate(WEEK_DAYS)}
UNSTAFFED_ERROR_CATEGORY: str = "inactive_instructor"
CALENDAR_STATUS_PRIORITY: tuple[str, ...] = ("conflict", "unstaffed", "examination", "cancelled", "holiday", "scheduled")
CALENDAR_STATUS_STYLES: dict[str, dict[str, str]] = {
    "scheduled": {"color": "#1B365D", "fill": "#D6E2EE", "label": "Scheduled", "symbol": "square", "badge": "●"},
    "conflict": {"color": "#B91C1C", "fill": "#F3D8DA", "label": "Conflict", "symbol": "x", "badge": "✖"},
    "unstaffed": {"color": "#B45309", "fill": "#EFE2D5", "label": "Unstaffed", "symbol": "triangle-up", "badge": "▲"},
    "cancelled": {"color": "#475569", "fill": "#E5E8EE", "label": "Cancelled", "symbol": "circle-x", "badge": "⊘"},
    "examination": {"color": "#5B3E8C", "fill": "#E3DCEB", "label": "Examination", "symbol": "diamond", "badge": "◆"},
    "holiday": {"color": "#1F6E5C", "fill": "#D2E4DF", "label": "Holiday", "symbol": "star", "badge": "★"},
}
DEFAULT_CALENDAR_EVENTS_PATH: Path = Path("data") / "calendar_events.json"
OCCURRENCE_COLUMNS: list[str] = [
    "occurrence_id", "occurrence_date", "day", "start_hour", "end_hour", "status", "symbol", "color", "title",
    "section_id", "course_id", "course_name", "instructor_id", "instructor_name", "instructor_active",
    "room_id", "building", "floor", "enrolled_count", "capacity", "is_pinned",
    "conflict_categories", "special_event_title", "details",
]
DAILY_BREAKDOWN_COLUMNS: list[str] = [
    "date", "day", "classes", "conflicts", "unstaffed", "cancelled", "scheduled_hours", "available_hours",
]

_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1
_TERM_WEEKS: int = 16
_FILTER_FIELDS: tuple[str, ...] = ("instructor_ids", "student_ids", "section_ids", "course_ids", "room_ids", "buildings")
_BANNER_STATUS_MAP: dict[str, str] = {"holiday": "holiday", "examination": "examination"}

def _coerce_date(value: date | datetime | str, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError(f"{field_name} must be a date or ISO date string, got {value!r}.")

def _validate_date_range(start_date: date, end_date: date) -> tuple[date, date]:
    start, end = _coerce_date(start_date, "start_date"), _coerce_date(end_date, "end_date")
    if start > end:
        raise ValueError(f"start_date ({start}) must be <= end_date ({end}).")
    return start, end

def _validate_view_mode(view_mode: str) -> str:
    if view_mode not in CALENDAR_VIEW_MODES:
        raise ValueError(f"Invalid view_mode {view_mode!r}; expected one of {CALENDAR_VIEW_MODES}.")
    return view_mode

def _validate_optional_hours(start_hour: int | None, end_hour: int | None) -> tuple[int | None, int | None]:
    if start_hour is None and end_hour is None:
        return None, None
    if start_hour is None or end_hour is None:
        raise ValueError("start_hour and end_hour must either both be None or both be set.")
    if isinstance(start_hour, bool) or isinstance(end_hour, bool):
        raise ValueError("start_hour and end_hour must be integers, not booleans.")
    start, end = int(start_hour), int(end_hour)
    if not (_MIN_START_HOUR <= start < end <= _MAX_END_HOUR):
        raise ValueError(f"Invalid time window ({start}, {end}); expected {_MIN_START_HOUR} <= start_hour < end_hour <= {_MAX_END_HOUR}.")
    return start, end

def _dedupe_strs(values: Any) -> list[str]:
    return list(dict.fromkeys(str(v) for v in values))

def _iter_dates(start_date: date, end_date: date) -> list[date]:
    return [start_date + timedelta(days=offset) for offset in range((end_date - start_date).days + 1)]

@dataclass
class SpecialDateEvent:
    event_id: str
    event_type: str
    title: str
    event_date: date
    start_hour: int | None = None
    end_hour: int | None = None
    section_ids: list[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        self.event_id, self.title = str(self.event_id).strip(), str(self.title).strip()
        if not self.event_id:
            raise ValueError("event_id must be non-empty.")
        if self.event_type not in SPECIAL_EVENT_TYPES:
            raise ValueError(f"Invalid event_type {self.event_type!r}; expected one of {SPECIAL_EVENT_TYPES}.")
        if not self.title:
            raise ValueError("title must be non-empty.")
        self.event_date = _coerce_date(self.event_date, "event_date")
        self.start_hour, self.end_hour = _validate_optional_hours(self.start_hour, self.end_hour)
        self.section_ids, self.notes = _dedupe_strs(self.section_ids), str(self.notes)

    def to_dict(self) -> dict[str, Any]:
        return _asdict(self) | {"event_date": self.event_date.isoformat()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpecialDateEvent:
        raw_start, raw_end = data.get("start_hour"), data.get("end_hour")
        return cls(
            event_id=str(data["event_id"]), event_type=str(data["event_type"]), title=str(data["title"]),
            event_date=_coerce_date(data["event_date"], "event_date"),
            start_hour=None if raw_start is None else int(raw_start),
            end_hour=None if raw_end is None else int(raw_end),
            section_ids=[str(sid) for sid in data.get("section_ids", [])], notes=str(data.get("notes", "")),
        )

@dataclass
class CalendarFilterState:
    view_mode: str = "Weekly"
    selected_date: date = field(default_factory=date.today)
    instructor_ids: list[str] = field(default_factory=list)
    student_ids: list[str] = field(default_factory=list)
    section_ids: list[str] = field(default_factory=list)
    course_ids: list[str] = field(default_factory=list)
    room_ids: list[str] = field(default_factory=list)
    buildings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.view_mode = _validate_view_mode(self.view_mode)
        self.selected_date = _coerce_date(self.selected_date, "selected_date")
        for attr in _FILTER_FIELDS:
            setattr(self, attr, _dedupe_strs(getattr(self, attr)))

@dataclass
class CalendarOccurrence:
    occurrence_id: str
    occurrence_date: date
    day: str
    start_hour: int
    end_hour: int
    status: str
    symbol: str
    color: str
    title: str
    section_id: str | None = None
    course_id: str | None = None
    course_name: str | None = None
    instructor_id: str | None = None
    instructor_name: str | None = None
    instructor_active: bool = True
    room_id: str | None = None
    building: str | None = None
    floor: int | None = None
    enrolled_count: int = 0
    capacity: int = 0
    is_pinned: bool = False
    conflict_categories: list[str] = field(default_factory=list)
    special_event_title: str | None = None
    details: str = ""

def default_term_window(reference_date: date | None = None) -> tuple[date, date]:
    """Return a 16-week (Monday..Sunday) term window centered around reference_date."""
    ref = _coerce_date(reference_date, "reference_date") if reference_date is not None else date.today()
    term_start = ref - timedelta(days=ref.weekday()) - timedelta(weeks=7)
    return term_start, term_start + timedelta(weeks=_TERM_WEEKS) - timedelta(days=1)

def default_special_events(reference_date: date | None = None) -> list[SpecialDateEvent]:
    """Create sample holiday, examination, and suspended-class events within the active term."""
    ref = _coerce_date(reference_date, "reference_date") if reference_date is not None else date.today()
    ref_monday = ref - timedelta(days=ref.weekday())
    specs = (
        ("EVT-SUSPENDED-1", "suspended", "Weather Advisory Suspension", 1, 15, 17, "Afternoon classes suspended due to inclement weather advisory."),
        ("EVT-EXAM-1", "examination", "Midterm Examination Window", 2, 13, 15, "Scheduled campus-wide midterm examination block."),
        ("EVT-HOLIDAY-1", "holiday", "University Foundation Day", 4, None, None, "All regular classes cancelled for University Foundation Day."),
    )
    events = [
        SpecialDateEvent(eid, etype, title, ref_monday + timedelta(days=offset), start_h, end_h, [], notes)
        for eid, etype, title, offset, start_h, end_h, notes in specs
    ]
    existing_in_ref_month = {e.event_type for e in events if e.event_date.month == ref.month}
    for base_event in list(events):
        if base_event.event_type not in existing_in_ref_month:
            delta = timedelta(days=7 if base_event.event_date < ref else -7)
            events.append(_replace(base_event, event_id=f"{base_event.event_id}-M", event_date=base_event.event_date + delta))
    return sorted(events, key=lambda e: (e.event_date, e.start_hour or _MIN_START_HOUR, e.event_id))

def save_special_events(events: list[SpecialDateEvent], path: str | Path = DEFAULT_CALENDAR_EVENTS_PATH) -> Path:
    """Persist special calendar events to JSON atomically."""
    from src.config import atomic_write_text

    return atomic_write_text(path, json.dumps([e.to_dict() for e in events], indent=2) + "\n")

def load_special_events(path: str | Path = DEFAULT_CALENDAR_EVENTS_PATH) -> list[SpecialDateEvent]:
    """Load special calendar events from JSON; returns empty list if file does not exist."""
    src_path = Path(path)
    if not src_path.exists():
        return []
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    items = raw.get("events", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"Expected a JSON list of special events in {src_path}.")
    return [SpecialDateEvent.from_dict(item) for item in items]

def navigate_calendar(state: CalendarFilterState, direction: str, *, today: date | None = None) -> CalendarFilterState:
    """Navigate selected_date by prev/next/today while preserving view_mode and all active filters."""
    if direction not in ("prev", "next", "today"):
        raise ValueError(f"Invalid direction {direction!r}; expected 'prev', 'next', or 'today'.")
    if direction == "today":
        new_date = _coerce_date(today, "today") if today is not None else date.today()
    else:
        step = -1 if direction == "prev" else 1
        if state.view_mode in ("Daily", "Weekly"):
            new_date = state.selected_date + timedelta(days=step * (7 if state.view_mode == "Weekly" else 1))
        else:
            new_year, zero_month = divmod(state.selected_date.year * 12 + (state.selected_date.month - 1) + step, 12)
            new_month = zero_month + 1
            new_date = date(new_year, new_month, min(state.selected_date.day, calendar.monthrange(new_year, new_month)[1]))
    return _replace(state, selected_date=new_date)

def set_calendar_view_mode(state: CalendarFilterState, view_mode: str) -> CalendarFilterState:
    """Switch view_mode while preserving selected_date and all active filters."""
    return _replace(state, view_mode=_validate_view_mode(view_mode))

def get_view_date_range(view_mode: str, selected_date: date) -> tuple[date, date]:
    """Return inclusive (start_date, end_date) for Daily, Weekly (Mon-Sun), or Monthly view."""
    valid_mode, target = _validate_view_mode(view_mode), _coerce_date(selected_date, "selected_date")
    if valid_mode == "Daily":
        return target, target
    if valid_mode == "Weekly":
        monday = target - timedelta(days=target.weekday())
        return monday, monday + timedelta(days=6)
    return target.replace(day=1), target.replace(day=calendar.monthrange(target.year, target.month)[1])

def _resolve_instructor(instructor_id: str, instructor_by_id: dict[str, Instructor]) -> tuple[str, bool]:
    if not instructor_id:
        return "Unassigned", False
    inst = instructor_by_id.get(instructor_id)
    return (inst.name, bool(inst.is_active)) if inst is not None else (instructor_id, False)

def _section_matches_filters(sec: Section, room: Room | None, filters: CalendarFilterState | None) -> bool:
    return filters is None or not (
        (filters.instructor_ids and sec.instructor_id not in filters.instructor_ids)
        or (filters.student_ids and not any(sid in filters.student_ids for sid in sec.student_ids))
        or (filters.section_ids and sec.section_id not in filters.section_ids)
        or (filters.course_ids and sec.course_id not in filters.course_ids)
        or (filters.room_ids and sec.room_id not in filters.room_ids)
        or (filters.buildings and (room is None or room.building not in filters.buildings))
    )

def build_calendar_occurrences(
    schedule: SemesterSchedule, *, start_date: date, end_date: date,
    filters: CalendarFilterState | None = None, special_events: list[SpecialDateEvent] | None = None,
    term_window: tuple[date, date] | None = None,
) -> list[CalendarOccurrence]:
    """Materialize schedule classes and special date events into CalendarOccurrence records."""
    start, end = _validate_date_range(start_date, end_date)
    term_start, term_end = (
        (_coerce_date(term_window[0], "term_window[0]"), _coerce_date(term_window[1], "term_window[1]"))
        if term_window is not None else (None, None)
    )
    if term_start is not None and term_end is not None and term_start > term_end:
        raise ValueError(f"Invalid term_window: {term_start} > {term_end}.")

    course_by_id: dict[str, Course] = {c.course_id: c for c in schedule.courses}
    room_by_id: dict[str, Room] = {r.room_id: r for r in schedule.rooms}
    instructor_by_id: dict[str, Instructor] = {i.instructor_id: i for i in schedule.instructors}
    hard_errors_by_section: dict[str, list[DetectedError]] = {}
    for err in check_schedule(schedule):
        if err.severity == "hard":
            for sid in err.section_ids:
                hard_errors_by_section.setdefault(sid, []).append(err)

    filtered_sections = [s for s in schedule.sections if _section_matches_filters(s, room_by_id.get(s.room_id), filters)]
    filtered_section_ids = {s.section_id for s in filtered_sections}
    sections_by_day: dict[str, list[Section]] = {}
    for sec in sorted(filtered_sections, key=lambda s: (s.start_hour, s.end_hour, s.section_id)):
        sections_by_day.setdefault(sec.day, []).append(sec)

    events_by_date: dict[date, list[SpecialDateEvent]] = {}
    for ev in sorted((e for e in (special_events or []) if start <= e.event_date <= end),
                     key=lambda e: (e.start_hour or _MIN_START_HOUR, e.event_id)):
        events_by_date.setdefault(ev.event_date, []).append(ev)

    has_active_filters = filters is not None and any(getattr(filters, attr) for attr in _FILTER_FIELDS)
    occurrences: list[CalendarOccurrence] = []

    for current_date in _iter_dates(start, end):
        day_name = DAY_NAME_BY_WEEKDAY[current_date.weekday()]
        day_events = events_by_date.get(current_date, [])
        if term_start is None or term_end is None or (term_start <= current_date <= term_end):
            for sec in sections_by_day.get(day_name, []):
                course, room = course_by_id.get(sec.course_id), room_by_id.get(sec.room_id)
                inst_name, inst_active = _resolve_instructor(sec.instructor_id, instructor_by_id)
                sec_hard_errors = hard_errors_by_section.get(sec.section_id, [])
                conflict_cats = sorted({e.category for e in sec_hard_errors})
                base_status = (
                    "conflict" if any(cat != UNSTAFFED_ERROR_CATEGORY for cat in conflict_cats)
                    else "unstaffed" if UNSTAFFED_ERROR_CATEGORY in conflict_cats else "scheduled"
                )
                matching = [
                    ev for ev in day_events
                    if (not ev.section_ids or sec.section_id in ev.section_ids)
                    and (ev.start_hour is None or (ev.start_hour < sec.end_hour and sec.start_hour < (ev.end_hour or 0)))
                ]
                cancelling = [ev for ev in matching if ev.event_type in ("holiday", "suspended")]
                exams = [ev for ev in matching if ev.event_type == "examination"]
                status, special_title = (
                    ("cancelled", "; ".join(ev.title for ev in cancelling)) if cancelling
                    else ("examination", "; ".join(ev.title for ev in exams)) if exams else (base_status, None)
                )
                style = CALENDAR_STATUS_STYLES[status]
                course_name = course.name if course is not None else sec.course_id
                capacity = int(room.capacity) if room is not None else 0
                building = room.building if room is not None else None
                floor = int(room.floor) if room is not None else None
                detail_parts = [
                    f"{sec.course_id} - {course_name} ({sec.section_id})",
                    f"{day_name} {sec.start_hour:02d}:00-{sec.end_hour:02d}:00",
                    f"Room {sec.room_id}" + (f" ({building} F{floor})" if building is not None else ""),
                    f"Instructor: {inst_name}", f"Enrolled: {len(sec.student_ids)}/{capacity}",
                    *([f"Special Event: {special_title}"] if special_title else []),
                    *(["Issues: " + "; ".join(e.details for e in sec_hard_errors)] if sec_hard_errors else []),
                ]
                occurrences.append(CalendarOccurrence(
                    occurrence_id=f"{current_date.isoformat()}:{sec.section_id}", occurrence_date=current_date,
                    day=day_name, start_hour=int(sec.start_hour), end_hour=int(sec.end_hour),
                    status=status, symbol=style["symbol"], color=style["color"],
                    title=f"{sec.course_id} ({sec.section_id})", section_id=sec.section_id,
                    course_id=sec.course_id, course_name=course_name, instructor_id=sec.instructor_id,
                    instructor_name=inst_name, instructor_active=inst_active, room_id=sec.room_id,
                    building=building, floor=floor, enrolled_count=len(sec.student_ids), capacity=capacity,
                    is_pinned=bool(sec.is_pinned), conflict_categories=conflict_cats,
                    special_event_title=special_title, details=" | ".join(detail_parts),
                ))

        for ev in day_events:
            if ev.section_ids and has_active_filters and not any(sid in filtered_section_ids for sid in ev.section_ids):
                continue
            banner_status = _BANNER_STATUS_MAP.get(ev.event_type, "cancelled")
            style = CALENDAR_STATUS_STYLES[banner_status]
            occurrences.append(CalendarOccurrence(
                occurrence_id=f"{current_date.isoformat()}:event:{ev.event_id}", occurrence_date=current_date,
                day=day_name, start_hour=_MIN_START_HOUR if ev.start_hour is None else int(ev.start_hour),
                end_hour=_MAX_END_HOUR if ev.end_hour is None else int(ev.end_hour),
                status=banner_status, symbol=style["symbol"], color=style["color"], title=ev.title,
                special_event_title=ev.title, details=ev.notes if ev.notes else f"{style['label']}: {ev.title}",
            ))

    return sorted(occurrences, key=lambda o: (o.occurrence_date, o.start_hour, o.end_hour, o.section_id is None, o.occurrence_id))

def occurrences_to_dataframe(occurrences: list[CalendarOccurrence]) -> pd.DataFrame:
    """Convert CalendarOccurrence records into a structured pandas DataFrame."""
    if not occurrences:
        return pd.DataFrame(columns=OCCURRENCE_COLUMNS)
    rows = [
        _asdict(o) | {
            "start_hour": int(o.start_hour), "end_hour": int(o.end_hour), "enrolled_count": int(o.enrolled_count),
            "capacity": int(o.capacity), "instructor_active": bool(o.instructor_active), "is_pinned": bool(o.is_pinned),
        }
        for o in occurrences
    ]
    return pd.DataFrame(rows, columns=OCCURRENCE_COLUMNS)

def summarize_calendar_period(
    occurrences: list[CalendarOccurrence], *, start_date: date, end_date: date, operating_hours_per_day: int = 10,
) -> dict[str, Any]:
    """Summarize class counts, special events, and scheduled vs available hours for [start_date, end_date]."""
    start, end = _validate_date_range(start_date, end_date)
    if isinstance(operating_hours_per_day, bool) or int(operating_hours_per_day) < 0:
        raise ValueError(f"operating_hours_per_day must be a non-negative integer, got {operating_hours_per_day!r}.")
    op_hours = int(operating_hours_per_day)
    by_date: dict[date, list[CalendarOccurrence]] = {}
    for occ in occurrences:
        if start <= occ.occurrence_date <= end:
            by_date.setdefault(occ.occurrence_date, []).append(occ)

    scheduled_classes = examination_events = holiday_events = 0
    daily_rows: list[dict[str, Any]] = []
    for current_date in _iter_dates(start, end):
        day_occs = by_date.get(current_date, [])
        class_occs = [o for o in day_occs if o.section_id is not None]
        banner_occs = [o for o in day_occs if o.section_id is None]
        occupied = {h for o in class_occs if o.status != "cancelled" for h in range(o.start_hour, o.end_hour)}
        day_sched = min(len(occupied), op_hours)
        daily_rows.append({
            "date": current_date, "day": DAY_NAME_BY_WEEKDAY[current_date.weekday()], "classes": len(class_occs),
            "conflicts": sum(o.status == "conflict" for o in class_occs),
            "unstaffed": sum(o.status == "unstaffed" for o in class_occs),
            "cancelled": sum(o.status == "cancelled" for o in class_occs),
            "scheduled_hours": day_sched, "available_hours": max(0, op_hours - day_sched),
        })
        scheduled_classes += sum(o.status == "scheduled" for o in class_occs)
        examination_events += sum(o.status == "examination" for o in banner_occs) or sum(o.status == "examination" for o in class_occs)
        holiday_events += sum(o.status == "holiday" for o in day_occs)

    return {
        "total_classes": sum(r["classes"] for r in daily_rows), "scheduled_classes": scheduled_classes,
        "conflict_classes": sum(r["conflicts"] for r in daily_rows), "unstaffed_classes": sum(r["unstaffed"] for r in daily_rows),
        "cancelled_classes": sum(r["cancelled"] for r in daily_rows), "examination_events": examination_events,
        "holiday_events": holiday_events, "scheduled_hours": sum(r["scheduled_hours"] for r in daily_rows),
        "available_hours": sum(r["available_hours"] for r in daily_rows),
        "daily_breakdown": pd.DataFrame(daily_rows, columns=DAILY_BREAKDOWN_COLUMNS),
    }

def build_floorplan_link_target(occurrence: CalendarOccurrence) -> dict[str, Any] | None:
    """Build floor plan navigation coordinates for a room-bound occurrence, or None."""
    if occurrence.room_id is None or occurrence.building is None or occurrence.floor is None or occurrence.day not in DAYS:
        return None
    hour = int(occurrence.start_hour)
    if hour not in HOURS:
        return None
    return {"building": occurrence.building, "floor": int(occurrence.floor), "day": occurrence.day, "hour": hour, "room_id": occurrence.room_id}

def inspect_calendar_occurrence(schedule: SemesterSchedule, occurrence: CalendarOccurrence) -> dict[str, Any]:
    """Return complete schedule metadata, students, conflicts, and floorplan target for an occurrence."""
    style = CALENDAR_STATUS_STYLES.get(occurrence.status, CALENDAR_STATUS_STYLES["scheduled"])
    info: dict[str, Any] = dict.fromkeys((
        "section_id", "course_id", "course_name", "course_units", "requires_lab",
        "instructor_id", "instructor_name", "instructor_department", "room_id", "building", "floor", "room_is_lab",
    ), None) | {
        "occurrence_id": occurrence.occurrence_id, "occurrence_date": occurrence.occurrence_date, "day": occurrence.day,
        "start_hour": int(occurrence.start_hour), "end_hour": int(occurrence.end_hour),
        "time_slot": f"{occurrence.day} {occurrence.start_hour:02d}:00-{occurrence.end_hour:02d}:00",
        "status": occurrence.status, "status_label": style["label"], "symbol": occurrence.symbol,
        "color": occurrence.color, "title": occurrence.title, "is_special_event": True,
        "special_event_title": occurrence.special_event_title, "special_event_note": occurrence.details,
        "instructor_active": True, "capacity": 0, "enrolled_count": 0, "enrolled_students": [],
        "irregular_student_count": 0, "dropped_student_count": 0, "is_pinned": False,
        "conflicts": [], "soft_issues": [], "conflict_categories": [],
        "floorplan_target": build_floorplan_link_target(occurrence), "details": occurrence.details,
    }
    if occurrence.section_id is None:
        return info

    sec = next((s for s in schedule.sections if s.section_id == occurrence.section_id), None)
    course = next((c for c in schedule.courses if c.course_id == (sec.course_id if sec else occurrence.course_id)), None)
    room = next((r for r in schedule.rooms if r.room_id == (sec.room_id if sec else occurrence.room_id)), None)
    instructor_by_id = {i.instructor_id: i for i in schedule.instructors}
    student_by_id: dict[str, Student] = {s.student_id: s for s in schedule.students}
    inst_id = sec.instructor_id if sec is not None else (occurrence.instructor_id or "")
    inst = instructor_by_id.get(inst_id)
    inst_name, inst_active = _resolve_instructor(inst_id, instructor_by_id)
    enrolled = list(sec.student_ids) if sec is not None else []
    sec_errors = [e for e in check_schedule(schedule) if occurrence.section_id in e.section_ids]
    hard_conflicts = [e.to_dict() for e in sec_errors if e.severity == "hard"]
    info.update({
        "is_special_event": False, "special_event_note": occurrence.special_event_title or "", "section_id": occurrence.section_id,
        "course_id": course.course_id if course else occurrence.course_id,
        "course_name": course.name if course else occurrence.course_name,
        "course_units": int(course.units) if course else None,
        "requires_lab": bool(course.requires_lab) if course else None,
        "instructor_id": inst_id, "instructor_name": inst_name, "instructor_active": inst_active,
        "instructor_department": inst.department if inst else None,
        "room_id": room.room_id if room else occurrence.room_id,
        "building": room.building if room else occurrence.building,
        "floor": int(room.floor) if room else occurrence.floor,
        "capacity": int(room.capacity) if room else occurrence.capacity,
        "room_is_lab": bool(room.is_lab) if room else None,
        "enrolled_count": len(enrolled), "enrolled_students": enrolled,
        "irregular_student_count": sum(1 for sid in enrolled if sid in student_by_id and student_by_id[sid].is_irregular),
        "dropped_student_count": sum(1 for sid in enrolled if sid in student_by_id and student_by_id[sid].is_dropped),
        "is_pinned": bool(sec.is_pinned) if sec else occurrence.is_pinned,
        "conflicts": hard_conflicts, "soft_issues": [e.to_dict() for e in sec_errors if e.severity == "soft"],
        "conflict_categories": sorted({c["category"] for c in hard_conflicts}),
    })
    return info

def _assign_overlap_lanes(items: list[CalendarOccurrence]) -> tuple[list[tuple[CalendarOccurrence, int]], int]:
    lane_ends: list[int] = []
    assigned: list[tuple[CalendarOccurrence, int]] = []
    for occ in sorted(items, key=lambda o: (o.start_hour, o.end_hour, o.occurrence_id)):
        lane = next((idx for idx, end in enumerate(lane_ends) if end <= occ.start_hour), None)
        if lane is None:
            lane = len(lane_ends)
            lane_ends.append(occ.end_hour)
        else:
            lane_ends[lane] = occ.end_hour
        assigned.append((occ, lane))
    return assigned, max(1, len(lane_ends))

def _format_occurrence_hover(occ: CalendarOccurrence) -> str:
    style = CALENDAR_STATUS_STYLES[occ.status]
    lines = [
        f"<b>{style['badge']} {occ.title}</b>", f"Date: {occ.occurrence_date.isoformat()} ({occ.day})",
        f"Time: {occ.start_hour:02d}:00-{occ.end_hour:02d}:00", f"Status: {style['label']}",
    ]
    if occ.section_id is not None:
        loc = f"{occ.room_id} ({occ.building} F{occ.floor})" if occ.building else str(occ.room_id)
        lines.extend([
            f"Course: {occ.course_id} - {occ.course_name}", f"Room: {loc}",
            f"Instructor: {occ.instructor_name} ({'Active' if occ.instructor_active else 'Inactive'})",
            f"Enrolled: {occ.enrolled_count}/{occ.capacity}",
            *(["Pinned: Yes"] if occ.is_pinned else []),
            *(["Conflicts: " + ", ".join(occ.conflict_categories)] if occ.conflict_categories else []),
        ])
    return "<br>".join([*lines, *([f"Special Event: {occ.special_event_title}"] if occ.special_event_title else []), f"Details: {occ.details}"])

def _rect_shape(
    x0: float, x1: float, y0: float, y1: float, *, fillcolor: str, color: str, width: float, dash: str | None = None,
) -> dict[str, Any]:
    line: dict[str, Any] = dict(color=color, width=width, **({"dash": dash} if dash is not None else {}))
    return dict(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=fillcolor, line=line, layer="below")

def _append_bucket(
    grouped: dict[str, dict[str, list[Any]]], key: str, x: float, y: float, text: str, hover: str, customdata: str,
) -> None:
    bucket = grouped.setdefault(key, {"x": [], "y": [], "text": [], "hover": [], "customdata": []})
    for k, val in zip(("x", "y", "text", "hover", "customdata"), (x, y, text, hover, customdata)):
        bucket[k].append(val)

def _add_occ_block(
    shapes: list[dict[str, Any]], grouped: dict[str, dict[str, list[Any]]], occ: CalendarOccurrence,
    x0: float, x1: float, *, line_width: float, compact: bool,
) -> None:
    style = CALENDAR_STATUS_STYLES[occ.status]
    shapes.append(_rect_shape(
        x0, x1, float(occ.start_hour) + 0.04, float(occ.end_hour) - 0.04,
        fillcolor=style["fill"], color=style["color"], width=line_width, dash="dot" if occ.section_id is None else "solid",
    ))
    badge = style["badge"]
    label = (
        f"{badge} {occ.title}" if occ.section_id is None
        else f"{badge} {occ.course_id}<br>{occ.room_id}" if compact
        else f"{badge} {occ.course_id} ({occ.section_id})<br>{occ.room_id} · {occ.start_hour:02d}:00-{occ.end_hour:02d}:00"
    )
    _append_bucket(grouped, occ.status, (x0 + x1) / 2.0, (occ.start_hour + occ.end_hour) / 2.0,
                   label, _format_occurrence_hover(occ), occ.occurrence_id)

def _add_status_traces(
    fig: go.Figure, grouped: dict[str, dict[str, list[Any]]], *,
    text_size: int, marker_size: int, marker_line_width: float | None = None, marker_opacity: float | None = None,
) -> None:
    for status in CALENDAR_STATUS_PRIORITY:
        if status not in grouped:
            continue
        style, bucket = CALENDAR_STATUS_STYLES[status], grouped[status]
        marker: dict[str, Any] = dict(
            symbol=style["symbol"], size=marker_size, color=style["color"],
            **({"line": dict(color="#FFFFFF", width=marker_line_width)} if marker_line_width is not None else {}),
            **({"opacity": marker_opacity} if marker_opacity is not None else {}),
        )
        fig.add_trace(go.Scatter(
            x=bucket["x"], y=bucket["y"], mode="markers+text", name=f"{style['badge']} {style['label']}",
            text=bucket["text"], textposition="middle center", textfont=dict(size=text_size, color="#111827"),
            customdata=bucket["customdata"], hovertext=bucket["hover"], hoverinfo="text", marker=marker,
        ))

def _add_empty_placeholder(fig: go.Figure, annotations: list[dict[str, Any]], *, x: float, name: str, text: str) -> None:
    fig.add_trace(go.Scatter(x=[x], y=[float(_MIN_START_HOUR)], mode="markers", marker=dict(opacity=0, size=1),
                             showlegend=False, hoverinfo="skip", name=name))
    annotations.append(dict(text=text, x=x, y=13.0, showarrow=False, font=dict(size=13, color="#6B7280")))

def _add_now_indicator(
    shapes: list[dict[str, Any]], annotations: list[dict[str, Any]], current_dt: datetime, *,
    x0: float, x1: float, text_x: float, xanchor: str, font_size: int, bg_alpha: float,
) -> None:
    now_y = max(float(_MIN_START_HOUR), min(float(_MAX_END_HOUR), current_dt.hour + current_dt.minute / 60.0))
    shapes.append(dict(type="line", x0=x0, x1=x1, y0=now_y, y1=now_y, line=dict(color="#D32F2F", width=2.5, dash="dash")))
    annotations.append(dict(
        x=text_x, y=now_y, text=f"Now ({current_dt.strftime('%H:%M')})", xanchor=xanchor, yanchor="bottom",
        showarrow=False, font=dict(size=font_size, color="#D32F2F"), bgcolor=f"rgba(255,255,255,{bg_alpha})",
    ))

def _apply_calendar_layout(
    fig: go.Figure, *, title: str, shapes: list[dict[str, Any]], annotations: list[dict[str, Any]] | None,
    xaxis: dict[str, Any], yaxis: dict[str, Any] | None, legend_y: float, margin: dict[str, int], height: int,
) -> go.Figure:
    if yaxis is None:
        hour_ticks = list(range(_MIN_START_HOUR, _MAX_END_HOUR + 1))
        yaxis = dict(range=[float(_MAX_END_HOUR) + 0.3, float(_MIN_START_HOUR) - 0.3], tickvals=hour_ticks,
                     ticktext=[f"{h:02d}:00" for h in hour_ticks], showgrid=True, gridcolor="#E5E7EB", zeroline=False, title="Time of Day")
    kwargs: dict[str, Any] = dict(
        title=title, shapes=shapes, xaxis=xaxis, yaxis=yaxis, showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=legend_y, xanchor="center", x=0.5,
                    bgcolor="rgba(255,255,255,0.95)", bordercolor="#D1D5DB", borderwidth=1,
                    font=dict(size=12, color="#111827"), itemsizing="constant", tracegroupgap=12),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#111827"),
        margin=margin, template="plotly_white", clickmode="event+select", height=height,
    )
    if annotations is not None:
        kwargs["annotations"] = annotations
    fig.update_layout(**kwargs)
    return fig

def build_daily_calendar_figure(
    occurrences: list[CalendarOccurrence], *, selected_date: date, now: datetime | None = None,
) -> go.Figure:
    """Build an interactive daily hourly timeline (08:00-18:00) with current-time indicator."""
    target, current_dt = _coerce_date(selected_date, "selected_date"), (now if now is not None else datetime.now())
    day_occs = [o for o in occurrences if o.occurrence_date == target]
    fig, shapes, annotations = go.Figure(), [], []
    if not day_occs:
        _add_empty_placeholder(fig, annotations, x=0.5, name="Timeline", text=f"No classes or special events on {target.isoformat()}.")
        lane_count = 1
    else:
        placed, lane_count = _assign_overlap_lanes(day_occs)
        grouped: dict[str, dict[str, list[Any]]] = {}
        for occ, lane in placed:
            _add_occ_block(shapes, grouped, occ, lane + 0.06, lane + 0.94,
                           line_width=2.2 if occ.section_id is not None else 2.0, compact=lane_count > 3)
        _add_status_traces(fig, grouped, text_size=11, marker_size=12, marker_line_width=1.2)
    if target == current_dt.date():
        _add_now_indicator(shapes, annotations, current_dt, x0=0.0, x1=float(lane_count),
                           text_x=float(lane_count), xanchor="right", font_size=11, bg_alpha=0.85)
    return _apply_calendar_layout(
        fig, title=f"Daily Schedule - {DAY_NAME_BY_WEEKDAY[target.weekday()]}, {target.isoformat()}",
        shapes=shapes, annotations=annotations,
        xaxis=dict(range=[0.0, float(lane_count)], showticklabels=False, showgrid=False, zeroline=False, title="Scheduled Tracks"),
        yaxis=None, legend_y=-0.12, margin=dict(l=65, r=25, t=65, b=90), height=570,
    )

def build_weekly_calendar_figure(
    occurrences: list[CalendarOccurrence], *, selected_date: date, now: datetime | None = None,
) -> go.Figure:
    """Build an interactive Mon-Sun x 08:00-18:00 weekly grid highlighting current date and time."""
    target, current_dt = _coerce_date(selected_date, "selected_date"), (now if now is not None else datetime.now())
    week_start, week_end = get_view_date_range("Weekly", target)
    week_dates = _iter_dates(week_start, week_end)
    by_day_idx: dict[int, list[CalendarOccurrence]] = {idx: [] for idx in range(7)}
    for occ in occurrences:
        if week_start <= occ.occurrence_date <= week_end:
            by_day_idx[occ.occurrence_date.weekday()].append(occ)

    fig, shapes, annotations, grouped = go.Figure(), [], [], {}
    for col_idx, col_date in enumerate(week_dates):
        if col_date == current_dt.date() or col_date == target:
            is_today = col_date == current_dt.date()
            shapes.append(_rect_shape(
                col_idx - 0.48, col_idx + 0.48, float(_MIN_START_HOUR) - 0.25, float(_MAX_END_HOUR) + 0.25,
                fillcolor="rgba(211, 47, 47, 0.06)" if is_today else "rgba(21, 101, 192, 0.04)",
                color="#D32F2F" if is_today else "#90CAF9", width=1.5 if is_today else 1.0,
            ))
    for col_idx in range(7):
        if by_day_idx[col_idx]:
            placed, lane_count = _assign_overlap_lanes(by_day_idx[col_idx])
            col_left, lane_width = col_idx - 0.44, 0.88 / lane_count
            for occ, lane in placed:
                _add_occ_block(shapes, grouped, occ, col_left + lane * lane_width + 0.015,
                               col_left + (lane + 1) * lane_width - 0.015, line_width=1.8, compact=True)

    if not grouped:
        _add_empty_placeholder(fig, annotations, x=3.0, name="Weekly Grid",
                               text="No classes or special events match the active filters for this week.")
    else:
        _add_status_traces(fig, grouped, text_size=9, marker_size=10, marker_line_width=1.0)
    if week_start <= current_dt.date() <= week_end:
        today_col = current_dt.date().weekday()
        _add_now_indicator(shapes, annotations, current_dt, x0=today_col - 0.48, x1=today_col + 0.48,
                           text_x=today_col, xanchor="center", font_size=10, bg_alpha=0.88)

    x_labels = [f"{DAY_NAME_BY_WEEKDAY[d.weekday()]}<br>{d.strftime('%b %d')}" + (" (Today)" if d == current_dt.date() else "") for d in week_dates]
    return _apply_calendar_layout(
        fig, title=f"Weekly Schedule - {week_start.isoformat()} to {week_end.isoformat()}",
        shapes=shapes, annotations=annotations,
        xaxis=dict(range=[-0.55, 6.55], tickvals=list(range(7)), ticktext=x_labels, showgrid=True, gridcolor="#E5E7EB", zeroline=False, side="top"),
        yaxis=None, legend_y=-0.08, margin=dict(l=65, r=25, t=95, b=85), height=620,
    )

def build_monthly_calendar_figure(
    occurrences: list[CalendarOccurrence], *, selected_date: date, now: datetime | None = None,
) -> go.Figure:
    """Build a 7-column monthly calendar tile grid with class counts, status badges, and today border."""
    target, current_dt = _coerce_date(selected_date, "selected_date"), (now if now is not None else datetime.now())
    month_start, month_end = get_view_date_range("Monthly", target)
    by_date: dict[date, list[CalendarOccurrence]] = {}
    for occ in occurrences:
        if month_start <= occ.occurrence_date <= month_end:
            by_date.setdefault(occ.occurrence_date, []).append(occ)

    cal_weeks = calendar.Calendar(firstweekday=0).monthdatescalendar(target.year, target.month)
    num_weeks = len(cal_weeks)
    fig, shapes, grouped = go.Figure(), [], {}
    for row_idx, week in enumerate(cal_weeks):
        for col_idx, cell_date in enumerate(week):
            in_month, is_today = cell_date.month == target.month, cell_date == current_dt.date()
            day_occs = by_date.get(cell_date, []) if in_month else []
            class_occs = [o for o in day_occs if o.section_id is not None]
            conflicts = sum(o.status == "conflict" for o in class_occs)
            unstaffed = sum(o.status == "unstaffed" for o in class_occs)
            cancelled = sum(o.status == "cancelled" for o in class_occs)
            has_holiday, has_exam = any(o.status == "holiday" for o in day_occs), any(o.status == "examination" for o in day_occs)
            present = {o.status for o in day_occs}
            dom_status = next((s for s in CALENDAR_STATUS_PRIORITY if s in present), "scheduled") if day_occs else None

            fill_color, border_color, border_width = (
                ("#F9FAFB", "#E5E7EB", 1.0) if not in_month
                else (CALENDAR_STATUS_STYLES[dom_status]["fill"], CALENDAR_STATUS_STYLES[dom_status]["color"], 1.5) if dom_status
                else ("#FFFFFF", "#D1D5DB", 1.0)
            )
            if is_today:
                border_color, border_width = "#D32F2F", 3.2
            elif cell_date == target and in_month:
                border_color, border_width = "#111827", 2.4
            shapes.append(_rect_shape(col_idx - 0.46, col_idx + 0.46, row_idx - 0.44, row_idx + 0.44,
                                      fillcolor=fill_color, color=border_color, width=border_width))
            if not in_month:
                cell_text = f"<span style='color:#9CA3AF'>{cell_date.day}</span>"
                hover_text = f"{cell_date.isoformat()} (outside {target.strftime('%B')})"
            else:
                badges = [
                    f"{CALENDAR_STATUS_STYLES[st]['badge']}{lbl}"
                    for cond, st, lbl in (
                        (conflicts, "conflict", str(conflicts)), (unstaffed, "unstaffed", str(unstaffed)),
                        (has_exam, "examination", "Exam"), (has_holiday, "holiday", "Hol"),
                        (cancelled and not has_holiday, "cancelled", str(cancelled)),
                    ) if cond
                ]
                cell_lines = [f"<b>{cell_date.day}</b>" + (" ★Today" if is_today else "")]
                if class_occs:
                    cell_lines.append(f"{len(class_occs)} cls")
                if badges:
                    cell_lines.append(" ".join(badges))
                cell_text = "<br>".join(cell_lines)
                special_titles = sorted({o.special_event_title for o in day_occs if o.special_event_title})
                hover_lines = [
                    f"<b>{cell_date.isoformat()} ({DAY_NAME_BY_WEEKDAY[cell_date.weekday()]})</b>",
                    f"Classes: {len(class_occs)}", f"Conflicts: {conflicts} | Unstaffed: {unstaffed} | Cancelled: {cancelled}",
                ] + (["Special Events: " + "; ".join(special_titles)] if special_titles else [])
                hover_text = "<br>".join(hover_lines)
            _append_bucket(grouped, dom_status if (in_month and dom_status is not None) else "_empty",
                           col_idx, row_idx, cell_text, hover_text, cell_date.isoformat())

    if "_empty" in grouped:
        empty = grouped.pop("_empty")
        fig.add_trace(go.Scatter(
            x=empty["x"], y=empty["y"], mode="text", name="Open Day", text=empty["text"],
            textposition="middle center", textfont=dict(size=11, color="#374151"),
            customdata=empty["customdata"], hovertext=empty["hover"], hoverinfo="text", showlegend=False,
        ))
    _add_status_traces(fig, grouped, text_size=10, marker_size=9, marker_opacity=0.75)

    return _apply_calendar_layout(
        fig, title=f"Monthly Schedule - {target.strftime('%B %Y')}", shapes=shapes, annotations=None,
        xaxis=dict(range=[-0.55, 6.55], tickvals=list(range(7)), ticktext=list(WEEK_DAYS), showgrid=False, zeroline=False, side="top"),
        yaxis=dict(range=[num_weeks - 0.48, -0.52], tickvals=list(range(num_weeks)), ticktext=[f"W{idx + 1}" for idx in range(num_weeks)], showgrid=False, zeroline=False),
        legend_y=-0.08, margin=dict(l=45, r=20, t=80, b=80), height=560,
    )


_NAVY_SCHEDULED_LIGHT: tuple[tuple[str, str, str, str], ...] = (
    ("#E1F0EE", "#0B6E6E", "#103B3B", "#0B6E6E"),  # Deep Petrol-Teal
    ("#E2F3EB", "#1E7A56", "#124732", "#1E7A56"),  # Mineral Sage
    ("#EAE8E2", "#4E534F", "#181A19", "#4E534F"),  # Warm Travertine
)
_NAVY_SCHEDULED_DARK: tuple[tuple[str, str, str, str], ...] = (
    ("#122D2C", "#34B8AE", "#F2F1ED", "#88DCD5"),
    ("#112B21", "#4ADE9F", "#F2F1ED", "#8AEBC2"),
    ("#242A27", "#8B8D86", "#F2F1ED", "#B5B4AC"),
)
_GRID_CARD_LIGHT: dict[str, tuple[str, str, str, str]] = {
    "conflict": ("#FBE9E4", "#C24124", "#7C2412", "#C24124"),
    "unstaffed": ("#FAF0D7", "#9A6300", "#6B4400", "#9A6300"),
    "examination": ("#E3EEF4", "#235669", "#153642", "#235669"),
    "holiday": ("#E2F3EB", "#1E7A56", "#124732", "#1E7A56"),
    "cancelled": ("#E6E4DD", "#626763", "#4E534F", "#626763"),
}
_GRID_CARD_DARK: dict[str, tuple[str, str, str, str]] = {
    "conflict": ("#2F1914", "#EE6C4D", "#F9B8A6", "#EE6C4D"),
    "unstaffed": ("#2D230E", "#EAB348", "#F7D78C", "#EAB348"),
    "examination": ("#182D35", "#82C7DE", "#D5EEF6", "#82C7DE"),
    "holiday": ("#112B21", "#4ADE9F", "#8AEBC2", "#4ADE9F"),
    "cancelled": ("#242A27", "#686E6A", "#B5B4AC", "#8B8D86"),
}


def _fmt_12h_short(hour: int) -> str:
    h = int(hour) % 24
    return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"


def _card_palette(occ: CalendarOccurrence, dark_mode: bool) -> tuple[str, str, str, str]:
    if occ.status == "scheduled":
        variants = _NAVY_SCHEDULED_DARK if dark_mode else _NAVY_SCHEDULED_LIGHT
        key = occ.course_id or occ.title or occ.occurrence_id
        return variants[sum(ord(ch) for ch in key) % len(variants)]
    table = _GRID_CARD_DARK if dark_mode else _GRID_CARD_LIGHT
    return table.get(occ.status, (_NAVY_SCHEDULED_DARK if dark_mode else _NAVY_SCHEDULED_LIGHT)[0])


def _grid_theme_tokens(dark_mode: bool, light_tint: str) -> tuple[str, str, str, str, str, str, str, str, str]:
    if dark_mode:
        return (
            "#161918",
            "#1C201E", "#161918", "#2C322F", "#F2F1ED", "#B5B4AC", "#8B8D86",
            "rgba(52, 184, 174, 0.08)", "0 0 0 1px #2C322F",
        )
    spec = get_light_tint_spec(light_tint)
    return (
        spec["frame_grad"], spec["surface_bg"], spec["sidebar_bg"], spec["border_col"],
        "#181A19", "#4E534F", "#626763", "rgba(11, 110, 110, 0.05)", "0 0 0 1px #D5D2C8",
    )


def _build_monthly_grid_html(
    occurrences: list[CalendarOccurrence],
    *,
    target: date,
    current_dt: datetime,
    dark_mode: bool,
    light_tint: str,
    selected_occurrence_id: str | None,
) -> str:
    m_start, m_end = get_view_date_range("Monthly", target)
    by_date: dict[date, list[CalendarOccurrence]] = {}
    for occ in occurrences:
        if m_start <= occ.occurrence_date <= m_end:
            by_date.setdefault(occ.occurrence_date, []).append(occ)
    for items in by_date.values():
        # Put all-day Holiday/Examination special banners first so they are never hidden behind class pills.
        items.sort(key=lambda o: (0 if (o.section_id is None and o.status in ("holiday", "examination")) else 1, o.start_hour, o.end_hour, o.occurrence_id))

    cal_weeks = calendar.Calendar(firstweekday=0).monthdatescalendar(target.year, target.month)
    frame_bg, card_bg, hdr_bg, line_col, hdr_txt, time_txt, sub_txt, today_bg, shadow = _grid_theme_tokens(dark_mode, light_tint)
    outside_bg = "#161918" if dark_mode else get_light_tint_spec(light_tint)["page_bg"]
    sel_ring = "#34B8AE" if dark_mode else "#0B6E6E"
    has_weekend_items = any(d.weekday() >= 5 and bool(by_date.get(d)) for wk in cal_weeks for d in wk if d.month == target.month)
    m_cols = "repeat(7, minmax(0, 1fr))" if has_weekend_items else "repeat(5, minmax(0, 1.35fr)) repeat(2, minmax(0, 0.72fr))"

    hdr_cells = "".join(f"<div class='sg-m-hdr'>{d.upper()}</div>" for d in WEEK_DAYS)
    seen_statuses: set[str] = set()
    cells_html: list[str] = []
    max_pills = 3

    for week in cal_weeks:
        for cell_date in week:
            in_month = cell_date.month == target.month
            is_today = cell_date == current_dt.date()
            is_sel_day = cell_date == target and in_month
            day_occs = by_date.get(cell_date, []) if in_month else []
            for occ in day_occs:
                seen_statuses.add(occ.status)

            pills: list[str] = []
            for occ in day_occs[:max_pills]:
                fill, border, title_col, sub_col = _card_palette(occ, dark_mode)
                occ_attr = _html.escape(occ.occurrence_id, quote=True)
                sel_cls = " sg-selected" if occ.occurrence_id == selected_occurrence_id else ""
                hover_tip = _html.escape(occ.details, quote=True)
                prefix = f"{CALENDAR_STATUS_STYLES[occ.status]['badge']} " if occ.section_id is None else f"{_fmt_12h_short(occ.start_hour)} "
                label = _html.escape(f"{prefix}{occ.course_id}" if occ.section_id else f"{prefix}{occ.title}")
                strike = "text-decoration:line-through;opacity:0.82;" if occ.status == "cancelled" else ""
                dashed = "border-style:dashed;" if occ.section_id is None else ""
                pills.append(
                    f"<div class='sg-card sg-m-pill{sel_cls}' data-occ-id='{occ_attr}' title='{hover_tip}' "
                    f"style='background:{fill};border:1px solid {line_col};border-left:3px solid {border};color:{title_col};{dashed}{strike}'>{label}</div>"
                )
            overflow = len(day_occs) - max_pills
            if overflow > 0:
                pills.append(
                    f"<div class='sg-m-more' data-jump-date='{cell_date.isoformat()}' title='Open full daily schedule for {cell_date.isoformat()}'>+{overflow} more</div>"
                )

            bg_style = f"background:{outside_bg};opacity:0.52;" if not in_month else (f"background:{today_bg};" if is_today else "")
            sel_style = f"box-shadow:inset 0 0 0 2px {sel_ring};" if is_sel_day else ""
            today_pill = " <span class='sg-today-pill'>Today</span>" if is_today else ""
            cls_count = sum(1 for o in day_occs if o.section_id is not None)
            cnt_badge = f"<span class='sg-m-cnt'>{cls_count}</span>" if (in_month and cls_count > 0 and not is_today) else ""
            jump_attr = f" data-jump-date='{cell_date.isoformat()}'" if in_month else ""
            cells_html.append(
                f"<div class='sg-m-cell'{jump_attr} style='{bg_style}{sel_style}' title='Click to view schedule for {cell_date.isoformat()}'>"
                f"<div class='sg-m-day-top'>"
                f"<span class='sg-m-day-num'>{cell_date.day}</span><span>{today_pill}{cnt_badge}</span></div>"
                f"<div class='sg-m-pills'>{''.join(pills)}</div></div>"
            )

    legend_statuses = [s for s in ("scheduled", "conflict", "unstaffed", "examination", "holiday", "cancelled") if s in seen_statuses] or ["scheduled"]
    legend_items: list[str] = []
    for st_key in legend_statuses:
        dummy = CalendarOccurrence(
            occurrence_id="", occurrence_date=target, day="Mon", start_hour=8, end_hour=9,
            status=st_key, symbol="", color="", title="", section_id="X", course_id="CS101",
            course_name="", instructor_id="", instructor_name="", instructor_active=True,
            room_id="", building="", floor=1, enrolled_count=0, capacity=0, is_pinned=False,
            conflict_categories=[], special_event_title=None, details="",
        )
        fill, border, _, _ = _card_palette(dummy, dark_mode)
        lbl = CALENDAR_STATUS_STYLES[st_key]["label"]
        legend_items.append(
            f"<span class='sg-leg-item'><span class='sg-leg-swatch' style='background:{fill};border-color:{border};'></span>{lbl}</span>"
        )

    month_title = _html.escape(target.strftime("%B %Y"))
    return f"""<style>
.sg-frame {{ background:{frame_bg}; padding:0; border-radius:12px; box-shadow:{shadow}; margin:4px 0 12px; }}
.sg-shell {{ background:{card_bg}; border-radius:12px; overflow:hidden; border:1px solid {line_col}; font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }}
.sg-m-title {{ padding:11px 16px; background:{hdr_bg}; border-bottom:1px solid {line_col}; font-size:15px; font-weight:700; color:{hdr_txt}; display:flex; justify-content:space-between; align-items:center; letter-spacing:-0.015em; }}
.sg-m-title-sub {{ font-size:12px; font-weight:500; color:{sub_txt}; }}
.sg-m-hdr-row {{ display:grid; grid-template-columns:{m_cols}; background:{hdr_bg}; border-bottom:1px solid {line_col}; }}
.sg-m-hdr {{ text-align:center; padding:8px 4px; font-size:11px; font-weight:600; letter-spacing:0.06em; color:{sub_txt}; border-right:1px solid {line_col}; }}
.sg-m-hdr:last-child {{ border-right:none; }}
.sg-m-grid {{ display:grid; grid-template-columns:{m_cols}; }}
.sg-m-cell {{ min-height:110px; padding:6px; border-right:1px solid {line_col}; border-bottom:1px solid {line_col}; box-sizing:border-box; display:flex; flex-direction:column; gap:4px; transition:background 0.12s ease; }}
.sg-m-cell[data-jump-date] {{ cursor:pointer; }}
.sg-m-cell[data-jump-date]:hover {{ background:{today_bg}; }}
.sg-m-cell:nth-child(7n) {{ border-right:none; }}
.sg-m-day-top {{ display:flex; align-items:center; justify-content:space-between; cursor:pointer; padding:1px 2px; border-radius:6px; }}
.sg-m-day-top:hover {{ background:{today_bg}; }}
.sg-m-day-num {{ font-size:12.5px; font-weight:600; color:{hdr_txt}; font-variant-numeric:tabular-nums; }}
.sg-m-cnt {{ font-size:10px; font-weight:600; color:{sub_txt}; background:{today_bg}; padding:1px 6px; border-radius:999px; font-variant-numeric:tabular-nums; }}
.sg-today-pill {{ display:inline-block; padding:1px 7px; border-radius:4px; font-family:'Geist Mono',ui-monospace,monospace; font-size:10px; font-weight:600; background:#0B6E6E; color:#FFFFFF; }}
.sg-m-pills {{ display:flex; flex-direction:column; gap:3px; }}
.sg-m-pill {{ position:static; border-radius:5px; padding:3px 7px; font-size:11.5px; font-weight:600; line-height:1.25; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; cursor:pointer; font-variant-numeric:tabular-nums; transition:transform 0.12s ease, box-shadow 0.12s ease; }}
.sg-m-pill:hover {{ transform:translateY(-1px); box-shadow:0 3px 8px rgba(24,24,22,0.14); }}
.sg-m-pill.sg-selected {{ box-shadow:0 0 0 2px {sel_ring}; }}
.sg-m-more {{ font-size:11px; font-weight:600; color:{sel_ring}; padding:2px 6px; border-radius:5px; cursor:pointer; align-self:flex-start; }}
.sg-m-more:hover {{ background:{today_bg}; text-decoration:underline; }}
.sg-legend {{ display:flex; flex-wrap:wrap; justify-content:center; gap:10px 18px; padding:9px 14px; background:{hdr_bg}; border-top:1px solid {line_col}; font-size:11.5px; font-weight:600; color:{time_txt}; }}
.sg-leg-item {{ display:inline-flex; align-items:center; gap:6px; }}
.sg-leg-swatch {{ width:10px; height:10px; border-radius:999px; border:1.5px solid; display:inline-block; }}
</style>
<div class='sg-frame'><div class='sg-shell'>
<div class='sg-m-title'><span>{month_title}</span><span class='sg-m-title-sub'>Click any day to view that day's schedule popup, or click a class pill for details</span></div>
<div class='sg-m-hdr-row'>{hdr_cells}</div>
<div class='sg-m-grid'>{''.join(cells_html)}</div>
<div class='sg-legend'>{''.join(legend_items)}</div>
</div></div>"""


def _assign_clustered_lanes(items: list[CalendarOccurrence]) -> list[tuple[CalendarOccurrence, int, int]]:
    """Group overlapping occurrences into independent connected clusters so non-overlapping slots stay 100% wide."""
    if not items:
        return []
    ordered = sorted(items, key=lambda o: (o.start_hour, -o.end_hour, o.occurrence_id))
    clusters: list[list[CalendarOccurrence]] = []
    cur_cluster: list[CalendarOccurrence] = []
    cur_max_end = -1
    for occ in ordered:
        if not cur_cluster or occ.start_hour < cur_max_end:
            cur_cluster.append(occ)
            cur_max_end = max(cur_max_end, occ.end_hour)
        else:
            clusters.append(cur_cluster)
            cur_cluster = [occ]
            cur_max_end = occ.end_hour
    if cur_cluster:
        clusters.append(cur_cluster)

    placed_all: list[tuple[CalendarOccurrence, int, int]] = []
    for cluster in clusters:
        lane_ends: list[int] = []
        cluster_placed: list[tuple[CalendarOccurrence, int]] = []
        for occ in cluster:
            lane_idx = next((i for i, end_h in enumerate(lane_ends) if end_h <= occ.start_hour), None)
            if lane_idx is None:
                lane_idx = len(lane_ends)
                lane_ends.append(occ.end_hour)
            else:
                lane_ends[lane_idx] = occ.end_hour
            cluster_placed.append((occ, lane_idx))
        total_lanes = max(1, len(lane_ends))
        for occ, lane_idx in cluster_placed:
            placed_all.append((occ, lane_idx, total_lanes))
    return placed_all


def build_schedule_grid_html(
    occurrences: list[CalendarOccurrence],
    *,
    view_mode: str = "Weekly",
    selected_date: date,
    now: datetime | None = None,
    dark_mode: bool = False,
    light_tint: str = DEFAULT_LIGHT_TINT,
    selected_occurrence_id: str | None = None,
) -> str:
    """Build a crisp rounded-pastel HTML/CSS Daily, Weekly, or Monthly schedule grid in Navy-family tones."""
    target = _coerce_date(selected_date, "selected_date")
    current_dt = now if now is not None else datetime.now()
    if view_mode == "Monthly":
        return _build_monthly_grid_html(
            occurrences,
            target=target,
            current_dt=current_dt,
            dark_mode=dark_mode,
            light_tint=light_tint,
            selected_occurrence_id=selected_occurrence_id,
        )
    if view_mode == "Daily":
        dates = [target]
    else:
        w_start, w_end = get_view_date_range("Weekly", target)
        all_week = _iter_dates(w_start, w_end)
        has_weekend = any(o.occurrence_date.weekday() >= 5 for o in occurrences if w_start <= o.occurrence_date <= w_end)
        dates = all_week if (has_weekend or target.weekday() >= 5) else all_week[:5]

    all_day_by_date: dict[date, list[CalendarOccurrence]] = {d: [] for d in dates}
    by_date: dict[date, list[CalendarOccurrence]] = {d: [] for d in dates}
    for occ in occurrences:
        if occ.occurrence_date not in by_date:
            continue
        is_all_day = occ.section_id is None and occ.start_hour <= _MIN_START_HOUR and occ.end_hour >= _MAX_END_HOUR
        if is_all_day:
            all_day_by_date[occ.occurrence_date].append(occ)
        else:
            by_date[occ.occurrence_date].append(occ)

    row_h = 56
    hours = list(range(_MIN_START_HOUR, _MAX_END_HOUR + 1))
    total_h = (len(hours) - 1) * row_h
    frame_bg, card_bg, hdr_bg, line_col, hdr_txt, time_txt, sub_txt, today_bg, shadow = _grid_theme_tokens(dark_mode, light_tint)

    col_count = len(dates)
    time_col_w = 72
    grid_tpl = f"{time_col_w}px repeat({col_count}, minmax(0, 1fr))"

    header_cells = ["<div class='sg-corner'></div>"]
    for d in dates:
        day_lbl = DAY_NAME_BY_WEEKDAY[d.weekday()].upper()
        is_today = d == current_dt.date()
        today_badge = " <span class='sg-today-pill'>Today</span>" if is_today else ""
        cls = "sg-day-hdr sg-today-hdr" if is_today else "sg-day-hdr"
        # Fantastical DayTicker busyness dots (Petrol = scheduled, Terracotta = conflict, Ochre = unstaffed)
        d_items = by_date[d]
        dots: list[str] = []
        for it in d_items[:6]:
            dot_c = (
                ("#EE6C4D" if dark_mode else "#C24124") if it.status == "conflict"
                else (("#EAB348" if dark_mode else "#9A6300") if it.status == "unstaffed"
                      else ("#34B8AE" if dark_mode else "#0B6E6E"))
            )
            dots.append(f"<span class='sg-ticker-dot' style='background:{dot_c};'></span>")
        ticker_html = f"<div class='sg-day-ticker'>{''.join(dots)}</div>" if dots else "<div class='sg-day-ticker'></div>"
        header_cells.append(
            f"<div class='{cls}'><div>{day_lbl}{today_badge}</div>"
            f"<div class='sg-day-sub'>{d.strftime('%b %d')}</div>{ticker_html}</div>"
        )

    seen_statuses: set[str] = set()
    has_any_all_day = any(all_day_by_date[d] for d in dates)
    all_day_row_html = ""
    if has_any_all_day:
        ad_cells = ["<div class='sg-ad-lbl'>All Day</div>"]
        for d in dates:
            ad_pills: list[str] = []
            for occ in all_day_by_date[d]:
                seen_statuses.add(occ.status)
                fill, border, title_col, _ = _card_palette(occ, dark_mode)
                occ_attr = _html.escape(occ.occurrence_id, quote=True)
                sel_cls = " sg-selected" if occ.occurrence_id == selected_occurrence_id else ""
                hover_tip = _html.escape(occ.details, quote=True)
                badge = CALENDAR_STATUS_STYLES[occ.status]["badge"]
                ad_pills.append(
                    f"<div class='sg-card sg-ad-pill{sel_cls}' data-occ-id='{occ_attr}' title='{hover_tip}' "
                    f"style='background:{fill};border:1px dashed {border};color:{title_col};'>{badge} {_html.escape(occ.title)}</div>"
                )
            ad_cells.append(f"<div class='sg-ad-cell'>{''.join(ad_pills)}</div>")
        all_day_row_html = f"<div class='sg-ad-row' style='grid-template-columns:{grid_tpl};'>{''.join(ad_cells)}</div>"

    has_today = any(d == current_dt.date() for d in dates)
    now_top: float | None = None
    now_gutter_html = ""
    if has_today:
        raw_hr = current_dt.hour + current_dt.minute / 60.0
        clamped_hr = min(float(_MAX_END_HOUR), max(float(_MIN_START_HOUR), raw_hr))
        now_top = (clamped_hr - _MIN_START_HOUR) * row_h
        now_gutter_html = (
            f"<div class='sg-now-gutter' style='top:{now_top:.1f}px;'>"
            f"{current_dt.strftime('%I:%M %p').lstrip('0')}</div>"
        )

    time_labels_html = "".join(
        f"<div class='sg-time-slot' style='height:{row_h}px;'>{_fmt_12h_short(h)}</div>"
        for h in hours[:-1]
    ) + f"<div class='sg-time-end-row'>{_fmt_12h_short(hours[-1])}</div>{now_gutter_html}"

    day_cols_html: list[str] = []
    for d in dates:
        is_today = d == current_dt.date()
        day_items = by_date[d]
        placed = _assign_clustered_lanes(day_items)

        hour_lines = "".join(
            f"<div class='sg-hour-cell' style='height:{row_h}px;'></div>"
            for _ in range(len(hours) - 1)
        )

        cards_html: list[str] = []
        for occ, lane, cluster_lanes in placed:
            seen_statuses.add(occ.status)
            fill, border, title_col, sub_col = _card_palette(occ, dark_mode)
            top_px = max(0, (occ.start_hour - _MIN_START_HOUR) * row_h) + 3
            span_h = max(1, occ.end_hour - occ.start_hour)
            height_px = max(28, span_h * row_h - 6)
            width_pct = 100.0 / cluster_lanes
            left_pct = lane * width_pct

            card_title = _html.escape(f"{occ.course_id} · {occ.section_id}" if (occ.section_id and cluster_lanes == 1) else (occ.course_id if occ.section_id else occ.title))
            time_str = f"{_fmt_12h_short(occ.start_hour)} – {_fmt_12h_short(occ.end_hour)}"
            sub_parts = [time_str]
            if occ.room_id:
                sub_parts.append(occ.room_id)
            if span_h >= 2 and occ.instructor_name and cluster_lanes <= 2:
                sub_parts.append(occ.instructor_name)
            card_sub = _html.escape(" · ".join(sub_parts))
            hover_tip = _html.escape(occ.details, quote=True)
            strike = "text-decoration:line-through;opacity:0.85;" if occ.status == "cancelled" else ""
            dashed = "border-style:dashed;" if occ.section_id is None else ""
            occ_attr = _html.escape(occ.occurrence_id, quote=True)
            sel_cls = " sg-selected" if occ.occurrence_id == selected_occurrence_id else ""
            hatch_cls = " sg-hatched" if occ.status == "cancelled" else ""

            cards_html.append(
                f"<div class='sg-card{sel_cls}{hatch_cls}' data-occ-id='{occ_attr}' title='{hover_tip}' style='"
                f"top:{top_px}px;height:{height_px}px;"
                f"left:calc({left_pct:.3f}% + 3px);width:calc({width_pct:.3f}% - 6px);"
                f"background:{fill};border:1px solid {line_col};border-left:3px solid {border};{dashed}'>"
                f"<div class='sg-card-title' style='color:{title_col};{strike}'>{card_title}</div>"
                f"<div class='sg-card-sub' style='color:{sub_col};'>{card_sub}</div>"
                f"</div>"
            )

        now_html = ""
        if is_today and now_top is not None:
            now_html = f"<div class='sg-now-line' style='top:{now_top:.1f}px;'><span class='sg-now-dot'></span></div>"

        col_bg = f"background:{today_bg};" if is_today else ""
        day_cols_html.append(
            f"<div class='sg-day-col' style='height:{total_h + 20}px;{col_bg}'>"
            f"{hour_lines}{''.join(cards_html)}{now_html}</div>"
        )

    legend_statuses = [s for s in ("scheduled", "conflict", "unstaffed", "examination", "holiday", "cancelled") if s in seen_statuses] or ["scheduled"]
    legend_items: list[str] = []
    for st_key in legend_statuses:
        dummy = CalendarOccurrence(
            occurrence_id="", occurrence_date=target, day="Mon", start_hour=8, end_hour=9,
            status=st_key, symbol="", color="", title="", section_id="X", course_id="CS101",
            course_name="", instructor_id="", instructor_name="", instructor_active=True,
            room_id="", building="", floor=1, enrolled_count=0, capacity=0, is_pinned=False,
            conflict_categories=[], special_event_title=None, details="",
        )
        fill, border, _, _ = _card_palette(dummy, dark_mode)
        lbl = CALENDAR_STATUS_STYLES[st_key]["label"]
        legend_items.append(
            f"<span class='sg-leg-item'><span class='sg-leg-swatch' style='background:{fill};border-color:{border};'></span>{lbl}</span>"
        )

    return f"""<style>
.sg-frame {{ background:{frame_bg}; padding:0; border-radius:8px; box-shadow:{shadow}; margin:4px 0 12px; }}
.sg-shell {{ background:{card_bg}; border-radius:8px; overflow:hidden; border:1px solid {line_col}; font-family:'Geist','Plus Jakarta Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }}
.sg-hdr-row {{ display:grid; background:{hdr_bg}; border-bottom:1px solid {line_col}; }}
.sg-corner {{ border-right:1px solid {line_col}; }}
.sg-day-hdr {{ text-align:center; padding:8px 6px 6px; font-size:11.5px; font-weight:600; letter-spacing:0.06em; color:{hdr_txt}; border-right:1px solid {line_col}; }}
.sg-day-hdr:last-child {{ border-right:none; }}
.sg-day-sub {{ font-family:'Geist Mono',ui-monospace,monospace; font-size:10.5px; font-weight:500; letter-spacing:0; color:{sub_txt}; margin-top:2px; font-variant-numeric:tabular-nums; }}
.sg-day-ticker {{ display:flex; justify-content:center; align-items:center; gap:3px; height:8px; margin-top:3px; }}
.sg-ticker-dot {{ width:5px; height:5px; border-radius:50%; display:inline-block; }}
.sg-today-pill {{ display:inline-block; margin-left:4px; padding:1px 6px; border-radius:4px; font-family:'Geist Mono',ui-monospace,monospace; font-size:9.5px; font-weight:600; letter-spacing:0; background:#0B6E6E; color:#FFFFFF; vertical-align:middle; }}
.sg-ad-row {{ display:grid; background:{hdr_bg}; border-bottom:1px solid {line_col}; }}
.sg-ad-lbl {{ font-family:'Geist Mono',ui-monospace,monospace; font-size:10px; font-weight:600; color:{sub_txt}; text-align:right; padding:6px 8px 6px 4px; border-right:1px solid {line_col}; text-transform:uppercase; letter-spacing:0.05em; }}
.sg-ad-cell {{ padding:4px 5px; border-right:1px solid {line_col}; display:flex; flex-direction:column; gap:3px; }}
.sg-ad-cell:last-child {{ border-right:none; }}
.sg-ad-pill {{ position:static !important; border-radius:4px; padding:3px 7px; font-size:11.5px; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; cursor:pointer; }}
.sg-body {{ display:grid; }}
.sg-time-col {{ border-right:1px solid {line_col}; position:relative; background:{card_bg}; }}
.sg-time-slot {{ padding:4px 9px 0 0; text-align:right; font-family:'Geist Mono',ui-monospace,Consolas,monospace; font-size:11px; font-weight:500; color:{sub_txt}; border-bottom:1px solid {line_col}; box-sizing:border-box; font-variant-numeric:tabular-nums; }}
.sg-time-end-row {{ height:20px; padding:2px 9px 0 0; text-align:right; font-family:'Geist Mono',ui-monospace,Consolas,monospace; font-size:10.5px; font-weight:500; color:{sub_txt}; box-sizing:border-box; font-variant-numeric:tabular-nums; }}
.sg-now-gutter {{ position:absolute; right:4px; transform:translateY(-50%); background:#C24124; color:#FFFFFF; font-family:'Geist Mono',ui-monospace,monospace; font-size:9.5px; font-weight:600; padding:1px 5px; border-radius:4px; z-index:20; white-space:nowrap; font-variant-numeric:tabular-nums; }}
.sg-day-col {{ position:relative; border-right:1px solid {line_col}; box-sizing:border-box; }}
.sg-day-col:last-child {{ border-right:none; }}
.sg-hour-cell {{ border-bottom:1px solid {line_col}; box-sizing:border-box; }}
.sg-card {{ position:absolute; border-radius:5px; padding:5px 8px; box-sizing:border-box; overflow:hidden; cursor:pointer; transition:transform 140ms cubic-bezier(0.16, 1, 0.3, 1), box-shadow 140ms ease; }}
.sg-card:hover {{ z-index:20; transform:translateY(-1px); box-shadow:0 5px 14px -4px rgba(24,26,25,0.16); }}
.sg-card.sg-selected {{ z-index:18; box-shadow:0 0 0 2px {card_bg}, 0 0 0 4px {'#34B8AE' if dark_mode else '#0B6E6E'}; }}
.sg-card-title {{ font-size:12.5px; font-weight:600; line-height:1.22; letter-spacing:-0.01em; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sg-card-sub {{ font-family:'Geist Mono',ui-monospace,Consolas,monospace; font-size:10.5px; font-weight:500; line-height:1.25; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-variant-numeric:tabular-nums; }}
.sg-now-line {{ position:absolute; left:0; right:0; border-top:2px solid {'#EE6C4D' if dark_mode else '#C24124'}; z-index:15; pointer-events:none; }}
.sg-now-dot {{ position:absolute; left:-5px; top:-5px; width:9px; height:9px; border-radius:50%; background:{'#EE6C4D' if dark_mode else '#C24124'}; box-shadow:0 0 0 3px rgba(194,65,36,0.25); }}
.sg-legend {{ display:flex; flex-wrap:wrap; justify-content:center; gap:10px 18px; padding:8px 14px; background:{hdr_bg}; border-top:1px solid {line_col}; font-family:'Geist Mono',ui-monospace,monospace; font-size:11px; font-weight:500; color:{time_txt}; }}
.sg-leg-item {{ display:inline-flex; align-items:center; gap:6px; }}
.sg-leg-swatch {{ width:9px; height:9px; border-radius:999px; border:1.5px solid; display:inline-block; }}
</style>
<div class='sg-frame'><div class='sg-shell'>
<div class='sg-hdr-row' style='grid-template-columns:{grid_tpl};'>{''.join(header_cells)}</div>
{all_day_row_html}
<div class='sg-body' style='grid-template-columns:{grid_tpl};'><div class='sg-time-col' style='height:{total_h + 20}px;'>{time_labels_html}</div>{''.join(day_cols_html)}</div>
<div class='sg-legend'>{''.join(legend_items)}</div>
</div></div>"""


_SCHEDULE_GRID_COMPONENT: Any = None


def render_custom_schedule_grid(grid_html: str, *, key: str = "schedule_grid") -> dict[str, Any] | None:
    """Render any pre-built clickable schedule-grid HTML in the shared Streamlit component."""
    global _SCHEDULE_GRID_COMPONENT
    if _SCHEDULE_GRID_COMPONENT is None:
        import streamlit.components.v1 as components

        comp_dir = Path(__file__).resolve().parent / "components" / "schedule_grid"
        _SCHEDULE_GRID_COMPONENT = components.declare_component("schedule_grid", path=str(comp_dir))
    res = _SCHEDULE_GRID_COMPONENT(grid_html=grid_html, key=key, default=None)
    return res if isinstance(res, dict) else None


def render_schedule_grid(
    occurrences: list[CalendarOccurrence],
    *,
    view_mode: str = "Weekly",
    selected_date: date,
    now: datetime | None = None,
    dark_mode: bool = False,
    light_tint: str = DEFAULT_LIGHT_TINT,
    selected_occurrence_id: str | None = None,
    key: str = "schedule_grid",
) -> dict[str, Any] | None:
    """Render the clickable HTML/CSS pastel schedule grid component in Streamlit."""
    grid_html = build_schedule_grid_html(
        occurrences,
        view_mode=view_mode,
        selected_date=selected_date,
        now=now,
        dark_mode=dark_mode,
        light_tint=light_tint,
        selected_occurrence_id=selected_occurrence_id,
    )
    return render_custom_schedule_grid(grid_html, key=key)

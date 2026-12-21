from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.checker import DetectedError, check_schedule
from src.models import DAYS, HOURS, Course, Instructor, Room, Section, SemesterSchedule, Student

CALENDAR_VIEW_MODES: tuple[str, ...] = ("Daily", "Weekly", "Monthly")

SPECIAL_EVENT_TYPES: tuple[str, ...] = ("holiday", "examination", "suspended")

WEEK_DAYS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

DAY_NAME_BY_WEEKDAY: dict[int, str] = {
    idx: name for idx, name in enumerate(WEEK_DAYS)
}

UNSTAFFED_ERROR_CATEGORY: str = "inactive_instructor"

CALENDAR_STATUS_PRIORITY: tuple[str, ...] = (
    "conflict",
    "unstaffed",
    "examination",
    "cancelled",
    "holiday",
    "scheduled",
)

CALENDAR_STATUS_STYLES: dict[str, dict[str, str]] = {
    "scheduled": {
        "color": "#1565C0",
        "fill": "#E3F2FD",
        "label": "Scheduled",
        "symbol": "square",
        "badge": "●",
    },
    "conflict": {
        "color": "#C62828",
        "fill": "#FFEBEE",
        "label": "Conflict",
        "symbol": "x",
        "badge": "✖",
    },
    "unstaffed": {
        "color": "#EF6C00",
        "fill": "#FFF3E0",
        "label": "Unstaffed",
        "symbol": "triangle-up",
        "badge": "▲",
    },
    "cancelled": {
        "color": "#546E7A",
        "fill": "#ECEFF1",
        "label": "Cancelled",
        "symbol": "circle-x",
        "badge": "⊘",
    },
    "examination": {
        "color": "#6A1B9A",
        "fill": "#F3E5F5",
        "label": "Examination",
        "symbol": "diamond",
        "badge": "◆",
    },
    "holiday": {
        "color": "#2E7D32",
        "fill": "#E8F5E9",
        "label": "Holiday",
        "symbol": "star",
        "badge": "★",
    },
}

DEFAULT_CALENDAR_EVENTS_PATH: Path = Path("data") / "calendar_events.json"

OCCURRENCE_COLUMNS: list[str] = [
    "occurrence_id",
    "occurrence_date",
    "day",
    "start_hour",
    "end_hour",
    "status",
    "symbol",
    "color",
    "title",
    "section_id",
    "course_id",
    "course_name",
    "instructor_id",
    "instructor_name",
    "instructor_active",
    "room_id",
    "building",
    "floor",
    "enrolled_count",
    "capacity",
    "is_pinned",
    "conflict_categories",
    "special_event_title",
    "details",
]

DAILY_BREAKDOWN_COLUMNS: list[str] = [
    "date",
    "day",
    "classes",
    "conflicts",
    "unstaffed",
    "cancelled",
    "scheduled_hours",
    "available_hours",
]

_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1
_TERM_WEEKS: int = 16


def _coerce_date(value: date | datetime | str, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError(f"{field_name} must be a date or ISO date string, got {value!r}.")


def _validate_view_mode(view_mode: str) -> str:
    if view_mode not in CALENDAR_VIEW_MODES:
        raise ValueError(
            f"Invalid view_mode {view_mode!r}; expected one of {CALENDAR_VIEW_MODES}."
        )
    return view_mode


def _validate_optional_hours(
    start_hour: int | None,
    end_hour: int | None,
) -> tuple[int | None, int | None]:
    if start_hour is None and end_hour is None:
        return None, None
    if start_hour is None or end_hour is None:
        raise ValueError("start_hour and end_hour must either both be None or both be set.")
    if isinstance(start_hour, bool) or isinstance(end_hour, bool):
        raise ValueError("start_hour and end_hour must be integers, not booleans.")
    start = int(start_hour)
    end = int(end_hour)
    if not (_MIN_START_HOUR <= start < end <= _MAX_END_HOUR):
        raise ValueError(
            f"Invalid time window ({start}, {end}); expected "
            f"{_MIN_START_HOUR} <= start_hour < end_hour <= {_MAX_END_HOUR}."
        )
    return start, end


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
        self.event_id = str(self.event_id).strip()
        if not self.event_id:
            raise ValueError("event_id must be non-empty.")
        if self.event_type not in SPECIAL_EVENT_TYPES:
            raise ValueError(
                f"Invalid event_type {self.event_type!r}; expected one of {SPECIAL_EVENT_TYPES}."
            )
        self.title = str(self.title).strip()
        if not self.title:
            raise ValueError("title must be non-empty.")
        self.event_date = _coerce_date(self.event_date, "event_date")
        self.start_hour, self.end_hour = _validate_optional_hours(
            self.start_hour, self.end_hour
        )
        self.section_ids = list(dict.fromkeys(str(sid) for sid in self.section_ids))
        self.notes = str(self.notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "title": self.title,
            "event_date": self.event_date.isoformat(),
            "start_hour": self.start_hour,
            "end_hour": self.end_hour,
            "section_ids": list(self.section_ids),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpecialDateEvent:
        raw_start = data.get("start_hour")
        raw_end = data.get("end_hour")
        return cls(
            event_id=str(data["event_id"]),
            event_type=str(data["event_type"]),
            title=str(data["title"]),
            event_date=_coerce_date(data["event_date"], "event_date"),
            start_hour=None if raw_start is None else int(raw_start),
            end_hour=None if raw_end is None else int(raw_end),
            section_ids=[str(sid) for sid in data.get("section_ids", [])],
            notes=str(data.get("notes", "")),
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
        self.instructor_ids = list(dict.fromkeys(str(v) for v in self.instructor_ids))
        self.student_ids = list(dict.fromkeys(str(v) for v in self.student_ids))
        self.section_ids = list(dict.fromkeys(str(v) for v in self.section_ids))
        self.course_ids = list(dict.fromkeys(str(v) for v in self.course_ids))
        self.room_ids = list(dict.fromkeys(str(v) for v in self.room_ids))
        self.buildings = list(dict.fromkeys(str(v) for v in self.buildings))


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
    section_id: str | None
    course_id: str | None
    course_name: str | None
    instructor_id: str | None
    instructor_name: str | None
    instructor_active: bool
    room_id: str | None
    building: str | None
    floor: int | None
    enrolled_count: int
    capacity: int
    is_pinned: bool
    conflict_categories: list[str]
    special_event_title: str | None
    details: str


def default_term_window(reference_date: date | None = None) -> tuple[date, date]:
    """Return a 16-week (Monday..Sunday) term window centered around reference_date."""
    ref = _coerce_date(reference_date, "reference_date") if reference_date is not None else date.today()
    ref_monday = ref - timedelta(days=ref.weekday())
    term_start = ref_monday - timedelta(weeks=7)
    term_end = term_start + timedelta(weeks=_TERM_WEEKS) - timedelta(days=1)
    return term_start, term_end


def default_special_events(reference_date: date | None = None) -> list[SpecialDateEvent]:
    """Create sample holiday, examination, and suspended-class events within the active term."""
    ref = _coerce_date(reference_date, "reference_date") if reference_date is not None else date.today()
    ref_monday = ref - timedelta(days=ref.weekday())

    tuesday = ref_monday + timedelta(days=1)
    wednesday = ref_monday + timedelta(days=2)
    friday = ref_monday + timedelta(days=4)

    events: list[SpecialDateEvent] = [
        SpecialDateEvent(
            event_id="EVT-SUSPENDED-1",
            event_type="suspended",
            title="Weather Advisory Suspension",
            event_date=tuesday,
            start_hour=15,
            end_hour=17,
            section_ids=[],
            notes="Afternoon classes suspended due to inclement weather advisory.",
        ),
        SpecialDateEvent(
            event_id="EVT-EXAM-1",
            event_type="examination",
            title="Midterm Examination Window",
            event_date=wednesday,
            start_hour=13,
            end_hour=15,
            section_ids=[],
            notes="Scheduled campus-wide midterm examination block.",
        ),
        SpecialDateEvent(
            event_id="EVT-HOLIDAY-1",
            event_type="holiday",
            title="University Foundation Day",
            event_date=friday,
            start_hour=None,
            end_hour=None,
            section_ids=[],
            notes="All regular classes cancelled for University Foundation Day.",
        ),
    ]

    # Ensure monthly view for ref also sees all three event types when ref's week crosses a month boundary.
    existing_in_ref_month = {e.event_type for e in events if e.event_date.month == ref.month}
    for base_event in list(events):
        if base_event.event_type not in existing_in_ref_month:
            shifted_date = (
                base_event.event_date + timedelta(days=7)
                if base_event.event_date < ref
                else base_event.event_date - timedelta(days=7)
            )
            events.append(
                SpecialDateEvent(
                    event_id=f"{base_event.event_id}-M",
                    event_type=base_event.event_type,
                    title=base_event.title,
                    event_date=shifted_date,
                    start_hour=base_event.start_hour,
                    end_hour=base_event.end_hour,
                    section_ids=list(base_event.section_ids),
                    notes=base_event.notes,
                )
            )

    events.sort(key=lambda e: (e.event_date, e.start_hour or _MIN_START_HOUR, e.event_id))
    return events


def save_special_events(
    events: list[SpecialDateEvent],
    path: str | Path = DEFAULT_CALENDAR_EVENTS_PATH,
) -> Path:
    """Persist special calendar events to JSON atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([event.to_dict() for event in events], indent=2) + "\n"
    tmp_path = target.parent / f".{target.name}.tmp"
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def load_special_events(
    path: str | Path = DEFAULT_CALENDAR_EVENTS_PATH,
) -> list[SpecialDateEvent]:
    """Load special calendar events from JSON; returns empty list if file does not exist."""
    src_path = Path(path)
    if not src_path.exists():
        return []
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    items = raw.get("events", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"Expected a JSON list of special events in {src_path}.")
    return [SpecialDateEvent.from_dict(item) for item in items]


def _shift_month(target: date, delta_months: int) -> date:
    total_months = (target.year * 12 + (target.month - 1)) + delta_months
    new_year, zero_month = divmod(total_months, 12)
    new_month = zero_month + 1
    max_day = calendar.monthrange(new_year, new_month)[1]
    return date(new_year, new_month, min(target.day, max_day))


def navigate_calendar(
    state: CalendarFilterState,
    direction: str,
    *,
    today: date | None = None,
) -> CalendarFilterState:
    """Navigate selected_date by prev/next/today while preserving view_mode and all active filters."""
    if direction not in ("prev", "next", "today"):
        raise ValueError(
            f"Invalid direction {direction!r}; expected 'prev', 'next', or 'today'."
        )

    if direction == "today":
        new_date = _coerce_date(today, "today") if today is not None else date.today()
    else:
        step = -1 if direction == "prev" else 1
        if state.view_mode == "Daily":
            new_date = state.selected_date + timedelta(days=step)
        elif state.view_mode == "Weekly":
            new_date = state.selected_date + timedelta(days=7 * step)
        else:
            new_date = _shift_month(state.selected_date, step)

    return CalendarFilterState(
        view_mode=state.view_mode,
        selected_date=new_date,
        instructor_ids=list(state.instructor_ids),
        student_ids=list(state.student_ids),
        section_ids=list(state.section_ids),
        course_ids=list(state.course_ids),
        room_ids=list(state.room_ids),
        buildings=list(state.buildings),
    )


def set_calendar_view_mode(
    state: CalendarFilterState,
    view_mode: str,
) -> CalendarFilterState:
    """Switch view_mode while preserving selected_date and all active filters."""
    valid_mode = _validate_view_mode(view_mode)
    return CalendarFilterState(
        view_mode=valid_mode,
        selected_date=state.selected_date,
        instructor_ids=list(state.instructor_ids),
        student_ids=list(state.student_ids),
        section_ids=list(state.section_ids),
        course_ids=list(state.course_ids),
        room_ids=list(state.room_ids),
        buildings=list(state.buildings),
    )


def get_view_date_range(view_mode: str, selected_date: date) -> tuple[date, date]:
    """Return inclusive (start_date, end_date) for Daily, Weekly (Mon-Sun), or Monthly view."""
    valid_mode = _validate_view_mode(view_mode)
    target = _coerce_date(selected_date, "selected_date")
    if valid_mode == "Daily":
        return target, target
    if valid_mode == "Weekly":
        monday = target - timedelta(days=target.weekday())
        return monday, monday + timedelta(days=6)
    first_day = target.replace(day=1)
    last_day_num = calendar.monthrange(target.year, target.month)[1]
    return first_day, target.replace(day=last_day_num)


def _resolve_instructor(
    instructor_id: str,
    instructor_by_id: dict[str, Instructor],
) -> tuple[str, bool]:
    if not instructor_id:
        return "Unassigned", False
    inst = instructor_by_id.get(instructor_id)
    if inst is None:
        return instructor_id, False
    return inst.name, bool(inst.is_active)


def _section_matches_filters(
    sec: Section,
    room: Room | None,
    filters: CalendarFilterState | None,
) -> bool:
    if filters is None:
        return True
    if filters.instructor_ids and sec.instructor_id not in filters.instructor_ids:
        return False
    if filters.student_ids and not any(sid in filters.student_ids for sid in sec.student_ids):
        return False
    if filters.section_ids and sec.section_id not in filters.section_ids:
        return False
    if filters.course_ids and sec.course_id not in filters.course_ids:
        return False
    if filters.room_ids and sec.room_id not in filters.room_ids:
        return False
    if filters.buildings and (room is None or room.building not in filters.buildings):
        return False
    return True


def _event_overlaps_hours(event: SpecialDateEvent, start_hour: int, end_hour: int) -> bool:
    if event.start_hour is None and event.end_hour is None:
        return True
    assert event.start_hour is not None and event.end_hour is not None
    return event.start_hour < end_hour and start_hour < event.end_hour


def _event_applies_to_section(event: SpecialDateEvent, sec: Section) -> bool:
    if event.section_ids and sec.section_id not in event.section_ids:
        return False
    return _event_overlaps_hours(event, sec.start_hour, sec.end_hour)


def _banner_status_for_event(event_type: str) -> str:
    if event_type == "holiday":
        return "holiday"
    if event_type == "examination":
        return "examination"
    return "cancelled"


def _iter_dates(start_date: date, end_date: date) -> list[date]:
    span = (end_date - start_date).days
    return [start_date + timedelta(days=offset) for offset in range(span + 1)]


def build_calendar_occurrences(
    schedule: SemesterSchedule,
    *,
    start_date: date,
    end_date: date,
    filters: CalendarFilterState | None = None,
    special_events: list[SpecialDateEvent] | None = None,
    term_window: tuple[date, date] | None = None,
) -> list[CalendarOccurrence]:
    """Materialize schedule classes and special date events into CalendarOccurrence records."""
    start = _coerce_date(start_date, "start_date")
    end = _coerce_date(end_date, "end_date")
    if start > end:
        raise ValueError(f"start_date ({start}) must be <= end_date ({end}).")

    if term_window is not None:
        term_start = _coerce_date(term_window[0], "term_window[0]")
        term_end = _coerce_date(term_window[1], "term_window[1]")
        if term_start > term_end:
            raise ValueError(f"Invalid term_window: {term_start} > {term_end}.")
    else:
        term_start, term_end = None, None

    course_by_id: dict[str, Course] = {c.course_id: c for c in schedule.courses}
    room_by_id: dict[str, Room] = {r.room_id: r for r in schedule.rooms}
    instructor_by_id: dict[str, Instructor] = {
        i.instructor_id: i for i in schedule.instructors
    }

    hard_errors_by_section: dict[str, list[DetectedError]] = {}
    for err in check_schedule(schedule):
        if err.severity != "hard":
            continue
        for sid in err.section_ids:
            hard_errors_by_section.setdefault(sid, []).append(err)

    filtered_sections: list[Section] = [
        sec
        for sec in schedule.sections
        if _section_matches_filters(sec, room_by_id.get(sec.room_id), filters)
    ]
    filtered_section_ids = {sec.section_id for sec in filtered_sections}

    sections_by_day: dict[str, list[Section]] = {}
    for sec in filtered_sections:
        sections_by_day.setdefault(sec.day, []).append(sec)
    for sec_list in sections_by_day.values():
        sec_list.sort(key=lambda s: (s.start_hour, s.end_hour, s.section_id))

    events_by_date: dict[date, list[SpecialDateEvent]] = {}
    for event in special_events or []:
        if start <= event.event_date <= end:
            events_by_date.setdefault(event.event_date, []).append(event)
    for ev_list in events_by_date.values():
        ev_list.sort(key=lambda e: (e.start_hour or _MIN_START_HOUR, e.event_id))

    has_active_filters = filters is not None and any(
        (
            filters.instructor_ids,
            filters.student_ids,
            filters.section_ids,
            filters.course_ids,
            filters.room_ids,
            filters.buildings,
        )
    )

    occurrences: list[CalendarOccurrence] = []

    for current_date in _iter_dates(start, end):
        day_name = DAY_NAME_BY_WEEKDAY[current_date.weekday()]
        day_events = events_by_date.get(current_date, [])
        in_term = (
            term_start is None
            or term_end is None
            or (term_start <= current_date <= term_end)
        )

        if in_term:
            for sec in sections_by_day.get(day_name, []):
                course = course_by_id.get(sec.course_id)
                room = room_by_id.get(sec.room_id)
                inst_name, inst_active = _resolve_instructor(
                    sec.instructor_id, instructor_by_id
                )

                sec_hard_errors = hard_errors_by_section.get(sec.section_id, [])
                conflict_categories = sorted({e.category for e in sec_hard_errors})
                non_unstaffed_conflicts = [
                    cat for cat in conflict_categories if cat != UNSTAFFED_ERROR_CATEGORY
                ]
                if non_unstaffed_conflicts:
                    base_status = "conflict"
                elif UNSTAFFED_ERROR_CATEGORY in conflict_categories:
                    base_status = "unstaffed"
                else:
                    base_status = "scheduled"

                matching_events = [
                    ev for ev in day_events if _event_applies_to_section(ev, sec)
                ]
                cancelling_events = [
                    ev for ev in matching_events if ev.event_type in ("holiday", "suspended")
                ]
                exam_events = [
                    ev for ev in matching_events if ev.event_type == "examination"
                ]

                if cancelling_events:
                    status = "cancelled"
                    special_title = "; ".join(ev.title for ev in cancelling_events)
                elif exam_events:
                    status = "examination"
                    special_title = "; ".join(ev.title for ev in exam_events)
                else:
                    status = base_status
                    special_title = None

                style = CALENDAR_STATUS_STYLES[status]
                course_name = course.name if course is not None else sec.course_id
                capacity = int(room.capacity) if room is not None else 0
                building = room.building if room is not None else None
                floor = int(room.floor) if room is not None else None

                detail_parts: list[str] = [
                    f"{sec.course_id} - {course_name} ({sec.section_id})",
                    f"{day_name} {sec.start_hour:02d}:00-{sec.end_hour:02d}:00",
                    f"Room {sec.room_id}" + (f" ({building} F{floor})" if building is not None else ""),
                    f"Instructor: {inst_name}",
                    f"Enrolled: {len(sec.student_ids)}/{capacity}",
                ]
                if special_title:
                    detail_parts.append(f"Special Event: {special_title}")
                if sec_hard_errors:
                    detail_parts.append(
                        "Issues: " + "; ".join(e.details for e in sec_hard_errors)
                    )

                occurrences.append(
                    CalendarOccurrence(
                        occurrence_id=f"{current_date.isoformat()}:{sec.section_id}",
                        occurrence_date=current_date,
                        day=day_name,
                        start_hour=int(sec.start_hour),
                        end_hour=int(sec.end_hour),
                        status=status,
                        symbol=style["symbol"],
                        color=style["color"],
                        title=f"{sec.course_id} ({sec.section_id})",
                        section_id=sec.section_id,
                        course_id=sec.course_id,
                        course_name=course_name,
                        instructor_id=sec.instructor_id,
                        instructor_name=inst_name,
                        instructor_active=inst_active,
                        room_id=sec.room_id,
                        building=building,
                        floor=floor,
                        enrolled_count=len(sec.student_ids),
                        capacity=capacity,
                        is_pinned=bool(sec.is_pinned),
                        conflict_categories=conflict_categories,
                        special_event_title=special_title,
                        details=" | ".join(detail_parts),
                    )
                )

        # Emit banner/event occurrences for holidays, examinations, and suspensions.
        for ev in day_events:
            if ev.section_ids and has_active_filters:
                if not any(sid in filtered_section_ids for sid in ev.section_ids):
                    continue
            banner_status = _banner_status_for_event(ev.event_type)
            style = CALENDAR_STATUS_STYLES[banner_status]
            ev_start = _MIN_START_HOUR if ev.start_hour is None else int(ev.start_hour)
            ev_end = _MAX_END_HOUR if ev.end_hour is None else int(ev.end_hour)
            details = ev.notes if ev.notes else f"{style['label']}: {ev.title}"
            occurrences.append(
                CalendarOccurrence(
                    occurrence_id=f"{current_date.isoformat()}:event:{ev.event_id}",
                    occurrence_date=current_date,
                    day=day_name,
                    start_hour=ev_start,
                    end_hour=ev_end,
                    status=banner_status,
                    symbol=style["symbol"],
                    color=style["color"],
                    title=ev.title,
                    section_id=None,
                    course_id=None,
                    course_name=None,
                    instructor_id=None,
                    instructor_name=None,
                    instructor_active=True,
                    room_id=None,
                    building=None,
                    floor=None,
                    enrolled_count=0,
                    capacity=0,
                    is_pinned=False,
                    conflict_categories=[],
                    special_event_title=ev.title,
                    details=details,
                )
            )

    occurrences.sort(
        key=lambda o: (
            o.occurrence_date,
            o.start_hour,
            o.end_hour,
            o.section_id is None,
            o.occurrence_id,
        )
    )
    return occurrences


def occurrences_to_dataframe(occurrences: list[CalendarOccurrence]) -> pd.DataFrame:
    """Convert CalendarOccurrence records into a structured pandas DataFrame."""
    if not occurrences:
        return pd.DataFrame(columns=OCCURRENCE_COLUMNS)
    rows = [
        {
            "occurrence_id": occ.occurrence_id,
            "occurrence_date": occ.occurrence_date,
            "day": occ.day,
            "start_hour": int(occ.start_hour),
            "end_hour": int(occ.end_hour),
            "status": occ.status,
            "symbol": occ.symbol,
            "color": occ.color,
            "title": occ.title,
            "section_id": occ.section_id,
            "course_id": occ.course_id,
            "course_name": occ.course_name,
            "instructor_id": occ.instructor_id,
            "instructor_name": occ.instructor_name,
            "instructor_active": bool(occ.instructor_active),
            "room_id": occ.room_id,
            "building": occ.building,
            "floor": occ.floor,
            "enrolled_count": int(occ.enrolled_count),
            "capacity": int(occ.capacity),
            "is_pinned": bool(occ.is_pinned),
            "conflict_categories": list(occ.conflict_categories),
            "special_event_title": occ.special_event_title,
            "details": occ.details,
        }
        for occ in occurrences
    ]
    return pd.DataFrame(rows, columns=OCCURRENCE_COLUMNS)


def summarize_calendar_period(
    occurrences: list[CalendarOccurrence],
    *,
    start_date: date,
    end_date: date,
    operating_hours_per_day: int = 10,
) -> dict[str, Any]:
    """Summarize class counts, special events, and scheduled vs available hours for [start_date, end_date]."""
    start = _coerce_date(start_date, "start_date")
    end = _coerce_date(end_date, "end_date")
    if start > end:
        raise ValueError(f"start_date ({start}) must be <= end_date ({end}).")
    if isinstance(operating_hours_per_day, bool) or int(operating_hours_per_day) < 0:
        raise ValueError(
            f"operating_hours_per_day must be a non-negative integer, got {operating_hours_per_day!r}."
        )
    op_hours = int(operating_hours_per_day)

    in_range = [o for o in occurrences if start <= o.occurrence_date <= end]
    by_date: dict[date, list[CalendarOccurrence]] = {}
    for occ in in_range:
        by_date.setdefault(occ.occurrence_date, []).append(occ)

    total_classes = 0
    scheduled_classes = 0
    conflict_classes = 0
    unstaffed_classes = 0
    cancelled_classes = 0
    examination_events = 0
    holiday_events = 0
    total_scheduled_hours = 0
    total_available_hours = 0

    daily_rows: list[dict[str, Any]] = []
    for current_date in _iter_dates(start, end):
        day_occs = by_date.get(current_date, [])
        class_occs = [o for o in day_occs if o.section_id is not None]
        banner_occs = [o for o in day_occs if o.section_id is None]

        day_classes = len(class_occs)
        day_scheduled = sum(1 for o in class_occs if o.status == "scheduled")
        day_conflicts = sum(1 for o in class_occs if o.status == "conflict")
        day_unstaffed = sum(1 for o in class_occs if o.status == "unstaffed")
        day_cancelled = sum(1 for o in class_occs if o.status == "cancelled")

        exam_banners = sum(1 for o in banner_occs if o.status == "examination")
        exam_classes = sum(1 for o in class_occs if o.status == "examination")
        examination_events += exam_banners if exam_banners > 0 else exam_classes
        holiday_events += sum(1 for o in day_occs if o.status == "holiday")

        occupied_hours: set[int] = set()
        for occ in class_occs:
            if occ.status == "cancelled":
                continue
            for hour in range(occ.start_hour, occ.end_hour):
                occupied_hours.add(hour)

        day_sched_hours = min(len(occupied_hours), op_hours)
        day_avail_hours = max(0, op_hours - day_sched_hours)

        total_classes += day_classes
        scheduled_classes += day_scheduled
        conflict_classes += day_conflicts
        unstaffed_classes += day_unstaffed
        cancelled_classes += day_cancelled
        total_scheduled_hours += day_sched_hours
        total_available_hours += day_avail_hours

        daily_rows.append(
            {
                "date": current_date,
                "day": DAY_NAME_BY_WEEKDAY[current_date.weekday()],
                "classes": day_classes,
                "conflicts": day_conflicts,
                "unstaffed": day_unstaffed,
                "cancelled": day_cancelled,
                "scheduled_hours": day_sched_hours,
                "available_hours": day_avail_hours,
            }
        )

    daily_breakdown = pd.DataFrame(daily_rows, columns=DAILY_BREAKDOWN_COLUMNS)
    return {
        "total_classes": total_classes,
        "scheduled_classes": scheduled_classes,
        "conflict_classes": conflict_classes,
        "unstaffed_classes": unstaffed_classes,
        "cancelled_classes": cancelled_classes,
        "examination_events": examination_events,
        "holiday_events": holiday_events,
        "scheduled_hours": total_scheduled_hours,
        "available_hours": total_available_hours,
        "daily_breakdown": daily_breakdown,
    }


def build_floorplan_link_target(occurrence: CalendarOccurrence) -> dict[str, Any] | None:
    """Build floor plan navigation coordinates for a room-bound occurrence, or None."""
    if (
        occurrence.room_id is None
        or occurrence.building is None
        or occurrence.floor is None
        or occurrence.day not in DAYS
    ):
        return None
    hour = int(occurrence.start_hour)
    if hour not in HOURS:
        return None
    return {
        "building": occurrence.building,
        "floor": int(occurrence.floor),
        "day": occurrence.day,
        "hour": hour,
        "room_id": occurrence.room_id,
    }


def inspect_calendar_occurrence(
    schedule: SemesterSchedule,
    occurrence: CalendarOccurrence,
) -> dict[str, Any]:
    """Return complete schedule metadata, students, conflicts, and floorplan target for an occurrence."""
    style = CALENDAR_STATUS_STYLES.get(
        occurrence.status, CALENDAR_STATUS_STYLES["scheduled"]
    )
    floorplan_target = build_floorplan_link_target(occurrence)
    time_slot = f"{occurrence.day} {occurrence.start_hour:02d}:00-{occurrence.end_hour:02d}:00"

    if occurrence.section_id is None:
        return {
            "occurrence_id": occurrence.occurrence_id,
            "occurrence_date": occurrence.occurrence_date,
            "day": occurrence.day,
            "start_hour": int(occurrence.start_hour),
            "end_hour": int(occurrence.end_hour),
            "time_slot": time_slot,
            "status": occurrence.status,
            "status_label": style["label"],
            "symbol": occurrence.symbol,
            "color": occurrence.color,
            "title": occurrence.title,
            "is_special_event": True,
            "special_event_title": occurrence.special_event_title,
            "special_event_note": occurrence.details,
            "section_id": None,
            "course_id": None,
            "course_name": None,
            "course_units": None,
            "requires_lab": None,
            "instructor_id": None,
            "instructor_name": None,
            "instructor_active": True,
            "instructor_department": None,
            "room_id": None,
            "building": None,
            "floor": None,
            "capacity": 0,
            "room_is_lab": None,
            "enrolled_count": 0,
            "enrolled_students": [],
            "irregular_student_count": 0,
            "dropped_student_count": 0,
            "is_pinned": False,
            "conflicts": [],
            "soft_issues": [],
            "conflict_categories": [],
            "floorplan_target": floorplan_target,
            "details": occurrence.details,
        }

    section_by_id = {sec.section_id: sec for sec in schedule.sections}
    sec = section_by_id.get(occurrence.section_id)
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    instructor_by_id = {i.instructor_id: i for i in schedule.instructors}
    student_by_id: dict[str, Student] = {s.student_id: s for s in schedule.students}

    course = course_by_id.get(sec.course_id) if sec is not None else (
        course_by_id.get(occurrence.course_id) if occurrence.course_id else None
    )
    room = room_by_id.get(sec.room_id) if sec is not None else (
        room_by_id.get(occurrence.room_id) if occurrence.room_id else None
    )
    inst_id = sec.instructor_id if sec is not None else (occurrence.instructor_id or "")
    inst = instructor_by_id.get(inst_id)
    inst_name, inst_active = _resolve_instructor(inst_id, instructor_by_id)

    enrolled_students = list(sec.student_ids) if sec is not None else []
    irregular_count = sum(
        1
        for sid in enrolled_students
        if sid in student_by_id and student_by_id[sid].is_irregular
    )
    dropped_count = sum(
        1
        for sid in enrolled_students
        if sid in student_by_id and student_by_id[sid].is_dropped
    )

    all_errors = check_schedule(schedule)
    hard_conflicts = [
        err.to_dict()
        for err in all_errors
        if err.severity == "hard" and occurrence.section_id in err.section_ids
    ]
    soft_issues = [
        err.to_dict()
        for err in all_errors
        if err.severity == "soft" and occurrence.section_id in err.section_ids
    ]
    conflict_categories = sorted({c["category"] for c in hard_conflicts})

    return {
        "occurrence_id": occurrence.occurrence_id,
        "occurrence_date": occurrence.occurrence_date,
        "day": occurrence.day,
        "start_hour": int(occurrence.start_hour),
        "end_hour": int(occurrence.end_hour),
        "time_slot": time_slot,
        "status": occurrence.status,
        "status_label": style["label"],
        "symbol": occurrence.symbol,
        "color": occurrence.color,
        "title": occurrence.title,
        "is_special_event": False,
        "special_event_title": occurrence.special_event_title,
        "special_event_note": occurrence.special_event_title or "",
        "section_id": occurrence.section_id,
        "course_id": course.course_id if course is not None else occurrence.course_id,
        "course_name": course.name if course is not None else occurrence.course_name,
        "course_units": int(course.units) if course is not None else None,
        "requires_lab": bool(course.requires_lab) if course is not None else None,
        "instructor_id": inst_id,
        "instructor_name": inst_name,
        "instructor_active": inst_active,
        "instructor_department": inst.department if inst is not None else None,
        "room_id": room.room_id if room is not None else occurrence.room_id,
        "building": room.building if room is not None else occurrence.building,
        "floor": int(room.floor) if room is not None else occurrence.floor,
        "capacity": int(room.capacity) if room is not None else occurrence.capacity,
        "room_is_lab": bool(room.is_lab) if room is not None else None,
        "enrolled_count": len(enrolled_students),
        "enrolled_students": enrolled_students,
        "irregular_student_count": irregular_count,
        "dropped_student_count": dropped_count,
        "is_pinned": bool(sec.is_pinned) if sec is not None else occurrence.is_pinned,
        "conflicts": hard_conflicts,
        "soft_issues": soft_issues,
        "conflict_categories": conflict_categories,
        "floorplan_target": floorplan_target,
        "details": occurrence.details,
    }


def _assign_overlap_lanes(
    items: list[CalendarOccurrence],
) -> tuple[list[tuple[CalendarOccurrence, int]], int]:
    """Assign greedy non-overlapping horizontal lane indices for concurrent blocks."""
    ordered = sorted(items, key=lambda o: (o.start_hour, o.end_hour, o.occurrence_id))
    lane_ends: list[int] = []
    assigned: list[tuple[CalendarOccurrence, int]] = []
    for occ in ordered:
        chosen_lane: int | None = None
        for idx, lane_end in enumerate(lane_ends):
            if lane_end <= occ.start_hour:
                chosen_lane = idx
                lane_ends[idx] = occ.end_hour
                break
        if chosen_lane is None:
            chosen_lane = len(lane_ends)
            lane_ends.append(occ.end_hour)
        assigned.append((occ, chosen_lane))
    return assigned, max(1, len(lane_ends))


def _format_occurrence_hover(occ: CalendarOccurrence) -> str:
    style = CALENDAR_STATUS_STYLES[occ.status]
    lines = [
        f"<b>{style['badge']} {occ.title}</b>",
        f"Date: {occ.occurrence_date.isoformat()} ({occ.day})",
        f"Time: {occ.start_hour:02d}:00-{occ.end_hour:02d}:00",
        f"Status: {style['label']}",
    ]
    if occ.section_id is not None:
        loc = f"{occ.room_id} ({occ.building} F{occ.floor})" if occ.building else str(occ.room_id)
        lines.append(f"Course: {occ.course_id} - {occ.course_name}")
        lines.append(f"Room: {loc}")
        lines.append(
            f"Instructor: {occ.instructor_name} ({'Active' if occ.instructor_active else 'Inactive'})"
        )
        lines.append(f"Enrolled: {occ.enrolled_count}/{occ.capacity}")
        if occ.is_pinned:
            lines.append("Pinned: Yes")
        if occ.conflict_categories:
            lines.append("Conflicts: " + ", ".join(occ.conflict_categories))
    if occ.special_event_title:
        lines.append(f"Special Event: {occ.special_event_title}")
    lines.append(f"Details: {occ.details}")
    return "<br>".join(lines)


def _format_block_label(occ: CalendarOccurrence, compact: bool = False) -> str:
    badge = CALENDAR_STATUS_STYLES[occ.status]["badge"]
    if occ.section_id is None:
        return f"{badge} {occ.title}"
    if compact:
        return f"{badge} {occ.course_id}<br>{occ.room_id}"
    return f"{badge} {occ.course_id} ({occ.section_id})<br>{occ.room_id} · {occ.start_hour:02d}:00-{occ.end_hour:02d}:00"


def _now_line_position(current_dt: datetime) -> tuple[float, str]:
    raw_hour = current_dt.hour + current_dt.minute / 60.0
    label_time = current_dt.strftime("%H:%M")
    if _MIN_START_HOUR <= raw_hour <= _MAX_END_HOUR:
        return raw_hour, f"Now ({label_time})"
    clamped = float(_MIN_START_HOUR) if raw_hour < _MIN_START_HOUR else float(_MAX_END_HOUR)
    return clamped, f"Now ({label_time})"


def _calendar_legend_layout(*, y: float = -0.10) -> dict[str, Any]:
    """Bottom-docked horizontal legend that never collides with top titles or top x-axis headers."""
    return dict(
        orientation="h",
        yanchor="top",
        y=y,
        xanchor="center",
        x=0.5,
        bgcolor="rgba(255,255,255,0.95)",
        bordercolor="#D1D5DB",
        borderwidth=1,
        font=dict(size=12, color="#111827"),
        itemsizing="constant",
        tracegroupgap=12,
    )


def build_daily_calendar_figure(
    occurrences: list[CalendarOccurrence],
    *,
    selected_date: date,
    now: datetime | None = None,
) -> go.Figure:
    """Build an interactive daily hourly timeline (08:00-18:00) with current-time indicator."""
    target = _coerce_date(selected_date, "selected_date")
    current_dt = now if now is not None else datetime.now()
    day_occs = [o for o in occurrences if o.occurrence_date == target]

    fig = go.Figure()
    day_name = DAY_NAME_BY_WEEKDAY[target.weekday()]
    title = f"Daily Schedule - {day_name}, {target.isoformat()}"

    shapes: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []

    if not day_occs:
        fig.add_trace(
            go.Scatter(
                x=[0.5],
                y=[float(_MIN_START_HOUR)],
                mode="markers",
                marker=dict(opacity=0, size=1),
                showlegend=False,
                hoverinfo="skip",
                name="Timeline",
            )
        )
        annotations.append(
            dict(
                text=f"No classes or special events on {target.isoformat()}.",
                x=0.5,
                y=13.0,
                showarrow=False,
                font=dict(size=13, color="#6B7280"),
            )
        )
        lane_count = 1
    else:
        placed, lane_count = _assign_overlap_lanes(day_occs)
        grouped: dict[str, dict[str, list[Any]]] = {}

        for occ, lane in placed:
            style = CALENDAR_STATUS_STYLES[occ.status]
            x0 = lane + 0.06
            x1 = lane + 0.94
            xm = (x0 + x1) / 2.0
            ym = (occ.start_hour + occ.end_hour) / 2.0

            shapes.append(
                dict(
                    type="rect",
                    x0=x0,
                    x1=x1,
                    y0=float(occ.start_hour) + 0.04,
                    y1=float(occ.end_hour) - 0.04,
                    fillcolor=style["fill"],
                    line=dict(
                        color=style["color"],
                        width=2.2 if occ.section_id is not None else 2.0,
                        dash="dot" if occ.section_id is None else "solid",
                    ),
                    layer="below",
                )
            )
            bucket = grouped.setdefault(
                occ.status, {"x": [], "y": [], "text": [], "hover": [], "customdata": []}
            )
            bucket["x"].append(xm)
            bucket["y"].append(ym)
            bucket["text"].append(_format_block_label(occ, compact=lane_count > 3))
            bucket["hover"].append(_format_occurrence_hover(occ))
            bucket["customdata"].append(occ.occurrence_id)

        for status in CALENDAR_STATUS_PRIORITY:
            if status not in grouped:
                continue
            style = CALENDAR_STATUS_STYLES[status]
            bucket = grouped[status]
            fig.add_trace(
                go.Scatter(
                    x=bucket["x"],
                    y=bucket["y"],
                    mode="markers+text",
                    name=f"{style['badge']} {style['label']}",
                    text=bucket["text"],
                    textposition="middle center",
                    textfont=dict(size=11, color="#111827"),
                    customdata=bucket["customdata"],
                    hovertext=bucket["hover"],
                    hoverinfo="text",
                    marker=dict(
                        symbol=style["symbol"],
                        size=12,
                        color=style["color"],
                        line=dict(color="#FFFFFF", width=1.2),
                    ),
                )
            )

    if target == current_dt.date():
        now_y, now_label = _now_line_position(current_dt)
        shapes.append(
            dict(
                type="line",
                x0=0.0,
                x1=float(lane_count),
                y0=now_y,
                y1=now_y,
                line=dict(color="#D32F2F", width=2.5, dash="dash"),
            )
        )
        annotations.append(
            dict(
                x=float(lane_count),
                y=now_y,
                text=now_label,
                xanchor="right",
                yanchor="bottom",
                showarrow=False,
                font=dict(size=11, color="#D32F2F"),
                bgcolor="rgba(255,255,255,0.85)",
            )
        )

    hour_ticks = list(range(_MIN_START_HOUR, _MAX_END_HOUR + 1))
    fig.update_layout(
        title=title,
        shapes=shapes,
        annotations=annotations,
        xaxis=dict(
            range=[0.0, float(lane_count)],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            title="Scheduled Tracks",
        ),
        yaxis=dict(
            range=[float(_MAX_END_HOUR) + 0.3, float(_MIN_START_HOUR) - 0.3],
            tickvals=hour_ticks,
            ticktext=[f"{h:02d}:00" for h in hour_ticks],
            showgrid=True,
            gridcolor="#E5E7EB",
            zeroline=False,
            title="Time of Day",
        ),
        showlegend=True,
        legend=_calendar_legend_layout(y=-0.12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#111827"),
        margin=dict(l=65, r=25, t=65, b=90),
        template="plotly_white",
        clickmode="event+select",
        height=570,
    )
    return fig


def build_weekly_calendar_figure(
    occurrences: list[CalendarOccurrence],
    *,
    selected_date: date,
    now: datetime | None = None,
) -> go.Figure:
    """Build an interactive Mon-Sun x 08:00-18:00 weekly grid highlighting current date and time."""
    target = _coerce_date(selected_date, "selected_date")
    current_dt = now if now is not None else datetime.now()
    week_start, week_end = get_view_date_range("Weekly", target)
    week_dates = _iter_dates(week_start, week_end)

    week_occs = [o for o in occurrences if week_start <= o.occurrence_date <= week_end]
    by_day_idx: dict[int, list[CalendarOccurrence]] = {idx: [] for idx in range(7)}
    for occ in week_occs:
        by_day_idx[occ.occurrence_date.weekday()].append(occ)

    fig = go.Figure()
    title = f"Weekly Schedule - {week_start.isoformat()} to {week_end.isoformat()}"

    shapes: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []

    # Highlight today's column and selected date's column.
    for col_idx, col_date in enumerate(week_dates):
        if col_date == current_dt.date():
            shapes.append(
                dict(
                    type="rect",
                    x0=col_idx - 0.48,
                    x1=col_idx + 0.48,
                    y0=float(_MIN_START_HOUR) - 0.25,
                    y1=float(_MAX_END_HOUR) + 0.25,
                    fillcolor="rgba(211, 47, 47, 0.06)",
                    line=dict(color="#D32F2F", width=1.5),
                    layer="below",
                )
            )
        elif col_date == target:
            shapes.append(
                dict(
                    type="rect",
                    x0=col_idx - 0.48,
                    x1=col_idx + 0.48,
                    y0=float(_MIN_START_HOUR) - 0.25,
                    y1=float(_MAX_END_HOUR) + 0.25,
                    fillcolor="rgba(21, 101, 192, 0.04)",
                    line=dict(color="#90CAF9", width=1.0),
                    layer="below",
                )
            )

    grouped: dict[str, dict[str, list[Any]]] = {}
    for col_idx in range(7):
        day_items = by_day_idx[col_idx]
        if not day_items:
            continue
        placed, lane_count = _assign_overlap_lanes(day_items)
        col_left = col_idx - 0.44
        col_width = 0.88
        lane_width = col_width / lane_count

        for occ, lane in placed:
            style = CALENDAR_STATUS_STYLES[occ.status]
            x0 = col_left + lane * lane_width + 0.015
            x1 = col_left + (lane + 1) * lane_width - 0.015
            xm = (x0 + x1) / 2.0
            ym = (occ.start_hour + occ.end_hour) / 2.0

            shapes.append(
                dict(
                    type="rect",
                    x0=x0,
                    x1=x1,
                    y0=float(occ.start_hour) + 0.04,
                    y1=float(occ.end_hour) - 0.04,
                    fillcolor=style["fill"],
                    line=dict(
                        color=style["color"],
                        width=1.8,
                        dash="dot" if occ.section_id is None else "solid",
                    ),
                    layer="below",
                )
            )
            bucket = grouped.setdefault(
                occ.status, {"x": [], "y": [], "text": [], "hover": [], "customdata": []}
            )
            bucket["x"].append(xm)
            bucket["y"].append(ym)
            bucket["text"].append(_format_block_label(occ, compact=True))
            bucket["hover"].append(_format_occurrence_hover(occ))
            bucket["customdata"].append(occ.occurrence_id)

    if not grouped:
        fig.add_trace(
            go.Scatter(
                x=[3.0],
                y=[float(_MIN_START_HOUR)],
                mode="markers",
                marker=dict(opacity=0, size=1),
                showlegend=False,
                hoverinfo="skip",
                name="Weekly Grid",
            )
        )
        annotations.append(
            dict(
                text="No classes or special events match the active filters for this week.",
                x=3.0,
                y=13.0,
                showarrow=False,
                font=dict(size=13, color="#6B7280"),
            )
        )
    else:
        for status in CALENDAR_STATUS_PRIORITY:
            if status not in grouped:
                continue
            style = CALENDAR_STATUS_STYLES[status]
            bucket = grouped[status]
            fig.add_trace(
                go.Scatter(
                    x=bucket["x"],
                    y=bucket["y"],
                    mode="markers+text",
                    name=f"{style['badge']} {style['label']}",
                    text=bucket["text"],
                    textposition="middle center",
                    textfont=dict(size=9, color="#111827"),
                    customdata=bucket["customdata"],
                    hovertext=bucket["hover"],
                    hoverinfo="text",
                    marker=dict(
                        symbol=style["symbol"],
                        size=10,
                        color=style["color"],
                        line=dict(color="#FFFFFF", width=1.0),
                    ),
                )
            )

    if week_start <= current_dt.date() <= week_end:
        today_col = current_dt.date().weekday()
        now_y, now_label = _now_line_position(current_dt)
        shapes.append(
            dict(
                type="line",
                x0=today_col - 0.48,
                x1=today_col + 0.48,
                y0=now_y,
                y1=now_y,
                line=dict(color="#D32F2F", width=2.5, dash="dash"),
            )
        )
        annotations.append(
            dict(
                x=today_col,
                y=now_y,
                text=now_label,
                xanchor="center",
                yanchor="bottom",
                showarrow=False,
                font=dict(size=10, color="#D32F2F"),
                bgcolor="rgba(255,255,255,0.88)",
            )
        )

    hour_ticks = list(range(_MIN_START_HOUR, _MAX_END_HOUR + 1))
    x_labels = [
        f"{DAY_NAME_BY_WEEKDAY[d.weekday()]}<br>{d.strftime('%b %d')}"
        + (" (Today)" if d == current_dt.date() else "")
        for d in week_dates
    ]

    fig.update_layout(
        title=title,
        shapes=shapes,
        annotations=annotations,
        xaxis=dict(
            range=[-0.55, 6.55],
            tickvals=list(range(7)),
            ticktext=x_labels,
            showgrid=True,
            gridcolor="#E5E7EB",
            zeroline=False,
            side="top",
        ),
        yaxis=dict(
            range=[float(_MAX_END_HOUR) + 0.3, float(_MIN_START_HOUR) - 0.3],
            tickvals=hour_ticks,
            ticktext=[f"{h:02d}:00" for h in hour_ticks],
            showgrid=True,
            gridcolor="#E5E7EB",
            zeroline=False,
            title="Time of Day",
        ),
        showlegend=True,
        legend=_calendar_legend_layout(y=-0.08),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#111827"),
        margin=dict(l=65, r=25, t=95, b=85),
        template="plotly_white",
        clickmode="event+select",
        height=620,
    )
    return fig


def _dominant_day_status(day_occs: list[CalendarOccurrence]) -> str | None:
    if not day_occs:
        return None
    present = {o.status for o in day_occs}
    for status in CALENDAR_STATUS_PRIORITY:
        if status in present:
            return status
    return "scheduled"


def build_monthly_calendar_figure(
    occurrences: list[CalendarOccurrence],
    *,
    selected_date: date,
    now: datetime | None = None,
) -> go.Figure:
    """Build a 7-column monthly calendar tile grid with class counts, status badges, and today border."""
    target = _coerce_date(selected_date, "selected_date")
    current_dt = now if now is not None else datetime.now()
    month_start, month_end = get_view_date_range("Monthly", target)

    by_date: dict[date, list[CalendarOccurrence]] = {}
    for occ in occurrences:
        if month_start <= occ.occurrence_date <= month_end:
            by_date.setdefault(occ.occurrence_date, []).append(occ)

    cal_weeks = calendar.Calendar(firstweekday=0).monthdatescalendar(
        target.year, target.month
    )
    num_weeks = len(cal_weeks)

    fig = go.Figure()
    title = f"Monthly Schedule - {target.strftime('%B %Y')}"

    shapes: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, list[Any]]] = {}
    empty_tiles: dict[str, list[Any]] = {
        "x": [],
        "y": [],
        "text": [],
        "hover": [],
        "customdata": [],
    }

    for row_idx, week in enumerate(cal_weeks):
        for col_idx, cell_date in enumerate(week):
            in_month = cell_date.month == target.month
            is_today = cell_date == current_dt.date()
            is_selected = cell_date == target
            day_occs = by_date.get(cell_date, []) if in_month else []

            class_occs = [o for o in day_occs if o.section_id is not None]
            conflicts = sum(1 for o in class_occs if o.status == "conflict")
            unstaffed = sum(1 for o in class_occs if o.status == "unstaffed")
            cancelled = sum(1 for o in class_occs if o.status == "cancelled")
            has_holiday = any(o.status == "holiday" for o in day_occs)
            has_exam = any(o.status == "examination" for o in day_occs)
            dom_status = _dominant_day_status(day_occs)

            if not in_month:
                fill_color = "#F9FAFB"
                border_color = "#E5E7EB"
                border_width = 1.0
            elif dom_status is not None:
                fill_color = CALENDAR_STATUS_STYLES[dom_status]["fill"]
                border_color = CALENDAR_STATUS_STYLES[dom_status]["color"]
                border_width = 1.5
            else:
                fill_color = "#FFFFFF"
                border_color = "#D1D5DB"
                border_width = 1.0

            if is_today:
                border_color = "#D32F2F"
                border_width = 3.2
            elif is_selected and in_month:
                border_color = "#111827"
                border_width = 2.4

            shapes.append(
                dict(
                    type="rect",
                    x0=col_idx - 0.46,
                    x1=col_idx + 0.46,
                    y0=row_idx - 0.44,
                    y1=row_idx + 0.44,
                    fillcolor=fill_color,
                    line=dict(color=border_color, width=border_width),
                    layer="below",
                )
            )

            day_header = f"<b>{cell_date.day}</b>" + (" ★Today" if is_today else "")
            badge_parts: list[str] = []
            if conflicts:
                badge_parts.append(f"{CALENDAR_STATUS_STYLES['conflict']['badge']}{conflicts}")
            if unstaffed:
                badge_parts.append(f"{CALENDAR_STATUS_STYLES['unstaffed']['badge']}{unstaffed}")
            if has_exam:
                badge_parts.append(f"{CALENDAR_STATUS_STYLES['examination']['badge']}Exam")
            if has_holiday:
                badge_parts.append(f"{CALENDAR_STATUS_STYLES['holiday']['badge']}Hol")
            if cancelled and not has_holiday:
                badge_parts.append(f"{CALENDAR_STATUS_STYLES['cancelled']['badge']}{cancelled}")

            if not in_month:
                cell_text = f"<span style='color:#9CA3AF'>{cell_date.day}</span>"
                hover_text = f"{cell_date.isoformat()} (outside {target.strftime('%B')})"
            else:
                lines = [day_header]
                if class_occs:
                    lines.append(f"{len(class_occs)} cls")
                if badge_parts:
                    lines.append(" ".join(badge_parts))
                cell_text = "<br>".join(lines)

                special_titles = sorted(
                    {o.special_event_title for o in day_occs if o.special_event_title}
                )
                hover_lines = [
                    f"<b>{cell_date.isoformat()} ({DAY_NAME_BY_WEEKDAY[cell_date.weekday()]})</b>",
                    f"Classes: {len(class_occs)}",
                    f"Conflicts: {conflicts} | Unstaffed: {unstaffed} | Cancelled: {cancelled}",
                ]
                if special_titles:
                    hover_lines.append("Special Events: " + "; ".join(special_titles))
                hover_text = "<br>".join(hover_lines)

            if in_month and dom_status is not None:
                bucket = grouped.setdefault(
                    dom_status,
                    {"x": [], "y": [], "text": [], "hover": [], "customdata": []},
                )
                bucket["x"].append(col_idx)
                bucket["y"].append(row_idx)
                bucket["text"].append(cell_text)
                bucket["hover"].append(hover_text)
                bucket["customdata"].append(cell_date.isoformat())
            else:
                empty_tiles["x"].append(col_idx)
                empty_tiles["y"].append(row_idx)
                empty_tiles["text"].append(cell_text)
                empty_tiles["hover"].append(hover_text)
                empty_tiles["customdata"].append(cell_date.isoformat())

    if empty_tiles["x"]:
        fig.add_trace(
            go.Scatter(
                x=empty_tiles["x"],
                y=empty_tiles["y"],
                mode="text",
                name="Open Day",
                text=empty_tiles["text"],
                textposition="middle center",
                textfont=dict(size=11, color="#374151"),
                customdata=empty_tiles["customdata"],
                hovertext=empty_tiles["hover"],
                hoverinfo="text",
                showlegend=False,
            )
        )

    for status in CALENDAR_STATUS_PRIORITY:
        if status not in grouped:
            continue
        style = CALENDAR_STATUS_STYLES[status]
        bucket = grouped[status]
        fig.add_trace(
            go.Scatter(
                x=bucket["x"],
                y=bucket["y"],
                mode="markers+text",
                name=f"{style['badge']} {style['label']}",
                text=bucket["text"],
                textposition="middle center",
                textfont=dict(size=10, color="#111827"),
                customdata=bucket["customdata"],
                hovertext=bucket["hover"],
                hoverinfo="text",
                marker=dict(
                    symbol=style["symbol"],
                    size=9,
                    color=style["color"],
                    opacity=0.75,
                ),
            )
        )

    fig.update_layout(
        title=title,
        shapes=shapes,
        xaxis=dict(
            range=[-0.55, 6.55],
            tickvals=list(range(7)),
            ticktext=list(WEEK_DAYS),
            showgrid=False,
            zeroline=False,
            side="top",
        ),
        yaxis=dict(
            range=[num_weeks - 0.48, -0.52],
            tickvals=list(range(num_weeks)),
            ticktext=[f"W{idx + 1}" for idx in range(num_weeks)],
            showgrid=False,
            zeroline=False,
        ),
        showlegend=True,
        legend=_calendar_legend_layout(y=-0.08),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#111827"),
        margin=dict(l=45, r=20, t=80, b=80),
        template="plotly_white",
        clickmode="event+select",
        height=560,
    )
    return fig

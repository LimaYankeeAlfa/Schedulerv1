from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import html as _html
import json
from pathlib import Path
from typing import Any

from src.calendar_view import (
    DAY_NAME_BY_WEEKDAY,
    SpecialDateEvent,
    _grid_theme_tokens,
    get_view_date_range,
)
from src.models import DAYS, HOURS, SemesterSchedule

DEFAULT_TEACHER_OPS_PATH: Path = Path("data") / "teacher_ops.json"
USER_ROLES: tuple[str, ...] = ("Administrator", "Teacher", "Student")
TEACHER_STATUSES: tuple[str, ...] = ("available", "in_class", "private_meeting", "off_campus")
REQUEST_STATUSES: tuple[str, ...] = ("pending", "approved", "declined")

TEACHER_STATUS_STYLES: dict[str, dict[str, str]] = {
    "available": {
        "label": "Available for Office Hours",
        "short": "Office Hours",
        "color": "#1E7A56",
        "fill": "#E2F3EB",
        "border": "#9ED8BD",
        "dark_fill": "#112B21",
        "dark_border": "#4ADE9F",
        "dark_text": "#8AEBC2",
        "badge": "●",
    },
    "in_class": {
        "label": "In Class",
        "short": "In Class",
        "color": "#0B6E6E",
        "fill": "#E1F0EE",
        "border": "#A7D7D2",
        "dark_fill": "#122D2C",
        "dark_border": "#34B8AE",
        "dark_text": "#88DCD5",
        "badge": "■",
    },
    "private_meeting": {
        "label": "In a Private Meeting",
        "short": "Private Meeting",
        "color": "#9A6300",
        "fill": "#FAF0D7",
        "border": "#E8C97E",
        "dark_fill": "#2D230E",
        "dark_border": "#EAB348",
        "dark_text": "#F7D78C",
        "badge": "▲",
    },
    "off_campus": {
        "label": "Not on Campus / On Leave",
        "short": "Not on Campus",
        "color": "#626763",
        "fill": "#EAE8E2",
        "border": "#D5D2C8",
        "dark_fill": "#242A27",
        "dark_border": "#48514C",
        "dark_text": "#B5B4AC",
        "badge": "○",
    },
}

_MIN_MINUTE: int = HOURS[0] * 60
_MAX_MINUTE: int = (HOURS[-1] + 1) * 60


def format_minutes_12h(minutes: int) -> str:
    """Format minutes since midnight (e.g. 555 -> '9:15 AM')."""
    total = int(minutes) % (24 * 60)
    h, m = divmod(total, 60)
    return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


def _minutes_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    return int(s1) < int(e2) and int(s2) < int(e1)


def _coerce_iso_date(val: date | datetime | str) -> str:
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    return date.fromisoformat(str(val)).isoformat()


def _validate_window(start_min: int, end_min: int) -> tuple[int, int]:
    s, e = int(start_min), int(end_min)
    if not (_MIN_MINUTE <= s < e <= _MAX_MINUTE):
        raise ValueError(
            f"Time window ({format_minutes_12h(s)} - {format_minutes_12h(e)}) must fall within "
            f"{format_minutes_12h(_MIN_MINUTE)} to {format_minutes_12h(_MAX_MINUTE)}."
        )
    return s, e


@dataclass
class OfficeHourBlock:
    block_id: str
    instructor_id: str
    day: str
    start_min: int
    end_min: int
    location: str = "Faculty Office"

    def __post_init__(self) -> None:
        if self.day not in DAYS:
            raise ValueError(f"Invalid day {self.day!r}; expected one of {DAYS}.")
        self.start_min, self.end_min = _validate_window(self.start_min, self.end_min)
        self.location = str(self.location or "Faculty Office").strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id, "instructor_id": self.instructor_id,
            "day": self.day, "start_min": int(self.start_min), "end_min": int(self.end_min),
            "location": self.location,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OfficeHourBlock:
        return cls(
            str(d["block_id"]), str(d["instructor_id"]), str(d["day"]),
            int(d["start_min"]), int(d["end_min"]), str(d.get("location", "Faculty Office")),
        )


@dataclass
class PrivateMeeting:
    meeting_id: str
    instructor_id: str
    event_date: str
    start_min: int
    end_min: int
    title: str = "Private Meeting"
    requester_name: str = ""
    source: str = "manual"

    def __post_init__(self) -> None:
        self.event_date = _coerce_iso_date(self.event_date)
        self.start_min, self.end_min = _validate_window(self.start_min, self.end_min)
        self.title = str(self.title or "Private Meeting").strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "meeting_id": self.meeting_id, "instructor_id": self.instructor_id,
            "event_date": self.event_date, "start_min": int(self.start_min), "end_min": int(self.end_min),
            "title": self.title, "requester_name": self.requester_name, "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PrivateMeeting:
        return cls(
            str(d["meeting_id"]), str(d["instructor_id"]), str(d["event_date"]),
            int(d["start_min"]), int(d["end_min"]), str(d.get("title", "Private Meeting")),
            str(d.get("requester_name", "")), str(d.get("source", "manual")),
        )


@dataclass
class ManualStatusOverride:
    instructor_id: str
    status: str
    note: str = ""
    effective_date: str | None = None  # None = applies immediately until cleared

    def __post_init__(self) -> None:
        if self.status not in TEACHER_STATUSES:
            raise ValueError(f"Invalid teacher status {self.status!r}; expected one of {TEACHER_STATUSES}.")
        self.note = str(self.note or "").strip()
        self.effective_date = None if not self.effective_date else _coerce_iso_date(self.effective_date)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instructor_id": self.instructor_id, "status": self.status,
            "note": self.note, "effective_date": self.effective_date,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ManualStatusOverride:
        return cls(
            str(d["instructor_id"]), str(d["status"]),
            str(d.get("note", "")), d.get("effective_date"),
        )


@dataclass
class MeetingRequest:
    request_id: str
    instructor_id: str
    requester_name: str
    requester_role: str
    event_date: str
    start_min: int
    end_min: int
    topic: str
    status: str = "pending"
    created_at: str = ""
    decision_note: str = ""

    def __post_init__(self) -> None:
        self.event_date = _coerce_iso_date(self.event_date)
        self.start_min, self.end_min = _validate_window(self.start_min, self.end_min)
        if self.status not in REQUEST_STATUSES:
            raise ValueError(f"Invalid request status {self.status!r}.")
        self.requester_name = str(self.requester_name or "Student").strip()
        self.topic = str(self.topic or "Office Hours Advising").strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "instructor_id": self.instructor_id,
            "requester_name": self.requester_name, "requester_role": self.requester_role,
            "event_date": self.event_date, "start_min": int(self.start_min), "end_min": int(self.end_min),
            "topic": self.topic, "status": self.status, "created_at": self.created_at,
            "decision_note": self.decision_note,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MeetingRequest:
        return cls(
            str(d["request_id"]), str(d["instructor_id"]), str(d["requester_name"]),
            str(d.get("requester_role", "Student")), str(d["event_date"]),
            int(d["start_min"]), int(d["end_min"]), str(d.get("topic", "")),
            str(d.get("status", "pending")), str(d.get("created_at", "")),
            str(d.get("decision_note", "")),
        )


@dataclass
class TeacherOpsStore:
    office_hours: list[OfficeHourBlock] = field(default_factory=list)
    private_meetings: list[PrivateMeeting] = field(default_factory=list)
    manual_overrides: dict[str, ManualStatusOverride] = field(default_factory=dict)
    meeting_requests: list[MeetingRequest] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "office_hours": [b.to_dict() for b in self.office_hours],
            "private_meetings": [m.to_dict() for m in self.private_meetings],
            "manual_overrides": {k: v.to_dict() for k, v in self.manual_overrides.items()},
            "meeting_requests": [r.to_dict() for r in self.meeting_requests],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TeacherOpsStore:
        return cls(
            office_hours=[OfficeHourBlock.from_dict(x) for x in d.get("office_hours", [])],
            private_meetings=[PrivateMeeting.from_dict(x) for x in d.get("private_meetings", [])],
            manual_overrides={
                str(k): ManualStatusOverride.from_dict(v)
                for k, v in d.get("manual_overrides", {}).items()
            },
            meeting_requests=[MeetingRequest.from_dict(x) for x in d.get("meeting_requests", [])],
        )


def _seed_office_hours_for_instructor(schedule: SemesterSchedule, instructor_id: str, idx: int) -> list[OfficeHourBlock]:
    busy_by_day: dict[str, set[int]] = {d: set() for d in DAYS}
    room_by_id = {r.room_id: r for r in schedule.rooms}
    bldg = ""
    for sec in schedule.sections:
        if sec.instructor_id == instructor_id:
            if not bldg and sec.room_id in room_by_id:
                bldg = room_by_id[sec.room_id].building
            for h in range(sec.start_hour, sec.end_hour):
                if sec.day in busy_by_day:
                    busy_by_day[sec.day].add(h)
    office_loc = f"{bldg} Faculty Office" if bldg else "Faculty Office"
    day_order = ("Mon", "Wed", "Fri") if idx % 2 == 0 else ("Tue", "Thu", "Fri")
    pref_hours = [10, 14, 11, 15, 9, 13, 16]
    blocks: list[OfficeHourBlock] = []
    for slot_n, day in enumerate(day_order):
        rotated = pref_hours[(idx + slot_n) % len(pref_hours) :] + pref_hours[: (idx + slot_n) % len(pref_hours)]
        free_h = next((h for h in rotated if h not in busy_by_day[day]), None)
        if free_h is not None:
            blocks.append(
                OfficeHourBlock(
                    block_id=f"OH-{instructor_id}-{day}-{free_h}",
                    instructor_id=instructor_id,
                    day=day,
                    start_min=free_h * 60,
                    end_min=(free_h + 1) * 60,
                    location=office_loc,
                )
            )
        if len(blocks) >= 3:
            break
    return blocks


def seed_default_teacher_ops(schedule: SemesterSchedule) -> TeacherOpsStore:
    """Deterministically seed 2-3 recurring office-hour blocks per active teacher in free slots."""
    blocks: list[OfficeHourBlock] = []
    for idx, inst in enumerate(sorted(schedule.instructors, key=lambda i: i.instructor_id)):
        blocks.extend(_seed_office_hours_for_instructor(schedule, inst.instructor_id, idx))
    return TeacherOpsStore(office_hours=blocks)


def ensure_teacher_ops_for_schedule(store: TeacherOpsStore, schedule: SemesterSchedule) -> TeacherOpsStore:
    """Ensure every instructor in schedule has seeded office hours if none exist for them yet."""
    have = {b.instructor_id for b in store.office_hours}
    missing = [inst for inst in sorted(schedule.instructors, key=lambda i: i.instructor_id) if inst.instructor_id not in have]
    if not missing:
        return store
    out = copy.deepcopy(store)
    for idx, inst in enumerate(missing):
        out.office_hours.extend(_seed_office_hours_for_instructor(schedule, inst.instructor_id, idx))
    return out


def save_teacher_ops(store: TeacherOpsStore, path: str | Path = DEFAULT_TEACHER_OPS_PATH) -> Path:
    """Persist TeacherOpsStore atomically to JSON (never touches original dataset files)."""
    from src.config import atomic_write_text

    return atomic_write_text(path, json.dumps(store.to_dict(), indent=2) + "\n")


def load_teacher_ops(
    path: str | Path = DEFAULT_TEACHER_OPS_PATH,
    schedule: SemesterSchedule | None = None,
) -> TeacherOpsStore:
    """Load TeacherOpsStore from JSON, falling back to deterministic defaults when missing."""
    p = Path(path)
    if p.exists():
        store = TeacherOpsStore.from_dict(json.loads(p.read_text(encoding="utf-8")))
        return ensure_teacher_ops_for_schedule(store, schedule) if schedule is not None else store
    return seed_default_teacher_ops(schedule) if schedule is not None else TeacherOpsStore()


def _is_section_cancelled(
    sec_id: str,
    target_date: date,
    start_min: int,
    end_min: int,
    special_events: list[SpecialDateEvent] | None,
) -> SpecialDateEvent | None:
    if not special_events:
        return None
    for ev in special_events:
        if ev.event_date != target_date or ev.event_type not in ("holiday", "suspended"):
            continue
        if ev.section_ids and sec_id not in ev.section_ids:
            continue
        if ev.start_hour is None or ev.end_hour is None:
            return ev
        if _minutes_overlap(start_min, end_min, ev.start_hour * 60, ev.end_hour * 60):
            return ev
    return None


def _active_sections_for_teacher_on_date(
    schedule: SemesterSchedule,
    instructor_id: str,
    target_date: date,
    special_events: list[SpecialDateEvent] | None = None,
) -> list[Any]:
    day_name = DAY_NAME_BY_WEEKDAY[target_date.weekday()]
    if day_name not in DAYS:
        return []
    out = []
    for sec in schedule.sections:
        if sec.instructor_id != instructor_id or sec.day != day_name:
            continue
        if _is_section_cancelled(sec.section_id, target_date, sec.start_hour * 60, sec.end_hour * 60, special_events):
            continue
        out.append(sec)
    out.sort(key=lambda s: (s.start_hour, s.end_hour, s.section_id))
    return out


def _can_see_full_schedule(role: str, instructor_id: str, viewer_instructor_id: str | None) -> bool:
    return role == "Administrator" or (role == "Teacher" and viewer_instructor_id == instructor_id)


def evaluate_teacher_status(
    schedule: SemesterSchedule,
    store: TeacherOpsStore,
    instructor_id: str,
    target_date: date,
    target_min: int,
    *,
    role: str = "Administrator",
    viewer_instructor_id: str | None = None,
    special_events: list[SpecialDateEvent] | None = None,
) -> dict[str, Any]:
    """Compute a teacher's live status at (target_date, target_min) with strict precedence and role privacy."""
    inst = next((i for i in schedule.instructors if i.instructor_id == instructor_id), None)
    if inst is None:
        raise ValueError(f"Unknown instructor_id: {instructor_id!r}.")
    courses = {c.course_id: c for c in schedule.courses}
    rooms = {r.room_id: r for r in schedule.rooms}
    full_access = _can_see_full_schedule(role, instructor_id, viewer_instructor_id)
    iso_d = target_date.isoformat()
    day_name = DAY_NAME_BY_WEEKDAY[target_date.weekday()]
    taught_courses = sorted({s.course_id for s in schedule.sections if s.instructor_id == instructor_id})
    taught_labels = [
        f"{cid} - {courses[cid].name}" if cid in courses else cid for cid in taught_courses
    ]

    base: dict[str, Any] = {
        "instructor_id": inst.instructor_id,
        "name": inst.name,
        "department": inst.department,
        "is_active": bool(inst.is_active),
        "subjects": taught_courses,
        "subject_labels": taught_labels,
        "room_id": None,
        "building": None,
        "floor": None,
        "course_id": None,
        "section_id": None,
        "end_time": None,
        "is_manual_override": False,
    }

    def _finish(status: str, summary: str, detail: str, **extra: Any) -> dict[str, Any]:
        st_meta = TEACHER_STATUS_STYLES[status]
        return {
            **base,
            **extra,
            "status": status,
            "status_label": st_meta["label"],
            "short_label": st_meta["short"],
            "color": st_meta["color"],
            "summary": summary,
            "detail": detail,
        }

    # 1. Inactive / laid-off instructor -> Gray
    if not inst.is_active:
        return _finish("off_campus", "On leave / not currently teaching", "Inactive faculty member")

    # 2. Manual status override
    ov = store.manual_overrides.get(instructor_id)
    if ov is not None and (ov.effective_date is None or ov.effective_date == iso_d):
        if ov.status == "private_meeting":
            pub = "In a private meeting"
            det = ov.note if (full_access and ov.note) else pub
            return _finish("private_meeting", pub, det, is_manual_override=True)
        if ov.status == "available":
            pub = f"Available for office hours{f' ({ov.note})' if ov.note else ''}"
            return _finish("available", pub, pub, is_manual_override=True)
        if ov.status == "in_class":
            pub = "In class (manual status)"
            det = ov.note if (full_access and ov.note) else pub
            return _finish("in_class", pub, det, is_manual_override=True)
        det = ov.note if (full_access and ov.note) else "Not on campus / on leave"
        return _finish("off_campus", "Not on campus / on leave", det, is_manual_override=True)

    # 3. Active scheduled class -> Red (with end time; course code hidden from Students)
    day_secs = _active_sections_for_teacher_on_date(schedule, instructor_id, target_date, special_events)
    active_sec = next((s for s in day_secs if s.start_hour * 60 <= target_min < s.end_hour * 60), None)
    if active_sec is not None:
        end_lbl = format_minutes_12h(active_sec.end_hour * 60)
        rm = rooms.get(active_sec.room_id)
        if full_access:
            c_name = courses[active_sec.course_id].name if active_sec.course_id in courses else active_sec.course_id
            summary = f"In class ({active_sec.course_id}) until {end_lbl}"
            detail = f"{active_sec.course_id} {c_name} ({active_sec.section_id}) in Room {active_sec.room_id} until {end_lbl}"
            return _finish(
                "in_class", summary, detail,
                room_id=active_sec.room_id, building=rm.building if rm else None,
                floor=int(rm.floor) if rm else None,
                course_id=active_sec.course_id, section_id=active_sec.section_id, end_time=end_lbl,
            )
        summary = f"In class until {end_lbl}"
        detail = f"In class until {end_lbl} (Room {active_sec.room_id})"
        return _finish(
            "in_class", summary, detail,
            room_id=active_sec.room_id, building=rm.building if rm else None,
            floor=int(rm.floor) if rm else None, end_time=end_lbl,
        )

    # 4. Scheduled private meeting (or approved student meeting) -> Amber (details hidden!)
    active_mtg = next(
        (
            m for m in store.private_meetings
            if m.instructor_id == instructor_id and m.event_date == iso_d and m.start_min <= target_min < m.end_min
        ),
        None,
    )
    if active_mtg is not None:
        end_lbl = format_minutes_12h(active_mtg.end_min)
        pub = "In a private meeting"
        detail = f"Private meeting: {active_mtg.title} (until {end_lbl})" if full_access else pub
        return _finish("private_meeting", pub, detail, end_time=end_lbl if full_access else None)

    # 5. Scheduled office hours -> Green
    active_oh = next(
        (
            b for b in store.office_hours
            if b.instructor_id == instructor_id and b.day == day_name and b.start_min <= target_min < b.end_min
        ),
        None,
    )
    if active_oh is not None:
        end_lbl = format_minutes_12h(active_oh.end_min)
        summary = f"Available for office hours until {end_lbl}"
        detail = f"Office hours ({format_minutes_12h(active_oh.start_min)} - {end_lbl}) · {active_oh.location}"
        return _finish("available", summary, detail, end_time=end_lbl)

    # 6. Outside office hours / no campus block -> Gray
    # Include teacher's primary classroom link if they teach today so users can still locate them on the map.
    next_sec = next((s for s in day_secs if s.start_hour * 60 > target_min), None)
    extra: dict[str, Any] = {}
    if next_sec is not None:
        rm = rooms.get(next_sec.room_id)
        extra = {
            "room_id": next_sec.room_id,
            "building": rm.building if rm else None,
            "floor": int(rm.floor) if rm else None,
        }
        next_hint = f"Next class at {format_minutes_12h(next_sec.start_hour * 60)}"
    else:
        next_hint = "Not scheduled on campus at this time"
    return _finish("off_campus", "Not on campus", next_hint, **extra)


def list_teacher_availability(
    schedule: SemesterSchedule,
    store: TeacherOpsStore,
    target_date: date,
    target_min: int,
    *,
    role: str = "Administrator",
    viewer_instructor_id: str | None = None,
    department: str = "All",
    subject: str = "All",
    status_filter: str = "All",
    search_query: str = "",
    special_events: list[SpecialDateEvent] | None = None,
) -> list[dict[str, Any]]:
    """Return filtered teacher availability records sorted with Available teachers first."""
    rank = {"available": 0, "in_class": 1, "private_meeting": 2, "off_campus": 3}
    q = search_query.strip().lower()
    rows: list[dict[str, Any]] = []
    for inst in schedule.instructors:
        if department != "All" and inst.department != department:
            continue
        rec = evaluate_teacher_status(
            schedule, store, inst.instructor_id, target_date, target_min,
            role=role, viewer_instructor_id=viewer_instructor_id, special_events=special_events,
        )
        if subject != "All" and subject not in rec["subjects"]:
            continue
        if status_filter != "All" and rec["status"] != status_filter:
            continue
        if q:
            hay = " ".join([rec["name"], rec["department"], *rec["subject_labels"], rec["status_label"]]).lower()
            if q not in hay:
                continue
        rows.append(rec)
    rows.sort(key=lambda r: (rank.get(r["status"], 9), r["name"], r["instructor_id"]))
    return rows


def set_manual_status(
    store: TeacherOpsStore,
    instructor_id: str,
    status: str,
    *,
    note: str = "",
    effective_date: date | str | None = None,
) -> TeacherOpsStore:
    """Set or update a teacher's manual availability status override."""
    out = copy.deepcopy(store)
    out.manual_overrides[instructor_id] = ManualStatusOverride(
        instructor_id=instructor_id,
        status=status,
        note=note,
        effective_date=None if effective_date is None else _coerce_iso_date(effective_date),
    )
    return out


def clear_manual_status(store: TeacherOpsStore, instructor_id: str) -> TeacherOpsStore:
    """Clear a teacher's manual availability override, returning to automatic schedule status."""
    out = copy.deepcopy(store)
    out.manual_overrides.pop(instructor_id, None)
    return out


def add_private_meeting(
    store: TeacherOpsStore,
    instructor_id: str,
    *,
    event_date: date | str,
    start_min: int,
    end_min: int,
    title: str = "Private Meeting",
    requester_name: str = "",
    source: str = "manual",
) -> tuple[TeacherOpsStore, PrivateMeeting]:
    """Add a dated private meeting block for a teacher."""
    out = copy.deepcopy(store)
    existing = {m.meeting_id for m in out.private_meetings}
    idx = len(existing) + 1
    while f"MTG-{idx:04d}" in existing:
        idx += 1
    mtg = PrivateMeeting(
        meeting_id=f"MTG-{idx:04d}",
        instructor_id=instructor_id,
        event_date=_coerce_iso_date(event_date),
        start_min=start_min,
        end_min=end_min,
        title=title,
        requester_name=requester_name,
        source=source,
    )
    out.private_meetings.append(mtg)
    return out, mtg


def _teacher_slot_conflict(
    schedule: SemesterSchedule,
    store: TeacherOpsStore,
    instructor_id: str,
    target_date: date,
    start_min: int,
    end_min: int,
    special_events: list[SpecialDateEvent] | None = None,
) -> str | None:
    inst = next((i for i in schedule.instructors if i.instructor_id == instructor_id), None)
    if inst is None or not inst.is_active:
        return "This teacher is currently inactive or on leave."
    for sec in _active_sections_for_teacher_on_date(schedule, instructor_id, target_date, special_events):
        if _minutes_overlap(start_min, end_min, sec.start_hour * 60, sec.end_hour * 60):
            return f"Conflicts with a scheduled class ({format_minutes_12h(sec.start_hour * 60)} - {format_minutes_12h(sec.end_hour * 60)})."
    iso_d = target_date.isoformat()
    for mtg in store.private_meetings:
        if mtg.instructor_id == instructor_id and mtg.event_date == iso_d and _minutes_overlap(start_min, end_min, mtg.start_min, mtg.end_min):
            return f"Conflicts with an existing meeting ({format_minutes_12h(mtg.start_min)} - {format_minutes_12h(mtg.end_min)})."
    return None


def submit_meeting_request(
    schedule: SemesterSchedule,
    store: TeacherOpsStore,
    *,
    instructor_id: str,
    requester_name: str,
    requester_role: str,
    event_date: date | str,
    start_min: int,
    end_min: int,
    topic: str,
    special_events: list[SpecialDateEvent] | None = None,
) -> tuple[TeacherOpsStore, MeetingRequest]:
    """Submit a Pending office-hour meeting request after checking class and meeting conflicts."""
    target_d = date.fromisoformat(_coerce_iso_date(event_date))
    s_min, e_min = _validate_window(start_min, end_min)
    conflict = _teacher_slot_conflict(schedule, store, instructor_id, target_d, s_min, e_min, special_events)
    if conflict:
        raise ValueError(conflict)
    out = copy.deepcopy(store)
    existing = {r.request_id for r in out.meeting_requests}
    idx = len(existing) + 1
    while f"MREQ-{idx:04d}" in existing:
        idx += 1
    req = MeetingRequest(
        request_id=f"MREQ-{idx:04d}",
        instructor_id=instructor_id,
        requester_name=requester_name,
        requester_role=requester_role,
        event_date=target_d.isoformat(),
        start_min=s_min,
        end_min=e_min,
        topic=topic,
        status="pending",
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    out.meeting_requests.append(req)
    return out, req


def decide_meeting_request(
    schedule: SemesterSchedule,
    store: TeacherOpsStore,
    request_id: str,
    *,
    approve: bool,
    decision_note: str = "",
    special_events: list[SpecialDateEvent] | None = None,
) -> tuple[TeacherOpsStore, MeetingRequest]:
    """Approve or decline a pending meeting request; approval automatically books an Amber private meeting."""
    out = copy.deepcopy(store)
    req = next((r for r in out.meeting_requests if r.request_id == request_id), None)
    if req is None:
        raise ValueError(f"Unknown meeting request: {request_id!r}.")
    if req.status != "pending":
        raise ValueError(f"Meeting request {request_id} is already {req.status}.")
    if approve:
        target_d = date.fromisoformat(req.event_date)
        conflict = _teacher_slot_conflict(schedule, out, req.instructor_id, target_d, req.start_min, req.end_min, special_events)
        if conflict:
            raise ValueError(f"Cannot approve request: {conflict}")
        req.status = "approved"
        req.decision_note = decision_note.strip()
        out, _ = add_private_meeting(
            out,
            req.instructor_id,
            event_date=req.event_date,
            start_min=req.start_min,
            end_min=req.end_min,
            title=f"Office Hours: {req.topic}",
            requester_name=req.requester_name,
            source="meeting_request",
        )
    else:
        req.status = "declined"
        req.decision_note = decision_note.strip()
    return out, req


def build_teacher_weekly_schedule_html(
    schedule: SemesterSchedule,
    store: TeacherOpsStore,
    instructor_id: str,
    *,
    selected_date: date,
    role: str = "Administrator",
    viewer_instructor_id: str | None = None,
    dark_mode: bool = False,
    light_tint: str = "Cloud Frost",
    special_events: list[SpecialDateEvent] | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Build a clickable pastel weekly schedule grid for one teacher with privacy-filtered labels."""
    w_start, _w_end = get_view_date_range("Weekly", selected_date)
    dates = [w_start + timedelta(days=i) for i in range(5)]
    full_access = _can_see_full_schedule(role, instructor_id, viewer_instructor_id)
    courses = {c.course_id: c for c in schedule.courses}
    slot_meta: dict[str, dict[str, Any]] = {}

    row_h = 52
    hours = list(range(HOURS[0], HOURS[-1] + 2))
    total_h = (len(hours) - 1) * row_h
    frame_bg, card_bg, hdr_bg, line_col, hdr_txt, time_txt, sub_txt, today_bg, shadow = _grid_theme_tokens(dark_mode, light_tint)
    grid_tpl = "68px repeat(5, minmax(0, 1fr))"

    hdrs = ["<div class='sg-corner'></div>"] + [
        f"<div class='sg-day-hdr'><div>{DAY_NAME_BY_WEEKDAY[d.weekday()].upper()}</div>"
        f"<div class='sg-day-sub'>{d.strftime('%b %d')}</div></div>"
        for d in dates
    ]
    time_html = "".join(
        f"<div class='sg-time-slot' style='height:{row_h}px;'>{format_minutes_12h(h * 60).replace(':00 ', ' ')}</div>"
        for h in hours[:-1]
    ) + f"<div class='sg-time-end-row'>{format_minutes_12h(hours[-1] * 60).replace(':00 ', ' ')}</div>"

    cols_html: list[str] = []
    today_d = date.today()
    for d in dates:
        iso_d = d.isoformat()
        day_name = DAY_NAME_BY_WEEKDAY[d.weekday()]
        hour_lines = "".join(f"<div class='sg-hour-cell' style='height:{row_h}px;'></div>" for _ in range(len(hours) - 1))
        cards: list[str] = []

        # Collect items (classes, private meetings, office hours not covered by meetings/classes)
        secs = _active_sections_for_teacher_on_date(schedule, instructor_id, d, special_events)
        mtgs = [m for m in store.private_meetings if m.instructor_id == instructor_id and m.event_date == iso_d]
        ohs = [b for b in store.office_hours if b.instructor_id == instructor_id and b.day == day_name]

        def _card_div(occ_id: str, status: str, s_min: int, e_min: int, title: str, sub: str, tip: str) -> str:
            st_s = TEACHER_STATUS_STYLES[status]
            fill = st_s["dark_fill"] if dark_mode else st_s["fill"]
            border = st_s["dark_border"] if dark_mode else st_s["border"]
            t_col = st_s["dark_text"] if dark_mode else st_s["color"]
            top_px = max(0.0, ((s_min - _MIN_MINUTE) / 60.0) * row_h) + 2
            h_px = max(26.0, ((e_min - s_min) / 60.0) * row_h - 4)
            return (
                f"<div class='sg-card' data-occ-id='{_html.escape(occ_id, quote=True)}' "
                f"title='{_html.escape(tip, quote=True)}' style='top:{top_px:.1f}px;height:{h_px:.1f}px;"
                f"left:4px;width:calc(100% - 8px);background:{fill};border:1.2px solid {border};'>"
                f"<div class='sg-card-title' style='color:{t_col};'>{_html.escape(title)}</div>"
                f"<div class='sg-card-sub' style='color:{t_col};opacity:0.88;'>{_html.escape(sub)}</div></div>"
            )

        for b in ohs:
            blocked = any(_minutes_overlap(b.start_min, b.end_min, s.start_hour * 60, s.end_hour * 60) for s in secs) or any(
                _minutes_overlap(b.start_min, b.end_min, m.start_min, m.end_min) for m in mtgs
            )
            if blocked:
                continue
            oid = f"ta_oh:{instructor_id}:{iso_d}:{b.start_min}:{b.end_min}"
            slot_meta[oid] = {
                "kind": "office_hours", "instructor_id": instructor_id, "event_date": iso_d,
                "start_min": b.start_min, "end_min": b.end_min, "location": b.location,
            }
            rng = f"{format_minutes_12h(b.start_min)} - {format_minutes_12h(b.end_min)}"
            cards.append(_card_div(oid, "available", b.start_min, b.end_min, "Office Hours (Click to Book)", f"{rng} · {b.location}", f"Click to request a meeting ({rng})"))

        for m in mtgs:
            oid = f"ta_mtg:{m.meeting_id}"
            slot_meta[oid] = {
                "kind": "private_meeting", "instructor_id": instructor_id, "event_date": iso_d,
                "start_min": m.start_min, "end_min": m.end_min,
                "title": m.title if full_access else "Private Meeting",
            }
            rng = f"{format_minutes_12h(m.start_min)} - {format_minutes_12h(m.end_min)}"
            title = m.title if full_access else "Private Meeting"
            cards.append(_card_div(oid, "private_meeting", m.start_min, m.end_min, title, rng if full_access else "Busy (Private)", title))

        for cls_idx, s in enumerate(secs):
            s_min, e_min = s.start_hour * 60, s.end_hour * 60
            oid = f"ta_cls:{s.section_id}:{iso_d}" if full_access else f"ta_cls:{iso_d}:{s_min}:{e_min}:{cls_idx}"
            end_lbl = format_minutes_12h(e_min)
            slot_meta[oid] = {
                "kind": "class", "instructor_id": instructor_id, "event_date": iso_d,
                "start_min": s_min, "end_min": e_min, "room_id": s.room_id,
                "section_id": s.section_id if full_access else None,
                "course_id": s.course_id if full_access else None,
            }
            if full_access:
                c_name = courses[s.course_id].name if s.course_id in courses else s.course_id
                cards.append(_card_div(oid, "in_class", s_min, e_min, f"{s.course_id} · {s.section_id}", f"Ends {end_lbl} · Room {s.room_id}", f"{s.course_id} {c_name} in Room {s.room_id}"))
            else:
                cards.append(_card_div(oid, "in_class", s_min, e_min, "In Class", f"Ends {end_lbl} · Room {s.room_id}", f"In class until {end_lbl}"))

        col_bg = f"background:{today_bg};" if d == today_d else ""
        cols_html.append(f"<div class='sg-day-col' style='height:{total_h + 20}px;{col_bg}'>{hour_lines}{''.join(cards)}</div>")

    legend = "".join(
        f"<span class='sg-leg-item'><span class='sg-leg-swatch' style='background:"
        f"{TEACHER_STATUS_STYLES[k]['dark_fill'] if dark_mode else TEACHER_STATUS_STYLES[k]['fill']};"
        f"border-color:{TEACHER_STATUS_STYLES[k]['dark_border'] if dark_mode else TEACHER_STATUS_STYLES[k]['border']};'></span>"
        f"{TEACHER_STATUS_STYLES[k]['label']}</span>"
        for k in TEACHER_STATUSES
    )
    html_str = f"""<style>
.sg-frame {{ background:{frame_bg}; padding:9px; border-radius:16px; box-shadow:{shadow}; margin:4px 0 10px; }}
.sg-shell {{ background:{card_bg}; border-radius:11px; overflow:hidden; border:1px solid {line_col}; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }}
.sg-hdr-row {{ display:grid; background:{hdr_bg}; border-bottom:1px solid {line_col}; }}
.sg-corner {{ border-right:1px solid {line_col}; }}
.sg-day-hdr {{ text-align:center; padding:9px 4px; font-size:12.5px; font-weight:700; color:{hdr_txt}; border-right:1px solid {line_col}; }}
.sg-day-hdr:last-child {{ border-right:none; }}
.sg-day-sub {{ font-size:11px; font-weight:500; color:{sub_txt}; margin-top:1px; }}
.sg-body {{ display:grid; }}
.sg-time-col {{ border-right:1px solid {line_col}; position:relative; background:{card_bg}; }}
.sg-time-slot {{ padding:4px 8px 0 0; text-align:right; font-size:11.5px; font-weight:600; color:{time_txt}; border-bottom:1px solid {line_col}; box-sizing:border-box; font-variant-numeric:tabular-nums; }}
.sg-time-end-row {{ height:20px; padding:2px 8px 0 0; text-align:right; font-size:11px; font-weight:600; color:{sub_txt}; box-sizing:border-box; font-variant-numeric:tabular-nums; }}
.sg-day-col {{ position:relative; border-right:1px solid {line_col}; box-sizing:border-box; }}
.sg-day-col:last-child {{ border-right:none; }}
.sg-hour-cell {{ border-bottom:1px solid {line_col}; box-sizing:border-box; }}
.sg-card {{ position:absolute; border-radius:9px; padding:4px 8px; box-sizing:border-box; overflow:hidden; cursor:pointer; transition:transform 0.12s ease, box-shadow 0.12s ease; }}
.sg-card:hover {{ z-index:20; transform:translateY(-1px); box-shadow:0 4px 12px rgba(15,37,68,0.18); }}
.sg-card-title {{ font-size:12px; font-weight:700; line-height:1.22; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sg-card-sub {{ font-size:10.5px; font-weight:500; line-height:1.25; margin-top:1px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-variant-numeric:tabular-nums; }}
.sg-legend {{ display:flex; flex-wrap:wrap; justify-content:center; gap:10px 16px; padding:9px 12px; background:{hdr_bg}; border-top:1px solid {line_col}; font-size:11.5px; font-weight:600; color:{time_txt}; }}
.sg-leg-item {{ display:inline-flex; align-items:center; gap:6px; }}
.sg-leg-swatch {{ width:13px; height:13px; border-radius:4px; border:1px solid; display:inline-block; }}
</style>
<div class='sg-frame'><div class='sg-shell'>
<div class='sg-hdr-row' style='grid-template-columns:{grid_tpl};'>{''.join(hdrs)}</div>
<div class='sg-body' style='grid-template-columns:{grid_tpl};'><div class='sg-time-col' style='height:{total_h + 20}px;'>{time_html}</div>{''.join(cols_html)}</div>
<div class='sg-legend'>{legend}</div>
</div></div>"""
    return html_str, slot_meta

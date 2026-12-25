from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import html as _html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.calendar_view import (
    DAY_NAME_BY_WEEKDAY,
    SpecialDateEvent,
    _grid_theme_tokens,
    get_view_date_range,
)
from src.floorplan_editor import FloorLayout
from src.models import DAYS, HOURS, Room, SemesterSchedule
from src.teacher_availability import REQUEST_STATUSES, format_minutes_12h

DEFAULT_CAMPUS_OPS_PATH: Path = Path("data") / "campus_ops.json"
STANDARD_EQUIPMENT: tuple[str, ...] = (
    "Whiteboard",
    "Projector",
    "Air Conditioning",
    "Lab Computers",
    "Lab Equipment",
    "Audio System",
    "Smart Board",
    "Video Conferencing",
)
ROOM_LIVE_STATUSES: tuple[str, ...] = ("empty", "in_class", "ending_soon", "locked")
ROOM_LOCK_REASONS: tuple[str, ...] = ("locked", "maintenance", "restricted")
DAILY_EVENT_KINDS: tuple[str, ...] = ("class_change", "exam", "event", "request_booking")

CAMPUS_LIVE_STYLES: dict[str, dict[str, str]] = {
    "empty": {
        "label": "Empty",
        "color": "#15803D",
        "fill": "#DCFCE7",
        "border": "#86EFAC",
        "dark_fill": "#12352A",
        "dark_border": "#34D399",
        "dark_text": "#A7F3D0",
    },
    "in_class": {
        "label": "Class in Session",
        "color": "#B91C1C",
        "fill": "#FEE2E2",
        "border": "#FCA5A5",
        "dark_fill": "#3B1D22",
        "dark_border": "#EF4444",
        "dark_text": "#FECACA",
    },
    "ending_soon": {
        "label": "Ends in < 15 min",
        "color": "#B45309",
        "fill": "#FEF3C7",
        "border": "#FCD34D",
        "dark_fill": "#3B2A14",
        "dark_border": "#FBBF24",
        "dark_text": "#FDE68A",
    },
    "locked": {
        "label": "Locked / Maintenance / Restricted",
        "color": "#475569",
        "fill": "#E2E8F0",
        "border": "#94A3B8",
        "dark_fill": "#1E293B",
        "dark_border": "#64748B",
        "dark_text": "#CBD5E1",
    },
}

_MIN_MINUTE: int = HOURS[0] * 60
_MAX_MINUTE: int = (HOURS[-1] + 1) * 60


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
class RoomLockOverride:
    lock_id: str
    room_id: str
    reason: str = "locked"
    note: str = ""
    event_date: str | None = None
    start_min: int | None = None
    end_min: int | None = None

    def __post_init__(self) -> None:
        if self.reason not in ROOM_LOCK_REASONS:
            raise ValueError(f"Invalid lock reason {self.reason!r}; expected one of {ROOM_LOCK_REASONS}.")
        self.event_date = None if not self.event_date else _coerce_iso_date(self.event_date)
        if (self.start_min is None) != (self.end_min is None):
            raise ValueError("start_min and end_min must both be set or both be None.")
        if self.start_min is not None and self.end_min is not None:
            self.start_min, self.end_min = _validate_window(self.start_min, self.end_min)
        self.note = str(self.note or "").strip()

    def matches(self, target_date: date, target_min: int) -> bool:
        if self.event_date is not None and self.event_date != target_date.isoformat():
            return False
        if self.start_min is not None and self.end_min is not None:
            return self.start_min <= target_min < self.end_min
        return True

    def overlaps_window(self, target_date: date, start_min: int, end_min: int) -> bool:
        if self.event_date is not None and self.event_date != target_date.isoformat():
            return False
        if self.start_min is not None and self.end_min is not None:
            return _minutes_overlap(self.start_min, self.end_min, start_min, end_min)
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "lock_id": self.lock_id, "room_id": self.room_id, "reason": self.reason,
            "note": self.note, "event_date": self.event_date,
            "start_min": self.start_min, "end_min": self.end_min,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RoomLockOverride:
        return cls(
            str(d["lock_id"]), str(d["room_id"]), str(d.get("reason", "locked")),
            str(d.get("note", "")), d.get("event_date"),
            None if d.get("start_min") is None else int(d["start_min"]),
            None if d.get("end_min") is None else int(d["end_min"]),
        )


@dataclass
class DailyRoomEvent:
    override_id: str
    room_id: str
    event_date: str
    start_min: int
    end_min: int
    title: str
    course_code: str = ""
    instructor_name: str = ""
    kind: str = "event"
    source: str = "manual"

    def __post_init__(self) -> None:
        self.event_date = _coerce_iso_date(self.event_date)
        self.start_min, self.end_min = _validate_window(self.start_min, self.end_min)
        if self.kind not in DAILY_EVENT_KINDS:
            raise ValueError(f"Invalid daily event kind {self.kind!r}.")
        self.title = str(self.title or "Scheduled Event").strip()
        self.course_code = str(self.course_code or "").strip()
        self.instructor_name = str(self.instructor_name or "").strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "override_id": self.override_id, "room_id": self.room_id,
            "event_date": self.event_date, "start_min": int(self.start_min), "end_min": int(self.end_min),
            "title": self.title, "course_code": self.course_code,
            "instructor_name": self.instructor_name, "kind": self.kind, "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DailyRoomEvent:
        return cls(
            str(d["override_id"]), str(d["room_id"]), str(d["event_date"]),
            int(d["start_min"]), int(d["end_min"]), str(d["title"]),
            str(d.get("course_code", "")), str(d.get("instructor_name", "")),
            str(d.get("kind", "event")), str(d.get("source", "manual")),
        )


@dataclass
class ClassroomRequest:
    request_id: str
    room_id: str
    requester_name: str
    requester_role: str
    event_date: str
    start_min: int
    end_min: int
    purpose_kind: str  # "class" or "event"
    title: str
    status: str = "pending"
    created_at: str = ""
    decision_note: str = ""

    def __post_init__(self) -> None:
        self.event_date = _coerce_iso_date(self.event_date)
        self.start_min, self.end_min = _validate_window(self.start_min, self.end_min)
        if self.purpose_kind not in ("class", "event"):
            raise ValueError(f"Invalid purpose_kind {self.purpose_kind!r}; expected 'class' or 'event'.")
        if self.status not in REQUEST_STATUSES:
            raise ValueError(f"Invalid request status {self.status!r}.")
        self.requester_name = str(self.requester_name or "Campus User").strip()
        self.title = str(self.title or "Classroom Booking").strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "room_id": self.room_id,
            "requester_name": self.requester_name, "requester_role": self.requester_role,
            "event_date": self.event_date, "start_min": int(self.start_min), "end_min": int(self.end_min),
            "purpose_kind": self.purpose_kind, "title": self.title,
            "status": self.status, "created_at": self.created_at, "decision_note": self.decision_note,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClassroomRequest:
        return cls(
            str(d["request_id"]), str(d["room_id"]), str(d["requester_name"]),
            str(d.get("requester_role", "Teacher")), str(d["event_date"]),
            int(d["start_min"]), int(d["end_min"]), str(d.get("purpose_kind", "event")),
            str(d.get("title", "")), str(d.get("status", "pending")),
            str(d.get("created_at", "")), str(d.get("decision_note", "")),
        )


@dataclass
class CampusOpsStore:
    room_equipment: dict[str, list[str]] = field(default_factory=dict)
    room_locks: list[RoomLockOverride] = field(default_factory=list)
    daily_events: list[DailyRoomEvent] = field(default_factory=list)
    classroom_requests: list[ClassroomRequest] = field(default_factory=list)
    base_url: str = "http://localhost:8501"

    def to_dict(self) -> dict[str, Any]:
        return {
            "room_equipment": {k: list(v) for k, v in self.room_equipment.items()},
            "room_locks": [lk.to_dict() for lk in self.room_locks],
            "daily_events": [ev.to_dict() for ev in self.daily_events],
            "classroom_requests": [r.to_dict() for r in self.classroom_requests],
            "base_url": self.base_url,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CampusOpsStore:
        return cls(
            room_equipment={str(k): [str(x) for x in v] for k, v in d.get("room_equipment", {}).items()},
            room_locks=[RoomLockOverride.from_dict(x) for x in d.get("room_locks", [])],
            daily_events=[DailyRoomEvent.from_dict(x) for x in d.get("daily_events", [])],
            classroom_requests=[ClassroomRequest.from_dict(x) for x in d.get("classroom_requests", [])],
            base_url=str(d.get("base_url", "http://localhost:8501")),
        )


def _default_equipment_for_room(room: Room) -> list[str]:
    tags = ["Whiteboard", "Projector", "Air Conditioning"]
    if room.is_lab:
        tags.extend(["Lab Computers", "Lab Equipment"])
    if int(room.capacity) >= 45:
        tags.append("Audio System")
    if int(room.floor) >= 2 or (sum(ord(ch) for ch in room.room_id) % 2 == 0):
        tags.append("Smart Board")
    if int(room.capacity) >= 35 and not room.is_lab:
        tags.append("Video Conferencing")
    return tags


def seed_default_campus_ops(schedule: SemesterSchedule) -> CampusOpsStore:
    """Deterministically seed per-room equipment tags without altering original Room records."""
    return CampusOpsStore(
        room_equipment={r.room_id: _default_equipment_for_room(r) for r in sorted(schedule.rooms, key=lambda rm: rm.room_id)}
    )


def ensure_campus_ops_for_schedule(store: CampusOpsStore, schedule: SemesterSchedule) -> CampusOpsStore:
    out = copy.deepcopy(store)
    for r in schedule.rooms:
        if r.room_id not in out.room_equipment:
            out.room_equipment[r.room_id] = _default_equipment_for_room(r)
    return out


def save_campus_ops(store: CampusOpsStore, path: str | Path = DEFAULT_CAMPUS_OPS_PATH) -> Path:
    """Persist CampusOpsStore atomically to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp"
    try:
        tmp.write_text(json.dumps(store.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def load_campus_ops(
    path: str | Path = DEFAULT_CAMPUS_OPS_PATH,
    schedule: SemesterSchedule | None = None,
) -> CampusOpsStore:
    p = Path(path)
    if p.exists():
        store = CampusOpsStore.from_dict(json.loads(p.read_text(encoding="utf-8")))
        return ensure_campus_ops_for_schedule(store, schedule) if schedule is not None else store
    return seed_default_campus_ops(schedule) if schedule is not None else CampusOpsStore()


def resolve_room_deep_link(schedule: SemesterSchedule, room_id: str | None) -> dict[str, Any] | None:
    """Resolve a ?room=<id> query parameter to its building, floor, and room_id."""
    if not room_id:
        return None
    target = str(room_id).strip()
    rm = next((r for r in schedule.rooms if r.room_id.lower() == target.lower()), None)
    if rm is None:
        return None
    return {"room_id": rm.room_id, "building": rm.building, "floor": int(rm.floor)}


def _matching_special_events(
    sec_id: str,
    target_date: date,
    start_min: int,
    end_min: int,
    special_events: list[SpecialDateEvent] | None,
) -> tuple[SpecialDateEvent | None, SpecialDateEvent | None]:
    cancel_ev: SpecialDateEvent | None = None
    exam_ev: SpecialDateEvent | None = None
    if not special_events:
        return None, None
    for ev in special_events:
        if ev.event_date != target_date:
            continue
        if ev.section_ids and sec_id not in ev.section_ids:
            continue
        overlaps = (
            ev.start_hour is None
            or ev.end_hour is None
            or _minutes_overlap(start_min, end_min, ev.start_hour * 60, ev.end_hour * 60)
        )
        if not overlaps:
            continue
        if ev.event_type in ("holiday", "suspended") and cancel_ev is None:
            cancel_ev = ev
        elif ev.event_type == "examination" and exam_ev is None:
            exam_ev = ev
    return cancel_ev, exam_ev


def resolve_room_day_timeline(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    room_id: str,
    target_date: date,
    *,
    special_events: list[SpecialDateEvent] | None = None,
) -> list[dict[str, Any]]:
    """Combine regular semester classes with daily schedule changes (exams, holidays, bookings) for one room and date."""
    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    course_by_id = {c.course_id: c for c in schedule.courses}
    day_name = DAY_NAME_BY_WEEKDAY[target_date.weekday()]
    iso_d = target_date.isoformat()
    items: list[dict[str, Any]] = []

    if day_name in DAYS:
        for sec in schedule.sections:
            if sec.room_id != room_id or sec.day != day_name:
                continue
            s_min, e_min = sec.start_hour * 60, sec.end_hour * 60
            cancel_ev, exam_ev = _matching_special_events(sec.section_id, target_date, s_min, e_min, special_events)
            if cancel_ev is not None:
                continue
            inst = inst_by_id.get(sec.instructor_id) if sec.instructor_id else None
            teacher_name = inst.name if (inst and inst.is_active) else "Unassigned"
            c_obj = course_by_id.get(sec.course_id)
            title = f"{sec.course_id} — {c_obj.name}" if c_obj else sec.course_id
            if exam_ev is not None:
                title = f"[Exam] {title}"
            items.append({
                "entry_id": f"sec:{sec.section_id}",
                "room_id": room_id,
                "event_date": iso_d,
                "start_min": s_min,
                "end_min": e_min,
                "course_code": sec.course_id,
                "title": title,
                "instructor_name": teacher_name,
                "section_id": sec.section_id,
                "enrolled_count": len(sec.student_ids),
                "kind": "exam" if exam_ev is not None else "regular_class",
                "is_override": exam_ev is not None,
            })

    for ev in store.daily_events:
        if ev.room_id == room_id and ev.event_date == iso_d:
            items.append({
                "entry_id": f"ovr:{ev.override_id}",
                "room_id": room_id,
                "event_date": iso_d,
                "start_min": ev.start_min,
                "end_min": ev.end_min,
                "course_code": ev.course_code or ev.title,
                "title": ev.title,
                "instructor_name": ev.instructor_name or "Campus Event",
                "section_id": None,
                "enrolled_count": 0,
                "kind": ev.kind,
                "is_override": True,
            })

    items.sort(key=lambda x: (x["start_min"], x["end_min"], x["entry_id"]))
    return items


def evaluate_room_live_status(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    room_id: str,
    target_date: date,
    target_min: int,
    *,
    special_events: list[SpecialDateEvent] | None = None,
) -> dict[str, Any]:
    """Evaluate a classroom's live 4-color status (Green/Red/Amber/Gray) at (target_date, target_min)."""
    room = next((r for r in schedule.rooms if r.room_id == room_id), None)
    if room is None:
        raise ValueError(f"Unknown room_id: {room_id!r}.")
    equipment = list(store.room_equipment.get(room_id, _default_equipment_for_room(room)))
    base = {
        "room_id": room.room_id,
        "building": room.building,
        "floor": int(room.floor),
        "capacity": int(room.capacity),
        "is_lab": bool(room.is_lab),
        "equipment": equipment,
    }

    # 1. Gray: Locked / Maintenance / Restricted
    lock = next((lk for lk in store.room_locks if lk.room_id == room_id and lk.matches(target_date, target_min)), None)
    if lock is not None:
        reason_lbl = {"locked": "Locked", "maintenance": "Maintenance", "restricted": "Restricted"}[lock.reason]
        detail = f"{reason_lbl}: {lock.note}" if lock.note else f"Room is {reason_lbl.lower()}"
        return {
            **base,
            "status": "locked",
            "label": CAMPUS_LIVE_STYLES["locked"]["label"],
            "color": CAMPUS_LIVE_STYLES["locked"]["color"],
            "fill": CAMPUS_LIVE_STYLES["locked"]["fill"],
            "sublabel": reason_lbl,
            "headline": detail,
            "course_code": None,
            "instructor_name": None,
            "end_time": None,
            "next_class_time": None,
            "minutes_remaining": None,
            "lock_reason": lock.reason,
        }

    timeline = resolve_room_day_timeline(schedule, store, room_id, target_date, special_events=special_events)
    active = [it for it in timeline if it["start_min"] <= target_min < it["end_min"]]
    if active:
        cur = active[0]
        remaining = int(cur["end_min"]) - int(target_min)
        end_lbl = format_minutes_12h(cur["end_min"])
        is_ending = 0 < remaining < 15
        st_key = "ending_soon" if is_ending else "in_class"
        sub = f"{cur['course_code']} · {remaining}m left" if is_ending else f"{cur['course_code']} · Ends {end_lbl}"
        headline = (
            f"{cur['course_code']} ({cur['instructor_name']}) — ends at {end_lbl} ({remaining} min left)"
            if is_ending
            else f"{cur['course_code']} ({cur['instructor_name']}) — ends at {end_lbl}"
        )
        return {
            **base,
            "status": st_key,
            "label": CAMPUS_LIVE_STYLES[st_key]["label"],
            "color": CAMPUS_LIVE_STYLES[st_key]["color"],
            "fill": CAMPUS_LIVE_STYLES[st_key]["fill"],
            "sublabel": sub,
            "headline": headline,
            "course_code": cur["course_code"],
            "instructor_name": cur["instructor_name"],
            "end_time": end_lbl,
            "next_class_time": None,
            "minutes_remaining": remaining,
            "lock_reason": None,
        }

    # 3. Green: Empty — show start time of next class
    nxt = next((it for it in timeline if it["start_min"] > target_min), None)
    next_lbl = format_minutes_12h(nxt["start_min"]) if nxt is not None else None
    sub = f"Next {next_lbl}" if next_lbl else "Empty all day"
    headline = f"Empty — next class starts at {next_lbl} ({nxt['course_code']})" if (nxt and next_lbl) else "Empty — no more classes today"
    return {
        **base,
        "status": "empty",
        "label": CAMPUS_LIVE_STYLES["empty"]["label"],
        "color": CAMPUS_LIVE_STYLES["empty"]["color"],
        "fill": CAMPUS_LIVE_STYLES["empty"]["fill"],
        "sublabel": sub,
        "headline": headline,
        "course_code": None,
        "instructor_name": None,
        "end_time": None,
        "next_class_time": next_lbl,
        "minutes_remaining": None,
        "lock_reason": None,
    }


def build_campus_svg_overlays(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    floor_layout: FloorLayout,
    target_date: date,
    target_min: int,
    *,
    special_events: list[SpecialDateEvent] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build per-room 4-color live SVG status overlays for floorplan_canvas in read-only live mode."""
    room_ids = {r.room_id for r in schedule.rooms}
    overlays: dict[str, dict[str, Any]] = {}
    for item in floor_layout.rooms:
        rid = item.linked_room_id or item.name
        if rid not in room_ids:
            continue
        info = evaluate_room_live_status(schedule, store, rid, target_date, target_min, special_events=special_events)
        payload = {
            "status": info["status"],
            "label": info["label"],
            "color": info["color"],
            "fill": info["fill"],
            "sublabel": info["sublabel"],
            "headline": info["headline"],
            "capacity": info["capacity"],
        }
        overlays[item.item_id] = payload
        if item.linked_room_id:
            overlays[item.linked_room_id] = payload
    return overlays


def filter_empty_classrooms(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    *,
    target_date: date,
    start_min: int,
    end_min: int,
    min_capacity: int = 1,
    required_equipment: list[str] | None = None,
    building: str | None = None,
    floor: int | None = None,
    special_events: list[SpecialDateEvent] | None = None,
) -> pd.DataFrame:
    """Find empty, unlocked classrooms matching capacity, equipment, and time window."""
    s_min, e_min = _validate_window(start_min, end_min)
    req_eq = set(required_equipment or [])
    cols = ["room_id", "building", "floor", "capacity", "room_type", "equipment", "next_class"]
    rows: list[dict[str, Any]] = []
    for rm in sorted(schedule.rooms, key=lambda r: (r.building, int(r.floor), r.room_id)):
        if building and rm.building != building:
            continue
        if floor is not None and int(rm.floor) != int(floor):
            continue
        if int(rm.capacity) < int(min_capacity):
            continue
        eq = list(store.room_equipment.get(rm.room_id, _default_equipment_for_room(rm)))
        if req_eq and not req_eq.issubset(set(eq)):
            continue
        if any(lk.room_id == rm.room_id and lk.overlaps_window(target_date, s_min, e_min) for lk in store.room_locks):
            continue
        timeline = resolve_room_day_timeline(schedule, store, rm.room_id, target_date, special_events=special_events)
        if any(_minutes_overlap(s_min, e_min, it["start_min"], it["end_min"]) for it in timeline):
            continue
        nxt = next((it for it in timeline if it["start_min"] >= e_min), None)
        rows.append({
            "room_id": rm.room_id,
            "building": rm.building,
            "floor": int(rm.floor),
            "capacity": int(rm.capacity),
            "room_type": "Lab" if rm.is_lab else "Classroom",
            "equipment": ", ".join(eq),
            "next_class": format_minutes_12h(nxt["start_min"]) if nxt else "None today",
        })
    return pd.DataFrame(rows, columns=cols)


def set_room_equipment(store: CampusOpsStore, room_id: str, equipment: list[str]) -> CampusOpsStore:
    out = copy.deepcopy(store)
    out.room_equipment[room_id] = list(dict.fromkeys(str(e).strip() for e in equipment if str(e).strip()))
    return out


def set_room_lock(
    store: CampusOpsStore,
    room_id: str,
    *,
    reason: str = "locked",
    note: str = "",
    event_date: date | str | None = None,
    start_min: int | None = None,
    end_min: int | None = None,
) -> tuple[CampusOpsStore, RoomLockOverride]:
    out = copy.deepcopy(store)
    existing = {lk.lock_id for lk in out.room_locks}
    idx = len(existing) + 1
    while f"LOCK-{idx:04d}" in existing:
        idx += 1
    lk = RoomLockOverride(
        lock_id=f"LOCK-{idx:04d}",
        room_id=room_id,
        reason=reason,
        note=note,
        event_date=None if event_date is None else _coerce_iso_date(event_date),
        start_min=start_min,
        end_min=end_min,
    )
    out.room_locks.append(lk)
    return out, lk


def clear_room_locks(store: CampusOpsStore, room_id: str) -> CampusOpsStore:
    out = copy.deepcopy(store)
    out.room_locks = [lk for lk in out.room_locks if lk.room_id != room_id]
    return out


def add_daily_room_event(
    store: CampusOpsStore,
    *,
    room_id: str,
    event_date: date | str,
    start_min: int,
    end_min: int,
    title: str,
    course_code: str = "",
    instructor_name: str = "",
    kind: str = "event",
    source: str = "manual",
) -> tuple[CampusOpsStore, DailyRoomEvent]:
    out = copy.deepcopy(store)
    existing = {ev.override_id for ev in out.daily_events}
    idx = len(existing) + 1
    while f"ROV-{idx:04d}" in existing:
        idx += 1
    ev = DailyRoomEvent(
        override_id=f"ROV-{idx:04d}",
        room_id=room_id,
        event_date=_coerce_iso_date(event_date),
        start_min=start_min,
        end_min=end_min,
        title=title,
        course_code=course_code,
        instructor_name=instructor_name,
        kind=kind,
        source=source,
    )
    out.daily_events.append(ev)
    return out, ev


def remove_daily_room_event(store: CampusOpsStore, override_id: str) -> CampusOpsStore:
    out = copy.deepcopy(store)
    out.daily_events = [ev for ev in out.daily_events if ev.override_id != override_id]
    return out


def _room_window_conflict(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    room_id: str,
    target_date: date,
    start_min: int,
    end_min: int,
    special_events: list[SpecialDateEvent] | None = None,
) -> str | None:
    if not any(r.room_id == room_id for r in schedule.rooms):
        return f"Unknown room {room_id!r}."
    lock = next((lk for lk in store.room_locks if lk.room_id == room_id and lk.overlaps_window(target_date, start_min, end_min)), None)
    if lock is not None:
        return f"Room {room_id} is {lock.reason} during this time."
    timeline = resolve_room_day_timeline(schedule, store, room_id, target_date, special_events=special_events)
    overlap = next((it for it in timeline if _minutes_overlap(start_min, end_min, it["start_min"], it["end_min"])), None)
    if overlap is not None:
        return (
            f"Conflicts with {overlap['title']} "
            f"({format_minutes_12h(overlap['start_min'])} - {format_minutes_12h(overlap['end_min'])})."
        )
    return None


def submit_classroom_request(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    *,
    room_id: str,
    requester_name: str,
    requester_role: str,
    event_date: date | str,
    start_min: int,
    end_min: int,
    purpose_kind: str,
    title: str,
    special_events: list[SpecialDateEvent] | None = None,
) -> tuple[CampusOpsStore, ClassroomRequest]:
    """Submit a Pending classroom booking request after verifying room availability."""
    target_d = date.fromisoformat(_coerce_iso_date(event_date))
    s_min, e_min = _validate_window(start_min, end_min)
    conflict = _room_window_conflict(schedule, store, room_id, target_d, s_min, e_min, special_events)
    if conflict:
        raise ValueError(conflict)
    out = copy.deepcopy(store)
    existing = {r.request_id for r in out.classroom_requests}
    idx = len(existing) + 1
    while f"CREQ-{idx:04d}" in existing:
        idx += 1
    req = ClassroomRequest(
        request_id=f"CREQ-{idx:04d}",
        room_id=room_id,
        requester_name=requester_name,
        requester_role=requester_role,
        event_date=target_d.isoformat(),
        start_min=s_min,
        end_min=e_min,
        purpose_kind=purpose_kind,
        title=title,
        status="pending",
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    out.classroom_requests.append(req)
    return out, req


def decide_classroom_request(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    request_id: str,
    *,
    approve: bool,
    decision_note: str = "",
    special_events: list[SpecialDateEvent] | None = None,
) -> tuple[CampusOpsStore, ClassroomRequest]:
    """Admin approves or declines a classroom request; approval creates a dated DailyRoomEvent without touching the regular schedule."""
    out = copy.deepcopy(store)
    req = next((r for r in out.classroom_requests if r.request_id == request_id), None)
    if req is None:
        raise ValueError(f"Unknown classroom request: {request_id!r}.")
    if req.status != "pending":
        raise ValueError(f"Classroom request {request_id} is already {req.status}.")
    if approve:
        target_d = date.fromisoformat(req.event_date)
        conflict = _room_window_conflict(schedule, out, req.room_id, target_d, req.start_min, req.end_min, special_events)
        if conflict:
            raise ValueError(f"Cannot approve request: {conflict}")
        req.status = "approved"
        req.decision_note = decision_note.strip()
        out, _ = add_daily_room_event(
            out,
            room_id=req.room_id,
            event_date=req.event_date,
            start_min=req.start_min,
            end_min=req.end_min,
            title=req.title,
            course_code=req.title if req.purpose_kind == "class" else "Event",
            instructor_name=req.requester_name,
            kind="request_booking",
            source="classroom_request",
        )
    else:
        req.status = "declined"
        req.decision_note = decision_note.strip()
    return out, req


def build_room_schedule_grid_html(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    room_id: str,
    *,
    view_mode: str = "Daily",
    selected_date: date,
    target_min: int | None = None,
    dark_mode: bool = False,
    light_tint: str = "Pure White",
    special_events: list[SpecialDateEvent] | None = None,
) -> str:
    """Build a pastel Daily or Weekly classroom schedule grid honoring daily overrides and locks."""
    if view_mode == "Weekly":
        w_start, _ = get_view_date_range("Weekly", selected_date)
        dates = [w_start + timedelta(days=i) for i in range(5)]
    else:
        dates = [selected_date]

    row_h = 48
    hours = list(range(HOURS[0], HOURS[-1] + 2))
    total_h = (len(hours) - 1) * row_h
    frame_bg, card_bg, hdr_bg, line_col, hdr_txt, time_txt, sub_txt, today_bg, shadow = _grid_theme_tokens(dark_mode, light_tint)
    grid_tpl = f"66px repeat({len(dates)}, minmax(0, 1fr))"

    hdrs = ["<div class='sg-corner'></div>"] + [
        f"<div class='sg-day-hdr'><div>{DAY_NAME_BY_WEEKDAY[d.weekday()].upper()}</div>"
        f"<div class='sg-day-sub'>{d.strftime('%b %d')}</div></div>"
        for d in dates
    ]
    time_html = "".join(
        f"<div class='sg-time-slot' style='height:{row_h}px;'>{format_minutes_12h(h * 60).replace(':00 ', ' ')}</div>"
        for h in hours[:-1]
    ) + f"<div class='sg-time-end'>{format_minutes_12h(hours[-1] * 60).replace(':00 ', ' ')}</div>"

    cols_html: list[str] = []
    for d in dates:
        hour_lines = "".join(f"<div class='sg-hour-cell' style='height:{row_h}px;'></div>" for _ in range(len(hours) - 1))
        timeline = resolve_room_day_timeline(schedule, store, room_id, d, special_events=special_events)
        cards: list[str] = []
        for it in timeline:
            is_ovr = bool(it["is_override"])
            if is_ovr:
                fill, border, t_col = ("#2B2340", "#7C5CBF", "#EDE9FE") if dark_mode else ("#E3DCEB", "#B9ABC8", "#2D234A")
            else:
                fill, border, t_col = ("#18304D", "#3B679E", "#F8FAFC") if dark_mode else ("#D6E2EE", "#A3BCD4", "#102A4C")
            top_px = max(0.0, ((it["start_min"] - _MIN_MINUTE) / 60.0) * row_h) + 2
            h_px = max(24.0, ((it["end_min"] - it["start_min"]) / 60.0) * row_h - 4)
            rng = f"{format_minutes_12h(it['start_min'])} - {format_minutes_12h(it['end_min'])}"
            dashed = "border-style:dashed;" if is_ovr else ""
            cards.append(
                f"<div class='sg-card' title='{_html.escape(it['title'], quote=True)}' style='top:{top_px:.1f}px;height:{h_px:.1f}px;"
                f"left:4px;width:calc(100% - 8px);background:{fill};border:1px solid {border};{dashed}'>"
                f"<div class='sg-card-title' style='color:{t_col};'>{_html.escape(it['course_code'])}</div>"
                f"<div class='sg-card-sub' style='color:{t_col};opacity:0.86;'>{_html.escape(rng + ' · ' + it['instructor_name'])}</div></div>"
            )
        marker_html = ""
        if target_min is not None and d == selected_date:
            clamped = max(_MIN_MINUTE, min(_MAX_MINUTE, int(target_min)))
            m_top = ((clamped - _MIN_MINUTE) / 60.0) * row_h
            marker_html = (
                f"<div class='sg-now-line' style='top:{m_top:.1f}px;'>"
                f"<span class='sg-now-tag'>{format_minutes_12h(clamped)}</span></div>"
            )
        col_bg = f"background:{today_bg};" if d == selected_date else ""
        cols_html.append(f"<div class='sg-day-col' style='height:{total_h}px;{col_bg}'>{hour_lines}{''.join(cards)}{marker_html}</div>")

    reg_fill, reg_bd = ("#18304D", "#3B679E") if dark_mode else ("#D6E2EE", "#A3BCD4")
    ovr_fill, ovr_bd = ("#2B2340", "#7C5CBF") if dark_mode else ("#E3DCEB", "#B9ABC8")
    return f"""<style>
.sg-frame {{ background:{frame_bg}; padding:9px; border-radius:16px; box-shadow:{shadow}; margin:6px 0 12px; }}
.sg-shell {{ background:{card_bg}; border-radius:11px; overflow:hidden; border:1px solid {line_col}; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }}
.sg-hdr-row {{ display:grid; grid-template-columns:{grid_tpl}; background:{hdr_bg}; border-bottom:1px solid {line_col}; }}
.sg-corner {{ border-right:1px solid {line_col}; }}
.sg-day-hdr {{ text-align:center; padding:8px 4px; font-size:12px; font-weight:700; color:{hdr_txt}; border-right:1px solid {line_col}; }}
.sg-day-hdr:last-child {{ border-right:none; }}
.sg-day-sub {{ font-size:11px; font-weight:500; color:{sub_txt}; }}
.sg-body {{ display:grid; grid-template-columns:{grid_tpl}; }}
.sg-time-col {{ border-right:1px solid {line_col}; position:relative; background:{card_bg}; }}
.sg-time-slot {{ padding:3px 8px 0 0; text-align:right; font-size:11px; font-weight:600; color:{time_txt}; border-bottom:1px solid {line_col}; box-sizing:border-box; }}
.sg-time-end {{ position:absolute; right:8px; bottom:3px; font-size:10.5px; font-weight:600; color:{time_txt}; }}
.sg-day-col {{ position:relative; border-right:1px solid {line_col}; box-sizing:border-box; }}
.sg-day-col:last-child {{ border-right:none; }}
.sg-hour-cell {{ border-bottom:1px solid {line_col}; box-sizing:border-box; }}
.sg-card {{ position:absolute; border-radius:8px; padding:4px 7px; box-sizing:border-box; overflow:hidden; }}
.sg-card-title {{ font-size:12px; font-weight:700; line-height:1.2; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sg-card-sub {{ font-size:10.5px; font-weight:500; line-height:1.22; margin-top:1px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sg-now-line {{ position:absolute; left:0; right:0; border-top:2px dashed #B91C1C; z-index:15; pointer-events:none; }}
.sg-now-tag {{ position:absolute; right:4px; top:-15px; background:#B91C1C; color:#FFFFFF; font-size:9.5px; font-weight:700; padding:1px 6px; border-radius:999px; }}
.sg-legend {{ display:flex; flex-wrap:wrap; justify-content:center; gap:10px 18px; padding:8px 12px; background:{hdr_bg}; border-top:1px solid {line_col}; font-size:11.5px; font-weight:600; color:{time_txt}; }}
.sg-leg-item {{ display:inline-flex; align-items:center; gap:6px; }}
.sg-leg-swatch {{ width:13px; height:13px; border-radius:4px; border:1px solid; display:inline-block; }}
</style>
<div class='sg-frame'><div class='sg-shell'>
<div class='sg-hdr-row'>{''.join(hdrs)}</div>
<div class='sg-body'><div class='sg-time-col' style='height:{total_h}px;'>{time_html}</div>{''.join(cols_html)}</div>
<div class='sg-legend'>
<span class='sg-leg-item'><span class='sg-leg-swatch' style='background:{reg_fill};border-color:{reg_bd};'></span>Regular Semester Class</span>
<span class='sg-leg-item'><span class='sg-leg-swatch' style='background:{ovr_fill};border-color:{ovr_bd};border-style:dashed;'></span>Daily Override / Event / Exam</span>
</div></div></div>"""

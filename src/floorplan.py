from __future__ import annotations

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.checker import DetectedError, check_schedule
from src.models import DAYS, HOURS, Room, Section, SemesterSchedule

ROOM_CONFLICT_CATEGORIES: frozenset[str] = frozenset({"room_time_overlap", "room_under_capacity", "lab_in_non_lab_room"})
UNSTAFFED_CATEGORY: str = "inactive_instructor"
STATUS_PRIORITY: tuple[str, ...] = ("conflict", "unstaffed", "occupied", "available")
ROOM_STATUS_STYLES: dict[str, dict[str, str]] = {
    "available": {"color": "#2E7D32", "fill": "#E8F5E9", "label": "Available", "symbol": "circle", "lab_symbol": "diamond"},
    "occupied": {"color": "#1565C0", "fill": "#E3F2FD", "label": "Occupied", "symbol": "square", "lab_symbol": "hexagon"},
    "unstaffed": {"color": "#EF6C00", "fill": "#FFF3E0", "label": "Unstaffed", "symbol": "triangle-up", "lab_symbol": "pentagon"},
    "conflict": {"color": "#C62828", "fill": "#FFEBEE", "label": "Conflict", "symbol": "x", "lab_symbol": "cross"},
}
SNAPSHOT_COLUMNS: list[str] = [
    "room_id", "building", "floor", "x", "y", "capacity", "is_lab", "room_type", "status", "symbol",
    "section_ids", "course_ids", "instructor_ids", "instructor_names", "enrolled_count",
    "utilization_pct", "conflict_categories", "has_conflict", "has_unstaffed", "details",
]
DAILY_SCHEDULE_COLUMNS: list[str] = [
    "section_id", "course_id", "course_name", "start_hour", "end_hour", "instructor_id",
    "instructor_name", "instructor_active", "enrolled_count", "capacity", "is_pinned", "issues",
]
AVAILABLE_ROOM_COLUMNS: list[str] = ["room_id", "building", "floor", "x", "y", "capacity", "is_lab", "room_type"]
BEFORE_AFTER_COLUMNS: list[str] = [
    "section_id", "course_id", "before_room", "before_building", "before_floor", "before_slot",
    "after_room", "after_building", "after_floor", "after_slot", "room_changed", "slot_changed",
]
_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1


def _v_day(day: str) -> str:
    if day not in DAYS:
        raise ValueError(f"Invalid day {day!r}; expected one of {DAYS}.")
    return day

def _v_int(value: int | None, name: str, *, allowed: tuple[int, ...] | list[int] | None = None, allow_none: bool = False) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be an integer, not a boolean.")
    resolved = int(value)
    if allowed is not None and resolved not in allowed:
        raise ValueError(f"Invalid {name} {value!r}; expected one of {allowed}.")
    return resolved

def _v_window(start_hour: int, end_hour: int) -> tuple[int, int]:
    start, end = _v_int(start_hour, "start_hour"), _v_int(end_hour, "end_hour")
    assert start is not None and end is not None
    if not (_MIN_START_HOUR <= start < end <= _MAX_END_HOUR):
        raise ValueError(f"Invalid time window ({start}, {end}); expected {_MIN_START_HOUR} <= start_hour < end_hour <= {_MAX_END_HOUR}.")
    return start, end

def _room_base(room: Room) -> dict[str, Any]:
    return {
        "room_id": room.room_id, "building": room.building, "floor": int(room.floor),
        "x": float(room.x), "y": float(room.y), "capacity": int(room.capacity), "is_lab": bool(room.is_lab),
    }

def _filter_rooms(rooms: list[Room], *, building: str | None = None, floor: int | None = None) -> list[Room]:
    rf = _v_int(floor, "floor", allow_none=True)
    return sorted(
        (r for r in rooms if (building is None or r.building == building) and (rf is None or int(r.floor) == rf)),
        key=lambda r: (r.building, int(r.floor), r.room_id),
    )

def _resolve_instructor(instructor_id: str, inst_by_id: dict[str, Any]) -> tuple[str, bool]:
    if not instructor_id:
        return "Unassigned", False
    inst = inst_by_id.get(instructor_id)
    return (instructor_id, False) if inst is None else (inst.name, bool(inst.is_active))

def _index_errors(schedule: SemesterSchedule) -> tuple[list[DetectedError], list[DetectedError]]:
    errors = check_schedule(schedule)
    return [e for e in errors if e.category in ROOM_CONFLICT_CATEGORIES], [e for e in errors if e.category == UNSTAFFED_CATEGORY]

def _match_errors(errors: list[DetectedError], sec_ids: set[str], *, require_all: bool = True) -> list[DetectedError]:
    if not sec_ids:
        return []
    pred = all if require_all else any
    return [e for e in errors if e.section_ids and pred(sid in sec_ids for sid in e.section_ids)]


def list_buildings_and_floors(schedule: SemesterSchedule) -> dict[str, list[int]]:
    """Return sorted building names mapped to sorted unique floor numbers."""
    floors_by_bldg: dict[str, set[int]] = {}
    for room in schedule.rooms:
        floors_by_bldg.setdefault(room.building, set()).add(int(room.floor))
    return {b: sorted(floors_by_bldg[b]) for b in sorted(floors_by_bldg)}


def get_floor_plan_snapshot(
    schedule: SemesterSchedule, *, building: str | None = None, floor: int | None = None,
    day: str = "Mon", hour: int = 8,
) -> pd.DataFrame:
    """Return per-room status, occupancy, conflicts, and symbols at (day, hour)."""
    valid_day, valid_hour = _v_day(day), _v_int(hour, "hour", allowed=HOURS)
    assert valid_hour is not None
    rooms = _filter_rooms(schedule.rooms, building=building, floor=floor)
    if not rooms:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)

    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    active_by_room: dict[str, list[Section]] = {r.room_id: [] for r in rooms}
    for sec in schedule.sections:
        if sec.room_id in active_by_room and sec.day == valid_day and sec.start_hour <= valid_hour < sec.end_hour:
            active_by_room[sec.room_id].append(sec)
    for secs in active_by_room.values():
        secs.sort(key=lambda s: s.section_id)

    conflict_errors, unstaffed_errors = _index_errors(schedule)
    rows: list[dict[str, Any]] = []
    for room in rooms:
        active_secs = active_by_room[room.room_id]
        active_ids = {s.section_id for s in active_secs}
        room_conflicts = _match_errors(conflict_errors, active_ids, require_all=True)
        room_unstaffed = _match_errors(unstaffed_errors, active_ids, require_all=True)
        conflict_cats = sorted({e.category for e in room_conflicts})
        has_conflict, has_unstaffed = bool(conflict_cats), bool(room_unstaffed)
        status = "conflict" if has_conflict else "unstaffed" if has_unstaffed else "occupied" if active_secs else "available"
        enrolled = sum(len(s.student_ids) for s in active_secs)
        util_pct = round(100.0 * enrolled / room.capacity, 1) if room.capacity > 0 else 0.0
        if active_secs:
            summaries = "; ".join(f"{s.course_id} ({s.section_id}, {len(s.student_ids)}/{room.capacity})" for s in active_secs)
            details = " | ".join([summaries, *(e.details for e in room_conflicts), *(e.details for e in room_unstaffed)])
        else:
            details = "Available"
        rows.append({
            **_room_base(room), "room_type": "Lab" if room.is_lab else "Lecture", "status": status,
            "symbol": ROOM_STATUS_STYLES[status]["lab_symbol" if room.is_lab else "symbol"],
            "section_ids": [s.section_id for s in active_secs], "course_ids": [s.course_id for s in active_secs],
            "instructor_ids": [s.instructor_id for s in active_secs],
            "instructor_names": [_resolve_instructor(s.instructor_id, inst_by_id)[0] for s in active_secs],
            "enrolled_count": int(enrolled), "utilization_pct": float(util_pct),
            "conflict_categories": conflict_cats, "has_conflict": has_conflict,
            "has_unstaffed": has_unstaffed, "details": details,
        })
    return pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS)


def _format_hover_text(row: pd.Series) -> str:
    import html as _html

    esc = lambda v: _html.escape(str(v))
    fmt = lambda vals: _html.escape(", ".join(str(x) for x in vals)) if vals else "None"
    return (
        f"<b>{esc(row['room_id'])}</b> ({esc(row['building'])} Floor {esc(row['floor'])})<br>"
        f"Type: {esc(row['room_type'])} | Status: {esc(ROOM_STATUS_STYLES[row['status']]['label'])}<br>"
        f"Coordinates: ({row['x']:.1f}, {row['y']:.1f})<br>"
        f"Occupancy: {row['enrolled_count']}/{row['capacity']} ({row['utilization_pct']:.1f}%)<br>"
        f"Courses: {fmt(row['course_ids'])}<br>Sections: {fmt(row['section_ids'])}<br>"
        f"Instructors: {fmt(row['instructor_names'])}<br>Conflicts: {fmt(row['conflict_categories'])}<br>"
        f"Details: {esc(row['details'])}"
    )


def build_floor_plan_figure(
    schedule: SemesterSchedule, *, building: str, floor: int, day: str, hour: int,
    selected_room_id: str | None = None,
) -> go.Figure:
    """Build an interactive 2D Plotly floor plan for a single (building, floor, day, hour)."""
    valid_day = _v_day(day)
    valid_hour = _v_int(hour, "hour", allowed=HOURS)
    valid_floor = _v_int(floor, "floor")
    assert valid_hour is not None and valid_floor is not None
    snapshot = get_floor_plan_snapshot(schedule, building=building, floor=valid_floor, day=valid_day, hour=valid_hour)
    fig = go.Figure()
    title = f"{building} - Floor {valid_floor} ({valid_day} {valid_hour:02d}:00-{valid_hour + 1:02d}:00)"
    if snapshot.empty:
        fig.add_annotation(
            text=f"No rooms found for {building} Floor {valid_floor}.", x=0.5, y=0.5,
            xref="paper", yref="paper", showarrow=False, font=dict(size=14, color="#555555"),
        )
        fig.update_layout(title=title, xaxis=dict(visible=False), yaxis=dict(visible=False), template="plotly_white", height=460)
        return fig

    coords = list(zip(snapshot["x"].tolist(), snapshot["y"].tolist()))
    dists = [d for i, (x1, y1) in enumerate(coords) for x2, y2 in coords[i + 1 :] if (d := math.hypot(x1 - x2, y1 - y2)) > 0.0]
    half = max(1.0, min(5.0, min(dists) * 0.34)) if dists else 4.5
    shapes = [
        dict(
            type="rect", x0=float(r["x"]) - half, y0=float(r["y"]) - half, x1=float(r["x"]) + half, y1=float(r["y"]) + half,
            fillcolor=ROOM_STATUS_STYLES[r["status"]]["fill"], layer="below",
            line=dict(
                color="#111111" if selected_room_id == r["room_id"] else ROOM_STATUS_STYLES[r["status"]]["color"],
                width=3.5 if selected_room_id == r["room_id"] else 2.0,
            ),
        )
        for _, r in snapshot.iterrows()
    ]
    for status in STATUS_PRIORITY:
        style = ROOM_STATUS_STYLES[status]
        for is_lab in (False, True):
            sub = snapshot[(snapshot["status"] == status) & (snapshot["is_lab"] == is_lab)]
            if sub.empty:
                continue
            labels = [
                f"{r['room_id']}<br>{'/'.join(r['course_ids'])} ({r['enrolled_count']}/{r['capacity']})"
                if r["course_ids"] else f"{r['room_id']}<br>0/{r['capacity']}"
                for _, r in sub.iterrows()
            ]
            fig.add_trace(go.Scatter(
                x=sub["x"].tolist(), y=sub["y"].tolist(), mode="markers+text",
                name=f"{style['label']} ({'Lab' if is_lab else 'Lecture'})",
                text=labels, textposition="bottom center", textfont=dict(size=11, color="#1F2937"),
                customdata=sub["room_id"].tolist(), hovertext=[_format_hover_text(r) for _, r in sub.iterrows()], hoverinfo="text",
                marker=dict(symbol=style["lab_symbol" if is_lab else "symbol"], size=18, color=style["color"], line=dict(color="#FFFFFF", width=1.5)),
            ))
    if selected_room_id is not None and not (sel_rows := snapshot[snapshot["room_id"] == selected_room_id]).empty:
        sel = sel_rows.iloc[0]
        fig.add_trace(go.Scatter(
            x=[float(sel["x"])], y=[float(sel["y"])], mode="markers", name=f"Selected: {selected_room_id}",
            customdata=[str(sel["room_id"])], hovertext=[_format_hover_text(sel)], hoverinfo="text",
            marker=dict(symbol="square-open", size=30, color="#111111", line=dict(color="#111111", width=3)),
        ))

    pad_x, pad_y = max(half * 2.2, 8.0), max(half * 2.6, 10.0)
    axis = dict(showgrid=True, gridcolor="#E5E7EB", zeroline=False)
    fig.update_layout(
        title=title, shapes=shapes,
        xaxis=dict(title="Campus X Coordinate", range=[float(snapshot["x"].min()) - pad_x, float(snapshot["x"].max()) + pad_x], **axis),
        yaxis=dict(title="Campus Y Coordinate", range=[float(snapshot["y"].min()) - pad_y, float(snapshot["y"].max()) + pad_y], scaleanchor="x", scaleratio=1, **axis),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=50, r=30, t=80, b=50), template="plotly_white", clickmode="event+select", height=520,
    )
    return fig


def inspect_room_daily_schedule(schedule: SemesterSchedule, room_id: str, day: str) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return a room summary dict and sorted daily sections DataFrame for (room_id, day)."""
    valid_day = _v_day(day)
    room = next((r for r in schedule.rooms if r.room_id == room_id), None)
    if room is None:
        raise ValueError(f"Unknown room_id: {room_id!r}.")
    course_by_id = {c.course_id: c for c in schedule.courses}
    inst_by_id = {i.instructor_id: i for i in schedule.instructors}
    day_secs = sorted(
        (s for s in schedule.sections if s.room_id == room_id and s.day == valid_day),
        key=lambda s: (s.start_hour, s.end_hour, s.section_id),
    )
    day_sec_ids = {s.section_id for s in day_secs}
    conflict_errors, unstaffed_errors = _index_errors(schedule)
    day_conflicts = _match_errors(conflict_errors, day_sec_ids, require_all=False)
    day_unstaffed = _match_errors(unstaffed_errors, day_sec_ids, require_all=False)
    issues_by_sec: dict[str, set[str]] = {sid: set() for sid in day_sec_ids}
    for err in day_conflicts + day_unstaffed:
        for sid in err.section_ids:
            if sid in issues_by_sec:
                issues_by_sec[sid].add(err.category)

    rows = []
    for sec in day_secs:
        course = course_by_id.get(sec.course_id)
        inst_name, inst_active = _resolve_instructor(sec.instructor_id, inst_by_id)
        rows.append({
            "section_id": sec.section_id, "course_id": sec.course_id,
            "course_name": course.name if course is not None else sec.course_id,
            "start_hour": int(sec.start_hour), "end_hour": int(sec.end_hour),
            "instructor_id": sec.instructor_id, "instructor_name": inst_name, "instructor_active": inst_active,
            "enrolled_count": int(len(sec.student_ids)), "capacity": int(room.capacity),
            "is_pinned": bool(sec.is_pinned), "issues": sorted(issues_by_sec[sec.section_id]),
        })
    unstaffed_ids = {sid for err in day_unstaffed for sid in err.section_ids if sid in day_sec_ids}
    summary = {**_room_base(room), "total_sections_today": len(day_secs), "conflict_count": len(day_conflicts), "unstaffed_count": len(unstaffed_ids)}
    return summary, pd.DataFrame(rows, columns=DAILY_SCHEDULE_COLUMNS)


def find_available_rooms(
    schedule: SemesterSchedule, *, day: str, start_hour: int, end_hour: int,
    min_capacity: int = 1, requires_lab: bool = False, building: str | None = None, floor: int | None = None,
) -> pd.DataFrame:
    """Find rooms matching capacity, lab, and location filters with zero overlap in [start_hour, end_hour)."""
    valid_day = _v_day(day)
    valid_start, valid_end = _v_window(start_hour, end_hour)
    if isinstance(min_capacity, bool) or int(min_capacity) < 0:
        raise ValueError(f"min_capacity must be a non-negative integer, got {min_capacity!r}.")
    min_cap = int(min_capacity)
    candidates = _filter_rooms(schedule.rooms, building=building, floor=floor)
    busy_ids = {s.room_id for s in schedule.sections if s.day == valid_day and valid_start < s.end_hour and s.start_hour < valid_end}
    available = sorted(
        (r for r in candidates if r.capacity >= min_cap and (not requires_lab or r.is_lab) and r.room_id not in busy_ids),
        key=lambda r: (r.building, int(r.floor), int(r.capacity), r.room_id),
    )
    return pd.DataFrame([{**_room_base(r), "room_type": "Lab" if r.is_lab else "Lecture"} for r in available], columns=AVAILABLE_ROOM_COLUMNS)


def _count_flagged_rooms(
    schedule: SemesterSchedule, *, building: str | None, floor: int | None, day: str | None, hour: int | None,
) -> tuple[int, int]:
    rooms = _filter_rooms(schedule.rooms, building=building, floor=floor)
    if not rooms:
        return 0, 0
    conflict_errors, unstaffed_errors = _index_errors(schedule)
    if not conflict_errors and not unstaffed_errors:
        return 0, 0
    allowed_rooms = {r.room_id for r in rooms}
    days_f, hours_f = ((day,) if day is not None else DAYS), ((hour,) if hour is not None else HOURS)
    by_slot: dict[tuple[str, str, int], set[str]] = {}
    for sec in schedule.sections:
        if sec.room_id in allowed_rooms and sec.day in days_f:
            for h in hours_f:
                if sec.start_hour <= h < sec.end_hour:
                    by_slot.setdefault((sec.room_id, sec.day, h), set()).add(sec.section_id)
    conf_rooms, unst_rooms = set(), set()
    for (rid, _, _), sids in by_slot.items():
        if rid not in conf_rooms and _match_errors(conflict_errors, sids, require_all=True):
            conf_rooms.add(rid)
        if rid not in unst_rooms and _match_errors(unstaffed_errors, sids, require_all=True):
            unst_rooms.add(rid)
    return len(conf_rooms), len(unst_rooms)


def compare_floor_plans_before_after(
    before_schedule: SemesterSchedule, after_schedule: SemesterSchedule, *,
    building: str | None = None, floor: int | None = None, day: str | None = None, hour: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare room assignments, slot changes, and conflict/unstaffed rooms before vs after."""
    valid_day = _v_day(day) if day is not None else None
    valid_hour = _v_int(hour, "hour", allowed=HOURS, allow_none=True)
    valid_floor = _v_int(floor, "floor", allow_none=True)
    b_rooms, a_rooms = {r.room_id: r for r in before_schedule.rooms}, {r.room_id: r for r in after_schedule.rooms}
    b_secs, a_secs = {s.section_id: s for s in before_schedule.sections}, {s.section_id: s for s in after_schedule.sections}

    def _matches(sec: Section | None, room: Room | None) -> bool:
        return (
            sec is not None
            and (building is None or (room is not None and room.building == building))
            and (valid_floor is None or (room is not None and int(room.floor) == valid_floor))
            and (valid_day is None or sec.day == valid_day)
            and (valid_hour is None or sec.start_hour <= valid_hour < sec.end_hour)
        )

    fmt_slot = lambda s: f"{s.day} {int(s.start_hour):02d}:00-{int(s.end_hour):02d}:00"
    rows: list[dict[str, Any]] = []
    for sid in sorted(set(b_secs) | set(a_secs)):
        b_sec, a_sec = b_secs.get(sid), a_secs.get(sid)
        b_room, a_room = (b_rooms.get(b_sec.room_id) if b_sec else None), (a_rooms.get(a_sec.room_id) if a_sec else None)
        if not (_matches(b_sec, b_room) or _matches(a_sec, a_room)):
            continue
        b_rid, a_rid = (b_sec.room_id if b_sec else None), (a_sec.room_id if a_sec else None)
        b_slot, a_slot = (fmt_slot(b_sec) if b_sec else None), (fmt_slot(a_sec) if a_sec else None)
        rows.append({
            "section_id": sid, "course_id": b_sec.course_id if b_sec else (a_sec.course_id if a_sec else ""),
            "before_room": b_rid, "before_building": b_room.building if b_room else None,
            "before_floor": int(b_room.floor) if b_room else None, "before_slot": b_slot,
            "after_room": a_rid, "after_building": a_room.building if a_room else None,
            "after_floor": int(a_room.floor) if a_room else None, "after_slot": a_slot,
            "room_changed": b_rid != a_rid, "slot_changed": b_slot != a_slot,
        })

    changes_df = pd.DataFrame(rows, columns=BEFORE_AFTER_COLUMNS)
    b_conf, b_unst = _count_flagged_rooms(before_schedule, building=building, floor=valid_floor, day=valid_day, hour=valid_hour)
    a_conf, a_unst = _count_flagged_rooms(after_schedule, building=building, floor=valid_floor, day=valid_day, hour=valid_hour)
    summary = {
        "moved_room_count": int(changes_df["room_changed"].sum()) if not changes_df.empty else 0,
        "moved_slot_count": int(changes_df["slot_changed"].sum()) if not changes_df.empty else 0,
        "before_conflict_rooms": b_conf, "after_conflict_rooms": a_conf,
        "before_unstaffed_rooms": b_unst, "after_unstaffed_rooms": a_unst,
    }
    return summary, changes_df

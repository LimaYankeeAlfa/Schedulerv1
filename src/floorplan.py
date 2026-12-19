from __future__ import annotations

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.checker import DetectedError, check_schedule
from src.models import DAYS, HOURS, Room, Section, SemesterSchedule

ROOM_CONFLICT_CATEGORIES: frozenset[str] = frozenset(
    {
        "room_time_overlap",
        "room_under_capacity",
        "lab_in_non_lab_room",
    }
)

UNSTAFFED_CATEGORY: str = "inactive_instructor"

STATUS_PRIORITY: tuple[str, ...] = ("conflict", "unstaffed", "occupied", "available")

ROOM_STATUS_STYLES: dict[str, dict[str, str]] = {
    "available": {
        "color": "#2E7D32",
        "fill": "#E8F5E9",
        "label": "Available",
        "symbol": "circle",
        "lab_symbol": "diamond",
    },
    "occupied": {
        "color": "#1565C0",
        "fill": "#E3F2FD",
        "label": "Occupied",
        "symbol": "square",
        "lab_symbol": "hexagon",
    },
    "unstaffed": {
        "color": "#EF6C00",
        "fill": "#FFF3E0",
        "label": "Unstaffed",
        "symbol": "triangle-up",
        "lab_symbol": "pentagon",
    },
    "conflict": {
        "color": "#C62828",
        "fill": "#FFEBEE",
        "label": "Conflict",
        "symbol": "x",
        "lab_symbol": "cross",
    },
}

SNAPSHOT_COLUMNS: list[str] = [
    "room_id",
    "building",
    "floor",
    "x",
    "y",
    "capacity",
    "is_lab",
    "room_type",
    "status",
    "symbol",
    "section_ids",
    "course_ids",
    "instructor_ids",
    "instructor_names",
    "enrolled_count",
    "utilization_pct",
    "conflict_categories",
    "has_conflict",
    "has_unstaffed",
    "details",
]

DAILY_SCHEDULE_COLUMNS: list[str] = [
    "section_id",
    "course_id",
    "course_name",
    "start_hour",
    "end_hour",
    "instructor_id",
    "instructor_name",
    "instructor_active",
    "enrolled_count",
    "capacity",
    "is_pinned",
    "issues",
]

AVAILABLE_ROOM_COLUMNS: list[str] = [
    "room_id",
    "building",
    "floor",
    "x",
    "y",
    "capacity",
    "is_lab",
    "room_type",
]

BEFORE_AFTER_COLUMNS: list[str] = [
    "section_id",
    "course_id",
    "before_room",
    "before_building",
    "before_floor",
    "before_slot",
    "after_room",
    "after_building",
    "after_floor",
    "after_slot",
    "room_changed",
    "slot_changed",
]

_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1


def _validate_day(day: str) -> str:
    if day not in DAYS:
        raise ValueError(f"Invalid day {day!r}; expected one of {DAYS}.")
    return day


def _validate_hour(hour: int) -> int:
    if isinstance(hour, bool):
        raise ValueError("hour must be an integer, not a boolean.")
    resolved = int(hour)
    if resolved not in HOURS:
        raise ValueError(f"Invalid hour {hour!r}; expected one of {HOURS}.")
    return resolved


def _validate_window(start_hour: int, end_hour: int) -> tuple[int, int]:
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


def _validate_floor(floor: int | None) -> int | None:
    if floor is None:
        return None
    if isinstance(floor, bool):
        raise ValueError("floor must be an integer, not a boolean.")
    return int(floor)


def _room_type_label(is_lab: bool) -> str:
    return "Lab" if is_lab else "Lecture"


def _status_symbol(status: str, is_lab: bool) -> str:
    style = ROOM_STATUS_STYLES[status]
    return style["lab_symbol"] if is_lab else style["symbol"]


def _classify_room_status(
    *,
    has_conflict: bool,
    has_unstaffed: bool,
    is_occupied: bool,
) -> str:
    if has_conflict:
        return "conflict"
    if has_unstaffed:
        return "unstaffed"
    if is_occupied:
        return "occupied"
    return "available"


def _format_slot(sec: Section) -> str:
    return f"{sec.day} {int(sec.start_hour):02d}:00-{int(sec.end_hour):02d}:00"


def _filter_rooms(
    rooms: list[Room],
    *,
    building: str | None = None,
    floor: int | None = None,
) -> list[Room]:
    resolved_floor = _validate_floor(floor)
    matching = [
        room
        for room in rooms
        if (building is None or room.building == building)
        and (resolved_floor is None or int(room.floor) == resolved_floor)
    ]
    return sorted(matching, key=lambda r: (r.building, int(r.floor), r.room_id))


def _resolve_instructor_display(
    instructor_id: str,
    instructor_by_id: dict[str, Any],
) -> tuple[str, bool]:
    if not instructor_id:
        return "Unassigned", False
    inst = instructor_by_id.get(instructor_id)
    if inst is None:
        return instructor_id, False
    return inst.name, bool(inst.is_active)


def _index_relevant_errors(
    errors: list[DetectedError],
) -> tuple[list[DetectedError], list[DetectedError]]:
    conflict_errors = [e for e in errors if e.category in ROOM_CONFLICT_CATEGORIES]
    unstaffed_errors = [e for e in errors if e.category == UNSTAFFED_CATEGORY]
    return conflict_errors, unstaffed_errors


def _errors_active_in_room(
    errors: list[DetectedError],
    active_section_ids: set[str],
) -> list[DetectedError]:
    if not active_section_ids:
        return []
    return [
        err
        for err in errors
        if err.section_ids and all(sid in active_section_ids for sid in err.section_ids)
    ]


def list_buildings_and_floors(schedule: SemesterSchedule) -> dict[str, list[int]]:
    """Return sorted building names mapped to sorted unique floor numbers."""
    floors_by_building: dict[str, set[int]] = {}
    for room in schedule.rooms:
        floors_by_building.setdefault(room.building, set()).add(int(room.floor))
    return {
        building: sorted(floors_by_building[building])
        for building in sorted(floors_by_building)
    }


def get_floor_plan_snapshot(
    schedule: SemesterSchedule,
    *,
    building: str | None = None,
    floor: int | None = None,
    day: str = "Mon",
    hour: int = 8,
) -> pd.DataFrame:
    """Return per-room status, occupancy, conflicts, and symbols at (day, hour)."""
    valid_day = _validate_day(day)
    valid_hour = _validate_hour(hour)
    rooms = _filter_rooms(schedule.rooms, building=building, floor=floor)
    if not rooms:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)

    instructor_by_id = {inst.instructor_id: inst for inst in schedule.instructors}
    active_by_room: dict[str, list[Section]] = {room.room_id: [] for room in rooms}
    for sec in schedule.sections:
        if (
            sec.room_id in active_by_room
            and sec.day == valid_day
            and sec.start_hour <= valid_hour < sec.end_hour
        ):
            active_by_room[sec.room_id].append(sec)

    for sec_list in active_by_room.values():
        sec_list.sort(key=lambda s: s.section_id)

    conflict_errors, unstaffed_errors = _index_relevant_errors(check_schedule(schedule))

    rows: list[dict[str, Any]] = []
    for room in rooms:
        active_secs = active_by_room[room.room_id]
        active_sec_id_set = {sec.section_id for sec in active_secs}

        room_conflicts = _errors_active_in_room(conflict_errors, active_sec_id_set)
        room_unstaffed = _errors_active_in_room(unstaffed_errors, active_sec_id_set)

        conflict_categories = sorted({err.category for err in room_conflicts})
        has_conflict = bool(conflict_categories)
        has_unstaffed = bool(room_unstaffed)
        status = _classify_room_status(
            has_conflict=has_conflict,
            has_unstaffed=has_unstaffed,
            is_occupied=bool(active_secs),
        )
        room_type = _room_type_label(room.is_lab)
        symbol = _status_symbol(status, room.is_lab)

        section_ids = [sec.section_id for sec in active_secs]
        course_ids = [sec.course_id for sec in active_secs]
        instructor_ids = [sec.instructor_id for sec in active_secs]
        instructor_names = [
            _resolve_instructor_display(sec.instructor_id, instructor_by_id)[0]
            for sec in active_secs
        ]
        enrolled_count = sum(len(sec.student_ids) for sec in active_secs)
        utilization_pct = (
            round(100.0 * enrolled_count / room.capacity, 1) if room.capacity > 0 else 0.0
        )

        detail_parts: list[str] = []
        if active_secs:
            class_summaries = [
                f"{sec.course_id} ({sec.section_id}, {len(sec.student_ids)}/{room.capacity})"
                for sec in active_secs
            ]
            detail_parts.append("; ".join(class_summaries))
            for err in room_conflicts:
                detail_parts.append(err.details)
            for err in room_unstaffed:
                detail_parts.append(err.details)
            details = " | ".join(detail_parts)
        else:
            details = "Available"

        rows.append(
            {
                "room_id": room.room_id,
                "building": room.building,
                "floor": int(room.floor),
                "x": float(room.x),
                "y": float(room.y),
                "capacity": int(room.capacity),
                "is_lab": bool(room.is_lab),
                "room_type": room_type,
                "status": status,
                "symbol": symbol,
                "section_ids": section_ids,
                "course_ids": course_ids,
                "instructor_ids": instructor_ids,
                "instructor_names": instructor_names,
                "enrolled_count": int(enrolled_count),
                "utilization_pct": float(utilization_pct),
                "conflict_categories": conflict_categories,
                "has_conflict": has_conflict,
                "has_unstaffed": has_unstaffed,
                "details": details,
            }
        )

    return pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS)


def _compute_tile_half_size(snapshot: pd.DataFrame) -> float:
    coords = list(zip(snapshot["x"].tolist(), snapshot["y"].tolist()))
    min_dist = math.inf
    for i, (x1, y1) in enumerate(coords):
        for x2, y2 in coords[i + 1 :]:
            d = math.hypot(x1 - x2, y1 - y2)
            if d > 0.0:
                min_dist = min(min_dist, d)
    if not math.isfinite(min_dist):
        return 4.5
    return max(1.0, min(5.0, min_dist * 0.34))


def _format_hover_text(row: pd.Series) -> str:
    status_label = ROOM_STATUS_STYLES[row["status"]]["label"]
    courses = ", ".join(row["course_ids"]) if row["course_ids"] else "None"
    sections = ", ".join(row["section_ids"]) if row["section_ids"] else "None"
    instructors = ", ".join(row["instructor_names"]) if row["instructor_names"] else "None"
    conflicts = (
        ", ".join(row["conflict_categories"]) if row["conflict_categories"] else "None"
    )
    return (
        f"<b>{row['room_id']}</b> ({row['building']} Floor {row['floor']})<br>"
        f"Type: {row['room_type']} | Status: {status_label}<br>"
        f"Coordinates: ({row['x']:.1f}, {row['y']:.1f})<br>"
        f"Occupancy: {row['enrolled_count']}/{row['capacity']} ({row['utilization_pct']:.1f}%)<br>"
        f"Courses: {courses}<br>"
        f"Sections: {sections}<br>"
        f"Instructors: {instructors}<br>"
        f"Conflicts: {conflicts}<br>"
        f"Details: {row['details']}"
    )


def _format_room_label(row: pd.Series) -> str:
    if row["course_ids"]:
        tag = "/".join(row["course_ids"])
        return f"{row['room_id']}<br>{tag} ({row['enrolled_count']}/{row['capacity']})"
    return f"{row['room_id']}<br>0/{row['capacity']}"


def build_floor_plan_figure(
    schedule: SemesterSchedule,
    *,
    building: str,
    floor: int,
    day: str,
    hour: int,
    selected_room_id: str | None = None,
) -> go.Figure:
    """Build an interactive 2D Plotly floor plan for a single (building, floor, day, hour)."""
    valid_day = _validate_day(day)
    valid_hour = _validate_hour(hour)
    valid_floor = _validate_floor(floor)
    assert valid_floor is not None

    snapshot = get_floor_plan_snapshot(
        schedule,
        building=building,
        floor=valid_floor,
        day=valid_day,
        hour=valid_hour,
    )

    fig = go.Figure()
    title = f"{building} - Floor {valid_floor} ({valid_day} {valid_hour:02d}:00-{valid_hour + 1:02d}:00)"

    if snapshot.empty:
        fig.add_annotation(
            text=f"No rooms found for {building} Floor {valid_floor}.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=14, color="#555555"),
        )
        fig.update_layout(
            title=title,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            template="plotly_white",
            height=460,
        )
        return fig

    half = _compute_tile_half_size(snapshot)
    shapes: list[dict[str, Any]] = []
    for _, row in snapshot.iterrows():
        style = ROOM_STATUS_STYLES[row["status"]]
        is_selected = selected_room_id is not None and row["room_id"] == selected_room_id
        shapes.append(
            dict(
                type="rect",
                x0=float(row["x"]) - half,
                y0=float(row["y"]) - half,
                x1=float(row["x"]) + half,
                y1=float(row["y"]) + half,
                fillcolor=style["fill"],
                line=dict(
                    color="#111111" if is_selected else style["color"],
                    width=3.5 if is_selected else 2.0,
                ),
                layer="below",
            )
        )

    for status in STATUS_PRIORITY:
        style = ROOM_STATUS_STYLES[status]
        for is_lab in (False, True):
            room_type = _room_type_label(is_lab)
            subset = snapshot[
                (snapshot["status"] == status) & (snapshot["is_lab"] == is_lab)
            ]
            if subset.empty:
                continue

            fig.add_trace(
                go.Scatter(
                    x=subset["x"].tolist(),
                    y=subset["y"].tolist(),
                    mode="markers+text",
                    name=f"{style['label']} ({room_type})",
                    text=[_format_room_label(row) for _, row in subset.iterrows()],
                    textposition="bottom center",
                    textfont=dict(size=11, color="#1F2937"),
                    customdata=subset["room_id"].tolist(),
                    hovertext=[_format_hover_text(row) for _, row in subset.iterrows()],
                    hoverinfo="text",
                    marker=dict(
                        symbol=_status_symbol(status, is_lab),
                        size=18,
                        color=style["color"],
                        line=dict(color="#FFFFFF", width=1.5),
                    ),
                )
            )

    if selected_room_id is not None:
        selected_rows = snapshot[snapshot["room_id"] == selected_room_id]
        if not selected_rows.empty:
            sel = selected_rows.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[float(sel["x"])],
                    y=[float(sel["y"])],
                    mode="markers",
                    name=f"Selected: {selected_room_id}",
                    customdata=[str(sel["room_id"])],
                    hovertext=[_format_hover_text(sel)],
                    hoverinfo="text",
                    marker=dict(
                        symbol="square-open",
                        size=30,
                        color="#111111",
                        line=dict(color="#111111", width=3),
                    ),
                )
            )

    min_x = float(snapshot["x"].min())
    max_x = float(snapshot["x"].max())
    min_y = float(snapshot["y"].min())
    max_y = float(snapshot["y"].max())
    pad_x = max(half * 2.2, 8.0)
    pad_y = max(half * 2.6, 10.0)

    fig.update_layout(
        title=title,
        shapes=shapes,
        xaxis=dict(
            title="Campus X Coordinate",
            range=[min_x - pad_x, max_x + pad_x],
            showgrid=True,
            gridcolor="#E5E7EB",
            zeroline=False,
        ),
        yaxis=dict(
            title="Campus Y Coordinate",
            range=[min_y - pad_y, max_y + pad_y],
            scaleanchor="x",
            scaleratio=1,
            showgrid=True,
            gridcolor="#E5E7EB",
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
        margin=dict(l=50, r=30, t=80, b=50),
        template="plotly_white",
        clickmode="event+select",
        height=520,
    )
    return fig


def inspect_room_daily_schedule(
    schedule: SemesterSchedule,
    room_id: str,
    day: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return a room summary dict and sorted daily sections DataFrame for (room_id, day)."""
    valid_day = _validate_day(day)
    room_by_id = {room.room_id: room for room in schedule.rooms}
    if room_id not in room_by_id:
        raise ValueError(f"Unknown room_id: {room_id!r}.")
    room = room_by_id[room_id]

    course_by_id = {course.course_id: course for course in schedule.courses}
    instructor_by_id = {inst.instructor_id: inst for inst in schedule.instructors}

    day_sections = sorted(
        [
            sec
            for sec in schedule.sections
            if sec.room_id == room_id and sec.day == valid_day
        ],
        key=lambda s: (s.start_hour, s.end_hour, s.section_id),
    )
    day_section_ids = {sec.section_id for sec in day_sections}

    conflict_errors, unstaffed_errors = _index_relevant_errors(check_schedule(schedule))
    room_day_conflicts = [
        err
        for err in conflict_errors
        if err.section_ids and any(sid in day_section_ids for sid in err.section_ids)
    ]
    room_day_unstaffed = [
        err
        for err in unstaffed_errors
        if err.section_ids and any(sid in day_section_ids for sid in err.section_ids)
    ]

    issues_by_sec: dict[str, set[str]] = {sid: set() for sid in day_section_ids}
    for err in room_day_conflicts + room_day_unstaffed:
        for sid in err.section_ids:
            if sid in issues_by_sec:
                issues_by_sec[sid].add(err.category)

    rows: list[dict[str, Any]] = []
    for sec in day_sections:
        course = course_by_id.get(sec.course_id)
        inst_name, inst_active = _resolve_instructor_display(
            sec.instructor_id, instructor_by_id
        )
        rows.append(
            {
                "section_id": sec.section_id,
                "course_id": sec.course_id,
                "course_name": course.name if course is not None else sec.course_id,
                "start_hour": int(sec.start_hour),
                "end_hour": int(sec.end_hour),
                "instructor_id": sec.instructor_id,
                "instructor_name": inst_name,
                "instructor_active": inst_active,
                "enrolled_count": int(len(sec.student_ids)),
                "capacity": int(room.capacity),
                "is_pinned": bool(sec.is_pinned),
                "issues": sorted(issues_by_sec[sec.section_id]),
            }
        )

    unstaffed_section_ids = {
        sid
        for err in room_day_unstaffed
        for sid in err.section_ids
        if sid in day_section_ids
    }
    room_summary: dict[str, Any] = {
        "room_id": room.room_id,
        "building": room.building,
        "floor": int(room.floor),
        "x": float(room.x),
        "y": float(room.y),
        "capacity": int(room.capacity),
        "is_lab": bool(room.is_lab),
        "total_sections_today": len(day_sections),
        "conflict_count": len(room_day_conflicts),
        "unstaffed_count": len(unstaffed_section_ids),
    }

    daily_df = (
        pd.DataFrame(rows, columns=DAILY_SCHEDULE_COLUMNS)
        if rows
        else pd.DataFrame(columns=DAILY_SCHEDULE_COLUMNS)
    )
    return room_summary, daily_df


def find_available_rooms(
    schedule: SemesterSchedule,
    *,
    day: str,
    start_hour: int,
    end_hour: int,
    min_capacity: int = 1,
    requires_lab: bool = False,
    building: str | None = None,
    floor: int | None = None,
) -> pd.DataFrame:
    """Find rooms matching capacity, lab, and location filters with zero overlap in [start_hour, end_hour)."""
    valid_day = _validate_day(day)
    valid_start, valid_end = _validate_window(start_hour, end_hour)
    if isinstance(min_capacity, bool) or int(min_capacity) < 0:
        raise ValueError(f"min_capacity must be a non-negative integer, got {min_capacity!r}.")
    min_cap = int(min_capacity)

    candidates = _filter_rooms(schedule.rooms, building=building, floor=floor)
    busy_room_ids = {
        sec.room_id
        for sec in schedule.sections
        if sec.day == valid_day and valid_start < sec.end_hour and sec.start_hour < valid_end
    }

    available = [
        room
        for room in candidates
        if room.capacity >= min_cap
        and (not requires_lab or room.is_lab)
        and room.room_id not in busy_room_ids
    ]
    available.sort(key=lambda r: (r.building, int(r.floor), int(r.capacity), r.room_id))

    if not available:
        return pd.DataFrame(columns=AVAILABLE_ROOM_COLUMNS)

    rows = [
        {
            "room_id": room.room_id,
            "building": room.building,
            "floor": int(room.floor),
            "x": float(room.x),
            "y": float(room.y),
            "capacity": int(room.capacity),
            "is_lab": bool(room.is_lab),
            "room_type": _room_type_label(room.is_lab),
        }
        for room in available
    ]
    return pd.DataFrame(rows, columns=AVAILABLE_ROOM_COLUMNS)


def _count_flagged_rooms(
    schedule: SemesterSchedule,
    *,
    building: str | None,
    floor: int | None,
    day: str | None,
    hour: int | None,
) -> tuple[int, int]:
    rooms = _filter_rooms(schedule.rooms, building=building, floor=floor)
    if not rooms:
        return 0, 0
    allowed_room_ids = {room.room_id for room in rooms}

    days_filter = (day,) if day is not None else DAYS
    hours_filter = (hour,) if hour is not None else HOURS

    conflict_errors, unstaffed_errors = _index_relevant_errors(check_schedule(schedule))
    if not conflict_errors and not unstaffed_errors:
        return 0, 0

    sections_by_slot: dict[tuple[str, str, int], set[str]] = {}
    for sec in schedule.sections:
        if sec.room_id not in allowed_room_ids or sec.day not in days_filter:
            continue
        for h in hours_filter:
            if sec.start_hour <= h < sec.end_hour:
                sections_by_slot.setdefault((sec.room_id, sec.day, h), set()).add(
                    sec.section_id
                )

    conflict_room_ids: set[str] = set()
    unstaffed_room_ids: set[str] = set()
    for (room_id, _, _), active_sec_ids in sections_by_slot.items():
        if room_id not in conflict_room_ids and _errors_active_in_room(
            conflict_errors, active_sec_ids
        ):
            conflict_room_ids.add(room_id)
        if room_id not in unstaffed_room_ids and _errors_active_in_room(
            unstaffed_errors, active_sec_ids
        ):
            unstaffed_room_ids.add(room_id)

    return len(conflict_room_ids), len(unstaffed_room_ids)


def compare_floor_plans_before_after(
    before_schedule: SemesterSchedule,
    after_schedule: SemesterSchedule,
    *,
    building: str | None = None,
    floor: int | None = None,
    day: str | None = None,
    hour: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare room assignments, slot changes, and conflict/unstaffed rooms before vs after."""
    valid_day = _validate_day(day) if day is not None else None
    valid_hour = _validate_hour(hour) if hour is not None else None
    valid_floor = _validate_floor(floor)

    before_rooms = {room.room_id: room for room in before_schedule.rooms}
    after_rooms = {room.room_id: room for room in after_schedule.rooms}
    before_secs = {sec.section_id: sec for sec in before_schedule.sections}
    after_secs = {sec.section_id: sec for sec in after_schedule.sections}

    def _placement_matches(sec: Section | None, room: Room | None) -> bool:
        if sec is None:
            return False
        if building is not None and (room is None or room.building != building):
            return False
        if valid_floor is not None and (room is None or int(room.floor) != valid_floor):
            return False
        if valid_day is not None and sec.day != valid_day:
            return False
        if valid_hour is not None and not (sec.start_hour <= valid_hour < sec.end_hour):
            return False
        return True

    rows: list[dict[str, Any]] = []
    for section_id in sorted(set(before_secs) | set(after_secs)):
        b_sec = before_secs.get(section_id)
        a_sec = after_secs.get(section_id)
        b_room = before_rooms.get(b_sec.room_id) if b_sec is not None else None
        a_room = after_rooms.get(a_sec.room_id) if a_sec is not None else None

        if not (_placement_matches(b_sec, b_room) or _placement_matches(a_sec, a_room)):
            continue

        course_id = b_sec.course_id if b_sec is not None else (
            a_sec.course_id if a_sec is not None else ""
        )
        before_room_id = b_sec.room_id if b_sec is not None else None
        after_room_id = a_sec.room_id if a_sec is not None else None
        before_slot = _format_slot(b_sec) if b_sec is not None else None
        after_slot = _format_slot(a_sec) if a_sec is not None else None

        rows.append(
            {
                "section_id": section_id,
                "course_id": course_id,
                "before_room": before_room_id,
                "before_building": b_room.building if b_room is not None else None,
                "before_floor": int(b_room.floor) if b_room is not None else None,
                "before_slot": before_slot,
                "after_room": after_room_id,
                "after_building": a_room.building if a_room is not None else None,
                "after_floor": int(a_room.floor) if a_room is not None else None,
                "after_slot": after_slot,
                "room_changed": before_room_id != after_room_id,
                "slot_changed": before_slot != after_slot,
            }
        )

    changes_df = (
        pd.DataFrame(rows, columns=BEFORE_AFTER_COLUMNS)
        if rows
        else pd.DataFrame(columns=BEFORE_AFTER_COLUMNS)
    )

    before_conflict_rooms, before_unstaffed_rooms = _count_flagged_rooms(
        before_schedule,
        building=building,
        floor=valid_floor,
        day=valid_day,
        hour=valid_hour,
    )
    after_conflict_rooms, after_unstaffed_rooms = _count_flagged_rooms(
        after_schedule,
        building=building,
        floor=valid_floor,
        day=valid_day,
        hour=valid_hour,
    )

    summary: dict[str, Any] = {
        "moved_room_count": int(changes_df["room_changed"].sum()) if not changes_df.empty else 0,
        "moved_slot_count": int(changes_df["slot_changed"].sum()) if not changes_df.empty else 0,
        "before_conflict_rooms": before_conflict_rooms,
        "after_conflict_rooms": after_conflict_rooms,
        "before_unstaffed_rooms": before_unstaffed_rooms,
        "after_unstaffed_rooms": after_unstaffed_rooms,
    }
    return summary, changes_df

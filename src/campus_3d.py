"""3D Campus Visualization scene builder and Streamlit custom component wrapper."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from src.calendar_view import SpecialDateEvent
from src.campus_map import (
    CAMPUS_LIVE_STYLES,
    CampusOpsStore,
    evaluate_room_live_status,
)
from src.checker import check_schedule
from src.floorplan_editor import (
    CustomFloorPlan,
    build_campus_multifloor_plan,
    format_floor_label,
)
from src.models import SemesterSchedule

_CAMPUS_3D_COMPONENT: Any = None

# Master campus quad coordinates (world units) for the 4 standard buildings.
# Buildings are arranged symmetrically around a central landscaped Academic Quad.
_DEFAULT_SITE_SLOTS: tuple[tuple[float, float, str], ...] = (
    (-86.0, -64.0, "North-West Academic Hall"),
    (86.0, -64.0, "North-East Science Hall"),
    (-86.0, 64.0, "South-West Engineering Wing"),
    (86.0, 64.0, "South-East Innovation Pavilion"),
)

# 3D architectural styling tokens harmonized with Drafting Studio Precision (T-030)
CAMPUS_3D_PALETTE: dict[str, dict[str, Any]] = {
    "light": {
        "bg_top": "#EFECE5",
        "bg_bottom": "#E4E0D6",
        "ground_top": "#F4F2EC",
        "ground_side": "#D7D3C7",
        "ground_grid": "rgba(130, 126, 114, 0.22)",
        "quad_lawn": "#DCEADB",
        "quad_lawn_edge": "#B9D3B8",
        "walkway": "#E8E4DA",
        "walkway_edge": "#CBC6B9",
        "plaza": "#DFDBD0",
        "slab_top": "#FAF9F5",
        "slab_side_l": "#DDD9CE",
        "slab_side_r": "#C9C5B8",
        "slab_stroke": "#B5B0A3",
        "corridor": "#E5E2D9",
        "stairs": "#D6E3E8",
        "elevator": "#CEE3E6",
        "entrance": "#EFE1BE",
        "ink": "#181A19",
        "ink_muted": "#4E534F",
        "shadow": "rgba(24, 26, 25, 0.14)",
        "tree_trunk": "#7C6652",
        "tree_top": "#6D9C7A",
        "tree_side_l": "#588666",
        "tree_side_r": "#477054",
        "statuses": {
            "empty": {"top": "#7CC7A4", "left": "#4EA57E", "right": "#358562", "stroke": "#1E7A56", "pill_bg": "#E2F3EB", "pill_fg": "#1E7A56"},
            "in_class": {"top": "#2D9B96", "left": "#157C79", "right": "#0B6262", "stroke": "#084D4D", "pill_bg": "#E1F0EE", "pill_fg": "#0B6E6E"},
            "ending_soon": {"top": "#E3AD4F", "left": "#C48A25", "right": "#9E6A0F", "stroke": "#8A5900", "pill_bg": "#FAF0D7", "pill_fg": "#9A6300"},
            "locked": {"top": "#B5B3AA", "left": "#96948B", "right": "#7A7970", "stroke": "#5D5E57", "pill_bg": "#E6E4DD", "pill_fg": "#626763"},
            "conflict": {"top": "#E26B4F", "left": "#C84B2E", "right": "#A3351C", "stroke": "#8A2811", "pill_bg": "#FBE9E4", "pill_fg": "#C24124"},
            "facility": {"top": "#D8D4C7", "left": "#C0BBB0", "right": "#A8A397", "stroke": "#8B877C", "pill_bg": "#EAE8E2", "pill_fg": "#4E534F"},
        },
    },
    "dark": {
        "bg_top": "#121514",
        "bg_bottom": "#0C0E0D",
        "ground_top": "#181C1A",
        "ground_side": "#0F1211",
        "ground_grid": "rgba(140, 150, 144, 0.14)",
        "quad_lawn": "#172720",
        "quad_lawn_edge": "#233B30",
        "walkway": "#212624",
        "walkway_edge": "#2F3633",
        "plaza": "#272D2A",
        "slab_top": "#222725",
        "slab_side_l": "#191D1B",
        "slab_side_r": "#131715",
        "slab_stroke": "#39413D",
        "corridor": "#292F2C",
        "stairs": "#1D2C33",
        "elevator": "#1B2E31",
        "entrance": "#352C18",
        "ink": "#F2F1ED",
        "ink_muted": "#B5B4AC",
        "shadow": "rgba(0, 0, 0, 0.42)",
        "tree_trunk": "#5C4B3B",
        "tree_top": "#356B4E",
        "tree_side_l": "#27543D",
        "tree_side_r": "#1C3F2D",
        "statuses": {
            "empty": {"top": "#39A679", "left": "#26805B", "right": "#1A6043", "stroke": "#4ADE9F", "pill_bg": "#112B21", "pill_fg": "#8AEBC2"},
            "in_class": {"top": "#2EA9A0", "left": "#1C837C", "right": "#12635E", "stroke": "#4AD8CE", "pill_bg": "#122D2C", "pill_fg": "#88DCD5"},
            "ending_soon": {"top": "#D99F38", "left": "#B07C20", "right": "#855A12", "stroke": "#F2C368", "pill_bg": "#2D230E", "pill_fg": "#F7D78C"},
            "locked": {"top": "#575F5B", "left": "#424946", "right": "#323835", "stroke": "#737D78", "pill_bg": "#242A27", "pill_fg": "#B5B4AC"},
            "conflict": {"top": "#DF6144", "left": "#B84329", "right": "#8F2F19", "stroke": "#FF8B70", "pill_bg": "#2F1914", "pill_fg": "#FF9B83"},
            "facility": {"top": "#4A524E", "left": "#39403D", "right": "#2C322F", "stroke": "#65706B", "pill_bg": "#242A27", "pill_fg": "#B5B4AC"},
        },
    },
}


def _site_position_for_building(idx: int) -> tuple[float, float, str]:
    """Return (cx, cy, wing_subtitle) on the 3D campus master site plan."""
    if idx < len(_DEFAULT_SITE_SLOTS):
        return _DEFAULT_SITE_SLOTS[idx]
    extra = idx - len(_DEFAULT_SITE_SLOTS)
    col = extra % 3
    row = extra // 3
    return (-95.0 + col * 95.0, 152.0 + row * 98.0, f"Campus Expansion Sector {extra + 1}")


def _collect_room_conflicts(schedule: SemesterSchedule) -> dict[str, list[str]]:
    """Map room_id -> list of room-related hard conflict descriptions affecting that room."""
    errors = check_schedule(schedule)
    room_ids = {r.room_id for r in schedule.rooms}
    sec_by_id = {s.section_id: s for s in schedule.sections}
    by_room: dict[str, list[str]] = {}
    room_cats = {"room_conflict", "room_under_capacity", "lab_in_non_lab_room"}
    for err in errors:
        if err.severity != "hard" or err.category not in room_cats:
            continue
        rids: set[str] = set()
        if err.entity_id in room_ids:
            rids.add(err.entity_id)
        for sid in err.section_ids:
            sec = sec_by_id.get(sid)
            if sec and sec.room_id in room_ids:
                rids.add(sec.room_id)
        for rid in rids:
            by_room.setdefault(rid, []).append(err.details)
    return by_room


def build_campus_3d_scene(
    schedule: SemesterSchedule,
    store: CampusOpsStore,
    target_date: date,
    target_min: int,
    *,
    plan: CustomFloorPlan | None = None,
    special_events: list[SpecialDateEvent] | None = None,
    dark_mode: bool = False,
    focus_building: str | None = None,
    visible_floors: list[int] | None = None,
    explode_gap: float = 0.0,
    selected_room_id: str | None = None,
    role: str = "Administrator",
) -> dict[str, Any]:
    """Build a JSON-serializable 3D campus scene payload synchronized with live schedules.

    Original seed files and schedules are never mutated.
    """
    active_plan = plan if plan is not None else build_campus_multifloor_plan(schedule)
    room_conflicts = _collect_room_conflicts(schedule)
    room_by_id = {r.room_id: r for r in schedule.rooms}
    vis_set = {int(f) for f in visible_floors} if visible_floors else None

    buildings_payload: list[dict[str, Any]] = []
    building_summaries: list[dict[str, Any]] = []
    all_floor_nums: set[int] = set()

    totals = {
        "buildings": 0,
        "floors": 0,
        "classrooms": 0,
        "facilities": 0,
        "empty": 0,
        "in_class": 0,
        "ending_soon": 0,
        "locked": 0,
        "conflicts": 0,
        "active_students": 0,
        "total_seats": 0,
    }

    # Normalize each floor blueprint (default 120 x 80) into crisp 3D campus footprint units (112 x 74)
    scale_x = 0.92
    scale_y = 0.92

    for b_idx, bldg in enumerate(active_plan.buildings):
        cx, cy, subtitle = _site_position_for_building(b_idx)
        sorted_floors = sorted(bldg.floors, key=lambda fl: int(fl.floor_number))
        floors_payload: list[dict[str, Any]] = []

        b_rooms = 0
        b_facs = 0
        b_in_class = 0
        b_empty = 0
        b_ending = 0
        b_locked = 0
        b_conflicts = 0
        b_students = 0

        for fl in sorted_floors:
            fnum = int(fl.floor_number)
            all_floor_nums.add(fnum)
            fl_w = float(fl.width) * scale_x
            fl_h = float(fl.height) * scale_y
            rooms_out: list[dict[str, Any]] = []
            fixtures_out: list[dict[str, Any]] = []

            for fx in fl.fixtures:
                fixtures_out.append({
                    "item_id": fx.fixture_id,
                    "kind": fx.kind,
                    "label": fx.label,
                    "x": round((float(fx.x) - float(fl.width) / 2.0) * scale_x, 2),
                    "y": round((float(fx.y) - float(fl.height) / 2.0) * scale_y, 2),
                    "w": round(float(fx.width) * scale_x, 2),
                    "h": round(float(fx.height) * scale_y, 2),
                })

            for rm in fl.rooms:
                linked = rm.linked_room_id if (rm.linked_room_id and rm.linked_room_id in room_by_id) else None
                rx = round((float(rm.x) - float(fl.width) / 2.0) * scale_x, 2)
                ry = round((float(rm.y) - float(fl.height) / 2.0) * scale_y, 2)
                rw = round(float(rm.width) * scale_x, 2)
                rh = round(float(rm.height) * scale_y, 2)

                if linked:
                    info = evaluate_room_live_status(
                        schedule, store, linked, target_date, target_min, special_events=special_events,
                    )
                    base_status = str(info["status"])
                    conflicts_here = room_conflicts.get(linked, [])
                    has_conflict = bool(conflicts_here) and role == "Administrator"
                    visual_status = "conflict" if has_conflict else base_status
                    active_item = info.get("active_item") or {}
                    enrolled = int(active_item.get("enrolled_count", 0)) if base_status in ("in_class", "ending_soon") else 0
                    cap = int(info.get("capacity", rm.capacity))
                    headline = str(info.get("headline", ""))
                    if has_conflict:
                        headline = f"{headline} · Conflict: {conflicts_here[0]}"

                    b_rooms += 1
                    totals["classrooms"] += 1
                    totals["total_seats"] += cap
                    if base_status == "in_class":
                        b_in_class += 1
                        totals["in_class"] += 1
                    elif base_status == "ending_soon":
                        b_ending += 1
                        totals["ending_soon"] += 1
                    elif base_status == "locked":
                        b_locked += 1
                        totals["locked"] += 1
                    else:
                        b_empty += 1
                        totals["empty"] += 1
                    if has_conflict:
                        b_conflicts += 1
                        totals["conflicts"] += 1
                    b_students += enrolled
                    totals["active_students"] += enrolled

                    rooms_out.append({
                        "item_id": rm.item_id,
                        "room_id": linked,
                        "name": linked,
                        "building": bldg.building_id,
                        "floor": fnum,
                        "floor_label": format_floor_label(fnum),
                        "room_type": str(rm.room_type),
                        "capacity": cap,
                        "enrolled": enrolled,
                        "status": visual_status,
                        "base_status": base_status,
                        "status_label": "Schedule Conflict" if has_conflict else CAMPUS_LIVE_STYLES[base_status]["label"],
                        "headline": headline,
                        "course_code": str(active_item.get("course_code", "")),
                        "instructor_name": str(active_item.get("instructor_name", "")),
                        "has_conflict": has_conflict,
                        "is_facility": False,
                        "equipment": list(info.get("equipment", [])),
                        "x": rx,
                        "y": ry,
                        "w": rw,
                        "h": rh,
                    })
                else:
                    b_facs += 1
                    totals["facilities"] += 1
                    rooms_out.append({
                        "item_id": rm.item_id,
                        "room_id": None,
                        "name": rm.name,
                        "building": bldg.building_id,
                        "floor": fnum,
                        "floor_label": format_floor_label(fnum),
                        "room_type": str(rm.room_type),
                        "capacity": int(rm.capacity),
                        "enrolled": 0,
                        "status": "facility",
                        "base_status": "facility",
                        "status_label": "Open Campus Facility",
                        "headline": f"Common {rm.room_type.title()} space · {int(rm.capacity)} seats",
                        "course_code": "",
                        "instructor_name": "",
                        "has_conflict": False,
                        "is_facility": True,
                        "equipment": [],
                        "x": rx,
                        "y": ry,
                        "w": rw,
                        "h": rh,
                    })

            if vis_set is None or fnum in vis_set:
                totals["floors"] += 1
                floors_payload.append({
                    "floor_number": fnum,
                    "label": format_floor_label(fnum),
                    "short_label": "GF" if fnum == 0 else f"{fnum}F",
                    "width": round(fl_w, 2),
                    "height": round(fl_h, 2),
                    "rooms": rooms_out,
                    "fixtures": fixtures_out,
                })

        totals["buildings"] += 1
        occ_pct = round(100.0 * (b_in_class + b_ending) / b_rooms, 1) if b_rooms else 0.0
        b_summary = {
            "building_id": bldg.building_id,
            "name": bldg.name,
            "subtitle": subtitle,
            "cx": cx,
            "cy": cy,
            "floor_count": len(sorted_floors),
            "classrooms": b_rooms,
            "facilities": b_facs,
            "in_class": b_in_class,
            "empty": b_empty,
            "ending_soon": b_ending,
            "locked": b_locked,
            "conflicts": b_conflicts,
            "active_students": b_students,
            "occupancy_pct": occ_pct,
        }
        building_summaries.append(b_summary)
        buildings_payload.append({
            **b_summary,
            "floors": floors_payload,
        })

    totals["occupancy_pct"] = round(
        100.0 * (totals["in_class"] + totals["ending_soon"]) / totals["classrooms"], 1
    ) if totals["classrooms"] else 0.0

    # Decorative architectural trees around the central quad & campus perimeter
    trees: list[dict[str, float]] = [
        {"x": -18.0, "y": -18.0, "r": 5.2, "h": 14.0},
        {"x": 18.0, "y": -18.0, "r": 4.8, "h": 12.5},
        {"x": -18.0, "y": 18.0, "r": 5.0, "h": 13.5},
        {"x": 18.0, "y": 18.0, "r": 5.4, "h": 14.5},
        {"x": -155.0, "y": -92.0, "r": 6.0, "h": 15.0},
        {"x": 155.0, "y": -92.0, "r": 5.6, "h": 14.0},
        {"x": -155.0, "y": 92.0, "r": 5.5, "h": 13.5},
        {"x": 155.0, "y": 92.0, "r": 6.2, "h": 15.5},
        {"x": 0.0, "y": -108.0, "r": 5.2, "h": 13.0},
        {"x": 0.0, "y": 108.0, "r": 5.2, "h": 13.0},
    ]

    return {
        "semester_id": int(schedule.semester_id),
        "target_date": target_date.isoformat(),
        "target_min": int(target_min),
        "dark_mode": bool(dark_mode),
        "palette": CAMPUS_3D_PALETTE["dark" if dark_mode else "light"],
        "focus_building": focus_building if (focus_building and focus_building != "All Campus") else None,
        "available_floors": sorted(all_floor_nums),
        "explode_gap": max(0.0, min(1.0, float(explode_gap))),
        "selected_room_id": selected_room_id,
        "summary": totals,
        "building_summaries": building_summaries,
        "buildings": buildings_payload,
        "trees": trees,
    }


def _get_campus_3d_component() -> Any:
    global _CAMPUS_3D_COMPONENT
    if _CAMPUS_3D_COMPONENT is None:
        import streamlit.components.v1 as components

        comp_dir = Path(__file__).resolve().parent / "components" / "campus_3d"
        _CAMPUS_3D_COMPONENT = components.declare_component("campus_3d", path=str(comp_dir))
    return _CAMPUS_3D_COMPONENT


def render_campus_3d(
    scene: dict[str, Any],
    *,
    key: str = "campus_3d_viewport",
) -> dict[str, Any] | None:
    """Render the interactive 3D campus architectural model component."""
    comp = _get_campus_3d_component()
    result = comp(scene=scene, key=key, default=None)
    return result if isinstance(result, dict) else None

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields as _dc_fields
import json
import math
from pathlib import Path
import re
from typing import Any

import plotly.graph_objects as go

from src.floorplan import ROOM_STATUS_STYLES, STATUS_PRIORITY, get_floor_plan_snapshot
from src.models import Room, SemesterSchedule

DEFAULT_CUSTOM_FLOORPLAN_PATH: Path = Path("data") / "custom_floorplan.json"
ROOM_TYPES: tuple[str, ...] = ("lecture", "lab", "seminar", "office")
FIXTURE_KINDS: tuple[str, ...] = ("corridor", "entrance", "stairs", "elevator")
VALID_ROTATIONS: tuple[int, ...] = (0, 90, 180, 270)
VISUAL_ONLY_STYLE: dict[str, str] = {"color": "#475569", "fill": "#F1F5F9", "label": "Visual Only"}
FIXTURE_STYLES: dict[str, dict[str, str]] = {
    "corridor": {"color": "#64748B", "fill": "#E2E8F0", "label": "Corridor"},
    "entrance": {"color": "#D97706", "fill": "#FEF3C7", "label": "Entrance"},
    "stairs": {"color": "#7C3AED", "fill": "#EDE9FE", "label": "Stairs"},
    "elevator": {"color": "#0284C7", "fill": "#E0F2FE", "label": "Elevator"},
}


class _UnsetType:
    """Sentinel type distinguishing omitted keyword arguments from explicit None."""


_UNSET = _UnsetType()
_FLOORPLAN_CANVAS_COMPONENT: Any = None


def _v_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()

def _v_opt_str(value: Any, name: str) -> str | None:
    return None if value is None else _v_str(value, name)

def _v_int(value: Any, name: str, *, positive: bool = False, allowed: tuple[int, ...] | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    resolved = int(value)
    if positive and resolved <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}.")
    if allowed is not None and resolved not in allowed:
        raise ValueError(f"Invalid {name} {value!r}; expected one of {allowed}.")
    return resolved

def _v_float(value: Any, name: str, *, min_val: float | None = None, strict_min: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    resolved = float(value)
    if min_val is not None and ((strict_min and resolved <= min_val) or (not strict_min and resolved < min_val)):
        raise ValueError(f"{name} must be {'>' if strict_min else '>='} {min_val:g}, got {value!r}.")
    return resolved

def _v_pos(value: Any, name: str) -> float:
    return _v_float(value, name, min_val=0.0, strict_min=True)

def _v_choice(value: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Invalid {name} {value!r}; expected one of {allowed}.")
    return value

def snap_to_grid(value: float, grid_size: float) -> float:
    """Snap value to grid_size when grid_size > 0, otherwise round to 2 decimals."""
    v, g = _v_float(value, "value"), _v_float(grid_size, "grid_size")
    snapped = round(round(v / g) * g, 2) if g > 0.0 else round(v, 2)
    return 0.0 if snapped == 0.0 else snapped

def _snap_xy(x: float, y: float, grid_size: float, *, snap: bool) -> tuple[float, float]:
    rx, ry = _v_float(x, "x"), _v_float(y, "y")
    return (snap_to_grid(rx, grid_size), snap_to_grid(ry, grid_size)) if snap else (round(rx, 2), round(ry, 2))

def _snap_dim(value: float, grid_size: float, *, snap: bool) -> float:
    resolved = _v_pos(value, "dimension")
    return max(grid_size if grid_size > 0.0 else 1.0, snap_to_grid(resolved, grid_size)) if snap else round(resolved, 2)


class _DictModel:
    def to_dict(self) -> dict[str, Any]:
        def _conv(v: Any, t: str) -> Any:
            if isinstance(v, _DictModel):
                return v.to_dict()
            if isinstance(v, list):
                return [x.to_dict() if isinstance(x, _DictModel) else x for x in v]
            return float(v) if t == "float" else int(v) if t == "int" else v
        return {f.name: _conv(getattr(self, f.name), f.type) for f in _dc_fields(self)}  # type: ignore[arg-type]


@dataclass
class FloorRoomItem(_DictModel):
    item_id: str
    name: str
    x: float
    y: float
    width: float = 12.0
    height: float = 8.0
    rotation: int = 0
    capacity: int = 30
    room_type: str = "lecture"
    linked_room_id: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FloorRoomItem:
        return cls(
            _v_str(d["item_id"], "item_id"), _v_str(d["name"], "name"), _v_float(d["x"], "x"), _v_float(d["y"], "y"),
            _v_pos(d.get("width", 12.0), "width"), _v_pos(d.get("height", 8.0), "height"),
            _v_int(d.get("rotation", 0), "rotation", allowed=VALID_ROTATIONS),
            _v_int(d.get("capacity", 30), "capacity", positive=True),
            _v_choice(d.get("room_type", "lecture"), ROOM_TYPES, "room_type"),
            _v_opt_str(d.get("linked_room_id"), "linked_room_id"),
        )


@dataclass
class FloorFixtureItem(_DictModel):
    fixture_id: str
    kind: str
    label: str
    x: float
    y: float
    width: float = 10.0
    height: float = 4.0
    rotation: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FloorFixtureItem:
        return cls(
            _v_str(d["fixture_id"], "fixture_id"), _v_choice(d["kind"], FIXTURE_KINDS, "fixture kind"),
            _v_str(d["label"], "label"), _v_float(d["x"], "x"), _v_float(d["y"], "y"),
            _v_pos(d.get("width", 10.0), "width"), _v_pos(d.get("height", 4.0), "height"),
            _v_int(d.get("rotation", 0), "rotation", allowed=VALID_ROTATIONS),
        )


@dataclass
class FloorLayout(_DictModel):
    floor_number: int
    width: float = 120.0
    height: float = 80.0
    grid_size: float = 5.0
    rooms: list[FloorRoomItem] = field(default_factory=list)
    fixtures: list[FloorFixtureItem] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FloorLayout:
        return cls(
            _v_int(d["floor_number"], "floor_number"), _v_pos(d.get("width", 120.0), "width"),
            _v_pos(d.get("height", 80.0), "height"), _v_float(d.get("grid_size", 5.0), "grid_size", min_val=0.0),
            [FloorRoomItem.from_dict(r) for r in d.get("rooms", [])],
            [FloorFixtureItem.from_dict(f) for f in d.get("fixtures", [])],
        )


@dataclass
class BuildingLayout(_DictModel):
    building_id: str
    name: str
    floors: list[FloorLayout] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BuildingLayout:
        bid = _v_str(d["building_id"], "building_id")
        return cls(bid, _v_str(d.get("name", bid), "name"), [FloorLayout.from_dict(fl) for fl in d.get("floors", [])])


@dataclass
class CustomFloorPlan(_DictModel):
    name: str = "Campus Custom Floor Plan"
    buildings: list[BuildingLayout] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CustomFloorPlan:
        return cls(_v_str(d.get("name", "Campus Custom Floor Plan"), "name"), [BuildingLayout.from_dict(b) for b in d.get("buildings", [])])


@dataclass
class FloorPlanEditorState(_DictModel):
    base_plan: CustomFloorPlan
    plan: CustomFloorPlan
    undo_stack: list[CustomFloorPlan] = field(default_factory=list)
    redo_stack: list[CustomFloorPlan] = field(default_factory=list)
    change_log: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FloorPlanEditorState:
        return cls(
            CustomFloorPlan.from_dict(d["base_plan"]), CustomFloorPlan.from_dict(d["plan"]),
            [CustomFloorPlan.from_dict(p) for p in d.get("undo_stack", [])],
            [CustomFloorPlan.from_dict(p) for p in d.get("redo_stack", [])],
            [str(e) for e in d.get("change_log", [])],
        )


def _find_by(items: list[Any], pred: Any, err: str) -> Any:
    if (found := next((it for it in items if pred(it)), None)) is not None:
        return found
    raise ValueError(err)

def _find_building(plan: CustomFloorPlan, bid: str) -> BuildingLayout:
    return _find_by(plan.buildings, lambda b: b.building_id == bid, f"Unknown building_id: {bid!r}.")

def _find_floor(plan: CustomFloorPlan, bid: str, floor_number: int) -> FloorLayout:
    t = _v_int(floor_number, "floor_number")
    return _find_by(_find_building(plan, bid).floors, lambda fl: int(fl.floor_number) == t, f"Unknown floor {t} in building {bid!r}.")

def _clone_floor(plan: CustomFloorPlan, bid: str, floor_number: int) -> tuple[CustomFloorPlan, FloorLayout]:
    updated = copy.deepcopy(plan)
    return updated, _find_floor(updated, bid, floor_number)

def _clone_item(plan: CustomFloorPlan, bid: str, fnum: int, coll: str, id_attr: str, tid: str, label: str) -> tuple[CustomFloorPlan, FloorLayout, Any]:
    updated, floor = _clone_floor(plan, bid, fnum)
    item = _find_by(getattr(floor, coll), lambda it: getattr(it, id_attr) == tid, f"Unknown {label} {tid!r} on floor {floor.floor_number}.")
    return updated, floor, item

def _apply_updates(obj: Any, updates: list[tuple[str, Any, Any]]) -> None:
    for attr, val, fn in updates:
        if val is not None:
            setattr(obj, attr, fn(val))

def _add_item(
    plan: CustomFloorPlan, bid: str, fnum: int, coll: str, id_attr: str, prefix: str,
    explicit_id: str | None, field_name: str, cls: Any, x: float, y: float, snap: bool, fields_dict: dict[str, Any],
) -> CustomFloorPlan:
    updated, floor = _clone_floor(plan, bid, fnum)
    existing = {getattr(it, id_attr) for b in updated.buildings for fl in b.floors for it in getattr(fl, coll)}
    if explicit_id is not None:
        resolved = _v_str(explicit_id, field_name)
        if resolved in existing:
            raise ValueError(f"Duplicate {field_name}: {resolved!r}.")
    else:
        idx = len(existing) + 1
        while (resolved := f"{prefix}-{idx:03d}") in existing:
            idx += 1
    sx, sy = _snap_xy(x, y, floor.grid_size, snap=snap)
    getattr(floor, coll).append(cls.from_dict({id_attr: resolved, "x": sx, "y": sy, **fields_dict}))
    return updated

def _move_item(plan: CustomFloorPlan, bid: str, fnum: int, coll: str, id_attr: str, tid: str, label: str, x: float, y: float, snap: bool) -> CustomFloorPlan:
    updated, floor, item = _clone_item(plan, bid, fnum, coll, id_attr, tid, label)
    item.x, item.y = _snap_xy(x, y, floor.grid_size, snap=snap)
    return updated

def _delete_item(plan: CustomFloorPlan, bid: str, fnum: int, coll: str, id_attr: str, tid: str, label: str) -> CustomFloorPlan:
    updated, floor, _ = _clone_item(plan, bid, fnum, coll, id_attr, tid, label)
    setattr(floor, coll, [it for it in getattr(floor, coll) if getattr(it, id_attr) != tid])
    return updated

def _next_promoted_room_id(schedule: SemesterSchedule, bid: str, fnum: int, room_item: FloorRoomItem) -> str:
    existing = {r.room_id for r in schedule.rooms}
    if room_item.linked_room_id and room_item.linked_room_id not in existing:
        return room_item.linked_room_id
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", room_item.name.strip()).strip("-")
    if cleaned and cleaned not in existing:
        return cleaned
    base, idx = cleaned or f"{bid}-F{fnum}", 1
    while (candidate := f"{base}-{idx:02d}") in existing:
        idx += 1
    return candidate


def seed_floorplan_from_schedule(schedule: SemesterSchedule, *, grid_size: float = 5.0) -> CustomFloorPlan:
    """Create an independent CustomFloorPlan seeded from a schedule without mutating it."""
    g = _v_float(grid_size, "grid_size", min_val=0.0)
    cw, ch, rw, rh, mx, my = 120.0, 80.0, 12.0, 8.0, 15.0, 10.0
    usable_w, usable_h, step = cw - 2.0 * mx - rw, 44.0 - my, (g if g > 0.0 else 5.0)
    grouped: dict[str, dict[int, list[Room]]] = {}
    for r in schedule.rooms:
        grouped.setdefault(r.building, {}).setdefault(int(r.floor), []).append(r)

    buildings: list[BuildingLayout] = []
    for bid in sorted(grouped):
        floors: list[FloorLayout] = []
        for fnum in sorted(grouped[bid]):
            frooms = sorted(grouped[bid][fnum], key=lambda r: (float(r.y), float(r.x), r.room_id))
            xs, ys = [float(r.x) for r in frooms], [float(r.y) for r in frooms]
            min_x, span_x, min_y, span_y = min(xs), max(xs) - min(xs), min(ys), max(ys) - min(ys)
            sx_s, sy_s = (min(1.5, usable_w / span_x) if span_x > 0.0 else 1.0), (min(1.5, usable_h / span_y) if span_y > 0.0 else 1.0)
            placed, occupied = [], set()
            for r in frooms:
                raw_x = mx + (float(r.x) - min_x) * sx_s if span_x > 0.0 else (cw - rw) / 2.0
                raw_y = my + (float(r.y) - min_y) * sy_s if span_y > 0.0 else 15.0
                sx, sy = min(max(0.0, snap_to_grid(raw_x, g)), cw - rw), min(max(0.0, snap_to_grid(raw_y, g)), 46.0)
                while (sx, sy) in occupied:
                    sx = snap_to_grid(sx + max(rw + 3.0, step), g)
                    if sx > cw - rw:
                        sx, sy = snap_to_grid(mx, g), snap_to_grid(sy + max(rh + 2.0, step), g)
                occupied.add((sx, sy))
                placed.append(FloorRoomItem(f"ROOM-{r.room_id}", r.room_id, sx, sy, rw, rh, 0, int(r.capacity), "lab" if r.is_lab else "lecture", r.room_id))
            fixtures = [
                FloorFixtureItem(f"FIX-{bid}-F{fnum}-CORRIDOR", "corridor", "Main Corridor", snap_to_grid(10.0, g), snap_to_grid(58.0, g), 100.0, 6.0, 0),
                FloorFixtureItem(f"FIX-{bid}-F{fnum}-ENTRANCE", "entrance", "Main Entrance", snap_to_grid(52.0, g), snap_to_grid(70.0, g), 16.0, 5.0, 0),
            ]
            floors.append(FloorLayout(fnum, cw, ch, g, placed, fixtures))
        buildings.append(BuildingLayout(bid, bid, floors))
    return CustomFloorPlan(name=f"Semester {schedule.semester_id} Custom Floor Plan", buildings=buildings)


def create_building(plan: CustomFloorPlan, *, building_id: str, name: str | None = None) -> CustomFloorPlan:
    """Create a new building on a deep copy of the custom floor plan."""
    updated = copy.deepcopy(plan)
    bid = _v_str(building_id, "building_id")
    if any(b.building_id == bid for b in updated.buildings):
        raise ValueError(f"Duplicate building_id: {bid!r}.")
    updated.buildings.append(BuildingLayout(bid, bid if name is None else _v_str(name, "name"), []))
    return updated

def rename_building(plan: CustomFloorPlan, building_id: str, name: str) -> CustomFloorPlan:
    """Rename an existing building on a deep copy of the custom floor plan."""
    updated = copy.deepcopy(plan)
    _find_building(updated, building_id).name = _v_str(name, "name")
    return updated

def delete_building(plan: CustomFloorPlan, building_id: str) -> CustomFloorPlan:
    """Delete a building from a deep copy of the custom floor plan."""
    updated = copy.deepcopy(plan)
    _find_building(updated, building_id)
    updated.buildings = [b for b in updated.buildings if b.building_id != building_id]
    return updated

def create_floor(plan: CustomFloorPlan, building_id: str, *, floor_number: int, width: float = 120.0, height: float = 80.0, grid_size: float = 5.0) -> CustomFloorPlan:
    """Add a new floor canvas to a building on a deep copy of the plan."""
    updated = copy.deepcopy(plan)
    building = _find_building(updated, building_id)
    target = _v_int(floor_number, "floor_number")
    if any(int(fl.floor_number) == target for fl in building.floors):
        raise ValueError(f"Duplicate floor {target} in building {building_id!r}.")
    building.floors.append(FloorLayout.from_dict({"floor_number": target, "width": width, "height": height, "grid_size": grid_size}))
    building.floors.sort(key=lambda fl: int(fl.floor_number))
    return updated

def update_floor(plan: CustomFloorPlan, building_id: str, floor_number: int, *, width: float | None = None, height: float | None = None, grid_size: float | None = None) -> CustomFloorPlan:
    """Update dimensions or grid_size of a floor on a deep copy of the plan."""
    updated, floor = _clone_floor(plan, building_id, floor_number)
    _apply_updates(floor, [("width", width, lambda v: _v_pos(v, "width")), ("height", height, lambda v: _v_pos(v, "height")), ("grid_size", grid_size, lambda v: _v_float(v, "grid_size", min_val=0.0))])
    return updated

def delete_floor(plan: CustomFloorPlan, building_id: str, floor_number: int) -> CustomFloorPlan:
    """Delete a floor from a building on a deep copy of the plan."""
    updated, floor = _clone_floor(plan, building_id, floor_number)
    building = _find_building(updated, building_id)
    building.floors = [fl for fl in building.floors if int(fl.floor_number) != int(floor.floor_number)]
    return updated


def add_room(
    plan: CustomFloorPlan, building_id: str, floor_number: int, *, name: str, x: float, y: float,
    width: float = 12.0, height: float = 8.0, rotation: int = 0, capacity: int = 30,
    room_type: str = "lecture", linked_room_id: str | None = None, item_id: str | None = None, snap: bool = True,
) -> CustomFloorPlan:
    """Add a visual room item to a floor on a deep copy of the plan."""
    return _add_item(plan, building_id, floor_number, "rooms", "item_id", "ROOM", item_id, "room item_id", FloorRoomItem, x, y, snap, {
        "name": name, "width": width, "height": height, "rotation": rotation, "capacity": capacity, "room_type": room_type, "linked_room_id": linked_room_id,
    })

def move_room(plan: CustomFloorPlan, building_id: str, floor_number: int, item_id: str, *, x: float, y: float, snap: bool = True) -> CustomFloorPlan:
    """Move a room item on a floor, optionally snapping to the floor grid."""
    return _move_item(plan, building_id, floor_number, "rooms", "item_id", item_id, "room item_id", x, y, snap)

def resize_room(plan: CustomFloorPlan, building_id: str, floor_number: int, item_id: str, *, width: float, height: float, snap: bool = True) -> CustomFloorPlan:
    """Resize a room item on a floor, optionally snapping dimensions to grid."""
    updated, floor, room = _clone_item(plan, building_id, floor_number, "rooms", "item_id", item_id, "room item_id")
    room.width, room.height = _snap_dim(width, floor.grid_size, snap=snap), _snap_dim(height, floor.grid_size, snap=snap)
    return updated

def rotate_room(plan: CustomFloorPlan, building_id: str, floor_number: int, item_id: str, *, degrees: int = 90, absolute: bool = False) -> CustomFloorPlan:
    """Rotate a room item by a 90-degree increment or set an exact valid rotation."""
    updated, _, room = _clone_item(plan, building_id, floor_number, "rooms", "item_id", item_id, "room item_id")
    deg = _v_int(degrees, "degrees")
    if absolute:
        room.rotation = _v_int(deg, "rotation", allowed=VALID_ROTATIONS)
    elif deg % 90 != 0:
        raise ValueError(f"Rotation increment must be a multiple of 90 degrees, got {degrees!r}.")
    else:
        room.rotation = (room.rotation + deg) % 360
    return updated

def update_room_properties(
    plan: CustomFloorPlan, building_id: str, floor_number: int, item_id: str, *,
    name: str | None = None, capacity: int | None = None, room_type: str | None = None,
    linked_room_id: str | None | _UnsetType = _UNSET,
) -> CustomFloorPlan:
    """Update editable metadata on a room item; linked_room_id=None unlinks it."""
    updated, _, room = _clone_item(plan, building_id, floor_number, "rooms", "item_id", item_id, "room item_id")
    _apply_updates(room, [("name", name, lambda v: _v_str(v, "name")), ("capacity", capacity, lambda v: _v_int(v, "capacity", positive=True)), ("room_type", room_type, lambda v: _v_choice(v, ROOM_TYPES, "room_type"))])
    if not isinstance(linked_room_id, _UnsetType):
        room.linked_room_id = _v_opt_str(linked_room_id, "linked_room_id")
    return updated

def delete_room(plan: CustomFloorPlan, building_id: str, floor_number: int, item_id: str) -> CustomFloorPlan:
    """Delete a visual room item from a floor without touching any schedule."""
    return _delete_item(plan, building_id, floor_number, "rooms", "item_id", item_id, "room item_id")


def add_fixture(
    plan: CustomFloorPlan, building_id: str, floor_number: int, *, kind: str, label: str, x: float, y: float,
    width: float = 10.0, height: float = 4.0, rotation: int = 0, fixture_id: str | None = None, snap: bool = True,
) -> CustomFloorPlan:
    """Add an architectural fixture (corridor, entrance, stairs, elevator) to a floor."""
    return _add_item(plan, building_id, floor_number, "fixtures", "fixture_id", "FIX", fixture_id, "fixture_id", FloorFixtureItem, x, y, snap, {
        "kind": kind, "label": label, "width": width, "height": height, "rotation": rotation,
    })

def move_fixture(plan: CustomFloorPlan, building_id: str, floor_number: int, fixture_id: str, *, x: float, y: float, snap: bool = True) -> CustomFloorPlan:
    """Move an architectural fixture on a floor, optionally snapping to grid."""
    return _move_item(plan, building_id, floor_number, "fixtures", "fixture_id", fixture_id, "fixture_id", x, y, snap)

def update_fixture(
    plan: CustomFloorPlan, building_id: str, floor_number: int, fixture_id: str, *,
    kind: str | None = None, label: str | None = None, width: float | None = None,
    height: float | None = None, rotation: int | None = None, snap: bool = True,
) -> CustomFloorPlan:
    """Update properties or dimensions of a fixture on a deep copy of the plan."""
    updated, floor, fx = _clone_item(plan, building_id, floor_number, "fixtures", "fixture_id", fixture_id, "fixture_id")
    _apply_updates(fx, [
        ("kind", kind, lambda v: _v_choice(v, FIXTURE_KINDS, "fixture kind")), ("label", label, lambda v: _v_str(v, "label")),
        ("width", width, lambda v: _snap_dim(v, floor.grid_size, snap=snap)), ("height", height, lambda v: _snap_dim(v, floor.grid_size, snap=snap)),
        ("rotation", rotation, lambda v: _v_int(v, "rotation", allowed=VALID_ROTATIONS)),
    ])
    return updated

def delete_fixture(plan: CustomFloorPlan, building_id: str, floor_number: int, fixture_id: str) -> CustomFloorPlan:
    """Delete an architectural fixture from a floor on a deep copy of the plan."""
    return _delete_item(plan, building_id, floor_number, "fixtures", "fixture_id", fixture_id, "fixture_id")


def promote_room_to_working_schedule(
    plan: CustomFloorPlan, schedule: SemesterSchedule, building_id: str, floor_number: int, item_id: str,
) -> tuple[CustomFloorPlan, SemesterSchedule, Room]:
    """Explicitly promote a visual room into a deep copy of the working schedule."""
    updated_plan, floor, room_item = _clone_item(plan, building_id, floor_number, "rooms", "item_id", item_id, "room item_id")
    updated_schedule = copy.deepcopy(schedule)
    if room_item.linked_room_id is not None and any(r.room_id == room_item.linked_room_id for r in updated_schedule.rooms):
        raise ValueError(f"Room item {item_id!r} is already linked to schedule room {room_item.linked_room_id!r}.")
    new_room = Room(
        room_id=_next_promoted_room_id(updated_schedule, building_id, floor.floor_number, room_item),
        building=building_id, x=float(room_item.x), y=float(room_item.y),
        capacity=int(room_item.capacity), is_lab=(room_item.room_type == "lab"), floor=int(floor.floor_number),
    )
    updated_schedule.rooms.append(new_room)
    room_item.linked_room_id = new_room.room_id
    return updated_plan, updated_schedule, copy.deepcopy(new_room)


def _fresh_state(plan: CustomFloorPlan, log_msg: str) -> FloorPlanEditorState:
    base_copy = copy.deepcopy(plan)
    return FloorPlanEditorState(base_copy, copy.deepcopy(base_copy), change_log=[log_msg])

def create_editor_state(plan: CustomFloorPlan) -> FloorPlanEditorState:
    """Initialize an editor state with base/working copies and empty undo/redo stacks."""
    return _fresh_state(plan, f"Loaded custom floor plan '{plan.name}'.")

def apply_floorplan_edit(state: FloorPlanEditorState, updated_plan: CustomFloorPlan, note: str) -> FloorPlanEditorState:
    """Commit an edited floor plan, pushing prior plan to undo_stack and clearing redo_stack."""
    return FloorPlanEditorState(
        copy.deepcopy(state.base_plan), copy.deepcopy(updated_plan),
        [*copy.deepcopy(state.undo_stack), copy.deepcopy(state.plan)], [], [*state.change_log, str(note)],
    )

def _step_history(state: FloorPlanEditorState, *, undo: bool) -> FloorPlanEditorState:
    src = state.undo_stack if undo else state.redo_stack
    if not src:
        return copy.deepcopy(state)
    rem_src = copy.deepcopy(src[:-1])
    dst = [*copy.deepcopy(state.redo_stack if undo else state.undo_stack), copy.deepcopy(state.plan)]
    msg = "Undo: reverted last floor plan edit." if undo else "Redo: reapplied floor plan edit."
    return FloorPlanEditorState(copy.deepcopy(state.base_plan), copy.deepcopy(src[-1]), rem_src if undo else dst, dst if undo else rem_src, [*state.change_log, msg])

def undo_floorplan_edit(state: FloorPlanEditorState) -> FloorPlanEditorState:
    """Undo the last floor plan edit by popping undo_stack and pushing to redo_stack."""
    return _step_history(state, undo=True)

def redo_floorplan_edit(state: FloorPlanEditorState) -> FloorPlanEditorState:
    """Redo the last undone edit by popping redo_stack and pushing to undo_stack."""
    return _step_history(state, undo=False)

def reset_floorplan_editor(state: FloorPlanEditorState) -> FloorPlanEditorState:
    """Restore base_plan and clear undo and redo stacks."""
    return _fresh_state(state.base_plan, f"Reset custom floor plan '{state.base_plan.name}' to base layout.")


def save_custom_floorplan(plan: CustomFloorPlan, path: str | Path = DEFAULT_CUSTOM_FLOORPLAN_PATH) -> Path:
    """Persist a CustomFloorPlan to JSON atomically via temp file + replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp"
    try:
        tmp_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target

def load_custom_floorplan(path: str | Path = DEFAULT_CUSTOM_FLOORPLAN_PATH) -> CustomFloorPlan:
    """Load and validate a CustomFloorPlan from a JSON file."""
    return CustomFloorPlan.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _rotated_rect_path(x: float, y: float, width: float, height: float, rotation: int) -> tuple[str, float, float]:
    hw, hh = width / 2.0, height / 2.0
    cx, cy, rad = x + hw, y + hh, math.radians(rotation)
    ca, sa = math.cos(rad), math.sin(rad)
    pts = [(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca) for lx, ly in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    return " ".join(f"{'M' if i == 0 else 'L'} {px:.3f},{py:.3f}" for i, (px, py) in enumerate(pts)) + " Z", cx, cy

def build_preview_statuses(floor_layout: FloorLayout, schedule: SemesterSchedule | None, *, day: str = "Mon", hour: int = 8) -> dict[str, dict[str, Any]]:
    """Build per-room status overlay dictionary keyed by item_id for linked rooms."""
    if schedule is None or (snapshot := get_floor_plan_snapshot(schedule, day=day, hour=hour)).empty:
        return {}
    by_room = {str(r["room_id"]): r.to_dict() for _, r in snapshot.iterrows()}
    overlays: dict[str, dict[str, Any]] = {}
    for room in floor_layout.rooms:
        if room.linked_room_id and (snap := by_room.get(room.linked_room_id)) is not None:
            status = str(snap["status"])
            style = ROOM_STATUS_STYLES[status]
            overlays[room.item_id] = {
                "status": status, "label": style["label"], "color": style["color"], "fill": style["fill"],
                "enrolled_count": int(snap["enrolled_count"]), "capacity": int(snap["capacity"]),
                "course_ids": list(snap["course_ids"]), "details": str(snap["details"]),
            }
    return overlays

def _poly_shape(path: str, style: dict[str, str], selected: bool, base_w: float, dash: str | None = None) -> dict[str, Any]:
    line: dict[str, Any] = {"color": "#111827" if selected else style["color"], "width": 3.5 if selected else base_w}
    if dash is not None:
        line["dash"] = dash
    return dict(type="path", path=path, fillcolor=style["fill"], line=line, layer="below")

def _room_label_hover(room: FloorRoomItem, style: dict[str, str], ov: dict[str, Any] | None) -> tuple[str, str]:
    geom = f"Pos: ({room.x:.1f}, {room.y:.1f}) | Size: {room.width:.1f}x{room.height:.1f} | Rot: {room.rotation} deg"
    if ov is not None:
        courses = "/".join(ov["course_ids"]) if ov["course_ids"] else "Open"
        return (
            f"<b>{room.name}</b><br>{courses} ({ov['enrolled_count']}/{ov['capacity']})",
            f"<b>{room.name}</b> ({room.room_type.title()})<br>Linked Room: {room.linked_room_id}<br>"
            f"Status: {style['label']}<br>Occupancy: {ov['enrolled_count']}/{ov['capacity']}<br>{geom}<br>Details: {ov['details']}",
        )
    return (
        f"<b>{room.name}</b><br>{room.room_type} ({room.capacity})",
        f"<b>{room.name}</b> ({room.room_type.title()})<br>Link: {room.linked_room_id or 'Visual Only (unlinked)'}<br>Capacity: {room.capacity}<br>{geom}",
    )

def build_custom_floorplan_preview_figure(
    plan: CustomFloorPlan, *, building_id: str, floor_number: int,
    schedule: SemesterSchedule | None = None, day: str = "Mon", hour: int = 8,
    selected_item_id: str | None = None,
) -> go.Figure:
    """Render a 2D Plotly preview of a custom floor layout with optional schedule overlay."""
    building, floor = _find_building(plan, building_id), _find_floor(plan, building_id, floor_number)
    overlays = build_preview_statuses(floor, schedule, day=day, hour=hour)
    fig = go.Figure()
    suffix = f" | Live Overlay: {day} {int(hour):02d}:00-{int(hour) + 1:02d}:00" if schedule is not None else " | Visual Floor Plan Preview"
    shapes: list[dict[str, Any]] = [dict(type="rect", x0=0.0, y0=0.0, x1=floor.width, y1=floor.height, fillcolor="#FFFFFF", line=dict(color="#CBD5E1", width=1.5), layer="below")]

    fx_groups: dict[str, list[tuple[FloorFixtureItem, float, float]]] = {}
    for fx in floor.fixtures:
        path, cx, cy = _rotated_rect_path(fx.x, fx.y, fx.width, fx.height, fx.rotation)
        shapes.append(_poly_shape(path, FIXTURE_STYLES[fx.kind], selected_item_id == fx.fixture_id, 1.8))
        fx_groups.setdefault(fx.kind, []).append((fx, cx, cy))
    for kind in FIXTURE_KINDS:
        if not (items := fx_groups.get(kind)):
            continue
        style = FIXTURE_STYLES[kind]
        fig.add_trace(go.Scatter(
            x=[cx for _, cx, _ in items], y=[cy for _, _, cy in items], mode="text", name=f"Fixture: {style['label']}",
            text=[fx.label for fx, _, _ in items], textfont=dict(size=10, color=style["color"]),
            customdata=[fx.fixture_id for fx, _, _ in items], hoverinfo="text",
            hovertext=[f"<b>{fx.label}</b> ({style['label']})<br>ID: {fx.fixture_id}<br>Pos: ({fx.x:.1f}, {fx.y:.1f}) | Size: {fx.width:.1f}x{fx.height:.1f}<br>Rotation: {fx.rotation} deg" for fx, _, _ in items],
        ))

    room_groups: dict[str, list[tuple[FloorRoomItem, float, float, dict[str, Any] | None]]] = {}
    for room in floor.rooms:
        path, cx, cy = _rotated_rect_path(room.x, room.y, room.width, room.height, room.rotation)
        ov = overlays.get(room.item_id)
        skey = ov["status"] if ov is not None else "visual_only"
        shapes.append(_poly_shape(path, ROOM_STATUS_STYLES.get(skey, VISUAL_ONLY_STYLE), selected_item_id == room.item_id, 2.0, "solid" if room.linked_room_id else "dot"))
        room_groups.setdefault(skey, []).append((room, cx, cy, ov))
    for skey in (*STATUS_PRIORITY, "visual_only"):
        if not (entries := room_groups.get(skey)):
            continue
        style = ROOM_STATUS_STYLES.get(skey, VISUAL_ONLY_STYLE)
        pairs = [_room_label_hover(r, style, ov) for r, _, _, ov in entries]
        fig.add_trace(go.Scatter(
            x=[cx for _, cx, _, _ in entries], y=[cy for _, _, cy, _ in entries], mode="markers+text", name=style["label"],
            text=[p[0] for p in pairs], textposition="middle center", textfont=dict(size=10, color="#0F172A"),
            customdata=[r.item_id for r, _, _, _ in entries], hovertext=[p[1] for p in pairs], hoverinfo="text",
            marker=dict(size=10, color=style["color"], opacity=0.25, line=dict(color=style["color"], width=1)),
        ))

    if not floor.rooms and not floor.fixtures:
        fig.add_annotation(text=f"Empty canvas for {building.name} Floor {floor.floor_number}.", x=floor.width / 2.0, y=floor.height / 2.0, showarrow=False, font=dict(size=14, color="#64748B"))
    axis = dict(dtick=floor.grid_size if floor.grid_size > 0.0 else None, showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_layout(
        title=f"{building.name} - Floor {floor.floor_number}{suffix}", shapes=shapes,
        xaxis=dict(title="Canvas X", range=[-2.0, floor.width + 2.0], **axis),
        yaxis=dict(title="Canvas Y", range=[floor.height + 2.0, -2.0], scaleanchor="x", scaleratio=1, **axis),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=45, r=25, t=80, b=45), template="plotly_white", height=540,
    )
    return fig


def render_floorplan_canvas(
    *, floor_layout: FloorLayout, selected_id: str | None = None,
    preview_statuses: dict[str, dict[str, Any]] | None = None, key: str = "floorplan_canvas",
    dark_mode: bool = False, read_only: bool = False, palette_mode: str = "editor",
) -> dict[str, Any] | None:
    """Render the zero-dependency HTML/SVG floor plan canvas (editor drag-drop or read-only live map)."""
    global _FLOORPLAN_CANVAS_COMPONENT
    if _FLOORPLAN_CANVAS_COMPONENT is None:
        import streamlit.components.v1 as components

        _FLOORPLAN_CANVAS_COMPONENT = components.declare_component("floorplan_canvas", path=str(Path(__file__).resolve().parent / "components" / "floorplan_canvas"))
    result = _FLOORPLAN_CANVAS_COMPONENT(
        floor_layout=floor_layout.to_dict(), selected_id=selected_id,
        preview_statuses=preview_statuses or {}, dark_mode=bool(dark_mode),
        read_only=bool(read_only), palette_mode=str(palette_mode), key=key, default=None,
    )
    return result if isinstance(result, dict) else None

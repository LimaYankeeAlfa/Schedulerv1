from __future__ import annotations

import copy
from dataclasses import dataclass, field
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

VISUAL_ONLY_STYLE: dict[str, str] = {
    "color": "#475569",
    "fill": "#F1F5F9",
    "label": "Visual Only",
}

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


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    return int(value)


def _validate_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    return resolved


def _validate_positive_float(value: Any, field_name: str) -> float:
    resolved = _validate_finite_float(value, field_name)
    if resolved <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {value!r}.")
    return resolved


def _validate_non_negative_float(value: Any, field_name: str) -> float:
    resolved = _validate_finite_float(value, field_name)
    if resolved < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {value!r}.")
    return resolved


def _validate_rotation(rotation: Any) -> int:
    resolved = _validate_int(rotation, "rotation")
    if resolved not in VALID_ROTATIONS:
        raise ValueError(
            f"Invalid rotation {rotation!r}; expected one of {VALID_ROTATIONS}."
        )
    return resolved


def _validate_room_type(room_type: Any) -> str:
    if not isinstance(room_type, str) or room_type not in ROOM_TYPES:
        raise ValueError(
            f"Invalid room_type {room_type!r}; expected one of {ROOM_TYPES}."
        )
    return room_type


def _validate_fixture_kind(kind: Any) -> str:
    if not isinstance(kind, str) or kind not in FIXTURE_KINDS:
        raise ValueError(
            f"Invalid fixture kind {kind!r}; expected one of {FIXTURE_KINDS}."
        )
    return kind


def _validate_capacity(capacity: Any) -> int:
    resolved = _validate_int(capacity, "capacity")
    if resolved <= 0:
        raise ValueError(f"capacity must be > 0, got {capacity!r}.")
    return resolved


def _validate_optional_linked_room_id(linked_room_id: Any) -> str | None:
    if linked_room_id is None:
        return None
    return _validate_non_empty_str(linked_room_id, "linked_room_id")


def snap_to_grid(value: float, grid_size: float) -> float:
    """Snap value to grid_size when grid_size > 0, otherwise round to 2 decimals."""
    numeric_value = _validate_finite_float(value, "value")
    numeric_grid = _validate_finite_float(grid_size, "grid_size")
    if numeric_grid > 0.0:
        snapped = round(round(numeric_value / numeric_grid) * numeric_grid, 2)
    else:
        snapped = round(numeric_value, 2)
    return 0.0 if snapped == 0.0 else snapped


def _snap_dimension(value: float, grid_size: float, *, snap: bool) -> float:
    resolved = _validate_positive_float(value, "dimension")
    if not snap:
        return round(resolved, 2)
    snapped = snap_to_grid(resolved, grid_size)
    min_step = grid_size if grid_size > 0.0 else 1.0
    return max(min_step, snapped)


@dataclass
class FloorRoomItem:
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "name": self.name,
            "x": float(self.x),
            "y": float(self.y),
            "width": float(self.width),
            "height": float(self.height),
            "rotation": int(self.rotation),
            "capacity": int(self.capacity),
            "room_type": self.room_type,
            "linked_room_id": self.linked_room_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FloorRoomItem:
        return cls(
            item_id=_validate_non_empty_str(data["item_id"], "item_id"),
            name=_validate_non_empty_str(data["name"], "name"),
            x=_validate_finite_float(data["x"], "x"),
            y=_validate_finite_float(data["y"], "y"),
            width=_validate_positive_float(data.get("width", 12.0), "width"),
            height=_validate_positive_float(data.get("height", 8.0), "height"),
            rotation=_validate_rotation(data.get("rotation", 0)),
            capacity=_validate_capacity(data.get("capacity", 30)),
            room_type=_validate_room_type(data.get("room_type", "lecture")),
            linked_room_id=_validate_optional_linked_room_id(
                data.get("linked_room_id")
            ),
        )


@dataclass
class FloorFixtureItem:
    fixture_id: str
    kind: str
    label: str
    x: float
    y: float
    width: float = 10.0
    height: float = 4.0
    rotation: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "kind": self.kind,
            "label": self.label,
            "x": float(self.x),
            "y": float(self.y),
            "width": float(self.width),
            "height": float(self.height),
            "rotation": int(self.rotation),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FloorFixtureItem:
        return cls(
            fixture_id=_validate_non_empty_str(data["fixture_id"], "fixture_id"),
            kind=_validate_fixture_kind(data["kind"]),
            label=_validate_non_empty_str(data["label"], "label"),
            x=_validate_finite_float(data["x"], "x"),
            y=_validate_finite_float(data["y"], "y"),
            width=_validate_positive_float(data.get("width", 10.0), "width"),
            height=_validate_positive_float(data.get("height", 4.0), "height"),
            rotation=_validate_rotation(data.get("rotation", 0)),
        )


@dataclass
class FloorLayout:
    floor_number: int
    width: float = 120.0
    height: float = 80.0
    grid_size: float = 5.0
    rooms: list[FloorRoomItem] = field(default_factory=list)
    fixtures: list[FloorFixtureItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "floor_number": int(self.floor_number),
            "width": float(self.width),
            "height": float(self.height),
            "grid_size": float(self.grid_size),
            "rooms": [room.to_dict() for room in self.rooms],
            "fixtures": [fixture.to_dict() for fixture in self.fixtures],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FloorLayout:
        return cls(
            floor_number=_validate_int(data["floor_number"], "floor_number"),
            width=_validate_positive_float(data.get("width", 120.0), "width"),
            height=_validate_positive_float(data.get("height", 80.0), "height"),
            grid_size=_validate_non_negative_float(
                data.get("grid_size", 5.0), "grid_size"
            ),
            rooms=[FloorRoomItem.from_dict(r) for r in data.get("rooms", [])],
            fixtures=[
                FloorFixtureItem.from_dict(f) for f in data.get("fixtures", [])
            ],
        )


@dataclass
class BuildingLayout:
    building_id: str
    name: str
    floors: list[FloorLayout] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "building_id": self.building_id,
            "name": self.name,
            "floors": [floor.to_dict() for floor in self.floors],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuildingLayout:
        building_id = _validate_non_empty_str(data["building_id"], "building_id")
        name = _validate_non_empty_str(data.get("name", building_id), "name")
        return cls(
            building_id=building_id,
            name=name,
            floors=[FloorLayout.from_dict(fl) for fl in data.get("floors", [])],
        )


@dataclass
class CustomFloorPlan:
    name: str = "Campus Custom Floor Plan"
    buildings: list[BuildingLayout] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "buildings": [building.to_dict() for building in self.buildings],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomFloorPlan:
        return cls(
            name=_validate_non_empty_str(
                data.get("name", "Campus Custom Floor Plan"), "name"
            ),
            buildings=[
                BuildingLayout.from_dict(b) for b in data.get("buildings", [])
            ],
        )


@dataclass
class FloorPlanEditorState:
    base_plan: CustomFloorPlan
    plan: CustomFloorPlan
    undo_stack: list[CustomFloorPlan] = field(default_factory=list)
    redo_stack: list[CustomFloorPlan] = field(default_factory=list)
    change_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_plan": self.base_plan.to_dict(),
            "plan": self.plan.to_dict(),
            "undo_stack": [p.to_dict() for p in self.undo_stack],
            "redo_stack": [p.to_dict() for p in self.redo_stack],
            "change_log": list(self.change_log),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FloorPlanEditorState:
        return cls(
            base_plan=CustomFloorPlan.from_dict(data["base_plan"]),
            plan=CustomFloorPlan.from_dict(data["plan"]),
            undo_stack=[
                CustomFloorPlan.from_dict(p) for p in data.get("undo_stack", [])
            ],
            redo_stack=[
                CustomFloorPlan.from_dict(p) for p in data.get("redo_stack", [])
            ],
            change_log=[str(entry) for entry in data.get("change_log", [])],
        )


def _find_building(plan: CustomFloorPlan, building_id: str) -> BuildingLayout:
    for building in plan.buildings:
        if building.building_id == building_id:
            return building
    raise ValueError(f"Unknown building_id: {building_id!r}.")


def _find_floor(
    plan: CustomFloorPlan, building_id: str, floor_number: int
) -> FloorLayout:
    resolved_floor = _validate_int(floor_number, "floor_number")
    building = _find_building(plan, building_id)
    for floor in building.floors:
        if int(floor.floor_number) == resolved_floor:
            return floor
    raise ValueError(
        f"Unknown floor {resolved_floor} in building {building_id!r}."
    )


def _find_room_item(floor: FloorLayout, item_id: str) -> FloorRoomItem:
    for room in floor.rooms:
        if room.item_id == item_id:
            return room
    raise ValueError(
        f"Unknown room item_id {item_id!r} on floor {floor.floor_number}."
    )


def _find_fixture_item(floor: FloorLayout, fixture_id: str) -> FloorFixtureItem:
    for fixture in floor.fixtures:
        if fixture.fixture_id == fixture_id:
            return fixture
    raise ValueError(
        f"Unknown fixture_id {fixture_id!r} on floor {floor.floor_number}."
    )


def _all_room_item_ids(plan: CustomFloorPlan) -> set[str]:
    return {
        room.item_id
        for building in plan.buildings
        for floor in building.floors
        for room in floor.rooms
    }


def _all_fixture_ids(plan: CustomFloorPlan) -> set[str]:
    return {
        fixture.fixture_id
        for building in plan.buildings
        for floor in building.floors
        for fixture in floor.fixtures
    }


def _next_id(prefix: str, existing: set[str]) -> str:
    idx = len(existing) + 1
    while True:
        candidate = f"{prefix}-{idx:03d}"
        if candidate not in existing:
            return candidate
        idx += 1


def _next_promoted_room_id(
    schedule: SemesterSchedule,
    building_id: str,
    floor_number: int,
    room_item: FloorRoomItem,
) -> str:
    existing = {room.room_id for room in schedule.rooms}
    if room_item.linked_room_id and room_item.linked_room_id not in existing:
        return room_item.linked_room_id

    cleaned_name = re.sub(r"[^A-Za-z0-9_-]+", "-", room_item.name.strip()).strip("-")
    if cleaned_name and cleaned_name not in existing:
        return cleaned_name

    base = cleaned_name or f"{building_id}-F{floor_number}"
    idx = 1
    while True:
        candidate = f"{base}-{idx:02d}"
        if candidate not in existing:
            return candidate
        idx += 1


def seed_floorplan_from_schedule(
    schedule: SemesterSchedule,
    *,
    grid_size: float = 5.0,
) -> CustomFloorPlan:
    """Create an independent CustomFloorPlan seeded from a schedule without mutating it."""
    valid_grid = _validate_non_negative_float(grid_size, "grid_size")
    canvas_width = 120.0
    canvas_height = 80.0
    room_width = 12.0
    room_height = 8.0

    grouped: dict[str, dict[int, list[Room]]] = {}
    for room in schedule.rooms:
        grouped.setdefault(room.building, {}).setdefault(int(room.floor), []).append(room)

    buildings: list[BuildingLayout] = []
    for building_id in sorted(grouped):
        floor_layouts: list[FloorLayout] = []
        for floor_number in sorted(grouped[building_id]):
            floor_rooms = sorted(
                grouped[building_id][floor_number],
                key=lambda r: (float(r.y), float(r.x), r.room_id),
            )
            min_x = min(float(r.x) for r in floor_rooms)
            max_x = max(float(r.x) for r in floor_rooms)
            min_y = min(float(r.y) for r in floor_rooms)
            max_y = max(float(r.y) for r in floor_rooms)

            span_x = max_x - min_x
            span_y = max_y - min_y
            margin_x = 15.0
            margin_y = 10.0
            usable_w = canvas_width - 2.0 * margin_x - room_width
            usable_h = 44.0 - margin_y

            scale_x = min(1.5, usable_w / span_x) if span_x > 0.0 else 1.0
            scale_y = min(1.5, usable_h / span_y) if span_y > 0.0 else 1.0

            placed_rooms: list[FloorRoomItem] = []
            occupied_positions: set[tuple[float, float]] = set()
            for room in floor_rooms:
                if span_x > 0.0:
                    raw_x = margin_x + (float(room.x) - min_x) * scale_x
                else:
                    raw_x = (canvas_width - room_width) / 2.0

                if span_y > 0.0:
                    raw_y = margin_y + (float(room.y) - min_y) * scale_y
                else:
                    raw_y = 15.0

                snapped_x = snap_to_grid(raw_x, valid_grid)
                snapped_y = snap_to_grid(raw_y, valid_grid)
                snapped_x = min(max(0.0, snapped_x), canvas_width - room_width)
                snapped_y = min(max(0.0, snapped_y), 46.0)

                step = valid_grid if valid_grid > 0.0 else 5.0
                while (snapped_x, snapped_y) in occupied_positions:
                    snapped_x = snap_to_grid(snapped_x + max(room_width + 3.0, step), valid_grid)
                    if snapped_x > canvas_width - room_width:
                        snapped_x = snap_to_grid(margin_x, valid_grid)
                        snapped_y = snap_to_grid(snapped_y + max(room_height + 2.0, step), valid_grid)
                occupied_positions.add((snapped_x, snapped_y))

                placed_rooms.append(
                    FloorRoomItem(
                        item_id=f"ROOM-{room.room_id}",
                        name=room.room_id,
                        x=snapped_x,
                        y=snapped_y,
                        width=room_width,
                        height=room_height,
                        rotation=0,
                        capacity=int(room.capacity),
                        room_type="lab" if room.is_lab else "lecture",
                        linked_room_id=room.room_id,
                    )
                )

            corridor_fixture = FloorFixtureItem(
                fixture_id=f"FIX-{building_id}-F{floor_number}-CORRIDOR",
                kind="corridor",
                label="Main Corridor",
                x=snap_to_grid(10.0, valid_grid),
                y=snap_to_grid(58.0, valid_grid),
                width=100.0,
                height=6.0,
                rotation=0,
            )
            entrance_fixture = FloorFixtureItem(
                fixture_id=f"FIX-{building_id}-F{floor_number}-ENTRANCE",
                kind="entrance",
                label="Main Entrance",
                x=snap_to_grid(52.0, valid_grid),
                y=snap_to_grid(70.0, valid_grid),
                width=16.0,
                height=5.0,
                rotation=0,
            )

            floor_layouts.append(
                FloorLayout(
                    floor_number=floor_number,
                    width=canvas_width,
                    height=canvas_height,
                    grid_size=valid_grid,
                    rooms=placed_rooms,
                    fixtures=[corridor_fixture, entrance_fixture],
                )
            )

        buildings.append(
            BuildingLayout(
                building_id=building_id,
                name=building_id,
                floors=floor_layouts,
            )
        )

    return CustomFloorPlan(
        name=f"Semester {schedule.semester_id} Custom Floor Plan",
        buildings=buildings,
    )


def create_building(
    plan: CustomFloorPlan,
    *,
    building_id: str,
    name: str | None = None,
) -> CustomFloorPlan:
    """Create a new building on a deep copy of the custom floor plan."""
    updated = copy.deepcopy(plan)
    resolved_id = _validate_non_empty_str(building_id, "building_id")
    if any(b.building_id == resolved_id for b in updated.buildings):
        raise ValueError(f"Duplicate building_id: {resolved_id!r}.")
    resolved_name = (
        resolved_id if name is None else _validate_non_empty_str(name, "name")
    )
    updated.buildings.append(
        BuildingLayout(building_id=resolved_id, name=resolved_name, floors=[])
    )
    return updated


def rename_building(
    plan: CustomFloorPlan,
    building_id: str,
    name: str,
) -> CustomFloorPlan:
    """Rename an existing building on a deep copy of the custom floor plan."""
    updated = copy.deepcopy(plan)
    building = _find_building(updated, building_id)
    building.name = _validate_non_empty_str(name, "name")
    return updated


def delete_building(
    plan: CustomFloorPlan,
    building_id: str,
) -> CustomFloorPlan:
    """Delete a building from a deep copy of the custom floor plan."""
    updated = copy.deepcopy(plan)
    _find_building(updated, building_id)
    updated.buildings = [
        b for b in updated.buildings if b.building_id != building_id
    ]
    return updated


def create_floor(
    plan: CustomFloorPlan,
    building_id: str,
    *,
    floor_number: int,
    width: float = 120.0,
    height: float = 80.0,
    grid_size: float = 5.0,
) -> CustomFloorPlan:
    """Add a new floor canvas to a building on a deep copy of the plan."""
    updated = copy.deepcopy(plan)
    building = _find_building(updated, building_id)
    resolved_floor = _validate_int(floor_number, "floor_number")
    if any(int(fl.floor_number) == resolved_floor for fl in building.floors):
        raise ValueError(
            f"Duplicate floor {resolved_floor} in building {building_id!r}."
        )
    floor = FloorLayout(
        floor_number=resolved_floor,
        width=_validate_positive_float(width, "width"),
        height=_validate_positive_float(height, "height"),
        grid_size=_validate_non_negative_float(grid_size, "grid_size"),
        rooms=[],
        fixtures=[],
    )
    building.floors.append(floor)
    building.floors.sort(key=lambda fl: int(fl.floor_number))
    return updated


def update_floor(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    *,
    width: float | None = None,
    height: float | None = None,
    grid_size: float | None = None,
) -> CustomFloorPlan:
    """Update dimensions or grid_size of a floor on a deep copy of the plan."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    if width is not None:
        floor.width = _validate_positive_float(width, "width")
    if height is not None:
        floor.height = _validate_positive_float(height, "height")
    if grid_size is not None:
        floor.grid_size = _validate_non_negative_float(grid_size, "grid_size")
    return updated


def delete_floor(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
) -> CustomFloorPlan:
    """Delete a floor from a building on a deep copy of the plan."""
    updated = copy.deepcopy(plan)
    building = _find_building(updated, building_id)
    resolved_floor = _validate_int(floor_number, "floor_number")
    _find_floor(updated, building_id, resolved_floor)
    building.floors = [
        fl for fl in building.floors if int(fl.floor_number) != resolved_floor
    ]
    return updated


def add_room(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    *,
    name: str,
    x: float,
    y: float,
    width: float = 12.0,
    height: float = 8.0,
    rotation: int = 0,
    capacity: int = 30,
    room_type: str = "lecture",
    linked_room_id: str | None = None,
    item_id: str | None = None,
    snap: bool = True,
) -> CustomFloorPlan:
    """Add a visual room item to a floor on a deep copy of the plan."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)

    existing_ids = _all_room_item_ids(updated)
    if item_id is None:
        resolved_id = _next_id("ROOM", existing_ids)
    else:
        resolved_id = _validate_non_empty_str(item_id, "item_id")
        if resolved_id in existing_ids:
            raise ValueError(f"Duplicate room item_id: {resolved_id!r}.")

    resolved_name = _validate_non_empty_str(name, "name")
    raw_x = _validate_finite_float(x, "x")
    raw_y = _validate_finite_float(y, "y")
    resolved_x = snap_to_grid(raw_x, floor.grid_size) if snap else round(raw_x, 2)
    resolved_y = snap_to_grid(raw_y, floor.grid_size) if snap else round(raw_y, 2)
    resolved_width = _validate_positive_float(width, "width")
    resolved_height = _validate_positive_float(height, "height")
    resolved_rotation = _validate_rotation(rotation)
    resolved_capacity = _validate_capacity(capacity)
    resolved_type = _validate_room_type(room_type)
    resolved_linked = _validate_optional_linked_room_id(linked_room_id)

    floor.rooms.append(
        FloorRoomItem(
            item_id=resolved_id,
            name=resolved_name,
            x=resolved_x,
            y=resolved_y,
            width=resolved_width,
            height=resolved_height,
            rotation=resolved_rotation,
            capacity=resolved_capacity,
            room_type=resolved_type,
            linked_room_id=resolved_linked,
        )
    )
    return updated


def move_room(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    item_id: str,
    *,
    x: float,
    y: float,
    snap: bool = True,
) -> CustomFloorPlan:
    """Move a room item on a floor, optionally snapping to the floor grid."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    room = _find_room_item(floor, item_id)
    raw_x = _validate_finite_float(x, "x")
    raw_y = _validate_finite_float(y, "y")
    room.x = snap_to_grid(raw_x, floor.grid_size) if snap else round(raw_x, 2)
    room.y = snap_to_grid(raw_y, floor.grid_size) if snap else round(raw_y, 2)
    return updated


def resize_room(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    item_id: str,
    *,
    width: float,
    height: float,
    snap: bool = True,
) -> CustomFloorPlan:
    """Resize a room item on a floor, optionally snapping dimensions to grid."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    room = _find_room_item(floor, item_id)
    room.width = _snap_dimension(width, floor.grid_size, snap=snap)
    room.height = _snap_dimension(height, floor.grid_size, snap=snap)
    return updated


def rotate_room(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    item_id: str,
    *,
    degrees: int = 90,
    absolute: bool = False,
) -> CustomFloorPlan:
    """Rotate a room item by a 90-degree increment or set an exact valid rotation."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    room = _find_room_item(floor, item_id)
    resolved_degrees = _validate_int(degrees, "degrees")
    if absolute:
        room.rotation = _validate_rotation(resolved_degrees)
    else:
        if resolved_degrees % 90 != 0:
            raise ValueError(
                f"Rotation increment must be a multiple of 90 degrees, got {degrees!r}."
            )
        room.rotation = (room.rotation + resolved_degrees) % 360
    return updated


def update_room_properties(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    item_id: str,
    *,
    name: str | None = None,
    capacity: int | None = None,
    room_type: str | None = None,
    linked_room_id: str | None | _UnsetType = _UNSET,
) -> CustomFloorPlan:
    """Update editable metadata on a room item; linked_room_id=None unlinks it."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    room = _find_room_item(floor, item_id)
    if name is not None:
        room.name = _validate_non_empty_str(name, "name")
    if capacity is not None:
        room.capacity = _validate_capacity(capacity)
    if room_type is not None:
        room.room_type = _validate_room_type(room_type)
    if not isinstance(linked_room_id, _UnsetType):
        room.linked_room_id = _validate_optional_linked_room_id(linked_room_id)
    return updated


def delete_room(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    item_id: str,
) -> CustomFloorPlan:
    """Delete a visual room item from a floor without touching any schedule."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    _find_room_item(floor, item_id)
    floor.rooms = [room for room in floor.rooms if room.item_id != item_id]
    return updated


def add_fixture(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    *,
    kind: str,
    label: str,
    x: float,
    y: float,
    width: float = 10.0,
    height: float = 4.0,
    rotation: int = 0,
    fixture_id: str | None = None,
    snap: bool = True,
) -> CustomFloorPlan:
    """Add an architectural fixture (corridor, entrance, stairs, elevator) to a floor."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)

    existing_ids = _all_fixture_ids(updated)
    if fixture_id is None:
        resolved_id = _next_id("FIX", existing_ids)
    else:
        resolved_id = _validate_non_empty_str(fixture_id, "fixture_id")
        if resolved_id in existing_ids:
            raise ValueError(f"Duplicate fixture_id: {resolved_id!r}.")

    resolved_kind = _validate_fixture_kind(kind)
    resolved_label = _validate_non_empty_str(label, "label")
    raw_x = _validate_finite_float(x, "x")
    raw_y = _validate_finite_float(y, "y")
    resolved_x = snap_to_grid(raw_x, floor.grid_size) if snap else round(raw_x, 2)
    resolved_y = snap_to_grid(raw_y, floor.grid_size) if snap else round(raw_y, 2)
    resolved_width = _validate_positive_float(width, "width")
    resolved_height = _validate_positive_float(height, "height")
    resolved_rotation = _validate_rotation(rotation)

    floor.fixtures.append(
        FloorFixtureItem(
            fixture_id=resolved_id,
            kind=resolved_kind,
            label=resolved_label,
            x=resolved_x,
            y=resolved_y,
            width=resolved_width,
            height=resolved_height,
            rotation=resolved_rotation,
        )
    )
    return updated


def move_fixture(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    fixture_id: str,
    *,
    x: float,
    y: float,
    snap: bool = True,
) -> CustomFloorPlan:
    """Move an architectural fixture on a floor, optionally snapping to grid."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    fixture = _find_fixture_item(floor, fixture_id)
    raw_x = _validate_finite_float(x, "x")
    raw_y = _validate_finite_float(y, "y")
    fixture.x = snap_to_grid(raw_x, floor.grid_size) if snap else round(raw_x, 2)
    fixture.y = snap_to_grid(raw_y, floor.grid_size) if snap else round(raw_y, 2)
    return updated


def update_fixture(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    fixture_id: str,
    *,
    kind: str | None = None,
    label: str | None = None,
    width: float | None = None,
    height: float | None = None,
    rotation: int | None = None,
    snap: bool = True,
) -> CustomFloorPlan:
    """Update properties or dimensions of a fixture on a deep copy of the plan."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    fixture = _find_fixture_item(floor, fixture_id)
    if kind is not None:
        fixture.kind = _validate_fixture_kind(kind)
    if label is not None:
        fixture.label = _validate_non_empty_str(label, "label")
    if width is not None:
        fixture.width = _snap_dimension(width, floor.grid_size, snap=snap)
    if height is not None:
        fixture.height = _snap_dimension(height, floor.grid_size, snap=snap)
    if rotation is not None:
        fixture.rotation = _validate_rotation(rotation)
    return updated


def delete_fixture(
    plan: CustomFloorPlan,
    building_id: str,
    floor_number: int,
    fixture_id: str,
) -> CustomFloorPlan:
    """Delete an architectural fixture from a floor on a deep copy of the plan."""
    updated = copy.deepcopy(plan)
    floor = _find_floor(updated, building_id, floor_number)
    _find_fixture_item(floor, fixture_id)
    floor.fixtures = [
        fixture for fixture in floor.fixtures if fixture.fixture_id != fixture_id
    ]
    return updated


def promote_room_to_working_schedule(
    plan: CustomFloorPlan,
    schedule: SemesterSchedule,
    building_id: str,
    floor_number: int,
    item_id: str,
) -> tuple[CustomFloorPlan, SemesterSchedule, Room]:
    """Explicitly promote a visual room into a deep copy of the working schedule."""
    updated_plan = copy.deepcopy(plan)
    updated_schedule = copy.deepcopy(schedule)
    floor = _find_floor(updated_plan, building_id, floor_number)
    room_item = _find_room_item(floor, item_id)

    existing_room_ids = {room.room_id for room in updated_schedule.rooms}
    if room_item.linked_room_id is not None and room_item.linked_room_id in existing_room_ids:
        raise ValueError(
            f"Room item {item_id!r} is already linked to schedule room "
            f"{room_item.linked_room_id!r}."
        )

    new_room_id = _next_promoted_room_id(
        updated_schedule, building_id, floor.floor_number, room_item
    )
    new_room = Room(
        room_id=new_room_id,
        building=building_id,
        x=float(room_item.x),
        y=float(room_item.y),
        capacity=int(room_item.capacity),
        is_lab=(room_item.room_type == "lab"),
        floor=int(floor.floor_number),
    )
    updated_schedule.rooms.append(new_room)
    room_item.linked_room_id = new_room.room_id
    return updated_plan, updated_schedule, copy.deepcopy(new_room)


def create_editor_state(plan: CustomFloorPlan) -> FloorPlanEditorState:
    """Initialize an editor state with base/working copies and empty undo/redo stacks."""
    base_copy = copy.deepcopy(plan)
    return FloorPlanEditorState(
        base_plan=base_copy,
        plan=copy.deepcopy(base_copy),
        undo_stack=[],
        redo_stack=[],
        change_log=[f"Loaded custom floor plan '{base_copy.name}'."],
    )


def apply_floorplan_edit(
    state: FloorPlanEditorState,
    updated_plan: CustomFloorPlan,
    note: str,
) -> FloorPlanEditorState:
    """Commit an edited floor plan, pushing prior plan to undo_stack and clearing redo_stack."""
    return FloorPlanEditorState(
        base_plan=copy.deepcopy(state.base_plan),
        plan=copy.deepcopy(updated_plan),
        undo_stack=[*copy.deepcopy(state.undo_stack), copy.deepcopy(state.plan)],
        redo_stack=[],
        change_log=[*state.change_log, str(note)],
    )


def undo_floorplan_edit(state: FloorPlanEditorState) -> FloorPlanEditorState:
    """Undo the last floor plan edit by popping undo_stack and pushing to redo_stack."""
    if not state.undo_stack:
        return copy.deepcopy(state)
    previous_plan = copy.deepcopy(state.undo_stack[-1])
    remaining_undo = copy.deepcopy(state.undo_stack[:-1])
    next_redo = [*copy.deepcopy(state.redo_stack), copy.deepcopy(state.plan)]
    return FloorPlanEditorState(
        base_plan=copy.deepcopy(state.base_plan),
        plan=previous_plan,
        undo_stack=remaining_undo,
        redo_stack=next_redo,
        change_log=[*state.change_log, "Undo: reverted last floor plan edit."],
    )


def redo_floorplan_edit(state: FloorPlanEditorState) -> FloorPlanEditorState:
    """Redo the last undone edit by popping redo_stack and pushing to undo_stack."""
    if not state.redo_stack:
        return copy.deepcopy(state)
    restored_plan = copy.deepcopy(state.redo_stack[-1])
    remaining_redo = copy.deepcopy(state.redo_stack[:-1])
    next_undo = [*copy.deepcopy(state.undo_stack), copy.deepcopy(state.plan)]
    return FloorPlanEditorState(
        base_plan=copy.deepcopy(state.base_plan),
        plan=restored_plan,
        undo_stack=next_undo,
        redo_stack=remaining_redo,
        change_log=[*state.change_log, "Redo: reapplied floor plan edit."],
    )


def reset_floorplan_editor(state: FloorPlanEditorState) -> FloorPlanEditorState:
    """Restore base_plan and clear undo and redo stacks."""
    base_copy = copy.deepcopy(state.base_plan)
    return FloorPlanEditorState(
        base_plan=base_copy,
        plan=copy.deepcopy(base_copy),
        undo_stack=[],
        redo_stack=[],
        change_log=[f"Reset custom floor plan '{base_copy.name}' to base layout."],
    )


def save_custom_floorplan(
    plan: CustomFloorPlan,
    path: str | Path = DEFAULT_CUSTOM_FLOORPLAN_PATH,
) -> Path:
    """Persist a CustomFloorPlan to JSON atomically via temp file + replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(plan.to_dict(), indent=2) + "\n"
    tmp_path = target.parent / f".{target.name}.tmp"
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def load_custom_floorplan(
    path: str | Path = DEFAULT_CUSTOM_FLOORPLAN_PATH,
) -> CustomFloorPlan:
    """Load and validate a CustomFloorPlan from a JSON file."""
    src_path = Path(path)
    payload = json.loads(src_path.read_text(encoding="utf-8"))
    return CustomFloorPlan.from_dict(payload)


def _rotated_rect_path(
    x: float, y: float, width: float, height: float, rotation: int
) -> tuple[str, float, float]:
    cx = x + width / 2.0
    cy = y + height / 2.0
    rad = math.radians(rotation)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    hw = width / 2.0
    hh = height / 2.0
    local_corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    pts = [
        (cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a)
        for lx, ly in local_corners
    ]
    path = (
        f"M {pts[0][0]:.3f},{pts[0][1]:.3f} "
        f"L {pts[1][0]:.3f},{pts[1][1]:.3f} "
        f"L {pts[2][0]:.3f},{pts[2][1]:.3f} "
        f"L {pts[3][0]:.3f},{pts[3][1]:.3f} Z"
    )
    return path, cx, cy


def build_preview_statuses(
    floor_layout: FloorLayout,
    schedule: SemesterSchedule | None,
    *,
    day: str = "Mon",
    hour: int = 8,
) -> dict[str, dict[str, Any]]:
    """Build per-room status overlay dictionary keyed by item_id for linked rooms."""
    if schedule is None:
        return {}
    snapshot = get_floor_plan_snapshot(schedule, day=day, hour=hour)
    if snapshot.empty:
        return {}
    by_room_id = {
        str(row["room_id"]): row.to_dict() for _, row in snapshot.iterrows()
    }
    overlays: dict[str, dict[str, Any]] = {}
    for room in floor_layout.rooms:
        if room.linked_room_id and room.linked_room_id in by_room_id:
            snap_row = by_room_id[room.linked_room_id]
            status = str(snap_row["status"])
            style = ROOM_STATUS_STYLES[status]
            overlays[room.item_id] = {
                "status": status,
                "label": style["label"],
                "color": style["color"],
                "fill": style["fill"],
                "enrolled_count": int(snap_row["enrolled_count"]),
                "capacity": int(snap_row["capacity"]),
                "course_ids": list(snap_row["course_ids"]),
                "details": str(snap_row["details"]),
            }
    return overlays


def build_custom_floorplan_preview_figure(
    plan: CustomFloorPlan,
    *,
    building_id: str,
    floor_number: int,
    schedule: SemesterSchedule | None = None,
    day: str = "Mon",
    hour: int = 8,
    selected_item_id: str | None = None,
) -> go.Figure:
    """Render a 2D Plotly preview of a custom floor layout with optional schedule overlay."""
    building = _find_building(plan, building_id)
    floor = _find_floor(plan, building_id, floor_number)
    overlays = build_preview_statuses(floor, schedule, day=day, hour=hour)

    fig = go.Figure()
    title_suffix = (
        f" | Live Overlay: {day} {int(hour):02d}:00-{int(hour) + 1:02d}:00"
        if schedule is not None
        else " | Visual Floor Plan Preview"
    )
    title = f"{building.name} - Floor {floor.floor_number}{title_suffix}"

    shapes: list[dict[str, Any]] = [
        dict(
            type="rect",
            x0=0.0,
            y0=0.0,
            x1=floor.width,
            y1=floor.height,
            fillcolor="#FFFFFF",
            line=dict(color="#CBD5E1", width=1.5),
            layer="below",
        )
    ]

    fixture_groups: dict[str, list[tuple[FloorFixtureItem, float, float]]] = {}
    for fixture in floor.fixtures:
        path, cx, cy = _rotated_rect_path(
            fixture.x, fixture.y, fixture.width, fixture.height, fixture.rotation
        )
        style = FIXTURE_STYLES[fixture.kind]
        is_selected = selected_item_id is not None and fixture.fixture_id == selected_item_id
        shapes.append(
            dict(
                type="path",
                path=path,
                fillcolor=style["fill"],
                line=dict(
                    color="#111827" if is_selected else style["color"],
                    width=3.5 if is_selected else 1.8,
                ),
                layer="below",
            )
        )
        fixture_groups.setdefault(fixture.kind, []).append((fixture, cx, cy))

    for kind in FIXTURE_KINDS:
        items = fixture_groups.get(kind)
        if not items:
            continue
        style = FIXTURE_STYLES[kind]
        fig.add_trace(
            go.Scatter(
                x=[cx for _, cx, _ in items],
                y=[cy for _, _, cy in items],
                mode="text",
                name=f"Fixture: {style['label']}",
                text=[f"{fx.label}" for fx, _, _ in items],
                textfont=dict(size=10, color=style["color"]),
                customdata=[fx.fixture_id for fx, _, _ in items],
                hovertext=[
                    (
                        f"<b>{fx.label}</b> ({style['label']})<br>"
                        f"ID: {fx.fixture_id}<br>"
                        f"Pos: ({fx.x:.1f}, {fx.y:.1f}) | Size: {fx.width:.1f}x{fx.height:.1f}<br>"
                        f"Rotation: {fx.rotation} deg"
                    )
                    for fx, _, _ in items
                ],
                hoverinfo="text",
            )
        )

    room_groups: dict[str, list[tuple[FloorRoomItem, float, float, dict[str, Any] | None]]] = {}
    for room in floor.rooms:
        path, cx, cy = _rotated_rect_path(
            room.x, room.y, room.width, room.height, room.rotation
        )
        overlay = overlays.get(room.item_id)
        status_key = overlay["status"] if overlay is not None else "visual_only"
        style = (
            ROOM_STATUS_STYLES[status_key]
            if status_key in ROOM_STATUS_STYLES
            else VISUAL_ONLY_STYLE
        )
        is_selected = selected_item_id is not None and room.item_id == selected_item_id
        shapes.append(
            dict(
                type="path",
                path=path,
                fillcolor=style["fill"],
                line=dict(
                    color="#111827" if is_selected else style["color"],
                    width=3.5 if is_selected else 2.0,
                    dash="solid" if room.linked_room_id else "dot",
                ),
                layer="below",
            )
        )
        room_groups.setdefault(status_key, []).append((room, cx, cy, overlay))

    ordered_statuses = (*STATUS_PRIORITY, "visual_only")
    for status_key in ordered_statuses:
        entries = room_groups.get(status_key)
        if not entries:
            continue
        style = (
            ROOM_STATUS_STYLES[status_key]
            if status_key in ROOM_STATUS_STYLES
            else VISUAL_ONLY_STYLE
        )
        labels: list[str] = []
        hovers: list[str] = []
        for room, _, _, overlay in entries:
            if overlay is not None:
                courses = "/".join(overlay["course_ids"]) if overlay["course_ids"] else "Open"
                labels.append(
                    f"<b>{room.name}</b><br>{courses} ({overlay['enrolled_count']}/{overlay['capacity']})"
                )
                hovers.append(
                    f"<b>{room.name}</b> ({room.room_type.title()})<br>"
                    f"Linked Room: {room.linked_room_id}<br>"
                    f"Status: {style['label']}<br>"
                    f"Occupancy: {overlay['enrolled_count']}/{overlay['capacity']}<br>"
                    f"Pos: ({room.x:.1f}, {room.y:.1f}) | Size: {room.width:.1f}x{room.height:.1f} | Rot: {room.rotation} deg<br>"
                    f"Details: {overlay['details']}"
                )
            else:
                link_text = room.linked_room_id or "Visual Only (unlinked)"
                labels.append(f"<b>{room.name}</b><br>{room.room_type} ({room.capacity})")
                hovers.append(
                    f"<b>{room.name}</b> ({room.room_type.title()})<br>"
                    f"Link: {link_text}<br>"
                    f"Capacity: {room.capacity}<br>"
                    f"Pos: ({room.x:.1f}, {room.y:.1f}) | Size: {room.width:.1f}x{room.height:.1f} | Rot: {room.rotation} deg"
                )

        fig.add_trace(
            go.Scatter(
                x=[cx for _, cx, _, _ in entries],
                y=[cy for _, _, cy, _ in entries],
                mode="markers+text",
                name=style["label"],
                text=labels,
                textposition="middle center",
                textfont=dict(size=10, color="#0F172A"),
                customdata=[room.item_id for room, _, _, _ in entries],
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    size=10,
                    color=style["color"],
                    opacity=0.25,
                    line=dict(color=style["color"], width=1),
                ),
            )
        )

    if not floor.rooms and not floor.fixtures:
        fig.add_annotation(
            text=f"Empty canvas for {building.name} Floor {floor.floor_number}.",
            x=floor.width / 2.0,
            y=floor.height / 2.0,
            showarrow=False,
            font=dict(size=14, color="#64748B"),
        )

    grid_dtick = floor.grid_size if floor.grid_size > 0.0 else None
    fig.update_layout(
        title=title,
        shapes=shapes,
        xaxis=dict(
            title="Canvas X",
            range=[-2.0, floor.width + 2.0],
            dtick=grid_dtick,
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        yaxis=dict(
            title="Canvas Y",
            range=[floor.height + 2.0, -2.0],
            dtick=grid_dtick,
            scaleanchor="x",
            scaleratio=1,
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
        margin=dict(l=45, r=25, t=80, b=45),
        template="plotly_white",
        height=540,
    )
    return fig


def _get_floorplan_canvas_component() -> Any:
    global _FLOORPLAN_CANVAS_COMPONENT
    if _FLOORPLAN_CANVAS_COMPONENT is None:
        import streamlit.components.v1 as components

        component_dir = (
            Path(__file__).resolve().parent / "components" / "floorplan_canvas"
        )
        _FLOORPLAN_CANVAS_COMPONENT = components.declare_component(
            "floorplan_canvas",
            path=str(component_dir),
        )
    return _FLOORPLAN_CANVAS_COMPONENT


def render_floorplan_canvas(
    *,
    floor_layout: FloorLayout,
    selected_id: str | None = None,
    preview_statuses: dict[str, dict[str, Any]] | None = None,
    key: str = "floorplan_canvas",
) -> dict[str, Any] | None:
    """Render the zero-dependency HTML/SVG drag-and-drop floor plan canvas in Streamlit."""
    component_fn = _get_floorplan_canvas_component()
    result = component_fn(
        floor_layout=floor_layout.to_dict(),
        selected_id=selected_id,
        preview_statuses=preview_statuses or {},
        key=key,
        default=None,
    )
    if isinstance(result, dict):
        return result
    return None

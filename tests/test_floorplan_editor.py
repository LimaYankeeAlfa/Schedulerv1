from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import plotly.graph_objects as go
import pytest

from src.floorplan_editor import (
    DEFAULT_CUSTOM_FLOORPLAN_PATH,
    FIXTURE_KINDS,
    ROOM_TYPES,
    VALID_ROTATIONS,
    CustomFloorPlan,
    add_fixture,
    add_room,
    apply_floorplan_edit,
    build_custom_floorplan_preview_figure,
    create_building,
    create_editor_state,
    create_floor,
    delete_building,
    delete_fixture,
    delete_floor,
    delete_room,
    load_custom_floorplan,
    move_fixture,
    move_room,
    promote_room_to_working_schedule,
    redo_floorplan_edit,
    rename_building,
    reset_floorplan_editor,
    resize_room,
    rotate_room,
    save_custom_floorplan,
    seed_floorplan_from_schedule,
    snap_to_grid,
    undo_floorplan_edit,
    update_fixture,
    update_floor,
    update_room_properties,
)
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student


def _make_sample_schedule() -> SemesterSchedule:
    return SemesterSchedule(
        semester_id=1,
        courses=[
            Course(
                course_id="CS101",
                name="Intro to CS",
                units=3,
                requires_lab=False,
                prereqs=[],
                year_level=1,
            ),
            Course(
                course_id="CS102L",
                name="Programming Lab",
                units=3,
                requires_lab=True,
                prereqs=[],
                year_level=1,
            ),
        ],
        rooms=[
            Room(
                room_id="A101",
                building="Bldg-A",
                x=10.0,
                y=10.0,
                capacity=40,
                is_lab=False,
                floor=1,
            ),
            Room(
                room_id="A-LAB1",
                building="Bldg-A",
                x=25.0,
                y=10.0,
                capacity=30,
                is_lab=True,
                floor=1,
            ),
            Room(
                room_id="B201",
                building="Bldg-B",
                x=350.0,
                y=350.0,
                capacity=45,
                is_lab=False,
                floor=2,
            ),
        ],
        instructors=[
            Instructor(
                instructor_id="INST-01",
                name="Dr. Ada",
                department="CS",
                is_active=True,
            ),
        ],
        students=[
            Student(
                student_id="STU-001",
                is_irregular=False,
                year_level=1,
                completed_courses=[],
                block_id="BLK-1",
                is_dropped=False,
            ),
        ],
        sections=[
            Section(
                section_id="S1-CS101-01",
                course_id="CS101",
                instructor_id="INST-01",
                room_id="A101",
                day="Mon",
                start_hour=8,
                end_hour=10,
                student_ids=["STU-001"],
            ),
        ],
        student_outcomes={"STU-001": 1},
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_constants_and_snap_to_grid() -> None:
    assert DEFAULT_CUSTOM_FLOORPLAN_PATH == Path("data") / "custom_floorplan.json"
    assert ROOM_TYPES == ("lecture", "lab", "seminar", "office")
    assert FIXTURE_KINDS == ("corridor", "entrance", "stairs", "elevator")
    assert VALID_ROTATIONS == (0, 90, 180, 270)

    assert snap_to_grid(12.4, 5.0) == 10.0
    assert snap_to_grid(12.6, 5.0) == 15.0
    assert snap_to_grid(12.345, 0.0) == 12.35
    assert snap_to_grid(12.345, -2.0) == 12.35


def test_building_and_floor_crud_is_immutable() -> None:
    base = CustomFloorPlan(name="Test Campus")
    p1 = create_building(base, building_id="ENG", name="Engineering")
    assert base.buildings == []
    assert [b.building_id for b in p1.buildings] == ["ENG"]
    assert p1.buildings[0].name == "Engineering"

    with pytest.raises(ValueError):
        create_building(p1, building_id="ENG", name="Duplicate")

    p2 = rename_building(p1, "ENG", "Engineering Hall")
    assert p1.buildings[0].name == "Engineering"
    assert p2.buildings[0].name == "Engineering Hall"

    p3 = create_floor(p2, "ENG", floor_number=2, width=140.0, height=90.0, grid_size=5.0)
    p4 = create_floor(p3, "ENG", floor_number=1, width=120.0, height=80.0, grid_size=2.5)
    assert [fl.floor_number for fl in p4.buildings[0].floors] == [1, 2]

    with pytest.raises(ValueError):
        create_floor(p4, "ENG", floor_number=1)

    p5 = update_floor(p4, "ENG", 1, width=160.0, height=100.0, grid_size=10.0)
    fl1 = p5.buildings[0].floors[0]
    assert (fl1.width, fl1.height, fl1.grid_size) == (160.0, 100.0, 10.0)
    assert p4.buildings[0].floors[0].width == 120.0

    p6 = delete_floor(p5, "ENG", 1)
    assert [fl.floor_number for fl in p6.buildings[0].floors] == [2]

    p7 = delete_building(p6, "ENG")
    assert p7.buildings == []
    assert len(p6.buildings) == 1


def test_room_add_move_resize_rotate_update_and_delete() -> None:
    plan = create_building(CustomFloorPlan(), building_id="B1", name="Building 1")
    plan = create_floor(plan, "B1", floor_number=1, width=120.0, height=80.0, grid_size=5.0)

    p1 = add_room(
        plan,
        "B1",
        1,
        name="Room 101",
        x=12.4,
        y=17.6,
        width=12.0,
        height=8.0,
        capacity=35,
        room_type="lecture",
        linked_room_id="A101",
        item_id="RM-101",
        snap=True,
    )
    room = p1.buildings[0].floors[0].rooms[0]
    assert room.item_id == "RM-101"
    assert (room.x, room.y) == (10.0, 20.0)
    assert (room.width, room.height) == (12.0, 8.0)
    assert room.rotation == 0
    assert room.linked_room_id == "A101"

    p2 = move_room(p1, "B1", 1, "RM-101", x=33.2, y=27.9, snap=True)
    moved = p2.buildings[0].floors[0].rooms[0]
    assert (moved.x, moved.y) == (35.0, 30.0)
    assert (p1.buildings[0].floors[0].rooms[0].x, p1.buildings[0].floors[0].rooms[0].y) == (10.0, 20.0)

    p2_unsnapped = move_room(p1, "B1", 1, "RM-101", x=33.25, y=27.91, snap=False)
    unsnapped = p2_unsnapped.buildings[0].floors[0].rooms[0]
    assert (unsnapped.x, unsnapped.y) == (33.25, 27.91)

    p3 = resize_room(p2, "B1", 1, "RM-101", width=18.2, height=11.7, snap=True)
    resized = p3.buildings[0].floors[0].rooms[0]
    assert (resized.width, resized.height) == (20.0, 10.0)

    # Full 0 -> 90 -> 180 -> 270 -> 0 rotation cycle
    rot_plan = p3
    for expected in (90, 180, 270, 0):
        rot_plan = rotate_room(rot_plan, "B1", 1, "RM-101", degrees=90)
        assert rot_plan.buildings[0].floors[0].rooms[0].rotation == expected

    rot_abs = rotate_room(rot_plan, "B1", 1, "RM-101", degrees=180, absolute=True)
    assert rot_abs.buildings[0].floors[0].rooms[0].rotation == 180

    with pytest.raises(ValueError):
        rotate_room(rot_plan, "B1", 1, "RM-101", degrees=45)

    # Update properties preserving link when linked_room_id is omitted
    p4 = update_room_properties(
        rot_abs,
        "B1",
        1,
        "RM-101",
        name="Lab 101",
        capacity=24,
        room_type="lab",
    )
    updated_room = p4.buildings[0].floors[0].rooms[0]
    assert updated_room.name == "Lab 101"
    assert updated_room.capacity == 24
    assert updated_room.room_type == "lab"
    assert updated_room.linked_room_id == "A101"

    # Explicit unlink via linked_room_id=None
    p5 = update_room_properties(p4, "B1", 1, "RM-101", linked_room_id=None)
    assert p5.buildings[0].floors[0].rooms[0].linked_room_id is None

    # Re-link
    p6 = update_room_properties(p5, "B1", 1, "RM-101", linked_room_id="A-LAB1")
    assert p6.buildings[0].floors[0].rooms[0].linked_room_id == "A-LAB1"

    # Delete room
    p7 = delete_room(p6, "B1", 1, "RM-101")
    assert p7.buildings[0].floors[0].rooms == []
    assert len(p6.buildings[0].floors[0].rooms) == 1


def test_fixture_crud_all_four_kinds() -> None:
    plan = create_building(CustomFloorPlan(), building_id="B1", name="Main")
    plan = create_floor(plan, "B1", floor_number=1, grid_size=5.0)

    for idx, kind in enumerate(FIXTURE_KINDS):
        plan = add_fixture(
            plan,
            "B1",
            1,
            kind=kind,
            label=f"{kind.title()} {idx + 1}",
            x=10.2 + idx * 15.0,
            y=50.4,
            width=10.0,
            height=4.0,
            fixture_id=f"FX-{kind}",
            snap=True,
        )

    fixtures = plan.buildings[0].floors[0].fixtures
    assert [f.kind for f in fixtures] == list(FIXTURE_KINDS)
    assert fixtures[0].x == 10.0
    assert fixtures[0].y == 50.0

    moved = move_fixture(plan, "B1", 1, "FX-stairs", x=42.7, y=22.1, snap=True)
    stairs = next(f for f in moved.buildings[0].floors[0].fixtures if f.fixture_id == "FX-stairs")
    assert (stairs.x, stairs.y) == (45.0, 20.0)

    edited = update_fixture(
        moved,
        "B1",
        1,
        "FX-elevator",
        label="North Elevator",
        width=8.0,
        height=8.0,
        rotation=90,
        snap=False,
    )
    elev = next(f for f in edited.buildings[0].floors[0].fixtures if f.fixture_id == "FX-elevator")
    assert elev.label == "North Elevator"
    assert (elev.width, elev.height, elev.rotation) == (8.0, 8.0, 90)

    removed = delete_fixture(edited, "B1", 1, "FX-corridor")
    assert "FX-corridor" not in {f.fixture_id for f in removed.buildings[0].floors[0].fixtures}

    with pytest.raises(ValueError):
        add_fixture(plan, "B1", 1, kind="balcony", label="Invalid", x=0.0, y=0.0)


def test_seed_isolation_and_explicit_promotion(tmp_path: Path) -> None:
    schedule = _make_sample_schedule()
    schedule_before = copy.deepcopy(schedule.to_dict())

    data_files = [
        Path("data") / "clean_schedule.json",
        Path("data") / "dirty_schedule.json",
        Path("data") / "ground_truth_errors.json",
    ]
    hashes_before = {p: _sha256(p) for p in data_files if p.exists()}

    seeded = seed_floorplan_from_schedule(schedule, grid_size=5.0)
    assert schedule.to_dict() == schedule_before
    assert [b.building_id for b in seeded.buildings] == ["Bldg-A", "Bldg-B"]

    # Every floor has default corridor + entrance fixtures and normalized rooms inside canvas
    for building in seeded.buildings:
        for floor in building.floors:
            fixture_kinds = {fx.kind for fx in floor.fixtures}
            assert "corridor" in fixture_kinds
            assert "entrance" in fixture_kinds
            for room in floor.rooms:
                assert 0.0 <= room.x <= floor.width
                assert 0.0 <= room.y <= floor.height
                assert room.linked_room_id is not None

    # Editing and deleting a linked room does NOT mutate schedule
    bldg_a_floor1 = seeded.buildings[0].floors[0]
    a101_item = next(r for r in bldg_a_floor1.rooms if r.linked_room_id == "A101")
    edited_plan = move_room(seeded, "Bldg-A", 1, a101_item.item_id, x=60.0, y=35.0)
    edited_plan = update_room_properties(edited_plan, "Bldg-A", 1, a101_item.item_id, capacity=99)
    deleted_plan = delete_room(edited_plan, "Bldg-A", 1, a101_item.item_id)
    assert schedule.to_dict() == schedule_before
    assert any(r.room_id == "A101" and r.capacity == 40 for r in schedule.rooms)

    # Adding an unlinked visual-only room does NOT add it to schedule.rooms
    visual_plan = add_room(
        deleted_plan,
        "Bldg-A",
        1,
        name="New Study Lab",
        x=70.0,
        y=20.0,
        capacity=28,
        room_type="lab",
        linked_room_id=None,
        item_id="RM-VISUAL",
    )
    assert len(schedule.rooms) == 3
    assert schedule.to_dict() == schedule_before

    # Explicit promotion returns a new working schedule and links the item without touching original schedule
    promoted_plan, working_schedule, new_room = promote_room_to_working_schedule(
        visual_plan, schedule, "Bldg-A", 1, "RM-VISUAL"
    )
    assert schedule.to_dict() == schedule_before
    assert len(working_schedule.rooms) == 4
    assert new_room.building == "Bldg-A"
    assert new_room.floor == 1
    assert new_room.capacity == 28
    assert new_room.is_lab is True
    assert any(r.room_id == new_room.room_id for r in working_schedule.rooms)

    promoted_item = next(
        r for r in promoted_plan.buildings[0].floors[0].rooms if r.item_id == "RM-VISUAL"
    )
    assert promoted_item.linked_room_id == new_room.room_id

    # Promoting an already-linked room present in working_schedule raises ValueError
    with pytest.raises(ValueError):
        promote_room_to_working_schedule(
            promoted_plan, working_schedule, "Bldg-A", 1, "RM-VISUAL"
        )

    # Saving to custom path leaves all generated data/ files untouched
    save_custom_floorplan(promoted_plan, tmp_path / "custom_floorplan.json")
    hashes_after = {p: _sha256(p) for p in hashes_before}
    assert hashes_after == hashes_before


def test_undo_redo_clear_and_reset() -> None:
    base = create_building(CustomFloorPlan(name="Undo Test"), building_id="B1")
    base = create_floor(base, "B1", floor_number=1, grid_size=5.0)
    state0 = create_editor_state(base)

    # Undo/redo on empty stacks are safe no-ops
    assert undo_floorplan_edit(state0).plan == base
    assert redo_floorplan_edit(state0).plan == base

    plan1 = add_room(state0.plan, "B1", 1, name="R1", x=10.0, y=10.0, item_id="R1")
    state1 = apply_floorplan_edit(state0, plan1, "Added R1")

    plan2 = move_room(state1.plan, "B1", 1, "R1", x=40.0, y=25.0)
    state2 = apply_floorplan_edit(state1, plan2, "Moved R1")

    assert len(state2.undo_stack) == 2
    assert state2.redo_stack == []
    assert state2.plan.buildings[0].floors[0].rooms[0].x == 40.0

    # Undo step 1 -> back to plan1
    u1 = undo_floorplan_edit(state2)
    assert u1.plan.buildings[0].floors[0].rooms[0].x == 10.0
    assert len(u1.undo_stack) == 1
    assert len(u1.redo_stack) == 1

    # Undo step 2 -> back to base (empty rooms)
    u2 = undo_floorplan_edit(u1)
    assert u2.plan.buildings[0].floors[0].rooms == []
    assert len(u2.undo_stack) == 0
    assert len(u2.redo_stack) == 2

    # Redo restores plan1 then plan2
    r1 = redo_floorplan_edit(u2)
    assert r1.plan.buildings[0].floors[0].rooms[0].x == 10.0
    r2 = redo_floorplan_edit(r1)
    assert r2.plan.buildings[0].floors[0].rooms[0].x == 40.0
    assert r2.redo_stack == []

    # Undo once then apply new edit clears redo_stack
    u_again = undo_floorplan_edit(r2)
    assert len(u_again.redo_stack) == 1
    plan_branch = rotate_room(u_again.plan, "B1", 1, "R1", degrees=90)
    branched = apply_floorplan_edit(u_again, plan_branch, "Rotated R1")
    assert branched.redo_stack == []
    assert branched.plan.buildings[0].floors[0].rooms[0].rotation == 90

    # Reset restores base_plan and clears undo/redo
    reset_state = reset_floorplan_editor(branched)
    assert reset_state.plan == base
    assert reset_state.undo_stack == []
    assert reset_state.redo_stack == []


def test_atomic_save_and_load_roundtrip(tmp_path: Path) -> None:
    plan = create_building(CustomFloorPlan(name="Campus Master Plan"), building_id="SCI", name="Science")
    plan = create_floor(plan, "SCI", floor_number=1, width=150.0, height=95.0, grid_size=5.0)
    plan = add_room(
        plan,
        "SCI",
        1,
        name="Chem Lab",
        x=20.0,
        y=15.0,
        width=18.0,
        height=12.0,
        rotation=90,
        capacity=32,
        room_type="lab",
        linked_room_id="A-LAB1",
        item_id="SCI-101",
    )
    plan = add_room(
        plan,
        "SCI",
        1,
        name="Faculty Office",
        x=60.0,
        y=15.0,
        width=10.0,
        height=8.0,
        rotation=180,
        capacity=4,
        room_type="office",
        linked_room_id=None,
        item_id="SCI-102",
    )
    plan = add_fixture(
        plan,
        "SCI",
        1,
        kind="stairs",
        label="East Stairs",
        x=110.0,
        y=15.0,
        width=10.0,
        height=12.0,
        rotation=270,
        fixture_id="FX-ST1",
    )

    out_path = tmp_path / "nested" / "custom_floorplan.json"
    saved = save_custom_floorplan(plan, out_path)
    assert saved == out_path
    assert out_path.exists()
    assert not (out_path.parent / f".{out_path.name}.tmp").exists()

    # Valid JSON on disk
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert raw["name"] == "Campus Master Plan"

    loaded = load_custom_floorplan(out_path)
    assert loaded == plan
    assert loaded.to_dict() == plan.to_dict()


def test_preview_figure_with_linked_visual_rooms_and_fixtures() -> None:
    schedule = _make_sample_schedule()
    plan = seed_floorplan_from_schedule(schedule, grid_size=5.0)
    plan = add_room(
        plan,
        "Bldg-A",
        1,
        name="Lounge",
        x=80.0,
        y=20.0,
        width=14.0,
        height=10.0,
        rotation=90,
        capacity=20,
        room_type="seminar",
        linked_room_id=None,
        item_id="RM-LOUNGE",
    )

    fig_live = build_custom_floorplan_preview_figure(
        plan,
        building_id="Bldg-A",
        floor_number=1,
        schedule=schedule,
        day="Mon",
        hour=8,
        selected_item_id="RM-LOUNGE",
    )
    assert isinstance(fig_live, go.Figure)
    trace_names = {trace.name for trace in fig_live.data}
    assert "Occupied" in trace_names
    assert "Available" in trace_names
    assert "Visual Only" in trace_names
    assert "Fixture: Corridor" in trace_names
    assert "Fixture: Entrance" in trace_names
    assert "Fixture: Stairs" in trace_names
    assert "Fixture: Elevator" in trace_names
    # Canvas rect + 3 rooms + 4 fixtures (corridor, entrance, stairs, elevator) = 8 shapes
    assert len(fig_live.layout.shapes) == 8

    # Without schedule, all rooms render as Visual Only
    fig_visual = build_custom_floorplan_preview_figure(
        plan,
        building_id="Bldg-A",
        floor_number=1,
        schedule=None,
    )
    assert isinstance(fig_visual, go.Figure)
    assert "Visual Only" in {trace.name for trace in fig_visual.data}

    # Empty floor renders cleanly with annotation
    empty_plan = create_floor(
        create_building(CustomFloorPlan(), building_id="EMPTY"),
        "EMPTY",
        floor_number=1,
    )
    fig_empty = build_custom_floorplan_preview_figure(
        empty_plan, building_id="EMPTY", floor_number=1
    )
    assert len(fig_empty.layout.annotations) == 1


def test_component_html_exists_and_implements_streamlit_protocol() -> None:
    html_path = (
        Path("src") / "components" / "floorplan_canvas" / "index.html"
    )
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")

    assert "streamlit:componentReady" in content
    assert "streamlit:render" in content
    assert "streamlit:setFrameHeight" in content
    assert "streamlit:setComponentValue" in content
    assert "pointerdown" in content
    assert "pointermove" in content
    assert "pointerup" in content
    # Zero external CDN dependencies
    assert "<script src=" not in content.lower()
    assert "<link " not in content.lower()
    assert "https://" not in content


def test_seed_and_preview_with_real_clean_schedule_leaves_data_untouched() -> None:
    clean_path = Path("data") / "clean_schedule.json"
    if not clean_path.exists():
        pytest.skip("data/clean_schedule.json not present")

    before_hash = _sha256(clean_path)
    raw = json.loads(clean_path.read_text(encoding="utf-8"))
    schedule = SemesterSchedule.from_dict(raw["semesters"][0] if "semesters" in raw else raw)
    schedule_snapshot = copy.deepcopy(schedule.to_dict())

    plan = seed_floorplan_from_schedule(schedule, grid_size=5.0)
    assert len(plan.buildings) == 4
    first_bldg = plan.buildings[0]
    first_floor = first_bldg.floors[0]
    fig = build_custom_floorplan_preview_figure(
        plan,
        building_id=first_bldg.building_id,
        floor_number=first_floor.floor_number,
        schedule=schedule,
        day="Mon",
        hour=8,
    )
    assert isinstance(fig, go.Figure)
    assert schedule.to_dict() == schedule_snapshot
    assert _sha256(clean_path) == before_hash

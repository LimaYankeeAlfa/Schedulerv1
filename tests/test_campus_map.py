from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from src.calendar_view import SpecialDateEvent, get_view_date_range
from src.campus_map import (
    ROOM_LIVE_STATUSES,
    add_daily_room_event,
    build_campus_svg_overlays,
    build_room_schedule_grid_html,
    clear_room_locks,
    decide_classroom_request,
    evaluate_room_live_status,
    filter_empty_classrooms,
    load_campus_ops,
    resolve_room_deep_link,
    save_campus_ops,
    seed_default_campus_ops,
    set_room_equipment,
    set_room_lock,
    submit_classroom_request,
)
from src.floorplan_editor import seed_floorplan_from_schedule
from src.generator import load_dataset
from src.models import DAYS
from src.qr_code import (
    build_printable_door_sign_html,
    build_room_deep_link,
    encode_qr_matrix,
    render_qr_svg,
)


@pytest.fixture(scope="module")
def clean_schedule():
    return load_dataset("data").clean_semesters[-1]


def _date_for_day(day_name: str, anchor: date = date(2026, 4, 15)) -> date:
    w_start, _ = get_view_date_range("Weekly", anchor)
    return w_start + timedelta(days=list(DAYS).index(day_name))


def test_qr_code_matrix_svg_and_printable_door_sign(clean_schedule) -> None:
    room = clean_schedule.rooms[0]
    url = build_room_deep_link(room.room_id, base_url="http://localhost:8501/")
    assert url == f"http://localhost:8501/?room={room.room_id}"

    matrix = encode_qr_matrix(url)
    n = len(matrix)
    assert n in (21, 25, 29, 33, 37, 41)
    assert all(len(row) == n for row in matrix)
    # Standard 7x7 finder corners must be dark at (0,0), (0,n-1), (n-1,0) and dark core at (3,3).
    assert matrix[0][0] is True and matrix[3][3] is True
    assert matrix[0][n - 1] is True and matrix[n - 1][0] is True

    svg = render_qr_svg(url)
    assert svg.startswith("<svg ") and "</svg>" in svg and "<rect " in svg

    sign_html = build_printable_door_sign_html(
        room.room_id,
        building=room.building,
        floor=room.floor,
        capacity=room.capacity,
        is_lab=room.is_lab,
        equipment=["Projector", "Whiteboard"],
        deep_link_url=url,
    )
    assert f"Room {room.room_id}" in sign_html
    assert "<svg " in sign_html
    assert "@media print" in sign_html


def test_room_4_color_statuses_ending_soon_locks_and_holidays(clean_schedule, tmp_path: Path) -> None:
    store = seed_default_campus_ops(clean_schedule)
    sec = clean_schedule.sections[0]
    room_id = sec.room_id
    target_date = _date_for_day(sec.day)

    # 1. Red: In Class (more than 15 minutes left)
    red_info = evaluate_room_live_status(clean_schedule, store, room_id, target_date, sec.start_hour * 60 + 10)
    assert red_info["status"] == "in_class"
    assert red_info["course_code"] == sec.course_id
    assert red_info["instructor_name"]
    assert red_info["end_time"]

    # 2. Amber: Active class ends in less than 15 minutes (10 min left, 5 min left; 15 min left stays Red)
    at_15m = evaluate_room_live_status(clean_schedule, store, room_id, target_date, sec.end_hour * 60 - 15)
    assert at_15m["status"] == "in_class"
    amber_info = evaluate_room_live_status(clean_schedule, store, room_id, target_date, sec.end_hour * 60 - 10)
    assert amber_info["status"] == "ending_soon"
    assert amber_info["minutes_remaining"] == 10

    # 3. Green: Empty (on a holiday or before earliest class)
    holiday = SpecialDateEvent("H-CAMPUS", "holiday", "Founders Day", target_date)
    green_hol = evaluate_room_live_status(
        clean_schedule, store, room_id, target_date, sec.start_hour * 60 + 10, special_events=[holiday]
    )
    assert green_hol["status"] == "empty"

    # Find an empty slot before a class to confirm next_class_time is shown.
    room_day_secs = sorted(
        [s for s in clean_schedule.sections if s.room_id == room_id and s.day == sec.day],
        key=lambda s: s.start_hour,
    )
    if room_day_secs[0].start_hour > 8:
        before_cls = evaluate_room_live_status(clean_schedule, store, room_id, target_date, 8 * 60)
        assert before_cls["status"] == "empty"
        assert before_cls["next_class_time"] is not None

    # 4. Gray: Locked / Maintenance / Restricted
    store_lk, _ = set_room_lock(store, room_id, reason="maintenance", note="HVAC repair")
    gray_info = evaluate_room_live_status(clean_schedule, store_lk, room_id, target_date, sec.start_hour * 60 + 10)
    assert gray_info["status"] == "locked"
    assert "Maintenance" in gray_info["sublabel"]
    store_unlk = clear_room_locks(store_lk, room_id)
    assert evaluate_room_live_status(clean_schedule, store_unlk, room_id, target_date, sec.start_hour * 60 + 10)["status"] == "in_class"

    # 5. Atomic JSON save/load round-trip
    out_p = tmp_path / "campus_ops.json"
    save_campus_ops(store_lk, out_p)
    reloaded = load_campus_ops(out_p, clean_schedule)
    assert reloaded.to_dict() == store_lk.to_dict()
    assert set(ROOM_LIVE_STATUSES) == {"empty", "in_class", "ending_soon", "locked"}


def test_empty_room_filter_equipment_and_classroom_request_workflow(clean_schedule) -> None:
    store = seed_default_campus_ops(clean_schedule)
    target_date = _date_for_day("Mon")
    # Customize one room with unique equipment tag for strict filtering.
    target_room = clean_schedule.rooms[0]
    store = set_room_equipment(store, target_room.room_id, ["Whiteboard", "Projector", "Video Conferencing"])

    # Pick a free 1-hour slot for target_room on Monday.
    busy_hours = {
        h
        for s in clean_schedule.sections
        if s.room_id == target_room.room_id and s.day == "Mon"
        for h in range(s.start_hour, s.end_hour)
    }
    free_hour = next(h for h in range(8, 17) if h not in busy_hours)

    df = filter_empty_classrooms(
        clean_schedule,
        store,
        target_date=target_date,
        start_min=free_hour * 60,
        end_min=(free_hour + 1) * 60,
        min_capacity=1,
        required_equipment=["Projector", "Video Conferencing"],
    )
    assert target_room.room_id in df["room_id"].tolist()

    # Submit Classroom Request -> Pending -> Admin Approve -> adds dated DailyRoomEvent without altering regular schedule!
    orig_sec_count = len(clean_schedule.sections)
    store, req = submit_classroom_request(
        clean_schedule,
        store,
        room_id=target_room.room_id,
        requester_name="Prof. Cruz",
        requester_role="Teacher",
        event_date=target_date,
        start_min=free_hour * 60,
        end_min=(free_hour + 1) * 60,
        purpose_kind="event",
        title="Robotics Demo",
    )
    assert req.status == "pending"
    store, approved = decide_classroom_request(clean_schedule, store, req.request_id, approve=True)
    assert approved.status == "approved"
    assert len(clean_schedule.sections) == orig_sec_count  # Regular semester schedule untouched!

    # Now room is Red during that event on target_date, and still Empty on the following Monday!
    booked_status = evaluate_room_live_status(clean_schedule, store, target_room.room_id, target_date, free_hour * 60 + 10)
    assert booked_status["status"] == "in_class"
    next_week_status = evaluate_room_live_status(
        clean_schedule, store, target_room.room_id, target_date + timedelta(days=7), free_hour * 60 + 10
    )
    assert next_week_status["status"] == "empty"

    # Overlapping second request fails conflict check.
    with pytest.raises(ValueError, match="Conflicts with Robotics Demo"):
        submit_classroom_request(
            clean_schedule,
            store,
            room_id=target_room.room_id,
            requester_name="Another",
            requester_role="Student",
            event_date=target_date,
            start_min=free_hour * 60,
            end_min=(free_hour + 1) * 60,
            purpose_kind="event",
            title="Overlap Event",
        )


def test_svg_overlays_day_week_grids_and_deep_link(clean_schedule) -> None:
    store = seed_default_campus_ops(clean_schedule)
    plan = seed_floorplan_from_schedule(clean_schedule)
    fl = plan.buildings[0].floors[0]
    target_date = _date_for_day("Tue")

    overlays = build_campus_svg_overlays(clean_schedule, store, fl, target_date, 9 * 60 + 50)
    assert len(overlays) >= len(fl.rooms)
    assert all(v["status"] in ROOM_LIVE_STATUSES for v in overlays.values())

    rm = clean_schedule.rooms[0]
    store, _ = add_daily_room_event(
        store, room_id=rm.room_id, event_date=target_date, start_min=16 * 60, end_min=17 * 60, title="Special Exam", kind="exam"
    )
    day_html = build_room_schedule_grid_html(clean_schedule, store, rm.room_id, view_mode="Daily", selected_date=target_date, target_min=9 * 60 + 50)
    wk_html = build_room_schedule_grid_html(clean_schedule, store, rm.room_id, view_mode="Weekly", selected_date=target_date)
    assert "Special Exam" in day_html and "Special Exam" in wk_html
    assert "9:50 AM" in day_html

    resolved = resolve_room_deep_link(clean_schedule, rm.room_id.lower())
    assert resolved == {"room_id": rm.room_id, "building": rm.building, "floor": int(rm.floor)}
    assert resolve_room_deep_link(clean_schedule, "NO-SUCH-ROOM") is None


def test_multifloor_gf_1f_2f_blueprints_and_dashboard_switching(clean_schedule) -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from src.campus_map import list_campus_buildings_and_floors, summarize_building_floors
    from src.floorplan_editor import (
        STANDARD_CAMPUS_FLOORS,
        build_campus_multifloor_plan,
        format_floor_label,
    )

    assert format_floor_label(0) == "GF (Ground Floor)"
    assert format_floor_label(0, short=True) == "GF"
    assert format_floor_label(1) == "1st Floor"
    assert format_floor_label(2) == "2nd Floor"
    assert format_floor_label(3) == "3rd Floor"
    assert format_floor_label(-1, short=True) == "B1"

    bldg_floors = list_campus_buildings_and_floors(clean_schedule)
    assert bldg_floors
    for bldg, floors in bldg_floors.items():
        for req_f in STANDARD_CAMPUS_FLOORS:
            assert req_f in floors, f"{bldg} missing standard floor {req_f}"

    plan = build_campus_multifloor_plan(clean_schedule)
    store = seed_default_campus_ops(clean_schedule)
    target_date = _date_for_day("Mon")
    for bldg in plan.buildings:
        fl_map = {int(fl.floor_number): fl for fl in bldg.floors}
        assert {0, 1, 2}.issubset(fl_map.keys())
        # Ground Floor (GF) has entrance, concourse corridor, stairs, elevator, and spaces
        gf = fl_map[0]
        gf_kinds = {fx.kind for fx in gf.fixtures}
        assert {"corridor", "entrance", "stairs", "elevator"}.issubset(gf_kinds)
        assert len(gf.rooms) >= 1
        # Upper floors (1st, 2nd) have aligned stairs + elevator + central corridor
        for uf_num in (1, 2):
            uf = fl_map[uf_num]
            uf_kinds = {fx.kind for fx in uf.fixtures}
            assert {"corridor", "stairs", "elevator"}.issubset(uf_kinds)
            # Verify rooms on each floor never overlap each other
            for i, ra in enumerate(uf.rooms):
                for rb in uf.rooms[i + 1 :]:
                    overlap_x = ra.x < rb.x + rb.width and rb.x < ra.x + ra.width
                    overlap_y = ra.y < rb.y + rb.height and rb.y < ra.y + ra.height
                    assert not (overlap_x and overlap_y), f"Overlapping rooms on {bldg.building_id} F{uf_num}: {ra.name}, {rb.name}"

        gf_overlays = build_campus_svg_overlays(clean_schedule, store, gf, target_date, 9 * 60)
        assert len(gf_overlays) >= len(gf.rooms)
        summaries = summarize_building_floors(clean_schedule, store, bldg.building_id, target_date, 9 * 60, plan=plan)
        assert [s["floor"] for s in summaries[:3]] == [0, 1, 2]
        assert [s["short_label"] for s in summaries[:3]] == ["GF", "1F", "2F"]

    # AppTest traversal across GF (0), 1st Floor (1), and 2nd Floor (2) in Campus Map
    script_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
    at = AppTest.from_file(str(script_path), default_timeout=45)
    at.run()
    assert len(at.exception) == 0
    at.radio(key="active_section").set_value("Campus Map").run()
    assert len(at.exception) == 0
    assert list(at.radio(key="fp_floor").options)[:3] == ["GF (Ground Floor)", "1st Floor", "2nd Floor"]
    for floor_val in (0, 1, 2):
        at.radio(key="fp_floor").set_value(floor_val).run()
        assert len(at.exception) == 0
        assert int(at.session_state["fp_floor"]) == floor_val
    # Switch to Edit Floor Layout on GF as well
    at.radio(key="campus_map_mode").set_value("Edit Floor Layout").run()
    assert len(at.exception) == 0
    at.radio(key="fp_floor").set_value(0).run()
    assert len(at.exception) == 0

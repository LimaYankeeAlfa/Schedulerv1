from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from src.editor import update_section
from src.generator import load_dataset
from src.models import SemesterSchedule
from src.planning_suite import (
    compare_schedules_diff,
    create_snapshot,
    exam_result_to_special_events,
    export_exam_timetable_csv,
    export_exam_timetable_html,
    generate_exam_timetable,
    load_snapshots,
    save_snapshots,
    simulate_building_closure,
    simulate_day_suspension,
    simulate_enrollment_surge,
    simulate_teacher_absences,
)


@pytest.fixture(scope="module")
def clean_schedule() -> SemesterSchedule:
    return load_dataset("data").clean_semesters[-1]


def test_named_snapshots_persistence_and_diff(clean_schedule: SemesterSchedule, tmp_path: Path) -> None:
    snap_a = create_snapshot(clean_schedule, "Baseline Draft", notes="Initial clean state")
    sec0 = clean_schedule.sections[0]
    new_day = "Fri" if sec0.day != "Fri" else "Mon"
    edited = update_section(clean_schedule, sec0.section_id, day=new_day, is_pinned=True)
    snap_b = create_snapshot(edited, "Pinned Edit", existing_ids={snap_a.snapshot_id})

    snap_file = tmp_path / "schedule_snapshots.json"
    save_snapshots([snap_a, snap_b], snap_file)
    loaded = load_snapshots(snap_file)
    assert len(loaded) == 2
    assert loaded[0].name == "Baseline Draft"
    assert loaded[1].snapshot_id != loaded[0].snapshot_id

    diff = compare_schedules_diff(loaded[0].to_schedule(), loaded[1].to_schedule(), label_a="A", label_b="B")
    assert diff["added_count"] == 0
    assert diff["removed_count"] == 0
    assert diff["modified_count"] == 1
    assert not diff["changes_df"].empty
    assert sec0.section_id in list(diff["changes_df"]["Class ID"])


def test_final_exam_timetable_generator_zero_conflicts_and_exports(clean_schedule: SemesterSchedule) -> None:
    res = generate_exam_timetable(clean_schedule, exam_start_date=date(2026, 5, 11), num_days=5)
    assert res.student_conflict_count == 0
    assert res.room_conflict_count == 0
    assert len(res.slots) + len(res.unscheduled_section_ids) == len(clean_schedule.sections)
    assert len(res.slots) == len(clean_schedule.sections)
    assert all(e.exam_date.weekday() < 5 for e in res.slots)
    # Zero proctor double-bookings within the same exam block
    seen_proctors: set[tuple[date, int, str]] = set()
    for e in res.slots:
        if e.proctor_name != "Proctor Needed":
            key = (e.exam_date, e.start_hour, e.proctor_name)
            assert key not in seen_proctors, f"Duplicate proctor assignment: {key}"
            seen_proctors.add(key)

    events = exam_result_to_special_events(res)
    assert len(events) == len(res.slots)
    assert all(ev.event_type == "examination" for ev in events)

    csv_text = export_exam_timetable_csv(res)
    assert "exam_id,exam_date,time_slot,course_id" in csv_text
    html_text = export_exam_timetable_html(res)
    assert "<!DOCTYPE html>" in html_text
    assert "Final Exam Timetable" in html_text


def test_what_if_simulations_are_non_destructive(clean_schedule: SemesterSchedule) -> None:
    before_dump = clean_schedule.to_dict()

    bldg = clean_schedule.rooms[0].building
    closure = simulate_building_closure(clean_schedule, bldg, floor=1)
    assert closure["scenario_type"] == "building_closure"
    assert closure["impacted_sections_count"] > 0
    assert closure["auto_resolved_count"] + closure["unresolved_count"] == closure["impacted_sections_count"]

    active_ids = [i.instructor_id for i in clean_schedule.instructors if i.is_active][:2]
    absences = simulate_teacher_absences(clean_schedule, active_ids)
    assert absences["scenario_type"] == "teacher_absences"
    assert absences["impacted_sections_count"] > 0
    assert absences["auto_resolved_count"] + absences["unresolved_count"] == absences["impacted_sections_count"]

    surge = simulate_enrollment_surge(clean_schedule, [clean_schedule.courses[0].course_id], surge_pct=25)
    assert surge["scenario_type"] == "enrollment_surge"
    assert surge["impacted_students_count"] > 0

    susp = simulate_day_suspension(clean_schedule, "Mon")
    assert susp["scenario_type"] == "day_suspension"
    assert susp["auto_resolved_count"] + susp["unresolved_count"] == susp["impacted_sections_count"]

    # Confirm original schedule was never mutated
    assert clean_schedule.to_dict() == before_dump

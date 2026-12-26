from __future__ import annotations

import copy
from datetime import date
from pathlib import Path

import pytest

from src.analytics_suite import global_search_schedule
from src.config import (
    atomic_write_text,
    csv_safe_cell,
    safe_filename_slug,
    validate_http_url,
    verify_admin_passcode,
)
from src.dashboard import apply_edit, create_workbench_state, reset_workbench
from src.editor import lay_off_instructor
from src.generator import load_dataset
from src.governance_suite import create_audit_entry, export_audit_log_csv
from src.healthcheck import run_preflight_checks
from src.io_export import export_sections_to_csv, import_sections_from_csv
from src.irregular_resolver import apply_replacement_course
from src.ml_model import train_and_evaluate_risk_model
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student
from src.planning_suite import simulate_building_closure
from src.qr_code import build_room_deep_link
from src.teacher_availability import (
    TeacherOpsStore,
    evaluate_teacher_status,
    set_manual_status,
)


@pytest.fixture(scope="module")
def bundle():
    return load_dataset("data")


def test_csv_formula_injection_and_unknown_student_import(bundle) -> None:
    assert csv_safe_cell("=CMD|' /C calc'!A0").startswith("'=CMD")
    assert csv_safe_cell("+1+1").startswith("'+")
    assert csv_safe_cell("-2+3").startswith("'-")
    assert csv_safe_cell("@SUM(A1:A2)").startswith("'@")
    assert csv_safe_cell("CS101") == "CS101"
    assert csv_safe_cell(42) == 42

    sched = copy.deepcopy(bundle.clean_semesters[-1])
    sched.courses[0].name = "=HYPERLINK(\"http://evil.example\")"
    exported = export_sections_to_csv(sched)
    assert "'=HYPERLINK" in exported

    aud_csv = export_audit_log_csv([create_audit_entry("=1+1 formula payload")])
    assert "'=1+1 formula payload" in aud_csv

    bad_csv = "\n".join([
        "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour,student_ids",
        f"SEC-BAD,{sched.courses[0].course_id},{sched.instructors[0].instructor_id},{sched.rooms[0].room_id},Mon,8,10,GHOST-999",
    ])
    with pytest.raises(ValueError, match="Unknown student_id"):
        import_sections_from_csv(sched, bad_csv, mode="merge")


def test_role_privacy_search_and_teacher_leave_notes(bundle) -> None:
    sched = copy.deepcopy(bundle.clean_semesters[-1])
    target_inst = sched.instructors[0]
    target_sec = next(s for s in sched.sections if s.instructor_id == target_inst.instructor_id)
    surname = target_inst.name.split()[-1]

    # Student searching teacher surname must NOT discover exact section/course bindings
    stu_hits = global_search_schedule(sched, surname, role="Student", max_results=20)
    assert all(h["kind"] != "student" for h in stu_hits)
    assert not any(h["kind"] == "section" and h["entity_id"] == target_sec.section_id for h in stu_hits)

    # Private off_campus override notes must stay hidden from Students
    store = set_manual_status(
        TeacherOpsStore(), target_inst.instructor_id, status="off_campus", note="Medical appointment", effective_date=date(2026, 5, 11)
    )
    stu_view = evaluate_teacher_status(sched, store, target_inst.instructor_id, date(2026, 5, 11), 9 * 60, role="Student")
    adm_view = evaluate_teacher_status(sched, store, target_inst.instructor_id, date(2026, 5, 11), 9 * 60, role="Administrator")
    assert "Medical appointment" not in stu_view["detail"]
    assert "Medical appointment" in adm_view["detail"]


def test_qr_url_validation_and_env_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="http:// or https://"):
        validate_http_url("javascript:alert(1)")
    with pytest.raises(ValueError, match="http:// or https://"):
        build_room_deep_link("A101", base_url="file:///etc/passwd")

    monkeypatch.setenv("SCHEDULER_PUBLIC_URL", "https://campus.example.edu/")
    link = build_room_deep_link("A101")
    assert link == "https://campus.example.edu/?room=A101"
    assert safe_filename_slug("../../weird room!.html") == "weird_room_html"


def test_building_closure_relocates_outside_large_building(bundle) -> None:
    clean = bundle.clean_semesters[-1]
    res = simulate_building_closure(clean, "Bldg-A", floor=None)
    assert res["impacted_sections_count"] > 0
    assert res["auto_resolved_count"] > 0
    # Relocated sections must not remain inside Bldg-A
    bldg_a_rooms = {r.room_id for r in clean.rooms if r.building == "Bldg-A"}
    relocated_ids = {r["Class ID"] for r in res["plan_rows"] if r["Status"] == "Auto-Relocated"}
    for sec in res["proposed_schedule"].sections:
        if sec.section_id in relocated_ids:
            assert sec.room_id not in bldg_a_rooms


def test_ml_single_class_resilience_and_replacement_validation(bundle) -> None:
    sems = copy.deepcopy(bundle.clean_semesters)
    for sem in sems:
        sem.student_outcomes = {sid: 0 for sid in sem.student_outcomes}
    risk_rep = train_and_evaluate_risk_model(sems, seed=42)
    assert len(risk_rep["predictions"]) == len(sems[-1].students)
    assert all(p["risk_score"] == 0.0 for p in risk_rep["predictions"])

    # Replacement course must reject lab-in-non-lab and already-completed courses
    mini = SemesterSchedule(
        semester_id=1,
        courses=[
            Course("CS101", "Intro", 3, False, [], 1),
            Course("CS102L", "Lab", 3, True, [], 1),
        ],
        rooms=[Room("R1", "Bldg-A", 0.0, 0.0, 30, False, floor=1)],
        instructors=[Instructor("I1", "Prof. One", "CS", is_active=True)],
        students=[Student("S1", True, 1, ["CS101"], None)],
        sections=[
            Section("SEC-DONE", "CS101", "I1", "R1", "Mon", 8, 10, []),
            Section("SEC-BADLAB", "CS102L", "I1", "R1", "Tue", 8, 10, []),
        ],
        student_outcomes={"S1": 0},
    )
    with pytest.raises(ValueError, match="already completed"):
        apply_replacement_course(mini, "S1", "SEC-DONE")
    with pytest.raises(ValueError, match="not in a lab room"):
        apply_replacement_course(mini, "S1", "SEC-BADLAB")


def test_component_source_guards_atomic_write_and_preflight(tmp_path: Path, bundle) -> None:
    for rel in ("src/components/schedule_grid/index.html", "src/components/floorplan_canvas/index.html"):
        txt = Path(rel).read_text(encoding="utf-8")
        assert "source !== window.parent" in txt

    out = atomic_write_text(tmp_path / "test.json", '{"ok": true}\n')
    assert out.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert not list(tmp_path.glob("*.tmp"))

    # Reset preserves audit entries and adds a Reset record
    clean = bundle.clean_semesters[-1]
    wb = create_workbench_state(clean)
    wb = apply_edit(wb, lay_off_instructor(clean, clean.instructors[0].instructor_id, unassign_sections=False), "Test edit")
    wb_rst = reset_workbench(wb)
    assert len(wb_rst.audit_entries) == 2
    assert wb_rst.audit_entries[-1].category == "Reset"

    # Preflight check passes on repo data/ and auto-bootstraps an empty directory
    repo_check = run_preflight_checks(data_dir="data", ops_dir=tmp_path)
    assert repo_check["ok"] is True

    boot_dir = tmp_path / "fresh_data"
    boot_check = run_preflight_checks(data_dir=boot_dir, ops_dir=boot_dir, bootstrap_missing=True)
    assert boot_check["ok"] is True
    assert (boot_dir / "clean_schedule.json").is_file()


def test_admin_passcode_gate_in_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SCHEDULER_ADMIN_PASSCODE", "campus-secret-2026")
    assert verify_admin_passcode("wrong") is False
    assert verify_admin_passcode("campus-secret-2026") is True

    dashboard_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
    at = AppTest.from_file(str(dashboard_path), default_timeout=45)
    at.run()
    assert len(at.exception) == 0
    # While locked, effective role drops to Student (only Schedules + Campus Map accessible)
    assert list(at.radio(key="active_section").options) == ["Schedules", "Campus Map"]

    # Unlock with passcode -> Administrator unlocks all 4 sections
    at.text_input(key="ui_admin_passcode_input").set_value("campus-secret-2026")
    at.button(key="ui_admin_unlock_btn").click().run()
    assert len(at.exception) == 0
    assert list(at.radio(key="active_section").options) == ["Home & Fix", "Schedules", "Campus Map", "Reports & Export"]

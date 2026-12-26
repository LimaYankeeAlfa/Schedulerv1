from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.campus_map import remove_room_lock, seed_default_campus_ops, set_room_lock
from src.checker import check_schedule
from src.dashboard import apply_edit, create_workbench_state, redo_edit, undo_edit
from src.editor import drop_student, lay_off_instructor
from src.generator import load_dataset
from src.governance_suite import (
    apply_batch_auto_resize_rooms,
    apply_batch_auto_staff,
    apply_batch_pin,
    apply_batch_shift,
    apply_surgical_fix,
    build_surgical_fix_queue,
    create_audit_entry,
    evaluate_publish_readiness,
    export_audit_log_csv,
    export_readiness_signoff_html,
    filter_sections_for_batch,
    load_governance_store,
    preview_batch_shift,
    record_approval_signoff,
    save_governance_store,
)
from src.models import SemesterSchedule


def _snapshot_data_hashes() -> dict[str, str]:
    data_dir = Path("data")
    names = ("clean_schedule.json", "dirty_schedule.json", "ground_truth_errors.json", "eval_report.json")
    return {n: hashlib.sha256((data_dir / n).read_bytes()).hexdigest() for n in names if (data_dir / n).exists()}


@pytest.fixture(scope="module")
def bundle():
    return load_dataset("data")


def test_batch_operations_and_shift_preview(bundle) -> None:
    clean: SemesterSchedule = bundle.clean_semesters[-1]
    mon_secs = filter_sections_for_batch(clean, day="Mon")
    assert mon_secs
    ids = [s.section_id for s in mon_secs[:3]]

    pinned_sched, pin_info = apply_batch_pin(clean, ids, pinned=True)
    assert pin_info["changed_count"] == len(ids)
    assert all(s.is_pinned for s in pinned_sched.sections if s.section_id in set(ids))

    # Pinned classes are skipped during batch shift preview
    prev_pinned = preview_batch_shift(pinned_sched, ids, hour_delta=1)
    assert prev_pinned["moved_count"] == 0
    assert prev_pinned["skipped_count"] == len(ids)

    # Unlocked shift moves sections cleanly
    shifted, shift_info = apply_batch_shift(clean, ids, hour_delta=1)
    assert shift_info["moved_count"] >= 1
    assert shifted.sections != clean.sections

    # Batch auto-staff restores laid-off instructor sections
    inst_id = next(s.instructor_id for s in clean.sections if s.instructor_id)
    disrupted = lay_off_instructor(clean, inst_id, unassign_sections=False)
    unstaffed = filter_sections_for_batch(disrupted, status_filter="Needs Teacher")
    assert unstaffed
    staffed, staff_info = apply_batch_auto_staff(disrupted)
    assert staff_info["staffed_count"] > 0

    # Batch auto-resize on dirty schedule moves room-problem sections
    dirty: SemesterSchedule = bundle.dirty_semesters[-1]
    resized, res_info = apply_batch_auto_resize_rooms(dirty)
    assert res_info["targeted_count"] >= res_info["moved_count"]
    assert isinstance(resized, SemesterSchedule)


def test_surgical_fix_queue_reduces_hard_errors(bundle) -> None:
    dirty: SemesterSchedule = bundle.dirty_semesters[-1]
    # Add a dropped student enrollment so all fix types are exercised
    stu_id = next(sid for s in dirty.sections for sid in s.student_ids)
    dirty_plus = drop_student(dirty, stu_id, remove_from_sections=False)

    fixes = build_surgical_fix_queue(dirty_plus, max_fixes=25)
    assert fixes
    before_hard = sum(1 for e in check_schedule(dirty_plus) if e.severity == "hard")

    cur = dirty_plus
    applied = 0
    for fx in fixes[:5]:
        cur, msg = apply_surgical_fix(cur, fx)
        assert "Surgical fix:" in msg
        applied += 1
    after_hard = sum(1 for e in check_schedule(cur) if e.severity == "hard")
    assert applied == 5
    assert after_hard < before_hard


def test_publish_readiness_signoff_audit_and_room_lock_removal(bundle, tmp_path: Path) -> None:
    dirty: SemesterSchedule = bundle.dirty_semesters[-1]
    clean: SemesterSchedule = bundle.clean_semesters[-1]

    rd_dirty = evaluate_publish_readiness(dirty)
    assert rd_dirty["can_publish"] is False
    assert rd_dirty["critical_failed"] > 0
    with pytest.raises(ValueError, match="Cannot sign off"):
        record_approval_signoff(dirty, "Registrar")

    rd_clean = evaluate_publish_readiness(clean)
    assert rd_clean["can_publish"] is True
    assert rd_clean["critical_failed"] == 0
    assert rd_clean["readiness_score"] >= 75.0

    rec = record_approval_signoff(clean, "Dean Rivera", notes="Approved for fall release")
    assert rec.schedule_fingerprint == rd_clean["fingerprint"]

    aud = [create_audit_entry("Cleared conflicts", hard_before=5, hard_after=0)]
    gov_path = tmp_path / "governance_ops.json"
    save_governance_store(aud, [rec], gov_path)
    l_aud, l_apr = load_governance_store(gov_path)
    assert len(l_aud) == 1 and len(l_apr) == 1
    assert "timestamp,actor_role,category" in export_audit_log_csv(l_aud)
    html_rep = export_readiness_signoff_html(clean, rd_clean, l_apr, l_aud)
    assert "Dean Rivera" in html_rep and rec.schedule_fingerprint in html_rep

    # Verify individual maintenance lock removal
    c_store = seed_default_campus_ops(clean)
    rid = clean.rooms[0].room_id
    c_store, lk1 = set_room_lock(c_store, rid, reason="maintenance", note="HVAC", event_date="2026-05-12", start_min=540, end_min=600)
    c_store, lk2 = set_room_lock(c_store, rid, reason="locked", note="Exam prep", event_date="2026-05-13", start_min=600, end_min=660)
    assert len(c_store.room_locks) == 2
    c_store = remove_room_lock(c_store, lk1.lock_id)
    assert [lk.lock_id for lk in c_store.room_locks] == [lk2.lock_id]

    # Verify WorkbenchState undo/redo + audit tracking
    wb = create_workbench_state(clean)
    assert redo_edit(wb) is wb
    wb1 = apply_edit(wb, lay_off_instructor(clean, clean.instructors[0].instructor_id, unassign_sections=False), "Test layoff")
    assert len(wb1.history) == 1 and len(wb1.audit_entries) == 1 and wb1.redo_stack == []
    wb2 = undo_edit(wb1)
    assert len(wb2.history) == 0 and len(wb2.redo_stack) == 1
    wb3 = redo_edit(wb2)
    assert len(wb3.history) == 1 and len(wb3.redo_stack) == 0


def test_dashboard_ten_functionalities_apptest_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    before_hashes = _snapshot_data_hashes()
    dashboard_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
    at = AppTest.from_file(str(dashboard_path), default_timeout=45)
    at.run()
    assert len(at.exception) == 0

    # Global Search bar works without error
    at.text_input(key="global_search_query").set_value("A101").run()
    assert len(at.exception) == 0
    at.button(key="global_search_clear_btn").click().run()
    assert len(at.exception) == 0

    # Traverse new Exams & Audit submode and Problems & Fixes surgical queue
    at.radio(key="active_section").set_value("Reports & Export").run()
    assert len(at.exception) == 0
    at.radio(key="reports_mode").set_value("Exams & Audit").run()
    assert len(at.exception) == 0
    assert "last_exam_result" in at.session_state
    assert at.session_state["last_exam_result"].student_conflict_count == 0

    at.radio(key="reports_mode").set_value("Problems & Fixes").run()
    assert len(at.exception) == 0

    # Apply one surgical fix, then Undo and Redo cleanly!
    surg_btns = [b for b in at.button if b.key and b.key.startswith("surg_fix_btn_")]
    assert surg_btns
    surg_btns[0].click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["workbench_state"].history) == 1

    at.button(key="top_undo_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["workbench_state"].redo_stack) == 1

    at.button(key="top_redo_btn").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state["workbench_state"].history) == 1
    assert len(at.session_state["workbench_state"].redo_stack) == 0

    assert _snapshot_data_hashes() == before_hashes

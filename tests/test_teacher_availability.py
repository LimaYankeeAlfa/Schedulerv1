from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from src.calendar_view import DAY_NAME_BY_WEEKDAY, SpecialDateEvent, get_view_date_range
from src.editor import lay_off_instructor, update_section
from src.generator import load_dataset
from src.models import DAYS
from src.teacher_availability import (
    TEACHER_STATUSES,
    add_private_meeting,
    build_teacher_weekly_schedule_html,
    clear_manual_status,
    decide_meeting_request,
    evaluate_teacher_status,
    list_teacher_availability,
    load_teacher_ops,
    save_teacher_ops,
    seed_default_teacher_ops,
    set_manual_status,
    submit_meeting_request,
)


@pytest.fixture(scope="module")
def clean_schedule():
    return load_dataset("data").clean_semesters[-1]


def _date_for_day(day_name: str, anchor: date = date(2026, 4, 15)) -> date:
    w_start, _ = get_view_date_range("Weekly", anchor)
    return w_start + timedelta(days=list(DAYS).index(day_name))


def test_seeded_office_hours_never_overlap_classes_and_roundtrip(clean_schedule, tmp_path: Path) -> None:
    store = seed_default_teacher_ops(clean_schedule)
    assert len(store.office_hours) >= len(clean_schedule.instructors) * 2

    # Verify seeded office hours never overlap the teacher's regular classes.
    for oh in store.office_hours:
        for sec in clean_schedule.sections:
            if sec.instructor_id == oh.instructor_id and sec.day == oh.day:
                assert not (oh.start_min < sec.end_hour * 60 and sec.start_hour * 60 < oh.end_min)

    out_path = tmp_path / "teacher_ops.json"
    save_teacher_ops(store, out_path)
    reloaded = load_teacher_ops(out_path, clean_schedule)
    assert len(reloaded.office_hours) == len(store.office_hours)
    assert reloaded.to_dict() == store.to_dict()


def test_teacher_status_colors_precedence_and_role_privacy(clean_schedule) -> None:
    store = seed_default_teacher_ops(clean_schedule)
    sec = next(s for s in clean_schedule.sections if s.instructor_id)
    tid = sec.instructor_id
    class_date = _date_for_day(sec.day)
    class_min = sec.start_hour * 60 + 15

    # 1. In Class (Red) — Admin sees full course code; Student sees ONLY public label & end time.
    adm_cls = evaluate_teacher_status(clean_schedule, store, tid, class_date, class_min, role="Administrator")
    stu_cls = evaluate_teacher_status(clean_schedule, store, tid, class_date, class_min, role="Student")
    assert adm_cls["status"] == "in_class"
    assert adm_cls["course_id"] == sec.course_id
    assert sec.course_id in adm_cls["detail"]
    assert stu_cls["status"] == "in_class"
    assert stu_cls["course_id"] is None
    assert sec.course_id not in stu_cls["summary"]
    assert sec.course_id not in stu_cls["detail"]
    assert stu_cls["end_time"] is not None
    assert stu_cls["room_id"] == sec.room_id

    # 2. Holiday cancels class so teacher is no longer Red at class time.
    holiday = SpecialDateEvent("H1", "holiday", "Campus Holiday", class_date)
    hol_status = evaluate_teacher_status(clean_schedule, store, tid, class_date, class_min, special_events=[holiday])
    assert hol_status["status"] != "in_class"

    # 3. Office Hours (Green)
    oh = next(b for b in store.office_hours if b.instructor_id == tid)
    oh_date = _date_for_day(oh.day)
    green_rec = evaluate_teacher_status(clean_schedule, store, tid, oh_date, oh.start_min + 10, role="Student")
    assert green_rec["status"] == "available"

    # 4. Private Meeting (Amber) hides details from Students and other Teachers, visible to Admin.
    store, _ = add_private_meeting(
        store, tid, event_date=oh_date, start_min=oh.start_min, end_min=oh.end_min, title="Confidential HR Review"
    )
    amber_stu = evaluate_teacher_status(clean_schedule, store, tid, oh_date, oh.start_min + 10, role="Student")
    amber_adm = evaluate_teacher_status(clean_schedule, store, tid, oh_date, oh.start_min + 10, role="Administrator")
    assert amber_stu["status"] == "private_meeting"
    assert "Confidential HR Review" not in amber_stu["summary"]
    assert "Confidential HR Review" not in amber_stu["detail"]
    assert amber_adm["status"] == "private_meeting"
    assert "Confidential HR Review" in amber_adm["detail"]

    # 5. Manual Override takes precedence over active class; clearing restores Red immediately.
    store_ov = set_manual_status(store, tid, "off_campus", note="Sick leave")
    ov_rec = evaluate_teacher_status(clean_schedule, store_ov, tid, class_date, class_min, role="Student")
    assert ov_rec["status"] == "off_campus"
    assert ov_rec["is_manual_override"] is True
    store_clr = clear_manual_status(store_ov, tid)
    assert evaluate_teacher_status(clean_schedule, store_clr, tid, class_date, class_min)["status"] == "in_class"

    # 6. Immediate update when admin lays off teacher or moves class.
    laid_off = lay_off_instructor(clean_schedule, tid, unassign_sections=False)
    assert evaluate_teacher_status(laid_off, store, tid, class_date, class_min)["status"] == "off_campus"
    moved_day = next(d for d in DAYS if d != sec.day)
    moved_sched = update_section(clean_schedule, sec.section_id, day=moved_day)
    assert evaluate_teacher_status(moved_sched, store, tid, class_date, class_min)["status"] != "in_class"


def test_meeting_request_approval_books_private_meeting_and_blocks_double_book(clean_schedule) -> None:
    store = seed_default_teacher_ops(clean_schedule)
    oh = store.office_hours[0]
    oh_date = _date_for_day(oh.day)

    store, req = submit_meeting_request(
        clean_schedule,
        store,
        instructor_id=oh.instructor_id,
        requester_name="Alex Student",
        requester_role="Student",
        event_date=oh_date,
        start_min=oh.start_min,
        end_min=oh.start_min + 30,
        topic="Thesis Advising",
    )
    assert req.status == "pending"
    # Before approval, slot is still Green (Available).
    assert evaluate_teacher_status(clean_schedule, store, oh.instructor_id, oh_date, oh.start_min + 5)["status"] == "available"

    # Approving books an Amber private meeting immediately and hides topic from Students.
    store, approved = decide_meeting_request(clean_schedule, store, req.request_id, approve=True)
    assert approved.status == "approved"
    stu_after = evaluate_teacher_status(clean_schedule, store, oh.instructor_id, oh_date, oh.start_min + 5, role="Student")
    assert stu_after["status"] == "private_meeting"
    assert "Thesis Advising" not in stu_after["detail"]

    # Double-booking the same slot fails cleanly.
    with pytest.raises(ValueError, match="Conflicts with an existing meeting"):
        submit_meeting_request(
            clean_schedule,
            store,
            instructor_id=oh.instructor_id,
            requester_name="Second Student",
            requester_role="Student",
            event_date=oh_date,
            start_min=oh.start_min,
            end_min=oh.start_min + 30,
            topic="Overlap",
        )


def test_teacher_filters_and_weekly_schedule_html_privacy(clean_schedule) -> None:
    store = seed_default_teacher_ops(clean_schedule)
    sec = next(s for s in clean_schedule.sections if s.instructor_id)
    inst = next(i for i in clean_schedule.instructors if i.instructor_id == sec.instructor_id)
    target_date = _date_for_day(sec.day)
    target_min = sec.start_hour * 60 + 10

    filtered = list_teacher_availability(
        clean_schedule,
        store,
        target_date,
        target_min,
        role="Student",
        department=inst.department,
        subject=sec.course_id,
        status_filter="in_class",
    )
    assert any(r["instructor_id"] == inst.instructor_id for r in filtered)
    assert all(r["status"] == "in_class" for r in filtered)

    stu_html, stu_meta = build_teacher_weekly_schedule_html(
        clean_schedule, store, inst.instructor_id, selected_date=target_date, role="Student"
    )
    adm_html, _ = build_teacher_weekly_schedule_html(
        clean_schedule, store, inst.instructor_id, selected_date=target_date, role="Administrator"
    )
    assert "Office Hours (Click to Book)" in stu_html
    assert sec.course_id not in stu_html
    assert sec.course_id in adm_html
    assert any(m["kind"] == "office_hours" for m in stu_meta.values())
    assert set(TEACHER_STATUSES) == {"available", "in_class", "private_meeting", "off_campus"}

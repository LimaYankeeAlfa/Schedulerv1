from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import html as _html
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.admin_ux import PLAIN_ERROR_CATALOG, format_time_range_12h
from src.analytics_suite import analyze_teacher_workloads
from src.checker import check_schedule, summarize_schedule_metrics
from src.editor import unenroll_student, update_section
from src.irregular_resolver import apply_replacement_course, suggest_replacement_courses
from src.models import DAYS, HOURS, Section, SemesterSchedule, hours_overlap
from src.replacements import (
    apply_replacement_room,
    apply_substitute_teacher,
    find_replacement_rooms,
    find_substitute_teachers,
)

DEFAULT_GOVERNANCE_PATH: Path = Path("data") / "governance_ops.json"
BATCH_STATUS_FILTERS: tuple[str, ...] = (
    "All",
    "Has Conflicts",
    "Needs Teacher",
    "Overcrowded",
    "Locked (Pinned)",
    "Unlocked",
)


# ---------------------------------------------------------------------------
# Functionality #8: Batch Operations Console
# ---------------------------------------------------------------------------

def filter_sections_for_batch(
    schedule: SemesterSchedule,
    *,
    building: str | None = None,
    day: str | None = None,
    course_id: str | None = None,
    status_filter: str = "All",
) -> list[Section]:
    """Filter sections by building, day, course, or operational status for batch actions."""
    rooms = {r.room_id: r for r in schedule.rooms}
    active_insts = {i.instructor_id for i in schedule.instructors if i.is_active}
    conflict_secs: set[str] = set()
    if status_filter == "Has Conflicts":
        for err in check_schedule(schedule):
            if err.severity == "hard":
                conflict_secs.update(err.section_ids)

    matched: list[Section] = []
    for sec in sorted(schedule.sections, key=lambda s: (s.day, s.start_hour, s.course_id, s.section_id)):
        rm = rooms.get(sec.room_id)
        if building and (rm is None or rm.building != building):
            continue
        if day and sec.day != day:
            continue
        if course_id and sec.course_id != course_id:
            continue
        if status_filter == "Has Conflicts" and sec.section_id not in conflict_secs:
            continue
        if status_filter == "Needs Teacher" and (sec.instructor_id and sec.instructor_id in active_insts):
            continue
        if status_filter == "Overcrowded" and (rm is None or len(set(sec.student_ids)) <= int(rm.capacity)):
            continue
        if status_filter == "Locked (Pinned)" and not sec.is_pinned:
            continue
        if status_filter == "Unlocked" and sec.is_pinned:
            continue
        matched.append(sec)
    return matched


def apply_batch_pin(
    schedule: SemesterSchedule,
    section_ids: list[str],
    *,
    pinned: bool = True,
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Atomically lock or unlock multiple sections in one edit."""
    target_set = set(section_ids)
    updated = copy.deepcopy(schedule)
    changed = 0
    for sec in updated.sections:
        if sec.section_id in target_set and bool(sec.is_pinned) != bool(pinned):
            sec.is_pinned = bool(pinned)
            changed += 1
    verb = "Locked" if pinned else "Unlocked"
    return updated, {
        "changed_count": changed,
        "selected_count": len(target_set),
        "message": f"{verb} {changed} class(es) out of {len(target_set)} selected.",
    }


def preview_batch_shift(
    schedule: SemesterSchedule,
    section_ids: list[str],
    *,
    target_day: str | None = None,
    hour_delta: int = 0,
) -> dict[str, Any]:
    """Dry-run shifting selected unlocked classes by day or hours and report conflict impact."""
    if target_day is not None and target_day not in DAYS:
        raise ValueError(f"Invalid target_day {target_day!r}; expected one of {DAYS}.")
    before_m = summarize_schedule_metrics(schedule)
    sim = copy.deepcopy(schedule)
    target_set = set(section_ids)
    min_h, max_end = HOURS[0], HOURS[-1] + 1

    moved: list[str] = []
    skipped: list[dict[str, str]] = []
    for sec in sim.sections:
        if sec.section_id not in target_set:
            continue
        if sec.is_pinned:
            skipped.append({"section_id": sec.section_id, "reason": "Locked (pinned)"})
            continue
        new_day = target_day if target_day else sec.day
        new_s = int(sec.start_hour) + int(hour_delta)
        new_e = int(sec.end_hour) + int(hour_delta)
        if new_s < min_h or new_e > max_end:
            skipped.append({"section_id": sec.section_id, "reason": f"Out of school hours ({new_s}:00-{new_e}:00)"})
            continue
        if new_day == sec.day and new_s == sec.start_hour and new_e == sec.end_hour:
            skipped.append({"section_id": sec.section_id, "reason": "No change"})
            continue
        sec.day, sec.start_hour, sec.end_hour = new_day, new_s, new_e
        moved.append(sec.section_id)

    after_m = summarize_schedule_metrics(sim)
    return {
        "moved_ids": moved,
        "moved_count": len(moved),
        "skipped": skipped,
        "skipped_count": len(skipped),
        "before_hard_errors": int(before_m["hard_error_count"]),
        "after_hard_errors": int(after_m["hard_error_count"]),
        "hard_delta": int(after_m["hard_error_count"]) - int(before_m["hard_error_count"]),
        "proposed_schedule": sim,
        "message": f"Shifted {len(moved)} class(es) ({len(skipped)} skipped); urgent problems {before_m['hard_error_count']} -> {after_m['hard_error_count']}.",
    }


def apply_batch_shift(
    schedule: SemesterSchedule,
    section_ids: list[str],
    *,
    target_day: str | None = None,
    hour_delta: int = 0,
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Apply a batch day/hour shift to selected unlocked classes."""
    preview = preview_batch_shift(schedule, section_ids, target_day=target_day, hour_delta=hour_delta)
    return preview["proposed_schedule"], preview


def apply_batch_auto_staff(
    schedule: SemesterSchedule,
    section_ids: list[str] | None = None,
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Automatically assign top conflict-free active teachers to all unstaffed classes."""
    updated = copy.deepcopy(schedule)
    active_insts = {i.instructor_id for i in updated.instructors if i.is_active}
    filter_set = set(section_ids) if section_ids is not None else None
    targets = [
        s.section_id for s in sorted(updated.sections, key=lambda x: x.section_id)
        if (filter_set is None or s.section_id in filter_set)
        and (not s.instructor_id or s.instructor_id not in active_insts)
    ]
    staffed: list[dict[str, str]] = []
    still_unstaffed: list[str] = []
    for sid in targets:
        subs = find_substitute_teachers(updated, sid, max_results=3)
        if subs:
            best = subs[0]
            updated = apply_substitute_teacher(updated, sid, best["instructor_id"])
            staffed.append({"section_id": sid, "instructor_id": best["instructor_id"], "instructor_name": best["name"]})
        else:
            still_unstaffed.append(sid)
    return updated, {
        "targeted_count": len(targets),
        "staffed_count": len(staffed),
        "still_unstaffed": still_unstaffed,
        "staffed": staffed,
        "message": f"Auto-staffed {len(staffed)} of {len(targets)} unstaffed class(es)" + (f" ({len(still_unstaffed)} still need a teacher)." if still_unstaffed else "."),
    }


def apply_batch_auto_resize_rooms(
    schedule: SemesterSchedule,
    section_ids: list[str] | None = None,
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Move overcrowded or lab-mismatched classes to open, valid conflict-free rooms."""
    updated = copy.deepcopy(schedule)
    rooms = {r.room_id: r for r in updated.rooms}
    courses = {c.course_id: c for c in updated.courses}
    filter_set = set(section_ids) if section_ids is not None else None

    targets: list[str] = []
    for s in sorted(updated.sections, key=lambda x: x.section_id):
        if filter_set is not None and s.section_id not in filter_set:
            continue
        if s.is_pinned:
            continue
        rm = rooms.get(s.room_id)
        course = courses.get(s.course_id)
        need_lab = bool(course.requires_lab) if course else False
        overcrowded = rm is None or len(set(s.student_ids)) > int(rm.capacity)
        lab_bad = rm is None or (need_lab and not rm.is_lab)
        if overcrowded or lab_bad:
            targets.append(s.section_id)

    moved: list[dict[str, str]] = []
    unresolved: list[str] = []
    for sid in targets:
        cands = find_replacement_rooms(updated, sid, max_results=3)
        if cands:
            best = cands[0]
            updated = apply_replacement_room(updated, sid, best["room_id"])
            moved.append({"section_id": sid, "to_room_id": best["room_id"]})
        else:
            unresolved.append(sid)

    return updated, {
        "targeted_count": len(targets),
        "moved_count": len(moved),
        "unresolved": unresolved,
        "moved": moved,
        "message": f"Reassigned rooms for {len(moved)} of {len(targets)} room-problem class(es)" + (f" ({len(unresolved)} need manual rescheduling)." if unresolved else "."),
    }


# ---------------------------------------------------------------------------
# Functionality #9: Smart Surgical Conflict Resolution Advisor
# ---------------------------------------------------------------------------

def _find_clean_slot_for_section(schedule: SemesterSchedule, sec: Section) -> tuple[str, int, int, str] | None:
    """Find a zero-conflict (day, start_hour, end_hour, room_id) slot for a single section."""
    courses = {c.course_id: c for c in schedule.courses}
    course = courses.get(sec.course_id)
    need_lab = bool(course.requires_lab) if course else False
    need_seats = len(set(sec.student_ids))
    dur = max(1, int(sec.end_hour) - int(sec.start_hour))
    sec_students = set(sec.student_ids)

    valid_rooms = sorted(
        [r for r in schedule.rooms if int(r.capacity) >= need_seats and (not need_lab or r.is_lab)],
        key=lambda r: (r.room_id != sec.room_id, r.is_lab != need_lab, int(r.capacity) - need_seats, r.room_id),
    )
    if not valid_rooms:
        return None

    for day in DAYS:
        for sh in HOURS:
            eh = sh + dur
            if eh > HOURS[-1] + 1:
                continue
            # Check teacher & student conflicts at (day, sh, eh)
            blocked_rooms: set[str] = set()
            person_conflict = False
            for other in schedule.sections:
                if other.section_id == sec.section_id or other.day != day:
                    continue
                if not hours_overlap(other.start_hour, other.end_hour, sh, eh):
                    continue
                blocked_rooms.add(other.room_id)
                if sec.instructor_id and other.instructor_id == sec.instructor_id:
                    person_conflict = True
                    break
                if sec_students & set(other.student_ids):
                    person_conflict = True
                    break
            if person_conflict:
                continue
            for rm in valid_rooms:
                if rm.room_id not in blocked_rooms:
                    return (day, sh, eh, rm.room_id)
    return None


def _find_conflict_free_same_course_section(schedule: SemesterSchedule, student_id: str, from_sec: Section) -> Section | None:
    rooms = {r.room_id: r for r in schedule.rooms}
    other_enrolled = [s for s in schedule.sections if student_id in s.student_ids and s.section_id != from_sec.section_id]
    for cand in sorted(schedule.sections, key=lambda s: s.section_id):
        if cand.section_id == from_sec.section_id or cand.course_id != from_sec.course_id:
            continue
        if student_id in cand.student_ids:
            continue
        rm = rooms.get(cand.room_id)
        if rm is None or len(set(cand.student_ids)) >= int(rm.capacity):
            continue
        if any(o.day == cand.day and hours_overlap(o.start_hour, o.end_hour, cand.start_hour, cand.end_hour) for o in other_enrolled):
            continue
        return cand
    return None


def build_surgical_fix_queue(schedule: SemesterSchedule, *, max_fixes: int = 25) -> list[dict[str, Any]]:
    """Analyze each hard conflict individually and propose executable 1-click surgical micro-fixes."""
    errors = [e for e in check_schedule(schedule) if e.severity == "hard"]
    sec_by_id = {s.section_id: s for s in schedule.sections}
    seen_actions: set[tuple[str, str]] = set()
    fixes: list[dict[str, Any]] = []

    def _add_fix(
        err_cat: str,
        sec_id: str,
        problem_summary: str,
        action_label: str,
        action_type: str,
        payload: dict[str, Any],
        dedup_key: str,
    ) -> None:
        key = (action_type, dedup_key)
        if key in seen_actions:
            return
        seen_actions.add(key)
        entry = PLAIN_ERROR_CATALOG.get(err_cat, {"title": err_cat.replace("_", " ").title()})
        fixes.append({
            "fix_id": f"FIX-{len(fixes) + 1:03d}",
            "category": err_cat,
            "problem_title": entry["title"],
            "section_id": sec_id,
            "problem_summary": problem_summary,
            "action_label": action_label,
            "action_type": action_type,
            "payload": payload,
        })

    for err in errors:
        if len(fixes) >= max_fixes:
            break
        cat = err.category
        sids = [sid for sid in err.section_ids if sid in sec_by_id]
        if not sids:
            continue

        if cat == "inactive_instructor":
            sec = sec_by_id[sids[0]]
            subs = find_substitute_teachers(schedule, sec.section_id, max_results=1)
            if subs:
                sub = subs[0]
                _add_fix(
                    cat, sec.section_id,
                    f"{sec.course_id} ({sec.section_id}) has no active teacher.",
                    f"Assign {sub['name']} ({sub['department']})",
                    "assign_teacher",
                    {"section_id": sec.section_id, "instructor_id": sub["instructor_id"], "instructor_name": sub["name"]},
                    f"{sec.section_id}:{sub['instructor_id']}",
                )

        elif cat in ("room_under_capacity", "lab_in_non_lab_room", "room_time_overlap"):
            # For room_time_overlap, prefer moving the second (or unlocked) section
            target_sec = next((sec_by_id[sid] for sid in reversed(sids) if not sec_by_id[sid].is_pinned), sec_by_id[sids[-1]])
            if target_sec.is_pinned:
                continue
            rooms = find_replacement_rooms(schedule, target_sec.section_id, max_results=1)
            if rooms:
                rm = rooms[0]
                _add_fix(
                    cat, target_sec.section_id,
                    err.details,
                    f"Move {target_sec.course_id} ({target_sec.section_id}) to Room {rm['room_id']} ({rm['capacity']} seats)",
                    "move_room",
                    {"section_id": target_sec.section_id, "room_id": rm["room_id"]},
                    f"{target_sec.section_id}:{rm['room_id']}",
                )
            else:
                slot = _find_clean_slot_for_section(schedule, target_sec)
                if slot is not None:
                    d, sh, eh, rid = slot
                    _add_fix(
                        cat, target_sec.section_id,
                        err.details,
                        f"Reschedule {target_sec.course_id} to {d} {format_time_range_12h(sh, eh)} in Room {rid}",
                        "reschedule_section",
                        {"section_id": target_sec.section_id, "day": d, "start_hour": sh, "end_hour": eh, "room_id": rid},
                        f"{target_sec.section_id}:{d}:{sh}:{rid}",
                    )

        elif cat == "instructor_time_overlap":
            target_sec = next((sec_by_id[sid] for sid in reversed(sids) if not sec_by_id[sid].is_pinned), sec_by_id[sids[-1]])
            subs = find_substitute_teachers(schedule, target_sec.section_id, max_results=1)
            if subs:
                sub = subs[0]
                _add_fix(
                    cat, target_sec.section_id,
                    err.details,
                    f"Reassign {target_sec.course_id} ({target_sec.section_id}) to {sub['name']}",
                    "assign_teacher",
                    {"section_id": target_sec.section_id, "instructor_id": sub["instructor_id"], "instructor_name": sub["name"]},
                    f"{target_sec.section_id}:{sub['instructor_id']}",
                )
            elif not target_sec.is_pinned:
                slot = _find_clean_slot_for_section(schedule, target_sec)
                if slot is not None:
                    d, sh, eh, rid = slot
                    _add_fix(
                        cat, target_sec.section_id,
                        err.details,
                        f"Move {target_sec.course_id} to {d} {format_time_range_12h(sh, eh)} in Room {rid}",
                        "reschedule_section",
                        {"section_id": target_sec.section_id, "day": d, "start_hour": sh, "end_hour": eh, "room_id": rid},
                        f"{target_sec.section_id}:{d}:{sh}:{rid}",
                    )

        elif cat == "dropped_student_enrolled":
            stu_id = err.entity_id
            sec = sec_by_id[sids[0]]
            _add_fix(
                cat, sec.section_id,
                f"Dropped student {stu_id} is still on roster of {sec.course_id} ({sec.section_id}).",
                f"Remove {stu_id} from {sec.section_id}",
                "unenroll_student",
                {"student_id": stu_id, "section_id": sec.section_id},
                f"{stu_id}:{sec.section_id}",
            )

        elif cat == "missing_prerequisite":
            stu_id = err.entity_id
            sec = sec_by_id[sids[0]]
            sugs = suggest_replacement_courses(schedule, stu_id, dropped_course_id=sec.course_id, max_results=1)
            if sugs:
                sug = sugs[0]
                _add_fix(
                    cat, sec.section_id,
                    err.details,
                    f"Switch {stu_id} from {sec.course_id} to eligible {sug['course_id']} ({sug['section_id']})",
                    "replace_student_course",
                    {"student_id": stu_id, "from_section_id": sec.section_id, "to_section_id": sug["section_id"], "to_course_id": sug["course_id"]},
                    f"{stu_id}:{sec.section_id}->{sug['section_id']}",
                )
            else:
                _add_fix(
                    cat, sec.section_id,
                    err.details,
                    f"Remove {stu_id} from {sec.course_id} ({sec.section_id})",
                    "unenroll_student",
                    {"student_id": stu_id, "section_id": sec.section_id},
                    f"{stu_id}:{sec.section_id}",
                )

        elif cat == "student_time_overlap":
            stu_id = err.entity_id
            switched = False
            for sid in reversed(sids):
                alt = _find_conflict_free_same_course_section(schedule, stu_id, sec_by_id[sid])
                if alt is not None:
                    _add_fix(
                        cat, sid,
                        err.details,
                        f"Switch {stu_id} from {sid} to open {alt.section_id} ({alt.day} {format_time_range_12h(alt.start_hour, alt.end_hour)})",
                        "switch_student_section",
                        {"student_id": stu_id, "from_section_id": sid, "to_section_id": alt.section_id},
                        f"{stu_id}:{sid}->{alt.section_id}",
                    )
                    switched = True
                    break
            if not switched:
                target_sec = next((sec_by_id[sid] for sid in reversed(sids) if not sec_by_id[sid].is_pinned), None)
                if target_sec is not None:
                    slot = _find_clean_slot_for_section(schedule, target_sec)
                    if slot is not None:
                        d, sh, eh, rid = slot
                        _add_fix(
                            cat, target_sec.section_id,
                            err.details,
                            f"Move {target_sec.course_id} ({target_sec.section_id}) to {d} {format_time_range_12h(sh, eh)} in Room {rid}",
                            "reschedule_section",
                            {"section_id": target_sec.section_id, "day": d, "start_hour": sh, "end_hour": eh, "room_id": rid},
                            f"{target_sec.section_id}:{d}:{sh}:{rid}",
                        )

    return fixes


def apply_surgical_fix(schedule: SemesterSchedule, fix: dict[str, Any]) -> tuple[SemesterSchedule, str]:
    """Execute one surgical micro-fix cleanly on a deep copy and return (updated_schedule, message)."""
    atype = str(fix.get("action_type", ""))
    p = dict(fix.get("payload", {}))

    if atype == "assign_teacher":
        upd = apply_substitute_teacher(schedule, p["section_id"], p["instructor_id"])
        return upd, f"Surgical fix: assigned {p.get('instructor_name', p['instructor_id'])} to {p['section_id']}."

    if atype == "move_room":
        upd = apply_replacement_room(schedule, p["section_id"], p["room_id"])
        return upd, f"Surgical fix: moved {p['section_id']} to Room {p['room_id']}."

    if atype == "reschedule_section":
        sec = next((s for s in schedule.sections if s.section_id == p["section_id"]), None)
        if sec is None:
            raise ValueError(f"Section {p['section_id']!r} no longer exists.")
        rm = next((r for r in schedule.rooms if r.room_id == p["room_id"]), None)
        course = next((c for c in schedule.courses if c.course_id == sec.course_id), None)
        if rm is None or len(set(sec.student_ids)) > int(rm.capacity):
            raise ValueError(f"Target Room {p['room_id']} cannot seat all enrolled students.")
        if course is not None and course.requires_lab and not rm.is_lab:
            raise ValueError(f"Lab course {course.course_id} requires a lab room.")
        d, sh, eh = p["day"], int(p["start_hour"]), int(p["end_hour"])
        sec_stus = set(sec.student_ids)
        for other in schedule.sections:
            if other.section_id == sec.section_id or other.day != d:
                continue
            if not hours_overlap(other.start_hour, other.end_hour, sh, eh):
                continue
            if other.room_id == p["room_id"]:
                raise ValueError(f"Room {p['room_id']} is already occupied by {other.section_id} on {d}.")
            if sec.instructor_id and other.instructor_id == sec.instructor_id:
                raise ValueError(f"Teacher {sec.instructor_id} already teaches {other.section_id} on {d}.")
            if sec_stus & set(other.student_ids):
                raise ValueError(f"Rescheduling would create a student time overlap with {other.section_id}.")
        upd = update_section(
            schedule, p["section_id"],
            day=d, start_hour=sh, end_hour=eh, room_id=p["room_id"],
        )
        return upd, f"Surgical fix: moved {p['section_id']} to {d} {format_time_range_12h(sh, eh)} in Room {p['room_id']}."

    if atype == "unenroll_student":
        upd = unenroll_student(schedule, p["student_id"], p["section_id"])
        return upd, f"Surgical fix: removed student {p['student_id']} from {p['section_id']}."

    if atype == "replace_student_course":
        upd = apply_replacement_course(
            schedule, p["student_id"], p["to_section_id"], remove_from_section_id=p["from_section_id"],
        )
        return upd, f"Surgical fix: switched student {p['student_id']} from {p['from_section_id']} to {p['to_section_id']}."

    if atype == "switch_student_section":
        upd = copy.deepcopy(schedule)
        stu_id = p["student_id"]
        src = next((s for s in upd.sections if s.section_id == p["from_section_id"]), None)
        dst = next((s for s in upd.sections if s.section_id == p["to_section_id"]), None)
        if src is None or dst is None:
            raise ValueError("Source or destination section no longer exists.")
        dst_rm = next((r for r in upd.rooms if r.room_id == dst.room_id), None)
        if dst_rm is None or (stu_id not in dst.student_ids and len(set(dst.student_ids)) >= int(dst_rm.capacity)):
            raise ValueError(f"Destination section {dst.section_id} has no open seats.")
        for other in upd.sections:
            if other.section_id in (src.section_id, dst.section_id) or stu_id not in other.student_ids:
                continue
            if other.day == dst.day and hours_overlap(other.start_hour, other.end_hour, dst.start_hour, dst.end_hour):
                raise ValueError(f"Destination section {dst.section_id} overlaps with {other.section_id} for student {stu_id}.")
        if stu_id in src.student_ids:
            src.student_ids = [s for s in src.student_ids if s != stu_id]
        if stu_id not in dst.student_ids:
            dst.student_ids.append(stu_id)
        return upd, f"Surgical fix: switched student {stu_id} from {src.section_id} to {dst.section_id}."

    raise ValueError(f"Unsupported surgical fix action_type: {atype!r}.")


def apply_all_safe_surgical_fixes(
    schedule: SemesterSchedule,
    *,
    max_rounds: int = 30,
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Iteratively apply safe surgical micro-fixes that strictly reduce hard errors without full reshuffling."""
    cur = copy.deepcopy(schedule)
    before_hard = int(summarize_schedule_metrics(cur)["hard_error_count"])
    applied_msgs: list[str] = []

    for _ in range(max(1, int(max_rounds))):
        cur_hard = int(summarize_schedule_metrics(cur)["hard_error_count"])
        if cur_hard == 0:
            break
        queue = build_surgical_fix_queue(cur, max_fixes=15)
        if not queue:
            break
        progressed = False
        for fx in queue:
            try:
                cand, msg = apply_surgical_fix(cur, fx)
            except ValueError:
                continue
            cand_hard = int(summarize_schedule_metrics(cand)["hard_error_count"])
            if cand_hard < cur_hard:
                cur = cand
                applied_msgs.append(msg)
                progressed = True
                break
        if not progressed:
            break

    after_hard = int(summarize_schedule_metrics(cur)["hard_error_count"])
    return cur, {
        "applied_count": len(applied_msgs),
        "applied_messages": applied_msgs,
        "before_hard": before_hard,
        "after_hard": after_hard,
        "message": f"Applied {len(applied_msgs)} safe surgical fix(es): urgent problems {before_hard} -> {after_hard}.",
    }


def run_smart_autopilot(
    schedule: SemesterSchedule,
    *,
    time_limit_seconds: float = 10.0,
    seed: int = 42,
    max_rebalance_steps: int = 12,
    max_rightsize_steps: int = 12,
) -> dict[str, Any]:
    """1-click full campus Auto-Pilot: CP-SAT conflict repair + faculty load rebalance + room right-sizing."""
    from src.analytics_suite import (
        apply_workload_transfer,
        build_room_efficiency_scorecard,
        suggest_room_rightsizing,
        suggest_workload_transfers,
    )
    from src.optimizer import optimize_schedule

    before_rd = evaluate_publish_readiness(schedule)
    before_wl = analyze_teacher_workloads(schedule)
    before_eff = build_room_efficiency_scorecard(schedule)

    opt = optimize_schedule(schedule, time_limit_seconds=time_limit_seconds, seed=seed)
    cur = copy.deepcopy(opt.optimized_schedule)
    base_hard = int(summarize_schedule_metrics(cur)["hard_error_count"])

    rebalanced_count = 0
    for _ in range(max(0, int(max_rebalance_steps))):
        proposals = suggest_workload_transfers(cur, max_results=4)
        if not proposals:
            break
        cur_eq = float(analyze_teacher_workloads(cur)["equity_score"])
        moved = False
        for prop in proposals:
            try:
                cand = apply_workload_transfer(cur, prop["section_id"], prop["to_instructor_id"])
            except ValueError:
                continue
            if int(summarize_schedule_metrics(cand)["hard_error_count"]) <= base_hard and float(analyze_teacher_workloads(cand)["equity_score"]) > cur_eq:
                cur = cand
                rebalanced_count += 1
                moved = True
                break
        if not moved:
            break

    rightsized_count = 0
    for _ in range(max(0, int(max_rightsize_steps))):
        swaps = suggest_room_rightsizing(cur, max_results=4)
        if not swaps:
            break
        moved = False
        for sw in swaps:
            try:
                cand = apply_replacement_room(cur, sw["section_id"], sw["to_room_id"])
            except ValueError:
                continue
            if int(summarize_schedule_metrics(cand)["hard_error_count"]) <= base_hard:
                cur = cand
                rightsized_count += 1
                moved = True
                break
        if not moved:
            break

    after_rd = evaluate_publish_readiness(cur)
    after_wl = analyze_teacher_workloads(cur)
    after_eff = build_room_efficiency_scorecard(cur)

    return {
        "optimized_schedule": cur,
        "opt_result": opt,
        "before_readiness": float(before_rd["readiness_score"]),
        "after_readiness": float(after_rd["readiness_score"]),
        "before_equity": float(before_wl["equity_score"]),
        "after_equity": float(after_wl["equity_score"]),
        "before_seat_fill": float(before_eff["avg_seat_fill_pct"]),
        "after_seat_fill": float(after_eff["avg_seat_fill_pct"]),
        "rebalanced_count": rebalanced_count,
        "rightsized_count": rightsized_count,
        "summary": (
            f"Smart Auto-Pilot complete: Readiness {before_rd['readiness_score']:.0f}% -> {after_rd['readiness_score']:.0f}%, "
            f"Urgent {opt.before_metrics['hard_error_count']} -> {base_hard}, "
            f"Faculty Equity {before_wl['equity_score']:.1f}% -> {after_wl['equity_score']:.1f}% ({rebalanced_count} transfer(s)), "
            f"Seat Fill {before_eff['avg_seat_fill_pct']:.1f}% -> {after_eff['avg_seat_fill_pct']:.1f}% ({rightsized_count} room swap(s))."
        ),
    }


# ---------------------------------------------------------------------------
# Functionality #10: Publish Readiness Checklist, Sign-Off & Audit Trail
# ---------------------------------------------------------------------------

@dataclass
class AuditEntry:
    timestamp: str
    actor_role: str
    category: str
    summary: str
    hard_before: int
    hard_after: int
    soft_before: int
    soft_after: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "actor_role": self.actor_role,
            "category": self.category,
            "summary": self.summary,
            "hard_before": int(self.hard_before),
            "hard_after": int(self.hard_after),
            "soft_before": int(self.soft_before),
            "soft_after": int(self.soft_after),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AuditEntry:
        return cls(
            timestamp=str(d["timestamp"]),
            actor_role=str(d.get("actor_role", "Administrator")),
            category=str(d.get("category", "Edit")),
            summary=str(d.get("summary", "")),
            hard_before=int(d.get("hard_before", 0)),
            hard_after=int(d.get("hard_after", 0)),
            soft_before=int(d.get("soft_before", 0)),
            soft_after=int(d.get("soft_after", 0)),
        )


@dataclass
class ApprovalRecord:
    approval_id: str
    semester_id: int
    approver_name: str
    approver_role: str
    approved_at: str
    readiness_score: float
    schedule_fingerprint: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "semester_id": int(self.semester_id),
            "approver_name": self.approver_name,
            "approver_role": self.approver_role,
            "approved_at": self.approved_at,
            "readiness_score": float(self.readiness_score),
            "schedule_fingerprint": self.schedule_fingerprint,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ApprovalRecord:
        return cls(
            approval_id=str(d["approval_id"]),
            semester_id=int(d["semester_id"]),
            approver_name=str(d["approver_name"]),
            approver_role=str(d.get("approver_role", "Administrator")),
            approved_at=str(d.get("approved_at", "")),
            readiness_score=float(d.get("readiness_score", 0.0)),
            schedule_fingerprint=str(d.get("schedule_fingerprint", "")),
            notes=str(d.get("notes", "")),
        )


def compute_schedule_fingerprint(schedule: SemesterSchedule) -> str:
    """Return a deterministic 12-character SHA-256 fingerprint of a schedule."""
    raw = json.dumps(schedule.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def evaluate_publish_readiness(
    schedule: SemesterSchedule,
    *,
    pending_room_requests: int = 0,
    pending_meeting_requests: int = 0,
    soft_warning_cap: int = 15,
    precomputed_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the 8-point institutional Publish Readiness Gate and score (0..100)."""
    m = precomputed_metrics if precomputed_metrics is not None else summarize_schedule_metrics(schedule)
    c = m["counts_by_category"]
    workload = analyze_teacher_workloads(schedule)

    room_overlaps = int(c.get("room_time_overlap", 0))
    teacher_issues = int(c.get("instructor_time_overlap", 0)) + int(c.get("inactive_instructor", 0))
    student_issues = int(c.get("student_time_overlap", 0)) + int(c.get("missing_prerequisite", 0))
    dropped_rosters = int(c.get("dropped_student_enrolled", 0))
    room_fit_issues = int(c.get("room_under_capacity", 0)) + int(c.get("lab_in_non_lab_room", 0))
    soft_cnt = int(m["soft_error_count"])
    overloaded_teachers = int(workload["overloaded_count"])
    pending_total = max(0, int(pending_room_requests)) + max(0, int(pending_meeting_requests))

    checks = [
        {"gate": "Zero Room Double-Bookings", "critical": True, "weight": 15.0, "passed": room_overlaps == 0, "detail": "All rooms conflict-free" if room_overlaps == 0 else f"{room_overlaps} room overlap(s)"},
        {"gate": "All Classes Staffed & Teacher-Safe", "critical": True, "weight": 15.0, "passed": teacher_issues == 0, "detail": "Every class has an active, free teacher" if teacher_issues == 0 else f"{teacher_issues} teacher conflict/staffing issue(s)"},
        {"gate": "Student Schedules & Prerequisites Valid", "critical": True, "weight": 15.0, "passed": student_issues == 0, "detail": "Zero student overlaps or missing prereqs" if student_issues == 0 else f"{student_issues} student conflict/prereq issue(s)"},
        {"gate": "Dropped Students Cleared From Rosters", "critical": True, "weight": 15.0, "passed": dropped_rosters == 0, "detail": "No dropped students on active rosters" if dropped_rosters == 0 else f"{dropped_rosters} dropped student enrollment(s)"},
        {"gate": "Room Capacity & Lab Rules Satisfied", "critical": True, "weight": 15.0, "passed": room_fit_issues == 0, "detail": "All classes fit seats and lab requirements" if room_fit_issues == 0 else f"{room_fit_issues} capacity/lab mismatch(es)"},
        {"gate": f"Comfort Warnings Within Cap (<= {soft_warning_cap})", "critical": False, "weight": 9.0, "passed": soft_cnt <= soft_warning_cap, "detail": f"{soft_cnt} comfort warning(s)"},
        {"gate": "Teacher Workload Equity Healthy", "critical": False, "weight": 8.0, "passed": overloaded_teachers == 0, "detail": f"Equity {workload['equity_score']}/100 ({overloaded_teachers} high-load)"},
        {"gate": "Pending Room & Meeting Requests Reviewed", "critical": False, "weight": 8.0, "passed": pending_total == 0, "detail": "No pending requests" if pending_total == 0 else f"{pending_total} pending request(s)"},
    ]

    score = round(sum(ch["weight"] for ch in checks if ch["passed"]), 1)
    critical_passed = all(ch["passed"] for ch in checks if ch["critical"])
    all_passed = all(ch["passed"] for ch in checks)
    status_label = (
        "Ready to Publish"
        if all_passed
        else ("Ready With Advisories" if critical_passed else "Blocked — Urgent Fixes Needed")
    )

    return {
        "readiness_score": score,
        "can_publish": critical_passed,
        "all_passed": all_passed,
        "status_label": status_label,
        "passed_count": sum(1 for ch in checks if ch["passed"]),
        "total_gates": len(checks),
        "critical_failed": sum(1 for ch in checks if ch["critical"] and not ch["passed"]),
        "checks": checks,
        "fingerprint": compute_schedule_fingerprint(schedule),
    }


def create_audit_entry(
    summary: str,
    *,
    actor_role: str = "Administrator",
    category: str = "Edit",
    hard_before: int = 0,
    hard_after: int = 0,
    soft_before: int = 0,
    soft_after: int = 0,
) -> AuditEntry:
    """Create a timestamped audit entry recording schedule metric impact."""
    return AuditEntry(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        actor_role=str(actor_role or "Administrator"),
        category=str(category or "Edit"),
        summary=str(summary or "").strip(),
        hard_before=int(hard_before),
        hard_after=int(hard_after),
        soft_before=int(soft_before),
        soft_after=int(soft_after),
    )


def record_approval_signoff(
    schedule: SemesterSchedule,
    approver_name: str,
    *,
    approver_role: str = "Administrator",
    notes: str = "",
    pending_room_requests: int = 0,
    pending_meeting_requests: int = 0,
    existing_approvals: list[ApprovalRecord] | None = None,
) -> ApprovalRecord:
    """Record a formal publish sign-off stamp when all critical readiness gates pass."""
    clean_name = str(approver_name or "").strip()
    if not clean_name:
        raise ValueError("Approver name is required to sign off the schedule.")
    readiness = evaluate_publish_readiness(
        schedule,
        pending_room_requests=pending_room_requests,
        pending_meeting_requests=pending_meeting_requests,
    )
    if not readiness["can_publish"]:
        raise ValueError(
            f"Cannot sign off yet: {readiness['critical_failed']} critical readiness gate(s) still failing. "
            "Fix urgent problems first."
        )
    used = {a.approval_id for a in (existing_approvals or [])}
    idx = len(used) + 1
    while f"APR-S{schedule.semester_id}-{idx:03d}" in used:
        idx += 1
    return ApprovalRecord(
        approval_id=f"APR-S{schedule.semester_id}-{idx:03d}",
        semester_id=int(schedule.semester_id),
        approver_name=clean_name,
        approver_role=str(approver_role or "Administrator"),
        approved_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        readiness_score=float(readiness["readiness_score"]),
        schedule_fingerprint=str(readiness["fingerprint"]),
        notes=str(notes or "").strip(),
    )


def save_governance_store(
    audit_entries: list[AuditEntry],
    approvals: list[ApprovalRecord],
    path: str | Path = DEFAULT_GOVERNANCE_PATH,
) -> Path:
    """Persist audit trail and approvals atomically in an isolated JSON file."""
    from src.config import atomic_write_text

    payload = {
        "audit_entries": [e.to_dict() for e in audit_entries],
        "approvals": [a.to_dict() for a in approvals],
    }
    return atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def load_governance_store(path: str | Path = DEFAULT_GOVERNANCE_PATH) -> tuple[list[AuditEntry], list[ApprovalRecord]]:
    """Load persisted audit trail and approvals if present."""
    p = Path(path)
    if not p.exists():
        return [], []
    raw = json.loads(p.read_text(encoding="utf-8"))
    return (
        [AuditEntry.from_dict(x) for x in raw.get("audit_entries", [])],
        [ApprovalRecord.from_dict(x) for x in raw.get("approvals", [])],
    )


def export_audit_log_csv(entries: list[AuditEntry]) -> str:
    """Export timestamped audit log entries to formula-safe CSV."""
    from src.config import csv_safe_cell

    buf = io.StringIO()
    cols = ["timestamp", "actor_role", "category", "summary", "hard_before", "hard_after", "soft_before", "soft_after"]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for e in entries:
        row = e.to_dict()
        writer.writerow({k: csv_safe_cell(v) for k, v in row.items()})
    return buf.getvalue()


def export_readiness_signoff_html(
    schedule: SemesterSchedule,
    readiness: dict[str, Any],
    approvals: list[ApprovalRecord],
    entries: list[AuditEntry],
) -> str:
    """Export a print-ready HTML Institutional Readiness & Audit Sign-Off Report."""
    gate_rows = "".join(
        f"<tr><td>{_html.escape(g['gate'])}</td>"
        f"<td>{'Critical' if g['critical'] else 'Advisory'}</td>"
        f"<td style='font-weight:700;color:{'#15803D' if g['passed'] else '#B91C1C'};'>{'PASS' if g['passed'] else 'FAIL'}</td>"
        f"<td>{_html.escape(g['detail'])}</td></tr>"
        for g in readiness["checks"]
    )
    apr_rows = "".join(
        f"<tr><td>{_html.escape(a.approval_id)}</td><td>{_html.escape(a.approved_at)}</td>"
        f"<td>{_html.escape(a.approver_name)} ({_html.escape(a.approver_role)})</td>"
        f"<td>{a.readiness_score:.1f}%</td><td><code>{_html.escape(a.schedule_fingerprint)}</code></td>"
        f"<td>{_html.escape(a.notes or '-')}</td></tr>"
        for a in approvals
    ) or "<tr><td colspan='6'>No formal sign-off recorded yet.</td></tr>"
    aud_rows = "".join(
        f"<tr><td>{_html.escape(e.timestamp)}</td><td>{_html.escape(e.actor_role)}</td>"
        f"<td>{_html.escape(e.category)}</td><td>{_html.escape(e.summary)}</td>"
        f"<td>{e.hard_before} &rarr; {e.hard_after}</td></tr>"
        for e in list(reversed(entries[-40:]))
    ) or "<tr><td colspan='5'>No session audit entries recorded.</td></tr>"
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Schedule Publish Readiness & Audit Report — Semester {schedule.semester_id}</title>"
        "<style>body{font-family:Inter,Segoe UI,Arial,sans-serif;margin:28px;color:#0F172A;}"
        "h1,h2{color:#1B365D;}table{width:100%;border-collapse:collapse;margin:12px 0 22px;font-size:13px;}"
        "th{background:#1B365D;color:#FFFFFF;text-align:left;padding:8px 10px;}"
        "td{border-bottom:1px solid #CBD5E1;padding:7px 10px;}code{background:#EBF1F8;padding:2px 6px;border-radius:4px;}"
        "@media print{body{margin:10mm;}}</style></head><body>"
        f"<h1>Schedule Publish Readiness &amp; Audit Report — Semester {schedule.semester_id}</h1>"
        f"<p><strong>Status:</strong> {_html.escape(readiness['status_label'])} &middot; "
        f"<strong>Score:</strong> {readiness['readiness_score']:.1f}% ({readiness['passed_count']}/{readiness['total_gates']} gates) &middot; "
        f"<strong>Schedule Hash:</strong> <code>{_html.escape(readiness['fingerprint'])}</code></p>"
        "<h2>Readiness Gate Checklist</h2><table><thead><tr><th>Gate</th><th>Level</th><th>Status</th><th>Detail</th></tr></thead>"
        f"<tbody>{gate_rows}</tbody></table>"
        "<h2>Formal Sign-Off Records</h2><table><thead><tr><th>ID</th><th>Timestamp</th><th>Approver</th><th>Score</th><th>Hash</th><th>Notes</th></tr></thead>"
        f"<tbody>{apr_rows}</tbody></table>"
        "<h2>Recent Audit Trail</h2><table><thead><tr><th>Timestamp</th><th>Role</th><th>Category</th><th>Action Summary</th><th>Urgent Issues</th></tr></thead>"
        f"<tbody>{aud_rows}</tbody></table></body></html>"
    )

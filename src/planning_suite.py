from __future__ import annotations

from collections import defaultdict
import copy
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import html as _html
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.admin_ux import format_time_range_12h
from src.calendar_view import SpecialDateEvent
from src.checker import summarize_schedule_metrics
from src.editor import add_student, lay_off_instructor
from src.models import DAYS, HOURS, Room, Section, SemesterSchedule, hours_overlap
from src.replacements import apply_replacement_room, apply_substitute_teacher, find_replacement_rooms, find_substitute_teachers

DEFAULT_SNAPSHOTS_PATH: Path = Path("data") / "schedule_snapshots.json"
EXAM_TIME_BLOCKS: tuple[tuple[int, int], ...] = ((8, 10), (11, 13), (14, 16))


# ---------------------------------------------------------------------------
# Functionality #2: Named Schedule Snapshots & Side-by-Side Diff Comparator
# ---------------------------------------------------------------------------

@dataclass
class ScheduleSnapshot:
    snapshot_id: str
    name: str
    semester_id: int
    created_at: str
    notes: str
    hard_error_count: int
    soft_error_count: int
    section_count: int
    schedule_data: dict[str, Any]

    def to_schedule(self) -> SemesterSchedule:
        return SemesterSchedule.from_dict(copy.deepcopy(self.schedule_data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "name": self.name,
            "semester_id": int(self.semester_id),
            "created_at": self.created_at,
            "notes": self.notes,
            "hard_error_count": int(self.hard_error_count),
            "soft_error_count": int(self.soft_error_count),
            "section_count": int(self.section_count),
            "schedule_data": copy.deepcopy(self.schedule_data),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ScheduleSnapshot:
        return cls(
            snapshot_id=str(d["snapshot_id"]),
            name=str(d["name"]),
            semester_id=int(d["semester_id"]),
            created_at=str(d.get("created_at", "")),
            notes=str(d.get("notes", "")),
            hard_error_count=int(d.get("hard_error_count", 0)),
            soft_error_count=int(d.get("soft_error_count", 0)),
            section_count=int(d.get("section_count", 0)),
            schedule_data=copy.deepcopy(d["schedule_data"]),
        )


def create_snapshot(
    schedule: SemesterSchedule,
    name: str,
    *,
    notes: str = "",
    existing_ids: set[str] | None = None,
) -> ScheduleSnapshot:
    """Create a named immutable snapshot of a SemesterSchedule."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Snapshot name cannot be empty.")
    used = set(existing_ids or set())
    idx = len(used) + 1
    while f"SNAP-S{schedule.semester_id}-{idx:03d}" in used:
        idx += 1
    metrics = summarize_schedule_metrics(schedule)
    return ScheduleSnapshot(
        snapshot_id=f"SNAP-S{schedule.semester_id}-{idx:03d}",
        name=clean_name,
        semester_id=int(schedule.semester_id),
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        notes=str(notes or "").strip(),
        hard_error_count=int(metrics["hard_error_count"]),
        soft_error_count=int(metrics["soft_error_count"]),
        section_count=len(schedule.sections),
        schedule_data=schedule.to_dict(),
    )


def save_snapshots(snapshots: list[ScheduleSnapshot], path: str | Path = DEFAULT_SNAPSHOTS_PATH) -> Path:
    """Atomically save snapshots to a separate JSON file (never touches original data/*.json)."""
    from src.config import atomic_write_text

    payload = {"snapshots": [s.to_dict() for s in snapshots]}
    return atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def load_snapshots(path: str | Path = DEFAULT_SNAPSHOTS_PATH) -> list[ScheduleSnapshot]:
    """Load saved schedule snapshots if present; otherwise return an empty list."""
    p = Path(path)
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    return [ScheduleSnapshot.from_dict(item) for item in raw.get("snapshots", [])]


def compare_schedules_diff(
    schedule_a: SemesterSchedule,
    schedule_b: SemesterSchedule,
    *,
    label_a: str = "Snapshot A",
    label_b: str = "Snapshot B",
) -> dict[str, Any]:
    """Compare two SemesterSchedules and report metric deltas and exact section-level changes."""
    m_a = summarize_schedule_metrics(schedule_a)
    m_b = summarize_schedule_metrics(schedule_b)

    inst_a = {i.instructor_id: i.name for i in schedule_a.instructors}
    inst_b = {i.instructor_id: i.name for i in schedule_b.instructors}
    sec_a = {s.section_id: s for s in schedule_a.sections}
    sec_b = {s.section_id: s for s in schedule_b.sections}

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for sid in sorted(set(sec_a) | set(sec_b)):
        if sid not in sec_a:
            sb = sec_b[sid]
            desc = f"{sb.day} {format_time_range_12h(sb.start_hour, sb.end_hour)} · Room {sb.room_id} · {inst_b.get(sb.instructor_id, sb.instructor_id or 'Unstaffed')}"
            item = {"change": "Added", "section_id": sid, "course_id": sb.course_id, "before": "-", "after": desc, "details": f"{len(set(sb.student_ids))} students"}
            added.append(item)
            rows.append(item)
        elif sid not in sec_b:
            sa = sec_a[sid]
            desc = f"{sa.day} {format_time_range_12h(sa.start_hour, sa.end_hour)} · Room {sa.room_id} · {inst_a.get(sa.instructor_id, sa.instructor_id or 'Unstaffed')}"
            item = {"change": "Removed", "section_id": sid, "course_id": sa.course_id, "before": desc, "after": "-", "details": f"Had {len(set(sa.student_ids))} students"}
            removed.append(item)
            rows.append(item)
        else:
            sa, sb = sec_a[sid], sec_b[sid]
            diffs: list[str] = []
            if (sa.day, sa.start_hour, sa.end_hour) != (sb.day, sb.start_hour, sb.end_hour):
                diffs.append(f"Time: {sa.day} {format_time_range_12h(sa.start_hour, sa.end_hour)} -> {sb.day} {format_time_range_12h(sb.start_hour, sb.end_hour)}")
            if sa.room_id != sb.room_id:
                diffs.append(f"Room: {sa.room_id} -> {sb.room_id}")
            if sa.instructor_id != sb.instructor_id:
                na = inst_a.get(sa.instructor_id, sa.instructor_id or "Unstaffed")
                nb = inst_b.get(sb.instructor_id, sb.instructor_id or "Unstaffed")
                diffs.append(f"Teacher: {na} -> {nb}")
            if bool(sa.is_pinned) != bool(sb.is_pinned):
                diffs.append(f"Lock: {'Locked' if sa.is_pinned else 'Unlocked'} -> {'Locked' if sb.is_pinned else 'Unlocked'}")
            st_a, st_b = set(sa.student_ids), set(sb.student_ids)
            if st_a != st_b:
                diffs.append(f"Roster: {len(st_a)} -> {len(st_b)} (+{len(st_b - st_a)}/-{len(st_a - st_b)})")
            if diffs:
                item = {
                    "change": "Changed",
                    "section_id": sid,
                    "course_id": sb.course_id,
                    "before": f"{sa.day} {format_time_range_12h(sa.start_hour, sa.end_hour)} · {sa.room_id}",
                    "after": f"{sb.day} {format_time_range_12h(sb.start_hour, sb.end_hour)} · {sb.room_id}",
                    "details": "; ".join(diffs),
                }
                modified.append(item)
                rows.append(item)

    metric_rows = [
        {"Metric": "Urgent Problems", label_a: int(m_a["hard_error_count"]), label_b: int(m_b["hard_error_count"]), "Change": int(m_b["hard_error_count"]) - int(m_a["hard_error_count"])},
        {"Metric": "Minor Warnings", label_a: int(m_a["soft_error_count"]), label_b: int(m_b["soft_error_count"]), "Change": int(m_b["soft_error_count"]) - int(m_a["soft_error_count"])},
        {"Metric": "Total Classes", label_a: len(schedule_a.sections), label_b: len(schedule_b.sections), "Change": len(schedule_b.sections) - len(schedule_a.sections)},
        {"Metric": "Avg Student Wait (hrs)", label_a: round(float(m_a["avg_gap_hours"]), 2), label_b: round(float(m_b["avg_gap_hours"]), 2), "Change": round(float(m_b["avg_gap_hours"]) - float(m_a["avg_gap_hours"]), 2)},
        {"Metric": "Room Space Used (%)", label_a: round(float(m_a["room_utilization"]) * 100.0, 1), label_b: round(float(m_b["room_utilization"]) * 100.0, 1), "Change": round((float(m_b["room_utilization"]) - float(m_a["room_utilization"])) * 100.0, 1)},
    ]

    changes_df = pd.DataFrame(rows).rename(columns={
        "change": "Change", "section_id": "Class ID", "course_id": "Course",
        "before": label_a, "after": label_b, "details": "What Changed",
    }) if rows else pd.DataFrame(columns=["Change", "Class ID", "Course", label_a, label_b, "What Changed"])

    return {
        "label_a": label_a,
        "label_b": label_b,
        "added_count": len(added),
        "removed_count": len(removed),
        "modified_count": len(modified),
        "total_changes": len(rows),
        "metrics_df": pd.DataFrame(metric_rows),
        "changes_df": changes_df,
        "hard_delta": int(m_b["hard_error_count"]) - int(m_a["hard_error_count"]),
        "soft_delta": int(m_b["soft_error_count"]) - int(m_a["soft_error_count"]),
    }


# ---------------------------------------------------------------------------
# Functionality #4: Automated Conflict-Free Final Exam Timetable Generator
# ---------------------------------------------------------------------------

@dataclass
class ExamSlot:
    exam_id: str
    section_id: str
    course_id: str
    course_name: str
    exam_date: date
    start_hour: int
    end_hour: int
    room_id: str
    building: str
    room_capacity: int
    student_count: int
    proctor_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exam_id": self.exam_id,
            "section_id": self.section_id,
            "course_id": self.course_id,
            "course_name": self.course_name,
            "exam_date": self.exam_date.isoformat(),
            "start_hour": int(self.start_hour),
            "end_hour": int(self.end_hour),
            "time_slot": format_time_range_12h(self.start_hour, self.end_hour),
            "room_id": self.room_id,
            "building": self.building,
            "room_capacity": int(self.room_capacity),
            "student_count": int(self.student_count),
            "proctor_name": self.proctor_name,
        }


@dataclass
class ExamScheduleResult:
    semester_id: int
    exam_dates: list[date]
    slots: list[ExamSlot]
    unscheduled_section_ids: list[str]
    student_conflict_count: int
    room_conflict_count: int
    students_with_heavy_exam_day: int
    df: pd.DataFrame


def _next_weekdays(start_date: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start_date
    while len(days) < max(1, int(count)):
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def generate_exam_timetable(
    schedule: SemesterSchedule,
    *,
    exam_start_date: date | None = None,
    num_days: int = 5,
    blocks: tuple[tuple[int, int], ...] = EXAM_TIME_BLOCKS,
) -> ExamScheduleResult:
    """Generate a conflict-free Final Exam schedule guaranteeing 0 student and 0 room overlaps."""
    start = exam_start_date or (date.today() + timedelta(days=7))
    exam_dates = _next_weekdays(start, max(3, min(10, int(num_days))))
    slot_keys: list[tuple[date, int, int]] = [(d, sh, eh) for d in exam_dates for (sh, eh) in blocks]

    courses = {c.course_id: c for c in schedule.courses}
    insts = {i.instructor_id: i for i in schedule.instructors}
    dropped_sids = {s.student_id for s in schedule.students if s.is_dropped}
    rooms_sorted = sorted(schedule.rooms, key=lambda r: (r.is_lab, int(r.capacity), r.room_id))

    # Active student rosters per section & conflict degree for largest-first graph coloring
    roster_by_sec: dict[str, set[str]] = {
        sec.section_id: {sid for sid in sec.student_ids if sid not in dropped_sids}
        for sec in schedule.sections
    }
    sec_conflict_deg: dict[str, int] = defaultdict(int)
    sec_list = list(schedule.sections)
    for i, s1 in enumerate(sec_list):
        r1 = roster_by_sec[s1.section_id]
        for s2 in sec_list[i + 1:]:
            if r1 & roster_by_sec[s2.section_id]:
                sec_conflict_deg[s1.section_id] += 1
                sec_conflict_deg[s2.section_id] += 1

    ordered_secs = sorted(
        sec_list,
        key=lambda s: (-sec_conflict_deg[s.section_id], -len(roster_by_sec[s.section_id]), s.course_id, s.section_id),
    )

    slot_students: dict[tuple[date, int, int], set[str]] = defaultdict(set)
    slot_rooms: dict[tuple[date, int, int], set[str]] = defaultdict(set)
    slot_proctors: dict[tuple[date, int, int], set[str]] = defaultdict(set)
    proctor_load: dict[str, int] = defaultdict(int)
    active_insts = sorted([i for i in schedule.instructors if i.is_active], key=lambda i: i.instructor_id)
    student_day_counts: dict[tuple[str, date], int] = defaultdict(int)
    assigned_slots: list[ExamSlot] = []
    unscheduled: list[str] = []

    for idx, sec in enumerate(ordered_secs, start=1):
        roster = roster_by_sec[sec.section_id]
        need_seats = len(roster)
        own_inst = insts.get(sec.instructor_id)
        own_active_id = own_inst.instructor_id if (own_inst and own_inst.is_active) else ""

        best_choice: tuple[tuple[int, int, int, int, int, int], tuple[date, int, int], Room] | None = None
        for sk_idx, sk in enumerate(slot_keys):
            edate, sh, eh = sk
            if roster & slot_students[sk]:
                continue  # Hard constraint: zero student double-booked exams
            # Pick best available room that fits all students (prefer tightest fit, non-lab first)
            chosen_room: Room | None = None
            for rm in rooms_sorted:
                if rm.room_id in slot_rooms[sk]:
                    continue
                if int(rm.capacity) >= need_seats:
                    chosen_room = rm
                    break
            if chosen_room is None:
                continue

            # Soft preference: avoid >1 exam/day, strongly avoid >=3 exams/day, keep own teacher free to proctor, balance slot usage
            heavy_3 = sum(1 for sid in roster if student_day_counts[(sid, edate)] >= 2)
            double_2 = sum(1 for sid in roster if student_day_counts[(sid, edate)] == 1)
            own_busy = 1 if (own_active_id and own_active_id in slot_proctors[sk]) else 0
            waste = int(chosen_room.capacity) - need_seats
            rank_key = (heavy_3, double_2, own_busy, len(slot_rooms[sk]), waste, sk_idx)
            if best_choice is None or rank_key < best_choice[0]:
                best_choice = (rank_key, sk, chosen_room)

        if best_choice is None:
            unscheduled.append(sec.section_id)
            continue

        _, sk, rm = best_choice
        edate, sh, eh = sk
        slot_students[sk].update(roster)
        slot_rooms[sk].add(rm.room_id)
        for sid in roster:
            student_day_counts[(sid, edate)] += 1

        course = courses.get(sec.course_id)
        # Assign a conflict-free proctor (prefer section's own teacher, else least-loaded free active teacher in same dept)
        chosen_proctor_id = ""
        if own_active_id and own_active_id not in slot_proctors[sk]:
            chosen_proctor_id = own_active_id
        else:
            own_dept = own_inst.department if own_inst else ""
            free_proctors = [i for i in active_insts if i.instructor_id not in slot_proctors[sk]]
            if free_proctors:
                free_proctors.sort(key=lambda i: (i.department != own_dept, proctor_load[i.instructor_id], i.instructor_id))
                chosen_proctor_id = free_proctors[0].instructor_id
        if chosen_proctor_id:
            slot_proctors[sk].add(chosen_proctor_id)
            proctor_load[chosen_proctor_id] += 1
            proctor = insts[chosen_proctor_id].name
        else:
            proctor = "Proctor Needed"
        assigned_slots.append(ExamSlot(
            exam_id=f"EXAM-{schedule.semester_id}-{idx:03d}",
            section_id=sec.section_id,
            course_id=sec.course_id,
            course_name=course.name if course else sec.course_id,
            exam_date=edate,
            start_hour=sh,
            end_hour=eh,
            room_id=rm.room_id,
            building=rm.building,
            room_capacity=int(rm.capacity),
            student_count=need_seats,
            proctor_name=proctor,
        ))

    assigned_slots.sort(key=lambda e: (e.exam_date, e.start_hour, e.room_id, e.section_id))

    # Independent verification of zero conflicts
    stu_conflicts = 0
    rm_conflicts = 0
    seen_rm: set[tuple[date, int, str]] = set()
    seen_stu: set[tuple[date, int, str]] = set()
    for es in assigned_slots:
        rk = (es.exam_date, es.start_hour, es.room_id)
        if rk in seen_rm:
            rm_conflicts += 1
        seen_rm.add(rk)
        for sid in roster_by_sec.get(es.section_id, set()):
            sk_s = (es.exam_date, es.start_hour, sid)
            if sk_s in seen_stu:
                stu_conflicts += 1
            seen_stu.add(sk_s)

    heavy_students = len({sid for (sid, _d), cnt in student_day_counts.items() if cnt >= 3})
    df = pd.DataFrame([
        {
            "Date": e.exam_date.isoformat(),
            "Day": e.exam_date.strftime("%a"),
            "Time": format_time_range_12h(e.start_hour, e.end_hour),
            "Course": f"{e.course_id} — {e.course_name}",
            "Class ID": e.section_id,
            "Room": f"{e.room_id} ({e.building})",
            "Seats": f"{e.student_count}/{e.room_capacity}",
            "Proctor": e.proctor_name,
        }
        for e in assigned_slots
    ]) if assigned_slots else pd.DataFrame(columns=["Date", "Day", "Time", "Course", "Class ID", "Room", "Seats", "Proctor"])

    return ExamScheduleResult(
        semester_id=int(schedule.semester_id),
        exam_dates=exam_dates,
        slots=assigned_slots,
        unscheduled_section_ids=unscheduled,
        student_conflict_count=stu_conflicts,
        room_conflict_count=rm_conflicts,
        students_with_heavy_exam_day=heavy_students,
        df=df,
    )


def exam_result_to_special_events(result: ExamScheduleResult) -> list[SpecialDateEvent]:
    """Convert generated exam slots into Calendar SpecialDateEvent entries (type='examination')."""
    events: list[SpecialDateEvent] = []
    for e in result.slots:
        events.append(SpecialDateEvent(
            event_id=f"EVT-{e.exam_id}",
            event_type="examination",
            title=f"Final Exam: {e.course_id} ({e.room_id})",
            event_date=e.exam_date,
            start_hour=e.start_hour,
            end_hour=e.end_hour,
            section_ids=[e.section_id],
            notes=f"Room {e.room_id} ({e.building}) · Proctor: {e.proctor_name} · {e.student_count} students",
        ))
    return events


def export_exam_timetable_csv(result: ExamScheduleResult) -> str:
    """Export the generated final exam timetable as clean, formula-safe CSV text."""
    from src.config import csv_safe_cell

    buf = io.StringIO()
    cols = ["exam_id", "exam_date", "time_slot", "course_id", "course_name", "section_id", "room_id", "building", "student_count", "room_capacity", "proctor_name"]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for e in result.slots:
        row = e.to_dict()
        writer.writerow({c: csv_safe_cell(row[c]) for c in cols})
    return buf.getvalue()


def export_exam_timetable_html(result: ExamScheduleResult) -> str:
    """Export a clean print-ready HTML final exam timetable sheet."""
    rows_html = "".join(
        f"<tr><td>{_html.escape(e.exam_date.strftime('%a, %b %d, %Y'))}</td>"
        f"<td>{_html.escape(format_time_range_12h(e.start_hour, e.end_hour))}</td>"
        f"<td><strong>{_html.escape(e.course_id)}</strong> — {_html.escape(e.course_name)}</td>"
        f"<td>{_html.escape(e.section_id)}</td>"
        f"<td>{_html.escape(e.room_id)} ({_html.escape(e.building)})</td>"
        f"<td>{e.student_count} / {e.room_capacity}</td>"
        f"<td>{_html.escape(e.proctor_name)}</td></tr>"
        for e in result.slots
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Final Exam Timetable — Semester {result.semester_id}</title>"
        "<style>body{font-family:Inter,Segoe UI,Arial,sans-serif;margin:28px;color:#0F172A;}"
        "h1{color:#1B365D;margin-bottom:4px;}p{color:#475569;margin-top:0;}"
        "table{width:100%;border-collapse:collapse;margin-top:16px;font-size:13px;}"
        "th{background:#1B365D;color:#FFFFFF;text-align:left;padding:9px 10px;}"
        "td{border-bottom:1px solid #CBD5E1;padding:8px 10px;}tr:nth-child(even) td{background:#F8FAFC;}"
        "@media print{body{margin:10mm;}}</style></head><body>"
        f"<h1>Final Exam Timetable — Semester {result.semester_id}</h1>"
        f"<p>{len(result.slots)} exams scheduled · {result.student_conflict_count} student conflicts · {result.room_conflict_count} room conflicts</p>"
        "<table><thead><tr><th>Date</th><th>Time</th><th>Course</th><th>Class ID</th><th>Room</th><th>Seats</th><th>Proctor</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table></body></html>"
    )


# ---------------------------------------------------------------------------
# Functionality #5: Interactive "What-If" Disruption & Emergency Simulator
# ---------------------------------------------------------------------------

def simulate_building_closure(
    schedule: SemesterSchedule,
    building: str,
    *,
    floor: int | None = None,
) -> dict[str, Any]:
    """Dry-run closing a building (or specific floor) and compute replacement rooms for displaced classes."""
    before_m = summarize_schedule_metrics(schedule)
    sim = copy.deepcopy(schedule)
    closed_rooms = {
        r.room_id for r in sim.rooms
        if r.building == building and (floor is None or int(r.floor) == int(floor))
    }
    displaced = [s for s in sorted(sim.sections, key=lambda x: (x.day, x.start_hour, x.section_id)) if s.room_id in closed_rooms]
    impacted_students = {sid for sec in displaced for sid in sec.student_ids}

    plan_rows: list[dict[str, Any]] = []
    auto_resolved = 0
    for sec in displaced:
        cands = find_replacement_rooms(sim, sec.section_id, max_results=5, exclude_room_ids=closed_rooms)
        if cands:
            best = cands[0]
            sim = apply_replacement_room(sim, sec.section_id, best["room_id"])
            auto_resolved += 1
            plan_rows.append({
                "Class ID": sec.section_id,
                "Course": sec.course_id,
                "Time": f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}",
                "Displaced From": sec.room_id,
                "Proposed Recovery": f"Move to Room {best['room_id']} ({best['building']}, Floor {best['floor']}, Seats {best['capacity']})",
                "Status": "Auto-Relocated",
            })
        else:
            plan_rows.append({
                "Class ID": sec.section_id,
                "Course": sec.course_id,
                "Time": f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}",
                "Displaced From": sec.room_id,
                "Proposed Recovery": "No open room outside closure zone at this hour — reschedule or move online",
                "Status": "Needs Reschedule",
            })

    after_m = summarize_schedule_metrics(sim)
    scope_lbl = f"{building} (Floor {floor})" if floor is not None else f"Entire {building}"
    return {
        "scenario_type": "building_closure",
        "scenario_title": f"Closure Simulation: {scope_lbl}",
        "summary": f"Closing {scope_lbl} affects {len(displaced)} classes ({len(impacted_students)} students). {auto_resolved} can relocate immediately; {len(displaced) - auto_resolved} need rescheduling.",
        "impacted_sections_count": len(displaced),
        "impacted_students_count": len(impacted_students),
        "auto_resolved_count": auto_resolved,
        "unresolved_count": len(displaced) - auto_resolved,
        "before_hard_errors": int(before_m["hard_error_count"]),
        "after_hard_errors": int(after_m["hard_error_count"]),
        "plan_rows": plan_rows,
        "plan_df": pd.DataFrame(plan_rows) if plan_rows else pd.DataFrame(columns=["Class ID", "Course", "Time", "Displaced From", "Proposed Recovery", "Status"]),
        "proposed_schedule": sim,
    }


def simulate_teacher_absences(
    schedule: SemesterSchedule,
    instructor_ids: list[str],
) -> dict[str, Any]:
    """Dry-run simultaneous absences for selected teachers and compute substitute coverage."""
    before_m = summarize_schedule_metrics(schedule)
    sim = copy.deepcopy(schedule)
    absent_set = {iid for iid in instructor_ids if any(i.instructor_id == iid for i in sim.instructors)}
    inst_names = {i.instructor_id: i.name for i in sim.instructors}
    for iid in sorted(absent_set):
        sim = lay_off_instructor(sim, iid, unassign_sections=False)

    affected = [s for s in sorted(sim.sections, key=lambda x: (x.day, x.start_hour, x.section_id)) if s.instructor_id in absent_set]
    impacted_students = {sid for sec in affected for sid in sec.student_ids}

    plan_rows: list[dict[str, Any]] = []
    auto_resolved = 0
    for sec in affected:
        orig_teacher = inst_names.get(sec.instructor_id, sec.instructor_id)
        subs = find_substitute_teachers(sim, sec.section_id, max_results=5)
        if subs:
            best = subs[0]
            sim = apply_substitute_teacher(sim, sec.section_id, best["instructor_id"])
            auto_resolved += 1
            plan_rows.append({
                "Class ID": sec.section_id,
                "Course": sec.course_id,
                "Time": f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}",
                "Absent Teacher": orig_teacher,
                "Proposed Recovery": f"Assign {best['name']} ({best['department']}) — {best['reason']}",
                "Status": "Auto-Covered",
            })
        else:
            plan_rows.append({
                "Class ID": sec.section_id,
                "Course": sec.course_id,
                "Time": f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}",
                "Absent Teacher": orig_teacher,
                "Proposed Recovery": "No conflict-free active teacher available — hire temp or reschedule",
                "Status": "Unstaffed",
            })

    after_m = summarize_schedule_metrics(sim)
    return {
        "scenario_type": "teacher_absences",
        "scenario_title": f"Teacher Absence Simulation ({len(absent_set)} absent)",
        "summary": f"{len(absent_set)} absent teacher(s) affect {len(affected)} classes ({len(impacted_students)} students). {auto_resolved} covered automatically; {len(affected) - auto_resolved} unstaffed.",
        "impacted_sections_count": len(affected),
        "impacted_students_count": len(impacted_students),
        "auto_resolved_count": auto_resolved,
        "unresolved_count": len(affected) - auto_resolved,
        "before_hard_errors": int(before_m["hard_error_count"]),
        "after_hard_errors": int(after_m["hard_error_count"]),
        "plan_rows": plan_rows,
        "plan_df": pd.DataFrame(plan_rows) if plan_rows else pd.DataFrame(columns=["Class ID", "Course", "Time", "Absent Teacher", "Proposed Recovery", "Status"]),
        "proposed_schedule": sim,
    }


def simulate_enrollment_surge(
    schedule: SemesterSchedule,
    course_ids: list[str],
    *,
    surge_pct: int = 20,
) -> dict[str, Any]:
    """Dry-run an enrollment surge on selected courses to forecast room overflows and split needs."""
    before_m = summarize_schedule_metrics(schedule)
    sim = copy.deepcopy(schedule)
    target_courses = set(course_ids) if course_ids else {c.course_id for c in sim.courses}
    courses = {c.course_id: c for c in sim.courses}
    rooms = {r.room_id: r for r in sim.rooms}

    plan_rows: list[dict[str, Any]] = []
    impacted_secs = 0
    added_students_total = 0
    auto_resolved = 0
    unresolved = 0

    from src.models import Student

    existing_stu_ids = {s.student_id for s in sim.students}
    stu_seq = len(existing_stu_ids) + 1
    for sec in sorted(sim.sections, key=lambda s: (s.course_id, s.section_id)):
        if sec.course_id not in target_courses:
            continue
        cur_n = len(set(sec.student_ids))
        extra = max(1, round(cur_n * (max(5, int(surge_pct)) / 100.0)))
        course = courses.get(sec.course_id)
        prereqs = list(course.prereqs) if course else []
        yr = int(course.year_level) if course else 1
        for _ in range(extra):
            while f"SIM-STU{stu_seq:04d}" in existing_stu_ids:
                stu_seq += 1
            new_sid = f"SIM-STU{stu_seq:04d}"
            existing_stu_ids.add(new_sid)
            stu_seq += 1
            sim.students.append(Student(
                student_id=new_sid, is_irregular=True, year_level=yr,
                completed_courses=list(prereqs), block_id=None, is_dropped=False,
            ))
            sec.student_ids.append(new_sid)
        added_students_total += extra
        impacted_secs += 1
        new_n = cur_n + extra
        rm = rooms.get(sec.room_id)
        cap = int(rm.capacity) if rm else 0
        if new_n > cap:
            bigger = [c for c in find_replacement_rooms(sim, sec.section_id, max_results=3) if c["capacity"] >= new_n]
            if bigger:
                sim = apply_replacement_room(sim, sec.section_id, bigger[0]["room_id"])
                auto_resolved += 1
                plan_rows.append({
                    "Class ID": sec.section_id,
                    "Course": sec.course_id,
                    "Surge Load": f"{cur_n} -> {new_n} seats (was cap {cap})",
                    "Proposed Recovery": f"Upgrade to Room {bigger[0]['room_id']} (cap {bigger[0]['capacity']})",
                    "Status": "Room Upgraded",
                })
            else:
                unresolved += 1
                plan_rows.append({
                    "Class ID": sec.section_id,
                    "Course": sec.course_id,
                    "Surge Load": f"{cur_n} -> {new_n} seats (cap {cap})",
                    "Proposed Recovery": "Exceeds all free rooms — split class into 2 sections",
                    "Status": "Split Needed",
                })
        else:
            auto_resolved += 1
            plan_rows.append({
                "Class ID": sec.section_id,
                "Course": sec.course_id,
                "Surge Load": f"{cur_n} -> {new_n} seats (cap {cap})",
                "Proposed Recovery": "Fits within current room capacity",
                "Status": "Absorbed",
            })

    after_m = summarize_schedule_metrics(sim)
    return {
        "scenario_type": "enrollment_surge",
        "scenario_title": f"Enrollment Surge Simulation (+{surge_pct}%)",
        "summary": f"Adding +{surge_pct}% ({added_students_total} simulated seats) across {impacted_secs} classes: {auto_resolved} absorbed or upgraded; {unresolved} require splitting.",
        "impacted_sections_count": impacted_secs,
        "impacted_students_count": added_students_total,
        "auto_resolved_count": auto_resolved,
        "unresolved_count": unresolved,
        "before_hard_errors": int(before_m["hard_error_count"]),
        "after_hard_errors": int(after_m["hard_error_count"]),
        "plan_rows": plan_rows,
        "plan_df": pd.DataFrame(plan_rows) if plan_rows else pd.DataFrame(columns=["Class ID", "Course", "Surge Load", "Proposed Recovery", "Status"]),
        "proposed_schedule": sim,
    }


def simulate_day_suspension(schedule: SemesterSchedule, day: str) -> dict[str, Any]:
    """Dry-run suspending an entire weekday (e.g. storm/holiday) and find makeup slots on other days."""
    if day not in DAYS:
        raise ValueError(f"Invalid day {day!r}; expected one of {DAYS}.")
    before_m = summarize_schedule_metrics(schedule)
    sim = copy.deepcopy(schedule)
    affected = [s for s in sorted(sim.sections, key=lambda x: (x.start_hour, x.section_id)) if s.day == day]
    impacted_students = {sid for sec in affected for sid in sec.student_ids}
    other_days = [d for d in DAYS if d != day]

    plan_rows: list[dict[str, Any]] = []
    auto_resolved = 0

    for sec in affected:
        orig_s, orig_e = int(sec.start_hour), int(sec.end_hour)
        dur = max(1, orig_e - orig_s)
        sec_students = set(sec.student_ids)
        found_slot: tuple[str, int, int] | None = None
        for d in other_days:
            for sh in HOURS:
                eh = sh + dur
                if eh > HOURS[-1] + 1:
                    continue
                conflict = False
                for other in sim.sections:
                    if other.section_id == sec.section_id or other.day != d:
                        continue
                    if not hours_overlap(other.start_hour, other.end_hour, sh, eh):
                        continue
                    if other.room_id == sec.room_id or (sec.instructor_id and other.instructor_id == sec.instructor_id):
                        conflict = True
                        break
                    if sec_students & set(other.student_ids):
                        conflict = True
                        break
                if not conflict:
                    found_slot = (d, sh, eh)
                    break
            if found_slot is not None:
                break

        if found_slot is not None:
            nd, nsh, neh = found_slot
            sec.day, sec.start_hour, sec.end_hour = nd, nsh, neh
            auto_resolved += 1
            plan_rows.append({
                "Class ID": sec.section_id,
                "Course": sec.course_id,
                "Original Slot": f"{day} {format_time_range_12h(orig_s, orig_e)}",
                "Proposed Recovery": f"Makeup on {nd} {format_time_range_12h(nsh, neh)} in Room {sec.room_id} (0 conflicts)",
                "Status": "Makeup Slot Found",
            })
        else:
            plan_rows.append({
                "Class ID": sec.section_id,
                "Course": sec.course_id,
                "Original Slot": f"{day} {format_time_range_12h(orig_s, orig_e)}",
                "Proposed Recovery": "No conflict-free weekday makeup slot in same room — use Saturday/online makeup",
                "Status": "Manual Makeup Needed",
            })

    after_m = summarize_schedule_metrics(sim)
    return {
        "scenario_type": "day_suspension",
        "scenario_title": f"Day Suspension Simulation ({day})",
        "summary": f"Suspending {day} displaces {len(affected)} classes ({len(impacted_students)} students). {auto_resolved} have conflict-free weekday makeup slots; {len(affected) - auto_resolved} need manual/online makeup.",
        "impacted_sections_count": len(affected),
        "impacted_students_count": len(impacted_students),
        "auto_resolved_count": auto_resolved,
        "unresolved_count": len(affected) - auto_resolved,
        "before_hard_errors": int(before_m["hard_error_count"]),
        "after_hard_errors": int(after_m["hard_error_count"]),
        "plan_rows": plan_rows,
        "plan_df": pd.DataFrame(plan_rows) if plan_rows else pd.DataFrame(columns=["Class ID", "Course", "Original Slot", "Proposed Recovery", "Status"]),
        "proposed_schedule": sim,
    }

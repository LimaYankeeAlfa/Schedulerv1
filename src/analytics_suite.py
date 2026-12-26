from __future__ import annotations

from collections import defaultdict
import copy
import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.admin_ux import format_time_range_12h
from src.models import DAYS, HOURS, Course, Instructor, Room, Section, SemesterSchedule, Student, hours_overlap

TOTAL_WEEKLY_SLOTS: int = len(DAYS) * len(HOURS)


# ---------------------------------------------------------------------------
# Functionality #1: Global Instant Search & Quick Jump Engine
# ---------------------------------------------------------------------------

_KIND_PRIORITY: dict[str, int] = {"room": 0, "teacher": 1, "student": 2, "section": 3}


def _match_score(query_lower: str, tokens: list[str], primary_id: str, haystacks: list[str], *, primary_name: str = "") -> int:
    pid = primary_id.lower()
    if pid == query_lower:
        return 100
    if pid.startswith(query_lower):
        return 85
    pname = primary_name.lower()
    if pname:
        name_words = pname.replace(".", " ").split()
        if query_lower in name_words:
            return 82
        if any(w.startswith(query_lower) for w in name_words):
            return 72
    combined = " ".join(h.lower() for h in haystacks if h)
    if all(tok in combined for tok in tokens):
        if query_lower in pid:
            return 70
        if any(h.lower().startswith(query_lower) for h in haystacks if h):
            return 60
        return 45
    return 0


def global_search_schedule(
    schedule: SemesterSchedule,
    query: str,
    *,
    role: str = "Administrator",
    max_results: int = 12,
) -> list[dict[str, Any]]:
    """Search classes, teachers, rooms, courses, and (for Admins) students with 1-click jump targets."""
    q = str(query or "").strip()
    if not q:
        return []
    q_low = q.lower()
    tokens = [t for t in q_low.split() if t]
    if not tokens:
        return []

    courses = {c.course_id: c for c in schedule.courses}
    rooms = {r.room_id: r for r in schedule.rooms}
    instructors = {i.instructor_id: i for i in schedule.instructors}
    sec_count_by_inst: dict[str, int] = defaultdict(int)
    for sec in schedule.sections:
        if sec.instructor_id:
            sec_count_by_inst[sec.instructor_id] += 1

    results: list[dict[str, Any]] = []

    # 1. Rooms & Buildings
    for rm in schedule.rooms:
        rtype = "lab laboratory" if rm.is_lab else "classroom lecture"
        sc = _match_score(q_low, tokens, rm.room_id, [rm.room_id, rm.building, f"floor {rm.floor}", rtype])
        if sc > 0:
            results.append({
                "kind": "room",
                "entity_id": rm.room_id,
                "title": f"Room {rm.room_id} ({rm.building}, Floor {rm.floor})",
                "subtitle": f"{'Lab' if rm.is_lab else 'Classroom'} · {rm.capacity} seats",
                "badge": "Lab" if rm.is_lab else "Room",
                "badge_tone": "navy",
                "score": sc,
                "jump": {
                    "section": "Campus Map",
                    "submode": "View Live Schedule",
                    "room_id": rm.room_id,
                    "building": rm.building,
                    "floor": int(rm.floor),
                },
            })

    # 2. Teachers
    is_admin = role == "Administrator"
    for inst in schedule.instructors:
        if not is_admin and not inst.is_active:
            continue
        status_txt = "active" if inst.is_active else "laid off inactive"
        hay = [inst.instructor_id, inst.name, inst.department, status_txt] if is_admin else [inst.instructor_id, inst.name, inst.department]
        sc = _match_score(q_low, tokens, inst.instructor_id, hay, primary_name=inst.name)
        if sc > 0:
            cnt = sec_count_by_inst.get(inst.instructor_id, 0)
            sub_txt = (
                f"{inst.instructor_id} · {cnt} {'class' if cnt == 1 else 'classes'} · {'Active' if inst.is_active else 'Inactive'}"
                if is_admin
                else f"{inst.department} Department"
            )
            results.append({
                "kind": "teacher",
                "entity_id": inst.instructor_id,
                "title": f"{inst.name} ({inst.department})",
                "subtitle": sub_txt,
                "badge": "Teacher" if inst.is_active else "Inactive",
                "badge_tone": "green" if inst.is_active else "amber",
                "score": sc,
                "jump": {
                    "section": "Schedules",
                    "submode": "Teacher Availability",
                    "teacher_id": inst.instructor_id,
                },
            })

    # 3. Classes / Sections
    for sec in schedule.sections:
        course = courses.get(sec.course_id)
        cname = course.name if course else sec.course_id
        inst = instructors.get(sec.instructor_id)
        iname = inst.name if (inst and inst.is_active) else "Unstaffed"
        rm = rooms.get(sec.room_id)
        bldg = rm.building if rm else ""
        is_student_view = role == "Student"
        sec_hay = (
            [sec.section_id, sec.course_id, cname, sec.room_id, bldg, sec.day]
            if is_student_view
            else [sec.section_id, sec.course_id, cname, sec.room_id, bldg, sec.day, iname]
        )
        sc = _match_score(
            q_low,
            tokens,
            sec.section_id,
            sec_hay,
        )
        if sc > 0:
            cap = rm.capacity if rm else 0
            enr = len(set(sec.student_ids))
            is_student_view = role == "Student"
            subtitle = (
                f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)} · Room {sec.room_id}"
                if is_student_view
                else f"{sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)} · Room {sec.room_id} · {iname} ({enr}/{cap})"
            )
            results.append({
                "kind": "section",
                "entity_id": sec.section_id,
                "title": f"{sec.course_id} — {cname} ({sec.section_id})",
                "subtitle": subtitle,
                "badge": "Locked" if sec.is_pinned else "Class",
                "badge_tone": "blue",
                "score": sc,
                "jump": {
                    "section": "Schedules",
                    "submode": "Calendar View",
                    "section_id": sec.section_id,
                    "course_id": sec.course_id,
                    "room_id": sec.room_id,
                    "building": bldg,
                    "floor": int(rm.floor) if rm else 1,
                    "day": sec.day,
                    "hour": int(sec.start_hour),
                },
            })

    # 4. Students (Administrator only — preserves student privacy in Teacher/Student views)
    if role == "Administrator":
        enr_counts: dict[str, int] = defaultdict(int)
        for sec in schedule.sections:
            for sid in set(sec.student_ids):
                enr_counts[sid] += 1
        for stu in schedule.students:
            standing = "irregular" if stu.is_irregular else "regular"
            st_flag = "dropped" if stu.is_dropped else "active"
            sc = _match_score(
                q_low,
                tokens,
                stu.student_id,
                [stu.student_id, standing, st_flag, stu.block_id or "", f"year {stu.year_level}"],
            )
            if sc > 0:
                results.append({
                    "kind": "student",
                    "entity_id": stu.student_id,
                    "title": f"Student {stu.student_id} (Year {stu.year_level})",
                    "subtitle": f"{'Irregular' if stu.is_irregular else 'Regular'} · {'DROPPED' if stu.is_dropped else 'Active'} · {enr_counts.get(stu.student_id, 0)} classes",
                    "badge": "DROPPED" if stu.is_dropped else ("Irregular" if stu.is_irregular else "Student"),
                    "badge_tone": "amber" if (stu.is_dropped or stu.is_irregular) else "slate",
                    "score": sc,
                    "jump": {
                        "section": "Schedules",
                        "submode": "Manage Students",
                        "student_id": stu.student_id,
                    },
                })

    results.sort(key=lambda r: (-int(r["score"]), _KIND_PRIORITY.get(r["kind"], 9), r["entity_id"]))
    return results[: max(1, int(max_results))]


# ---------------------------------------------------------------------------
# Functionality #3: Teacher Workload & Burnout Equity Analyzer + Rebalancer
# ---------------------------------------------------------------------------

def _longest_consecutive_hours(day_slots: list[tuple[int, int]]) -> int:
    if not day_slots:
        return 0
    ordered = sorted(day_slots)
    merged: list[tuple[int, int]] = []
    for s, e in ordered:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return max(e - s for s, e in merged)


def analyze_teacher_workloads(
    schedule: SemesterSchedule,
    *,
    max_weekly_hours: int = 12,
    max_streak_hours: int = 3,
) -> dict[str, Any]:
    """Compute teaching hours, student load, back-to-back streaks, and department fairness metrics."""
    active_insts = [i for i in schedule.instructors if i.is_active]
    secs_by_inst: dict[str, list[Section]] = defaultdict(list)
    for sec in schedule.sections:
        if sec.instructor_id:
            secs_by_inst[sec.instructor_id].append(sec)

    dept_hours: dict[str, list[int]] = defaultdict(list)
    raw_hours: dict[str, int] = {}
    for inst in active_insts:
        hrs = sum(max(0, int(s.end_hour) - int(s.start_hour)) for s in secs_by_inst.get(inst.instructor_id, []))
        raw_hours[inst.instructor_id] = hrs
        dept_hours[inst.department].append(hrs)

    dept_avg = {d: (sum(vals) / len(vals) if vals else 0.0) for d, vals in dept_hours.items()}

    rows: list[dict[str, Any]] = []
    for inst in sorted(active_insts, key=lambda i: (-raw_hours.get(i.instructor_id, 0), i.name)):
        my_secs = secs_by_inst.get(inst.instructor_id, [])
        weekly_hours = raw_hours.get(inst.instructor_id, 0)
        total_students = sum(len(set(s.student_ids)) for s in my_secs)
        unique_preps = len({s.course_id for s in my_secs})
        by_day: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for s in my_secs:
            by_day[s.day].append((int(s.start_hour), int(s.end_hour)))

        max_daily = max((sum(e - st for st, e in slots) for slots in by_day.values()), default=0)
        max_streak = max((_longest_consecutive_hours(slots) for slots in by_day.values()), default=0)
        d_avg = dept_avg.get(inst.department, 0.0)
        delta_vs_dept = round(weekly_hours - d_avg, 1)

        if weekly_hours > max_weekly_hours or max_streak >= max_streak_hours + 1 or max_daily >= 6:
            status = "High Load"
        elif weekly_hours >= max_weekly_hours - 1 or max_streak >= max_streak_hours:
            status = "Watch"
        elif weekly_hours < 3:
            status = "Underloaded"
        else:
            status = "Balanced"

        rows.append({
            "instructor_id": inst.instructor_id,
            "name": inst.name,
            "department": inst.department,
            "section_count": len(my_secs),
            "weekly_hours": weekly_hours,
            "total_students": total_students,
            "unique_courses": unique_preps,
            "busy_days": len(by_day),
            "max_daily_hours": max_daily,
            "max_consecutive_hours": max_streak,
            "dept_avg_hours": round(d_avg, 1),
            "delta_vs_dept": delta_vs_dept,
            "status": status,
        })

    all_hrs = [r["weekly_hours"] for r in rows]
    avg_h = round(sum(all_hrs) / len(all_hrs), 2) if all_hrs else 0.0
    var_h = sum((h - avg_h) ** 2 for h in all_hrs) / len(all_hrs) if all_hrs else 0.0
    std_h = round(math.sqrt(var_h), 2)
    # Equity score 0..100 (100 = identical hours across faculty, smoothly decreasing with spread)
    equity_score = round(100.0 / (1.0 + (std_h / max(avg_h, 4.0)) ** 1.25), 1) if all_hrs else 100.0

    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
        "instructor_id", "name", "department", "section_count", "weekly_hours", "total_students",
        "unique_courses", "busy_days", "max_daily_hours", "max_consecutive_hours",
        "dept_avg_hours", "delta_vs_dept", "status",
    ])
    return {
        "rows": rows,
        "df": df,
        "active_count": len(rows),
        "avg_hours": avg_h,
        "std_hours": std_h,
        "equity_score": equity_score,
        "overloaded_count": sum(1 for r in rows if r["status"] == "High Load"),
        "watch_count": sum(1 for r in rows if r["status"] == "Watch"),
        "underloaded_count": sum(1 for r in rows if r["status"] == "Underloaded"),
        "streak_alert_count": sum(1 for r in rows if r["max_consecutive_hours"] >= max_streak_hours),
    }


def _instructor_is_free(schedule: SemesterSchedule, instructor_id: str, day: str, start_hour: int, end_hour: int, exclude_section_id: str = "") -> bool:
    for sec in schedule.sections:
        if sec.section_id == exclude_section_id or sec.instructor_id != instructor_id:
            continue
        if sec.day == day and hours_overlap(sec.start_hour, sec.end_hour, start_hour, end_hour):
            return False
    return True


def suggest_workload_transfers(schedule: SemesterSchedule, *, max_results: int = 8) -> list[dict[str, Any]]:
    """Recommend conflict-free section transfers from higher-load to lower-load active teachers."""
    analysis = analyze_teacher_workloads(schedule)
    hours_by_inst = {r["instructor_id"]: int(r["weekly_hours"]) for r in analysis["rows"]}
    inst_by_id = {i.instructor_id: i for i in schedule.instructors if i.is_active}
    courses = {c.course_id: c for c in schedule.courses}
    avg_h = float(analysis["avg_hours"])

    proposals: list[dict[str, Any]] = []
    for sec in sorted(schedule.sections, key=lambda s: s.section_id):
        if sec.is_pinned or sec.instructor_id not in inst_by_id:
            continue
        src_inst = inst_by_id[sec.instructor_id]
        src_hrs = hours_by_inst.get(src_inst.instructor_id, 0)
        dur = max(1, int(sec.end_hour) - int(sec.start_hour))
        if src_hrs <= avg_h:
            continue

        best_cand: dict[str, Any] | None = None
        for dst_inst in inst_by_id.values():
            if dst_inst.instructor_id == src_inst.instructor_id:
                continue
            dst_hrs = hours_by_inst.get(dst_inst.instructor_id, 0)
            # Only propose if transfer strictly narrows the hour gap without inverting it
            if (src_hrs - dst_hrs) < (dur + 2):
                continue
            if not _instructor_is_free(schedule, dst_inst.instructor_id, sec.day, sec.start_hour, sec.end_hour, sec.section_id):
                continue
            same_dept = dst_inst.department == src_inst.department
            gap_before = abs(src_hrs - dst_hrs)
            gap_after = abs((src_hrs - dur) - (dst_hrs + dur))
            gain = gap_before - gap_after
            score = (30 if same_dept else 0) + gain * 10 + (src_hrs - dst_hrs)
            cand = {
                "section_id": sec.section_id,
                "course_id": sec.course_id,
                "course_name": courses[sec.course_id].name if sec.course_id in courses else sec.course_id,
                "day": sec.day,
                "start_hour": int(sec.start_hour),
                "end_hour": int(sec.end_hour),
                "hours_moved": dur,
                "from_instructor_id": src_inst.instructor_id,
                "from_name": src_inst.name,
                "from_hours": src_hrs,
                "to_instructor_id": dst_inst.instructor_id,
                "to_name": dst_inst.name,
                "to_hours": dst_hrs,
                "same_department": same_dept,
                "equity_gain": gain,
                "score": score,
                "reason": (
                    f"{'Same dept (' + dst_inst.department + ')' if same_dept else 'Cross-dept (' + dst_inst.department + ')'} · "
                    f"balances {src_inst.name} ({src_hrs}h -> {src_hrs - dur}h) & {dst_inst.name} ({dst_hrs}h -> {dst_hrs + dur}h)"
                ),
            }
            if best_cand is None or (cand["score"], -cand["to_hours"], cand["to_instructor_id"]) > (
                best_cand["score"], -best_cand["to_hours"], best_cand["to_instructor_id"]
            ):
                best_cand = cand
        if best_cand is not None:
            proposals.append(best_cand)

    proposals.sort(key=lambda p: (-int(p["score"]), p["section_id"]))
    return proposals[: max(1, int(max_results))]


def apply_workload_transfer(
    schedule: SemesterSchedule,
    section_id: str,
    to_instructor_id: str,
) -> SemesterSchedule:
    """Safely transfer a class to an active, conflict-free teacher on a deep copy."""
    updated = copy.deepcopy(schedule)
    sec = next((s for s in updated.sections if s.section_id == section_id), None)
    if sec is None:
        raise ValueError(f"Section {section_id!r} not found.")
    if sec.is_pinned:
        raise ValueError(f"Section {section_id!r} is locked (pinned). Unlock it before transferring.")
    dst = next((i for i in updated.instructors if i.instructor_id == to_instructor_id), None)
    if dst is None or not dst.is_active:
        raise ValueError(f"Instructor {to_instructor_id!r} is not an active teacher.")
    if not _instructor_is_free(updated, to_instructor_id, sec.day, sec.start_hour, sec.end_hour, sec.section_id):
        raise ValueError(f"{dst.name} already has a class overlapping {sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}.")
    sec.instructor_id = to_instructor_id
    return updated


# ---------------------------------------------------------------------------
# Functionality #6: Student Degree Progress, Prerequisite Tree & Grad Audit
# ---------------------------------------------------------------------------

def audit_student_degree_progress(schedule: SemesterSchedule, student_id: str) -> dict[str, Any]:
    """Audit a student's completed credits, current load, eligible next courses, and blocked prerequisites."""
    stu = next((s for s in schedule.students if s.student_id == student_id), None)
    if stu is None:
        raise ValueError(f"Student {student_id!r} not found.")

    courses = {c.course_id: c for c in schedule.courses}
    rooms = {r.room_id: r for r in schedule.rooms}
    completed = sorted(set(c for c in stu.completed_courses if c in courses))
    comp_set = set(completed)

    in_prog_secs = [s for s in schedule.sections if stu.student_id in s.student_ids]
    in_prog_courses = sorted({s.course_id for s in in_prog_secs if s.course_id in courses})
    in_prog_set = set(in_prog_courses)

    open_sec_counts: dict[str, int] = defaultdict(int)
    for sec in schedule.sections:
        rm = rooms.get(sec.room_id)
        if rm is not None and len(set(sec.student_ids)) < int(rm.capacity):
            open_sec_counts[sec.course_id] += 1

    completed_units = sum(int(courses[cid].units) for cid in completed)
    in_progress_units = sum(int(courses[cid].units) for cid in in_prog_courses if cid not in comp_set)
    total_units = sum(int(c.units) for c in schedule.courses) or 1
    progress_pct = round(min(100.0, ((completed_units + in_progress_units) / total_units) * 100.0), 1)

    prereq_violations: list[dict[str, Any]] = []
    for sec in sorted(in_prog_secs, key=lambda s: (s.course_id, s.section_id)):
        c = courses.get(sec.course_id)
        if c is None:
            continue
        missing = [p for p in c.prereqs if p not in comp_set]
        if missing:
            prereq_violations.append({
                "section_id": sec.section_id,
                "course_id": c.course_id,
                "course_name": c.name,
                "missing_prereqs": missing,
            })

    eligible_next: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for c in sorted(schedule.courses, key=lambda x: (x.year_level, x.course_id)):
        if c.course_id in comp_set or c.course_id in in_prog_set:
            continue
        missing = [p for p in c.prereqs if p not in comp_set]
        if not missing:
            eligible_next.append({
                "course_id": c.course_id,
                "name": c.name,
                "year_level": int(c.year_level),
                "units": int(c.units),
                "requires_lab": bool(c.requires_lab),
                "open_sections": open_sec_counts.get(c.course_id, 0),
            })
        else:
            blocked.append({
                "course_id": c.course_id,
                "name": c.name,
                "year_level": int(c.year_level),
                "units": int(c.units),
                "missing_prereqs": missing,
            })

    if stu.is_dropped:
        grad_status = "Dropped"
    elif prereq_violations:
        grad_status = "Prereq Alert"
    elif progress_pct >= 80.0:
        grad_status = "Near Completion"
    elif stu.is_irregular and len(blocked) > len(eligible_next):
        grad_status = "Needs Advising"
    else:
        grad_status = "On Track"

    return {
        "student_id": stu.student_id,
        "year_level": int(stu.year_level),
        "is_irregular": bool(stu.is_irregular),
        "is_dropped": bool(stu.is_dropped),
        "block_id": stu.block_id or "None",
        "completed_courses": completed,
        "completed_units": completed_units,
        "in_progress_courses": in_prog_courses,
        "in_progress_units": in_progress_units,
        "total_catalog_courses": len(schedule.courses),
        "total_catalog_units": total_units,
        "progress_pct": progress_pct,
        "graduation_status": grad_status,
        "prereq_violations": prereq_violations,
        "eligible_next_courses": eligible_next,
        "blocked_courses": blocked,
    }


def build_course_prerequisite_graph(schedule: SemesterSchedule, *, dark_mode: bool = False) -> dict[str, Any]:
    """Build course prerequisite dependency metrics, bottleneck rankings, and a layered Plotly DAG."""
    courses = {c.course_id: c for c in schedule.courses}
    children: dict[str, list[str]] = defaultdict(list)
    edges: list[tuple[str, str]] = []
    for c in schedule.courses:
        for pre in c.prereqs:
            if pre in courses:
                children[pre].append(c.course_id)
                edges.append((pre, c.course_id))

    def _transitive_descendants(cid: str) -> set[str]:
        seen: set[str] = set()
        stack = list(children.get(cid, []))
        while stack:
            nxt = stack.pop()
            if nxt not in seen:
                seen.add(nxt)
                stack.extend(children.get(nxt, []))
        return seen

    active_students = [s for s in schedule.students if not s.is_dropped]
    blocked_by: dict[str, int] = defaultdict(int)
    for stu in active_students:
        comp = set(stu.completed_courses)
        for c in schedule.courses:
            if c.course_id in comp:
                continue
            for pre in c.prereqs:
                if pre in courses and pre not in comp:
                    blocked_by[pre] += 1

    nodes: list[dict[str, Any]] = []
    by_layer: dict[int, list[str]] = defaultdict(list)
    for c in sorted(schedule.courses, key=lambda x: (x.year_level, x.course_id)):
        desc = _transitive_descendants(c.course_id)
        layer = max(1, int(c.year_level))
        by_layer[layer].append(c.course_id)
        nodes.append({
            "course_id": c.course_id,
            "name": c.name,
            "year_level": layer,
            "units": int(c.units),
            "requires_lab": bool(c.requires_lab),
            "prereqs": list(c.prereqs),
            "direct_unlocks": len(children.get(c.course_id, [])),
            "total_unlocks": len(desc),
            "blocked_student_refs": blocked_by.get(c.course_id, 0),
        })

    # Position nodes cleanly by year level on X and spread evenly on Y
    pos: dict[str, tuple[float, float]] = {}
    for layer, cids in sorted(by_layer.items()):
        n = len(cids)
        for idx, cid in enumerate(cids):
            y_val = (n - 1) / 2.0 - idx
            pos[cid] = (float(layer), y_val)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for src, dst in edges:
        if src in pos and dst in pos:
            x0, y0 = pos[src]
            x1, y1 = pos[dst]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    import html as _html

    node_x, node_y, node_txt, node_hover, node_size, node_col = [], [], [], [], [], []
    for nd in nodes:
        x, y = pos[nd["course_id"]]
        node_x.append(x)
        node_y.append(y)
        node_txt.append(nd["course_id"])
        prereq_str = _html.escape(", ".join(nd["prereqs"])) if nd["prereqs"] else "None"
        node_hover.append(
            f"<b>{_html.escape(nd['course_id'])} — {_html.escape(nd['name'])}</b><br>"
            f"Year {nd['year_level']} · {nd['units']} units{' · Lab' if nd['requires_lab'] else ''}<br>"
            f"Prereqs: {prereq_str}<br>"
            f"Unlocks: {nd['total_unlocks']} downstream course(s)"
        )
        node_size.append(22 + min(18, nd["total_unlocks"] * 4))
        if nd["total_unlocks"] >= 3:
            node_col.append("#D97706")  # Gateway / Bottleneck course
        elif nd["requires_lab"]:
            node_col.append("#3B679E")
        else:
            node_col.append("#1B365D" if not dark_mode else "#60A5FA")

    fig = go.Figure()
    if edge_x:
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(width=1.8, color="#64748B" if dark_mode else "#94A3B8"),
            hoverinfo="none", showlegend=False,
        ))
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=node_txt, textposition="top center",
        textfont=dict(size=11, color="#F8FAFC" if dark_mode else "#0F2544"),
        hovertext=node_hover, hoverinfo="text",
        marker=dict(size=node_size, color=node_col, line=dict(width=1.6, color="#FFFFFF" if not dark_mode else "#0B1526")),
        showlegend=False,
    ))
    layers_sorted = sorted(by_layer)
    fig.update_layout(
        title=dict(text="Course Prerequisite Chain", x=0.01, xanchor="left"),
        height=390,
        margin=dict(l=24, r=24, t=56, b=36),
        xaxis=dict(
            tickmode="array",
            tickvals=layers_sorted,
            ticktext=[f"Year {yr}" for yr in layers_sorted],
            showgrid=True, zeroline=False,
        ),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
    )

    bottlenecks = sorted(nodes, key=lambda n: (-n["total_unlocks"], -n["blocked_student_refs"], n["course_id"]))
    return {
        "nodes": nodes,
        "edges": edges,
        "bottlenecks": bottlenecks,
        "df": pd.DataFrame(bottlenecks),
        "figure": fig,
    }


# ---------------------------------------------------------------------------
# Functionality #7: Room Utilization Efficiency Scorecard & Right-Size Swaps
# ---------------------------------------------------------------------------

def build_room_efficiency_scorecard(schedule: SemesterSchedule) -> dict[str, Any]:
    """Evaluate time utilization, seat-fill efficiency, oversized usage, and building rollups."""
    secs_by_room: dict[str, list[Section]] = defaultdict(list)
    for sec in schedule.sections:
        secs_by_room[sec.room_id].append(sec)

    rows: list[dict[str, Any]] = []
    for rm in sorted(schedule.rooms, key=lambda r: (r.building, int(r.floor), r.room_id)):
        my_secs = secs_by_room.get(rm.room_id, [])
        sched_hrs = sum(max(0, int(s.end_hour) - int(s.start_hour)) for s in my_secs)
        time_util = round((sched_hrs / TOTAL_WEEKLY_SLOTS) * 100.0, 1) if TOTAL_WEEKLY_SLOTS else 0.0
        enr_list = [len(set(s.student_ids)) for s in my_secs]
        avg_enr = round(sum(enr_list) / len(enr_list), 1) if enr_list else 0.0
        cap = max(1, int(rm.capacity))
        seat_fill = round((avg_enr / cap) * 100.0, 1) if enr_list else 0.0
        oversized = sum(1 for e in enr_list if cap >= 35 and (e / cap) < 0.50)
        overcrowded = sum(1 for e in enr_list if e > cap)

        if overcrowded > 0:
            grade = "Overcrowded"
        elif sched_hrs == 0:
            grade = "Idle"
        elif seat_fill >= 70.0 and time_util >= 30.0:
            grade = "Optimal (A)"
        elif seat_fill >= 50.0:
            grade = "Good (B)"
        else:
            grade = "Under-Filled (C)"

        rows.append({
            "room_id": rm.room_id,
            "building": rm.building,
            "floor": int(rm.floor),
            "room_type": "Lab" if rm.is_lab else "Classroom",
            "capacity": int(rm.capacity),
            "class_count": len(my_secs),
            "scheduled_hours": sched_hrs,
            "time_util_pct": time_util,
            "avg_enrolled": avg_enr,
            "seat_fill_pct": seat_fill,
            "oversized_classes": oversized,
            "overcrowded_classes": overcrowded,
            "efficiency_grade": grade,
        })

    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
        "room_id", "building", "floor", "room_type", "capacity", "class_count", "scheduled_hours",
        "time_util_pct", "avg_enrolled", "seat_fill_pct", "oversized_classes", "overcrowded_classes", "efficiency_grade",
    ])
    bldg_rows: list[dict[str, Any]] = []
    if not df.empty:
        for bldg, grp in df.groupby("building", sort=True):
            used = grp[grp["class_count"] > 0]
            bldg_rows.append({
                "Building": bldg,
                "Rooms": int(len(grp)),
                "Total Seats": int(grp["capacity"].sum()),
                "Avg Time Used (%)": round(float(grp["time_util_pct"].mean()), 1),
                "Avg Seat Fill (%)": round(float(used["seat_fill_pct"].mean()), 1) if not used.empty else 0.0,
                "Oversized Classes": int(grp["oversized_classes"].sum()),
                "Overcrowded Classes": int(grp["overcrowded_classes"].sum()),
            })
    occupied = [r for r in rows if r["class_count"] > 0]
    return {
        "rows": rows,
        "df": df,
        "building_df": pd.DataFrame(bldg_rows),
        "avg_time_util_pct": round(sum(r["time_util_pct"] for r in rows) / len(rows), 1) if rows else 0.0,
        "avg_seat_fill_pct": round(sum(r["seat_fill_pct"] for r in occupied) / len(occupied), 1) if occupied else 0.0,
        "oversized_total": sum(r["oversized_classes"] for r in rows),
        "idle_room_count": sum(1 for r in rows if r["scheduled_hours"] == 0),
    }


def _room_is_free(schedule: SemesterSchedule, room_id: str, day: str, start_hour: int, end_hour: int, exclude_section_id: str = "") -> bool:
    for sec in schedule.sections:
        if sec.section_id == exclude_section_id or sec.room_id != room_id:
            continue
        if sec.day == day and hours_overlap(sec.start_hour, sec.end_hour, start_hour, end_hour):
            return False
    return True


def suggest_room_rightsizing(schedule: SemesterSchedule, *, max_results: int = 8) -> list[dict[str, Any]]:
    """Find smaller, conflict-free rooms for classes currently occupying oversized rooms."""
    rooms = {r.room_id: r for r in schedule.rooms}
    courses = {c.course_id: c for c in schedule.courses}
    swaps: list[dict[str, Any]] = []

    for sec in sorted(schedule.sections, key=lambda s: s.section_id):
        if sec.is_pinned or sec.room_id not in rooms:
            continue
        cur_rm = rooms[sec.room_id]
        course = courses.get(sec.course_id)
        need_lab = bool(course.requires_lab) if course else False
        enrolled = len(set(sec.student_ids))
        cur_fill = (enrolled / max(1, cur_rm.capacity)) * 100.0
        if (cur_rm.capacity - enrolled) < 10 or cur_fill > 70.0:
            continue

        best: dict[str, Any] | None = None
        for cand in schedule.rooms:
            if cand.room_id == cur_rm.room_id:
                continue
            if cand.capacity >= cur_rm.capacity or cand.capacity < enrolled:
                continue
            if need_lab and not cand.is_lab:
                continue
            if (not need_lab) and cand.is_lab and not cur_rm.is_lab:
                continue
            if not _room_is_free(schedule, cand.room_id, sec.day, sec.start_hour, sec.end_hour, sec.section_id):
                continue
            new_fill = (enrolled / max(1, cand.capacity)) * 100.0
            gain = round(new_fill - cur_fill, 1)
            if gain < 10.0:
                continue
            same_bldg = cand.building == cur_rm.building
            seats_freed = int(cur_rm.capacity) - int(cand.capacity)
            score = gain + (15.0 if same_bldg else 0.0) + seats_freed * 0.5
            item = {
                "section_id": sec.section_id,
                "course_id": sec.course_id,
                "day": sec.day,
                "start_hour": int(sec.start_hour),
                "end_hour": int(sec.end_hour),
                "enrolled": enrolled,
                "from_room_id": cur_rm.room_id,
                "from_capacity": int(cur_rm.capacity),
                "from_fill_pct": round(cur_fill, 1),
                "to_room_id": cand.room_id,
                "to_capacity": int(cand.capacity),
                "to_fill_pct": round(new_fill, 1),
                "seats_freed": seats_freed,
                "same_building": same_bldg,
                "score": score,
                "reason": (
                    f"Frees {cur_rm.room_id} ({cur_rm.capacity} seats) -> {cand.room_id} ({cand.capacity} seats); "
                    f"seat fill improves {cur_fill:.0f}% -> {new_fill:.0f}%"
                ),
            }
            if best is None or (item["score"], item["to_room_id"]) > (best["score"], best["to_room_id"]):
                best = item
        if best is not None:
            swaps.append(best)

    swaps.sort(key=lambda s: (-float(s["score"]), s["section_id"]))
    return swaps[: max(1, int(max_results))]

from __future__ import annotations

from collections import Counter, defaultdict
import copy
from dataclasses import dataclass, field
import time
from typing import Any, NamedTuple

from ortools.sat.python import cp_model

from src.checker import summarize_schedule_metrics
from src.irregular_resolver import reassign_irregular_sections, suggest_replacement_courses
from src.models import (
    DAYS, HOURS, Instructor, MAX_BACK_TO_BACK_DIST, MAX_DAILY_UNITS, MAX_GAP_HOURS, Section, SemesterSchedule, Student,
)

DAY_TO_INDEX: dict[str, int] = {day: idx for idx, day in enumerate(DAYS)}
MIN_HOUR, MAX_END_HOUR = HOURS[0], HOURS[-1] + 1
DAY_STRIDE = (MAX_END_HOUR - MIN_HOUR) + 1  # 11 -> prevents cross-day adjacency
W_OVERLOAD, W_LONG_GAP, W_FAR_B2B, W_GAP_HOUR = 100, 60, 60, 10
W_INST_LOAD_BALANCE, W_DEPT_MISMATCH, W_MOVE = 5, 2, 1

_SecVars = NamedTuple("_SecVars", [("day", Any), ("on_day", Any), ("start", Any), ("slot_s", Any), ("iv", Any)])


@dataclass
class OptimizationResult:
    optimized_schedule: SemesterSchedule
    status: str
    solve_time_seconds: float
    before_metrics: dict[str, Any]
    after_metrics: dict[str, Any]
    dropped_enrollments: list[dict[str, str]]
    moved_sections: list[dict[str, Any]]
    reassigned_instructors: list[dict[str, str]] = field(default_factory=list)
    unstaffable_sections: list[str] = field(default_factory=list)
    switched_irregular_sections: list[dict[str, Any]] = field(default_factory=list)
    replacement_suggestions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "semester_id": int(self.optimized_schedule.semester_id), "status": self.status,
            "solve_time_seconds": float(self.solve_time_seconds),
            "before_metrics": copy.deepcopy(self.before_metrics), "after_metrics": copy.deepcopy(self.after_metrics),
        }
        for attr, cnt_key, fn in (
            ("dropped_enrollments", "dropped_count", dict), ("moved_sections", "moved_count", dict),
            ("reassigned_instructors", "reassigned_count", dict), ("unstaffable_sections", "unstaffable_count", str),
            ("switched_irregular_sections", "switched_irregular_count", dict),
            ("replacement_suggestions", "replacement_suggestion_count", copy.deepcopy),
        ):
            items = getattr(self, attr)
            out[attr], out[cnt_key] = [fn(x) for x in items], len(items)
        return out


def _has_overlap(slots: list[tuple[Any, int, int]], day: Any, s: int, e: int) -> bool:
    return any(bd == day and s < be and bs < e for bd, bs, be in slots)


def _run_solver(
    model: cp_model.CpModel, objective_terms: list[cp_model.LinearExpr], time_limit_seconds: float, seed: int,
) -> tuple[cp_model.CpSolver, str, bool]:
    if objective_terms:
        model.minimize(sum(objective_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.5, float(time_limit_seconds))
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = 1
    solver.parameters.linearization_level = 0
    code = solver.solve(model)
    return solver, solver.status_name(code), code in (cp_model.OPTIMAL, cp_model.FEASIBLE)


def _clean_enrollments(schedule: SemesterSchedule) -> list[dict[str, str]]:
    """Remove dropped-student and missing-prerequisite enrollments in-place."""
    prereqs_by_c = {c.course_id: c.prereqs for c in schedule.courses}
    student_by_id = {s.student_id: s for s in schedule.students}
    dropped: list[dict[str, str]] = []
    for sec in schedule.sections:
        prereqs, kept, seen = prereqs_by_c.get(sec.course_id, []), [], set()
        for sid in sec.student_ids:
            st = student_by_id.get(sid)
            if st is None:
                kept.append(sid)
                continue
            missing = [p for p in prereqs if p not in set(st.completed_courses)] if prereqs and not st.is_dropped else []
            if not (st.is_dropped or missing):
                kept.append(sid)
            elif sid not in seen:
                seen.add(sid)
                rec = {
                    "student_id": sid, "section_id": sec.section_id, "course_id": sec.course_id,
                    "reason": "dropped_student" if st.is_dropped else "missing_prerequisite",
                }
                if missing:
                    rec["missing_prereqs"] = ",".join(missing)
                dropped.append(rec)
        sec.student_ids = kept
    return dropped


def _preferred_department(sec: Section, instructor_by_id: dict[str, Instructor]) -> str:
    old = instructor_by_id.get(sec.instructor_id)
    return old.department if old is not None and old.department else "".join(c for c in sec.course_id if c.isalpha()).upper()


def _assign_unpinned_disrupted_instructors(
    schedule: SemesterSchedule, unpinned_disrupted_indices: list[int], active_instructors: list[Instructor],
) -> dict[int, str]:
    """Greedily assign balanced, department-matched active instructors to unpinned disrupted sections."""
    if not unpinned_disrupted_indices or not active_instructors:
        return {}
    sections = schedule.sections
    inst_by_id = {inst.instructor_id: inst for inst in schedule.instructors}
    active_ids, unpinned_set = {i.instructor_id for i in active_instructors}, set(unpinned_disrupted_indices)
    sec_cnt, hrs_cnt = Counter(), Counter()
    busy: defaultdict[str, list[tuple[str, int, int]]] = defaultdict(list)
    def record(iid: str, sec: Section) -> None:
        s0, e0 = int(sec.start_hour), int(sec.end_hour)
        sec_cnt[iid] += 1
        hrs_cnt[iid] += max(1, e0 - s0)
        busy[iid].append((sec.day, s0, e0))
    for i, sec in enumerate(sections):
        if i not in unpinned_set and sec.instructor_id in active_ids:
            record(sec.instructor_id, sec)
    max_hrs, assignments = len(DAYS) * (MAX_END_HOUR - MIN_HOUR), {}
    for i in unpinned_disrupted_indices:
        sec = sections[i]
        s0, e0 = int(sec.start_hour), int(sec.end_hour)
        dur, pref = max(1, e0 - s0), _preferred_department(sec, inst_by_id)
        cid = min(
            active_instructors,
            key=lambda inst: (
                int(hrs_cnt[inst.instructor_id] + dur > max_hrs),
                sec_cnt[inst.instructor_id] + int(not (pref and inst.department == pref)),
                int(not (pref and inst.department == pref)),
                int(_has_overlap(busy[inst.instructor_id], sec.day, s0, e0)),
                hrs_cnt[inst.instructor_id], inst.instructor_id,
            ),
        ).instructor_id
        assignments[i] = cid
        record(cid, sec)
    return assignments


def _valid_pinned_slot(sec: Section) -> tuple[int, int] | None:
    if not sec.is_pinned:
        return None
    d_idx, s_h, e_h = DAY_TO_INDEX.get(sec.day), int(sec.start_hour), int(sec.end_hour)
    return (d_idx, s_h) if d_idx is not None and MIN_HOUR <= s_h < e_h <= MAX_END_HOUR else None


def _build_weighted_student_groups(
    sections: list[Section], student_by_id: dict[str, Student] | None = None, irregular_weight_multiplier: int = 3,
) -> list[tuple[tuple[int, ...], int]]:
    """Deduplicate students with identical section-sets into weighted groups."""
    by_student: defaultdict[str, list[int]] = defaultdict(list)
    for i, sec in enumerate(sections):
        for sid in set(sec.student_ids):
            by_student[sid].append(i)
    irreg_w, weights = max(1, int(irregular_weight_multiplier)), Counter()
    for sid, idxs in by_student.items():
        st = student_by_id.get(sid) if student_by_id is not None else None
        weights[tuple(sorted(idxs))] += irreg_w if (st is not None and st.is_irregular) else 1
    return sorted(weights.items())


def _build_feasible_slot_hints(
    schedule: SemesterSchedule, durations: list[int], sizes: list[int], requires_lab: list[bool],
    weighted_groups: list[tuple[tuple[int, ...], int]], pinned_slots: dict[int, tuple[int, int]],
    reassignment_indices: set[int], active_instructors: list[Instructor], preferred_depts: dict[int, str],
) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    """Construct a fast greedy conflict-free (day_idx, start_hour) & instructor hint for Stage 1."""
    sections, rooms = schedule.sections, schedule.rooms
    num_days, num_sections = len(DAYS), len(sections)
    lab_caps = sorted((r.capacity for r in rooms if r.is_lab), reverse=True)
    all_caps = sorted((r.capacity for r in rooms), reverse=True)
    neighbors: list[set[int]] = [set() for _ in range(num_sections)]
    for grp, _ in weighted_groups:
        for a in grp:
            neighbors[a].update(b for b in grp if b != a)
    inst_load = Counter(s.instructor_id for i, s in enumerate(sections) if i not in reassignment_indices and s.instructor_id)
    placed: dict[int, tuple[int, int]] = {}
    placed_inst: dict[int, int] = {}
    inst_busy, lab_active, all_active = defaultdict(list), defaultdict(list), defaultdict(list)
    def fits(active: list[int], sz: int, caps: list[int]) -> bool:
        needed = sorted([*active, sz], reverse=True)
        return len(needed) <= len(caps) and all(n <= c for n, c in zip(needed, caps))
    def pick_inst(i: int, d: int, s: int) -> int | None:
        e, pref = s + durations[i], preferred_depts.get(i, "")
        ranked = sorted(
            range(len(active_instructors)),
            key=lambda k: (active_instructors[k].department != pref, inst_load[active_instructors[k].instructor_id], k),
        )
        return next((k for k in ranked if not _has_overlap(inst_busy[active_instructors[k].instructor_id], d, s, e)), None)
    def can_place(i: int, d: int, s: int, iid: str) -> bool:
        e = s + durations[i]
        if any(nb in placed and placed[nb][0] == d and s < placed[nb][1] + durations[nb] and placed[nb][1] < e for nb in neighbors[i]):
            return False
        if iid and _has_overlap(inst_busy[iid], d, s, e):
            return False
        return all(
            (not requires_lab[i] or fits(lab_active.get((d, h), []), sizes[i], lab_caps))
            and fits(all_active.get((d, h), []), sizes[i], all_caps)
            for h in range(s, e)
        )
    def commit(i: int, d: int, s: int, chosen: int | None = None) -> None:
        e = s + durations[i]
        placed[i] = (d, s)
        iid = active_instructors[chosen].instructor_id if chosen is not None else sections[i].instructor_id
        if chosen is not None:
            placed_inst[i] = chosen
            inst_load[iid] += 1
        if iid:
            inst_busy[iid].append((d, s, e))
        for h in range(s, e):
            all_active[(d, h)].append(sizes[i])
            if requires_lab[i]:
                lab_active[(d, h)].append(sizes[i])
    def try_place(i: int, d: int, s: int) -> bool:
        chosen = pick_inst(i, d, s) if i in reassignment_indices else None
        iid = active_instructors[chosen].instructor_id if chosen is not None else sections[i].instructor_id
        if (i in reassignment_indices and chosen is None) or not can_place(i, d, s, iid):
            return False
        commit(i, d, s, chosen)
        return True
    for i in sorted(pinned_slots):
        pd, ps = pinned_slots[i]
        commit(i, pd, ps, pick_inst(i, pd, ps) if i in reassignment_indices else None)
    deferred = [
        i for i, sec in enumerate(sections)
        if i not in placed and not (
            (od := DAY_TO_INDEX.get(sec.day)) is not None
            and MIN_HOUR <= int(sec.start_hour) <= MAX_END_HOUR - durations[i]
            and try_place(i, od, int(sec.start_hour))
        )
    ]
    for i in deferred:
        next((True for d in range(num_days) for s in range(MIN_HOUR, MAX_END_HOUR - durations[i] + 1) if try_place(i, d, s)), False)
    return placed, placed_inst


def _solve_time_slots(
    schedule: SemesterSchedule, weighted_groups: list[tuple[tuple[int, ...], int]],
    reassignment_indices: list[int], active_instructors: list[Instructor], time_limit_seconds: float, seed: int,
) -> tuple[str, list[tuple[int, int, int]] | None, dict[int, str]]:
    """Stage 1 CP-SAT: assign conflict-free slots (and disrupted instructors) minimizing overload & gaps."""
    sections, rooms = schedule.sections, schedule.rooms
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in rooms}
    inst_by_id = {inst.instructor_id: inst for inst in schedule.instructors}
    reassign_set, num_days, num_sections = set(reassignment_indices), len(DAYS), len(sections)
    max_slot, span_hours = num_days * DAY_STRIDE - 1, MAX_END_HOUR - MIN_HOUR
    model = cp_model.CpModel()
    durations = [max(1, int(s.end_hour - s.start_hour)) for s in sections]
    units_list = [int(course_by_id[s.course_id].units) for s in sections]
    sizes, requires_lab, sv, pinned_slots = [], [], [], {}
    for i, sec in enumerate(sections):
        course, dur, raw_sz = course_by_id[sec.course_id], durations[i], len(set(sec.student_ids))
        pr = room_by_id.get(sec.room_id) if sec.is_pinned else None
        use_pr = pr is not None and pr.capacity >= raw_sz and (not course.requires_lab or pr.is_lab)
        sizes.append(pr.capacity if use_pr else raw_sz)
        requires_lab.append(bool(course.requires_lab or (use_pr and pr.is_lab)))
        day_v = model.new_int_var(0, num_days - 1, f"day_{i}")
        start_v = model.new_int_var(MIN_HOUR, MAX_END_HOUR - dur, f"start_{i}")
        day_bools = [model.new_bool_var(f"on_day_{i}_{d}") for d in range(num_days)]
        model.add_exactly_one(day_bools)
        model.add(day_v == sum(d * day_bools[d] for d in range(num_days)))
        slot_s = model.new_int_var(0, max_slot - dur, f"slot_start_{i}")
        model.add(slot_s == day_v * DAY_STRIDE + (start_v - MIN_HOUR))
        iv = model.new_interval_var(slot_s, dur, slot_s + dur, f"iv_{i}")
        if (pslot := _valid_pinned_slot(sec)) is not None:
            pinned_slots[i] = pslot
            model.add(day_v == pslot[0])
            model.add(start_v == pslot[1])
        sv.append(_SecVars(day_v, day_bools, start_v, slot_s, iv))

    # Hard constraint 1: instructor no-overlap (including joint reassignment for disrupted sections).
    assign_inst_vars: dict[int, list[cp_model.IntVar]] = {}
    preferred_depts: dict[int, str] = {}
    fixed_by_inst, opt_by_inst = defaultdict(list), defaultdict(list)
    for i, sec in enumerate(sections):
        if i not in reassign_set and sec.instructor_id:
            fixed_by_inst[sec.instructor_id].append(i)
    if reassignment_indices and active_instructors:
        for i in reassignment_indices:
            preferred_depts[i] = _preferred_department(sections[i], inst_by_id)
            choices = [model.new_bool_var(f"inst_{i}_{k}") for k in range(len(active_instructors))]
            model.add_exactly_one(choices)
            assign_inst_vars[i] = choices
            for k, (inst, cv) in enumerate(zip(active_instructors, choices)):
                opt_by_inst[inst.instructor_id].append(
                    model.new_optional_interval_var(sv[i].slot_s, durations[i], sv[i].slot_s + durations[i], cv, f"opt_iv_{i}_{k}")
                )
    for iid in dict.fromkeys([*(inst.instructor_id for inst in active_instructors if reassignment_indices), *fixed_by_inst]):
        if len(ivs := [sv[i].iv for i in fixed_by_inst[iid]] + opt_by_inst[iid]) >= 2:
            model.add_no_overlap(ivs)

    # Hard constraints 2 & 3: student-group no-overlap and room capacity tiers.
    for grp, _ in weighted_groups:
        if len(grp) >= 2:
            model.add_no_overlap([sv[i].iv for i in grp])
    for pool, lab_only, label in (([r for r in rooms if r.is_lab], True, "lab room"), (rooms, False, "room")):
        for cap in [0, *sorted({r.capacity for r in pool})]:
            needing = [i for i in range(num_sections) if (not lab_only or requires_lab[i]) and sizes[i] > cap]
            avail = sum(1 for r in pool if r.capacity > cap)
            if needing and avail == 0:
                raise ValueError(f"No {label} can fit enrollment > {cap}.")
            if len(needing) > avail:
                model.add_cumulative([sv[i].iv for i in needing], [1] * len(needing), avail)

    slot_hints, inst_hints = _build_feasible_slot_hints(
        schedule, durations, sizes, requires_lab, weighted_groups, pinned_slots, reassign_set, active_instructors, preferred_depts,
    )
    objective_terms: list[cp_model.LinearExpr] = []
    if assign_inst_vars:
        base_loads = [len(fixed_by_inst[inst.instructor_id]) for inst in active_instructors]
        max_load = model.new_int_var(0, max(base_loads, default=0) + len(reassignment_indices), "max_inst_load")
        for k in range(len(active_instructors)):
            model.add(max_load >= base_loads[k] + sum(assign_inst_vars[i][k] for i in reassignment_indices))
        objective_terms.append(W_INST_LOAD_BALANCE * max_load)
        for i in reassignment_indices:
            pref = preferred_depts[i]
            for k, inst in enumerate(active_instructors):
                if (coeff := base_loads[k] + (W_DEPT_MISMATCH if pref and inst.department != pref else 0)) > 0:
                    objective_terms.append(coeff * assign_inst_vars[i][k])
        if len(inst_hints) == len(reassignment_indices):
            h_loads = list(base_loads)
            for i in reassignment_indices:
                h_loads[inst_hints[i]] += 1
                for k, cv in enumerate(assign_inst_vars[i]):
                    model.add_hint(cv, int(k == inst_hints[i]))
            model.add_hint(max_load, max(h_loads, default=0))

    # Soft objectives: excessive daily units, long empty gaps, and total daily gap hours.
    has_all_hints = len(slot_hints) == num_sections
    for g_idx, (grp, weight) in enumerate(weighted_groups):
        if len(grp) < 2:
            continue
        tot_units = sum(units_list[i] for i in grp)
        can_overload, max_excess = tot_units > MAX_DAILY_UNITS, max(1, tot_units - MAX_DAILY_UNITS)
        for d in range(num_days):
            h_day = [i for i in grp if i in slot_hints and slot_hints[i][0] == d]
            if can_overload:
                ov_v = model.new_bool_var(f"overload_{g_idx}_{d}")
                model.add(sum(units_list[i] * sv[i].on_day[d] for i in grp) - MAX_DAILY_UNITS <= max_excess * ov_v)
                objective_terms.append((W_OVERLOAD * weight) * ov_v)
                if has_all_hints:
                    model.add_hint(ov_v, int(sum(units_list[i] for i in h_day) > MAX_DAILY_UNITS))
            min_s = model.new_int_var(MIN_HOUR, MAX_END_HOUR, f"min_s_{g_idx}_{d}")
            max_e = model.new_int_var(MIN_HOUR, MAX_END_HOUR, f"max_e_{g_idx}_{d}")
            for i in grp:
                model.add(min_s <= sv[i].start).only_enforce_if(sv[i].on_day[d])
                model.add(max_e >= sv[i].start + durations[i]).only_enforce_if(sv[i].on_day[d])
            gap_v = model.new_int_var(0, span_hours, f"gap_{g_idx}_{d}")
            model.add(gap_v >= max_e - min_s - sum(durations[i] * sv[i].on_day[d] for i in grp))
            lg_v = model.new_bool_var(f"long_gap_{g_idx}_{d}")
            model.add(gap_v - (MAX_GAP_HOURS - 1) <= span_hours * lg_v)
            objective_terms.extend(((W_GAP_HOUR * weight) * gap_v, (W_LONG_GAP * weight) * lg_v))
            if has_all_hints:
                h_min = min((slot_hints[i][1] for i in h_day), default=MAX_END_HOUR)
                h_max = max((slot_hints[i][1] + durations[i] for i in h_day), default=MIN_HOUR)
                h_gap = max(0, h_max - h_min - sum(durations[i] for i in h_day)) if h_day else 0
                for var, val in ((min_s, h_min), (max_e, h_max), (gap_v, h_gap), (lg_v, int(h_gap >= MAX_GAP_HOURS))):
                    model.add_hint(var, val)

    # Small disruption tie-breaker + warm-start slot hints.
    for i, sec in enumerate(sections):
        if i not in pinned_slots and (od := DAY_TO_INDEX.get(sec.day)) is not None and MIN_HOUR <= sec.start_hour <= MAX_END_HOUR - durations[i]:
            orig_slot = od * DAY_STRIDE + (sec.start_hour - MIN_HOUR)
            same_v = model.new_bool_var(f"same_slot_{i}")
            model.add(sv[i].slot_s == orig_slot).only_enforce_if(same_v)
            objective_terms.append(W_MOVE * (1 - same_v))
            if i in slot_hints:
                model.add_hint(same_v, int(slot_hints[i][0] * DAY_STRIDE + (slot_hints[i][1] - MIN_HOUR) == orig_slot))
    for i, (hd, hs) in slot_hints.items():
        v = sv[i]
        for var, val in ((v.day, hd), (v.start, hs), (v.slot_s, hd * DAY_STRIDE + hs - MIN_HOUR)):
            model.add_hint(var, val)
        for d in range(num_days):
            model.add_hint(v.on_day[d], int(d == hd))

    solver, status, ok = _run_solver(model, objective_terms, time_limit_seconds, seed)
    if not ok:
        return status, None, {}
    return (
        status,
        [(int(solver.value(sv[i].day)), int(solver.value(sv[i].start)), int(solver.value(sv[i].start)) + durations[i]) for i in range(num_sections)],
        {i: active_instructors[next(k for k, b in enumerate(cs) if solver.value(b) == 1)].instructor_id for i, cs in assign_inst_vars.items()},
    )


def _solve_rooms(
    schedule: SemesterSchedule, assigned_slots: list[tuple[int, int, int]],
    weighted_groups: list[tuple[tuple[int, ...], int]], time_limit_seconds: float, seed: int,
) -> tuple[str, list[str] | None]:
    """Stage 2 CP-SAT: assign non-overlapping eligible rooms minimizing far back-to-back & room moves."""
    sections, rooms = schedule.sections, schedule.rooms
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_id_to_idx = {r.room_id: idx for idx, r in enumerate(rooms)}
    num_sections, num_rooms = len(sections), len(rooms)
    model = cp_model.CpModel()
    assign_room_vars: list[dict[int, cp_model.IntVar]] = []
    for i, sec in enumerate(sections):
        course, sz = course_by_id[sec.course_id], len(set(sec.student_ids))
        cands = [r_i for r_i, r in enumerate(rooms) if r.capacity >= sz and (not course.requires_lab or r.is_lab)]
        if not cands:
            raise ValueError(f"No eligible room for section {sec.section_id} (size={sz}, requires_lab={course.requires_lab}).")
        if sec.is_pinned and (oi := room_id_to_idx.get(sec.room_id)) is not None and oi in cands:
            cands = [oi]
        sec_vars = {r_i: model.new_bool_var(f"r_{i}_{r_i}") for r_i in cands}
        model.add_exactly_one(list(sec_vars.values()))
        assign_room_vars.append(sec_vars)

    active_by_dh: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (d, s_h, e_h) in enumerate(assigned_slots):
        for h in range(s_h, e_h):
            active_by_dh[(d, h)].append(i)
    for active in active_by_dh.values():
        if len(active) >= 2:
            for r_i in range(num_rooms):
                if len(in_r := [assign_room_vars[i][r_i] for i in active if r_i in assign_room_vars[i]]) >= 2:
                    model.add_at_most_one(in_r)

    b2b_weights: Counter[tuple[int, int]] = Counter()
    for grp, weight in weighted_groups:
        by_day: defaultdict[int, list[int]] = defaultdict(list)
        for i in grp:
            by_day[assigned_slots[i][0]].append(i)
        for day_secs in by_day.values():
            ordered = sorted(day_secs, key=lambda idx: (assigned_slots[idx][1], assigned_slots[idx][2]))
            for a, b in zip(ordered, ordered[1:]):
                if assigned_slots[b][1] == assigned_slots[a][2]:
                    b2b_weights[(a, b) if a < b else (b, a)] += weight

    is_far = [[rooms[r1].distance_to(rooms[r2]) > MAX_BACK_TO_BACK_DIST for r2 in range(num_rooms)] for r1 in range(num_rooms)]
    objective_terms: list[cp_model.LinearExpr] = []
    for (i, j), weight in sorted(b2b_weights.items()):
        if not any(is_far[ri][rj] for ri in assign_room_vars[i] for rj in assign_room_vars[j]):
            continue
        far_v = model.new_bool_var(f"far_{i}_{j}")
        for ri in assign_room_vars[i]:
            if (far_rj := [rj for rj in assign_room_vars[j] if is_far[ri][rj]]):
                model.add(far_v >= assign_room_vars[i][ri] + sum(assign_room_vars[j][rj] for rj in far_rj) - 1)
        objective_terms.append((W_FAR_B2B * weight) * far_v)
    for i, sec in enumerate(sections):
        if (oi := room_id_to_idx.get(sec.room_id)) is not None and oi in assign_room_vars[i]:
            objective_terms.append(W_MOVE * (1 - assign_room_vars[i][oi]))
            for r_i, b in assign_room_vars[i].items():
                model.add_hint(b, int(r_i == oi))

    solver, status, ok = _run_solver(model, objective_terms, time_limit_seconds, seed)
    if not ok:
        return status, None
    return status, [
        rooms[next(r_i for r_i, b in assign_room_vars[i].items() if solver.value(b) == 1)].room_id
        for i in range(num_sections)
    ]


def optimize_schedule(
    schedule: SemesterSchedule, time_limit_seconds: float = 15.0, seed: int = 42, irregular_weight_multiplier: int = 3,
) -> OptimizationResult:
    """Repair hard violations and minimize soft penalties for a semester using CP-SAT."""
    t_start = time.perf_counter()
    before_metrics = summarize_schedule_metrics(schedule)
    working = copy.deepcopy(schedule)
    dropped = _clean_enrollments(working)
    if not working.sections:
        return OptimizationResult(working, "OPTIMAL", time.perf_counter() - t_start, before_metrics, summarize_schedule_metrics(working), dropped, [])

    working, switched_irregular = reassign_irregular_sections(working)
    sections = working.sections
    active_insts = [inst for inst in working.instructors if inst.is_active]
    active_ids = {inst.instructor_id for inst in active_insts}
    disrupted = [i for i, s in enumerate(sections) if not s.instructor_id or s.instructor_id not in active_ids]
    unstaffable, reassigned, orig_insts, preassigned = [], [], [s.instructor_id for s in sections], {}
    if disrupted and not active_insts:
        for i in disrupted:
            unstaffable.append(sections[i].section_id)
            sections[i].instructor_id = ""
        reassign_idxs: list[int] = []
    else:
        reassign_idxs = [i for i in disrupted if _valid_pinned_slot(sections[i]) is not None]
        pinned_set = set(reassign_idxs)
        preassigned = _assign_unpinned_disrupted_instructors(working, [i for i in disrupted if i not in pinned_set], active_insts)
        for i, new_inst in preassigned.items():
            sections[i].instructor_id = new_inst

    weighted_groups = _build_weighted_student_groups(sections, {s.student_id: s for s in working.students}, irregular_weight_multiplier)
    s1_status, assigned_slots, assigned_insts = _solve_time_slots(
        working, weighted_groups, reassign_idxs, active_insts, max(0.5, float(time_limit_seconds) * 0.85), seed
    )
    s2_status, assigned_rooms = (
        _solve_rooms(working, assigned_slots, weighted_groups, max(0.5, float(time_limit_seconds) - (time.perf_counter() - t_start)), seed)
        if assigned_slots is not None else (s1_status, None)
    )
    moved: list[dict[str, Any]] = []
    if assigned_slots is not None and assigned_rooms is not None:
        final_status = "OPTIMAL" if s1_status == "OPTIMAL" and s2_status == "OPTIMAL" else "FEASIBLE"
        all_insts = {**preassigned, **assigned_insts}
        for i, sec in enumerate(sections):
            od, os_h, oe_h, oroom, oinst = sec.day, int(sec.start_hour), int(sec.end_hour), sec.room_id, orig_insts[i]
            nd, ns_h, ne_h, nroom = DAYS[assigned_slots[i][0]], assigned_slots[i][1], assigned_slots[i][2], assigned_rooms[i]
            sec.day, sec.start_hour, sec.end_hour, sec.room_id = nd, ns_h, ne_h, nroom
            if i in all_insts:
                sec.instructor_id = all_insts[i]
                if all_insts[i] != oinst:
                    reassigned.append({"section_id": sec.section_id, "course_id": sec.course_id, "old_instructor_id": oinst, "new_instructor_id": all_insts[i]})
            if (nd, ns_h, ne_h, nroom) != (od, os_h, oe_h, oroom):
                moved.append({
                    "section_id": sec.section_id, "course_id": sec.course_id, "from_day": od, "to_day": nd,
                    "from_start_hour": os_h, "to_start_hour": ns_h, "from_end_hour": oe_h, "to_end_hour": ne_h,
                    "from_room_id": oroom, "to_room_id": nroom,
                })
    else:
        final_status = s2_status if assigned_slots is not None else s1_status
        for i in preassigned:
            sections[i].instructor_id = orig_insts[i]

    replacements = [
        {
            "student_id": e["student_id"], "dropped_course_id": e["course_id"], "dropped_section_id": e["section_id"],
            "missing_prereqs": [p for p in e.get("missing_prereqs", "").split(",") if p],
            "suggestions": suggest_replacement_courses(working, e["student_id"], e["course_id"], max_results=3),
        }
        for e in dropped if e.get("reason") == "missing_prerequisite"
    ]
    return OptimizationResult(
        working, final_status, time.perf_counter() - t_start, before_metrics, summarize_schedule_metrics(working),
        dropped, moved, reassigned, unstaffable, switched_irregular, replacements,
    )

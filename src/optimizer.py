from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
import time
from typing import Any

from ortools.sat.python import cp_model

from src.checker import summarize_schedule_metrics
from src.models import (
    DAYS,
    HOURS,
    MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS,
    MAX_GAP_HOURS,
    Section,
    SemesterSchedule,
)

DAY_TO_INDEX: dict[str, int] = {day: idx for idx, day in enumerate(DAYS)}
MIN_HOUR: int = HOURS[0]
MAX_END_HOUR: int = HOURS[-1] + 1
DAY_STRIDE: int = (MAX_END_HOUR - MIN_HOUR) + 1  # 11 -> prevents cross-day adjacency

W_OVERLOAD: int = 100
W_LONG_GAP: int = 60
W_FAR_B2B: int = 60
W_GAP_HOUR: int = 10
W_MOVE: int = 1


@dataclass
class OptimizationResult:
    optimized_schedule: SemesterSchedule
    status: str
    solve_time_seconds: float
    before_metrics: dict[str, Any]
    after_metrics: dict[str, Any]
    dropped_enrollments: list[dict[str, str]]
    moved_sections: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "semester_id": int(self.optimized_schedule.semester_id),
            "status": self.status,
            "solve_time_seconds": float(self.solve_time_seconds),
            "before_metrics": copy.deepcopy(self.before_metrics),
            "after_metrics": copy.deepcopy(self.after_metrics),
            "dropped_enrollments": [dict(item) for item in self.dropped_enrollments],
            "moved_sections": [dict(item) for item in self.moved_sections],
            "dropped_count": len(self.dropped_enrollments),
            "moved_count": len(self.moved_sections),
        }


def _drop_missing_prerequisites(schedule: SemesterSchedule) -> list[dict[str, str]]:
    """Remove enrollments violating course prerequisites in-place and return audit records."""
    course_by_id = {c.course_id: c for c in schedule.courses}
    student_by_id = {s.student_id: s for s in schedule.students}
    dropped: list[dict[str, str]] = []

    for sec in schedule.sections:
        course = course_by_id[sec.course_id]
        if not course.prereqs:
            continue
        kept: list[str] = []
        seen_dropped: set[str] = set()
        for sid in sec.student_ids:
            student = student_by_id.get(sid)
            if student is None:
                kept.append(sid)
                continue
            completed = set(student.completed_courses)
            missing = [p for p in course.prereqs if p not in completed]
            if missing:
                if sid not in seen_dropped:
                    seen_dropped.add(sid)
                    dropped.append(
                        {
                            "student_id": sid,
                            "section_id": sec.section_id,
                            "course_id": sec.course_id,
                            "missing_prereqs": ",".join(missing),
                        }
                    )
            else:
                kept.append(sid)
        sec.student_ids = kept

    return dropped


def _build_weighted_student_groups(
    sections: list[Section],
) -> list[tuple[tuple[int, ...], int]]:
    """Deduplicate students with identical section-sets into weighted groups."""
    sections_by_student: dict[str, list[int]] = {}
    for i, sec in enumerate(sections):
        for sid in set(sec.student_ids):
            sections_by_student.setdefault(sid, []).append(i)

    group_weights: Counter[tuple[int, ...]] = Counter(
        tuple(sorted(sec_indices)) for sec_indices in sections_by_student.values() if sec_indices
    )
    return sorted(group_weights.items())


def _build_feasible_slot_hints(
    schedule: SemesterSchedule,
    durations: list[int],
    sizes: list[int],
    requires_lab: list[bool],
    weighted_groups: list[tuple[tuple[int, ...], int]],
) -> dict[int, tuple[int, int]]:
    """Construct a fast greedy conflict-free (day_idx, start_hour) hint for Stage 1."""
    sections = schedule.sections
    rooms = schedule.rooms
    num_days = len(DAYS)
    num_sections = len(sections)

    lab_room_caps = sorted((r.capacity for r in rooms if r.is_lab), reverse=True)
    all_room_caps = sorted((r.capacity for r in rooms), reverse=True)

    # Precompute neighbor sets for hard constraints (same instructor or shared student).
    neighbors: list[set[int]] = [set() for _ in range(num_sections)]
    by_inst: dict[str, list[int]] = {}
    for i, sec in enumerate(sections):
        by_inst.setdefault(sec.instructor_id, []).append(i)
    for sec_indices in by_inst.values():
        for a in sec_indices:
            for b in sec_indices:
                if a != b:
                    neighbors[a].add(b)
    for group_secs, _ in weighted_groups:
        for a in group_secs:
            for b in group_secs:
                if a != b:
                    neighbors[a].add(b)

    placed: dict[int, tuple[int, int]] = {}
    # Track active section sizes per (day, hour) for capacity-tier feasibility.
    lab_active: dict[tuple[int, int], list[int]] = {}
    all_active: dict[tuple[int, int], list[int]] = {}

    def fits_room_caps(active_sizes: list[int], new_size: int, avail_caps: list[int]) -> bool:
        needed = sorted(active_sizes + [new_size], reverse=True)
        if len(needed) > len(avail_caps):
            return False
        return all(n <= c for n, c in zip(needed, avail_caps))

    def can_place(i: int, d: int, s: int) -> bool:
        e = s + durations[i]
        for nb in neighbors[i]:
            if nb in placed:
                nd, ns = placed[nb]
                if nd == d and s < ns + durations[nb] and ns < e:
                    return False
        for h in range(s, e):
            if requires_lab[i] and not fits_room_caps(
                lab_active.get((d, h), []), sizes[i], lab_room_caps
            ):
                return False
            if not fits_room_caps(all_active.get((d, h), []), sizes[i], all_room_caps):
                return False
        return True

    def commit(i: int, d: int, s: int) -> None:
        placed[i] = (d, s)
        for h in range(s, s + durations[i]):
            if requires_lab[i]:
                lab_active.setdefault((d, h), []).append(sizes[i])
            all_active.setdefault((d, h), []).append(sizes[i])

    # Try keeping each section at its original slot first; collect conflicts to relocate.
    deferred: list[int] = []
    for i, sec in enumerate(sections):
        orig_d = DAY_TO_INDEX.get(sec.day)
        orig_s = int(sec.start_hour)
        if (
            orig_d is not None
            and MIN_HOUR <= orig_s <= MAX_END_HOUR - durations[i]
            and can_place(i, orig_d, orig_s)
        ):
            commit(i, orig_d, orig_s)
        else:
            deferred.append(i)

    for i in deferred:
        dur = durations[i]
        found = False
        for d in range(num_days):
            for s in range(MIN_HOUR, MAX_END_HOUR - dur + 1):
                if can_place(i, d, s):
                    commit(i, d, s)
                    found = True
                    break
            if found:
                break

    return placed


def _solve_time_slots(
    schedule: SemesterSchedule,
    weighted_groups: list[tuple[tuple[int, ...], int]],
    time_limit_seconds: float,
    seed: int,
) -> tuple[str, list[tuple[int, int, int]] | None]:
    """Stage 1 CP-SAT: assign conflict-free (day_idx, start_hour, end_hour) minimizing daily overload & gaps."""
    sections = schedule.sections
    rooms = schedule.rooms
    course_by_id = {c.course_id: c for c in schedule.courses}

    num_days = len(DAYS)
    num_sections = len(sections)
    max_slot = num_days * DAY_STRIDE - 1

    model = cp_model.CpModel()

    durations: list[int] = []
    units_list: list[int] = []
    sizes: list[int] = []
    requires_lab: list[bool] = []
    day_vars: list[cp_model.IntVar] = []
    on_day_vars: list[list[cp_model.IntVar]] = []
    start_vars: list[cp_model.IntVar] = []
    end_vars: list[cp_model.IntVar] = []
    slot_start_vars: list[cp_model.IntVar] = []
    interval_vars: list[cp_model.IntervalVar] = []

    for i, sec in enumerate(sections):
        course = course_by_id[sec.course_id]
        dur = max(1, int(sec.end_hour - sec.start_hour))
        size = len(set(sec.student_ids))
        durations.append(dur)
        units_list.append(int(course.units))
        sizes.append(size)
        requires_lab.append(bool(course.requires_lab))

        max_start = MAX_END_HOUR - dur
        day_v = model.new_int_var(0, num_days - 1, f"day_{i}")
        start_v = model.new_int_var(MIN_HOUR, max_start, f"start_{i}")
        end_v = model.new_int_var(MIN_HOUR + dur, MAX_END_HOUR, f"end_{i}")
        model.add(end_v == start_v + dur)

        day_bools = [model.new_bool_var(f"on_day_{i}_{d}") for d in range(num_days)]
        model.add_exactly_one(day_bools)
        model.add(day_v == sum(d * day_bools[d] for d in range(num_days)))

        slot_start_v = model.new_int_var(0, max_slot - dur, f"slot_start_{i}")
        slot_end_v = model.new_int_var(dur, max_slot, f"slot_end_{i}")
        model.add(slot_start_v == day_v * DAY_STRIDE + (start_v - MIN_HOUR))
        model.add(slot_end_v == slot_start_v + dur)
        interval_v = model.new_interval_var(slot_start_v, dur, slot_end_v, f"iv_{i}")

        day_vars.append(day_v)
        on_day_vars.append(day_bools)
        start_vars.append(start_v)
        end_vars.append(end_v)
        slot_start_vars.append(slot_start_v)
        interval_vars.append(interval_v)

    # Hard constraint 1: instructor no-overlap.
    sections_by_inst: dict[str, list[int]] = {}
    for i, sec in enumerate(sections):
        sections_by_inst.setdefault(sec.instructor_id, []).append(i)
    for sec_indices in sections_by_inst.values():
        if len(sec_indices) >= 2:
            model.add_no_overlap([interval_vars[i] for i in sec_indices])

    # Hard constraint 2: student-group no-overlap.
    for group_secs, _ in weighted_groups:
        if len(group_secs) >= 2:
            model.add_no_overlap([interval_vars[i] for i in group_secs])

    # Hard constraint 3: aggregate room availability by capacity tier and lab requirement.
    lab_rooms = [r for r in rooms if r.is_lab]
    distinct_lab_caps = sorted({r.capacity for r in lab_rooms})
    for cap_threshold in [0] + distinct_lab_caps:
        needing = [
            i for i in range(num_sections) if requires_lab[i] and sizes[i] > cap_threshold
        ]
        avail = sum(1 for r in lab_rooms if r.capacity > cap_threshold)
        if needing and avail == 0:
            raise ValueError(f"No lab room can fit enrollment > {cap_threshold}.")
        if len(needing) > avail:
            model.add_cumulative(
                [interval_vars[i] for i in needing],
                [1] * len(needing),
                avail,
            )

    distinct_all_caps = sorted({r.capacity for r in rooms})
    for cap_threshold in [0] + distinct_all_caps:
        needing = [i for i in range(num_sections) if sizes[i] > cap_threshold]
        avail = sum(1 for r in rooms if r.capacity > cap_threshold)
        if needing and avail == 0:
            raise ValueError(f"No room can fit enrollment > {cap_threshold}.")
        if len(needing) > avail:
            model.add_cumulative(
                [interval_vars[i] for i in needing],
                [1] * len(needing),
                avail,
            )

    # Feasible warm-start hints so CP-SAT immediately has a 0-hard-error incumbent.
    slot_hints = _build_feasible_slot_hints(
        schedule,
        durations=durations,
        sizes=sizes,
        requires_lab=requires_lab,
        weighted_groups=weighted_groups,
    )

    objective_terms: list[cp_model.LinearExpr] = []

    # Soft objectives: excessive daily units, long empty gaps, and total daily gap hours.
    for g_idx, (group_secs, weight) in enumerate(weighted_groups):
        if len(group_secs) < 2:
            continue

        total_group_units = sum(units_list[i] for i in group_secs)
        can_overload = total_group_units > MAX_DAILY_UNITS
        max_excess_units = max(1, total_group_units - MAX_DAILY_UNITS)

        for d in range(num_days):
            hint_day_secs = [
                i for i in group_secs if i in slot_hints and slot_hints[i][0] == d
            ]
            if can_overload:
                daily_units = sum(units_list[i] * on_day_vars[i][d] for i in group_secs)
                overload_v = model.new_bool_var(f"overload_{g_idx}_{d}")
                model.add(daily_units - MAX_DAILY_UNITS <= max_excess_units * overload_v)
                objective_terms.append((W_OVERLOAD * weight) * overload_v)
                if len(slot_hints) == num_sections:
                    hint_units = sum(units_list[i] for i in hint_day_secs)
                    model.add_hint(overload_v, 1 if hint_units > MAX_DAILY_UNITS else 0)

            min_start_v = model.new_int_var(MIN_HOUR, MAX_END_HOUR, f"min_s_{g_idx}_{d}")
            max_end_v = model.new_int_var(MIN_HOUR, MAX_END_HOUR, f"max_e_{g_idx}_{d}")
            for i in group_secs:
                model.add(min_start_v <= start_vars[i]).only_enforce_if(on_day_vars[i][d])
                model.add(max_end_v >= end_vars[i]).only_enforce_if(on_day_vars[i][d])

            sum_dur = sum(durations[i] * on_day_vars[i][d] for i in group_secs)
            total_gap_v = model.new_int_var(0, MAX_END_HOUR - MIN_HOUR, f"gap_{g_idx}_{d}")
            model.add(total_gap_v >= max_end_v - min_start_v - sum_dur)
            objective_terms.append((W_GAP_HOUR * weight) * total_gap_v)

            long_gap_v = model.new_bool_var(f"long_gap_{g_idx}_{d}")
            model.add(
                total_gap_v - (MAX_GAP_HOURS - 1) <= (MAX_END_HOUR - MIN_HOUR) * long_gap_v
            )
            objective_terms.append((W_LONG_GAP * weight) * long_gap_v)

            if len(slot_hints) == num_sections:
                if hint_day_secs:
                    h_min_s = min(slot_hints[i][1] for i in hint_day_secs)
                    h_max_e = max(slot_hints[i][1] + durations[i] for i in hint_day_secs)
                    h_sum_dur = sum(durations[i] for i in hint_day_secs)
                    h_gap = max(0, h_max_e - h_min_s - h_sum_dur)
                else:
                    h_min_s = MAX_END_HOUR
                    h_max_e = MIN_HOUR
                    h_gap = 0
                model.add_hint(min_start_v, h_min_s)
                model.add_hint(max_end_v, h_max_e)
                model.add_hint(total_gap_v, h_gap)
                model.add_hint(long_gap_v, 1 if h_gap >= MAX_GAP_HOURS else 0)

    # Small disruption tie-breaker for moving a section from its original slot.
    for i, sec in enumerate(sections):
        orig_day_idx = DAY_TO_INDEX.get(sec.day)
        dur = durations[i]
        if orig_day_idx is not None and MIN_HOUR <= sec.start_hour <= MAX_END_HOUR - dur:
            orig_slot = orig_day_idx * DAY_STRIDE + (sec.start_hour - MIN_HOUR)
            same_slot = model.new_bool_var(f"same_slot_{i}")
            model.add(slot_start_vars[i] == orig_slot).only_enforce_if(same_slot)
            objective_terms.append(W_MOVE * (1 - same_slot))
            if i in slot_hints:
                hint_slot = slot_hints[i][0] * DAY_STRIDE + (slot_hints[i][1] - MIN_HOUR)
                model.add_hint(same_slot, 1 if hint_slot == orig_slot else 0)

    for i, (hint_d, hint_s) in slot_hints.items():
        hint_slot = hint_d * DAY_STRIDE + (hint_s - MIN_HOUR)
        model.add_hint(day_vars[i], hint_d)
        model.add_hint(start_vars[i], hint_s)
        model.add_hint(end_vars[i], hint_s + durations[i])
        model.add_hint(slot_start_vars[i], hint_slot)
        for d in range(num_days):
            model.add_hint(on_day_vars[i][d], 1 if d == hint_d else 0)

    if objective_terms:
        model.minimize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.5, float(time_limit_seconds))
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = 1
    solver.parameters.linearization_level = 0

    status_code = solver.solve(model)
    status_name = solver.status_name(status_code)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return status_name, None

    assigned_slots = [
        (
            int(solver.value(day_vars[i])),
            int(solver.value(start_vars[i])),
            int(solver.value(start_vars[i])) + durations[i],
        )
        for i in range(num_sections)
    ]
    return status_name, assigned_slots


def _solve_rooms(
    schedule: SemesterSchedule,
    assigned_slots: list[tuple[int, int, int]],
    weighted_groups: list[tuple[tuple[int, ...], int]],
    time_limit_seconds: float,
    seed: int,
) -> tuple[str, list[str] | None]:
    """Stage 2 CP-SAT: assign non-overlapping eligible rooms minimizing far back-to-back & room moves."""
    sections = schedule.sections
    rooms = schedule.rooms
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_id_to_idx = {r.room_id: idx for idx, r in enumerate(rooms)}
    num_sections = len(sections)
    num_rooms = len(rooms)

    model = cp_model.CpModel()
    eligible_rooms: list[list[int]] = []
    assign_room_vars: list[dict[int, cp_model.IntVar]] = []

    for i, sec in enumerate(sections):
        course = course_by_id[sec.course_id]
        size = len(set(sec.student_ids))
        cand_rooms = [
            r_idx
            for r_idx, room in enumerate(rooms)
            if room.capacity >= size and (not course.requires_lab or room.is_lab)
        ]
        if not cand_rooms:
            raise ValueError(
                f"No eligible room for section {sec.section_id} "
                f"(size={size}, requires_lab={course.requires_lab})."
            )
        eligible_rooms.append(cand_rooms)
        sec_vars = {r_idx: model.new_bool_var(f"r_{i}_{r_idx}") for r_idx in cand_rooms}
        model.add_exactly_one(list(sec_vars.values()))
        assign_room_vars.append(sec_vars)

    # Hard constraint: no room double-booked at any (day, hour).
    active_by_dh: dict[tuple[int, int], list[int]] = {}
    for i, (day_idx, start_h, end_h) in enumerate(assigned_slots):
        for h in range(start_h, end_h):
            active_by_dh.setdefault((day_idx, h), []).append(i)

    for active_secs in active_by_dh.values():
        if len(active_secs) < 2:
            continue
        for r_idx in range(num_rooms):
            vars_in_room = [
                assign_room_vars[i][r_idx]
                for i in active_secs
                if r_idx in assign_room_vars[i]
            ]
            if len(vars_in_room) >= 2:
                model.add_at_most_one(vars_in_room)

    # Exact back-to-back pairs from the fixed Stage 1 time slots.
    b2b_pair_weights: Counter[tuple[int, int]] = Counter()
    for group_secs, weight in weighted_groups:
        if len(group_secs) < 2:
            continue
        by_day: dict[int, list[int]] = {}
        for i in group_secs:
            by_day.setdefault(assigned_slots[i][0], []).append(i)
        for day_secs in by_day.values():
            if len(day_secs) < 2:
                continue
            ordered = sorted(day_secs, key=lambda idx: (assigned_slots[idx][1], assigned_slots[idx][2]))
            for k in range(len(ordered) - 1):
                a, b = ordered[k], ordered[k + 1]
                if assigned_slots[b][1] == assigned_slots[a][2]:
                    pair = (a, b) if a < b else (b, a)
                    b2b_pair_weights[pair] += weight

    is_far: list[list[bool]] = [
        [rooms[r1].distance_to(rooms[r2]) > MAX_BACK_TO_BACK_DIST for r2 in range(num_rooms)]
        for r1 in range(num_rooms)
    ]

    objective_terms: list[cp_model.LinearExpr] = []

    for (i, j), weight in sorted(b2b_pair_weights.items()):
        far_pairs = [
            (ri, rj)
            for ri in eligible_rooms[i]
            for rj in eligible_rooms[j]
            if is_far[ri][rj]
        ]
        if not far_pairs:
            continue
        far_var = model.new_bool_var(f"far_{i}_{j}")
        for ri in eligible_rooms[i]:
            far_rj = [rj for rj in eligible_rooms[j] if is_far[ri][rj]]
            if not far_rj:
                continue
            model.add(
                far_var
                >= assign_room_vars[i][ri]
                + sum(assign_room_vars[j][rj] for rj in far_rj)
                - 1
            )
        objective_terms.append((W_FAR_B2B * weight) * far_var)

    # Tie-breaker: keep original room when eligible.
    for i, sec in enumerate(sections):
        orig_room_idx = room_id_to_idx.get(sec.room_id)
        if orig_room_idx is not None and orig_room_idx in assign_room_vars[i]:
            objective_terms.append(W_MOVE * (1 - assign_room_vars[i][orig_room_idx]))
            for r_idx, b in assign_room_vars[i].items():
                model.add_hint(b, 1 if r_idx == orig_room_idx else 0)

    if objective_terms:
        model.minimize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.5, float(time_limit_seconds))
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = 1
    solver.parameters.linearization_level = 0

    status_code = solver.solve(model)
    status_name = solver.status_name(status_code)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return status_name, None

    assigned_rooms = [
        rooms[
            next(r_idx for r_idx, b in assign_room_vars[i].items() if solver.value(b) == 1)
        ].room_id
        for i in range(num_sections)
    ]
    return status_name, assigned_rooms


def optimize_schedule(
    schedule: SemesterSchedule,
    time_limit_seconds: float = 15.0,
    seed: int = 42,
) -> OptimizationResult:
    """Repair hard violations and minimize soft penalties for a semester using CP-SAT."""
    t_start = time.perf_counter()
    before_metrics = summarize_schedule_metrics(schedule)
    working = copy.deepcopy(schedule)

    dropped_enrollments = _drop_missing_prerequisites(working)
    sections = working.sections

    if not sections:
        elapsed = time.perf_counter() - t_start
        after_metrics = summarize_schedule_metrics(working)
        return OptimizationResult(
            optimized_schedule=working,
            status="OPTIMAL",
            solve_time_seconds=elapsed,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
            dropped_enrollments=dropped_enrollments,
            moved_sections=[],
        )

    weighted_groups = _build_weighted_student_groups(sections)

    stage1_limit = max(0.5, float(time_limit_seconds) * 0.85)
    stage1_status, assigned_slots = _solve_time_slots(
        working,
        weighted_groups=weighted_groups,
        time_limit_seconds=stage1_limit,
        seed=seed,
    )

    moved_sections: list[dict[str, Any]] = []
    final_status = stage1_status

    if assigned_slots is not None:
        elapsed_so_far = time.perf_counter() - t_start
        stage2_limit = max(0.5, float(time_limit_seconds) - elapsed_so_far)
        stage2_status, assigned_rooms = _solve_rooms(
            working,
            assigned_slots=assigned_slots,
            weighted_groups=weighted_groups,
            time_limit_seconds=stage2_limit,
            seed=seed,
        )
        if assigned_rooms is not None:
            final_status = (
                "OPTIMAL"
                if stage1_status == "OPTIMAL" and stage2_status == "OPTIMAL"
                else "FEASIBLE"
            )
            for i, sec in enumerate(sections):
                orig_day = sec.day
                orig_start = int(sec.start_hour)
                orig_end = int(sec.end_hour)
                orig_room = sec.room_id

                day_idx, new_start, new_end = assigned_slots[i]
                new_day = DAYS[day_idx]
                new_room = assigned_rooms[i]

                sec.day = new_day
                sec.start_hour = new_start
                sec.end_hour = new_end
                sec.room_id = new_room

                if (
                    new_day != orig_day
                    or new_start != orig_start
                    or new_end != orig_end
                    or new_room != orig_room
                ):
                    moved_sections.append(
                        {
                            "section_id": sec.section_id,
                            "course_id": sec.course_id,
                            "from_day": orig_day,
                            "to_day": new_day,
                            "from_start_hour": orig_start,
                            "to_start_hour": new_start,
                            "from_end_hour": orig_end,
                            "to_end_hour": new_end,
                            "from_room_id": orig_room,
                            "to_room_id": new_room,
                        }
                    )
        else:
            final_status = stage2_status

    solve_time_seconds = time.perf_counter() - t_start
    after_metrics = summarize_schedule_metrics(working)

    return OptimizationResult(
        optimized_schedule=working,
        status=final_status,
        solve_time_seconds=solve_time_seconds,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
        dropped_enrollments=dropped_enrollments,
        moved_sections=moved_sections,
    )

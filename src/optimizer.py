from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass, field
import time
from typing import Any

from ortools.sat.python import cp_model

from src.checker import summarize_schedule_metrics
from src.irregular_resolver import (
    reassign_irregular_sections,
    suggest_replacement_courses,
)
from src.models import (
    DAYS,
    HOURS,
    Instructor,
    MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS,
    MAX_GAP_HOURS,
    Section,
    SemesterSchedule,
    Student,
)

DAY_TO_INDEX: dict[str, int] = {day: idx for idx, day in enumerate(DAYS)}
MIN_HOUR: int = HOURS[0]
MAX_END_HOUR: int = HOURS[-1] + 1
DAY_STRIDE: int = (MAX_END_HOUR - MIN_HOUR) + 1  # 11 -> prevents cross-day adjacency

W_OVERLOAD: int = 100
W_LONG_GAP: int = 60
W_FAR_B2B: int = 60
W_GAP_HOUR: int = 10
W_INST_LOAD_BALANCE: int = 5
W_DEPT_MISMATCH: int = 2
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
    reassigned_instructors: list[dict[str, str]] = field(default_factory=list)
    unstaffable_sections: list[str] = field(default_factory=list)
    switched_irregular_sections: list[dict[str, Any]] = field(default_factory=list)
    replacement_suggestions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "semester_id": int(self.optimized_schedule.semester_id),
            "status": self.status,
            "solve_time_seconds": float(self.solve_time_seconds),
            "before_metrics": copy.deepcopy(self.before_metrics),
            "after_metrics": copy.deepcopy(self.after_metrics),
            "dropped_enrollments": [dict(item) for item in self.dropped_enrollments],
            "moved_sections": [dict(item) for item in self.moved_sections],
            "reassigned_instructors": [dict(item) for item in self.reassigned_instructors],
            "unstaffable_sections": list(self.unstaffable_sections),
            "switched_irregular_sections": [
                dict(item) for item in self.switched_irregular_sections
            ],
            "replacement_suggestions": [
                copy.deepcopy(item) for item in self.replacement_suggestions
            ],
            "dropped_count": len(self.dropped_enrollments),
            "moved_count": len(self.moved_sections),
            "reassigned_count": len(self.reassigned_instructors),
            "unstaffable_count": len(self.unstaffable_sections),
            "switched_irregular_count": len(self.switched_irregular_sections),
            "replacement_suggestion_count": len(self.replacement_suggestions),
        }


def _clean_enrollments(schedule: SemesterSchedule) -> list[dict[str, str]]:
    """Remove dropped-student and missing-prerequisite enrollments in-place."""
    course_by_id = {c.course_id: c for c in schedule.courses}
    student_by_id = {s.student_id: s for s in schedule.students}
    dropped: list[dict[str, str]] = []

    for sec in schedule.sections:
        course = course_by_id[sec.course_id]
        kept: list[str] = []
        seen_dropped: set[str] = set()
        for sid in sec.student_ids:
            student = student_by_id.get(sid)
            if student is None:
                kept.append(sid)
                continue
            if student.is_dropped:
                if sid not in seen_dropped:
                    seen_dropped.add(sid)
                    dropped.append(
                        {
                            "student_id": sid,
                            "section_id": sec.section_id,
                            "course_id": sec.course_id,
                            "reason": "dropped_student",
                        }
                    )
                continue
            if course.prereqs:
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
                                "reason": "missing_prerequisite",
                                "missing_prereqs": ",".join(missing),
                            }
                        )
                    continue
            kept.append(sid)
        sec.student_ids = kept

    return dropped


def _preferred_department(
    sec: Section,
    instructor_by_id: dict[str, Instructor],
) -> str:
    old_inst = instructor_by_id.get(sec.instructor_id)
    if old_inst is not None and old_inst.department:
        return old_inst.department
    return "".join(ch for ch in sec.course_id if ch.isalpha()).upper()


def _assign_unpinned_disrupted_instructors(
    schedule: SemesterSchedule,
    unpinned_disrupted_indices: list[int],
    active_instructors: list[Instructor],
) -> dict[int, str]:
    """Greedily assign balanced, department-matched active instructors to unpinned disrupted sections."""
    if not unpinned_disrupted_indices or not active_instructors:
        return {}

    sections = schedule.sections
    instructor_by_id = {inst.instructor_id: inst for inst in schedule.instructors}
    active_ids = {inst.instructor_id for inst in active_instructors}
    unpinned_set = set(unpinned_disrupted_indices)

    assigned_sections: Counter[str] = Counter()
    assigned_hours: Counter[str] = Counter()
    busy_slots: dict[str, list[tuple[str, int, int]]] = {}

    for i, sec in enumerate(sections):
        if i not in unpinned_set and sec.instructor_id in active_ids:
            dur = max(1, int(sec.end_hour - sec.start_hour))
            assigned_sections[sec.instructor_id] += 1
            assigned_hours[sec.instructor_id] += dur
            busy_slots.setdefault(sec.instructor_id, []).append(
                (sec.day, int(sec.start_hour), int(sec.end_hour))
            )

    max_weekly_hours = len(DAYS) * (MAX_END_HOUR - MIN_HOUR)
    assignments: dict[int, str] = {}

    for i in unpinned_disrupted_indices:
        sec = sections[i]
        dur = max(1, int(sec.end_hour - sec.start_hour))
        pref_dept = _preferred_department(sec, instructor_by_id)

        def is_busy_at_orig(inst_id: str) -> int:
            for d, s_h, e_h in busy_slots.get(inst_id, ()):
                if d == sec.day and int(sec.start_hour) < e_h and s_h < int(sec.end_hour):
                    return 1
            return 0

        best_inst = min(
            active_instructors,
            key=lambda inst: (
                1 if assigned_hours[inst.instructor_id] + dur > max_weekly_hours else 0,
                assigned_sections[inst.instructor_id]
                + (0 if pref_dept and inst.department == pref_dept else 1),
                0 if pref_dept and inst.department == pref_dept else 1,
                is_busy_at_orig(inst.instructor_id),
                assigned_hours[inst.instructor_id],
                inst.instructor_id,
            ),
        )
        chosen_id = best_inst.instructor_id
        assignments[i] = chosen_id
        assigned_sections[chosen_id] += 1
        assigned_hours[chosen_id] += dur
        busy_slots.setdefault(chosen_id, []).append(
            (sec.day, int(sec.start_hour), int(sec.end_hour))
        )

    return assignments


def _valid_pinned_slot(sec: Section) -> tuple[int, int] | None:
    if not sec.is_pinned:
        return None
    orig_day_idx = DAY_TO_INDEX.get(sec.day)
    if orig_day_idx is None:
        return None
    start_h = int(sec.start_hour)
    end_h = int(sec.end_hour)
    if not (MIN_HOUR <= start_h < end_h <= MAX_END_HOUR):
        return None
    return orig_day_idx, start_h


def _build_weighted_student_groups(
    sections: list[Section],
    student_by_id: dict[str, Student] | None = None,
    irregular_weight_multiplier: int = 3,
) -> list[tuple[tuple[int, ...], int]]:
    """Deduplicate students with identical section-sets into weighted groups."""
    sections_by_student: dict[str, list[int]] = {}
    for i, sec in enumerate(sections):
        for sid in set(sec.student_ids):
            sections_by_student.setdefault(sid, []).append(i)

    irreg_weight = max(1, int(irregular_weight_multiplier))
    group_weights: Counter[tuple[int, ...]] = Counter()
    for sid, sec_indices in sections_by_student.items():
        if not sec_indices:
            continue
        key = tuple(sorted(sec_indices))
        student = student_by_id.get(sid) if student_by_id is not None else None
        weight = irreg_weight if (student is not None and student.is_irregular) else 1
        group_weights[key] += weight

    return sorted(group_weights.items())


def _build_feasible_slot_hints(
    schedule: SemesterSchedule,
    durations: list[int],
    sizes: list[int],
    requires_lab: list[bool],
    weighted_groups: list[tuple[tuple[int, ...], int]],
    pinned_slots: dict[int, tuple[int, int]],
    reassignment_indices: set[int],
    active_instructors: list[Instructor],
    preferred_depts: dict[int, str],
) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    """Construct a fast greedy conflict-free (day_idx, start_hour) & instructor hint for Stage 1."""
    sections = schedule.sections
    rooms = schedule.rooms
    num_days = len(DAYS)
    num_sections = len(sections)

    lab_room_caps = sorted((r.capacity for r in rooms if r.is_lab), reverse=True)
    all_room_caps = sorted((r.capacity for r in rooms), reverse=True)

    # Precompute neighbor sets for student hard constraints (and fixed-instructor constraints).
    student_neighbors: list[set[int]] = [set() for _ in range(num_sections)]
    for group_secs, _ in weighted_groups:
        for a in group_secs:
            for b in group_secs:
                if a != b:
                    student_neighbors[a].add(b)

    inst_load: Counter[str] = Counter()
    for i, sec in enumerate(sections):
        if i not in reassignment_indices and sec.instructor_id:
            inst_load[sec.instructor_id] += 1

    placed: dict[int, tuple[int, int]] = {}
    placed_inst: dict[int, int] = {}
    inst_busy: dict[str, list[tuple[int, int, int]]] = {}
    # Track active section sizes per (day, hour) for capacity-tier feasibility.
    lab_active: dict[tuple[int, int], list[int]] = {}
    all_active: dict[tuple[int, int], list[int]] = {}

    def fits_room_caps(active_sizes: list[int], new_size: int, avail_caps: list[int]) -> bool:
        needed = sorted(active_sizes + [new_size], reverse=True)
        if len(needed) > len(avail_caps):
            return False
        return all(n <= c for n, c in zip(needed, avail_caps))

    def inst_is_free(inst_id: str, d: int, s: int, e: int) -> bool:
        for bd, bs, be in inst_busy.get(inst_id, ()):
            if bd == d and s < be and bs < e:
                return False
        return True

    def pick_instructor(i: int, d: int, s: int) -> int | None:
        e = s + durations[i]
        pref_dept = preferred_depts.get(i, "")
        ordered = sorted(
            range(len(active_instructors)),
            key=lambda idx: (
                0 if active_instructors[idx].department == pref_dept else 1,
                inst_load[active_instructors[idx].instructor_id],
                idx,
            ),
        )
        for idx in ordered:
            if inst_is_free(active_instructors[idx].instructor_id, d, s, e):
                return idx
        return None

    def can_place_time(i: int, d: int, s: int, inst_id: str) -> bool:
        e = s + durations[i]
        for nb in student_neighbors[i]:
            if nb in placed:
                nd, ns = placed[nb]
                if nd == d and s < ns + durations[nb] and ns < e:
                    return False
        if inst_id and not inst_is_free(inst_id, d, s, e):
            return False
        for h in range(s, e):
            if requires_lab[i] and not fits_room_caps(
                lab_active.get((d, h), []), sizes[i], lab_room_caps
            ):
                return False
            if not fits_room_caps(all_active.get((d, h), []), sizes[i], all_room_caps):
                return False
        return True

    def commit(i: int, d: int, s: int, chosen_inst_idx: int | None = None) -> None:
        e = s + durations[i]
        placed[i] = (d, s)
        if chosen_inst_idx is not None:
            placed_inst[i] = chosen_inst_idx
            inst_id = active_instructors[chosen_inst_idx].instructor_id
            inst_load[inst_id] += 1
        else:
            inst_id = sections[i].instructor_id
        if inst_id:
            inst_busy.setdefault(inst_id, []).append((d, s, e))
        for h in range(s, e):
            if requires_lab[i]:
                lab_active.setdefault((d, h), []).append(sizes[i])
            all_active.setdefault((d, h), []).append(sizes[i])

    # 1. Commit all pinned sections first so unpinned sections route around them.
    for i in sorted(pinned_slots):
        pd, ps = pinned_slots[i]
        if i in reassignment_indices:
            chosen = pick_instructor(i, pd, ps)
            commit(i, pd, ps, chosen_inst_idx=chosen)
        else:
            commit(i, pd, ps)

    # 2. Try keeping each non-pinned section at its original slot first; collect conflicts to relocate.
    deferred: list[int] = []
    for i, sec in enumerate(sections):
        if i in placed:
            continue
        orig_d = DAY_TO_INDEX.get(sec.day)
        orig_s = int(sec.start_hour)
        if orig_d is not None and MIN_HOUR <= orig_s <= MAX_END_HOUR - durations[i]:
            if i in reassignment_indices:
                chosen = pick_instructor(i, orig_d, orig_s)
                if chosen is not None and can_place_time(
                    i, orig_d, orig_s, active_instructors[chosen].instructor_id
                ):
                    commit(i, orig_d, orig_s, chosen_inst_idx=chosen)
                    continue
            elif can_place_time(i, orig_d, orig_s, sec.instructor_id):
                commit(i, orig_d, orig_s)
                continue
        deferred.append(i)

    # 3. Relocate deferred non-pinned sections to the first conflict-free slot.
    for i in deferred:
        dur = durations[i]
        found = False
        for d in range(num_days):
            for s in range(MIN_HOUR, MAX_END_HOUR - dur + 1):
                if i in reassignment_indices:
                    chosen = pick_instructor(i, d, s)
                    if chosen is not None and can_place_time(
                        i, d, s, active_instructors[chosen].instructor_id
                    ):
                        commit(i, d, s, chosen_inst_idx=chosen)
                        found = True
                        break
                elif can_place_time(i, d, s, sections[i].instructor_id):
                    commit(i, d, s)
                    found = True
                    break
            if found:
                break

    return placed, placed_inst


def _solve_time_slots(
    schedule: SemesterSchedule,
    weighted_groups: list[tuple[tuple[int, ...], int]],
    reassignment_indices: list[int],
    active_instructors: list[Instructor],
    time_limit_seconds: float,
    seed: int,
) -> tuple[str, list[tuple[int, int, int]] | None, dict[int, str]]:
    """Stage 1 CP-SAT: assign conflict-free slots (and disrupted instructors) minimizing overload & gaps."""
    sections = schedule.sections
    rooms = schedule.rooms
    course_by_id = {c.course_id: c for c in schedule.courses}
    room_by_id = {r.room_id: r for r in rooms}
    instructor_by_id = {inst.instructor_id: inst for inst in schedule.instructors}
    reassignment_set = set(reassignment_indices)

    num_days = len(DAYS)
    num_sections = len(sections)
    max_slot = num_days * DAY_STRIDE - 1

    model = cp_model.CpModel()

    durations: list[int] = []
    units_list: list[int] = []
    sizes: list[int] = []
    requires_lab: list[bool] = []
    pinned_slots: dict[int, tuple[int, int]] = {}
    day_vars: list[cp_model.IntVar] = []
    on_day_vars: list[list[cp_model.IntVar]] = []
    start_vars: list[cp_model.IntVar] = []
    end_vars: list[cp_model.IntVar] = []
    slot_start_vars: list[cp_model.IntVar] = []
    slot_end_vars: list[cp_model.IntVar] = []
    interval_vars: list[cp_model.IntervalVar] = []

    for i, sec in enumerate(sections):
        course = course_by_id[sec.course_id]
        dur = max(1, int(sec.end_hour - sec.start_hour))
        raw_size = len(set(sec.student_ids))
        eff_size = raw_size
        eff_lab = bool(course.requires_lab)

        # If pinned to a valid eligible room, reserve that room's capacity & lab tier in Stage 1.
        if sec.is_pinned:
            pinned_room = room_by_id.get(sec.room_id)
            if (
                pinned_room is not None
                and pinned_room.capacity >= raw_size
                and (not course.requires_lab or pinned_room.is_lab)
            ):
                eff_size = pinned_room.capacity
                eff_lab = bool(course.requires_lab or pinned_room.is_lab)

        durations.append(dur)
        units_list.append(int(course.units))
        sizes.append(eff_size)
        requires_lab.append(eff_lab)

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

        pinned_slot = _valid_pinned_slot(sec)
        if pinned_slot is not None:
            pinned_slots[i] = pinned_slot
            model.add(day_v == pinned_slot[0])
            model.add(start_v == pinned_slot[1])

        day_vars.append(day_v)
        on_day_vars.append(day_bools)
        start_vars.append(start_v)
        end_vars.append(end_v)
        slot_start_vars.append(slot_start_v)
        slot_end_vars.append(slot_end_v)
        interval_vars.append(interval_v)

    # Hard constraint 1: instructor no-overlap (including joint reassignment for disrupted sections).
    assign_inst_vars: dict[int, list[cp_model.IntVar]] = {}
    preferred_depts: dict[int, str] = {}
    fixed_by_inst: dict[str, list[int]] = {}
    for i, sec in enumerate(sections):
        if i not in reassignment_set and sec.instructor_id:
            fixed_by_inst.setdefault(sec.instructor_id, []).append(i)

    if reassignment_indices and active_instructors:
        num_active = len(active_instructors)
        opt_intervals_by_inst: list[list[cp_model.IntervalVar]] = [[] for _ in range(num_active)]
        for i in reassignment_indices:
            preferred_depts[i] = _preferred_department(sections[i], instructor_by_id)
            choices = [
                model.new_bool_var(f"inst_{i}_{inst_idx}") for inst_idx in range(num_active)
            ]
            model.add_exactly_one(choices)
            assign_inst_vars[i] = choices
            for inst_idx, choice_v in enumerate(choices):
                opt_iv = model.new_optional_interval_var(
                    slot_start_vars[i],
                    durations[i],
                    slot_end_vars[i],
                    choice_v,
                    f"opt_iv_{i}_{inst_idx}",
                )
                opt_intervals_by_inst[inst_idx].append(opt_iv)

        for inst_idx, inst in enumerate(active_instructors):
            fixed_ivs = [interval_vars[i] for i in fixed_by_inst.get(inst.instructor_id, ())]
            all_ivs = fixed_ivs + opt_intervals_by_inst[inst_idx]
            if len(all_ivs) >= 2:
                model.add_no_overlap(all_ivs)

        # Also enforce no-overlap for any fixed instructor not in active_instructors (defensive).
        active_id_set = {inst.instructor_id for inst in active_instructors}
        for inst_id, sec_indices in fixed_by_inst.items():
            if inst_id not in active_id_set and len(sec_indices) >= 2:
                model.add_no_overlap([interval_vars[i] for i in sec_indices])
    else:
        for sec_indices in fixed_by_inst.values():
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
    slot_hints, inst_hints = _build_feasible_slot_hints(
        schedule,
        durations=durations,
        sizes=sizes,
        requires_lab=requires_lab,
        weighted_groups=weighted_groups,
        pinned_slots=pinned_slots,
        reassignment_indices=reassignment_set,
        active_instructors=active_instructors,
        preferred_depts=preferred_depts,
    )

    objective_terms: list[cp_model.LinearExpr] = []

    # Instructor reassignment preferences: balance load & prefer same department.
    if assign_inst_vars:
        base_loads = [len(fixed_by_inst.get(inst.instructor_id, ())) for inst in active_instructors]
        max_possible_load = max(base_loads, default=0) + len(reassignment_indices)
        max_inst_load = model.new_int_var(0, max_possible_load, "max_inst_load")
        for inst_idx in range(len(active_instructors)):
            total_load = base_loads[inst_idx] + sum(
                assign_inst_vars[i][inst_idx] for i in reassignment_indices
            )
            model.add(max_inst_load >= total_load)
        objective_terms.append(W_INST_LOAD_BALANCE * max_inst_load)

        for i in reassignment_indices:
            pref_dept = preferred_depts[i]
            for inst_idx, inst in enumerate(active_instructors):
                coeff = base_loads[inst_idx]
                if pref_dept and inst.department != pref_dept:
                    coeff += W_DEPT_MISMATCH
                if coeff > 0:
                    objective_terms.append(coeff * assign_inst_vars[i][inst_idx])

        if len(inst_hints) == len(reassignment_indices):
            hint_loads = list(base_loads)
            for i in reassignment_indices:
                chosen_idx = inst_hints[i]
                hint_loads[chosen_idx] += 1
                for inst_idx, choice_v in enumerate(assign_inst_vars[i]):
                    model.add_hint(choice_v, 1 if inst_idx == chosen_idx else 0)
            model.add_hint(max_inst_load, max(hint_loads, default=0))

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

    # Small disruption tie-breaker for moving an unpinned section from its original slot.
    for i, sec in enumerate(sections):
        if i in pinned_slots:
            continue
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
        return status_name, None, {}

    assigned_slots = [
        (
            int(solver.value(day_vars[i])),
            int(solver.value(start_vars[i])),
            int(solver.value(start_vars[i])) + durations[i],
        )
        for i in range(num_sections)
    ]
    assigned_instructors: dict[int, str] = {}
    for i, choices in assign_inst_vars.items():
        chosen_idx = next(idx for idx, b in enumerate(choices) if solver.value(b) == 1)
        assigned_instructors[i] = active_instructors[chosen_idx].instructor_id
    return status_name, assigned_slots, assigned_instructors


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
        if sec.is_pinned:
            orig_room_idx = room_id_to_idx.get(sec.room_id)
            if orig_room_idx is not None and orig_room_idx in cand_rooms:
                cand_rooms = [orig_room_idx]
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
    irregular_weight_multiplier: int = 3,
) -> OptimizationResult:
    """Repair hard violations and minimize soft penalties for a semester using CP-SAT."""
    t_start = time.perf_counter()
    before_metrics = summarize_schedule_metrics(schedule)
    working = copy.deepcopy(schedule)

    dropped_enrollments = _clean_enrollments(working)
    if not working.sections:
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
            reassigned_instructors=[],
            unstaffable_sections=[],
            switched_irregular_sections=[],
            replacement_suggestions=[],
        )

    working, switched_irregular_sections = reassign_irregular_sections(working)
    sections = working.sections

    active_instructors = [inst for inst in working.instructors if inst.is_active]
    active_inst_ids = {inst.instructor_id for inst in active_instructors}
    disrupted_indices = [
        i
        for i, sec in enumerate(sections)
        if (not sec.instructor_id) or (sec.instructor_id not in active_inst_ids)
    ]

    unstaffable_sections: list[str] = []
    reassigned_instructors: list[dict[str, str]] = []
    orig_instructors = [sec.instructor_id for sec in sections]
    preassigned_instructors: dict[int, str] = {}

    if disrupted_indices and not active_instructors:
        for i in disrupted_indices:
            unstaffable_sections.append(sections[i].section_id)
            sections[i].instructor_id = ""
        reassignment_indices: list[int] = []
    else:
        # Pinned disrupted sections are solved jointly in CP-SAT so they keep their exact
        # pinned slot while choosing a conflict-free active instructor; unpinned disrupted
        # sections get balanced greedy assignment and Stage 1 CP-SAT places them conflict-free.
        pinned_disrupted = [i for i in disrupted_indices if _valid_pinned_slot(sections[i]) is not None]
        unpinned_disrupted = [i for i in disrupted_indices if i not in set(pinned_disrupted)]
        preassigned_instructors = _assign_unpinned_disrupted_instructors(
            working,
            unpinned_disrupted_indices=unpinned_disrupted,
            active_instructors=active_instructors,
        )
        for i, new_inst in preassigned_instructors.items():
            sections[i].instructor_id = new_inst
        reassignment_indices = pinned_disrupted

    student_by_id = {s.student_id: s for s in working.students}
    weighted_groups = _build_weighted_student_groups(
        sections,
        student_by_id=student_by_id,
        irregular_weight_multiplier=irregular_weight_multiplier,
    )

    stage1_limit = max(0.5, float(time_limit_seconds) * 0.85)
    stage1_status, assigned_slots, assigned_instructors = _solve_time_slots(
        working,
        weighted_groups=weighted_groups,
        reassignment_indices=reassignment_indices,
        active_instructors=active_instructors,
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
            all_assigned_instructors = dict(preassigned_instructors)
            all_assigned_instructors.update(assigned_instructors)
            for i, sec in enumerate(sections):
                orig_day = sec.day
                orig_start = int(sec.start_hour)
                orig_end = int(sec.end_hour)
                orig_room = sec.room_id
                orig_inst = orig_instructors[i]

                day_idx, new_start, new_end = assigned_slots[i]
                new_day = DAYS[day_idx]
                new_room = assigned_rooms[i]

                sec.day = new_day
                sec.start_hour = new_start
                sec.end_hour = new_end
                sec.room_id = new_room

                if i in all_assigned_instructors:
                    new_inst = all_assigned_instructors[i]
                    sec.instructor_id = new_inst
                    if new_inst != orig_inst:
                        reassigned_instructors.append(
                            {
                                "section_id": sec.section_id,
                                "course_id": sec.course_id,
                                "old_instructor_id": orig_inst,
                                "new_instructor_id": new_inst,
                            }
                        )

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
            for i in preassigned_instructors:
                sections[i].instructor_id = orig_instructors[i]
            final_status = stage2_status
    else:
        for i in preassigned_instructors:
            sections[i].instructor_id = orig_instructors[i]

    replacement_suggestions: list[dict[str, Any]] = []
    for entry in dropped_enrollments:
        if entry.get("reason") != "missing_prerequisite":
            continue
        missing_raw = entry.get("missing_prereqs", "")
        missing_list = [p for p in missing_raw.split(",") if p]
        suggestions = suggest_replacement_courses(
            working,
            student_id=entry["student_id"],
            dropped_course_id=entry["course_id"],
            max_results=3,
        )
        replacement_suggestions.append(
            {
                "student_id": entry["student_id"],
                "dropped_course_id": entry["course_id"],
                "dropped_section_id": entry["section_id"],
                "missing_prereqs": missing_list,
                "suggestions": suggestions,
            }
        )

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
        reassigned_instructors=reassigned_instructors,
        unstaffable_sections=unstaffable_sections,
        switched_irregular_sections=switched_irregular_sections,
        replacement_suggestions=replacement_suggestions,
    )

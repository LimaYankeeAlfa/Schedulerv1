from __future__ import annotations

import copy
import json

from src.checker import check_schedule
from src.generator import generate_dataset, load_dataset
from src.optimizer import OptimizationResult, optimize_schedule


def test_optimize_latest_dirty_semester_from_saved_dataset() -> None:
    bundle = load_dataset("data")
    dirty_schedule = bundle.dirty_semesters[-1]
    original_snapshot = copy.deepcopy(dirty_schedule.to_dict())

    result = optimize_schedule(dirty_schedule, time_limit_seconds=15.0, seed=42)

    assert isinstance(result, OptimizationResult)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.solve_time_seconds > 0.0

    # Input schedule must not be mutated.
    assert dirty_schedule.to_dict() == original_snapshot

    # Hard errors must drop from > 0 to 0.
    assert result.before_metrics["hard_error_count"] > 0
    assert result.after_metrics["hard_error_count"] == 0

    direct_errors = check_schedule(result.optimized_schedule)
    assert [err for err in direct_errors if err.severity == "hard"] == []

    # Soft errors must strictly decrease, and gap / overload metrics must improve without regression.
    assert result.after_metrics["soft_error_count"] < result.before_metrics["soft_error_count"]
    gap_improved = result.after_metrics["avg_gap_hours"] < result.before_metrics["avg_gap_hours"]
    overload_improved = (
        result.after_metrics["overloaded_student_days"]
        < result.before_metrics["overloaded_student_days"]
    )
    assert gap_improved or overload_improved
    assert result.after_metrics["avg_gap_hours"] <= result.before_metrics["avg_gap_hours"]
    assert (
        result.after_metrics["overloaded_student_days"]
        <= result.before_metrics["overloaded_student_days"]
    )

    # Dropped enrollments and moved sections should be populated and summary must serialize.
    expected_prereq_drops = result.before_metrics["counts_by_category"]["missing_prerequisite"]
    assert len(result.dropped_enrollments) == expected_prereq_drops
    assert len(result.moved_sections) > 0

    summary = result.to_dict()
    assert summary["status"] == result.status
    assert summary["dropped_count"] == len(result.dropped_enrollments)
    assert summary["moved_count"] == len(result.moved_sections)
    json.dumps(summary)


def test_optimize_scaling_300_students() -> None:
    bundle = generate_dataset(seed=42, num_semesters=6, num_students=300)
    dirty_schedule = bundle.dirty_semesters[-1]

    result = optimize_schedule(dirty_schedule, time_limit_seconds=10.0, seed=42)

    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert result.before_metrics["hard_error_count"] > 0
    assert result.after_metrics["hard_error_count"] == 0
    assert result.after_metrics["soft_error_count"] < result.before_metrics["soft_error_count"]
    assert result.solve_time_seconds < 10.0

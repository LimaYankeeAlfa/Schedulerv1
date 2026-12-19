from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from src.checker import check_schedule, check_semesters, evaluate_against_ground_truth
from src.generator import generate_dataset, load_dataset
from src.ml_model import run_ml_pipeline
from src.models import DatasetBundle
from src.optimizer import optimize_schedule


def _load_or_generate_default_dataset(
    data_dir: str | Path = "data",
    seed: int = 42,
    num_semesters: int = 6,
) -> DatasetBundle:
    base = Path(data_dir)
    required = (
        base / "clean_schedule.json",
        base / "dirty_schedule.json",
        base / "ground_truth_errors.json",
    )
    if all(path.is_file() for path in required):
        return load_dataset(base)
    return generate_dataset(seed=seed, num_semesters=num_semesters)


def _extract_schedule_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "hard_error_count": int(metrics["hard_error_count"]),
        "soft_error_count": int(metrics["soft_error_count"]),
        "avg_gap_hours": round(float(metrics["avg_gap_hours"]), 4),
        "overloaded_student_days": int(metrics["overloaded_student_days"]),
        "far_back_to_back_count": int(metrics["far_back_to_back_count"]),
        "room_utilization": round(float(metrics["room_utilization"]), 4),
    }


def run_benchmark(
    student_counts: tuple[int, ...] = (100, 300, 600, 1000),
    seed: int = 42,
    num_semesters: int = 6,
    optimizer_time_limit: float = 8.0,
    output_path: str | Path = "data/eval_report.json",
) -> dict[str, Any]:
    """Run error recall, before/after optimization, scaling, and ML evaluation benchmarks."""
    default_bundle = _load_or_generate_default_dataset(
        data_dir="data",
        seed=seed,
        num_semesters=num_semesters,
    )

    # 1. Error recall check on default dataset.
    detected_errors = check_semesters(default_bundle.dirty_semesters)
    error_recall = evaluate_against_ground_truth(
        detected_errors,
        default_bundle.ground_truth_errors,
    )

    # 2. Before/after optimization summary on the latest dirty semester.
    latest_dirty = default_bundle.dirty_semesters[-1]
    opt_result = optimize_schedule(
        latest_dirty,
        time_limit_seconds=optimizer_time_limit,
        seed=seed,
    )
    before_after: dict[str, Any] = {
        "semester_id": int(latest_dirty.semester_id),
        "status": opt_result.status,
        "solve_time_seconds": round(float(opt_result.solve_time_seconds), 4),
        "dropped_count": len(opt_result.dropped_enrollments),
        "moved_count": len(opt_result.moved_sections),
        "before": _extract_schedule_summary(opt_result.before_metrics),
        "after": _extract_schedule_summary(opt_result.after_metrics),
    }

    # 3. Runtime vs. student count scaling.
    scaling: list[dict[str, Any]] = []
    for num_students in student_counts:
        t0 = time.perf_counter()
        scaled_bundle = generate_dataset(
            seed=seed,
            num_semesters=num_semesters,
            num_students=int(num_students),
        )
        generate_seconds = time.perf_counter() - t0

        scaled_latest = scaled_bundle.dirty_semesters[-1]

        t1 = time.perf_counter()
        check_schedule(scaled_latest)
        check_seconds = time.perf_counter() - t1

        t2 = time.perf_counter()
        scaled_opt = optimize_schedule(
            scaled_latest,
            time_limit_seconds=optimizer_time_limit,
            seed=seed,
        )
        optimize_seconds = time.perf_counter() - t2

        scaling.append(
            {
                "num_students": int(num_students),
                "num_sections": int(len(scaled_latest.sections)),
                "generate_seconds": round(float(generate_seconds), 6),
                "check_seconds": round(float(check_seconds), 6),
                "optimize_seconds": round(float(optimize_seconds), 6),
                "status": scaled_opt.status,
                "before_hard_errors": int(scaled_opt.before_metrics["hard_error_count"]),
                "after_hard_errors": int(scaled_opt.after_metrics["hard_error_count"]),
                "before_soft_errors": int(scaled_opt.before_metrics["soft_error_count"]),
                "after_soft_errors": int(scaled_opt.after_metrics["soft_error_count"]),
                "before_avg_gap_hours": round(
                    float(scaled_opt.before_metrics["avg_gap_hours"]), 4
                ),
                "after_avg_gap_hours": round(
                    float(scaled_opt.after_metrics["avg_gap_hours"]), 4
                ),
                "before_room_utilization": round(
                    float(scaled_opt.before_metrics["room_utilization"]), 4
                ),
                "after_room_utilization": round(
                    float(scaled_opt.after_metrics["room_utilization"]), 4
                ),
            }
        )

    # 4. ML evaluation summary.
    ml_output = run_ml_pipeline(default_bundle.dirty_semesters, seed=seed)
    demand = ml_output["demand_model"]
    risk = ml_output["risk_model"]
    ml_summary: dict[str, Any] = {
        "demand_model": {
            "model_name": demand["model_name"],
            "train_semesters": list(demand["train_semesters"]),
            "test_semester": int(demand["test_semester"]),
            "metrics": dict(demand["metrics"]),
        },
        "risk_model": {
            "model_name": risk["model_name"],
            "train_semesters": list(risk["train_semesters"]),
            "test_semester": int(risk["test_semester"]),
            "metrics": dict(risk["metrics"]),
        },
    }

    report: dict[str, Any] = {
        "seed": int(seed),
        "num_semesters": int(num_semesters),
        "optimizer_time_limit": float(optimizer_time_limit),
        "error_recall": error_recall,
        "before_after": before_after,
        "scaling": scaling,
        "ml_summary": ml_summary,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark()
    recall = report["error_recall"]["hard_recall"]
    before_soft = report["before_after"]["before"]["soft_error_count"]
    after_hard = report["before_after"]["after"]["hard_error_count"]
    after_soft = report["before_after"]["after"]["soft_error_count"]
    print(
        f"Benchmark complete -> data/eval_report.json | "
        f"hard_recall={recall:.4f} | "
        f"after_hard={after_hard} | soft={before_soft}->{after_soft}"
    )


if __name__ == "__main__":
    main()

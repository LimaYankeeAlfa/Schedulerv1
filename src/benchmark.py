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
    data_dir: str | Path = "data", seed: int = 42, num_semesters: int = 6,
) -> DatasetBundle:
    base = Path(data_dir)
    if all((base / f).is_file() for f in ("clean_schedule.json", "dirty_schedule.json", "ground_truth_errors.json")):
        return load_dataset(base)
    return generate_dataset(seed=seed, num_semesters=num_semesters)


def _extract_schedule_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "hard_error_count": int(metrics["hard_error_count"]), "soft_error_count": int(metrics["soft_error_count"]),
        "avg_gap_hours": round(float(metrics["avg_gap_hours"]), 4),
        "overloaded_student_days": int(metrics["overloaded_student_days"]),
        "far_back_to_back_count": int(metrics["far_back_to_back_count"]),
        "room_utilization": round(float(metrics["room_utilization"]), 4),
    }


def run_benchmark(
    student_counts: tuple[int, ...] = (100, 300, 600, 1000), seed: int = 42, num_semesters: int = 6,
    optimizer_time_limit: float = 8.0, output_path: str | Path = "data/eval_report.json",
) -> dict[str, Any]:
    """Run error recall, before/after optimization, scaling, and ML evaluation benchmarks."""
    bundle = _load_or_generate_default_dataset("data", seed=seed, num_semesters=num_semesters)
    error_recall = evaluate_against_ground_truth(check_semesters(bundle.dirty_semesters), bundle.ground_truth_errors)

    latest_dirty = bundle.dirty_semesters[-1]
    opt = optimize_schedule(latest_dirty, time_limit_seconds=optimizer_time_limit, seed=seed)
    before_after: dict[str, Any] = {
        "semester_id": int(latest_dirty.semester_id), "status": opt.status,
        "solve_time_seconds": round(float(opt.solve_time_seconds), 4),
        "dropped_count": len(opt.dropped_enrollments), "moved_count": len(opt.moved_sections),
        "before": _extract_schedule_summary(opt.before_metrics), "after": _extract_schedule_summary(opt.after_metrics),
    }

    scaling: list[dict[str, Any]] = []
    for num_students in student_counts:
        t0 = time.perf_counter()
        scaled_latest = generate_dataset(seed=seed, num_semesters=num_semesters, num_students=int(num_students)).dirty_semesters[-1]
        t1 = time.perf_counter()
        check_schedule(scaled_latest)
        t2 = time.perf_counter()
        s_opt = optimize_schedule(scaled_latest, time_limit_seconds=optimizer_time_limit, seed=seed)
        t3 = time.perf_counter()
        bm, am = s_opt.before_metrics, s_opt.after_metrics
        scaling.append({
            "num_students": int(num_students), "num_sections": len(scaled_latest.sections),
            "generate_seconds": round(float(t1 - t0), 6), "check_seconds": round(float(t2 - t1), 6),
            "optimize_seconds": round(float(t3 - t2), 6), "status": s_opt.status,
            "before_hard_errors": int(bm["hard_error_count"]), "after_hard_errors": int(am["hard_error_count"]),
            "before_soft_errors": int(bm["soft_error_count"]), "after_soft_errors": int(am["soft_error_count"]),
            "before_avg_gap_hours": round(float(bm["avg_gap_hours"]), 4),
            "after_avg_gap_hours": round(float(am["avg_gap_hours"]), 4),
            "before_room_utilization": round(float(bm["room_utilization"]), 4),
            "after_room_utilization": round(float(am["room_utilization"]), 4),
        })

    ml_out = run_ml_pipeline(bundle.dirty_semesters, seed=seed)
    ml_summary = {
        k: {
            "model_name": ml_out[k]["model_name"], "train_semesters": list(ml_out[k]["train_semesters"]),
            "test_semester": int(ml_out[k]["test_semester"]), "metrics": dict(ml_out[k]["metrics"]),
        }
        for k in ("demand_model", "risk_model")
    }
    report: dict[str, Any] = {
        "seed": int(seed), "num_semesters": int(num_semesters), "optimizer_time_limit": float(optimizer_time_limit),
        "error_recall": error_recall, "before_after": before_after, "scaling": scaling, "ml_summary": ml_summary,
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark()
    b, a = report["before_after"]["before"], report["before_after"]["after"]
    print(
        f"Benchmark complete -> data/eval_report.json | hard_recall={report['error_recall']['hard_recall']:.4f} | "
        f"after_hard={a['hard_error_count']} | soft={b['soft_error_count']}->{a['soft_error_count']}"
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import math
from pathlib import Path

from src.benchmark import run_benchmark


def test_run_benchmark_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "eval_report.json"
    report = run_benchmark(
        student_counts=(100, 300),
        optimizer_time_limit=6.0,
        output_path=out_file,
    )

    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == report

    for section in ("error_recall", "before_after", "scaling", "ml_summary"):
        assert section in report

    assert report["error_recall"]["hard_recall"] == 1.0

    before = report["before_after"]["before"]
    after = report["before_after"]["after"]
    assert after["hard_error_count"] == 0
    assert after["soft_error_count"] < before["soft_error_count"]

    scaling = report["scaling"]
    assert [row["num_students"] for row in scaling] == [100, 300]
    for row in scaling:
        assert row["after_hard_errors"] == 0
        assert row["generate_seconds"] > 0
        assert row["check_seconds"] > 0
        assert row["optimize_seconds"] > 0

    demand_metrics = report["ml_summary"]["demand_model"]["metrics"]
    risk_metrics = report["ml_summary"]["risk_model"]["metrics"]
    assert math.isfinite(demand_metrics["mae"])
    assert math.isfinite(demand_metrics["rmse"])
    assert risk_metrics["roc_auc"] is not None
    assert math.isfinite(risk_metrics["roc_auc"])

from __future__ import annotations

import importlib

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.generator import load_dataset
from src.models import DAYS, HOURS
from src.optimizer import optimize_schedule


@pytest.fixture(scope="module")
def saved_bundle():
    return load_dataset("data")


def test_dashboard_imports_cleanly() -> None:
    mod = importlib.import_module("src.dashboard")
    assert hasattr(mod, "main")
    assert hasattr(mod, "build_errors_dataframe")
    assert hasattr(mod, "build_utilization_and_peak_figures")
    assert hasattr(mod, "build_ml_risk_dataframes")
    assert hasattr(mod, "build_before_after_view")


def test_build_errors_dataframe(saved_bundle) -> None:
    from src.dashboard import build_errors_dataframe

    latest_dirty = saved_bundle.dirty_semesters[-1]
    df = build_errors_dataframe(latest_dirty)

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert list(df.columns) == [
        "severity",
        "category",
        "entity_id",
        "section_ids",
        "details",
    ]
    assert set(df["severity"].unique()) == {"hard", "soft"}


def test_build_utilization_and_peak_figures(saved_bundle) -> None:
    from src.dashboard import build_utilization_and_peak_figures

    latest_dirty = saved_bundle.dirty_semesters[-1]
    util_fig, peak_fig = build_utilization_and_peak_figures(latest_dirty)

    assert isinstance(util_fig, go.Figure)
    assert isinstance(peak_fig, go.Figure)
    assert len(util_fig.data) > 0
    assert len(peak_fig.data) == 1

    heatmap = peak_fig.data[0]
    assert len(heatmap.y) == len(DAYS)
    assert len(heatmap.x) == len(HOURS)
    assert sum(sum(row) for row in heatmap.z) > 0


def test_build_ml_risk_dataframes(saved_bundle) -> None:
    from src.dashboard import build_ml_risk_dataframes

    demand_df, risk_df, meta = build_ml_risk_dataframes(
        saved_bundle.dirty_semesters, seed=42
    )

    assert isinstance(demand_df, pd.DataFrame)
    assert isinstance(risk_df, pd.DataFrame)
    assert not demand_df.empty
    assert not risk_df.empty

    expected_demand_cols = {
        "course_id",
        "course_name",
        "predicted_enrollment",
        "capacity",
        "predicted_utilization",
        "high_demand_risk",
    }
    assert expected_demand_cols.issubset(set(demand_df.columns))

    expected_risk_cols = {
        "student_id",
        "is_irregular",
        "risk_score",
        "predicted_risk",
        "total_units",
        "hard_error_count",
        "soft_error_count",
    }
    assert expected_risk_cols.issubset(set(risk_df.columns))

    irregular_df = risk_df[risk_df["is_irregular"]]
    assert not irregular_df.empty
    assert len(irregular_df) < len(risk_df)

    assert "demand_metrics" in meta
    assert "risk_metrics" in meta


def test_build_before_after_view(saved_bundle) -> None:
    from src.dashboard import build_before_after_view

    latest_dirty = saved_bundle.dirty_semesters[-1]
    opt_result = optimize_schedule(latest_dirty, time_limit_seconds=10.0, seed=42)
    summary_df, changes_df = build_before_after_view(latest_dirty, opt_result)

    assert isinstance(summary_df, pd.DataFrame)
    assert isinstance(changes_df, pd.DataFrame)
    assert not summary_df.empty
    assert not changes_df.empty

    expected_metrics = {
        "hard_error_count",
        "soft_error_count",
        "avg_gap_hours",
        "overloaded_student_days",
        "far_back_to_back_count",
        "room_utilization",
    }
    assert set(summary_df["metric"]) == expected_metrics

    hard_row = summary_df.loc[summary_df["metric"] == "hard_error_count"].iloc[0]
    assert hard_row["before"] > 0
    assert hard_row["after"] == 0

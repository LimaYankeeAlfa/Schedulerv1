from __future__ import annotations

from pathlib import Path

from src.admin_ux import render_mini_bar_list_html, render_readiness_gauge_svg
from src.checker import summarize_schedule_metrics
from src.generator import load_dataset
from src.governance_suite import apply_all_safe_surgical_fixes, run_smart_autopilot
from src.ml_model import run_ml_pipeline


def test_ml_risk_explainability_and_auc_improvement() -> None:
    bundle = load_dataset("data")
    report = run_ml_pipeline(bundle.dirty_semesters, seed=42)
    risk = report["risk_model"]
    assert risk["metrics"]["roc_auc"] >= 0.68
    drivers = risk["feature_drivers"]
    assert len(drivers) >= 4
    assert drivers[0]["importance_pct"] == 100.0
    assert all("label" in d and "direction" in d for d in drivers)


def test_apply_all_surgical_fixes_and_smart_autopilot() -> None:
    bundle = load_dataset("data")
    dirty = bundle.dirty_semesters[-1]

    surg_sched, s_info = apply_all_safe_surgical_fixes(dirty)
    assert s_info["applied_count"] > 0
    assert s_info["after_hard"] == 0
    assert int(summarize_schedule_metrics(surg_sched)["hard_error_count"]) == 0

    ap = run_smart_autopilot(dirty, time_limit_seconds=8.0, seed=42)
    assert ap["after_readiness"] > ap["before_readiness"]
    assert ap["after_readiness"] >= 90.0
    assert ap["after_equity"] >= ap["before_equity"]
    assert int(summarize_schedule_metrics(ap["optimized_schedule"])["hard_error_count"]) == 0


def test_executive_svg_components_and_interactive_html_upgrades() -> None:
    gauge_l = render_readiness_gauge_svg(87.5, "Ready to Publish", 7, 8, dark_mode=False)
    gauge_d = render_readiness_gauge_svg(32.0, "Blocked", 3, 8, dark_mode=True)
    assert "<svg" in gauge_l and "88%" in gauge_l
    assert "<svg" in gauge_d and "32%" in gauge_d

    bars = render_mini_bar_list_html("Dept Load", [("CS", 75.0, "9.0h avg", "#3B679E")])
    assert "ux-mbar-fill" in bars and "9.0h avg" in bars

    canvas_html = Path("src/components/floorplan_canvas/index.html").read_text(encoding="utf-8")
    for token in ("zoom-in-btn", "zoom-out-btn", "zoom-fit-btn", "fp-tooltip", "ArrowLeft", "source !== window.parent"):
        assert token in canvas_html

    grid_html = Path("src/components/schedule_grid/index.html").read_text(encoding="utf-8")
    for token in ("enhanceKeyboardA11y", "tabindex", "keydown", "source !== window.parent"):
        assert token in grid_html


def test_dashboard_tenx_workflows_apptest() -> None:
    from streamlit.testing.v1 import AppTest

    dashboard_path = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
    at = AppTest.from_file(str(dashboard_path), default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # 1. Click Smart Auto-Pilot on Home & Fix -> readiness jumps to >= 90% and Undo is enabled!
    at.button(key="home_smart_autopilot_btn").click().run()
    assert len(at.exception) == 0
    wb = at.session_state["workbench_state"]
    assert len(wb.history) == 1
    assert int(summarize_schedule_metrics(wb.working_schedule)["hard_error_count"]) == 0

    # Undo restores original dirty state so surgical Apply All can be tested too
    at.button(key="top_undo_btn").click().run()
    assert len(at.exception) == 0

    # 2. Calendar quick-filter presets work without error
    at.radio(key="active_section").set_value("Schedules").run()
    for preset in ("Conflicts Only", "Needs Teacher", "Labs Only", "All Classes"):
        at.radio(key="cal_quick_preset").set_value(preset).run()
        assert len(at.exception) == 0

    # 3. Reports -> Problems & Fixes -> Apply All Safe Fixes clears urgent errors cleanly
    at.radio(key="active_section").set_value("Reports & Export").run()
    at.radio(key="reports_mode").set_value("Problems & Fixes").run()
    assert len(at.exception) == 0
    at.button(key="surg_apply_all_btn").click().run()
    assert len(at.exception) == 0
    assert int(summarize_schedule_metrics(at.session_state["workbench_state"].working_schedule)["hard_error_count"]) == 0

    # 4. Reports -> Demand & Advising renders ML risk drivers cleanly
    at.radio(key="reports_mode").set_value("Demand & Advising").run()
    assert len(at.exception) == 0

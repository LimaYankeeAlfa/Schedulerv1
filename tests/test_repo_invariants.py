from __future__ import annotations

from pathlib import Path

from scripts import check_repo_invariants as inv


def test_repo_passes_all_invariants() -> None:
    violations = inv.run_all_checks(inv.REPO_ROOT)
    assert violations == [], "Repository invariants failed:\n" + "\n".join(violations)


def test_invariant_catches_raf_deadlock_regression(tmp_path: Path) -> None:
    """Prove Class 1 check fails on the real ResizeObserver-before-render rafId deadlock."""
    comp = tmp_path / "src" / "components" / "broken_3d" / "index.html"
    comp.parent.mkdir(parents=True)
    comp.write_text(
        """<script>
        let rafId = null;
        window.addEventListener("message", function (ev) { if (ev.source !== window.parent) return; });
        function render() { if (!scene) return; rafId = null; }
        function schedule() { if (!rafId) rafId = requestAnimationFrame(render); }
        </script>""",
        encoding="utf-8",
    )
    errs = inv.check_custom_components(tmp_path)
    assert any("rafId = null" in e for e in errs), errs


def test_invariant_catches_direct_nav_widget_mutation(tmp_path: Path) -> None:
    """Prove Class 2 check fails on direct st.session_state['campus_map_mode'] writes inside handlers."""
    dash = tmp_path / "src" / "dashboard.py"
    dash.parent.mkdir(parents=True)
    dash.write_text(
        """import streamlit as st
def _render_view():
    st.session_state["campus_map_mode"] = "View Live Schedule"
""",
        encoding="utf-8",
    )
    errs = inv.check_dashboard_invariants(tmp_path)
    assert any("_request_nav" in e for e in errs), errs


def test_invariant_catches_unkeyed_chart_in_loop(tmp_path: Path) -> None:
    """Prove Class 3 check fails on _chart(...) inside a loop without key=."""
    dash = tmp_path / "src" / "dashboard.py"
    dash.parent.mkdir(parents=True)
    dash.write_text(
        """def _render_view(figs):
    for fig in figs:
        _chart(fig)
""",
        encoding="utf-8",
    )
    errs = inv.check_dashboard_invariants(tmp_path)
    assert any("StreamlitDuplicateElementId" in e for e in errs), errs


def test_invariant_catches_legacy_hex_colors(tmp_path: Path) -> None:
    """Prove Class 4 check fails when banned legacy red/navy hex leaks back into dashboard.py."""
    dash = tmp_path / "src" / "dashboard.py"
    dash.parent.mkdir(parents=True)
    dash.write_text(
        """BAD = ("In Class", 3, "#DC2626")\n""",
        encoding="utf-8",
    )
    errs = inv.check_dashboard_invariants(tmp_path)
    assert any("SEMANTIC_COLORS" in e for e in errs), errs

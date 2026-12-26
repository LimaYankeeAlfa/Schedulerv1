"""Repository-wide architectural invariant checker (run locally and in CI).

Prevents recurring agent mistakes by enforcing:
1. Custom Streamlit HTML/JS components: offline-only, parent-origin guard, and
   no requestAnimationFrame deadlock (early return before clearing rafId).
2. Single-owner Streamlit nav state: no direct mutation of widget-owned nav keys
   outside _apply_pending_nav / QR pre-widget setup (prevents StreamlitWidgetAlreadyInstantiatedError).
3. No unkeyed chart calls inside loops in dashboard.py (prevents StreamlitDuplicateElementId).
4. Single source of truth for semantic colors: no banned legacy hex literals in dashboard.py.
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent

NAV_WIDGET_KEYS: frozenset[str] = frozenset({
    "active_section",
    "schedules_mode",
    "campus_map_mode",
    "reports_mode",
})
ALLOWED_NAV_MUTATORS: frozenset[str] = frozenset({
    "_apply_pending_nav",
    "main",  # QR ?room= pre-widget bootstrap before nav widgets render
})
BANNED_LEGACY_HEX: tuple[str, ...] = (
    "#DC2626",
    "#3B679E",
    "#16A34A",
    "#D97706",
    "#1B365D",
    "#C8102E",
)


def check_custom_components(root: Path = REPO_ROOT) -> list[str]:
    """Verify offline hygiene, parent-source guard, and rAF lifecycle safety."""
    errors: list[str] = []
    comp_root = root / "src" / "components"
    if not comp_root.exists():
        return errors

    for html_file in sorted(comp_root.glob("*/index.html")):
        rel = html_file.relative_to(root).as_posix()
        text = html_file.read_text(encoding="utf-8")

        if "https://" in text or "<script src=" in text or "<link " in text:
            errors.append(
                f"{rel}: Custom components must be 100% offline (found external URL, <script src=>, or <link>)."
            )
        if "source !== window.parent" not in text:
            errors.append(
                f"{rel}: Missing `ev.source !== window.parent` guard on window message listener."
            )

        # Class 1 guard: if a component uses rafId = requestAnimationFrame(render),
        # render() must clear `rafId = null` BEFORE any early `return` so ResizeObserver
        # firing before streamlit:render can never permanently freeze the canvas.
        if "rafId" in text and "requestAnimationFrame" in text:
            m = re.search(r"function\s+render\s*\([^)]*\)\s*\{([\s\S]{0,350})", text)
            if not m:
                errors.append(
                    f"{rel}: Uses `rafId` with requestAnimationFrame without a `function render(...)` entry point."
                )
            else:
                head = m.group(1)
                clear_pos = head.find("rafId = null")
                ret_pos = head.find("return")
                if clear_pos == -1 or (ret_pos != -1 and ret_pos < clear_pos):
                    errors.append(
                        f"{rel}: `function render(...)` returns before resetting `rafId = null`. "
                        "Reset `rafId = null;` as the first line of `render()` to prevent ResizeObserver-before-render deadlocks."
                    )
    return errors


def check_dashboard_invariants(root: Path = REPO_ROOT) -> list[str]:
    """AST-check src/dashboard.py for nav-key mutations, unkeyed loop charts, and legacy hex colors."""
    errors: list[str] = []
    dash_path = root / "src" / "dashboard.py"
    if not dash_path.exists():
        return errors

    source = dash_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(dash_path))

    # Class 4: No banned legacy hex literals in dashboard.py
    for lineno, line in enumerate(source.splitlines(), start=1):
        for hx in BANNED_LEGACY_HEX:
            if hx.lower() in line.lower():
                errors.append(
                    f"src/dashboard.py:{lineno}: Legacy color literal {hx} found. "
                    "Use `ux.SEMANTIC_COLORS` from src/admin_ux.py instead."
                )

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []
            self.loop_depth: int = 0

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_For(self, node: ast.For) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_While(self, node: ast.While) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_Assign(self, node: ast.Assign) -> None:
            cur_fn = self.fn_stack[-1] if self.fn_stack else "<module>"
            if cur_fn not in ALLOWED_NAV_MUTATORS:
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Subscript)
                        and isinstance(tgt.value, ast.Attribute)
                        and tgt.value.attr == "session_state"
                        and isinstance(tgt.slice, ast.Constant)
                        and isinstance(tgt.slice.value, str)
                        and tgt.slice.value in NAV_WIDGET_KEYS
                    ):
                        key = tgt.slice.value
                        errors.append(
                            f"src/dashboard.py:{node.lineno}: Direct write to st.session_state[{key!r}] "
                            f"inside `{cur_fn}()` risks StreamlitWidgetAlreadyInstantiatedError. "
                            "Use `_request_nav(section, submode)` + `st.rerun()` instead."
                        )
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            if self.loop_depth > 0:
                fn_name = None
                if isinstance(node.func, ast.Name) and node.func.id == "_chart":
                    fn_name = "_chart"
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "plotly_chart":
                    fn_name = "st.plotly_chart"
                if fn_name is not None:
                    has_key = any(kw.arg == "key" for kw in node.keywords)
                    if not has_key:
                        errors.append(
                            f"src/dashboard.py:{node.lineno}: `{fn_name}(...)` called inside a loop without `key=`, "
                            "which causes StreamlitDuplicateElementId when charts match. Pass a unique `key=` argument."
                        )
            self.generic_visit(node)

    _Visitor().visit(tree)
    return errors


def run_all_checks(root: Path = REPO_ROOT) -> list[str]:
    return [
        *check_custom_components(root),
        *check_dashboard_invariants(root),
    ]


def main() -> int:
    violations = run_all_checks(REPO_ROOT)
    if violations:
        print("Repository invariant check FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("Repository invariant check PASSED (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

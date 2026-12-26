# pstack-style Project Harness

## Two Modes
- **Help / Routing:** If asked "which approach fits?" or `/help`, do NOT edit code. Recommend a workflow and hand back a concise goal + pass/fail check prompt.
- **Task Execution:** For a goal + pass/fail check:
  1. Match the task to a playbook: Feature, Bug fix, Refactoring, Multi-phase plan, or Prototype.
  2. List the playbook steps as a checklist before editing.
  3. Keep diffs minimal; do not add unrequested dependencies.
  4. Verify by running `scripts\verify.bat` before marking a task done.

## Session State
Track active task, last verification result, and next step in `agent\STATE.md` and `agent\TASKS.md`.

## Enforced Repo Invariants
| Rule | Enforced By |
|---|---|
| Custom HTML/JS components (`src/components/*/index.html`) must stay 100% offline, check `ev.source !== window.parent`, and clear `rafId = null` before any early `return` in `render()` so `ResizeObserver` before `streamlit:render` can never freeze the canvas | `scripts/check_repo_invariants.py` (run in `scripts\verify.bat`, `scripts/verify.sh`, CI) + Node.js runtime test `tests/test_campus_3d.py::test_campus_3d_js_runtime_survives_resize_before_render` |
| Never mutate widget-owned navigation keys (`active_section`, `schedules_mode`, `campus_map_mode`, `reports_mode`) directly after widgets render; route jumps through `_request_nav(section, submode)` + `st.rerun()` | AST check in `scripts/check_repo_invariants.py` + `tests/test_repo_invariants.py` |
| Never call `_chart(...)` / `st.plotly_chart(...)` inside loops without a unique `key=` argument | AST check in `scripts/check_repo_invariants.py` + `tests/test_repo_invariants.py` |
| Use `ux.SEMANTIC_COLORS` from `src/admin_ux.py` instead of legacy hardcoded hex literals in `src/dashboard.py` | Lint check in `scripts/check_repo_invariants.py` + `tests/test_repo_invariants.py` |

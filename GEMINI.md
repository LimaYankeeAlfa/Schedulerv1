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

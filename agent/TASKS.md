# Tasks

- [x] **T-001:** Project scaffold & Python environment
  - *Deliverables:* `requirements.txt`, `src/__init__.py`, `tests/test_smoke.py`, and wired `scripts/verify.bat`.
  - *Done when:* `scripts\verify.bat` installs/checks deps and exits with code 0.

- [x] **T-002:** Synthetic Data Generator (`src/generator.py`)
  - *Deliverables:* Generates 6–8 semesters (courses with prereqs & lab flags, rooms with capacity & building coordinates, instructors, sections, regular block students + smaller irregular group). Creates a clean copy, injects known hard & soft errors into a dirty copy, and saves them to `data/ground_truth_errors.json`.
  - *Done when:* Deterministic seed produces reproducible files, and `pytest tests/test_generator.py` confirms all error categories exist and match the saved manifest.

- [x] **T-003:** Constraint Checker (`src/checker.py`)
  - *Deliverables:* Detects:
    - Hard: student/instructor/room time overlaps, room under-capacity, lab class in non-lab room, missing prerequisite.
    - Soft: long empty gaps, far-apart rooms with no break time, excessive units in one day.
  - *Done when:* `pytest tests/test_checker.py` verifies 100% recall on the injected hard errors and reports precision/recall on all error types against `data/ground_truth_errors.json`.

- [x] **T-004:** Schedule Optimizer (`src/optimizer.py`)
  - *Deliverables:* Google OR-Tools CP-SAT model moving sections to valid rooms/time slots.
  - *Done when:* `pytest tests/test_optimizer.py` confirms hard errors drop to `0` and soft error score (avg gap / overloaded days) strictly decreases compared to the dirty schedule.

- [x] **T-005:** ML Risk & Demand Model (`src/ml_model.py`)
  - *Deliverables:* Trains on past synthetic semesters to (1) predict next-semester over-enrolled courses and (2) score student schedules for drop/delay risk. Logs standard metrics (MAE/RMSE or Precision/Recall/F1/ROC-AUC).
  - *Done when:* `pytest tests/test_ml_model.py` passes with no train/test temporal leakage (trained on earlier semesters, evaluated on the latest semester) and outputs saved metrics.

- [x] **T-006:** Evaluation & Scaling Benchmark (`src/benchmark.py`)
  - *Deliverables:* Runs error recall check, runtime vs. student count scaling (e.g., 100 / 300 / 600 / 1000 students), before/after avg gap time and room utilization, and ML evaluation summary.
  - *Done when:* Saves a clean report to `data/eval_report.json` and runs without error.

- [x] **T-007:** Web Dashboard (`src/dashboard.py`)
  - *Deliverables:* Streamlit dashboard showing (1) hard & soft errors table, (2) room utilization & peak class hour charts, (3) high-demand course & irregular student risk scores, (4) before/after optimized schedule view.
  - *Done when:* Dashboard imports cleanly and passes a headless smoke check (`streamlit run src/dashboard.py --server.headless true`).

- [x] **T-008:** Manual Schedule Editor & Disruption Engine (`src/editor.py`, `src/models.py`, `src/checker.py`)
  - *Deliverables:* Backward-compatible active/inactive status fields (`Instructor.is_active`, `Student.is_dropped`, `Section.is_pinned`) and pure manual editing operations: create/edit/delete sections, assign teacher/room/day/time, enroll/drop regular or irregular students, add irregular students, drop a student across all sections, and lay off or reinstate an instructor. Extend `src/checker.py` to detect hard errors for `inactive_instructor` (laid-off or missing instructor) and `dropped_student_enrolled`.
  - *Done when:* `pytest tests/test_editor.py` and `scripts\verify.bat` pass with 0 regressions, confirming every manual edit and disruption updates the working schedule cleanly and triggers the matching hard/soft error checks.

- [x] **T-009:** Disruption-Aware Automated Cleaner (`src/optimizer.py`)
  - *Deliverables:* Extend the OR-Tools CP-SAT optimizer to automatically clean schedules after manual edits and disruptions: remove `dropped_student_enrolled` and `missing_prerequisite` enrollments, reassign sections from laid-off/inactive instructors to available active instructors without overlaps (reporting unstaffable sections if none exist), and respect `Section.is_pinned` locks while resolving remaining hard and soft errors.
  - *Done when:* `pytest tests/test_optimizer.py` confirms hard errors drop to `0` after teacher layoffs + student drops + manual conflicts, pinned sections stay fixed, and `scripts\verify.bat` exits with code 0.

- [x] **T-010:** Interactive Scheduler Workbench UI (`src/dashboard.py`)
  - *Deliverables:* Upgrade the Streamlit dashboard into a stateful interactive workbench with a working schedule in `st.session_state`, a **Manual Builder** tab (create/edit/pin/delete sections, enroll/drop students and irregular students, lay off/reinstate/add instructors), live hard & soft error badges after each edit, one-click **Auto-Clean Schedule** running the disruption-aware optimizer on the edited schedule, and **Undo / Reset / Save JSON** controls.
  - *Done when:* `pytest tests/test_dashboard.py` passes, `scripts\verify.bat` exits with code 0, and headless smoke check (`streamlit run src/dashboard.py --server.headless true`) returns HTTP 200.

- [x] **T-011:** Interactive 2D Floor Plan View (`src/floorplan.py`, `src/models.py`, `src/generator.py`, `src/dashboard.py`)
  - *Deliverables:* Backward-compatible `Room.floor: int = 1` field in `src/models.py` (populated across floors in `src/generator.py`), plus `src/floorplan.py` and a **2D Floor Plan** tab in `src/dashboard.py` supporting: (1) building, floor, day, and time filters, (2) interactive 2D Plotly floor map showing every room at its `(x, y)` location with status colors and symbols (available, occupied, conflict, unstaffed/no instructor, lab vs lecture), (3) classroom inspector showing daily schedule, capacity, enrollment, and assigned instructor, (4) highlighting room conflicts (`room_time_overlap`, `room_under_capacity`, `lab_in_non_lab_room`) and classes without active instructors (`inactive_instructor`), (5) available-room finder filtering by capacity, lab flag, day, time, building, and floor, (6) automatic live updates after manual edits or Auto-Clean optimization, and (7) before vs. after optimization room-assignment comparison.
  - *Done when:* `pytest tests/test_floorplan.py` verifies exact room coordinates/floors, status classification, conflict/unstaffed detection, room finder filtering, live updates after edits/optimization, and before/after comparison; `scripts\verify.bat` exits with code 0 and headless Streamlit smoke check returns HTTP 200.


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
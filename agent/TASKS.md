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

- [x] **T-012:** Independent Floor Plan Editor (`src/floorplan_editor.py`, `src/components/floorplan_canvas/`, `src/dashboard.py`)
  - *Deliverables:* Separate custom floor plan models and pure editing engine stored in `data/custom_floorplan.json` (never modifying generated dataset or existing schedules): building/floor CRUD, room add/move/resize/rotate/delete with grid alignment, hybrid vanilla HTML/SVG drag-and-drop custom Streamlit component, fixtures (`corridor`, `entrance`, `stairs`, `elevator`), room properties (name, dimensions, capacity, room type), read-only `linked_room_id` linking to generated rooms, visual-only additional rooms with explicit opt-in promotion to working schedule, Undo/Redo/Reset/Save/Load/Preview, and `tests/test_floorplan_editor.py`.
  - *Done when:* Floor plans can be created/edited independently without mutating generated data or schedules, deleting a visual room leaves schedule/DB room intact, unlinked rooms stay visual until explicitly promoted, saved JSON preserves all properties, and `pytest tests/test_floorplan_editor.py` plus `scripts\verify.bat` pass.

- [x] **T-013:** Interactive Schedule Calendar (`src/calendar_view.py`, `src/dashboard.py`)
  - *Deliverables:* Calendar tab in `src/dashboard.py` powered by the live working schedule with daily, weekly, and monthly views; persistent filters (instructor, student, section, course, room, building) preserved across date/view navigation; color and symbol coding for scheduled, conflict, cancelled/suspended, examination, and unstaffed classes; class inspector; current date/time highlight; Previous/Next/Today navigation; holidays, examinations, and suspended class events; daily/weekly scheduled vs. available summaries; Locate on 2D Floor Plan cross-tab link; inline manual edits via `src/editor.py`; and `tests/test_calendar_view.py`.
  - *Done when:* Daily/weekly/monthly views render accurate occurrences and conflicts, active filters persist across date/view changes, manual edits and Auto-Clean sync immediately across all views, floor plan locate link targets the exact room/slot, original generated dataset is untouched, and `pytest tests/test_calendar_view.py` plus `scripts\verify.bat` pass.

- [x] **T-014:** Plain-English Senior-Friendly Admin UX Overhaul (`src/admin_ux.py`, `src/dashboard.py`, `src/components/floorplan_canvas/index.html`)
  - *Deliverables:* Accessible, non-technical school-admin UI overhaul: plain-English error/metric/hour/dropdown labels (`src/admin_ux.py`), Traffic-Light Schedule Health Banner, 3-Step Quick Guide, top-level primary actions (**Fix All Problems Automatically**, **Undo Last Change**, **Save My Work**, **Download Backup Copy**), simplified sidebar tucking technical IT controls (`seed`, cohort size, solver timeout, reset) into a collapsed **Advanced / IT Settings** expander, two-step confirmation checkboxes on destructive actions (delete section, drop student, lay off teacher, delete building/floor, reset), plain-English guidance cards on every tab, larger readable fonts/buttons/canvas handles, and automated tests in `tests/test_admin_ux.py` and `tests/test_dashboard.py`.
  - *Done when:* `pytest tests/test_admin_ux.py tests/test_dashboard.py` and `scripts\verify.bat` pass with 0 regressions, `AppTest` exercises the simplified admin flows with 0 exceptions, and headless Streamlit returns HTTP 200.

- [x] **T-015:** CSV Import & Printable / `.ics` Calendar Exports (`src/io_export.py`, `src/dashboard.py`)
  - *Deliverables:* Zero-dependency CSV schedule/roster export and validated CSV import into the working schedule (preserving original `data/*.json`), clean print-ready HTML timetable sheets (per-teacher, per-room, per-student, or full campus with `@media print` styling), RFC 5545 `.ics` calendar export for Google Calendar / Outlook / Apple Calendar, plain-English UI controls in `src/dashboard.py`, and automated tests in `tests/test_io_export.py`.
  - *Done when:* `pytest tests/test_io_export.py` confirms CSV export/import round-trips and validation errors, printable HTML contains clean formatted schedules, `.ics` output follows RFC 5545 `VCALENDAR`/`VEVENT` structure, original generated files stay unchanged, and `scripts\verify.bat` passes.

- [x] **T-016:** One-Click Substitute Teacher & Room-Swap Finder (`src/replacements.py`, `src/dashboard.py`)
  - *Deliverables:* Ranked replacement recommendation engine (`find_substitute_teachers`, `apply_substitute_teacher`, `find_replacement_rooms`, `apply_replacement_room`) scoring active conflict-free teachers by department match and teaching load and scoring valid conflict-free rooms by walking distance, seat fit, and same-building preference with plain-English explanations; wired into 1-click wizards in `src/dashboard.py` (**Manual Builder** and **Calendar** inspector), plus automated tests in `tests/test_replacements.py`.
  - *Done when:* `pytest tests/test_replacements.py` confirms recommended teachers/rooms are strictly conflict-free and valid, applying a recommendation clears `inactive_instructor` or room conflicts without reshuffling other sections, and `scripts\verify.bat` passes.

- [x] **T-017:** Actionable Section Split, Merge & Waitlist (`src/section_ops.py`, `src/dashboard.py`)
  - *Deliverables:* Pure schedule operations for splitting overcrowded sections (`split_section` with balanced roster splitting and automatic valid room/teacher/slot assignment), merging under-enrolled sections of the same course (`merge_sections` with capacity check/room upgrade), and a priority student waitlist (`WaitlistEntry`, `add_to_waitlist`, `remove_from_waitlist`, `process_waitlist_for_open_seats` prioritizing irregular students while respecting prereqs and time overlaps); wired into plain-English controls in `src/dashboard.py` (**Manual Builder** and **Demand & Risk Scores**), plus automated tests in `tests/test_section_ops.py`.
  - *Done when:* `pytest tests/test_section_ops.py` verifies clean splits, merges, and waitlist auto-enrollment on open seats without introducing hard conflicts or mutating `data/*.json`, and `scripts\verify.bat` passes.

- [x] **T-018:** Smart Irregular Student Resolver (`src/irregular_resolver.py`, `src/optimizer.py`, `src/dashboard.py`)
  - *Deliverables:* Pure irregular-student resolution engine (`src/irregular_resolver.py`): (1) `reassign_irregular_sections` switches irregular students to conflict-free, lower-gap/lower-walk sections of the same course with spare capacity instead of forcing whole 30-student regular blocks to move, (2) `suggest_replacement_courses` and `apply_replacement_course` recommend and enroll eligible conflict-free replacement classes when a student lacks a prerequisite, and (3) CP-SAT optimizer integration (`src/optimizer.py`) running the section-switching pre-pass, boosting irregular student comfort weighting (`3x`), and recording `switched_irregular_sections` and `replacement_suggestions` on `OptimizationResult`; wired into plain-English controls in `src/dashboard.py` (**Manual Builder -> Students** and **Before / After Optimizer**), plus tests in `tests/test_irregular_resolver.py`, `tests/test_optimizer.py`, and `tests/test_dashboard.py`.
  - *Done when:* `pytest tests/test_irregular_resolver.py tests/test_optimizer.py tests/test_dashboard.py` and `scripts\verify.bat` pass with 0 regressions, irregular overlaps/comfort issues resolve via section switching without disturbing regular blocks where alternatives exist, replacement suggestions satisfy all prerequisites and time constraints, and `data/*.json` stays untouched.

- [x] **T-019:** 50% Codebase Compaction & UI/UX Polish (`src/`)
  - *Deliverables:* Behavior-preserving refactoring cutting `src/` from `16,742` measured lines to `<= 8,371` lines (`>= 50%` reduction) by removing redundant boilerplate, consolidating shared helpers, and refactoring the monolithic `src/dashboard.py` (`4,482` -> `<= 1,600` lines), while improving UI/UX polish (crisp visual hierarchy, progressive-disclosure forms, unified dark/light-safe `theme=None` Plotly charts, and polished SVG canvas drag feedback) with zero lost functionality and zero new dependencies.
  - *Done when:* Exact non-cache `src/` line count is `<= 8,371`, all 136+ tests pass via `scripts\verify.bat` with exit code 0, `data/*.json` files remain untouched, and headless Streamlit returns HTTP 200.

- [x] **T-020:** 4-Section Navy / White / Red UI & UX Redesign (`.streamlit/config.toml`, `src/admin_ux.py`, `src/components/floorplan_canvas/index.html`, `src/dashboard.py`)
  - *Deliverables:* Consolidate the 8 horizontal tabs into 4 task-focused sections (`Home & Fix`, `Schedules`, `Campus Map`, `Reports & Export`) backed by a session-state navigation bar; move full Health Banner, 3-Step Quick Guide, Before/After summary, and Replacement Suggestions into `Home & Fix` with 1-click Guided Action jump buttons, keeping only a slim 1-line global status + Fix/Undo/Save bar above the other sections; unify `Schedules` (`Calendar View | Manage Classes | Manage Students | Manage Teachers`) with 1-click **Locate on Campus Map** jump; unify `Campus Map` with one shared Building/Floor/Day/Time header and `View Live Schedule | Edit Floor Layout` toggle; apply cohesive Navy (`#1B365D`), Crisp White (`#FFFFFF`), and Crimson Red (`#B91C1C`) institutional theming across `.streamlit/config.toml`, `src/admin_ux.py`, Plotly charts, and the SVG canvas; update `tests/test_dashboard.py` to match the 4-section layout.
  - *Done when:* `scripts\verify.bat` exits with code 0, `AppTest` verifies all 4 sections and 1-click navigation jumps with 0 exceptions, `data/*.json` stays untouched, `src/` stays `<= 8,371` lines, and headless Streamlit returns HTTP 200.

- [x] **T-021:** Navy-Primary Palette, Light-Navy Highlights & Dual Midnight Navy Dark Mode (`.streamlit/config.toml`, `src/admin_ux.py`, `src/floorplan_editor.py`, `src/components/floorplan_canvas/index.html`, `src/dashboard.py`)
  - *Deliverables:* Replace Red with Navy (`#1B365D` / `#2B5082`) for primary buttons and controls while reserving Red (`#B91C1C` / `#EF4444`) strictly for urgent conflicts and errors; use lighter Navy shades (`#EBF1F8`, `#D6E4F2`, `#3B679E`) for highlights, hover states, and guide cards; add a 1-click **Dark Mode (Midnight Navy)** toggle at the top of the left sidebar (`#0B1526` canvas, `#13233D` cards, `#1D3557` elevated surfaces, `#60A5FA`/`#93C5FD` light-navy highlights, `#F8FAFC` text) that dynamically themes all Streamlit surfaces, all Plotly charts (`plotly_theme_layout`), and the SVG drag-and-drop floor plan canvas (`dark_mode` arg).
  - *Done when:* `scripts\verify.bat` exits with code 0, `AppTest` verifies toggling `ui_dark_mode` on and off with 0 exceptions, `src/` stays `<= 8,371` lines, and headless Streamlit returns HTTP 200.

- [x] **T-022:** Light Mode Surface Tint Options (`src/admin_ux.py`, `src/dashboard.py`)
  - *Deliverables:* Keep Default Light Navy (`Pure White`) and `Midnight Navy` Dark Mode untouched, and add a conditional **Light Surface Tint** selector (`Pure White` [Default], `Warm Paper` `#FAF7F2` / `#F3EDE2`, `Soft Ice-Navy` `#F2F6FB` / `#E6EEF8`) directly below the sidebar Dark Mode toggle; tint page, sidebar, and Plotly chart backgrounds while keeping elevated cards and the 2D SVG floor plan sheet crisp `#FFFFFF`.
  - *Done when:* `pytest tests/test_admin_ux.py tests/test_dashboard.py` and `scripts\verify.bat` exit with code 0, and `src/` stays `<= 8,371` lines.

- [x] **T-023:** Teacher Availability & Role-Based Access (`src/teacher_availability.py`, `src/dashboard.py`, `tests/test_teacher_availability.py`)
  - *Deliverables:* Sidebar `View As Role` (`Administrator | Teacher | Student`) with teacher profile selector and app-wide role filtering; live teacher availability engine backed by isolated `data/teacher_ops.json` with deterministic seeded office hours and strict status precedence (`Manual Override / On Leave > Active Class [Red] > Private Meeting [Amber] > Office Hours [Green] > Off Campus [Gray]`); student privacy hiding course codes and private meeting info; search filters (department, subject, status, date, 5-min time slider); clickable pastel weekly schedule with Green office-hour slot meeting requests (`Pending -> Approve / Decline` automatically booking Amber private meetings); classroom link jumping to Campus Map; and manual teacher status overrides.
  - *Done when:* `pytest tests/test_teacher_availability.py tests/test_dashboard.py` and `scripts\verify.bat` exit with code 0 with zero mutations to `data/*.json`.

- [x] **T-024:** Interactive Campus Map, Classroom Schedules & Door QR Codes (`src/campus_map.py`, `src/qr_code.py`, `src/components/floorplan_canvas/index.html`, `src/dashboard.py`, `tests/test_campus_map.py`)
  - *Deliverables:* Clickable read-only SVG floor plans per building and floor in `Campus Map -> View Live Schedule` with day bar, 5-minute time slider (`8:00 AM`–`6:00 PM`), and 4-color live statuses (`Green` Empty + next class start, `Red` Class in session + course/teacher/end, `Amber` Active class ends in < 15 min, `Gray` Locked/Maintenance/Restricted); isolated `data/campus_ops.json` storing room equipment, locks, daily overrides, and classroom requests while honoring `calendar_events.json`; empty classroom filter by capacity, equipment, and time; Classroom Schedule Panel with pastel Day & Week tabs, capacity/equipment badges, pure-Python scannable SVG door QR code (`?room=<id>` via `st.query_params`) + printable door sign HTML download, and `Pending -> Admin Approve` classroom request workflow; collapsible Admin diagnostics preserving conflict alerts and Before/After comparisons.
  - *Done when:* `pytest tests/test_campus_map.py tests/test_dashboard.py` and `scripts\verify.bat` exit with code 0, `?room=` deep-link resolves cleanly, and headless Streamlit runs without errors.










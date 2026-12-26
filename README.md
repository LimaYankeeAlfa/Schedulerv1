# School Schedule Manager

An institutional academic scheduling workbench built with **Streamlit**, **Google OR-Tools (CP-SAT)**, **scikit-learn**, and **Plotly**.

## Core Capabilities (Tasks T-001 through T-026)

- **Automated Conflict Detection & Repair (`T-002`–`T-004`, `T-009`):** Detects 11 hard/soft/disruption constraint categories and resolves room, teacher, student, capacity, lab, layoff, and drop conflicts via OR-Tools CP-SAT while respecting locked (`is_pinned`) classes.
- **ML Demand & Student Advising Risk (`T-005`, `T-006`):** Temporal Ridge course-demand forecasts and LogisticRegression student drop/delay risk scoring with strict train/test semester separation.
- **Interactive Workbench & Irregular Student Resolver (`T-008`, `T-010`, `T-015`–`T-018`):** Full manual CRUD, Undo/Redo, 1-click substitute teacher & replacement room finders, section split/merge, priority waitlists, smart irregular-student section switching, CSV import/export, printable HTML sheets, and RFC 5545 `.ics` exports.
- **Interactive Schedule Calendar & Campus Floor Plans (`T-011`–`T-013`, `T-023`–`T-024`):** Daily/Weekly/Monthly pastel calendar with modal popups; role-based views (`Administrator`, `Teacher`, `Student`); live Teacher Availability with office-hour meeting requests; clickable SVG Campus Map with 5-minute time slider, equipment filters, printable door QR codes (`/?room=<id>`), and an independent drag-and-drop Floor Plan Editor.
- **Operations & Governance Suite (`T-025`):** Global Quick Search & Jump, Named Snapshots & Diff Comparator, Teacher Workload Equity & Rebalancer, Automated Conflict-Free Final Exam Timetable Generator (0 student/room/proctor overlaps), What-If Disruption Simulator, Student Degree Progress & Prerequisite DAG, Room Maintenance & Seat-Fill Scorecard, Batch Operations Console, Surgical 1-Click Conflict Fix Queue, and 8-Gate Publish Readiness Sign-Off & Timestamped Audit Log.
- **Dual Institutional Themes (`T-014`, `T-020`–`T-022`):** Cloud Frost Light Mode and Midnight Navy Dark Mode across all Streamlit surfaces, modals, HTML tables, Plotly charts, and SVG floor plans.
- **Production Hardening (`T-026`):** Role privacy enforcement, CSV formula-injection neutralization, XSS escaping, component `postMessage` source guards, concurrent-safe atomic JSON writes, corrupted-sidecar fallback recovery, optional `SCHEDULER_ADMIN_PASSCODE` lock, Docker/Compose/Render manifests, GitHub Actions CI, and CLI preflight healthchecks.

---

## Quick Start (Local)

### Windows
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\streamlit.exe run src/dashboard.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/dashboard.py
```

Open `http://localhost:8501` in your browser.

---

## Production Deployment

### Option 1: Docker / Docker Compose (Recommended)
```bash
cp .env.example .env
# Edit .env to set SCHEDULER_PUBLIC_URL and a strong SCHEDULER_ADMIN_PASSCODE
docker compose up -d --build
```
The container runs as a non-root user (`appuser`), mounts `./data` for persistent operational files, exposes port `8501`, and monitors `/_stcore/health`.

### Option 2: Render
Connect this repository to Render; [render.yaml](render.yaml) configures the Docker web service and `/_stcore/health` check automatically. Set `SCHEDULER_PUBLIC_URL` and `SCHEDULER_ADMIN_PASSCODE` in Render Environment Variables.

### Option 3: Streamlit Community Cloud
Deploy directly from GitHub with main file `src/dashboard.py` and Python `3.12`. Configure `SCHEDULER_PUBLIC_URL` and `SCHEDULER_ADMIN_PASSCODE` under App Secrets / Environment Variables.

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `SCHEDULER_PUBLIC_URL` | `http://localhost:8501` | Base `http(s)://` URL embedded in classroom door QR codes |
| `SCHEDULER_ADMIN_PASSCODE` | *(empty — disabled)* | When set, locks Administrator mode behind a sidebar passcode |
| `SCHEDULER_DATA_DIR` | `./data` | Seed semester JSON dataset directory (auto-bootstrapped if absent) |
| `SCHEDULER_OPS_DIR` | `./data` | Writable directory for snapshots, audit log, custom floor plans, and room/teacher ops |
| `SCHEDULER_LOG_LEVEL` | `INFO` | Application log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Verification & Health Check

```powershell
# Windows full automated test suite
.\scripts\verify.bat

# Deployment preflight check (dependencies, dataset, writable storage, solver)
.\.venv\Scripts\python.exe -m src.healthcheck

# Check a running instance's HTTP health endpoint
.\.venv\Scripts\python.exe -m src.healthcheck --http-url http://localhost:8501
```

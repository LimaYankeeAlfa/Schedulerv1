from __future__ import annotations

from collections import Counter
import html
from typing import Any

import pandas as pd

from src.checker import check_schedule
from src.models import (
    Course, DISRUPTION_HARD_ERROR_TYPES, HARD_ERROR_TYPES, Instructor,
    Room, SOFT_ERROR_TYPES, Section, SemesterSchedule, Student,
)

ALL_CATALOG_ERROR_TYPES: tuple[str, ...] = HARD_ERROR_TYPES + DISRUPTION_HARD_ERROR_TYPES + SOFT_ERROR_TYPES
URGENT_SEVERITY_LABEL: str = "Urgent (Must Fix)"
ADVISORY_SEVERITY_LABEL: str = "Advisory (Comfort)"

_ERROR_SPECS: dict[str, tuple[bool, str, str, str, str]] = {
    "room_time_overlap": (True, "Room Double-Booked", "conflict", "conflicts", "Move one of the overlapping classes to an open room or a different time slot."),
    "instructor_time_overlap": (True, "Teacher Double-Booked", "conflict", "conflicts", "Reschedule one of the overlapping classes or assign another active teacher."),
    "student_time_overlap": (True, "Student Double-Booked", "conflict", "conflicts", "Move one of the conflicting classes to another time so students can attend both."),
    "room_under_capacity": (True, "Room Too Small for Class", "class", "classes", "Move this class to a larger room that has enough seats for all enrolled students."),
    "lab_in_non_lab_room": (True, "Lab Class in Regular Room", "class", "classes", "Move this lab class into a designated laboratory room."),
    "missing_prerequisite": (True, "Student Missing Prerequisite", "student enrollment", "student enrollments", "Remove the student from this class until they complete the required prerequisite course."),
    "inactive_instructor": (True, "Class Has No Active Teacher", "class", "classes", "Assign an active teacher to this class, or hire a replacement if none are available."),
    "dropped_student_enrolled": (True, "Dropped Student Still on Roster", "student enrollment", "student enrollments", "Remove the dropped student from the class roster to free up the seat."),
    "long_empty_gap": (False, "Long Empty Wait Between Classes", "student warning", "student warnings", "Move one class closer to the student's other classes to shorten their daily wait."),
    "far_apart_back_to_back": (False, "Back-to-Back Classes Too Far Apart", "student warning", "student warnings", "Move one of the back-to-back classes to a closer room or add a break between them."),
    "excessive_daily_units": (False, "Too Many Units in One Day", "student warning", "student warnings", "Move one of the student's classes to a lighter day to balance their workload."),
}

PLAIN_ERROR_CATALOG: dict[str, dict[str, str]] = {
    cat: {"title": title, "severity_label": URGENT_SEVERITY_LABEL if urgent else ADVISORY_SEVERITY_LABEL, "how_to_fix": fix}
    for cat, (urgent, title, _s, _p, fix) in _ERROR_SPECS.items()
}
_CATEGORY_COUNT_NOUNS: dict[str, tuple[str, str]] = {
    cat: (s, p) for cat, (_u, _t, s, p, _f) in _ERROR_SPECS.items()
}
PLAIN_METRIC_LABELS: dict[str, str] = {
    "hard_error_count": "Urgent Problems",
    "soft_error_count": "Minor Comfort Warnings",
    "avg_gap_hours": "Average Student Wait (hours)",
    "overloaded_student_days": "Heavy Student Days",
    "far_back_to_back_count": "Far Back-to-Back Walks",
    "room_utilization": "Room Space Used",
}
PLAIN_ERROR_COLUMNS: list[str] = ["Urgency", "Problem", "Affected", "Classes", "What Happened", "How to Fix"]
NAV_SECTIONS: tuple[str, ...] = ("Home & Fix", "Schedules", "Campus Map", "Reports & Export")

_GUIDED_ACTIONS_BY_CATEGORY: dict[str, dict[str, str]] = {
    "inactive_instructor": {"label": "Assign Missing Teachers", "section": "Schedules", "submode": "Manage Teachers"},
    "instructor_time_overlap": {"label": "Fix Teacher Overlaps", "section": "Schedules", "submode": "Manage Teachers"},
    "room_time_overlap": {"label": "Fix Double-Booked Rooms", "section": "Campus Map", "submode": "View Live Schedule"},
    "room_under_capacity": {"label": "Fix Undersized Rooms", "section": "Campus Map", "submode": "View Live Schedule"},
    "lab_in_non_lab_room": {"label": "Move Labs to Lab Rooms", "section": "Campus Map", "submode": "View Live Schedule"},
    "student_time_overlap": {"label": "Fix Student Overlaps", "section": "Schedules", "submode": "Manage Students"},
    "missing_prerequisite": {"label": "Fix Missing Prerequisites", "section": "Schedules", "submode": "Manage Students"},
    "dropped_student_enrolled": {"label": "Clean Dropped Students", "section": "Schedules", "submode": "Manage Students"},
    "long_empty_gap": {"label": "Review Student Wait Gaps", "section": "Reports & Export", "submode": "Problems & Fixes"},
    "far_apart_back_to_back": {"label": "Review Far Room Walks", "section": "Reports & Export", "submode": "Problems & Fixes"},
    "excessive_daily_units": {"label": "Review Heavy Course Loads", "section": "Reports & Export", "submode": "Problems & Fixes"},
}
_DEFAULT_GUIDED_ACTION: dict[str, str] = {"label": "Review in Problems Report", "section": "Reports & Export", "submode": "Problems & Fixes"}

ADMIN_FRIENDLY_CSS: str = """<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500;600&display=swap');
/* Drafting Studio Precision (T-030 Consensus): Warm Limestone (#F2F1ED / #EAE8E2 / #FBFAF8) + Deep Petrol-Teal (#0B6E6E) + Signal Terracotta (#C24124) + Mineral Sage (#1E7A56) */
:root {
  --font-sans: 'Geist', 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  --font-display: 'Geist', 'Plus Jakarta Sans', -apple-system, sans-serif;
  --font-mono: 'Geist Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
  --bg-canvas: #F2F1ED; --bg-rail: #EAE8E2; --bg-surface: #FBFAF8; --bg-subtle: #E6E4DD; --bg-hover: #DFDDD5;
  --border-hairline: #D5D2C8; --border-strong: #A39F93;
  --text-primary: #181A19; --text-secondary: #4E534F; --text-muted: #626763;
  --accent-primary: #0B6E6E; --accent-hover: #085555; --accent-soft: #E1F0EE; --accent-border: #A7D7D2;
  --signal: #C24124; --signal-soft: #FBE9E4; --signal-border: #F3B7A8;
  --sage: #1E7A56; --sage-soft: #E2F3EB; --sage-border: #9ED8BD;
  --ochre: #9A6300; --ochre-soft: #FAF0D7; --ochre-border: #E8C97E;
  --ease-snappy: cubic-bezier(0.16, 1, 0.3, 1);
}
[data-testid="stAppViewContainer"], [data-testid="stHeader"], .stApp, body { background: #F2F1ED !important; color: #181A19 !important; }
html, body, [class*="css"], .stMarkdown, .stMarkdown p, .stText { font-family: var(--font-sans) !important; font-size: 13.5px; line-height: 1.5; color: #181A19; }
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"], .stAppDeployButton, #MainMenu, [data-testid="stDecoration"], footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 2.1rem !important; }
.block-container { padding: 1.25rem 1.7rem 2.6rem !important; max-width: 1460px !important; }
h1, h2, h3, h4, h5 { font-family: var(--font-display) !important; letter-spacing: -0.025em !important; color: #181A19 !important; font-weight: 600 !important; }
h2, h3 { margin-top: 0.3rem !important; margin-bottom: 0.45rem !important; }
h4 { font-size: 1.0rem !important; margin: 0.3rem 0 0.4rem !important; }
h5 { font-size: 0.86rem !important; margin: 0.25rem 0 0.35rem !important; color: #4E534F !important; text-transform: uppercase; letter-spacing: 0.04em !important; }
label, .stSelectbox label, .stTextInput label, .stNumberInput label, .stDateInput label, .stMultiSelect label, .stSlider label { font-size: 12px !important; font-weight: 500 !important; color: #4E534F !important; letter-spacing: 0.01em; }
.stCheckbox label { font-size: 13px !important; font-weight: 500 !important; color: #181A19 !important; }
/* Hard-Docked Recessed Left Rail (Figma UI3 + Travertine Surface) */
section[data-testid="stSidebar"] { background: #EAE8E2 !important; border-right: 1px solid #D5D2C8 !important; min-width: 244px !important; max-width: 258px !important; box-shadow: none !important; }
section[data-testid="stSidebar"] > div:first-child { padding-top: 1.0rem !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #181A19 !important; font-size: 12.5px !important; text-transform: uppercase; letter-spacing: 0.06em !important; }
section[data-testid="stSidebar"] .stSelectbox label, section[data-testid="stSidebar"] .stRadio > label { font-size: 11px !important; font-weight: 600 !important; color: #626763 !important; }
.sb-brand { display: flex; align-items: center; gap: 10px; padding: 2px 2px 12px; margin-bottom: 8px; border-bottom: 1px solid #D5D2C8; }
.sb-brand-mark { width: 30px; height: 30px; border-radius: 7px; background: #0B6E6E; color: #FFFFFF; font-family: var(--font-mono); font-weight: 600; font-size: 14px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; box-shadow: 0 0 0 1px rgba(11, 110, 110, 0.28); }
.sb-brand-title { font-family: var(--font-display); font-size: 14px; font-weight: 600; color: #181A19; line-height: 1.2; letter-spacing: -0.02em; }
.sb-brand-sub { font-family: var(--font-mono); font-size: 10.5px; font-weight: 500; color: #626763; }
.sb-section-lbl { font-family: var(--font-mono); font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #626763; margin: 12px 0 4px; }
/* Studio Command Header & Status Strip (Shadow-as-Border Hairlines) */
.app-navy-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px 14px; background: #FBFAF8; color: #181A19; padding: 12px 16px; border-radius: 8px; margin: 0 0 9px; border: none; box-shadow: 0 0 0 1px #D5D2C8; border-left: 3px solid #0B6E6E; }
.app-hdr-title { font-family: var(--font-display); font-size: 19px; font-weight: 600; letter-spacing: -0.025em; line-height: 1.2; color: #181A19 !important; }
.app-hdr-sub { font-size: 12.5px; color: #4E534F !important; margin-top: 2px; font-weight: 400; }
.app-hdr-meta { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.hdr-chip { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 5px; font-family: var(--font-mono); font-size: 11px; font-weight: 500; background: #F2F1ED; color: #181A19 !important; box-shadow: 0 0 0 1px #D5D2C8; font-variant-numeric: tabular-nums; }
.hdr-chip.hdr-chip-accent { background: #E1F0EE; color: #0B6E6E !important; box-shadow: 0 0 0 1px #A7D7D2; }
.slim-status-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; background: #FBFAF8; color: #181A19; box-shadow: 0 0 0 1px #D5D2C8; border-radius: 7px; padding: 6px 11px; margin: 0 0 8px; font-size: 12.5px; font-weight: 500; font-family: var(--font-mono); }
.slim-status-bar .status-pill, .status-pill { display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 4px; font-family: var(--font-mono); font-size: 11.5px; font-weight: 600; font-variant-numeric: tabular-nums; }
.status-pill.pill-navy, .slim-status-bar .pill-navy { background: #E1F0EE; color: #0B6E6E; box-shadow: 0 0 0 1px #A7D7D2; }
.status-pill.pill-red, .slim-status-bar .pill-red { background: #FBE9E4; color: #C24124; box-shadow: 0 0 0 1px #F3B7A8; }
.status-pill.pill-green, .slim-status-bar .pill-green { background: #E2F3EB; color: #1E7A56; box-shadow: 0 0 0 1px #9ED8BD; }
.status-pill.pill-amber, .slim-status-bar .pill-amber { background: #FAF0D7; color: #9A6300; box-shadow: 0 0 0 1px #E8C97E; }
/* Segmented Controls (Geist / Cal.com recessed stone track + crisp Vellum pill) */
[data-testid="stRadioGroup"][data-orientation="horizontal"] { display: inline-flex !important; flex-wrap: wrap; gap: 3px !important; padding: 3px !important; background: #E6E4DD !important; box-shadow: 0 0 0 1px #D5D2C8 !important; border: none !important; border-radius: 8px !important; width: fit-content !important; max-width: 100%; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] > div { margin: 0 !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"] { min-height: 31px !important; padding: 0.26rem 0.80rem !important; margin: 0 !important; border-radius: 6px !important; background: transparent !important; border: 1px solid transparent !important; color: #4E534F !important; font-size: 12.5px !important; font-weight: 500 !important; cursor: pointer !important; transition: all 140ms var(--ease-snappy) !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"] > div > div:first-child { display: none !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"] p { color: inherit !important; margin: 0 !important; font-weight: inherit !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"]:hover { background: #DFDDD5 !important; color: #181A19 !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"][data-selected="true"],
[data-testid="stRadioGroup"][data-orientation="horizontal"] > div[data-selected="true"] > label { background: #FBFAF8 !important; border-color: #D5D2C8 !important; color: #0B6E6E !important; font-weight: 600 !important; box-shadow: 0 1px 2px rgba(24, 26, 25, 0.06) !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"][data-selected="true"] *,
[data-testid="stRadioGroup"][data-orientation="horizontal"] > div[data-selected="true"] > label * { color: #0B6E6E !important; font-weight: 600 !important; }
/* Sidebar Hard-Docked Operational Nav Rail */
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] { display: flex !important; flex-direction: column !important; gap: 2px !important; padding: 0 !important; background: transparent !important; border: none !important; box-shadow: none !important; width: 100% !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] { min-height: 33px !important; padding: 5px 10px !important; border-radius: 6px !important; background: transparent !important; border: 1px solid transparent !important; font-size: 13px !important; font-weight: 500 !important; color: #4E534F !important; transition: all 140ms var(--ease-snappy) !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: #DFDDD5 !important; color: #181A19 !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] { background: #E1F0EE !important; border-color: #A7D7D2 !important; border-left: 3px solid #0B6E6E !important; font-weight: 600 !important; color: #0B6E6E !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] * { color: #0B6E6E !important; font-weight: 600 !important; }
/* Buttons (Crisp Vellum + Deep Petrol-Teal Primary CTA) */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { min-height: 44px !important; padding: 0.36rem 0.72rem !important; font-size: 12.8px !important; font-weight: 500 !important; border-radius: 6px !important; background: #FBFAF8 !important; color: #181A19 !important; border: 1px solid #D5D2C8 !important; box-shadow: 0 1px 1px rgba(24, 26, 25, 0.03) !important; transition: all 140ms var(--ease-snappy) !important; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover { background: #E6E4DD !important; border-color: #A39F93 !important; transform: translateY(-1px); }
.stButton > button:active, .stDownloadButton > button:active, .stFormSubmitButton > button:active { transform: scale(0.985) !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], button[data-testid="baseButton-primary"] { background: #0B6E6E !important; color: #FFFFFF !important; border: 1px solid #0B6E6E !important; font-weight: 600 !important; box-shadow: 0 1px 2px rgba(11, 110, 110, 0.25) !important; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover, button[data-testid="baseButton-primary"]:hover { background: #085555 !important; border-color: #085555 !important; }
.stButton > button:disabled, .stFormSubmitButton > button:disabled { opacity: 0.45 !important; transform: none !important; box-shadow: none !important; }
.stButton > button:focus-visible, input:focus, textarea:focus { outline: none !important; box-shadow: 0 0 0 2px #FBFAF8, 0 0 0 4px #0B6E6E !important; }
/* Tabs (Swiss recessed track, compact single-row) */
[data-testid="stTabs"] [role="tablist"], .stTabs [data-baseweb="tab-list"] { gap: 3px !important; padding: 3px !important; margin-bottom: 0.65rem !important; flex-wrap: wrap !important; border-radius: 8px !important; border: none !important; box-shadow: 0 0 0 1px #D5D2C8 !important; background: #E6E4DD !important; width: fit-content !important; max-width: 100% !important; }
[data-testid="stTab"], [role="tab"], .stTabs [data-baseweb="tab"] { min-height: 31px !important; padding: 0.25rem 0.75rem !important; font-size: 12.5px !important; font-weight: 500 !important; white-space: nowrap !important; border-radius: 6px !important; border: 1px solid transparent !important; color: #4E534F !important; background: transparent !important; cursor: pointer !important; transition: all 140ms var(--ease-snappy) !important; }
[data-testid="stTab"] *, [role="tab"] * { color: inherit !important; }
[data-testid="stTab"]:hover, [role="tab"]:hover { background: #DFDDD5 !important; color: #181A19 !important; }
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][data-selected="true"], [role="tab"][aria-selected="true"] { background: #FBFAF8 !important; border-color: #D5D2C8 !important; color: #0B6E6E !important; font-weight: 600 !important; box-shadow: 0 1px 2px rgba(24, 26, 25, 0.05) !important; }
[data-testid="stTab"][aria-selected="true"] *, [data-testid="stTab"][data-selected="true"] *, [role="tab"][aria-selected="true"] * { color: #0B6E6E !important; font-weight: 600 !important; }
.react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }
/* Metrics & High-Signal Operational KPI Strip */
[data-testid="stMetric"] { padding: 11px 14px !important; border-radius: 8px !important; background: #FBFAF8 !important; border: none !important; box-shadow: 0 0 0 1px #D5D2C8 !important; }
[data-testid="stMetricLabel"] p { font-family: var(--font-mono) !important; font-size: 10.5px !important; font-weight: 500 !important; text-transform: uppercase !important; letter-spacing: 0.06em !important; color: #626763 !important; white-space: nowrap !important; }
[data-testid="stMetricValue"] { font-family: var(--font-mono) !important; font-size: 1.48rem !important; font-weight: 600 !important; color: #181A19 !important; font-variant-numeric: tabular-nums !important; letter-spacing: -0.03em !important; }
.kpi-strip { display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: 6px 0 11px; }
.kpi-chip { flex: 1 1 124px; display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 8px 12px; border-radius: 7px; background: #FBFAF8; box-shadow: 0 0 0 1px #D5D2C8; transition: box-shadow 140ms var(--ease-snappy), transform 140ms var(--ease-snappy); }
.kpi-chip:hover { box-shadow: 0 0 0 1px #A39F93; transform: translateY(-1px); }
.kpi-chip-lbl { font-size: 11.5px; font-weight: 500; color: #4E534F; display: flex; align-items: center; gap: 6px; white-space: nowrap; }
.kpi-chip-val { font-family: var(--font-mono); font-size: 15px; font-weight: 600; color: #181A19; font-variant-numeric: tabular-nums; white-space: nowrap; letter-spacing: -0.02em; }
.kpi-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
/* Expanders & Drafting Studio Cards */
[data-testid="stExpander"] { border: none !important; box-shadow: 0 0 0 1px #D5D2C8 !important; border-radius: 8px !important; background: #FBFAF8 !important; overflow: hidden; }
[data-testid="stExpander"] summary { font-size: 13px !important; font-weight: 600 !important; color: #181A19 !important; padding: 9px 13px !important; background: #FBFAF8 !important; }
[data-testid="stExpander"] summary:hover { background: #E6E4DD !important; }
.health-card-red, .health-card-yellow, .health-card-green { border-radius: 8px; padding: 12px 16px; margin: 4px 0 11px; font-size: 16px; line-height: 1.48; }
.health-card-red { background: #FBE9E4; color: #7C2412; box-shadow: 0 0 0 1px #F3B7A8; border-left: 3.5px solid #C24124; }
.health-card-yellow { background: #FAF0D7; color: #6B4400; box-shadow: 0 0 0 1px #E8C97E; border-left: 3.5px solid #9A6300; }
.health-card-green { background: #E2F3EB; color: #125138; box-shadow: 0 0 0 1px #9ED8BD; border-left: 3.5px solid #1E7A56; }
.health-card-red *, .health-card-yellow *, .health-card-green * { color: inherit !important; }
.tab-guide-box { background: #EAE8E2; color: #181A19; box-shadow: 0 0 0 1px #D5D2C8; border-left: 3px solid #0B6E6E; border-radius: 7px; padding: 8px 13px; margin: 2px 0 10px; font-size: 12.8px; line-height: 1.48; }
.surface-card { background: #FBFAF8; box-shadow: 0 0 0 1px #D5D2C8; border-radius: 8px; padding: 13px 15px; margin-bottom: 10px; }
/* Swiss Cellular HTML Data Table */
.ui-tbl-wrap { width: 100%; overflow-x: auto; box-shadow: 0 0 0 1px #D5D2C8; border-radius: 8px; background: #FBFAF8; margin: 6px 0 12px; }
.ui-tbl { width: 100%; border-collapse: collapse; font-size: 13px; }
.ui-tbl th { text-align: left; padding: 8px 11px; background: #E6E4DD; color: #4E534F; font-family: var(--font-mono); font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; border-bottom: 1px solid #D5D2C8; white-space: nowrap; }
.ui-tbl td { padding: 7px 11px; border-bottom: 1px solid #E6E4DD; background: #FBFAF8; color: #181A19; vertical-align: middle; font-variant-numeric: tabular-nums; }
.ui-tbl td:first-child { white-space: nowrap; font-weight: 600; font-family: var(--font-mono); font-size: 12px; }
.ui-tbl tr:last-child td { border-bottom: none; }
.ui-tbl tbody tr:hover td { background: #F2F1ED; }
/* Inputs, Dialogs & Popovers (Drafting Vellum) */
.react-aria-ComboBox [role="group"], [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-testid="stDateInput"] > div > div, [data-testid="stNumberInput"] > div > div, input:not([type="checkbox"]):not([type="radio"]), textarea { background: #FBFAF8 !important; background-color: #FBFAF8 !important; border-radius: 6px !important; border-color: #D5D2C8 !important; color: #181A19 !important; }
.react-aria-ComboBox input, .react-aria-ComboBox [role="group"] button { background: transparent !important; border: none !important; }
[role="dialog"], [data-testid="stDialog"] section[role="dialog"], .react-aria-Popover, .react-aria-ListBox, [role="option"] { background: #FBFAF8 !important; border-color: #D5D2C8 !important; }
[data-testid="stMultiSelectTagsContainer"] { flex-wrap: wrap !important; row-gap: 4px !important; column-gap: 4px !important; max-width: calc(100% - 48px) !important; height: auto !important; max-height: none !important; overflow: visible !important; }
[data-testid="stMultiSelect"] .react-aria-ComboBox, [data-testid="stMultiSelect"] .react-aria-ComboBox [role="group"] { height: auto !important; max-height: none !important; min-height: 38px !important; padding-top: 4px !important; padding-bottom: 4px !important; align-items: center !important; }
/* Status Dots + Mono Badges, Action Cards, Progress Meters, Gates & Floor Stack */
.ux-badge { display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 4px; font-family: var(--font-mono); font-size: 11px; font-weight: 500; letter-spacing: 0.01em; white-space: nowrap; }
.ux-badge-navy { background: #E1F0EE; color: #0B6E6E; box-shadow: 0 0 0 1px #A7D7D2; }
.ux-badge-blue { background: #E1F0EE; color: #0B6E6E; box-shadow: 0 0 0 1px #A7D7D2; }
.ux-badge-green { background: #E2F3EB; color: #1E7A56; box-shadow: 0 0 0 1px #9ED8BD; }
.ux-badge-amber { background: #FAF0D7; color: #9A6300; box-shadow: 0 0 0 1px #E8C97E; }
.ux-badge-danger { background: #FBE9E4; color: #C24124; box-shadow: 0 0 0 1px #F3B7A8; }
.ux-badge-slate { background: #E6E4DD; color: #4E534F; box-shadow: 0 0 0 1px #D5D2C8; }
.ux-eq-pill { display: inline-block; padding: 2px 8px; margin: 0 5px 5px 0; border-radius: 4px; font-family: var(--font-mono); font-size: 11.5px; font-weight: 500; background: #EAE8E2; color: #181A19; box-shadow: 0 0 0 1px #D5D2C8; }
.ux-qr-box { text-align: center; padding: 13px; border-radius: 8px; background: #FFFFFF; box-shadow: 0 0 0 1px #D5D2C8; margin: 6px 0; }
.ux-qr-url { font-family: var(--font-mono); font-size: 11px; color: #4E534F; margin-top: 6px; word-break: break-all; }
.ux-item-card { display: flex; align-items: center; justify-content: space-between; gap: 10px; background: #FBFAF8; box-shadow: 0 0 0 1px #D5D2C8; border-radius: 7px; padding: 9px 13px; margin-bottom: 6px; transition: box-shadow 140ms var(--ease-snappy), transform 140ms var(--ease-snappy); }
.ux-item-card:hover { box-shadow: 0 0 0 1px #0B6E6E; transform: translateY(-1px); }
.ux-item-title { font-weight: 600; font-size: 13px; color: #181A19; line-height: 1.3; }
.ux-item-sub { font-size: 12px; color: #4E534F; margin-top: 2px; line-height: 1.35; }
.ux-prog-wrap { background: #FBFAF8; box-shadow: 0 0 0 1px #D5D2C8; border-radius: 8px; padding: 11px 15px; margin: 6px 0 10px; }
.ux-prog-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 6px; }
.ux-prog-lbl { font-weight: 600; font-size: 13.5px; color: #181A19; }
.ux-prog-val { font-family: var(--font-mono); font-weight: 600; font-size: 13.5px; color: #0B6E6E; font-variant-numeric: tabular-nums; }
.ux-prog-track { width: 100%; height: 7px; border-radius: 4px; background: #E6E4DD; overflow: hidden; }
.ux-prog-fill { height: 100%; border-radius: 4px; transition: width 0.25s ease; }
.ux-prog-sub { font-size: 12px; color: #4E534F; margin-top: 6px; }
.ux-gate-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 8px; margin: 8px 0 12px; }
.ux-gate-item { display: flex; align-items: flex-start; gap: 9px; padding: 9px 12px; border-radius: 7px; background: #FBFAF8; box-shadow: 0 0 0 1px #D5D2C8; font-size: 12.8px; }
.ux-gate-dot { width: 8px; height: 8px; border-radius: 50%; margin-top: 5px; flex-shrink: 0; }
.ux-gate-pass .ux-gate-dot { background: #1E7A56; }
.ux-gate-fail-crit .ux-gate-dot { background: #C24124; }
.ux-gate-fail-adv .ux-gate-dot { background: #9A6300; }
.ux-gate-name { font-weight: 600; color: #181A19; line-height: 1.3; }
.ux-gate-det { font-size: 12px; color: #4E534F; margin-top: 2px; }
/* Executive Studio Pulse Grid & Multi-Floor Building Stack */
.ux-pulse-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(245px, 1fr)); gap: 11px; align-items: stretch; margin: 4px 0 11px; }
.ux-pulse-card { background: #FBFAF8; box-shadow: 0 0 0 1px #D5D2C8; border-radius: 8px; padding: 13px 15px; }
.ux-pulse-title { font-family: var(--font-mono); font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: #626763; margin-bottom: 9px; }
.ux-floor-stack { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin: 4px 0 10px; }
.ux-floor-card { background: #FBFAF8; box-shadow: 0 0 0 1px #D5D2C8; border-radius: 8px; padding: 10px 13px; transition: box-shadow 140ms var(--ease-snappy); }
.ux-floor-card.active { box-shadow: 0 0 0 1px #0B6E6E; border-left: 3.5px solid #0B6E6E; background: #F0F7F6; }
.ux-floor-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 4px; }
.ux-floor-name { font-family: var(--font-display); font-size: 13px; font-weight: 600; color: #181A19; }
.ux-floor-meta { font-family: var(--font-mono); font-size: 11.5px; color: #4E534F; font-variant-numeric: tabular-nums; }
.ux-floor-bar { height: 4px; border-radius: 3px; background: #E6E4DD; overflow: hidden; margin-top: 6px; }
.ux-floor-bar-fill { height: 100%; border-radius: 3px; background: #0B6E6E; }
.ux-mbar-row { margin-bottom: 8px; }
.ux-mbar-row:last-child { margin-bottom: 0; }
.ux-mbar-head { display: flex; justify-content: space-between; font-size: 12px; font-weight: 500; color: #181A19; margin-bottom: 3px; font-variant-numeric: tabular-nums; }
.ux-mbar-head span:last-child { font-family: var(--font-mono); font-size: 11px; color: #4E534F; }
.ux-mbar-track { width: 100%; height: 6px; border-radius: 3px; background: #E6E4DD; overflow: hidden; }
.ux-mbar-fill { height: 100%; border-radius: 3px; }
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: #EAE8E2; }
::-webkit-scrollbar-thumb { background: #C2BEB2; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #626763; }
</style>"""

_DARK_MODE_CSS: str = """<style>
/* Carbon Studio Dark Mode (4-Step Tonal Elevation: #111312 canvas -> #161918 rail -> #1C201E cards -> #242A27 elevated; Luminous Petrol #34B8AE & Terracotta #EE6C4D) */
:root { color-scheme: dark; }
[data-testid="stAppViewContainer"], [data-testid="stHeader"], .stApp, body { background: #111312 !important; color: #F2F1ED !important; }
html, body, [class*="css"], .stMarkdown, .stMarkdown p, .stText, .stCaption, [data-testid="stCaptionContainer"] * { color: #E3E2DC !important; }
label, .stSelectbox label, .stTextInput label, .stNumberInput label, .stDateInput label, .stMultiSelect label, .stSlider label, .stCheckbox label, .stRadio label { color: #B5B4AC !important; }
h1, h2, h3, h4, h5 { color: #F2F1ED !important; }
h5 { color: #B5B4AC !important; }
/* Hard-Docked Carbon Rail (L1 = #161918, clearly stepped from L0 = #111312) */
section[data-testid="stSidebar"] { background: #161918 !important; border-right: 1px solid #2C322F !important; color: #E3E2DC !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #F2F1ED !important; }
.sb-brand { border-bottom-color: #2C322F !important; }
.sb-brand-mark { background: #0F8585 !important; box-shadow: 0 0 0 1px #34B8AE !important; }
.sb-brand-title { color: #F2F1ED !important; }
.sb-brand-sub, .sb-section-lbl { color: #8B8D86 !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] { color: #B5B4AC !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: #242A27 !important; color: #F2F1ED !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] { background: #122D2C !important; border-color: #1F5452 !important; border-left: 3px solid #34B8AE !important; color: #34B8AE !important; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] * { color: #34B8AE !important; }
/* Command Header, Pills & Cards (L2 = #1C201E) */
.app-navy-header { background: #1C201E !important; box-shadow: 0 0 0 1px #2C322F !important; border-left: 3px solid #34B8AE !important; }
.app-hdr-title { color: #F2F1ED !important; }
.app-hdr-sub { color: #B5B4AC !important; }
.hdr-chip { background: #242A27 !important; box-shadow: 0 0 0 1px #2C322F !important; color: #F2F1ED !important; }
.hdr-chip.hdr-chip-accent { background: #122D2C !important; box-shadow: 0 0 0 1px #1F5452 !important; color: #34B8AE !important; }
[data-testid="stMetric"], [data-testid="stExpander"], [data-testid="stExpander"] details, [data-testid="stExpander"] details > summary, [data-testid="stExpander"] details[open] > summary, [data-testid="stExpander"] summary, [data-testid="stExpander"] [data-testid="stExpanderDetails"], .slim-status-bar, .kpi-chip, .surface-card { background: #1C201E !important; background-color: #1C201E !important; box-shadow: 0 0 0 1px #2C322F !important; border-color: #2C322F !important; color: #F2F1ED !important; }
[data-testid="stMetricLabel"] p, .kpi-chip-lbl { color: #B5B4AC !important; }
[data-testid="stMetricValue"], .kpi-chip-val { color: #F2F1ED !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #F2F1ED !important; background: transparent !important; background-color: transparent !important; box-shadow: none !important; }
[data-testid="stExpander"] summary { background: #1C201E !important; background-color: #1C201E !important; }
[data-testid="stExpander"] summary svg { fill: #34B8AE !important; color: #34B8AE !important; }
[data-testid="stExpander"] summary:hover, [data-testid="stExpander"] summary:focus-visible { background: #242A27 !important; background-color: #242A27 !important; }
.status-pill.pill-red, .slim-status-bar .pill-red { background: #2F1914 !important; color: #EE6C4D !important; box-shadow: 0 0 0 1px #6E2F20 !important; }
.status-pill.pill-green, .slim-status-bar .pill-green { background: #112B21 !important; color: #4ADE9F !important; box-shadow: 0 0 0 1px #1E5640 !important; }
.status-pill.pill-amber, .slim-status-bar .pill-amber { background: #2D230E !important; color: #EAB348 !important; box-shadow: 0 0 0 1px #634A17 !important; }
.status-pill.pill-navy, .slim-status-bar .pill-navy { background: #122D2C !important; color: #34B8AE !important; box-shadow: 0 0 0 1px #1F5452 !important; }
/* Segmented Controls & Tabs Carbon Studio */
[data-testid="stRadioGroup"][data-orientation="horizontal"], [data-testid="stTabs"] [role="tablist"] { background: #161918 !important; box-shadow: 0 0 0 1px #2C322F !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"] { color: #B5B4AC !important; background: transparent !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"] * { color: #B5B4AC !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"]:hover { background: #242A27 !important; color: #F2F1ED !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"][data-selected="true"],
[data-testid="stRadioGroup"][data-orientation="horizontal"] > div[data-selected="true"] > label { background: #242A27 !important; border-color: #3D4541 !important; color: #34B8AE !important; }
[data-testid="stRadioGroup"][data-orientation="horizontal"] label[data-testid="stRadioOption"][data-selected="true"] *,
[data-testid="stRadioGroup"][data-orientation="horizontal"] > div[data-selected="true"] > label * { color: #34B8AE !important; }
[data-testid="stTab"], [role="tab"] { background: transparent !important; color: #B5B4AC !important; }
[data-testid="stTab"] *, [role="tab"] *, [data-testid="stTab"] p { color: #B5B4AC !important; }
[data-testid="stTab"]:hover, [role="tab"]:hover { background: #242A27 !important; color: #F2F1ED !important; }
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][data-selected="true"], [role="tab"][aria-selected="true"] { background: #242A27 !important; border-color: #3D4541 !important; color: #34B8AE !important; }
[data-testid="stTab"][aria-selected="true"] *, [data-testid="stTab"][data-selected="true"] *, [role="tab"][aria-selected="true"] * { color: #34B8AE !important; }
/* Buttons Carbon Studio + Luminous Petrol-Teal CTA */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { background: #242A27 !important; border-color: #3D4541 !important; color: #F2F1ED !important; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover { background: #2C3330 !important; border-color: #58635D !important; color: #FFFFFF !important; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], button[data-testid="baseButton-primary"] { background: #0F8585 !important; border-color: #149B9B !important; color: #FFFFFF !important; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover, button[data-testid="baseButton-primary"]:hover { background: #149B9B !important; border-color: #34B8AE !important; }
.stButton > button:focus-visible, input:focus, textarea:focus { box-shadow: 0 0 0 2px #1C201E, 0 0 0 4px #34B8AE !important; }
/* Inputs, ComboBox, Popovers, Sliders, Modals Carbon Studio */
.react-aria-ComboBox [role="group"],
[data-testid="stSelectbox"] .react-aria-ComboBox [role="group"],
[data-testid="stMultiSelect"] .react-aria-ComboBox [role="group"] { background: #1C201E !important; background-color: #1C201E !important; border: 1px solid #2C322F !important; color: #F2F1ED !important; }
.react-aria-ComboBox [role="group"] button,
[data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stMultiSelect"] [role="group"] button { background: transparent !important; background-color: transparent !important; color: #B5B4AC !important; border: none !important; box-shadow: none !important; }
.react-aria-ComboBox [role="group"] button:hover { background: #242A27 !important; color: #FFFFFF !important; }
.react-aria-ComboBox svg, [data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg, [data-testid="stDateInput"] svg { fill: #B5B4AC !important; color: #B5B4AC !important; }
[data-testid="stMultiSelectTagsContainer"] { background: transparent !important; }
[data-testid="stMultiSelectTagsContainer"] > span, [data-testid="stMultiSelectTagsContainer"] [role="button"], [data-testid="stMultiSelectTagsContainer"] > div { background: #122D2C !important; border: 1px solid #1F5452 !important; color: #34B8AE !important; }
[data-testid="stMultiSelectTagsContainer"] > span *, [data-testid="stMultiSelectTagsContainer"] > div * { color: #34B8AE !important; background: transparent !important; }
.react-aria-Popover, .react-aria-ListBox, [role="listbox"], [data-baseweb="popover"], [data-baseweb="popover"] > div, ul[role="listbox"] { background: #242A27 !important; border: 1px solid #3D4541 !important; color: #F2F1ED !important; }
[role="option"], li[role="option"] { background: #242A27 !important; color: #E3E2DC !important; }
[role="option"]:hover, [role="option"][data-focused="true"], [role="option"][aria-selected="true"], [role="option"][data-selected="true"] { background: #2F3733 !important; color: #FFFFFF !important; }
.stApp input:not([type="checkbox"]):not([type="radio"]), .stApp textarea, [data-testid="stDialog"] input:not([type="checkbox"]):not([type="radio"]), [data-testid="stDialog"] textarea, [data-testid="stTextInputRootElement"], [data-testid="stTextInput"] > div, [data-testid="stTextInput"] [data-baseweb="input"], [data-testid="stTextInput"] [data-baseweb="input"] > div, [data-testid="stTextInput"] [data-baseweb="base-input"], .stApp [data-baseweb="input"] > div, .stApp [data-baseweb="base-input"], [data-testid="stDateInput"] > div > div, [data-testid="stDateInput"] input, [data-testid="stNumberInput"] > div > div { background: #1C201E !important; background-color: #1C201E !important; border-color: #2C322F !important; color: #F2F1ED !important; -webkit-text-fill-color: #F2F1ED !important; caret-color: #34B8AE !important; }
.react-aria-ComboBox input:not([type="checkbox"]):not([type="radio"]), .stApp .react-aria-ComboBox input:not([type="checkbox"]):not([type="radio"]), [data-testid="stDialog"] .react-aria-ComboBox input:not([type="checkbox"]):not([type="radio"]) { background: transparent !important; background-color: transparent !important; border: none !important; color: #F2F1ED !important; -webkit-text-fill-color: #F2F1ED !important; }
input::placeholder, textarea::placeholder { color: #8B8D86 !important; -webkit-text-fill-color: #8B8D86 !important; opacity: 1 !important; }
[data-testid="stDateInput"] button { background: transparent !important; color: #B5B4AC !important; }
[data-testid="stNumberInput"] button { background: #242A27 !important; color: #F2F1ED !important; border-color: #3D4541 !important; }
[data-testid="stSlider"] *, [data-testid="stTickBar"] *, [data-testid="stSliderThumbValue"] { color: #E3E2DC !important; }
[data-testid="stSlider"] [data-testid="stSliderTrack"], [data-testid="stSlider"] .react-aria-SliderTrack, [data-testid="stSlider"] [data-baseweb="slider"] > div > div { background-color: #3D4541 !important; }
[data-testid="stSlider"] [role="slider"] { background-color: #34B8AE !important; border: 2px solid #FFFFFF !important; box-shadow: 0 0 0 2px rgba(52, 184, 174, 0.35) !important; }
[data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-child { background-color: #1C201E !important; border-color: #58635D !important; }
/* Dialog Modals Carbon Studio */
[role="dialog"], [data-testid="stDialog"] section[role="dialog"] { background: #161918 !important; background-color: #161918 !important; border: 1px solid #3D4541 !important; color: #F2F1ED !important; box-shadow: 0 20px 50px rgba(0, 0, 0, 0.65) !important; border-radius: 10px !important; }
[role="dialog"] h1, [role="dialog"] h2, [role="dialog"] h3, [role="dialog"] h2 p { color: #F2F1ED !important; }
[role="dialog"] button[aria-label="Close"] { background: #242A27 !important; color: #E3E2DC !important; border: 1px solid #3D4541 !important; border-radius: 6px !important; }
[role="dialog"] button[aria-label="Close"]:hover { background: #2C3330 !important; color: #FFFFFF !important; border-color: #34B8AE !important; }
[role="dialog"] button[aria-label="Close"] svg { fill: #E3E2DC !important; stroke: #E3E2DC !important; color: #E3E2DC !important; }
code, [data-testid="stDialog"] code, .stMarkdown code { background: #242A27 !important; color: #34B8AE !important; border: 1px solid #3D4541 !important; border-radius: 4px !important; padding: 1px 6px !important; font-family: var(--font-mono) !important; }
[data-testid="stAlert"], [data-testid="stAlert"] > div, [data-testid="stAlertContainer"] { background: #1C201E !important; background-color: #1C201E !important; border-color: #2C322F !important; color: #E3E2DC !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span, [data-testid="stAlertContainer"] * { color: #E3E2DC !important; }
[data-testid="stAlert"] svg { fill: #34B8AE !important; color: #34B8AE !important; }
[data-testid="stDataFrame"] { border: 1px solid #2C322F !important; border-radius: 8px !important; overflow: hidden !important; }
/* Guides, Health Cards & Tables Carbon Studio */
.tab-guide-box { background: #1C201E !important; box-shadow: 0 0 0 1px #2C322F !important; border-left: 3px solid #34B8AE !important; color: #E3E2DC !important; }
.health-card-red { background: #2F1914 !important; color: #F9B8A6 !important; box-shadow: 0 0 0 1px #6E2F20 !important; border-left: 3.5px solid #EE6C4D !important; }
.health-card-yellow { background: #2D230E !important; color: #F7D78C !important; box-shadow: 0 0 0 1px #634A17 !important; border-left: 3.5px solid #EAB348 !important; }
.health-card-green { background: #112B21 !important; color: #8AEBC2 !important; box-shadow: 0 0 0 1px #1E5640 !important; border-left: 3.5px solid #4ADE9F !important; }
.ui-tbl-wrap { background: #1C201E !important; box-shadow: 0 0 0 1px #2C322F !important; }
.ui-tbl th { background: #161918 !important; color: #B5B4AC !important; border-bottom-color: #2C322F !important; }
.ui-tbl td { background: #1C201E !important; color: #F2F1ED !important; border-bottom-color: #242A27 !important; }
.ui-tbl tbody tr:hover td { background: #242A27 !important; }
/* Upgraded Components, Uploaders & Toasts Carbon Studio */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] { background: #1C201E !important; border-color: #3D4541 !important; color: #E3E2DC !important; }
[data-testid="stToast"] { background: #242A27 !important; border: 1px solid #1F5452 !important; color: #F2F1ED !important; }
.ux-item-card, .ux-prog-wrap, .ux-gate-item { background: #1C201E !important; box-shadow: 0 0 0 1px #2C322F !important; color: #F2F1ED !important; }
.ux-item-card:hover { box-shadow: 0 0 0 1px #34B8AE !important; }
.ux-item-title, .ux-prog-lbl, .ux-gate-name { color: #F2F1ED !important; }
.ux-prog-val { color: #34B8AE !important; }
.ux-item-sub, .ux-prog-sub, .ux-gate-det { color: #B5B4AC !important; }
.ux-prog-track { background: #111312 !important; box-shadow: 0 0 0 1px #2C322F; }
.ux-badge-navy, .ux-badge-blue { background: #122D2C !important; color: #34B8AE !important; box-shadow: 0 0 0 1px #1F5452 !important; }
.ux-badge-green { background: #112B21 !important; color: #4ADE9F !important; box-shadow: 0 0 0 1px #1E5640 !important; }
.ux-badge-amber { background: #2D230E !important; color: #EAB348 !important; box-shadow: 0 0 0 1px #634A17 !important; }
.ux-badge-danger { background: #2F1914 !important; color: #EE6C4D !important; box-shadow: 0 0 0 1px #6E2F20 !important; }
.ux-badge-slate { background: #242A27 !important; color: #B5B4AC !important; box-shadow: 0 0 0 1px #3D4541 !important; }
.ux-eq-pill { background: #242A27 !important; color: #E3E2DC !important; box-shadow: 0 0 0 1px #3D4541 !important; }
.ux-qr-box { background: #FFFFFF !important; box-shadow: 0 0 0 1px #3D4541 !important; }
.ux-qr-url { color: #4E534F !important; }
.ux-pulse-card { background: #1C201E !important; box-shadow: 0 0 0 1px #2C322F !important; color: #F2F1ED !important; }
.ux-pulse-title { color: #B5B4AC !important; }
.ux-floor-card { background: #1C201E !important; box-shadow: 0 0 0 1px #2C322F !important; }
.ux-floor-card.active { background: #122D2C !important; box-shadow: 0 0 0 1px #1F5452 !important; border-left: 3.5px solid #34B8AE !important; }
.ux-floor-name { color: #F2F1ED !important; }
.ux-floor-meta { color: #B5B4AC !important; }
.ux-floor-bar { background: #111312 !important; }
.ux-floor-bar-fill { background: #34B8AE !important; }
.ux-mbar-head { color: #F2F1ED !important; }
.ux-mbar-head span:last-child { color: #B5B4AC !important; }
.ux-mbar-track { background: #111312 !important; box-shadow: 0 0 0 1px #2C322F; }
::-webkit-scrollbar-track { background: #111312 !important; }
::-webkit-scrollbar-thumb { background: #3D4541 !important; }
::-webkit-scrollbar-thumb:hover { background: #34B8AE !important; }
</style>"""


DEFAULT_LIGHT_TINT: str = "Limestone Studio"

# Single source of truth for Drafting Studio Precision semantic KPI & status colors
SEMANTIC_COLORS: dict[str, str] = {
    "primary": "#0B6E6E",
    "success": "#1E7A56",
    "warning": "#9A6300",
    "danger": "#C24124",
    "neutral": "#626763",
    "ink": "#181A19",
    "slate": "#235669",
}
LIGHT_SURFACE_TINTS: tuple[str, ...] = ("Limestone Studio",)
# Drafting Studio Precision Light palette: (page_bg, sidebar_bg, surface_bg, border_col, grid_line, frame_grad)
_LIGHT_TINT_SPECS: dict[str, tuple[str, str, str, str, str, str]] = {
    "Limestone Studio": (
        "#F2F1ED", "#EAE8E2", "#FBFAF8", "#D5D2C8", "#E6E4DD",
        "#EAE8E2",
    ),
}


def get_light_tint_spec(light_tint: str = DEFAULT_LIGHT_TINT) -> dict[str, str]:
    """Return the Cloud Frost Light Mode palette tokens."""
    page_bg, sidebar_bg, surface_bg, border_col, grid_line, frame_grad = _LIGHT_TINT_SPECS[DEFAULT_LIGHT_TINT]
    return {
        "name": DEFAULT_LIGHT_TINT,
        "page_bg": page_bg,
        "sidebar_bg": sidebar_bg,
        "surface_bg": surface_bg,
        "border_col": border_col,
        "grid_line": grid_line,
        "frame_grad": frame_grad,
    }


def get_admin_css(dark_mode: bool = False, light_tint: str = DEFAULT_LIGHT_TINT) -> str:
    """Return Cloud Frost Light Mode CSS, or Light + Midnight Navy Dark Mode CSS."""
    if dark_mode:
        return f"{ADMIN_FRIENDLY_CSS}\n{_DARK_MODE_CSS}"
    return ADMIN_FRIENDLY_CSS


def render_kpi_strip_html(items: list[tuple[str, Any, str | None]]) -> str:
    """Render a sleek single-row KPI chip strip with optional color dots."""
    chips: list[str] = []
    for label, val, dot in items:
        dot_html = f"<span class='kpi-dot' style='background:{html.escape(dot)};'></span>" if dot else ""
        chips.append(
            f"<div class='kpi-chip'><span class='kpi-chip-lbl'>{dot_html}{html.escape(str(label))}</span>"
            f"<span class='kpi-chip-val'>{html.escape(str(val))}</span></div>"
        )
    return f"<div class='kpi-strip'>{''.join(chips)}</div>"


def render_html_table(df: pd.DataFrame, *, max_rows: int = 100) -> str:
    """Render a clean light/dark-native HTML table from a pandas DataFrame."""
    if df.empty:
        return ""
    cols = list(df.columns)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body_rows: list[str] = []
    for _, row in df.head(max_rows).iterrows():
        cells = "".join(f"<td>{html.escape(str(row[c]))}</td>" for c in cols)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<div class='ui-tbl-wrap'><table class='ui-tbl'><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"


def render_badge_html(label: str, tone: str = "navy") -> str:
    """Render a compact status pill badge."""
    safe_tone = tone if tone in ("navy", "blue", "green", "amber", "danger", "slate") else "navy"
    return f"<span class='ux-badge ux-badge-{safe_tone}'>{html.escape(str(label))}</span>"


def render_action_card_html(title: str, subtitle: str, *, badge: str = "", badge_tone: str = "navy") -> str:
    """Render a clean elevated item card for search results, surgical fixes, or recommendations."""
    b_html = render_badge_html(badge, badge_tone) if badge else ""
    return (
        "<div class='ux-item-card'>"
        f"<div><div class='ux-item-title'>{html.escape(str(title))}</div>"
        f"<div class='ux-item-sub'>{html.escape(str(subtitle))}</div></div>"
        f"{b_html}</div>"
    )


def render_progress_bar_html(label: str, pct: float, *, subtitle: str = "", tone: str = "navy") -> str:
    """Render a visual progress meter bar for readiness, degree progress, or workload equity."""
    clamped = max(0.0, min(100.0, float(pct)))
    fills = {
        "green": "#1E7A56",
        "amber": "#9A6300",
        "danger": "#C24124",
        "navy": "#0B6E6E",
    }
    fill = fills.get(tone, fills["navy"])
    sub_html = f"<div class='ux-prog-sub'>{html.escape(subtitle)}</div>" if subtitle else ""
    return (
        "<div class='ux-prog-wrap'>"
        f"<div class='ux-prog-head'><span class='ux-prog-lbl'>{html.escape(str(label))}</span>"
        f"<span class='ux-prog-val'>{clamped:.1f}%</span></div>"
        f"<div class='ux-prog-track'><div class='ux-prog-fill' style='width:{clamped:.1f}%;background:{fill};'></div></div>"
        f"{sub_html}</div>"
    )


def render_readiness_gates_html(readiness: dict[str, Any]) -> str:
    """Render the 8-gate institutional publish readiness checklist as a responsive multi-column grid."""
    items: list[str] = []
    for ch in readiness.get("checks", []):
        cls = "ux-gate-pass" if ch["passed"] else ("ux-gate-fail-crit" if ch["critical"] else "ux-gate-fail-adv")
        badge = render_badge_html("PASS" if ch["passed"] else ("CRITICAL" if ch["critical"] else "ADVISORY"), "green" if ch["passed"] else ("danger" if ch["critical"] else "amber"))
        items.append(
            f"<div class='ux-gate-item {cls}'><span class='ux-gate-dot'></span>"
            f"<div style='flex:1;'><div class='ux-gate-name'>{html.escape(str(ch['gate']))} {badge}</div>"
            f"<div class='ux-gate-det'>{html.escape(str(ch['detail']))}</div></div></div>"
        )
    return f"<div class='ux-gate-grid'>{''.join(items)}</div>"


def render_readiness_gauge_svg(
    score: float,
    status_label: str,
    passed: int,
    total: int,
    *,
    dark_mode: bool = False,
) -> str:
    """Render an executive circular SVG readiness gauge card (Limestone Studio & Carbon Studio native)."""
    clamped = max(0.0, min(100.0, float(score)))
    radius = 40.0
    circ = 2.0 * 3.14159265 * radius
    offset = circ * (1.0 - clamped / 100.0)
    stroke = ("#4ADE9F" if dark_mode else "#1E7A56") if clamped >= 85.0 else (("#EAB348" if dark_mode else "#9A6300") if clamped >= 60.0 else ("#EE6C4D" if dark_mode else "#C24124"))
    track = "#2C322F" if dark_mode else "#E6E4DD"
    txt_main = "#F2F1ED" if dark_mode else "#181A19"
    txt_sub = "#B5B4AC" if dark_mode else "#4E534F"
    return (
        "<div class='ux-pulse-card' style='display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px 14px;'>"
        "<svg width='84' height='84' viewBox='0 0 100 100' style='flex-shrink:0;' role='img' aria-label='Publish Readiness Gauge'>"
        f"<circle cx='50' cy='50' r='{radius:.1f}' fill='none' stroke='{track}' stroke-width='8'/>"
        f"<circle cx='50' cy='50' r='{radius:.1f}' fill='none' stroke='{stroke}' stroke-width='8' stroke-linecap='round' "
        f"stroke-dasharray='{circ:.2f}' stroke-dashoffset='{offset:.2f}' transform='rotate(-90 50 50)'/>"
        f"<text x='50' y='55' text-anchor='middle' font-size='20' font-weight='600' fill='{txt_main}' font-family='Geist Mono,JetBrains Mono,monospace'>{clamped:.0f}%</text>"
        "</svg>"
        "<div style='flex:1 1 135px;min-width:135px;'>"
        "<div class='ux-pulse-title' style='margin-bottom:4px;'>Publish Readiness</div>"
        f"<div style='font-size:13.5px;font-weight:600;color:{txt_main};line-height:1.3;'>{html.escape(str(status_label))}</div>"
        f"<div style='font-size:12px;color:{txt_sub};margin-top:4px;'>{int(passed)} of {int(total)} institutional gates passed</div>"
        "</div></div>"
    )


def render_mini_bar_list_html(
    title: str,
    items: list[tuple[str, float, str, str]],
) -> str:
    """Render a compact card of horizontal progress bars: items = [(label, pct, value_text, hex_color)]."""
    rows: list[str] = []
    for label, pct, val_txt, color in items[:6]:
        w = max(2.0, min(100.0, float(pct)))
        rows.append(
            "<div class='ux-mbar-row'>"
            f"<div class='ux-mbar-head'><span>{html.escape(str(label))}</span><span>{html.escape(str(val_txt))}</span></div>"
            f"<div class='ux-mbar-track'><div class='ux-mbar-fill' style='width:{w:.1f}%;background:{html.escape(str(color))};'></div></div>"
            "</div>"
        )
    body = "".join(rows) if rows else "<div style='font-size:12.5px;opacity:0.75;'>No data yet.</div>"
    return f"<div class='ux-pulse-card'><div class='ux-pulse-title'>{html.escape(str(title))}</div>{body}</div>"


def plotly_theme_layout(dark_mode: bool = False, light_tint: str = DEFAULT_LIGHT_TINT) -> dict[str, Any]:
    """Return zero-chrome Plotly layout kwargs matching Limestone Studio Light or Carbon Studio Dark Mode."""
    if not dark_mode:
        spec = get_light_tint_spec(light_tint)
        return {
            "paper_bgcolor": spec["page_bg"],
            "plot_bgcolor": spec["surface_bg"],
            "hovermode": "x unified",
            "font": {"color": "#181A19", "family": "Geist, Plus Jakarta Sans, -apple-system, sans-serif"},
            "xaxis": {"showgrid": False, "zeroline": False, "tickfont": {"color": "#626763"}, "title_font": {"color": "#4E534F"}},
            "yaxis": {"gridcolor": "#E6E4DD", "zeroline": False, "tickfont": {"color": "#626763"}, "title_font": {"color": "#4E534F"}},
        }
    return {
        "paper_bgcolor": "#1C201E", "plot_bgcolor": "#111312",
        "hovermode": "x unified",
        "font": {"color": "#F2F1ED", "family": "Geist, Plus Jakarta Sans, -apple-system, sans-serif"},
        "legend": {"bgcolor": "rgba(28, 32, 30, 0.94)", "bordercolor": "#3D4541", "font": {"color": "#F2F1ED"}},
        "xaxis": {"showgrid": False, "zeroline": False, "gridcolor": "#2C322F", "tickfont": {"color": "#B5B4AC"}, "title_font": {"color": "#E3E2DC"}},
        "yaxis": {"gridcolor": "#2C322F", "zeroline": False, "tickfont": {"color": "#B5B4AC"}, "title_font": {"color": "#E3E2DC"}},
    }


def guided_action_for_category(category: str) -> dict[str, str]:
    """Return guided navigation metadata (label, section, submode) for an error category."""
    return dict(_GUIDED_ACTIONS_BY_CATEGORY.get(category, _DEFAULT_GUIDED_ACTION))


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _catalog_entry(category: str, severity: str) -> dict[str, str]:
    if category in PLAIN_ERROR_CATALOG:
        return PLAIN_ERROR_CATALOG[category]
    return {
        "title": category.replace("_", " ").strip().title() or "Schedule Issue",
        "severity_label": URGENT_SEVERITY_LABEL if severity == "hard" else ADVISORY_SEVERITY_LABEL,
        "how_to_fix": "Review this item and adjust the assigned room, time, teacher, or roster.",
    }


def format_hour_12h(hour: int) -> str:
    """Convert a 24-hour integer (e.g. 8..18) to a 12-hour clock label."""
    normalized = int(hour) % 24
    return f"{normalized % 12 or 12}:00 {'AM' if normalized < 12 else 'PM'}"


def format_time_range_12h(start_hour: int, end_hour: int) -> str:
    """Format a start/end hour pair as a readable 12-hour range."""
    return f"{format_hour_12h(start_hour)} - {format_hour_12h(end_hour)}"


def format_section_friendly(
    sec: Section, course_by_id: dict[str, Course], room_by_id: dict[str, Room], instructor_by_id: dict[str, Instructor],
) -> str:
    """Format a class section into a plain-English single-line label."""
    course, room = course_by_id.get(sec.course_id), room_by_id.get(sec.room_id)
    inst = instructor_by_id.get(sec.instructor_id) if sec.instructor_id else None
    course_lbl = f"{sec.course_id} {course.name}" if course else sec.course_id
    room_lbl = f"Room {room.room_id}" if room else f"Room {sec.room_id}"
    seats_lbl = f"({len(sec.student_ids)}/{room.capacity})" if room else f"({len(sec.student_ids)})"
    teacher_lbl = inst.name if (inst and inst.is_active) else "NEEDS TEACHER"
    return f"{'[LOCKED] ' if sec.is_pinned else ''}{course_lbl} | {sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)} | {room_lbl} | {teacher_lbl} {seats_lbl}"


def format_student_friendly(student: Student) -> str:
    """Format a student record for plain-English dropdowns and tables."""
    return f"{student.student_id} | Year {student.year_level} | {'Irregular' if student.is_irregular else 'Regular'} | {'DROPPED' if student.is_dropped else 'Active'}"


def format_instructor_friendly(inst: Instructor, class_count: int = 0) -> str:
    """Format a teacher record with load and active/laid-off status."""
    return f"{inst.name} ({inst.department}) — {_plural(int(class_count), 'class', 'classes')} [{'Active' if inst.is_active else 'LAID OFF'}]"


def format_room_friendly(room: Room) -> str:
    """Format a room record with building, floor, type, and seating capacity."""
    return f"{room.room_id} ({room.building}, Floor {room.floor}, {'Lab' if room.is_lab else 'Classroom'}, Seats {room.capacity})"


def format_risk_band(risk_score: float) -> str:
    """Map a 0..1 risk probability score to a plain-English priority label."""
    score = float(risk_score)
    return "High Priority (Check Soon)" if score >= 0.65 else ("Watch" if score >= 0.40 else "Low Risk")


def build_schedule_health_banner(schedule: SemesterSchedule) -> dict[str, Any]:
    """Compute traffic-light status and plain-English guidance for a semester schedule."""
    errors = check_schedule(schedule)
    urgent = sum(1 for err in errors if err.severity == "hard")
    advisory = len(errors) - urgent

    grouped = Counter((0 if err.severity == "hard" else 1, err.category) for err in errors)
    sorted_groups = sorted(
        grouped.items(),
        key=lambda item: (item[0][0], -item[1], _catalog_entry(item[0][1], "hard" if item[0][0] == 0 else "soft")["title"]),
    )
    issue_bullets = [
        f"{_plural(count, *_CATEGORY_COUNT_NOUNS.get(cat, ('issue', 'issues')))}: {_catalog_entry(cat, 'hard' if rank == 0 else 'soft')['title']}"
        for (rank, cat), count in sorted_groups
    ]

    if urgent > 0:
        extra = f", plus {_plural(advisory, 'minor comfort warning')}" if advisory else ""
        level, headline = "red", f"Action Needed: {urgent} Urgent Schedule {'Problem' if urgent == 1 else 'Problems'}"
        summary = f"There {'is' if urgent == 1 else 'are'} {_plural(urgent, 'urgent problem')} to fix before publishing{extra}."
        action = "Click 'Fix All Problems' above to automatically resolve all urgent issues safely."
    elif advisory > 0:
        level, headline = "yellow", f"Almost Ready: {advisory} Minor Comfort {'Warning' if advisory == 1 else 'Warnings'}"
        summary = f"All urgent conflicts are cleared, with {_plural(advisory, 'minor comfort warning')} you can optionally improve."
        action = "You can publish as-is, or click 'Fix All Problems' above to improve student comfort."
    else:
        level, headline = "green", "All Clear: Schedule Ready to Publish"
        summary = "Every class has an active teacher, a suitable room, and a conflict-free roster with zero comfort warnings."
        action = "Your schedule is ready to share with teachers and students."

    guided_actions = [
        {"category": cat, "title": _catalog_entry(cat, "hard")["title"], "count": count, **guided_action_for_category(cat)}
        for (rank, cat), count in sorted_groups if rank == 0
    ][:3]

    return {
        "level": level, "headline": headline, "summary": summary,
        "issue_bullets": issue_bullets, "recommended_action": action,
        "urgent_count": urgent, "advisory_count": advisory,
        "guided_actions": guided_actions,
    }


def build_plain_errors_dataframe(schedule: SemesterSchedule) -> pd.DataFrame:
    """Return all detected schedule issues in a plain-English, urgency-sorted DataFrame."""
    errors = check_schedule(schedule)
    if not errors:
        return pd.DataFrame(columns=PLAIN_ERROR_COLUMNS)

    rooms = {r.room_id for r in schedule.rooms}
    instructors = {i.instructor_id: i for i in schedule.instructors}
    students = {s.student_id for s in schedule.students}
    sections = {s.section_id: s for s in schedule.sections}

    ranked: list[tuple[int, str, str, str, dict[str, str]]] = []
    for err in errors:
        entry, eid = _catalog_entry(err.category, err.severity), err.entity_id
        affected = (
            f"{instructors[eid].name} ({eid})" if eid in instructors else
            f"Room {eid}" if eid in rooms else
            f"Student {eid}" if eid in students else
            f"{sections[eid].course_id} ({eid})" if eid in sections else eid
        )
        classes_str = ", ".join(f"{sections[sid].course_id} ({sid})" if sid in sections else sid for sid in err.section_ids)
        row = {
            "Urgency": entry["severity_label"], "Problem": entry["title"], "Affected": affected,
            "Classes": classes_str, "What Happened": err.details, "How to Fix": entry["how_to_fix"],
        }
        ranked.append((0 if err.severity == "hard" else 1, entry["title"], affected, classes_str, row))

    ranked.sort(key=lambda item: item[:4])
    return pd.DataFrame([item[4] for item in ranked], columns=PLAIN_ERROR_COLUMNS)


def format_clean_summary_message(
    before_hard: int, after_hard: int, before_soft: int, after_soft: int,
    moved_count: int, reassigned_count: int, dropped_count: int, unstaffable_count: int,
) -> str:
    """Build a warm, plain-English summary of automatic schedule repair results."""
    actions = [
        text for count, text in (
            (moved_count, f"moved {_plural(moved_count, 'class', 'classes')} to better rooms or times"),
            (reassigned_count, f"assigned active replacement teachers to {_plural(reassigned_count, 'class', 'classes')}"),
            (dropped_count, f"removed {_plural(dropped_count, 'dropped student enrollment')}"),
        ) if count > 0
    ]
    if not actions:
        action_msg = "Automatic repair reviewed the schedule and no class moves were needed."
    else:
        joined = actions[0] if len(actions) == 1 else (
            f"{actions[0]} and {actions[1]}" if len(actions) == 2 else f"{', '.join(actions[:-1])}, and {actions[-1]}"
        )
        action_msg = f"Automatic repair {joined}."

    metrics_msg = f"Urgent problems went from {before_hard} to {after_hard}, and minor comfort warnings went from {before_soft} to {after_soft}."
    if unstaffable_count > 0:
        phrase = "1 class still needs" if unstaffable_count == 1 else f"{unstaffable_count} classes still need"
        closing = f"Heads up: {phrase} a new teacher hired because all teachers are currently laid off or unavailable."
    elif after_hard == 0:
        closing = "All urgent schedule problems are resolved and your schedule is ready to review."
    else:
        closing = f"Please review the remaining {_plural(after_hard, 'urgent problem')} in the list below."
    return f"{action_msg} {metrics_msg} {closing}"

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pandas as pd

from src.admin_ux import (
    ADMIN_FRIENDLY_CSS,
    PLAIN_ERROR_CATALOG,
    PLAIN_METRIC_LABELS,
    build_plain_errors_dataframe,
    build_schedule_health_banner,
    format_clean_summary_message,
    format_hour_12h,
    format_instructor_friendly,
    format_risk_band,
    format_room_friendly,
    format_section_friendly,
    format_student_friendly,
    format_time_range_12h,
    get_admin_css,
    plotly_theme_layout,
)
from src.models import (
    Course,
    DISRUPTION_HARD_ERROR_TYPES,
    HARD_ERROR_TYPES,
    Instructor,
    Room,
    SOFT_ERROR_TYPES,
    Section,
    SemesterSchedule,
    Student,
)


def _make_clean_schedule() -> SemesterSchedule:
    return SemesterSchedule(
        semester_id=1,
        courses=[
            Course(
                course_id="CS101",
                name="Intro to Programming",
                units=3,
                requires_lab=False,
                prereqs=[],
                year_level=1,
            ),
            Course(
                course_id="CS102L",
                name="Programming Lab",
                units=3,
                requires_lab=True,
                prereqs=[],
                year_level=1,
            ),
        ],
        rooms=[
            Room(
                room_id="A101",
                building="Bldg-A",
                x=10.0,
                y=10.0,
                capacity=30,
                is_lab=False,
                floor=1,
            ),
            Room(
                room_id="A-LAB1",
                building="Bldg-A",
                x=20.0,
                y=10.0,
                capacity=30,
                is_lab=True,
                floor=1,
            ),
        ],
        instructors=[
            Instructor(
                instructor_id="INST-01",
                name="Prof. Santos",
                department="CS",
                is_active=True,
            ),
            Instructor(
                instructor_id="INST-02",
                name="Prof. Reyes",
                department="CS",
                is_active=True,
            ),
        ],
        students=[
            Student(
                student_id="S-001",
                is_irregular=False,
                year_level=1,
                completed_courses=[],
                block_id="B1",
                is_dropped=False,
            ),
        ],
        sections=[
            Section(
                section_id="SEC-1",
                course_id="CS101",
                instructor_id="INST-01",
                room_id="A101",
                day="Mon",
                start_hour=9,
                end_hour=11,
                student_ids=["S-001"],
            ),
            Section(
                section_id="SEC-2",
                course_id="CS102L",
                instructor_id="INST-02",
                room_id="A-LAB1",
                day="Mon",
                start_hour=11,
                end_hour=13,
                student_ids=["S-001"],
            ),
        ],
        student_outcomes={"S-001": 1},
    )


def _make_soft_only_schedule() -> SemesterSchedule:
    schedule = _make_clean_schedule()
    # Move SEC-2 from 11-13 to 15-17 -> 4-hour empty gap (>= MAX_GAP_HOURS=3), 0 hard errors.
    schedule.sections[1].start_hour = 15
    schedule.sections[1].end_hour = 17
    return schedule


def _make_dirty_schedule() -> SemesterSchedule:
    schedule = _make_soft_only_schedule()
    # Add two urgent problems: inactive instructor on SEC-1 + lab class in non-lab room on SEC-2.
    schedule.instructors[0].is_active = False
    schedule.sections[1].room_id = "A101"
    return schedule


def test_plain_error_catalog_covers_all_11_categories_without_snake_case() -> None:
    expected_categories = set(
        HARD_ERROR_TYPES + SOFT_ERROR_TYPES + DISRUPTION_HARD_ERROR_TYPES
    )
    assert len(expected_categories) == 11
    assert set(PLAIN_ERROR_CATALOG.keys()) == expected_categories

    for cat in HARD_ERROR_TYPES + DISRUPTION_HARD_ERROR_TYPES:
        entry = PLAIN_ERROR_CATALOG[cat]
        assert entry["severity_label"] == "Urgent (Must Fix)"
        assert "_" not in entry["title"]
        assert "_" not in entry["severity_label"]
        assert entry["title"].strip()
        assert entry["how_to_fix"].strip()

    for cat in SOFT_ERROR_TYPES:
        entry = PLAIN_ERROR_CATALOG[cat]
        assert entry["severity_label"] == "Advisory (Comfort)"
        assert "_" not in entry["title"]
        assert "_" not in entry["severity_label"]
        assert entry["title"].strip()
        assert entry["how_to_fix"].strip()

    expected_metric_keys = {
        "hard_error_count",
        "soft_error_count",
        "avg_gap_hours",
        "overloaded_student_days",
        "far_back_to_back_count",
        "room_utilization",
    }
    assert set(PLAIN_METRIC_LABELS.keys()) == expected_metric_keys
    for label in PLAIN_METRIC_LABELS.values():
        assert "_" not in label
        assert label.strip()


def test_time_and_entity_formatters() -> None:
    assert format_hour_12h(8) == "8:00 AM"
    assert format_hour_12h(12) == "12:00 PM"
    assert format_hour_12h(13) == "1:00 PM"
    assert format_hour_12h(18) == "6:00 PM"
    assert format_time_range_12h(9, 11) == "9:00 AM - 11:00 AM"
    assert format_time_range_12h(12, 14) == "12:00 PM - 2:00 PM"

    course = Course("CS101", "Intro to Programming", 3, False, [], 1)
    room = Room("A101", "Bldg-A", 10.0, 10.0, 30, False, floor=1)
    lab_room = Room("R-A101", "Bldg-A", 15.0, 10.0, 35, True, floor=1)
    active_inst = Instructor("I-1", "Prof. Santos", "CS", is_active=True)
    laid_off_inst = Instructor("I-2", "Prof. Cruz", "Math", is_active=False)

    sec_normal = Section(
        section_id="SEC-1",
        course_id="CS101",
        instructor_id="I-1",
        room_id="A101",
        day="Mon",
        start_hour=9,
        end_hour=11,
        student_ids=[f"S-{i}" for i in range(25)],
        is_pinned=False,
    )
    assert (
        format_section_friendly(
            sec_normal,
            {"CS101": course},
            {"A101": room},
            {"I-1": active_inst, "I-2": laid_off_inst},
        )
        == "CS101 Intro to Programming | Mon 9:00 AM - 11:00 AM | Room A101 | Prof. Santos (25/30)"
    )

    sec_pinned = Section(
        section_id="SEC-2",
        course_id="CS101",
        instructor_id="I-1",
        room_id="A101",
        day="Mon",
        start_hour=9,
        end_hour=11,
        student_ids=["S-1"],
        is_pinned=True,
    )
    pinned_text = format_section_friendly(
        sec_pinned,
        {"CS101": course},
        {"A101": room},
        {"I-1": active_inst},
    )
    assert pinned_text.startswith("[LOCKED] ")
    assert "Prof. Santos (1/30)" in pinned_text

    sec_laid_off = Section(
        section_id="SEC-3",
        course_id="CS101",
        instructor_id="I-2",
        room_id="A101",
        day="Tue",
        start_hour=13,
        end_hour=15,
        student_ids=["S-1", "S-2"],
        is_pinned=False,
    )
    laid_off_text = format_section_friendly(
        sec_laid_off,
        {"CS101": course},
        {"A101": room},
        {"I-2": laid_off_inst},
    )
    assert "NEEDS TEACHER" in laid_off_text
    assert "Tue 1:00 PM - 3:00 PM" in laid_off_text

    regular_student = Student("S-010", False, 1, [], "B1", is_dropped=False)
    irregular_student = Student("S-042", True, 2, ["CS101"], None, is_dropped=False)
    dropped_student = Student("S-019", False, 1, [], "B1", is_dropped=True)
    assert format_student_friendly(regular_student) == "S-010 | Year 1 | Regular | Active"
    assert format_student_friendly(irregular_student) == "S-042 | Year 2 | Irregular | Active"
    assert format_student_friendly(dropped_student) == "S-019 | Year 1 | Regular | DROPPED"

    assert format_instructor_friendly(active_inst, 4) == "Prof. Santos (CS) — 4 classes [Active]"
    assert format_instructor_friendly(active_inst, 1) == "Prof. Santos (CS) — 1 class [Active]"
    assert format_instructor_friendly(laid_off_inst, 2) == "Prof. Cruz (Math) — 2 classes [LAID OFF]"

    assert format_room_friendly(lab_room) == "R-A101 (Bldg-A, Floor 1, Lab, Seats 35)"
    assert format_room_friendly(room) == "A101 (Bldg-A, Floor 1, Classroom, Seats 30)"

    assert format_risk_band(0.82) == "High Priority (Check Soon)"
    assert format_risk_band(0.65) == "High Priority (Check Soon)"
    assert format_risk_band(0.50) == "Watch"
    assert format_risk_band(0.40) == "Watch"
    assert format_risk_band(0.15) == "Low Risk"


def test_build_schedule_health_banner_red_yellow_green() -> None:
    dirty = _make_dirty_schedule()
    red = build_schedule_health_banner(dirty)
    assert red["level"] == "red"
    assert red["urgent_count"] == 2
    assert red["advisory_count"] == 1
    assert "Action Needed" in red["headline"]
    assert len(red["issue_bullets"]) == 3
    assert "Class Has No Active Teacher" in red["issue_bullets"][0]
    assert "Long Empty Wait Between Classes" in red["issue_bullets"][-1]
    assert "Fix All Problems Automatically" in red["recommended_action"]

    soft_only = _make_soft_only_schedule()
    yellow = build_schedule_health_banner(soft_only)
    assert yellow["level"] == "yellow"
    assert yellow["urgent_count"] == 0
    assert yellow["advisory_count"] == 1
    assert "Almost Ready" in yellow["headline"]
    assert yellow["issue_bullets"] == ["1 student warning: Long Empty Wait Between Classes"]

    clean = _make_clean_schedule()
    green = build_schedule_health_banner(clean)
    assert green["level"] == "green"
    assert green["urgent_count"] == 0
    assert green["advisory_count"] == 0
    assert "All Clear" in green["headline"]
    assert green["issue_bullets"] == []


def test_build_plain_errors_dataframe_columns_sorting_and_plain_english() -> None:
    dirty = _make_dirty_schedule()
    df = build_plain_errors_dataframe(dirty)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == [
        "Urgency",
        "Problem",
        "Affected",
        "Classes",
        "What Happened",
        "How to Fix",
    ]
    assert len(df) == 3

    # Urgent problems must appear ahead of Advisory warnings.
    urgencies = list(df["Urgency"])
    assert urgencies[:2] == ["Urgent (Must Fix)", "Urgent (Must Fix)"]
    assert urgencies[2] == "Advisory (Comfort)"

    for val in list(df["Urgency"]) + list(df["Problem"]):
        assert "_" not in val

    clean_df = build_plain_errors_dataframe(_make_clean_schedule())
    assert clean_df.empty
    assert list(clean_df.columns) == [
        "Urgency",
        "Problem",
        "Affected",
        "Classes",
        "What Happened",
        "How to Fix",
    ]


def test_format_clean_summary_message_recovery_and_unstaffable_warning() -> None:
    full_recovery = format_clean_summary_message(
        before_hard=8,
        after_hard=0,
        before_soft=5,
        after_soft=1,
        moved_count=4,
        reassigned_count=2,
        dropped_count=3,
        unstaffable_count=0,
    )
    assert "moved 4 classes" in full_recovery
    assert "assigned active replacement teachers to 2 classes" in full_recovery
    assert "removed 3 dropped student enrollments" in full_recovery
    assert "from 8 to 0" in full_recovery
    assert "All urgent schedule problems are resolved" in full_recovery

    unstaffable = format_clean_summary_message(
        before_hard=3,
        after_hard=2,
        before_soft=1,
        after_soft=1,
        moved_count=1,
        reassigned_count=0,
        dropped_count=0,
        unstaffable_count=2,
    )
    assert "2 classes still need a new teacher hired" in unstaffable
    assert "laid off" in unstaffable


def test_admin_ux_css_and_pure_import_without_streamlit() -> None:
    assert "font-size: 16px" in ADMIN_FRIENDLY_CSS
    assert "min-height: 44px" in ADMIN_FRIENDLY_CSS
    for cls_name in (
        ".health-card-red",
        ".health-card-yellow",
        ".health-card-green",
        ".tab-guide-box",
    ):
        assert cls_name in ADMIN_FRIENDLY_CSS

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.admin_ux; assert 'streamlit' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_navy_palette_dark_mode_css_and_plotly_theme_layout() -> None:
    light_css = get_admin_css(False)
    assert light_css == ADMIN_FRIENDLY_CSS
    assert "border-bottom: 4px solid #3B679E" in light_css
    assert "background: #EBF1F8" in light_css
    assert "#D6E4F2" in light_css

    primary_lines = [line for line in light_css.splitlines() if 'kind="primary"' in line]
    assert primary_lines
    assert any("#1B365D" in line for line in primary_lines)
    assert any("#2B5082" in line for line in primary_lines)
    assert all("#B91C1C" not in line for line in primary_lines)

    red_lines = [line for line in light_css.splitlines() if "#B91C1C" in line]
    assert len(red_lines) == 2
    assert all((".pill-red" in line or ".health-card-red" in line) for line in red_lines)

    dark_css = get_admin_css(True)
    assert dark_css.startswith(ADMIN_FRIENDLY_CSS)
    for token in ("#0B1526", "#13233D", "#60A5FA", "#1D3557", "#3B679E", "#4A7AB5", "#2A1215", "#2B210E", "#0D2818"):
        assert token in dark_css

    light_layout = plotly_theme_layout(False)
    assert light_layout == {
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"color": "#0F172A"},
    }

    dark_layout = plotly_theme_layout(True)
    assert dark_layout["paper_bgcolor"] == "#13233D"
    assert dark_layout["plot_bgcolor"] == "#0B1526"
    assert dark_layout["font"]["color"] == "#F8FAFC"
    assert dark_layout["legend"]["bordercolor"] == "#334E73"
    assert dark_layout["xaxis"]["gridcolor"] == "#233B5E"
    assert dark_layout["yaxis"]["gridcolor"] == "#233B5E"

    warm_css = get_admin_css(False, "Warm Paper")
    assert "#FAF7F2" in warm_css and "#F3EDE2" in warm_css and "#DDD5C7" in warm_css
    assert plotly_theme_layout(False, "Warm Paper")["paper_bgcolor"] == "#FAF7F2"

    ice_css = get_admin_css(False, "Soft Ice-Navy")
    assert "#F2F6FB" in ice_css and "#E6EEF8" in ice_css and "#C8D8EC" in ice_css
    assert plotly_theme_layout(False, "Soft Ice-Navy")["paper_bgcolor"] == "#F2F6FB"


def test_floorplan_canvas_accessibility_enhancements() -> None:
    html_path = Path("src") / "components" / "floorplan_canvas" / "index.html"
    content = html_path.read_text(encoding="utf-8")

    assert "font-size: 13.5px;" in content
    assert "width: 16px;" in content
    assert "height: 16px;" in content
    assert (
        "Tip: Click a room to edit it, drag to move, or drag the blue corner to resize"
        in content
    )
    assert "Math.max(2.6, Math.min(4.0, Math.min(w, h) * 0.36))" in content
    assert "font-size: 12.5px;" in content
    assert "optimisticCommit" in content
    assert "ResizeObserver" in content

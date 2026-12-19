from __future__ import annotations

from pathlib import Path

from src.checker import (
    ALL_ERROR_TYPES,
    DetectedError,
    check_schedule,
    check_semesters,
    evaluate_against_ground_truth,
    summarize_schedule_metrics,
)
from src.generator import load_dataset
from src.models import (
    Course,
    DAYS,
    HARD_ERROR_TYPES,
    HOURS,
    Instructor,
    MAX_BACK_TO_BACK_DIST,
    MAX_DAILY_UNITS,
    MAX_GAP_HOURS,
    Room,
    SOFT_ERROR_TYPES,
    Section,
    SemesterSchedule,
    Student,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_schedule(
    sections: list[Section],
    *,
    semester_id: int = 1,
    students: list[Student] | None = None,
    rooms: list[Room] | None = None,
    courses: list[Course] | None = None,
    instructors: list[Instructor] | None = None,
) -> SemesterSchedule:
    default_courses = courses or [
        Course("C1", "Intro", 3, False, [], 1),
        Course("C2", "Lab Course", 3, True, [], 1),
        Course("C3", "Advanced", 3, False, ["C1"], 2),
        Course("C4", "Elective A", 3, False, [], 1),
        Course("C5", "Elective B", 3, False, [], 1),
    ]
    default_rooms = rooms or [
        Room("R-CLOSE-1", "Bldg-A", 0.0, 0.0, 30, False),
        Room("R-CLOSE-2", "Bldg-A", 50.0, 0.0, 30, False),
        Room("R-LAB", "Bldg-A", 10.0, 10.0, 30, True),
        Room("R-SMALL", "Bldg-A", 20.0, 0.0, 1, False),
        Room("R-FAR", "Bldg-C", 300.0, 0.0, 30, False),
    ]
    default_instructors = instructors or [
        Instructor("I1", "Prof. One", "CS"),
        Instructor("I2", "Prof. Two", "CS"),
        Instructor("I3", "Prof. Three", "CS"),
        Instructor("I4", "Prof. Four", "CS"),
    ]
    default_students = students or [
        Student("S1", False, 2, ["C1"], "Y2-B1"),
        Student("S2", False, 1, [], "Y1-B1"),
    ]
    return SemesterSchedule(
        semester_id=semester_id,
        courses=default_courses,
        rooms=default_rooms,
        instructors=default_instructors,
        students=default_students,
        sections=sections,
        student_outcomes={},
    )


def test_clean_semesters_have_zero_hard_errors() -> None:
    bundle = load_dataset(DATA_DIR)
    detected = check_semesters(bundle.clean_semesters)
    hard_errors = [err for err in detected if err.severity == "hard"]
    assert hard_errors == []


def test_dirty_semesters_hard_recall_is_100_percent() -> None:
    bundle = load_dataset(DATA_DIR)
    detected = check_semesters(bundle.dirty_semesters)
    report = evaluate_against_ground_truth(detected, bundle.ground_truth_errors)

    assert report["hard_recall"] == 1.0
    assert report["hard_precision"] == 1.0
    for cat in HARD_ERROR_TYPES:
        cat_metrics = report["per_category"][cat]
        assert cat_metrics["tp"] > 0
        assert cat_metrics["fn"] == 0
        assert cat_metrics["fp"] == 0
        assert cat_metrics["recall"] == 1.0
        assert cat_metrics["precision"] == 1.0


def test_dirty_semesters_all_nine_categories_evaluation() -> None:
    bundle = load_dataset(DATA_DIR)
    detected = check_semesters(bundle.dirty_semesters)
    report = evaluate_against_ground_truth(detected, bundle.ground_truth_errors)

    assert report["overall_recall"] == 1.0
    assert report["overall_precision"] >= 0.9
    assert report["overall_f1"] >= 0.9

    for cat in ALL_ERROR_TYPES:
        cat_metrics = report["per_category"][cat]
        assert cat_metrics["tp"] > 0
        assert cat_metrics["recall"] == 1.0
        assert 0.0 < cat_metrics["precision"] <= 1.0
        assert 0.0 < cat_metrics["f1"] <= 1.0


def test_detects_student_time_overlap() -> None:
    sched = _make_schedule(
        [
            Section("SEC-B", "C1", "I1", "R-CLOSE-1", "Mon", 9, 10, ["S1"]),
            Section("SEC-A", "C4", "I2", "R-CLOSE-2", "Mon", 9, 11, ["S1"]),
        ]
    )
    errs = check_schedule(sched)
    assert len(errs) == 1
    err = errs[0]
    assert err.severity == "hard"
    assert err.category == "student_time_overlap"
    assert err.entity_id == "S1"
    assert err.section_ids == ["SEC-A", "SEC-B"]


def test_detects_instructor_time_overlap() -> None:
    sched = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Tue", 10, 12, ["S1"]),
            Section("SEC-2", "C4", "I1", "R-CLOSE-2", "Tue", 11, 13, ["S2"]),
        ]
    )
    errs = check_schedule(sched)
    assert len(errs) == 1
    assert errs[0].severity == "hard"
    assert errs[0].category == "instructor_time_overlap"
    assert errs[0].entity_id == "I1"
    assert errs[0].section_ids == ["SEC-1", "SEC-2"]


def test_detects_room_time_overlap() -> None:
    sched = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Wed", 13, 14, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-CLOSE-1", "Wed", 13, 14, ["S2"]),
        ]
    )
    errs = check_schedule(sched)
    assert len(errs) == 1
    assert errs[0].severity == "hard"
    assert errs[0].category == "room_time_overlap"
    assert errs[0].entity_id == "R-CLOSE-1"
    assert errs[0].section_ids == ["SEC-1", "SEC-2"]


def test_detects_room_under_capacity() -> None:
    sched = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-SMALL", "Thu", 8, 9, ["S1", "S2"]),
        ]
    )
    errs = check_schedule(sched)
    assert len(errs) == 1
    assert errs[0].severity == "hard"
    assert errs[0].category == "room_under_capacity"
    assert errs[0].entity_id == "R-SMALL"
    assert errs[0].section_ids == ["SEC-1"]


def test_detects_lab_in_non_lab_room() -> None:
    sched = _make_schedule(
        [
            Section("SEC-LAB", "C2", "I1", "R-CLOSE-1", "Fri", 8, 10, ["S1"]),
        ]
    )
    errs = check_schedule(sched)
    assert len(errs) == 1
    assert errs[0].severity == "hard"
    assert errs[0].category == "lab_in_non_lab_room"
    assert errs[0].entity_id == "SEC-LAB"
    assert errs[0].section_ids == ["SEC-LAB"]


def test_detects_missing_prerequisite() -> None:
    sched = _make_schedule(
        [
            Section("SEC-ADV", "C3", "I1", "R-CLOSE-1", "Mon", 8, 9, ["S1", "S2"]),
        ]
    )
    errs = check_schedule(sched)
    assert len(errs) == 1
    assert errs[0].severity == "hard"
    assert errs[0].category == "missing_prerequisite"
    assert errs[0].entity_id == "S2"
    assert errs[0].section_ids == ["SEC-ADV"]


def test_detects_long_empty_gap_only_at_or_above_threshold() -> None:
    sched_short_gap = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Mon", 8, 9, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-CLOSE-2", "Mon", 9 + MAX_GAP_HOURS - 1, 12, ["S1"]),
        ]
    )
    assert check_schedule(sched_short_gap) == []

    sched_long_gap = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Mon", 8, 9, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-CLOSE-2", "Mon", 9 + MAX_GAP_HOURS, 13, ["S1"]),
        ]
    )
    errs = check_schedule(sched_long_gap)
    assert len(errs) == 1
    assert errs[0].severity == "soft"
    assert errs[0].category == "long_empty_gap"
    assert errs[0].entity_id == "S1"
    assert errs[0].section_ids == ["SEC-1", "SEC-2"]


def test_detects_far_apart_back_to_back() -> None:
    sched_close = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Tue", 9, 10, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-CLOSE-2", "Tue", 10, 11, ["S1"]),
        ]
    )
    assert check_schedule(sched_close) == []

    sched_far = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Tue", 9, 10, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-FAR", "Tue", 10, 11, ["S1"]),
        ]
    )
    assert sched_far.rooms[0].distance_to(sched_far.rooms[4]) > MAX_BACK_TO_BACK_DIST
    errs = check_schedule(sched_far)
    assert len(errs) == 1
    assert errs[0].severity == "soft"
    assert errs[0].category == "far_apart_back_to_back"
    assert errs[0].entity_id == "S1"
    assert errs[0].section_ids == ["SEC-1", "SEC-2"]


def test_detects_excessive_daily_units() -> None:
    assert MAX_DAILY_UNITS == 9
    sched_ok = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Wed", 8, 9, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-CLOSE-2", "Wed", 9, 10, ["S1"]),
            Section("SEC-3", "C5", "I3", "R-CLOSE-1", "Wed", 10, 11, ["S1"]),
        ]
    )
    assert check_schedule(sched_ok) == []

    sched_overloaded = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Wed", 8, 9, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-CLOSE-2", "Wed", 9, 10, ["S1"]),
            Section("SEC-3", "C5", "I3", "R-CLOSE-1", "Wed", 10, 11, ["S1"]),
            Section("SEC-4", "C3", "I4", "R-CLOSE-2", "Wed", 11, 12, ["S1"]),
        ]
    )
    errs = check_schedule(sched_overloaded)
    assert len(errs) == 1
    assert errs[0].severity == "soft"
    assert errs[0].category == "excessive_daily_units"
    assert errs[0].entity_id == "S1"
    assert errs[0].section_ids == ["SEC-1", "SEC-2", "SEC-3", "SEC-4"]


def test_detected_error_key_and_to_dict_canonicalize_section_ids() -> None:
    err = DetectedError(
        severity="hard",
        category="student_time_overlap",
        semester_id=3,
        entity_id="S1",
        section_ids=["SEC-B", "SEC-A"],
        details="overlap",
    )
    assert err.key() == (3, "student_time_overlap", "S1", ("SEC-A", "SEC-B"))
    assert err.to_dict()["section_ids"] == ["SEC-A", "SEC-B"]


def test_summarize_schedule_metrics_synthetic_and_dataset() -> None:
    sched = _make_schedule(
        [
            Section("SEC-1", "C1", "I1", "R-CLOSE-1", "Mon", 8, 9, ["S1"]),
            Section("SEC-2", "C4", "I2", "R-CLOSE-2", "Mon", 12, 13, ["S1"]),
            Section("SEC-3", "C5", "I3", "R-FAR", "Mon", 13, 14, ["S1"]),
            Section("SEC-4", "C3", "I4", "R-FAR", "Mon", 14, 15, ["S1"]),
        ]
    )
    metrics = summarize_schedule_metrics(sched)
    assert metrics["hard_error_count"] == 0
    assert metrics["soft_error_count"] == 3
    assert set(metrics["counts_by_category"].keys()) == set(HARD_ERROR_TYPES) | set(SOFT_ERROR_TYPES)
    assert metrics["counts_by_category"]["long_empty_gap"] == 1
    assert metrics["counts_by_category"]["far_apart_back_to_back"] == 1
    assert metrics["counts_by_category"]["excessive_daily_units"] == 1
    assert metrics["avg_gap_hours"] == 3.0
    assert metrics["overloaded_student_days"] == 1
    assert metrics["far_back_to_back_count"] == 1
    expected_util = 4 / (len(sched.rooms) * len(DAYS) * len(HOURS))
    assert metrics["room_utilization"] == expected_util

    bundle = load_dataset(DATA_DIR)
    latest_metrics = summarize_schedule_metrics(bundle.dirty_semesters[-1])
    assert latest_metrics["hard_error_count"] > 0
    assert latest_metrics["soft_error_count"] > 0
    assert latest_metrics["avg_gap_hours"] >= 0.0
    assert 0.0 < latest_metrics["room_utilization"] <= 1.0

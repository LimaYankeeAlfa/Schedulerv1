from __future__ import annotations

import copy
import csv
from datetime import date
import hashlib
import io
from pathlib import Path
import subprocess
import sys

import pytest

from src.io_export import (
    SECTIONS_CSV_COLUMNS,
    export_printable_timetable_html,
    export_schedule_to_ics,
    export_sections_to_csv,
    import_sections_from_csv,
)
from src.models import Course, Instructor, Room, Section, SemesterSchedule, Student


def _make_sample_schedule() -> SemesterSchedule:
    return SemesterSchedule(
        semester_id=2,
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
                course_id="CS202L",
                name="Data Structures; Lab, Part 1",
                units=3,
                requires_lab=True,
                prereqs=["CS101"],
                year_level=2,
            ),
            Course(
                course_id="MATH101",
                name="Discrete Math",
                units=3,
                requires_lab=False,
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
                room_id="B-LAB2",
                building="Science, Wing",
                x=40.0,
                y=20.0,
                capacity=25,
                is_lab=True,
                floor=2,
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
                department="Math",
                is_active=False,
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
            Student(
                student_id="S-002",
                is_irregular=True,
                year_level=2,
                completed_courses=["CS101"],
                block_id=None,
                is_dropped=False,
            ),
        ],
        # Intentionally unsorted order to verify deterministic sorting on export.
        sections=[
            Section(
                section_id="SEC-FRI",
                course_id="MATH101",
                instructor_id="",
                room_id="A101",
                day="Fri",
                start_hour=13,
                end_hour=15,
                student_ids=["S-002"],
                is_pinned=False,
            ),
            Section(
                section_id="SEC-MON-B",
                course_id="CS202L",
                instructor_id="INST-02",
                room_id="B-LAB2",
                day="Mon",
                start_hour=13,
                end_hour=15,
                student_ids=["S-001", "S-002"],
                is_pinned=True,
            ),
            Section(
                section_id="SEC-MON-A",
                course_id="CS101",
                instructor_id="INST-01",
                room_id="A101",
                day="Mon",
                start_hour=9,
                end_hour=11,
                student_ids=["S-001"],
                is_pinned=False,
            ),
            Section(
                section_id="SEC-WED",
                course_id="CS101",
                instructor_id="INST-01",
                room_id="A101",
                day="Wed",
                start_hour=10,
                end_hour=12,
                student_ids=["S-001", "S-002"],
                is_pinned=True,
            ),
        ],
        student_outcomes={"S-001": 1, "S-002": 1},
    )


def _snapshot_data_json_files() -> dict[str, str]:
    data_dir = Path("data")
    if not data_dir.exists():
        return {}
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(data_dir.glob("*.json"))
    }


def test_export_sections_to_csv_full_and_filtered() -> None:
    schedule = _make_sample_schedule()

    full_csv = export_sections_to_csv(schedule)
    reader = csv.DictReader(io.StringIO(full_csv))
    assert tuple(reader.fieldnames or ()) == SECTIONS_CSV_COLUMNS
    rows = list(reader)

    assert [row["section_id"] for row in rows] == [
        "SEC-MON-A",
        "SEC-MON-B",
        "SEC-WED",
        "SEC-FRI",
    ]
    mon_b = rows[1]
    assert mon_b["course_id"] == "CS202L"
    assert mon_b["course_name"] == "Data Structures; Lab, Part 1"
    assert mon_b["instructor_id"] == "INST-02"
    assert mon_b["instructor_name"] == "Prof. Reyes"
    assert mon_b["building"] == "Science, Wing"
    assert mon_b["floor"] == "2"
    assert mon_b["enrolled_count"] == "2"
    assert mon_b["capacity"] == "25"
    assert mon_b["is_pinned"] == "True"
    assert mon_b["student_ids"] == "S-001;S-002"

    by_inst = list(
        csv.DictReader(
            io.StringIO(export_sections_to_csv(schedule, instructor_id="INST-01"))
        )
    )
    assert [r["section_id"] for r in by_inst] == ["SEC-MON-A", "SEC-WED"]

    by_room = list(
        csv.DictReader(
            io.StringIO(export_sections_to_csv(schedule, room_id="B-LAB2"))
        )
    )
    assert [r["section_id"] for r in by_room] == ["SEC-MON-B"]

    by_student = list(
        csv.DictReader(
            io.StringIO(export_sections_to_csv(schedule, student_id="S-002"))
        )
    )
    assert [r["section_id"] for r in by_student] == [
        "SEC-MON-B",
        "SEC-WED",
        "SEC-FRI",
    ]


def test_csv_round_trip_merge_replace_and_isolation() -> None:
    data_before = _snapshot_data_json_files()
    base = _make_sample_schedule()
    base_snapshot = copy.deepcopy(base.to_dict())

    exported = export_sections_to_csv(base)
    reimported, replace_summary = import_sections_from_csv(
        base, "\ufeff" + exported, mode="replace"
    )

    assert base.to_dict() == base_snapshot
    assert replace_summary == {
        "mode": "replace",
        "rows_processed": 4,
        "added": 4,
        "updated": 0,
        "total_sections": 4,
    }
    by_id = {sec.section_id: sec for sec in reimported.sections}
    assert by_id["SEC-MON-B"].is_pinned is True
    assert by_id["SEC-MON-B"].student_ids == ["S-001", "S-002"]
    assert by_id["SEC-FRI"].instructor_id == ""
    assert by_id["SEC-FRI"].is_pinned is False

    merge_csv = "\n".join(
        [
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour,is_pinned,student_ids",
            "SEC-MON-A,CS101,INST-01,A101,Tue,8,10,true,S-001;S-002",
            "SEC-NEW,MATH101,,A101,Thu,15,17,false,S-001",
        ]
    )
    merged, merge_summary = import_sections_from_csv(base, merge_csv, mode="merge")

    assert base.to_dict() == base_snapshot
    assert merge_summary == {
        "mode": "merge",
        "rows_processed": 2,
        "added": 1,
        "updated": 1,
        "total_sections": 5,
    }
    merged_by_id = {sec.section_id: sec for sec in merged.sections}
    assert merged_by_id["SEC-MON-A"].day == "Tue"
    assert merged_by_id["SEC-MON-A"].start_hour == 8
    assert merged_by_id["SEC-MON-A"].end_hour == 10
    assert merged_by_id["SEC-MON-A"].is_pinned is True
    assert merged_by_id["SEC-MON-A"].student_ids == ["S-001", "S-002"]
    assert merged_by_id["SEC-NEW"].instructor_id == ""
    assert merged_by_id["SEC-NEW"].student_ids == ["S-001"]
    # Untouched section remains preserved in merge mode.
    assert merged_by_id["SEC-WED"].day == "Wed"

    # Merge without optional columns preserves existing student_ids and is_pinned.
    minimal_merge_csv = "\n".join(
        [
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour",
            "SEC-WED,CS101,INST-01,A101,Thu,10,12",
        ]
    )
    minimal_merged, _ = import_sections_from_csv(base, minimal_merge_csv, mode="merge")
    wed_updated = {s.section_id: s for s in minimal_merged.sections}["SEC-WED"]
    assert wed_updated.day == "Thu"
    assert wed_updated.is_pinned is True
    assert wed_updated.student_ids == ["S-001", "S-002"]

    assert _snapshot_data_json_files() == data_before


@pytest.mark.parametrize(
    ("csv_text", "expected_fragment"),
    [
        ("", "empty"),
        (
            "section_id,course_id,instructor_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,INST-01,Mon,9,11\n",
            "room_id",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,INST-01,A101,Sat,9,11\n",
            "Line 2",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,INST-01,A101,Mon,11,11\n",
            "Line 2",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,INST-01,A101,Mon,14,12\n",
            "Line 2",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,INST-01,A101,Mon,7,9\n",
            "Line 2",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,INST-01,A101,Mon,16,19\n",
            "Line 2",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,NOPE999,INST-01,A101,Mon,9,11\n",
            "Unknown course_id",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,INST-01,NO-ROOM,Mon,9,11\n",
            "Unknown room_id",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-1,CS101,TYPO-INST,A101,Mon,9,11\n",
            "Unknown instructor_id",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour\n"
            "SEC-DUP,CS101,INST-01,A101,Mon,9,11\n"
            "SEC-DUP,MATH101,INST-01,A101,Tue,9,11\n",
            "Line 3",
        ),
        (
            "section_id,course_id,instructor_id,room_id,day,start_hour,end_hour,is_pinned\n"
            "SEC-1,CS101,INST-01,A101,Mon,9,11,maybe\n",
            "Line 2",
        ),
    ],
)
def test_import_sections_from_csv_validation_errors(
    csv_text: str,
    expected_fragment: str,
) -> None:
    base = _make_sample_schedule()
    before = copy.deepcopy(base.to_dict())

    with pytest.raises(ValueError) as exc_info:
        import_sections_from_csv(base, csv_text, mode="merge")

    assert expected_fragment in str(exc_info.value)
    assert base.to_dict() == before


def test_import_sections_from_csv_rejects_invalid_mode() -> None:
    base = _make_sample_schedule()
    with pytest.raises(ValueError, match="mode"):
        import_sections_from_csv(base, export_sections_to_csv(base), mode="overwrite")


def test_export_printable_timetable_html_all_scopes_and_escaping() -> None:
    schedule = _make_sample_schedule()
    # Inject HTML/XSS characters into course name and room building to verify escaping.
    schedule.courses[0].name = "Intro <script>alert('xss')</script> & Basics"
    schedule.instructors[0].name = 'Prof. "A&B" <Santos>'

    campus_html = export_printable_timetable_html(
        schedule,
        scope="campus",
        title="Spring <2026> & Master",
    )
    assert "<!DOCTYPE html>" in campus_html
    assert "@media print" in campus_html
    assert "9:00 AM - 11:00 AM" in campus_html
    assert "1:00 PM - 3:00 PM" in campus_html
    assert "SEC-MON-A" in campus_html
    assert "SEC-FRI" in campus_html
    assert "<script>" not in campus_html
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in campus_html
    assert "Spring &lt;2026&gt; &amp; Master" in campus_html
    assert "Prof. &quot;A&amp;B&quot; &lt;Santos&gt;" in campus_html

    inst_html = export_printable_timetable_html(
        schedule, scope="instructor", entity_id="INST-01"
    )
    assert "SEC-MON-A" in inst_html
    assert "SEC-WED" in inst_html
    assert "SEC-MON-B" not in inst_html
    assert "SEC-FRI" not in inst_html

    room_html = export_printable_timetable_html(
        schedule, scope="room", entity_id="B-LAB2"
    )
    assert "SEC-MON-B" in room_html
    assert "SEC-MON-A" not in room_html
    assert "1:00 PM - 3:00 PM" in room_html

    student_html = export_printable_timetable_html(
        schedule, scope="student", entity_id="S-002"
    )
    assert "SEC-MON-B" in student_html
    assert "SEC-WED" in student_html
    assert "SEC-FRI" in student_html
    assert "SEC-MON-A" not in student_html

    with pytest.raises(ValueError):
        export_printable_timetable_html(schedule, scope="invalid")
    with pytest.raises(ValueError):
        export_printable_timetable_html(schedule, scope="instructor")
    with pytest.raises(ValueError):
        export_printable_timetable_html(schedule, scope="room", entity_id="UNKNOWN")


def test_export_schedule_to_ics_structure_alignment_escaping_and_filters() -> None:
    schedule = _make_sample_schedule()
    # 2026-08-19 is a Wednesday; first Fri is 2026-08-21, first Mon is 2026-08-24.
    term_start = date(2026, 8, 19)
    term_end = date(2026, 12, 8)

    ics = export_schedule_to_ics(
        schedule,
        term_start=term_start,
        term_end=term_end,
        calendar_name="Fall, Term; 2026\\A",
    )

    assert ics.endswith("\r\n")
    assert "\n" not in ics.replace("\r\n", "")

    lines = ics.split("\r\n")
    assert lines[0] == "BEGIN:VCALENDAR"
    assert lines[-2] == "END:VCALENDAR"
    assert "VERSION:2.0" in lines
    assert "PRODID:-//School Schedule Manager//EN" in lines
    assert "CALSCALE:GREGORIAN" in lines
    assert r"X-WR-CALNAME:Fall\, Term\; 2026\\A" in lines

    assert lines.count("BEGIN:VEVENT") == 4
    assert lines.count("END:VEVENT") == 4
    assert lines.count("RRULE:FREQ=WEEKLY;UNTIL=20261208T235959") == 4

    # Weekday alignment checks relative to Wednesday 2026-08-19.
    assert "DTSTART:20260824T090000" in lines  # SEC-MON-A
    assert "DTEND:20260824T110000" in lines
    assert "DTSTART:20260819T100000" in lines  # SEC-WED
    assert "DTSTART:20260821T130000" in lines  # SEC-FRI

    # Escaping of comma, semicolon, and newline in SUMMARY, LOCATION, DESCRIPTION.
    assert any(
        line.startswith("SUMMARY:")
        and r"Data Structures\; Lab\, Part 1" in line
        for line in lines
    )
    assert any(
        line.startswith("LOCATION:") and r"Science\, Wing" in line for line in lines
    )
    assert any(line.startswith("DESCRIPTION:") and r"\n" in line for line in lines)

    # Filtered exports and default term window.
    inst_ics = export_schedule_to_ics(schedule, instructor_id="INST-01")
    assert inst_ics.count("BEGIN:VEVENT") == 2

    room_ics = export_schedule_to_ics(schedule, room_id="B-LAB2")
    assert room_ics.count("BEGIN:VEVENT") == 1

    student_ics = export_schedule_to_ics(schedule, student_id="S-001")
    assert student_ics.count("BEGIN:VEVENT") == 3

    with pytest.raises(ValueError):
        export_schedule_to_ics(
            schedule,
            term_start=date(2026, 12, 10),
            term_end=date(2026, 8, 19),
        )


def test_io_export_pure_import_without_streamlit() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.io_export; assert 'streamlit' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

from __future__ import annotations

import copy
import csv
from datetime import date, datetime, timedelta, timezone
import html
import io
from typing import Any

from src.admin_ux import format_time_range_12h
from src.calendar_view import default_term_window
from src.models import (
    DAYS,
    HOURS,
    Course,
    Instructor,
    Room,
    Section,
    SemesterSchedule,
    Student,
)

SECTIONS_CSV_COLUMNS: tuple[str, ...] = (
    "section_id",
    "course_id",
    "course_name",
    "instructor_id",
    "instructor_name",
    "room_id",
    "building",
    "floor",
    "day",
    "start_hour",
    "end_hour",
    "enrolled_count",
    "capacity",
    "is_pinned",
    "student_ids",
)

REQUIRED_CSV_IMPORT_COLUMNS: tuple[str, ...] = (
    "section_id",
    "course_id",
    "instructor_id",
    "room_id",
    "day",
    "start_hour",
    "end_hour",
)

VALID_IMPORT_MODES: tuple[str, ...] = ("merge", "replace")
VALID_PRINT_SCOPES: tuple[str, ...] = ("campus", "instructor", "room", "student")

_DAY_INDEX: dict[str, int] = {day: idx for idx, day in enumerate(DAYS)}
_MIN_START_HOUR: int = HOURS[0]
_MAX_END_HOUR: int = HOURS[-1] + 1
_DEFAULT_TERM_WEEKS: int = 16
_TRUE_STRINGS: frozenset[str] = frozenset({"true", "1", "yes", "y"})
_FALSE_STRINGS: frozenset[str] = frozenset({"false", "0", "no", "n"})


def _filter_and_sort_sections(
    schedule: SemesterSchedule,
    *,
    instructor_id: str | None = None,
    room_id: str | None = None,
    student_id: str | None = None,
) -> list[Section]:
    matched: list[Section] = []
    for sec in schedule.sections:
        if instructor_id is not None and sec.instructor_id != instructor_id:
            continue
        if room_id is not None and sec.room_id != room_id:
            continue
        if student_id is not None and student_id not in sec.student_ids:
            continue
        matched.append(sec)

    matched.sort(
        key=lambda sec: (
            _DAY_INDEX.get(sec.day, len(DAYS)),
            int(sec.start_hour),
            int(sec.end_hour),
            sec.section_id,
        )
    )
    return matched


def _coerce_date(value: date | datetime, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"{field_name} must be a date object, got {value!r}.")


def _parse_hour(raw: str, field_name: str, line_num: int) -> int:
    text = raw.strip()
    if not text:
        raise ValueError(
            f"Line {line_num}: '{field_name}' cannot be blank. "
            f"Enter a whole hour from {_MIN_START_HOUR} to {_MAX_END_HOUR}."
        )
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(
            f"Line {line_num}: Invalid {field_name} '{text}'. "
            f"Enter a whole hour from {_MIN_START_HOUR} to {_MAX_END_HOUR}."
        ) from exc


def _parse_bool(raw: str, field_name: str, line_num: int) -> bool:
    normalized = raw.strip().lower()
    if not normalized or normalized in _FALSE_STRINGS:
        return False
    if normalized in _TRUE_STRINGS:
        return True
    raise ValueError(
        f"Line {line_num}: Invalid {field_name} value '{raw.strip()}'. Use true or false."
    )


def _parse_student_ids(raw: str) -> list[str]:
    if not raw.strip():
        return []
    tokens = [token.strip() for token in raw.split(";") if token.strip()]
    return list(dict.fromkeys(tokens))


def _escape_ics_text(value: str) -> str:
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", "\\n")
    text = text.replace(",", "\\,")
    text = text.replace(";", "\\;")
    return text


def export_sections_to_csv(
    schedule: SemesterSchedule,
    *,
    instructor_id: str | None = None,
    room_id: str | None = None,
    student_id: str | None = None,
) -> str:
    """Export schedule sections to a deterministic UTF-8 CSV string."""
    course_by_id: dict[str, Course] = {c.course_id: c for c in schedule.courses}
    room_by_id: dict[str, Room] = {r.room_id: r for r in schedule.rooms}
    instructor_by_id: dict[str, Instructor] = {
        i.instructor_id: i for i in schedule.instructors
    }

    sections = _filter_and_sort_sections(
        schedule,
        instructor_id=instructor_id,
        room_id=room_id,
        student_id=student_id,
    )

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(SECTIONS_CSV_COLUMNS),
        lineterminator="\n",
    )
    writer.writeheader()

    for sec in sections:
        course = course_by_id.get(sec.course_id)
        room = room_by_id.get(sec.room_id)
        inst = instructor_by_id.get(sec.instructor_id) if sec.instructor_id else None
        writer.writerow(
            {
                "section_id": sec.section_id,
                "course_id": sec.course_id,
                "course_name": course.name if course is not None else "",
                "instructor_id": sec.instructor_id,
                "instructor_name": inst.name if inst is not None else "",
                "room_id": sec.room_id,
                "building": room.building if room is not None else "",
                "floor": int(room.floor) if room is not None else "",
                "day": sec.day,
                "start_hour": int(sec.start_hour),
                "end_hour": int(sec.end_hour),
                "enrolled_count": len(sec.student_ids),
                "capacity": int(room.capacity) if room is not None else 0,
                "is_pinned": bool(sec.is_pinned),
                "student_ids": ";".join(sec.student_ids),
            }
        )

    return buffer.getvalue()


def import_sections_from_csv(
    base_schedule: SemesterSchedule,
    csv_text: str,
    *,
    mode: str = "merge",
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Validate CSV rows and import them into a deep copy of base_schedule."""
    if mode not in VALID_IMPORT_MODES:
        raise ValueError(
            f"Invalid import mode '{mode}'. Choose 'merge' or 'replace'."
        )

    cleaned_text = csv_text.lstrip("\ufeff")
    if not cleaned_text.strip():
        raise ValueError(
            "CSV file is empty. Include a header row with required columns: "
            + ", ".join(REQUIRED_CSV_IMPORT_COLUMNS)
            + "."
        )

    reader = csv.DictReader(io.StringIO(cleaned_text, newline=""))
    if not reader.fieldnames:
        raise ValueError(
            "CSV header row is missing. Include required columns: "
            + ", ".join(REQUIRED_CSV_IMPORT_COLUMNS)
            + "."
        )

    normalized_fieldnames = [
        name.strip() if name is not None else "" for name in reader.fieldnames
    ]
    reader.fieldnames = normalized_fieldnames

    header_set = set(normalized_fieldnames)
    missing_columns = [
        col for col in REQUIRED_CSV_IMPORT_COLUMNS if col not in header_set
    ]
    if missing_columns:
        raise ValueError(
            "CSV is missing required column(s): " + ", ".join(missing_columns) + "."
        )

    has_student_ids_col = "student_ids" in header_set
    has_is_pinned_col = "is_pinned" in header_set

    valid_course_ids = {c.course_id for c in base_schedule.courses}
    valid_room_ids = {r.room_id for r in base_schedule.rooms}
    valid_instructor_ids = {i.instructor_id for i in base_schedule.instructors}
    existing_by_id = {sec.section_id: sec for sec in base_schedule.sections}

    parsed_sections: list[Section] = []
    seen_section_lines: dict[str, int] = {}

    for line_num, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(
                f"Line {line_num}: Row has more values than the CSV header columns."
            )

        values = [str(v or "").strip() for v in row.values()]
        if not any(values):
            continue

        section_id = str(row.get("section_id") or "").strip()
        if not section_id:
            raise ValueError(f"Line {line_num}: 'section_id' cannot be blank.")
        if section_id in seen_section_lines:
            first_line = seen_section_lines[section_id]
            raise ValueError(
                f"Line {line_num}: Duplicate section_id '{section_id}' "
                f"(already listed on line {first_line})."
            )
        seen_section_lines[section_id] = line_num

        course_id = str(row.get("course_id") or "").strip()
        if not course_id:
            raise ValueError(f"Line {line_num}: 'course_id' cannot be blank.")
        if course_id not in valid_course_ids:
            raise ValueError(
                f"Line {line_num}: Unknown course_id '{course_id}'."
            )

        room_id = str(row.get("room_id") or "").strip()
        if not room_id:
            raise ValueError(f"Line {line_num}: 'room_id' cannot be blank.")
        if room_id not in valid_room_ids:
            raise ValueError(f"Line {line_num}: Unknown room_id '{room_id}'.")

        instructor_id = str(row.get("instructor_id") or "").strip()
        if instructor_id and instructor_id not in valid_instructor_ids:
            raise ValueError(
                f"Line {line_num}: Unknown instructor_id '{instructor_id}'. "
                "Leave blank for an unassigned class."
            )

        day = str(row.get("day") or "").strip()
        if day not in _DAY_INDEX:
            raise ValueError(
                f"Line {line_num}: Invalid day '{day}'. "
                f"Expected one of: {', '.join(DAYS)}."
            )

        start_hour = _parse_hour(str(row.get("start_hour") or ""), "start_hour", line_num)
        end_hour = _parse_hour(str(row.get("end_hour") or ""), "end_hour", line_num)
        if not (_MIN_START_HOUR <= start_hour <= _MAX_END_HOUR) or not (
            _MIN_START_HOUR <= end_hour <= _MAX_END_HOUR
        ):
            raise ValueError(
                f"Line {line_num}: Class hours ({start_hour}-{end_hour}) are outside "
                f"school operating hours ({_MIN_START_HOUR} to {_MAX_END_HOUR})."
            )
        if start_hour >= end_hour:
            raise ValueError(
                f"Line {line_num}: start_hour ({start_hour}) must be earlier than "
                f"end_hour ({end_hour})."
            )

        existing = existing_by_id.get(section_id) if mode == "merge" else None
        if has_student_ids_col:
            student_ids = _parse_student_ids(str(row.get("student_ids") or ""))
        elif existing is not None:
            student_ids = list(existing.student_ids)
        else:
            student_ids = []

        if has_is_pinned_col:
            is_pinned = _parse_bool(
                str(row.get("is_pinned") or ""), "is_pinned", line_num
            )
        elif existing is not None:
            is_pinned = bool(existing.is_pinned)
        else:
            is_pinned = False

        parsed_sections.append(
            Section(
                section_id=section_id,
                course_id=course_id,
                instructor_id=instructor_id,
                room_id=room_id,
                day=day,
                start_hour=start_hour,
                end_hour=end_hour,
                student_ids=student_ids,
                is_pinned=is_pinned,
            )
        )

    updated_schedule = copy.deepcopy(base_schedule)
    added = 0
    updated = 0

    if mode == "replace":
        updated_schedule.sections = parsed_sections
        added = len(parsed_sections)
    else:
        index_by_id = {
            sec.section_id: idx for idx, sec in enumerate(updated_schedule.sections)
        }
        for sec in parsed_sections:
            if sec.section_id in index_by_id:
                updated_schedule.sections[index_by_id[sec.section_id]] = sec
                updated += 1
            else:
                index_by_id[sec.section_id] = len(updated_schedule.sections)
                updated_schedule.sections.append(sec)
                added += 1

    summary: dict[str, Any] = {
        "mode": mode,
        "rows_processed": len(parsed_sections),
        "added": added,
        "updated": updated,
        "total_sections": len(updated_schedule.sections),
    }
    return updated_schedule, summary


def _format_teacher_cell(
    instructor_id: str,
    instructor_by_id: dict[str, Instructor],
) -> str:
    if not instructor_id:
        return "Unassigned"
    inst = instructor_by_id.get(instructor_id)
    if inst is None:
        return instructor_id
    if not inst.is_active:
        return f"{inst.name} (Laid Off)"
    return inst.name


def export_printable_timetable_html(
    schedule: SemesterSchedule,
    *,
    scope: str = "campus",
    entity_id: str | None = None,
    title: str | None = None,
) -> str:
    """Build a self-contained, print-friendly HTML5 timetable sheet."""
    if scope not in VALID_PRINT_SCOPES:
        raise ValueError(
            f"Invalid scope '{scope}'. Expected one of: {', '.join(VALID_PRINT_SCOPES)}."
        )

    course_by_id: dict[str, Course] = {c.course_id: c for c in schedule.courses}
    room_by_id: dict[str, Room] = {r.room_id: r for r in schedule.rooms}
    instructor_by_id: dict[str, Instructor] = {
        i.instructor_id: i for i in schedule.instructors
    }
    student_by_id: dict[str, Student] = {s.student_id: s for s in schedule.students}

    filter_kwargs: dict[str, str | None] = {
        "instructor_id": None,
        "room_id": None,
        "student_id": None,
    }
    scope_subtitle = f"All Campus Classes | Semester {schedule.semester_id}"
    default_title = f"Campus Master Timetable - Semester {schedule.semester_id}"

    if scope != "campus":
        if entity_id is None or not str(entity_id).strip():
            raise ValueError(f"entity_id is required when scope is '{scope}'.")
        clean_id = str(entity_id).strip()
        if scope == "instructor":
            inst = instructor_by_id.get(clean_id)
            if inst is None:
                raise ValueError(f"Unknown instructor_id '{clean_id}'.")
            filter_kwargs["instructor_id"] = clean_id
            status_text = "Active" if inst.is_active else "Laid Off"
            default_title = f"Teacher Timetable: {inst.name}"
            scope_subtitle = (
                f"Teacher: {inst.name} ({inst.instructor_id}) | "
                f"Department: {inst.department} | Status: {status_text} | "
                f"Semester {schedule.semester_id}"
            )
        elif scope == "room":
            room = room_by_id.get(clean_id)
            if room is None:
                raise ValueError(f"Unknown room_id '{clean_id}'.")
            filter_kwargs["room_id"] = clean_id
            room_kind = "Lab" if room.is_lab else "Classroom"
            default_title = f"Room Timetable: {room.room_id}"
            scope_subtitle = (
                f"Room {room.room_id} | {room.building}, Floor {room.floor} | "
                f"{room_kind} (Seats {room.capacity}) | Semester {schedule.semester_id}"
            )
        elif scope == "student":
            student = student_by_id.get(clean_id)
            if student is None:
                raise ValueError(f"Unknown student_id '{clean_id}'.")
            filter_kwargs["student_id"] = clean_id
            standing = "Irregular" if student.is_irregular else "Regular"
            status_text = "Dropped" if student.is_dropped else "Active"
            default_title = f"Student Timetable: {student.student_id}"
            scope_subtitle = (
                f"Student {student.student_id} | Year {student.year_level} | "
                f"{standing} | Status: {status_text} | Semester {schedule.semester_id}"
            )

    sections = _filter_and_sort_sections(schedule, **filter_kwargs)
    doc_title = title.strip() if title and title.strip() else default_title

    total_classes = len(sections)
    total_hours = sum(int(sec.end_hour) - int(sec.start_hour) for sec in sections)
    unique_rooms = len({sec.room_id for sec in sections})
    unique_teachers = len({sec.instructor_id for sec in sections if sec.instructor_id})
    total_enrollments = sum(len(sec.student_ids) for sec in sections)

    sections_by_day: dict[str, list[Section]] = {day: [] for day in DAYS}
    for sec in sections:
        sections_by_day.setdefault(sec.day, []).append(sec)

    day_blocks_html: list[str] = []
    ordered_days = list(DAYS) + [d for d in sections_by_day if d not in _DAY_INDEX]
    for day in ordered_days:
        day_sections = sections_by_day.get(day, [])
        if not day_sections:
            continue
        rows_html: list[str] = []
        for sec in day_sections:
            course = course_by_id.get(sec.course_id)
            room = room_by_id.get(sec.room_id)
            time_text = format_time_range_12h(sec.start_hour, sec.end_hour)
            course_text = (
                f"{sec.course_id} - {course.name}"
                if course is not None
                else sec.course_id
            )
            if sec.is_pinned:
                course_text = f"[LOCKED] {course_text}"
            teacher_text = _format_teacher_cell(sec.instructor_id, instructor_by_id)
            room_text = (
                f"{room.room_id} ({room.building}, Floor {room.floor})"
                if room is not None
                else sec.room_id
            )
            seats_text = (
                f"{len(sec.student_ids)} / {room.capacity}"
                if room is not None
                else str(len(sec.student_ids))
            )
            rows_html.append(
                "<tr>"
                f"<td class=\"col-time\">{html.escape(time_text, quote=True)}</td>"
                f"<td>{html.escape(course_text, quote=True)}</td>"
                f"<td class=\"col-sec\">{html.escape(sec.section_id, quote=True)}</td>"
                f"<td>{html.escape(teacher_text, quote=True)}</td>"
                f"<td>{html.escape(room_text, quote=True)}</td>"
                f"<td class=\"col-seats\">{html.escape(seats_text, quote=True)}</td>"
                "</tr>"
            )

        day_label = f"{day} ({len(day_sections)} {'class' if len(day_sections) == 1 else 'classes'})"
        day_blocks_html.append(
            "<section class=\"day-block\">"
            f"<h2>{html.escape(day_label, quote=True)}</h2>"
            "<table>"
            "<thead><tr>"
            "<th>Time</th>"
            "<th>Course</th>"
            "<th>Section</th>"
            "<th>Teacher</th>"
            "<th>Room</th>"
            "<th>Seats</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
            "</section>"
        )

    if not day_blocks_html:
        body_content = (
            "<div class=\"empty-state\">"
            "No classes are currently scheduled for this timetable."
            "</div>"
        )
    else:
        body_content = "\n".join(day_blocks_html)

    escaped_title = html.escape(doc_title, quote=True)
    escaped_subtitle = html.escape(scope_subtitle, quote=True)
    escaped_scope = html.escape(scope.title(), quote=True)

    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{escaped_title}</title>\n"
        "<style>\n"
        "body {\n"
        "  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;\n"
        "  color: #111827;\n"
        "  background: #FFFFFF;\n"
        "  margin: 24px auto;\n"
        "  max-width: 1000px;\n"
        "  padding: 0 20px;\n"
        "  font-size: 14px;\n"
        "  line-height: 1.45;\n"
        "}\n"
        "header.sheet-header {\n"
        "  border-bottom: 3px solid #111827;\n"
        "  padding-bottom: 12px;\n"
        "  margin-bottom: 18px;\n"
        "}\n"
        ".school-brand {\n"
        "  font-size: 12px;\n"
        "  font-weight: 700;\n"
        "  letter-spacing: 0.08em;\n"
        "  text-transform: uppercase;\n"
        "  color: #374151;\n"
        "}\n"
        "h1 {\n"
        "  margin: 4px 0 6px 0;\n"
        "  font-size: 24px;\n"
        "  color: #111827;\n"
        "}\n"
        ".subtitle {\n"
        "  margin: 0;\n"
        "  font-size: 14px;\n"
        "  color: #374151;\n"
        "}\n"
        ".summary-bar {\n"
        "  display: flex;\n"
        "  flex-wrap: wrap;\n"
        "  gap: 12px;\n"
        "  margin: 0 0 20px 0;\n"
        "}\n"
        ".summary-item {\n"
        "  border: 1px solid #9CA3AF;\n"
        "  border-radius: 6px;\n"
        "  padding: 8px 14px;\n"
        "  background: #F9FAFB;\n"
        "  min-width: 120px;\n"
        "}\n"
        ".summary-label {\n"
        "  display: block;\n"
        "  font-size: 11px;\n"
        "  text-transform: uppercase;\n"
        "  color: #4B5563;\n"
        "  font-weight: 700;\n"
        "}\n"
        ".summary-value {\n"
        "  font-size: 18px;\n"
        "  font-weight: 700;\n"
        "  color: #111827;\n"
        "}\n"
        ".day-block {\n"
        "  margin-bottom: 22px;\n"
        "  break-inside: avoid;\n"
        "}\n"
        ".day-block h2 {\n"
        "  margin: 0 0 8px 0;\n"
        "  font-size: 16px;\n"
        "  padding: 6px 10px;\n"
        "  background: #E5E7EB;\n"
        "  color: #111827;\n"
        "  border-left: 5px solid #111827;\n"
        "}\n"
        "table {\n"
        "  width: 100%;\n"
        "  border-collapse: collapse;\n"
        "  margin-bottom: 6px;\n"
        "}\n"
        "th, td {\n"
        "  border: 1px solid #6B7280;\n"
        "  padding: 8px 10px;\n"
        "  text-align: left;\n"
        "  vertical-align: top;\n"
        "}\n"
        "th {\n"
        "  background: #F3F4F6;\n"
        "  font-weight: 700;\n"
        "  color: #111827;\n"
        "}\n"
        "tr {\n"
        "  break-inside: avoid;\n"
        "}\n"
        ".col-time { white-space: nowrap; font-weight: 600; }\n"
        ".col-sec { white-space: nowrap; }\n"
        ".col-seats { white-space: nowrap; text-align: right; }\n"
        ".empty-state {\n"
        "  border: 1px dashed #6B7280;\n"
        "  padding: 20px;\n"
        "  text-align: center;\n"
        "  font-size: 15px;\n"
        "  color: #374151;\n"
        "}\n"
        "@media print {\n"
        "  @page { margin: 0.5in; }\n"
        "  body {\n"
        "    margin: 0;\n"
        "    padding: 0;\n"
        "    max-width: none;\n"
        "    color: #000000;\n"
        "    background: #FFFFFF;\n"
        "    -webkit-print-color-adjust: exact;\n"
        "    print-color-adjust: exact;\n"
        "  }\n"
        "  .summary-item, th, .day-block h2 {\n"
        "    background: #F3F4F6 !important;\n"
        "    color: #000000 !important;\n"
        "  }\n"
        "  th, td {\n"
        "    border-color: #000000 !important;\n"
        "  }\n"
        "  .day-block, tr {\n"
        "    break-inside: avoid;\n"
        "    page-break-inside: avoid;\n"
        "  }\n"
        "}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<header class=\"sheet-header\">\n"
        f"<div class=\"school-brand\">School Schedule Manager &middot; {escaped_scope} Timetable</div>\n"
        f"<h1>{escaped_title}</h1>\n"
        f"<p class=\"subtitle\">{escaped_subtitle}</p>\n"
        "</header>\n"
        "<div class=\"summary-bar\">\n"
        f"<div class=\"summary-item\"><span class=\"summary-label\">Total Classes</span><span class=\"summary-value\">{total_classes}</span></div>\n"
        f"<div class=\"summary-item\"><span class=\"summary-label\">Weekly Hours</span><span class=\"summary-value\">{total_hours}</span></div>\n"
        f"<div class=\"summary-item\"><span class=\"summary-label\">Rooms Used</span><span class=\"summary-value\">{unique_rooms}</span></div>\n"
        f"<div class=\"summary-item\"><span class=\"summary-label\">Teachers</span><span class=\"summary-value\">{unique_teachers}</span></div>\n"
        f"<div class=\"summary-item\"><span class=\"summary-label\">Total Seats Filled</span><span class=\"summary-value\">{total_enrollments}</span></div>\n"
        "</div>\n"
        f"{body_content}\n"
        "</body>\n"
        "</html>\n"
    )


def export_schedule_to_ics(
    schedule: SemesterSchedule,
    *,
    term_start: date | None = None,
    term_end: date | None = None,
    instructor_id: str | None = None,
    room_id: str | None = None,
    student_id: str | None = None,
    calendar_name: str | None = None,
) -> str:
    """Export matching schedule sections as an RFC 5545 .ics VCALENDAR string."""
    if term_start is None and term_end is None:
        start_date, end_date = default_term_window()
    elif term_start is not None and term_end is None:
        start_date = _coerce_date(term_start, "term_start")
        end_date = start_date + timedelta(weeks=_DEFAULT_TERM_WEEKS) - timedelta(days=1)
    elif term_start is None and term_end is not None:
        end_date = _coerce_date(term_end, "term_end")
        start_date = end_date - timedelta(weeks=_DEFAULT_TERM_WEEKS) + timedelta(days=1)
    else:
        assert term_start is not None and term_end is not None
        start_date = _coerce_date(term_start, "term_start")
        end_date = _coerce_date(term_end, "term_end")

    if start_date > end_date:
        raise ValueError(
            f"term_start ({start_date.isoformat()}) must be on or before "
            f"term_end ({end_date.isoformat()})."
        )

    course_by_id: dict[str, Course] = {c.course_id: c for c in schedule.courses}
    room_by_id: dict[str, Room] = {r.room_id: r for r in schedule.rooms}
    instructor_by_id: dict[str, Instructor] = {
        i.instructor_id: i for i in schedule.instructors
    }

    sections = _filter_and_sort_sections(
        schedule,
        instructor_id=instructor_id,
        room_id=room_id,
        student_id=student_id,
    )

    cal_title = (
        calendar_name.strip()
        if calendar_name and calendar_name.strip()
        else f"School Schedule - Semester {schedule.semester_id}"
    )

    dtstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    until_stamp = f"{end_date.strftime('%Y%m%d')}T235959"

    lines: list[str] = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//School Schedule Manager//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:{_escape_ics_text(cal_title)}",
    ]

    for sec in sections:
        weekday_idx = _DAY_INDEX.get(sec.day)
        if weekday_idx is None:
            continue
        offset_days = (weekday_idx - start_date.weekday()) % 7
        first_occurrence = start_date + timedelta(days=offset_days)
        if first_occurrence > end_date:
            continue

        course = course_by_id.get(sec.course_id)
        room = room_by_id.get(sec.room_id)
        course_name = course.name if course is not None else sec.course_id
        teacher_name = _format_teacher_cell(sec.instructor_id, instructor_by_id)

        summary_text = f"{sec.course_id}: {course_name} ({sec.section_id})"
        location_text = (
            f"Room {room.room_id}, {room.building}, Floor {room.floor}"
            if room is not None
            else f"Room {sec.room_id}"
        )
        capacity_text = (
            f"{len(sec.student_ids)}/{room.capacity}"
            if room is not None
            else str(len(sec.student_ids))
        )
        description_text = "\n".join(
            [
                f"Section: {sec.section_id}",
                f"Course: {sec.course_id} - {course_name}",
                f"Teacher: {teacher_name}",
                f"Schedule: {sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}",
                f"Enrolled: {capacity_text}",
            ]
        )

        safe_sec_id = "".join(ch for ch in sec.section_id if not ch.isspace())
        uid = f"sem{schedule.semester_id}-{safe_sec_id}@school-schedule-manager"
        dtstart = f"{first_occurrence.strftime('%Y%m%d')}T{int(sec.start_hour):02d}0000"
        dtend = f"{first_occurrence.strftime('%Y%m%d')}T{int(sec.end_hour):02d}0000"

        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART:{dtstart}",
                f"DTEND:{dtend}",
                f"RRULE:FREQ=WEEKLY;UNTIL={until_stamp}",
                f"SUMMARY:{_escape_ics_text(summary_text)}",
                f"LOCATION:{_escape_ics_text(location_text)}",
                f"DESCRIPTION:{_escape_ics_text(description_text)}",
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"

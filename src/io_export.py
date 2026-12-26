from __future__ import annotations

import copy
import csv
from datetime import date, datetime, timedelta, timezone
import html
import io
from typing import Any

from src.admin_ux import format_time_range_12h
from src.calendar_view import default_term_window
from src.models import DAYS, HOURS, Course, Instructor, Room, Section, SemesterSchedule

SECTIONS_CSV_COLUMNS: tuple[str, ...] = (
    "section_id", "course_id", "course_name", "instructor_id", "instructor_name",
    "room_id", "building", "floor", "day", "start_hour", "end_hour",
    "enrolled_count", "capacity", "is_pinned", "student_ids",
)
REQUIRED_CSV_IMPORT_COLUMNS: tuple[str, ...] = (
    "section_id", "course_id", "instructor_id", "room_id", "day", "start_hour", "end_hour",
)
VALID_IMPORT_MODES: tuple[str, ...] = ("merge", "replace")
VALID_PRINT_SCOPES: tuple[str, ...] = ("campus", "instructor", "room", "student")

_DAY_INDEX: dict[str, int] = {day: idx for idx, day in enumerate(DAYS)}
_MIN_START_HOUR, _MAX_END_HOUR, _DEFAULT_TERM_WEEKS = HOURS[0], HOURS[-1] + 1, 16
_TRUE_STRINGS = frozenset({"true", "1", "yes", "y"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "n"})

_PRINT_CSS = (
    "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;color:#111827;"
    "background:#FFF;margin:24px auto;max-width:1000px;padding:0 20px;font-size:14px;line-height:1.45;}\n"
    "header.sheet-header{border-bottom:3px solid #111827;padding-bottom:12px;margin-bottom:18px;}\n"
    ".school-brand{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#374151;}\n"
    "h1{margin:4px 0 6px;font-size:24px;color:#111827;} .subtitle{margin:0;font-size:14px;color:#374151;}\n"
    ".summary-bar{display:flex;flex-wrap:wrap;gap:12px;margin:0 0 20px;}\n"
    ".summary-item{border:1px solid #9CA3AF;border-radius:6px;padding:8px 14px;background:#F9FAFB;min-width:120px;}\n"
    ".summary-label{display:block;font-size:11px;text-transform:uppercase;color:#4B5563;font-weight:700;}\n"
    ".summary-value{font-size:18px;font-weight:700;color:#111827;}\n"
    ".day-block{margin-bottom:22px;break-inside:avoid;}\n"
    ".day-block h2{margin:0 0 8px;font-size:16px;padding:6px 10px;background:#E5E7EB;color:#111827;border-left:5px solid #111827;}\n"
    "table{width:100%;border-collapse:collapse;margin-bottom:6px;}\n"
    "th,td{border:1px solid #6B7280;padding:8px 10px;text-align:left;vertical-align:top;}\n"
    "th{background:#F3F4F6;font-weight:700;color:#111827;} tr{break-inside:avoid;}\n"
    ".col-time{white-space:nowrap;font-weight:600;} .col-sec{white-space:nowrap;} .col-seats{white-space:nowrap;text-align:right;}\n"
    ".empty-state{border:1px dashed #6B7280;padding:20px;text-align:center;font-size:15px;color:#374151;}\n"
    "@media print{@page{margin:.5in;} body{margin:0;padding:0;max-width:none;color:#000;background:#FFF;"
    "-webkit-print-color-adjust:exact;print-color-adjust:exact;} "
    ".summary-item,th,.day-block h2{background:#F3F4F6!important;color:#000!important;} "
    "th,td{border-color:#000!important;} .day-block,tr{break-inside:avoid;page-break-inside:avoid;}}"
)


def _entity_maps(schedule: SemesterSchedule) -> tuple[dict[str, Course], dict[str, Room], dict[str, Instructor]]:
    return (
        {c.course_id: c for c in schedule.courses},
        {r.room_id: r for r in schedule.rooms},
        {i.instructor_id: i for i in schedule.instructors},
    )


def _filter_and_sort_sections(
    schedule: SemesterSchedule, *,
    instructor_id: str | None = None, room_id: str | None = None, student_id: str | None = None,
) -> list[Section]:
    matched = [
        s for s in schedule.sections
        if (instructor_id is None or s.instructor_id == instructor_id)
        and (room_id is None or s.room_id == room_id)
        and (student_id is None or student_id in s.student_ids)
    ]
    matched.sort(key=lambda s: (_DAY_INDEX.get(s.day, len(DAYS)), int(s.start_hour), int(s.end_hour), s.section_id))
    return matched


def _coerce_date(value: date | datetime, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"{field_name} must be a date object, got {value!r}.")


def _parse_hour(raw: str, field: str, line: int) -> int:
    text = raw.strip()
    if not text:
        raise ValueError(f"Line {line}: '{field}' cannot be blank. Enter a whole hour from {_MIN_START_HOUR} to {_MAX_END_HOUR}.")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Line {line}: Invalid {field} '{text}'. Enter a whole hour from {_MIN_START_HOUR} to {_MAX_END_HOUR}.") from exc


def _parse_bool(raw: str, field: str, line: int) -> bool:
    norm = raw.strip().lower()
    if not norm or norm in _FALSE_STRINGS:
        return False
    if norm in _TRUE_STRINGS:
        return True
    raise ValueError(f"Line {line}: Invalid {field} value '{raw.strip()}'. Use true or false.")


def _escape_ics_text(value: str) -> str:
    text = str(value).replace("\\", "\\\\").replace("\r\n", "\n").replace("\r", "\n")
    return text.replace("\n", "\\n").replace(",", "\\,").replace(";", "\\;")


def _format_teacher_cell(instructor_id: str, instructor_by_id: dict[str, Instructor]) -> str:
    if not instructor_id:
        return "Unassigned"
    inst = instructor_by_id.get(instructor_id)
    if inst is None:
        return instructor_id
    return inst.name if inst.is_active else f"{inst.name} (Laid Off)"


def _require_csv_id(row: dict[str, Any], field: str, line: int, valid: set[str] | None = None) -> str:
    val = str(row.get(field) or "").strip()
    if not val:
        raise ValueError(f"Line {line}: '{field}' cannot be blank.")
    if valid is not None and val not in valid:
        raise ValueError(f"Line {line}: Unknown {field} '{val}'.")
    return val


def export_sections_to_csv(
    schedule: SemesterSchedule, *,
    instructor_id: str | None = None, room_id: str | None = None, student_id: str | None = None,
) -> str:
    """Export schedule sections to a deterministic UTF-8 CSV string."""
    from src.config import csv_safe_cell

    courses, rooms, instructors = _entity_maps(schedule)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(SECTIONS_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for sec in _filter_and_sort_sections(schedule, instructor_id=instructor_id, room_id=room_id, student_id=student_id):
        course, room = courses.get(sec.course_id), rooms.get(sec.room_id)
        inst = instructors.get(sec.instructor_id) if sec.instructor_id else None
        writer.writerow({
            "section_id": csv_safe_cell(sec.section_id), "course_id": csv_safe_cell(sec.course_id),
            "course_name": csv_safe_cell(course.name if course else ""),
            "instructor_id": csv_safe_cell(sec.instructor_id), "instructor_name": csv_safe_cell(inst.name if inst else ""),
            "room_id": csv_safe_cell(sec.room_id), "building": csv_safe_cell(room.building if room else ""),
            "floor": int(room.floor) if room else "",
            "day": csv_safe_cell(sec.day), "start_hour": int(sec.start_hour), "end_hour": int(sec.end_hour),
            "enrolled_count": len(sec.student_ids), "capacity": int(room.capacity) if room else 0,
            "is_pinned": bool(sec.is_pinned), "student_ids": csv_safe_cell(";".join(sec.student_ids)),
        })
    return buf.getvalue()


def import_sections_from_csv(
    base_schedule: SemesterSchedule, csv_text: str, *, mode: str = "merge",
) -> tuple[SemesterSchedule, dict[str, Any]]:
    """Validate CSV rows and import them into a deep copy of base_schedule."""
    if mode not in VALID_IMPORT_MODES:
        raise ValueError(f"Invalid import mode '{mode}'. Choose 'merge' or 'replace'.")

    cleaned = csv_text.lstrip("\ufeff")
    if not cleaned.strip():
        raise ValueError(f"CSV file is empty. Include required columns: {', '.join(REQUIRED_CSV_IMPORT_COLUMNS)}.")

    reader = csv.DictReader(io.StringIO(cleaned, newline=""))
    if not reader.fieldnames:
        raise ValueError(f"CSV header row is missing. Include required columns: {', '.join(REQUIRED_CSV_IMPORT_COLUMNS)}.")

    reader.fieldnames = [name.strip() if name is not None else "" for name in reader.fieldnames]
    headers = set(reader.fieldnames)
    missing = [col for col in REQUIRED_CSV_IMPORT_COLUMNS if col not in headers]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}.")

    has_students, has_pinned = "student_ids" in headers, "is_pinned" in headers
    valid_courses = {c.course_id for c in base_schedule.courses}
    valid_rooms = {r.room_id for r in base_schedule.rooms}
    valid_insts = {i.instructor_id for i in base_schedule.instructors}
    valid_students = {s.student_id for s in base_schedule.students}
    existing_by_id = {s.section_id: s for s in base_schedule.sections}

    parsed: list[Section] = []
    seen_lines: dict[str, int] = {}
    for line, row in enumerate(reader, start=2):
        if None in row:
            raise ValueError(f"Line {line}: Row has more values than the CSV header columns.")
        if not any(str(v or "").strip() for v in row.values()):
            continue

        sec_id = _require_csv_id(row, "section_id", line)
        if sec_id in seen_lines:
            raise ValueError(f"Line {line}: Duplicate section_id '{sec_id}' (already listed on line {seen_lines[sec_id]}).")
        seen_lines[sec_id] = line

        course_id = _require_csv_id(row, "course_id", line, valid_courses)
        room_id = _require_csv_id(row, "room_id", line, valid_rooms)
        inst_id = str(row.get("instructor_id") or "").strip()
        if inst_id and inst_id not in valid_insts:
            raise ValueError(f"Line {line}: Unknown instructor_id '{inst_id}'. Leave blank for an unassigned class.")

        day = str(row.get("day") or "").strip()
        if day not in _DAY_INDEX:
            raise ValueError(f"Line {line}: Invalid day '{day}'. Expected one of: {', '.join(DAYS)}.")

        start = _parse_hour(str(row.get("start_hour") or ""), "start_hour", line)
        end = _parse_hour(str(row.get("end_hour") or ""), "end_hour", line)
        if not (_MIN_START_HOUR <= start <= _MAX_END_HOUR and _MIN_START_HOUR <= end <= _MAX_END_HOUR):
            raise ValueError(f"Line {line}: Class hours ({start}-{end}) are outside operating hours ({_MIN_START_HOUR} to {_MAX_END_HOUR}).")
        if start >= end:
            raise ValueError(f"Line {line}: start_hour ({start}) must be earlier than end_hour ({end}).")

        existing = existing_by_id.get(sec_id) if mode == "merge" else None
        raw_students = str(row.get("student_ids") or "")
        student_ids = (
            list(dict.fromkeys(t.strip() for t in raw_students.split(";") if t.strip())) if has_students
            else (list(existing.student_ids) if existing else [])
        )
        if has_students and valid_students:
            unknown_stus = [sid for sid in student_ids if sid not in valid_students]
            if unknown_stus:
                raise ValueError(f"Line {line}: Unknown student_id(s): {', '.join(unknown_stus[:5])}.")
        is_pinned = (
            _parse_bool(str(row.get("is_pinned") or ""), "is_pinned", line) if has_pinned
            else (bool(existing.is_pinned) if existing else False)
        )
        parsed.append(Section(
            section_id=sec_id, course_id=course_id, instructor_id=inst_id, room_id=room_id,
            day=day, start_hour=start, end_hour=end, student_ids=student_ids, is_pinned=is_pinned,
        ))

    updated_sched = copy.deepcopy(base_schedule)
    added = updated = 0
    if mode == "replace":
        updated_sched.sections = parsed
        added = len(parsed)
    else:
        idx_by_id = {s.section_id: i for i, s in enumerate(updated_sched.sections)}
        for sec in parsed:
            if sec.section_id in idx_by_id:
                updated_sched.sections[idx_by_id[sec.section_id]] = sec
                updated += 1
            else:
                idx_by_id[sec.section_id] = len(updated_sched.sections)
                updated_sched.sections.append(sec)
                added += 1

    return updated_sched, {
        "mode": mode, "rows_processed": len(parsed), "added": added,
        "updated": updated, "total_sections": len(updated_sched.sections),
    }


def export_printable_timetable_html(
    schedule: SemesterSchedule, *,
    scope: str = "campus", entity_id: str | None = None, title: str | None = None,
) -> str:
    """Build a self-contained, print-friendly HTML5 timetable sheet."""
    if scope not in VALID_PRINT_SCOPES:
        raise ValueError(f"Invalid scope '{scope}'. Expected one of: {', '.join(VALID_PRINT_SCOPES)}.")

    courses, rooms, instructors = _entity_maps(schedule)
    students = {s.student_id: s for s in schedule.students}
    filters: dict[str, str | None] = {}
    sem = schedule.semester_id
    default_title, subtitle = f"Campus Master Timetable - Semester {sem}", f"All Campus Classes | Semester {sem}"

    if scope != "campus":
        clean_id = str(entity_id or "").strip()
        if not clean_id:
            raise ValueError(f"entity_id is required when scope is '{scope}'.")
        if scope == "instructor":
            inst = instructors.get(clean_id)
            if inst is None:
                raise ValueError(f"Unknown instructor_id '{clean_id}'.")
            filters["instructor_id"] = clean_id
            default_title = f"Teacher Timetable: {inst.name}"
            subtitle = f"Teacher: {inst.name} ({inst.instructor_id}) | Department: {inst.department} | Status: {'Active' if inst.is_active else 'Laid Off'} | Semester {sem}"
        elif scope == "room":
            room = rooms.get(clean_id)
            if room is None:
                raise ValueError(f"Unknown room_id '{clean_id}'.")
            filters["room_id"] = clean_id
            default_title = f"Room Timetable: {room.room_id}"
            subtitle = f"Room {room.room_id} | {room.building}, Floor {room.floor} | {'Lab' if room.is_lab else 'Classroom'} (Seats {room.capacity}) | Semester {sem}"
        else:
            student = students.get(clean_id)
            if student is None:
                raise ValueError(f"Unknown student_id '{clean_id}'.")
            filters["student_id"] = clean_id
            default_title = f"Student Timetable: {student.student_id}"
            subtitle = f"Student {student.student_id} | Year {student.year_level} | {'Irregular' if student.is_irregular else 'Regular'} | Status: {'Dropped' if student.is_dropped else 'Active'} | Semester {sem}"

    esc = lambda text: html.escape(text, quote=True)
    sections = _filter_and_sort_sections(schedule, **filters)
    doc_title = title.strip() if title and title.strip() else default_title
    by_day: dict[str, list[Section]] = {day: [] for day in DAYS}
    for sec in sections:
        by_day.setdefault(sec.day, []).append(sec)

    blocks: list[str] = []
    for day in list(DAYS) + [d for d in by_day if d not in _DAY_INDEX]:
        day_secs = by_day.get(day, [])
        if not day_secs:
            continue
        rows = []
        for sec in day_secs:
            course, room = courses.get(sec.course_id), rooms.get(sec.room_id)
            c_txt = f"{'[LOCKED] ' if sec.is_pinned else ''}{sec.course_id}{f' - {course.name}' if course else ''}"
            r_txt = f"{room.room_id} ({room.building}, Floor {room.floor})" if room else sec.room_id
            seats = f"{len(sec.student_ids)} / {room.capacity}" if room else str(len(sec.student_ids))
            rows.append(
                f'<tr><td class="col-time">{esc(format_time_range_12h(sec.start_hour, sec.end_hour))}</td>'
                f'<td>{esc(c_txt)}</td><td class="col-sec">{esc(sec.section_id)}</td>'
                f'<td>{esc(_format_teacher_cell(sec.instructor_id, instructors))}</td>'
                f'<td>{esc(r_txt)}</td><td class="col-seats">{esc(seats)}</td></tr>'
            )
        day_label = f"{day} ({len(day_secs)} {'class' if len(day_secs) == 1 else 'classes'})"
        blocks.append(
            f'<section class="day-block"><h2>{esc(day_label)}</h2><table><thead><tr>'
            "<th>Time</th><th>Course</th><th>Section</th><th>Teacher</th><th>Room</th><th>Seats</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></section>"
        )

    body = "\n".join(blocks) or '<div class="empty-state">No classes are currently scheduled for this timetable.</div>'
    stats = (
        ("Total Classes", len(sections)), ("Weekly Hours", sum(int(s.end_hour) - int(s.start_hour) for s in sections)),
        ("Rooms Used", len({s.room_id for s in sections})), ("Teachers", len({s.instructor_id for s in sections if s.instructor_id})),
        ("Total Seats Filled", sum(len(s.student_ids) for s in sections)),
    )
    summary = "\n".join(f'<div class="summary-item"><span class="summary-label">{k}</span><span class="summary-value">{v}</span></div>' for k, v in stats)
    return (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{esc(doc_title)}</title>\n<style>\n{_PRINT_CSS}\n</style>\n</head>\n<body>\n"
        f'<header class="sheet-header">\n<div class="school-brand">School Schedule Manager &middot; {esc(scope.title())} Timetable</div>\n'
        f'<h1>{esc(doc_title)}</h1>\n<p class="subtitle">{esc(subtitle)}</p>\n</header>\n'
        f'<div class="summary-bar">\n{summary}\n</div>\n{body}\n</body>\n</html>\n'
    )


def export_schedule_to_ics(
    schedule: SemesterSchedule, *,
    term_start: date | None = None, term_end: date | None = None,
    instructor_id: str | None = None, room_id: str | None = None,
    student_id: str | None = None, calendar_name: str | None = None,
) -> str:
    """Export matching schedule sections as an RFC 5545 .ics VCALENDAR string."""
    span = timedelta(weeks=_DEFAULT_TERM_WEEKS) - timedelta(days=1)
    if term_start is None and term_end is None:
        start_date, end_date = default_term_window()
    elif term_start is not None and term_end is None:
        start_date = _coerce_date(term_start, "term_start")
        end_date = start_date + span
    elif term_start is None and term_end is not None:
        end_date = _coerce_date(term_end, "term_end")
        start_date = end_date - span
    else:
        assert term_start is not None and term_end is not None
        start_date, end_date = _coerce_date(term_start, "term_start"), _coerce_date(term_end, "term_end")
    if start_date > end_date:
        raise ValueError(f"term_start ({start_date.isoformat()}) must be on or before term_end ({end_date.isoformat()}).")

    courses, rooms, instructors = _entity_maps(schedule)
    sections = _filter_and_sort_sections(schedule, instructor_id=instructor_id, room_id=room_id, student_id=student_id)
    cal_title = calendar_name.strip() if calendar_name and calendar_name.strip() else f"School Schedule - Semester {schedule.semester_id}"
    dtstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    until = f"{end_date.strftime('%Y%m%d')}T235959"
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//School Schedule Manager//EN",
        "CALSCALE:GREGORIAN", "METHOD:PUBLISH", f"X-WR-CALNAME:{_escape_ics_text(cal_title)}",
    ]

    for sec in sections:
        weekday_idx = _DAY_INDEX.get(sec.day)
        if weekday_idx is None:
            continue
        first_day = start_date + timedelta(days=(weekday_idx - start_date.weekday()) % 7)
        if first_day > end_date:
            continue
        course, room = courses.get(sec.course_id), rooms.get(sec.room_id)
        course_name = course.name if course else sec.course_id
        location = f"Room {room.room_id}, {room.building}, Floor {room.floor}" if room else f"Room {sec.room_id}"
        seats = f"{len(sec.student_ids)}/{room.capacity}" if room else str(len(sec.student_ids))
        desc = "\n".join((
            f"Section: {sec.section_id}", f"Course: {sec.course_id} - {course_name}",
            f"Teacher: {_format_teacher_cell(sec.instructor_id, instructors)}",
            f"Schedule: {sec.day} {format_time_range_12h(sec.start_hour, sec.end_hour)}", f"Enrolled: {seats}",
        ))
        safe_id = "".join(ch for ch in sec.section_id if not ch.isspace())
        day_str = first_day.strftime("%Y%m%d")
        lines.extend((
            "BEGIN:VEVENT", f"UID:sem{schedule.semester_id}-{safe_id}@school-schedule-manager",
            f"DTSTAMP:{dtstamp}", f"DTSTART:{day_str}T{int(sec.start_hour):02d}0000", f"DTEND:{day_str}T{int(sec.end_hour):02d}0000",
            f"RRULE:FREQ=WEEKLY;UNTIL={until}", f"SUMMARY:{_escape_ics_text(f'{sec.course_id}: {course_name} ({sec.section_id})')}",
            f"LOCATION:{_escape_ics_text(location)}", f"DESCRIPTION:{_escape_ics_text(desc)}", "END:VEVENT",
        ))

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"

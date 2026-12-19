from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

DAYS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri")
HOURS: tuple[int, ...] = tuple(range(8, 18))
MAX_GAP_HOURS: int = 3
MAX_BACK_TO_BACK_DIST: float = 200.0
MAX_DAILY_UNITS: int = 9

HARD_ERROR_TYPES: tuple[str, ...] = (
    "student_time_overlap",
    "instructor_time_overlap",
    "room_time_overlap",
    "room_under_capacity",
    "lab_in_non_lab_room",
    "missing_prerequisite",
)

SOFT_ERROR_TYPES: tuple[str, ...] = (
    "long_empty_gap",
    "far_apart_back_to_back",
    "excessive_daily_units",
)

DISRUPTION_HARD_ERROR_TYPES: tuple[str, ...] = (
    "inactive_instructor",
    "dropped_student_enrolled",
)


@dataclass
class Course:
    course_id: str
    name: str
    units: int
    requires_lab: bool
    prereqs: list[str]
    year_level: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "course_id": self.course_id,
            "name": self.name,
            "units": int(self.units),
            "requires_lab": bool(self.requires_lab),
            "prereqs": list(self.prereqs),
            "year_level": int(self.year_level),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Course:
        return cls(
            course_id=str(data["course_id"]),
            name=str(data["name"]),
            units=int(data["units"]),
            requires_lab=bool(data["requires_lab"]),
            prereqs=[str(p) for p in data["prereqs"]],
            year_level=int(data["year_level"]),
        )


@dataclass
class Room:
    room_id: str
    building: str
    x: float
    y: float
    capacity: int
    is_lab: bool
    floor: int = 1

    def distance_to(self, other: Room) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def to_dict(self) -> dict[str, Any]:
        return {
            "room_id": self.room_id,
            "building": self.building,
            "x": float(self.x),
            "y": float(self.y),
            "capacity": int(self.capacity),
            "is_lab": bool(self.is_lab),
            "floor": int(self.floor),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Room:
        return cls(
            room_id=str(data["room_id"]),
            building=str(data["building"]),
            x=float(data["x"]),
            y=float(data["y"]),
            capacity=int(data["capacity"]),
            is_lab=bool(data["is_lab"]),
            floor=int(data.get("floor", 1)),
        )


@dataclass
class Instructor:
    instructor_id: str
    name: str
    department: str
    is_active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "instructor_id": self.instructor_id,
            "name": self.name,
            "department": self.department,
            "is_active": bool(self.is_active),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Instructor:
        return cls(
            instructor_id=str(data["instructor_id"]),
            name=str(data["name"]),
            department=str(data["department"]),
            is_active=bool(data.get("is_active", True)),
        )


@dataclass
class Student:
    student_id: str
    is_irregular: bool
    year_level: int
    completed_courses: list[str]
    block_id: str | None
    is_dropped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "student_id": self.student_id,
            "is_irregular": bool(self.is_irregular),
            "year_level": int(self.year_level),
            "completed_courses": list(self.completed_courses),
            "block_id": self.block_id,
            "is_dropped": bool(self.is_dropped),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Student:
        block_id = data.get("block_id")
        return cls(
            student_id=str(data["student_id"]),
            is_irregular=bool(data["is_irregular"]),
            year_level=int(data["year_level"]),
            completed_courses=[str(c) for c in data["completed_courses"]],
            block_id=None if block_id is None else str(block_id),
            is_dropped=bool(data.get("is_dropped", False)),
        )


@dataclass
class Section:
    section_id: str
    course_id: str
    instructor_id: str
    room_id: str
    day: str
    start_hour: int
    end_hour: int
    student_ids: list[str]
    is_pinned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "course_id": self.course_id,
            "instructor_id": self.instructor_id,
            "room_id": self.room_id,
            "day": self.day,
            "start_hour": int(self.start_hour),
            "end_hour": int(self.end_hour),
            "student_ids": list(self.student_ids),
            "is_pinned": bool(self.is_pinned),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Section:
        return cls(
            section_id=str(data["section_id"]),
            course_id=str(data["course_id"]),
            instructor_id=str(data["instructor_id"]),
            room_id=str(data["room_id"]),
            day=str(data["day"]),
            start_hour=int(data["start_hour"]),
            end_hour=int(data["end_hour"]),
            student_ids=[str(s) for s in data["student_ids"]],
            is_pinned=bool(data.get("is_pinned", False)),
        )


@dataclass
class GroundTruthError:
    error_id: str
    severity: str
    category: str
    semester_id: int
    entity_id: str
    section_ids: list[str]
    details: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_id": self.error_id,
            "severity": self.severity,
            "category": self.category,
            "semester_id": int(self.semester_id),
            "entity_id": self.entity_id,
            "section_ids": list(self.section_ids),
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroundTruthError:
        return cls(
            error_id=str(data["error_id"]),
            severity=str(data["severity"]),
            category=str(data["category"]),
            semester_id=int(data["semester_id"]),
            entity_id=str(data["entity_id"]),
            section_ids=[str(s) for s in data["section_ids"]],
            details=str(data["details"]),
        )


@dataclass
class SemesterSchedule:
    semester_id: int
    courses: list[Course]
    rooms: list[Room]
    instructors: list[Instructor]
    students: list[Student]
    sections: list[Section]
    student_outcomes: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "semester_id": int(self.semester_id),
            "courses": [c.to_dict() for c in self.courses],
            "rooms": [r.to_dict() for r in self.rooms],
            "instructors": [i.to_dict() for i in self.instructors],
            "students": [s.to_dict() for s in self.students],
            "sections": [sec.to_dict() for sec in self.sections],
            "student_outcomes": {str(k): int(v) for k, v in self.student_outcomes.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SemesterSchedule:
        return cls(
            semester_id=int(data["semester_id"]),
            courses=[Course.from_dict(c) for c in data["courses"]],
            rooms=[Room.from_dict(r) for r in data["rooms"]],
            instructors=[Instructor.from_dict(i) for i in data["instructors"]],
            students=[Student.from_dict(s) for s in data["students"]],
            sections=[Section.from_dict(sec) for sec in data["sections"]],
            student_outcomes={str(k): int(v) for k, v in data["student_outcomes"].items()},
        )


@dataclass
class DatasetBundle:
    seed: int
    clean_semesters: list[SemesterSchedule]
    dirty_semesters: list[SemesterSchedule]
    ground_truth_errors: list[GroundTruthError]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "clean_semesters": [s.to_dict() for s in self.clean_semesters],
            "dirty_semesters": [s.to_dict() for s in self.dirty_semesters],
            "ground_truth_errors": [e.to_dict() for e in self.ground_truth_errors],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetBundle:
        return cls(
            seed=int(data["seed"]),
            clean_semesters=[SemesterSchedule.from_dict(s) for s in data["clean_semesters"]],
            dirty_semesters=[SemesterSchedule.from_dict(s) for s in data["dirty_semesters"]],
            ground_truth_errors=[GroundTruthError.from_dict(e) for e in data["ground_truth_errors"]],
        )

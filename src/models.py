from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
import math
from typing import Any, TypeVar

DAYS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri")
HOURS: tuple[int, ...] = tuple(range(8, 18))
MAX_GAP_HOURS: int = 3
MAX_BACK_TO_BACK_DIST: float = 200.0
MAX_DAILY_UNITS: int = 9

HARD_ERROR_TYPES: tuple[str, ...] = (
    "student_time_overlap", "instructor_time_overlap", "room_time_overlap",
    "room_under_capacity", "lab_in_non_lab_room", "missing_prerequisite",
)
SOFT_ERROR_TYPES: tuple[str, ...] = ("long_empty_gap", "far_apart_back_to_back", "excessive_daily_units")
DISRUPTION_HARD_ERROR_TYPES: tuple[str, ...] = ("inactive_instructor", "dropped_student_enrolled")

_SCALARS: dict[str, Any] = {"str": str, "int": int, "float": float, "bool": bool}
_M = TypeVar("_M", bound="_DictModel")


def hours_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    return s1 < e2 and s2 < e1


def _dump_value(val: Any, type_name: str) -> Any:
    if type_name in ("int", "float", "bool"):
        return _SCALARS[type_name](val)
    if isinstance(val, list):
        return [v.to_dict() if isinstance(v, _DictModel) else v for v in val]
    if isinstance(val, dict):
        return {str(k): int(v) for k, v in val.items()}
    return val


def _load_value(val: Any, type_name: str) -> Any:
    if type_name in _SCALARS:
        return _SCALARS[type_name](val)
    if type_name == "str | None":
        return None if val is None else str(val)
    if type_name == "dict[str, int]":
        return {str(k): int(v) for k, v in val.items()}
    if type_name.startswith("list[") and type_name.endswith("]"):
        inner = type_name[5:-1]
        caster = _SCALARS[inner] if inner in _SCALARS else globals()[inner].from_dict
        return [caster(v) for v in val]
    return val


class _DictModel:
    def to_dict(self) -> dict[str, Any]:
        return {f.name: _dump_value(getattr(self, f.name), f.type) for f in fields(self)}  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls: type[_M], data: dict[str, Any]) -> _M:
        def _raw(f: Any) -> Any:
            if f.name not in data and f.default is not MISSING:
                return f.default
            return data.get(f.name) if f.type == "str | None" else data[f.name]

        return cls(**{f.name: _load_value(_raw(f), f.type) for f in fields(cls)})  # type: ignore[arg-type]


@dataclass
class Course(_DictModel):
    course_id: str
    name: str
    units: int
    requires_lab: bool
    prereqs: list[str]
    year_level: int


@dataclass
class Room(_DictModel):
    room_id: str
    building: str
    x: float
    y: float
    capacity: int
    is_lab: bool
    floor: int = 1

    def distance_to(self, other: Room) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass
class Instructor(_DictModel):
    instructor_id: str
    name: str
    department: str
    is_active: bool = True


@dataclass
class Student(_DictModel):
    student_id: str
    is_irregular: bool
    year_level: int
    completed_courses: list[str]
    block_id: str | None
    is_dropped: bool = False


@dataclass
class Section(_DictModel):
    section_id: str
    course_id: str
    instructor_id: str
    room_id: str
    day: str
    start_hour: int
    end_hour: int
    student_ids: list[str]
    is_pinned: bool = False


@dataclass
class GroundTruthError(_DictModel):
    error_id: str
    severity: str
    category: str
    semester_id: int
    entity_id: str
    section_ids: list[str]
    details: str


@dataclass
class SemesterSchedule(_DictModel):
    semester_id: int
    courses: list[Course]
    rooms: list[Room]
    instructors: list[Instructor]
    students: list[Student]
    sections: list[Section]
    student_outcomes: dict[str, int]


@dataclass
class DatasetBundle(_DictModel):
    seed: int
    clean_semesters: list[SemesterSchedule]
    dirty_semesters: list[SemesterSchedule]
    ground_truth_errors: list[GroundTruthError]

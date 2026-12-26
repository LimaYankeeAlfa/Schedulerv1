from __future__ import annotations

import hmac
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.parse import urlparse

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

_CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def get_data_dir() -> Path:
    """Return the seed dataset directory (configurable via SCHEDULER_DATA_DIR)."""
    raw = os.environ.get("SCHEDULER_DATA_DIR", "").strip()
    return Path(raw).expanduser().resolve() if raw else (REPO_ROOT / "data")


def get_ops_dir() -> Path:
    """Return the operational sidecar storage directory (configurable via SCHEDULER_OPS_DIR)."""
    raw = os.environ.get("SCHEDULER_OPS_DIR", "").strip()
    return Path(raw).expanduser().resolve() if raw else get_data_dir()


def resolve_repo_path(path: str | Path, *, default_name: str | None = None) -> Path:
    """Resolve a path safely; if it is the default relative 'data/<name>', anchor to REPO_ROOT."""
    p = Path(path)
    if p.is_absolute():
        return p
    if default_name and p == (Path("data") / default_name):
        return get_ops_dir() / default_name
    return p


def validate_http_url(url: str) -> str:
    """Validate and normalize an http(s) URL, rejecting javascript:/file: or malformed schemes."""
    clean = str(url or "").strip().rstrip("/")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL must be a valid http:// or https:// address (e.g. https://campus.example.edu).")
    return clean


def get_public_base_url(default: str = "http://localhost:8501") -> str:
    """Return the configured public app base URL for QR deep-links."""
    for env_key in ("SCHEDULER_PUBLIC_URL", "CAMPUS_MAP_BASE_URL"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                return validate_http_url(raw)
            except ValueError:
                pass
    return default


def get_admin_passcode() -> str:
    """Return optional production Administrator passcode (empty disables passcode gate)."""
    return os.environ.get("SCHEDULER_ADMIN_PASSCODE", "").strip()


def verify_admin_passcode(candidate: str) -> bool:
    """Constant-time check against SCHEDULER_ADMIN_PASSCODE (always True when unset)."""
    expected = get_admin_passcode()
    if not expected:
        return True
    return hmac.compare_digest(str(candidate or "").strip(), expected)


def csv_safe_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (=, +, -, @, tab, CR) on exported CSV strings."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip(" ")
    if stripped and stripped[0] in _CSV_FORMULA_PREFIXES:
        return "'" + value
    return value


def safe_filename_slug(value: str, *, fallback: str = "export") -> str:
    """Sanitize a string for safe use inside download filenames."""
    cleaned = _SAFE_SLUG_RE.sub("_", str(value or "").strip()).strip("._-")
    return cleaned[:64] if cleaned else fallback


def atomic_write_text(path: str | Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write text using a unique sibling temp file and os.replace (safe under concurrency)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
            tmp_path = Path(fh.name)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def get_logger(name: str = "scheduler") -> logging.Logger:
    """Return a structured application logger respecting SCHEDULER_LOG_LEVEL."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
    level_name = os.environ.get("SCHEDULER_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    return logger

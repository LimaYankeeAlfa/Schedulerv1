from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
from urllib.request import urlopen

from src.config import get_data_dir, get_ops_dir, get_public_base_url


REQUIRED_MODULES: tuple[str, ...] = (
    "ortools",
    "pandas",
    "numpy",
    "sklearn",
    "streamlit",
    "plotly",
)
SEED_FILES: tuple[str, ...] = (
    "clean_schedule.json",
    "dirty_schedule.json",
    "ground_truth_errors.json",
)


def run_preflight_checks(
    *,
    data_dir: str | Path | None = None,
    ops_dir: str | Path | None = None,
    bootstrap_missing: bool = False,
    http_url: str | None = None,
) -> dict[str, Any]:
    """Run production preflight checks across dependencies, datasets, solver, ML, and optional HTTP health."""
    d_dir = Path(data_dir) if data_dir is not None else get_data_dir()
    o_dir = Path(ops_dir) if ops_dir is not None else get_ops_dir()
    checks: list[dict[str, Any]] = []

    # 1. Required Python packages
    missing_pkgs: list[str] = []
    for mod_name in REQUIRED_MODULES:
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing_pkgs.append(mod_name)
    checks.append({
        "name": "dependencies",
        "ok": len(missing_pkgs) == 0,
        "detail": "All required packages importable" if not missing_pkgs else f"Missing: {', '.join(missing_pkgs)}",
    })

    # 2. Seed dataset presence (with optional bootstrap for fresh containers)
    missing_files = [f for f in SEED_FILES if not (d_dir / f).exists()]
    if missing_files and bootstrap_missing:
        from src.generator import generate_dataset, save_dataset

        bundle = generate_dataset(seed=42, num_semesters=6, num_students=200, irregular_ratio=0.20)
        save_dataset(bundle, d_dir)
        missing_files = [f for f in SEED_FILES if not (d_dir / f).exists()]
    checks.append({
        "name": "seed_dataset",
        "ok": len(missing_files) == 0,
        "detail": f"Dataset ready in {d_dir}" if not missing_files else f"Missing files in {d_dir}: {', '.join(missing_files)}",
    })

    # 3. Ops directory writability
    ops_ok = False
    ops_detail = ""
    try:
        o_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(o_dir), prefix=".health_", suffix=".tmp", delete=True) as fh:
            fh.write(b"ok")
        ops_ok = True
        ops_detail = f"Writable ops directory: {o_dir}"
    except Exception as exc:
        ops_detail = f"Cannot write to {o_dir}: {exc}"
    checks.append({"name": "ops_writable", "ok": ops_ok, "detail": ops_detail})

    # 4. Core engine smoke (load + checker + solver on latest semester)
    if not missing_files and not missing_pkgs:
        try:
            from src.checker import summarize_schedule_metrics
            from src.generator import load_dataset
            from src.optimizer import optimize_schedule

            bundle = load_dataset(d_dir)
            dirty = bundle.dirty_semesters[-1]
            before = summarize_schedule_metrics(dirty)
            opt = optimize_schedule(dirty, time_limit_seconds=5.0, seed=42)
            engine_ok = int(opt.after_metrics["hard_error_count"]) == 0
            checks.append({
                "name": "core_engine",
                "ok": engine_ok,
                "detail": (
                    f"Loaded {len(bundle.dirty_semesters)} semesters; optimizer reduced hard errors "
                    f"{before['hard_error_count']} -> {opt.after_metrics['hard_error_count']} in {opt.solve_time_seconds:.2f}s"
                ),
            })
        except Exception as exc:
            checks.append({"name": "core_engine", "ok": False, "detail": f"Core engine failed: {exc}"})

    # 5. Optional live Streamlit HTTP health check
    if http_url:
        endpoint = http_url.rstrip("/") + "/_stcore/health"
        try:
            with urlopen(endpoint, timeout=5) as resp:
                body = resp.read().decode("utf-8", errors="ignore").strip()
                http_ok = resp.status == 200 and body.lower() == "ok"
                checks.append({"name": "http_health", "ok": http_ok, "detail": f"GET {endpoint} -> {resp.status} ({body})"})
        except Exception as exc:
            checks.append({"name": "http_health", "ok": False, "detail": f"GET {endpoint} failed: {exc}"})

    overall_ok = all(c["ok"] for c in checks)
    return {
        "ok": overall_ok,
        "public_base_url": get_public_base_url(),
        "data_dir": str(d_dir),
        "ops_dir": str(o_dir),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="School Schedule Manager deployment preflight check.")
    parser.add_argument("--data-dir", default=None, help="Seed dataset directory override.")
    parser.add_argument("--ops-dir", default=None, help="Operational storage directory override.")
    parser.add_argument("--bootstrap", action="store_true", help="Generate default dataset if missing.")
    parser.add_argument("--http-url", default=None, help="Optional live app URL to check /_stcore/health.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")
    args = parser.parse_args(argv)

    result = run_preflight_checks(
        data_dir=args.data_dir,
        ops_dir=args.ops_dir,
        bootstrap_missing=bool(args.bootstrap),
        http_url=args.http_url,
    )
    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(f"Preflight Status: {status}")
        for ch in result["checks"]:
            mark = "OK" if ch["ok"] else "FAIL"
            print(f"  [{mark}] {ch['name']}: {ch['detail']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

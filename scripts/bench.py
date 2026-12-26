#!/usr/bin/env python3
"""Benchmark-grid runner for the SpMV driver.

For every matrix in M1-M5 this script invokes ``tools/spmv_driver`` for:
  * L0, L1, L2 (single thread)
  * L3 with 1, 2, 4, 8 and 16 OpenMP threads
  * ELL, SELL, BCSR (single thread; L4 formats carry convert_ms/fill_ratio_pct)

It records every run in ``raw.csv`` (one row per matrix/config/threads) and
writes ``summary.csv`` with speedup relative to the same matrix's L0 baseline
and ``time_s = median_ms * repeat / 1000``.

Example:
    python scripts/bench.py --driver tools/spmv_driver \\
        --data ../spmvbench-docs/data --out ../spmvbench-docs/results/raw.csv \\
        --warmup 5 --repeat 30
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MATRICES = ["M1_small", "M2_rand10", "M3_band32", "M4_powerlaw", "M5_grid5pt"]
QUICK_MATRICES = ["M1_small", "M4_powerlaw"]
SINGLE_THREAD_CONFIGS = ["L0", "L1", "L2"]
L4_CONFIGS = ["ELL", "SELL", "BCSR"]
DEFAULT_L3_THREADS = [1, 2, 4, 8, 16]

RAW_FIELDS = [
    "matrix_id",
    "config",
    "threads",
    "n",
    "m",
    "nnz",
    "warmup",
    "repeat",
    "batch",
    "bytes_moved",
    "median_ms",
    "p95_ms",
    "std_rel_pct",
    "gflops",
    "bw_gbs",
    "max_rel_err",
    "convert_ms",
    "fill_ratio_pct",
    "status",
]

SUMMARY_FIELDS = [
    "matrix_id",
    "config",
    "threads",
    "n",
    "m",
    "nnz",
    "median_ms",
    "repeat",
    "time_s",
    "speedup",
    "bw_gbs",
    "gflops",
    "status",
]

Task = Tuple[str, str, int]


def parse_threads(text: str) -> List[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise ValueError("thread counts must be positive")
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("empty thread list")
    return values


def build_grid(matrices: Sequence[str], l3_threads: Sequence[int]) -> List[Task]:
    tasks: List[Task] = []
    for mid in matrices:
        for cfg in SINGLE_THREAD_CONFIGS:
            tasks.append((mid, cfg, 1))
        for threads in l3_threads:
            tasks.append((mid, "L3", threads))
        for cfg in L4_CONFIGS:
            tasks.append((mid, cfg, 1))
    return tasks


def load_manifest(data_dir: Path) -> Dict[str, dict]:
    """Load matrix metadata (n, m, nnz) keyed by name, if manifest.json exists."""
    path = data_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    out: Dict[str, dict] = {}
    for entry in payload.get("matrices", []):
        if isinstance(entry, dict) and "name" in entry:
            out[str(entry["name"])] = entry
    return out


def resolve_driver(arg: Optional[str]) -> Path:
    if arg:
        path = Path(arg)
        if not path.is_file():
            raise SystemExit(
                "bench: driver not found: %s\n"
                "       build it first (make driver) or pass --driver <path>" % path
            )
        return path
    for candidate in ("tools/spmv_driver.exe", "tools/spmv_driver"):
        path = Path(candidate)
        if path.is_file():
            return path
    raise SystemExit(
        "bench: no driver found at tools/spmv_driver[.exe]; build it with "
        "'make driver' or pass --driver <path>"
    )


def fmt(value, spec: str) -> str:
    if value is None:
        return ""
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return ""


def run_driver(
    driver: Path,
    mtx: Path,
    config: str,
    threads: int,
    warmup: int,
    repeat: int,
    batch: int,
    matrix_id: str,
    timeout: float,
) -> Tuple[int, Optional[dict], str]:
    """Run one measurement; returns (returncode, parsed JSON or None, stderr)."""
    cmd = [
        str(driver),
        "--mtx",
        str(mtx),
        "--config",
        config,
        "--threads",
        str(threads),
        "--warmup",
        str(warmup),
        "--repeat",
        str(repeat),
        "--batch",
        str(batch),
        "--id",
        matrix_id,
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return -1, None, "timeout after %.0fs" % timeout
    except OSError as exc:
        return -1, None, "failed to execute driver: %s" % exc

    payload = None
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            break
        payload = None
    return proc.returncode, payload, proc.stderr.strip()


def success_row(payload: dict, task: Task, warmup: int, repeat: int) -> Dict[str, str]:
    mid, cfg, threads = task
    return {
        "matrix_id": str(payload.get("matrix_id", mid)),
        "config": str(payload.get("config", cfg)),
        "threads": str(payload.get("threads", threads)),
        "n": str(int(payload["n"])),
        "m": str(int(payload["m"])),
        "nnz": str(int(payload["nnz"])),
        "warmup": str(int(payload.get("warmup", warmup))),
        "repeat": str(int(payload.get("repeat", repeat))),
        "batch": str(int(payload.get("batch", 1))),
        "bytes_moved": str(int(round(float(payload["bytes_moved"])))),
        "median_ms": fmt(payload.get("median_ms"), ".6f"),
        "p95_ms": fmt(payload.get("p95_ms"), ".6f"),
        "std_rel_pct": fmt(payload.get("std_rel_pct"), ".3f"),
        "gflops": fmt(payload.get("gflops"), ".4f"),
        "bw_gbs": fmt(payload.get("bw_gbs"), ".3f"),
        "max_rel_err": fmt(payload.get("max_rel_err"), ".3e"),
        "convert_ms": fmt(payload.get("convert_ms"), ".3f"),
        "fill_ratio_pct": fmt(payload.get("fill_ratio_pct"), ".1f"),
        "status": str(payload.get("status", "ok")),
    }


def error_row(
    task: Task, warmup: int, repeat: int, meta: Optional[dict]
) -> Dict[str, str]:
    mid, cfg, threads = task
    meta = meta or {}
    row = {field: "" for field in RAW_FIELDS}
    row.update(
        {
            "matrix_id": mid,
            "config": cfg,
            "threads": str(threads),
            "n": str(meta.get("n", "")),
            "m": str(meta.get("m", "")),
            "nnz": str(meta.get("nnz", "")),
            "warmup": str(warmup),
            "repeat": str(repeat),
            "status": "error",
        }
    )
    return row


def write_summary(rows: Sequence[Dict[str, str]], summary_path: Path) -> None:
    baselines: Dict[str, float] = {}
    for row in rows:
        if row["config"] == "L0" and row["threads"] == "1" and row["status"] == "ok":
            try:
                baselines[row["matrix_id"]] = float(row["median_ms"])
            except ValueError:
                continue

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(SUMMARY_FIELDS)
        for row in rows:
            out = {
                "matrix_id": row["matrix_id"],
                "config": row["config"],
                "threads": row["threads"],
                "n": row["n"],
                "m": row["m"],
                "nnz": row["nnz"],
                "repeat": row["repeat"],
                "status": row["status"],
            }
            if row["status"] == "ok" and row["median_ms"]:
                median_ms = float(row["median_ms"])
                repeat = int(row["repeat"])
                out["median_ms"] = row["median_ms"]
                out["time_s"] = format(median_ms * repeat / 1000.0, ".6f")
                base = baselines.get(row["matrix_id"])
                if base and median_ms > 0.0:
                    out["speedup"] = format(base / median_ms, ".4f")
                else:
                    out["speedup"] = ""
                out["bw_gbs"] = row["bw_gbs"]
                out["gflops"] = row["gflops"]
            else:
                out["median_ms"] = ""
                out["time_s"] = ""
                out["speedup"] = ""
                out["bw_gbs"] = ""
                out["gflops"] = ""
            writer.writerow([out.get(field, "") for field in SUMMARY_FIELDS])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the full SpMV benchmark grid and write raw.csv/summary.csv"
    )
    parser.add_argument(
        "--driver",
        default=None,
        help="path to spmv_driver[.exe] (default: auto-detect under tools/)",
    )
    parser.add_argument(
        "--data",
        default="../spmvbench-docs/data",
        help="directory with M1-M5 .mtx files (default: ../spmvbench-docs/data)",
    )
    parser.add_argument(
        "--out",
        default="../spmvbench-docs/results/raw.csv",
        help="output CSV path (default: ../spmvbench-docs/results/raw.csv)",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="summary CSV path (default: summary.csv beside --out)",
    )
    parser.add_argument("--warmup", type=int, default=5, help="warmup runs (default: 5)")
    parser.add_argument(
        "--repeat", type=int, default=30, help="timed repeats per measurement (default: 30)"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=10,
        help="kernel calls per timed sample (default: 10; reduces Windows scheduling noise)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smoke mode: only M1_small and M4_powerlaw, repeat=5",
    )
    parser.add_argument(
        "--l3-threads",
        default="1,2,4,8,16",
        help="comma separated OpenMP thread counts for L3 (default: 1,2,4,8,16)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="per-invocation timeout in seconds (default: 1800)",
    )
    args = parser.parse_args(argv)

    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be >= 0 and --repeat >= 1")

    driver = resolve_driver(args.driver)
    data_dir = Path(args.data)
    out_path = Path(args.out)
    summary_path = (
        Path(args.summary) if args.summary else out_path.with_name("summary.csv")
    )

    matrices = QUICK_MATRICES if args.quick else MATRICES
    repeat = 5 if args.quick else args.repeat
    warmup = args.warmup
    try:
        l3_threads = parse_threads(args.l3_threads)
    except ValueError as exc:
        parser.error("--l3-threads: %s" % exc)

    missing = [mid for mid in matrices if not (data_dir / (mid + ".mtx")).is_file()]
    if missing:
        raise SystemExit(
            "bench: missing matrix file(s) in %s: %s\n"
            "       run scripts/gen_matrix.py --out %s first"
            % (data_dir, ", ".join(m + ".mtx" for m in missing), data_dir)
        )

    manifest = load_manifest(data_dir)
    tasks = build_grid(matrices, l3_threads)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    driver_display = driver.as_posix()
    errors: List[Tuple[str, str, int, str]] = []
    rows: List[Dict[str, str]] = []
    ok = 0
    t_start = time.perf_counter()

    print(
        "bench: driver=%s data=%s out=%s summary=%s"
        % (driver, data_dir, out_path, summary_path)
    )
    print(
        "grid: %d matrices x %d runs = %d measurements (warmup=%d, repeat=%d, batch=%d, quick=%s)"
        % (len(matrices), len(tasks) // len(matrices), len(tasks), warmup, repeat, args.batch, args.quick)
    )

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("# timestamp=%s driver=%s\n" % (stamp, driver_display))
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(RAW_FIELDS)

        for index, task in enumerate(tasks, start=1):
            mid, cfg, threads = task
            meta = manifest.get(mid)
            t0 = time.perf_counter()
            rc, payload, stderr = run_driver(
                driver,
                data_dir / (mid + ".mtx"),
                cfg,
                threads,
                warmup,
                repeat,
                args.batch,
                mid,
                args.timeout,
            )
            elapsed = time.perf_counter() - t0

            if rc == 0 and payload is not None and payload.get("status") == "ok":
                row = success_row(payload, task, warmup, repeat)
                ok += 1
                if meta is not None and row["nnz"] != str(meta.get("nnz", "")):
                    print(
                        "warning: %s %s nnz %s differs from manifest %s"
                        % (mid, cfg, row["nnz"], meta.get("nnz")),
                        file=sys.stderr,
                    )
            else:
                row = error_row(task, warmup, repeat, meta)
                if payload is not None:
                    message = str(payload.get("error") or payload.get("status") or "error")
                elif stderr:
                    message = stderr.replace("\n", " ")[:240]
                else:
                    message = "driver exit code %d without JSON output" % rc
                errors.append((mid, cfg, threads, message))
                print(
                    "[error] %s %s threads=%d: %s" % (mid, cfg, threads, message),
                    file=sys.stderr,
                    flush=True,
                )

            writer.writerow([row.get(field, "") for field in RAW_FIELDS])
            fh.flush()
            rows.append(row)

            print(
                "[%3d/%3d] %-12s %-4s t=%-2d status=%-5s median_ms=%-10s (%5.1fs)"
                % (
                    index,
                    len(tasks),
                    mid,
                    cfg,
                    threads,
                    row["status"],
                    row["median_ms"] if row["median_ms"] else "-",
                    elapsed,
                ),
                flush=True,
            )

    write_summary(rows, summary_path)
    total = time.perf_counter() - t_start

    print("")
    print("done: %d ok, %d error, %.1fs total" % (ok, len(errors), total))
    print("raw:     %s" % out_path)
    print("summary: %s" % summary_path)
    if errors:
        print("error rows (kept in raw.csv with status=error):")
        for mid, cfg, threads, message in errors:
            print("  - %s %s threads=%d: %s" % (mid, cfg, threads, message))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("bench: interrupted", file=sys.stderr)
        sys.exit(130)

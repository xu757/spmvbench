#!/usr/bin/env python3
"""Deterministic generator for the M1-M5 benchmark matrices (Matrix Market).

The five matrices are synthetic and fully reproducible from ``--seed``:
each matrix uses its own independent random stream derived from the base seed,
so generating a single matrix (``--only``) produces exactly the same file as a
full run.

Outputs (default ``--out ../spmvbench-docs/data``):
  * ``M1_small.mtx``   ... ``M5_grid5pt.mtx`` in Matrix Market coordinate format
  * ``manifest.json``  with per-matrix dimensions, nnz, row-length statistics,
                       CSR traffic estimate, density and SHA-256.

Example:
    python scripts/gen_matrix.py --out ../spmvbench-docs/data --seed 20261224
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

MTX_HEADER = "%%MatrixMarket matrix coordinate real general"
VALUE_MIN = 0.5
VALUE_SPAN = 1.5  # uniform(0.5, 2.0)

# Per-matrix stream derivation: avoids seeding all matrices with the same stream.
_VALUE_STREAM_SALT = 0x9E3779B9
_CHECK_STREAM_SALT = 0x5EED
_SEED_MULT = 1000003

MATRIX_SPECS = [
    {"name": "M1_small", "kind": "random", "n": 5000, "m": 5000, "per_row": 10},
    {"name": "M2_rand10", "kind": "random", "n": 300000, "m": 300000, "per_row": 10},
    {"name": "M3_band32", "kind": "band", "n": 200000, "m": 200000, "bandwidth": 32},
    {
        "name": "M4_powerlaw",
        "kind": "powerlaw",
        "n": 100000,
        "m": 100000,
        "mean_row_len": 20.0,
        "sigma": 0.9,
        "min_len": 1,
        "max_len": 2000,
    },
    {"name": "M5_grid5pt", "kind": "grid", "grid_side": 700},
]

MANIFEST_FIELDS = (
    "name",
    "n",
    "m",
    "nnz",
    "bytes_est",
    "min_row_len",
    "median_row_len",
    "max_row_len",
    "fill_ratio_pct",
    "file",
    "sha256",
)


def matrix_seed(base_seed: int, index: int) -> int:
    """Independent, stable 31-bit stream seed for matrix ``index`` (0-based)."""
    return (base_seed + _SEED_MULT * (index + 1)) & 0x7FFFFFFF


def resolve_dimensions(spec: dict) -> Tuple[int, int]:
    """Return (n, m) after expanding the grid shorthand."""
    if spec["kind"] == "grid":
        side = int(spec["grid_side"])
        return side * side, side * side
    return int(spec["n"]), int(spec["m"])


def plan_row_lengths(spec: dict, n: int, m: int, seed: int) -> List[int]:
    """Row lengths (number of stored nonzeros per row), before columns/values."""
    kind = spec["kind"]
    if kind == "random":
        return [int(spec["per_row"])] * n
    if kind == "band":
        return [int(spec["bandwidth"])] * n
    if kind == "powerlaw":
        mean = float(spec["mean_row_len"])
        sigma = float(spec["sigma"])
        mu = math.log(mean) - 0.5 * sigma * sigma  # E[X] = exp(mu + sigma^2/2)
        lo = max(1, int(spec["min_len"]))
        hi = min(int(spec["max_len"]), m)
        rng = random.Random(seed)
        lengths = []
        for _ in range(n):
            length = int(round(rng.lognormvariate(mu, sigma)))
            if length < lo:
                length = lo
            elif length > hi:
                length = hi
            lengths.append(length)
        return lengths
    if kind == "grid":
        side = int(spec["grid_side"])
        lengths = []
        for i in range(n):
            r, c = divmod(i, side)
            length = 1
            if r > 0:
                length += 1
            if r + 1 < side:
                length += 1
            if c > 0:
                length += 1
            if c + 1 < side:
                length += 1
            lengths.append(length)
        return lengths
    raise ValueError("unknown matrix kind: %s" % kind)


def iter_rows(
    spec: dict, n: int, m: int, lengths: Sequence[int], seed: int
) -> Iterable[Tuple[List[int], List[float]]]:
    """Yield (0-based column indices, values) for every row in order."""
    kind = spec["kind"]
    rng_cols = random.Random(seed)
    rng_vals = random.Random(seed ^ _VALUE_STREAM_SALT)

    if kind == "random":
        k = int(spec["per_row"])
        for _ in range(n):
            cols = sorted(rng_cols.sample(range(m), k))
            vals = [VALUE_MIN + VALUE_SPAN * rng_vals.random() for _ in range(k)]
            yield cols, vals
    elif kind == "band":
        band = int(spec["bandwidth"])
        for i in range(n):
            cols = sorted((i + d) % m for d in range(band))
            vals = [VALUE_MIN + VALUE_SPAN * rng_vals.random() for _ in range(band)]
            yield cols, vals
    elif kind == "powerlaw":
        for length in lengths:
            cols = sorted(rng_cols.sample(range(m), int(length)))
            vals = [
                VALUE_MIN + VALUE_SPAN * rng_vals.random() for _ in range(int(length))
            ]
            yield cols, vals
    elif kind == "grid":
        side = int(spec["grid_side"])
        for i in range(n):
            r, c = divmod(i, side)
            cols = []
            if r > 0:
                cols.append(i - side)
            if c > 0:
                cols.append(i - 1)
            cols.append(i)
            if c + 1 < side:
                cols.append(i + 1)
            if r + 1 < side:
                cols.append(i + side)
            cols.sort()
            vals = [VALUE_MIN + VALUE_SPAN * rng_vals.random() for _ in cols]
            yield cols, vals
    else:
        raise ValueError("unknown matrix kind: %s" % kind)


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_mtx(
    path: Path,
    name: str,
    spec: dict,
    n: int,
    m: int,
    nnz: int,
    lengths: Sequence[int],
    seed: int,
    base_seed: int,
) -> None:
    """Stream the matrix to ``path`` in Matrix Market coordinate format."""
    description = {
        "random": "uniform random columns per row",
        "band": "banded, columns i..i+%d-1 (mod m)" % int(spec.get("bandwidth", 0)),
        "powerlaw": "heavy-tailed row lengths (lognormal, truncated)",
        "grid": "%dx%d 5-point stencil grid" % (
            int(spec.get("grid_side", 0)),
            int(spec.get("grid_side", 0)),
        ),
    }[spec["kind"]]
    header = "\n".join(
        [
            MTX_HEADER,
            "%% name=%s; base_seed=%d; matrix_seed=%d" % (name, base_seed, seed),
            "%% %s; values uniform(0.5, 2.0) rounded to 6 decimals" % description,
            "%% rows ascending, column indices ascending within each row; 1-based",
            "%d %d %d" % (n, m, nnz),
        ]
    )
    buf: List[str] = []
    buf_size = 0
    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write(header + "\n")
        for i, (cols, vals) in enumerate(iter_rows(spec, n, m, lengths, seed)):
            row = i + 1
            for col, val in zip(cols, vals):
                buf.append("%d %d %.6f\n" % (row, col + 1, val))
            buf_size += len(cols)
            if buf_size >= 200000:
                fh.write("".join(buf))
                buf.clear()
                buf_size = 0
        if buf:
            fh.write("".join(buf))


def verify_mtx(
    path: Path, name: str, n: int, m: int, nnz: int, check_seed: int
) -> dict:
    """Check header, dimensions, nnz, ordering and 3 sampled rows of a file.

    Returns a dict with ``nnz``, ``sample_rows`` and per-row column lists for
    the three rows chosen with the deterministic check stream.
    """
    with path.open("r", encoding="ascii") as fh:
        first = fh.readline().rstrip("\n")
        if first != MTX_HEADER:
            raise ValueError("%s: bad header: %r" % (name, first))
        line = fh.readline()
        while line.startswith("%"):
            line = fh.readline()
        parts = line.split()
        if len(parts) != 3:
            raise ValueError("%s: malformed dimension line: %r" % (name, line))
        fn, fm, fnnz = (int(x) for x in parts)
        if (fn, fm, fnnz) != (n, m, nnz):
            raise ValueError(
                "%s: dimension mismatch: file (%d,%d,%d) vs expected (%d,%d,%d)"
                % (name, fn, fm, fnnz, n, m, nnz)
            )

        sample_rows = set(
            random.Random(check_seed ^ _CHECK_STREAM_SALT).sample(range(1, n + 1), 3)
        )
        samples = {r: [] for r in sample_rows}
        prev_row = 0
        prev_col = 0
        count = 0
        for line in fh:
            if not line.strip():
                continue
            p = line.split()
            if len(p) != 3:
                raise ValueError("%s: malformed entry line: %r" % (name, line[:80]))
            row = int(p[0])
            col = int(p[1])
            if row < prev_row:
                raise ValueError("%s: rows not ascending near entry %d" % (name, count))
            if row == prev_row and col <= prev_col:
                raise ValueError(
                    "%s: columns not strictly ascending in row %d" % (name, row)
                )
            if row > prev_row:
                prev_col = 0
            if not (1 <= row <= n) or not (1 <= col <= m):
                raise ValueError(
                    "%s: index out of range at entry %d: (%d,%d)" % (name, count, row, col)
                )
            if row in samples:
                samples[row].append(col)
            prev_row, prev_col = row, col
            count += 1
        if count != nnz:
            raise ValueError("%s: entry count %d != declared nnz %d" % (name, count, nnz))
        for row, cols in samples.items():
            if not cols:
                raise ValueError("%s: sampled row %d is empty" % (name, row))
            if any(b <= a for a, b in zip(cols, cols[1:])):
                raise ValueError("%s: duplicate/unsorted columns in row %d" % (name, row))
        return {"nnz": count, "sample_rows": sorted(samples), "sample_cols": samples}


def build_manifest_entry(
    name: str,
    spec: dict,
    n: int,
    m: int,
    lengths: Sequence[int],
    path: Path,
) -> dict:
    nnz = sum(lengths)
    bytes_est = 12 * nnz + 8 * (n + 1) + 8 * m + 8 * n
    median = statistics.median(lengths)
    if float(median).is_integer():
        median_out = int(median)
    else:
        median_out = median
    entry = {
        "name": name,
        "n": n,
        "m": m,
        "nnz": nnz,
        "bytes_est": bytes_est,
        "min_row_len": min(lengths),
        "median_row_len": median_out,
        "max_row_len": max(lengths),
        "fill_ratio_pct": round(100.0 * nnz / float(n * m), 8),
        "file": path.name,
        "sha256": sha256_of(path),
    }
    return entry


def select_specs(only: str) -> List[dict]:
    """Resolve ``--only`` (comma separated names or M1..M5 prefixes)."""
    wanted = [item.strip() for item in only.split(",") if item.strip()]
    selected = []
    for spec in MATRIX_SPECS:
        name = spec["name"]
        prefix = name.split("_", 1)[0]
        if name in wanted or prefix in wanted:
            selected.append(spec)
    if not selected:
        raise SystemExit("--only did not match any matrix: %s" % only)
    return selected


def main(argv: Sequence[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic M1-M5 Matrix Market files and manifest.json"
    )
    parser.add_argument(
        "--out",
        default="../spmvbench-docs/data",
        help="output directory for .mtx files and manifest.json "
        "(default: ../spmvbench-docs/data)",
    )
    parser.add_argument(
        "--seed", type=int, default=20261224, help="base random seed (default: 20261224)"
    )
    parser.add_argument(
        "--only",
        default=None,
        help="optional comma separated subset (names or M1..M5 prefixes); "
        "manifest then covers only the generated matrices",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = select_specs(args.only) if args.only else list(MATRIX_SPECS)
    entries = []
    t_all = time.perf_counter()
    print("output: %s  base seed: %d" % (out_dir.resolve(), args.seed))

    for spec in specs:
        name = spec["name"]
        index = MATRIX_SPECS.index(spec)
        seed = matrix_seed(args.seed, index)
        n, m = resolve_dimensions(spec)
        lengths = plan_row_lengths(spec, n, m, seed)
        nnz = sum(lengths)
        path = out_dir / (name + ".mtx")

        t0 = time.perf_counter()
        write_mtx(path, name, spec, n, m, nnz, lengths, seed, args.seed)
        t_gen = time.perf_counter() - t0
        size_mb = path.stat().st_size / 1e6

        t1 = time.perf_counter()
        check = verify_mtx(path, name, n, m, nnz, args.seed)
        t_chk = time.perf_counter() - t1

        entry = build_manifest_entry(name, spec, n, m, lengths, path)
        entries.append(entry)
        print(
            "  %-12s n=%-7d nnz=%-9d min/med/max row=%-4d/%-6s/%-5d "
            "gen=%5.1fs verify=%4.1fs (%.0f MB, 3 rows %s ok)"
            % (
                name,
                n,
                entry["nnz"],
                entry["min_row_len"],
                str(entry["median_row_len"]),
                entry["max_row_len"],
                t_gen,
                t_chk,
                size_mb,
                ",".join(str(r) for r in check["sample_rows"]),
            ),
            flush=True,
        )

    manifest = {
        "seed": args.seed,
        "generator": "scripts/gen_matrix.py",
        "format": "Matrix Market matrix coordinate real general (1-based)",
        "values": "uniform(0.5, 2.0), 6 decimal places",
        "seed_derivation": "matrix_seed = (seed + 1000003 * (index + 1)) mod 2^31, "
        "index in M1..M5 = 0..4",
        "bytes_est_formula": "12*nnz + 8*(n+1) + 8*m + 8*n",
        "fill_ratio_pct_definition": "100 * nnz / (n * m) (matrix density)",
        "matrices": entries,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")

    elapsed = time.perf_counter() - t_all
    print("manifest: %s (%d matrices)" % (manifest_path, len(entries)))
    print("done in %.1fs" % elapsed)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        print("gen_matrix: error: %s" % exc, file=sys.stderr)
        sys.exit(1)

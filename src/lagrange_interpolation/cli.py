"""
CLI entry point: load (x, y) samples from Excel, Lagrange-interpolate, classify shape.

Usage::
    python -m lagrange_interpolation path/to/data.xlsx
"""

from __future__ import annotations

import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from .classifier import R2_STRONG_THRESHOLD, classify_function, format_r2_line
from .interpolation import (
    evaluate_polynomial,
    format_polynomial_human_readable,
    lagrange_polynomial,
)


def _first_column_label(columns: pd.Index, logical_name: str) -> object:
    """Return the first column label whose normalized header matches ``logical_name``.

    Matching is case-insensitive and strips surrounding whitespace on header text.
    If multiple columns share the same normalized name, the leftmost column wins.

    Args:
        columns: ``DataFrame.columns`` from the loaded sheet.
        logical_name: Expected header, e.g. ``\"x\"`` or ``\"y\"``.

    Returns:
        The original column label (type preserved) for use with ``df[[label]]``.

    Raises:
        ValueError: If no column matches after normalization.
    """
    want = logical_name.strip().lower()
    for col in columns:
        if str(col).strip().lower() == want:
            return col
    raise ValueError(
        f"No column header matching {logical_name!r} (case-insensitive) after "
        f"normalization. Found: {list(columns)}"
    )


def load_xy_from_excel(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load numeric ``x`` and ``y`` columns from an Excel workbook.

    Expects headers ``x`` and ``y`` on the first row (case-insensitive). Rows with
    missing or non-numeric values are dropped. Non-finite values after coercion are
    rejected.

    Args:
        path: Filesystem path to a ``.xlsx`` or ``.xls`` file.

    Returns:
        A pair ``(xs, ys)`` of 1-D ``float64`` arrays with equal length, at least 2.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If ``.xls`` is used but ``xlrd`` is not installed.
        ValueError: If the format is unsupported, columns are missing, the file cannot
            be read, values are non-finite, or too few valid rows remain.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = p.suffix.lower()
    if suffix not in (".xlsx", ".xls"):
        raise ValueError(f"Unsupported format '{suffix}'. Use .xlsx or .xls.")

    try:
        if suffix == ".xlsx":
            df = pd.read_excel(path, engine="openpyxl")
        else:
            try:
                df = pd.read_excel(path, engine="xlrd")
            except ImportError as exc:
                raise ImportError(
                    "Reading legacy .xls requires 'xlrd' (version 2.0.1 or newer for "
                    "pandas 2.x). Install with:\n"
                    "  pip install xlrd==2.0.1"
                ) from exc
    except (KeyboardInterrupt, SystemExit, ImportError):
        raise
    except (OSError, ValueError, EmptyDataError, BadZipFile) as exc:
        raise ValueError(
            f"Could not read spreadsheet {path!r} (missing permissions, corrupt file, "
            f"or not a valid workbook): {exc}"
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Could not read spreadsheet {path!r}: {exc}"
        ) from exc

    if df.shape[1] < 1:
        raise ValueError("The spreadsheet appears to be empty.")

    try:
        x_column_key = _first_column_label(df.columns, "x")
        y_column_key = _first_column_label(df.columns, "y")
    except ValueError as exc:
        raise ValueError(
            "Expected column headers 'x' and 'y' on row 1 (case-insensitive). "
            f"Found: {list(df.columns)}"
        ) from exc

    xy = df[[x_column_key, y_column_key]].copy()
    xy.columns = ["x", "y"]
    xy["x"] = pd.to_numeric(xy["x"], errors="coerce")
    xy["y"] = pd.to_numeric(xy["y"], errors="coerce")
    xy = xy.dropna()

    if xy.shape[0] < 2:
        raise ValueError(
            "Need at least two valid numeric (x, y) rows after removing blanks "
            "and non-numeric cells."
        )

    xs = xy["x"].to_numpy(dtype=np.float64)
    ys = xy["y"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
        raise ValueError(
            "Data contains non-finite values (inf/nan) after cleaning; remove or fix "
            "those cells."
        )
    return xs, ys


def _prompt_x() -> float:
    """Read one evaluation abscissa from standard input.

    Returns:
        The user-entered value parsed as ``float``.

    Raises:
        ValueError: If the input cannot be parsed as a number.
    """
    raw = input("  Enter x value: ").strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Not a valid number: {raw!r}") from exc


def _configure_stdout_text() -> None:
    """Reconfigure ``sys.stdout`` to UTF-8 when supported (helps on Windows).

    Silently ignores failures so the CLI still runs on constrained environments.
    """
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            pass


def main(argv: list[str] | None = None) -> int:
    """Run the CLI: load data, interpolate, prompt for evaluation, classify.

    Args:
        argv: Optional argument list (excluding script name). Defaults to
            ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code: ``0`` on success, ``1`` on usage or recoverable errors.
    """
    _configure_stdout_text()
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print(
            "Usage: python -m lagrange_interpolation <path-to-excel>",
            file=sys.stderr,
        )
        return 1

    path = args[0]
    try:
        xs, ys = load_xy_from_excel(path)
    except (OSError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=== Lagrange Interpolation ===")
    n = xs.size
    print(f"Data points loaded: {n}")
    print(f"  x: {np.round(xs, 6).tolist()}")
    print(f"  y: {np.round(ys, 6).tolist()}")
    print()

    try:
        poly = lagrange_polynomial(xs, ys)
    except ValueError as exc:
        print(f"Interpolation failed: {exc}", file=sys.stderr)
        return 1

    pretty = format_polynomial_human_readable(poly)
    print("Interpolated Polynomial:")
    print(f"  P(x) = {pretty}")
    print()

    print("Evaluate P(x):")
    try:
        x_eval = _prompt_x()
    except (EOFError, ValueError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 1

    px = evaluate_polynomial(poly, x_eval)
    if not np.isfinite(px):
        print(
            "Warning: P(x) is not a finite number (overflow or invalid input).",
            file=sys.stderr,
        )
    print(f"  P({x_eval}) = {px:.6g}")
    print()

    print("=== Function Type Classification ===")
    try:
        results, best_raw, summary = classify_function(xs, ys, R2_STRONG_THRESHOLD)
    except ValueError as exc:
        print(f"Classification failed: {exc}", file=sys.stderr)
        return 1
    for r in results:
        is_best = r is best_raw
        print(format_r2_line(r, R2_STRONG_THRESHOLD, is_best))
    print()
    footer = f"  Best classification: {summary.name}"
    if summary.name == "Polynomial" and summary.extra:
        footer += f" ({summary.extra})"
    footer += f"  (R² = {summary.r_squared:.4f})"
    if summary.name.startswith("Unknown") and summary.extra:
        footer += f"  — {summary.extra}"
    print(footer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

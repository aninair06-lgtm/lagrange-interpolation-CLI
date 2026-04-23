"""
Lagrange interpolation from first principles.

This module builds the unique polynomial of degree at most (n - 1) that passes
through n distinct points using the classical Lagrange basis formulation.
Polynomial arithmetic uses NumPy's polynomial type for numerical stability,
not a one-shot ``polyfit`` shortcut.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.polynomial import Polynomial


def lagrange_polynomial(xs: Sequence[float], ys: Sequence[float]) -> Polynomial:
    """Construct the Lagrange interpolating polynomial through given nodes.

    Uses the explicit formula
    :math:`P(x) = \\sum_i y_i L_i(x)` with basis polynomials :math:`L_i` that are
    one at :math:`x_i` and zero at all other nodes.

    Args:
        xs: Distinct x-coordinates (same length as ``ys``).
        ys: y-values at each x-coordinate.

    Returns:
        A ``numpy.polynomial.Polynomial`` in ascending-power coefficient order.

    Raises:
        ValueError: If lengths differ, fewer than two points are given, x-values
            are not distinct, or a denominator is numerically ill-conditioned.
    """
    x_arr = np.asarray(xs, dtype=np.float64).ravel()
    y_arr = np.asarray(ys, dtype=np.float64).ravel()

    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same length.")
    if x_arr.size < 2:
        raise ValueError("At least two data points are required for interpolation.")
    if np.unique(x_arr).size != x_arr.size:
        raise ValueError("x values must be distinct for Lagrange interpolation.")

    n = x_arr.size
    total = Polynomial([0.0])

    for i in range(n):
        roots = np.concatenate((x_arr[:i], x_arr[i + 1 :]))
        li = Polynomial.fromroots(roots)
        denom = float(np.prod(x_arr[i] - roots))
        if abs(denom) < 1e-15:
            raise ValueError("Ill-conditioned Lagrange denominator (nearly duplicate x).")
        li = li / denom
        total += y_arr[i] * li

    coef = total.coef.copy()
    for k in range(len(coef) - 1, 0, -1):
        if abs(coef[k]) < 1e-10 * (np.max(np.abs(coef)) + 1.0):
            coef[k] = 0.0
        else:
            break
    while len(coef) > 1 and coef[-1] == 0.0:
        coef = coef[:-1]
    return Polynomial(coef)


def _term_body(mag: float, power: int, variable: str, decimals: int) -> str:
    """Format the variable part of a single polynomial term for display.

    Args:
        mag: Absolute magnitude of the coefficient (non-negative).
        power: Exponent of the variable for this term.
        variable: Name of the indeterminate (for example ``x``).
        decimals: Number of decimal places for numeric parts.

    Returns:
        A fragment such as ``3.00x^2`` or plain ``x`` when the slope is implicit.
    """
    if power == 0:
        return f"{mag:.{decimals}f}"
    if power == 1:
        if mag == 1.0:
            return variable
        return f"{mag:.{decimals}f}{variable}"
    if mag == 1.0:
        return f"{variable}^{power}"
    return f"{mag:.{decimals}f}{variable}^{power}"


def format_polynomial_human_readable(
    poly: Polynomial,
    variable: str = "x",
    decimals: int = 2,
) -> str:
    """Format a ``Polynomial`` as a human-readable string in descending powers.

    Args:
        poly: Polynomial in NumPy ascending-coefficient convention.
        variable: Symbol name for the indeterminate.
        decimals: Rounding for displayed coefficients.

    Returns:
        A string like ``3.00x^2 + 1.00x + 2.00``, or ``0.00`` if all terms vanish.
        A trailing zero constant is omitted when higher-degree terms are already shown
        (e.g. ``x^2`` instead of ``x^2 + 0.00``).
    """
    coef = poly.coef
    parts: list[str] = []
    first = True

    for power in range(len(coef) - 1, -1, -1):
        c = float(coef[power])
        if abs(c) < 1e-12 and power > 0:
            continue
        c_disp = round(c, decimals)
        if abs(c_disp) == 0.0 and power > 0:
            continue
        # Omit a trailing zero constant when higher-degree terms are already shown.
        if abs(c_disp) == 0.0 and power == 0 and parts:
            continue

        mag = abs(c_disp)
        body = _term_body(mag, power, variable, decimals)

        if first:
            parts.append(("-" if c_disp < 0 else "") + body)
            first = False
        else:
            sign = "+" if c_disp >= 0 else "-"
            parts.append(f" {sign} {body}")

    if not parts:
        return f"{0:.{decimals}f}"
    return "".join(parts)


def evaluate_polynomial(poly: Polynomial, x: float) -> float:
    """Evaluate a NumPy ``Polynomial`` at a scalar point.

    Args:
        poly: Polynomial to evaluate.
        x: Evaluation point.

    Returns:
        The real value ``poly(x)`` as a Python ``float``. For extreme ``x``, the
        result may overflow to ``inf`` or lose precision.

    """
    return float(poly(x))

"""
Heuristic classification of discrete (x, y) data into common functional forms.

Linear, polynomial, and logarithmic (in log x) candidates use NumPy least-squares
polynomial fits; exponential and power-law models use ``scipy.optimize.curve_fit``.
R² is reported for each row; the applicable fit with the highest R² is marked best,
and values above a fixed threshold are highlighted as strong matches.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

# R² above this is treated as a strong structural match for display.
R2_STRONG_THRESHOLD = 0.99


def _pass_fail_marks() -> tuple[str, str]:
    """Return Unicode or ASCII marks for pass/fail in terminal tables.

    Returns:
        A pair ``(ok_mark, bad_mark)`` such as checkmark/cross, or ``[+]/[-]``
        if the stdout encoding cannot represent Unicode.
    """
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "\u2713".encode(enc)
        "\u2717".encode(enc)
        return "\u2713", "\u2717"
    except UnicodeEncodeError:
        return "[+]", "[-]"


@dataclass(frozen=True)
class FitResult:
    """Outcome of fitting one model family to the data.

    Attributes:
        name: Human-readable model label (e.g. ``Linear``).
        r_squared: Coefficient of determination for this fit when applicable.
        extra: Optional detail (e.g. polynomial degree or failure reason).
        applicable: ``False`` if constraints rule out the model (e.g. non-positive y
            for exponential); R² may be placeholder when not applicable.
    """

    name: str
    r_squared: float
    extra: str = ""
    applicable: bool = True


def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination R² = 1 - SS_res / SS_tot.

    Args:
        y_true: Observed values (any shape; flattened internally).
        y_pred: Predicted values (same length as ``y_true`` after flattening).

    Returns:
        R² in ``[0, 1]`` in typical settings; ``1.0`` if variance of ``y_true`` is
        negligible and residuals are near zero.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-15:
        return 1.0 if ss_res < 1e-15 else 0.0
    return 1.0 - ss_res / ss_tot


def _fit_linear(x: np.ndarray, y: np.ndarray) -> FitResult:
    """Fit a degree-1 polynomial and return its R².

    Args:
        x: Sample abscissas.
        y: Sample ordinates (same length as ``x``).

    Returns:
        ``FitResult`` with name ``Linear`` and the corresponding R², or a
        non-applicable row if the least-squares fit fails numerically.
    """
    try:
        coeffs = np.polyfit(x, y, 1)
    except np.linalg.LinAlgError:
        return FitResult("Linear", 0.0, extra="fit failed (singular design)", applicable=False)
    y_hat = np.polyval(coeffs, x)
    return FitResult("Linear", _r_squared(y, y_hat))


def _best_polynomial_degree(x: np.ndarray, y: np.ndarray) -> tuple[int, float]:
    """Choose polynomial degree by maximizing adjusted R² over admissible degrees.

    Degrees considered are ``1 .. min(10, n - 2)`` so that ``n > degree + 1``.
    If that range is empty, falls back to a linear fit.

    Args:
        x: Sample abscissas.
        y: Sample ordinates.

    Returns:
        ``(best_degree, r_squared)`` for the chosen polynomial fit.
    """
    n = x.size
    max_degree = min(10, n - 2)
    if max_degree < 1:
        try:
            coeffs = np.polyfit(x, y, 1)
        except np.linalg.LinAlgError:
            return 1, 0.0
        y_hat = np.polyval(coeffs, x)
        return 1, _r_squared(y, y_hat)

    best_deg = 1
    best_adj = -np.inf

    for deg in range(1, max_degree + 1):
        if n <= deg + 1:
            break
        try:
            coeffs = np.polyfit(x, y, deg)
        except np.linalg.LinAlgError:
            continue
        y_hat = np.polyval(coeffs, x)
        r2 = _r_squared(y, y_hat)
        adj = 1.0 - (1.0 - r2) * (n - 1) / (n - deg - 1)
        if adj > best_adj:
            best_adj = adj
            best_deg = deg

    try:
        coeffs = np.polyfit(x, y, best_deg)
    except np.linalg.LinAlgError:
        return best_deg, 0.0
    y_hat = np.polyval(coeffs, x)
    r2 = _r_squared(y, y_hat)
    return best_deg, r2


def _fit_polynomial(x: np.ndarray, y: np.ndarray) -> FitResult:
    """Fit the best polynomial by adjusted R² and report ordinary R².

    Args:
        x: Sample abscissas.
        y: Sample ordinates.

    Returns:
        ``FitResult`` named ``Polynomial`` with chosen degree in ``extra``.
    """
    deg, r2 = _best_polynomial_degree(x, y)
    return FitResult("Polynomial", r2, extra=f"degree {deg}")


def _model_exp(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Exponential model ``a * exp(b * x)`` for ``curve_fit``.

    Args:
        x: Sample abscissas.
        a: Scale parameter.
        b: Rate parameter.

    Returns:
        Predicted ordinates at each ``x``.
    """
    return a * np.exp(b * x)


def _fit_exponential(x: np.ndarray, y: np.ndarray) -> FitResult:
    """Fit ``y ≈ a * exp(b * x)`` when all ``y`` are strictly positive.

    Args:
        x: Sample abscissas.
        y: Sample ordinates.

    Returns:
        ``FitResult`` for exponential model, or a non-applicable row if constraints
        or optimization fail.
    """
    if np.any(y <= 0):
        return FitResult("Exponential", 0.0, extra="y must be > 0", applicable=False)
    try:
        p0 = (float(np.median(y)), 0.01)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(
                _model_exp,
                x,
                y,
                p0=p0,
                maxfev=20000,
            )
        y_hat = _model_exp(x, *popt)
        if np.any(~np.isfinite(y_hat)):
            return FitResult("Exponential", 0.0, extra="non-finite prediction", applicable=False)
        return FitResult("Exponential", _r_squared(y, y_hat))
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return FitResult("Exponential", 0.0, extra="fit failed (no convergence)", applicable=False)


def _fit_logarithmic(x: np.ndarray, y: np.ndarray) -> FitResult:
    """Fit ``y`` as affine in ``log(x)`` (requires all ``x > 0``).

    Args:
        x: Sample abscissas.
        y: Sample ordinates.

    Returns:
        ``FitResult`` for logarithmic model, or non-applicable if any ``x <= 0``.
    """
    if np.any(x <= 0):
        return FitResult("Logarithmic", 0.0, extra="x must be > 0", applicable=False)
    lx = np.log(x)
    try:
        coeffs = np.polyfit(lx, y, 1)
    except np.linalg.LinAlgError:
        return FitResult("Logarithmic", 0.0, extra="fit failed (singular design)", applicable=False)
    y_hat = np.polyval(coeffs, lx)
    return FitResult("Logarithmic", _r_squared(y, y_hat))


def _model_power(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Power-law model ``a * x**b`` for ``curve_fit``.

    Args:
        x: Sample abscissas (must be positive for real powers).
        a: Scale parameter.
        b: Exponent.

    Returns:
        Predicted ordinates at each ``x``.
    """
    return a * np.power(x, b)


def _fit_power_law(x: np.ndarray, y: np.ndarray) -> FitResult:
    """Fit ``y ≈ a * x**b`` when all ``x`` and ``y`` are strictly positive.

    Args:
        x: Sample abscissas.
        y: Sample ordinates.

    Returns:
        ``FitResult`` for power law, or non-applicable if constraints or optimization fail.
    """
    if np.any(x <= 0) or np.any(y <= 0):
        return FitResult("Power Law", 0.0, extra="x,y must be > 0", applicable=False)
    try:
        p0 = (1.0, 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(
                _model_power,
                x,
                y,
                p0=p0,
                maxfev=20000,
            )
        y_hat = _model_power(x, *popt)
        if np.any(~np.isfinite(y_hat)):
            return FitResult("Power Law", 0.0, extra="non-finite prediction", applicable=False)
        return FitResult("Power Law", _r_squared(y, y_hat))
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return FitResult("Power Law", 0.0, extra="fit failed (no convergence)", applicable=False)


def classify_function(
    xs: np.ndarray,
    ys: np.ndarray,
    r2_threshold: float = R2_STRONG_THRESHOLD,
) -> tuple[list[FitResult], FitResult, FitResult]:
    """Run all model families and pick best / summary rows for display.

    Args:
        xs: Sample abscissas (array-like; coerced to 1-D ``float64``).
        ys: Sample ordinates (same length as ``xs``).
        r2_threshold: Minimum R² for the summary to name a concrete model; otherwise
            ``Unknown / Complex`` is reported while still listing best attempt.

    Returns:
        A triple ``(results, best_raw, summary)`` where:

        * ``results`` lists ``FitResult`` rows in fixed order: Linear, Polynomial,
          Exponential, Logarithmic, Power Law.
        * ``best_raw`` is the applicable ``FitResult`` with highest R² (used for
          the ``<< BEST FIT`` marker).
        * ``summary`` is the footer label: either a strong match or
          ``Unknown / Complex`` with explanatory ``extra`` when below threshold.

    Raises:
        ValueError: If ``xs`` and ``ys`` have different lengths after coercion.
    """
    x = np.asarray(xs, dtype=np.float64).ravel()
    y = np.asarray(ys, dtype=np.float64).ravel()
    if x.size != y.size:
        raise ValueError(
            f"x and y must have the same length after flattening (got {x.size} and {y.size})."
        )

    results: list[FitResult] = [
        _fit_linear(x, y),
        _fit_polynomial(x, y),
        _fit_exponential(x, y),
        _fit_logarithmic(x, y),
        _fit_power_law(x, y),
    ]

    applicable = [r for r in results if r.applicable]
    if not applicable:
        unknown = FitResult("Unknown / Complex", 0.0, extra="no applicable models")
        return results, unknown, unknown

    best_raw = max(applicable, key=lambda r: r.r_squared)
    if best_raw.r_squared < r2_threshold:
        summary = FitResult(
            "Unknown / Complex",
            best_raw.r_squared,
            extra=f"best attempt: {best_raw.name}",
        )
    else:
        summary = best_raw

    return results, best_raw, summary


def format_r2_line(
    result: FitResult,
    r2_threshold: float,
    is_best: bool,
) -> str:
    """Format one classification row for terminal output.

    Args:
        result: Row to render.
        r2_threshold: Threshold for strong-match checkmark vs cross.
        is_best: Whether this row is the overall best applicable model.

    Returns:
        A single line string including name, R², marks, optional ``extra``, and
        ``<< BEST FIT`` when ``is_best``.
    """
    ok_mark, bad_mark = _pass_fail_marks()
    if not result.applicable:
        return f"  {result.name:12}  (n/a: {result.extra})"

    strong = result.r_squared >= r2_threshold
    mark = ok_mark if strong else bad_mark
    best_tag = "  << BEST FIT" if is_best else ""
    extra_suffix = f"  ({result.extra})" if result.extra else ""
    return (
        f"  {result.name:12}  R² = {result.r_squared:.4f}  {mark}"
        f"{extra_suffix}{best_tag}"
    )

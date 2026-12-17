# Student responsibility: Hassan Sebai Mohamed
# Assigned work: Composite Trapezoidal and Simpson's 1/3 rules, energy conversion, and Richardson estimate.
# and the Richardson estimate for trapezoidal error.

"""Role F -- numerical integration and accumulated quantities (Lecture 7)."""
import numpy as np


def _check_xy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if len(x) < 2:
        raise ValueError("need at least 2 points")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must be finite (fill or remove missing values first)")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing (sorted, no repeated timestamps)")
    return x, y


def trapz(x, y):
    """Composite trapezoid rule; works for unequal spacing. Error O(h^2)."""
    x, y = _check_xy(x, y)
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))


def simpson(x, y):
    """Composite Simpson 1/3 rule. Error O(h^4).

    Requires equally spaced x AND an even number of intervals (odd number of points).
    """
    x, y = _check_xy(x, y)
    n = len(x) - 1  # number of intervals
    if n % 2 != 0:
        raise ValueError(f"Simpson needs an even number of intervals, got {n}")
    steps = np.diff(x)
    if not np.allclose(steps, steps[0], rtol=1e-9, atol=0):
        raise ValueError("Simpson needs equally spaced x values")
    h = steps[0]
    return float(h / 3.0 * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2])))


def trapz_error_estimate(x, y):
    """Richardson estimate of the trapezoid error: (T_h - T_2h) / 3.

    The result is the estimated CORRECTION I - T_h (so its magnitude is the error
    size and its sign says which way the trapezoid is off).  T_2h uses every
    second point, which needs an even number of intervals.
    Valid when the error behaves like C*h^2.
    """
    x, y = _check_xy(x, y)
    if (len(x) - 1) % 2 != 0:
        raise ValueError("need an even number of intervals to halve the resolution")
    return (trapz(x, y) - trapz(x[::2], y[::2])) / 3.0


def energy_kwh(t_minutes, power_kw, method="simpson"):
    """Total energy in kWh from power in kW sampled at times in MINUTES.

    The unit conversion is the point: kW x hours = kWh, so minutes are divided by 60.
    """
    t_hours = np.asarray(t_minutes, dtype=float) / 60.0
    rule = {"trapezoid": trapz, "simpson": simpson}.get(method)
    if rule is None:
        raise ValueError("method must be 'trapezoid' or 'simpson'")
    return rule(t_hours, power_kw)

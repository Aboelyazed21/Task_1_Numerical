# Student responsibility: Ahmed Mohamed Ahmed Abdelhafez
# Assigned work: linear interpolation/extrapolation, missing-value estimation, and confidence notes.

"""Role B -- linear interpolation and missing-value estimation (Lecture 3)."""
import math

import numpy as np


def interpolate(x, y, x_new):
    """Piecewise-linear estimate of y at x_new.

    Returns a dict with the value, whether it is an 'interpolation' (inside the
    data range) or an 'extrapolation' (outside), and an error estimate.

    Error estimate: the linear-interpolation error is
        E(x) = f''(xi)/2 * (x - x_i)(x - x_{i+1})
    and f'' is approximated by 2 * (second divided difference) of three
    neighbouring points.  Inside the range |(x-x_i)(x-x_{i+1})| <= h^2/4;
    outside it grows quickly, which is why extrapolation is less trustworthy.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if len(x) < 2:
        raise ValueError("need at least 2 points")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must be finite (remove NaN/missing values first)")
    if not math.isfinite(x_new):
        raise ValueError("x_new must be finite")

    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(x) == 0):
        raise ValueError("repeated x values: the interpolant is not a function of x")

    kind = "interpolation" if x[0] <= x_new <= x[-1] else "extrapolation"

    # segment i such that x[i] <= x_new <= x[i+1]; for outside points use the end segment
    i = int(np.searchsorted(x, x_new, side="right")) - 1
    i = min(max(i, 0), len(x) - 2)
    x1, x2, y1, y2 = x[i], x[i + 1], y[i], y[i + 1]
    value = y1 + (y2 - y1) * (x_new - x1) / (x2 - x1)

    # error estimate from a neighbouring third point
    err = float("nan")
    if len(x) >= 3:
        j = i if i + 2 < len(x) else i - 1
        xa, xb, xc = x[j], x[j + 1], x[j + 2]
        ya, yb, yc = y[j], y[j + 1], y[j + 2]
        d2 = ((yc - yb) / (xc - xb) - (yb - ya) / (xb - xa)) / (xc - xa)  # f[xa,xb,xc]
        err = abs(d2) * abs((x_new - x1) * (x_new - x2))

    return {"value": float(value), "kind": kind, "bracket": (float(x1), float(x2)),
            "error_estimate": float(err),
            "note": ("inside the data range" if kind == "interpolation"
                     else "OUTSIDE the data range: trend is assumed to continue; low confidence")}


def fill_missing(x, y):
    """Return a copy of y with each non-finite sample linearly estimated.

    Every estimate is calculated from the original finite observations, not from
    previously filled values. The returned dictionary maps sample indices to the
    full interpolation result so the caller can preserve an audit trail.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("x must contain at least two finite timestamps")
    if np.any(np.diff(np.sort(x)) == 0):
        raise ValueError("repeated x values are not allowed")
    observed = np.isfinite(y)
    if np.count_nonzero(observed) < 2:
        raise ValueError("at least two finite y observations are required")
    filled = y.copy()
    estimates = {}
    for index in np.flatnonzero(~observed):
        result = interpolate(x[observed], y[observed], float(x[index]))
        filled[index] = result["value"]
        estimates[int(index)] = result
    return filled, estimates

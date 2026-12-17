# Student responsibility: Aboelyazed Hatem Aboelyazed
# Assigned work: finite-difference derivatives, sampled rates, and step-size study.

"""Role E -- finite differences and rate of change (Lecture 6)."""
import math

import numpy as np


def _check_h(h):
    if isinstance(h, bool) or not isinstance(h, (int, float, np.floating, np.integer)):
        raise TypeError("h must be a real number")
    if not math.isfinite(h) or h <= 0:
        raise ValueError(f"h must be a finite positive number, got {h}")


def forward_diff(f, x, h):
    """f'(x) ~ [f(x+h) - f(x)] / h        truncation error O(h)."""
    _check_h(h)
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    """f'(x) ~ [f(x) - f(x-h)] / h        truncation error O(h)."""
    _check_h(h)
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    """f'(x) ~ [f(x+h) - f(x-h)] / (2h)   truncation error O(h^2)."""
    _check_h(h)
    return (f(x + h) - f(x - h)) / (2.0 * h)


def second_diff(f, x, h):
    """f''(x) ~ [f(x+h) - 2 f(x) + f(x-h)] / h^2   truncation error O(h^2)."""
    _check_h(h)
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)


def sampled_derivative(y, h):
    """Rate of change from equally spaced samples y_0..y_n (spacing h).

    Interior points use the central difference; the two end points can only use
    a one-sided difference, so they are less accurate (O(h) instead of O(h^2)).
    """
    _check_h(h)
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 3:
        raise ValueError("need a 1-D array with at least 3 samples")
    if not np.all(np.isfinite(y)):
        raise ValueError("samples must be finite (fill or remove missing values first)")
    d = np.empty_like(y)
    d[1:-1] = (y[2:] - y[:-2]) / (2.0 * h)
    d[0] = (y[1] - y[0]) / h
    d[-1] = (y[-1] - y[-2]) / h
    return d


def h_study(f, df_exact, x, hs):
    """Table of error against step size h for forward and central differences.

    Large h  -> truncation error dominates (error shrinks as h shrinks).
    Tiny h   -> rounding error dominates (f(x+h)-f(x) loses digits; error grows).
    """
    rows = []
    for h in hs:
        fwd, cen = forward_diff(f, x, h), central_diff(f, x, h)
        exact = df_exact(x)
        fe, ce = abs(fwd - exact), abs(cen - exact)
        scale = abs(exact) if exact != 0 else 1.0
        rows.append({"h": h, "forward": fwd, "forward_error": fe,
                     "forward_rel_error": fe / scale,
                     "central": cen, "central_error": ce,
                     "central_rel_error": ce / scale})
    return rows


def plot_h_study(f, df_exact, x, path):
    """Log-log error curve: the V shape shows truncation vs rounding."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = np.logspace(-14, 0, 57)
    rows = h_study(f, df_exact, x, hs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(hs, [r["forward_error"] + 1e-18 for r in rows], label="forward  (truncation ~ h)")
    ax.loglog(hs, [r["central_error"] + 1e-18 for r in rows], label="central  (truncation ~ h^2)")
    ax.set_xlabel("step size h"); ax.set_ylabel("absolute error")
    ax.set_title("Finite differences: truncation (right) vs rounding (left)")
    ax.grid(alpha=.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

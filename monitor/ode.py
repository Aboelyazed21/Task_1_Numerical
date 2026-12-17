# Student responsibility: Hassan Sebai Mohamed
# Assigned work: Euler and fourth-order Runge-Kutta solvers, exact-solution comparison,
# and numerical error reporting.

"""Role G -- simulating change over time with ODEs (Lecture 8).

Solve y' = f(t, y), y(t0) = y0 on [t0, t_end] with a fixed step h.
Both solvers return the whole path, not just the last value.
"""
import math

import numpy as np


def _setup(t0, y0, t_end, h):
    for name, v in (("t0", t0), ("y0", y0), ("t_end", t_end), ("h", h)):
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite")
    if h <= 0:
        raise ValueError("h must be positive")
    if t_end <= t0:
        raise ValueError("t_end must be greater than t0")
    n = int(round((t_end - t0) / h))
    if n < 1 or abs(n * h - (t_end - t0)) > 1e-9 * max(1.0, t_end - t0):
        raise ValueError(f"h={h} does not divide the interval [{t0}, {t_end}] into whole steps")
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    return n, t, y


def euler_solve(f, t0, y0, t_end, h):
    """Forward Euler: y_{n+1} = y_n + h f(t_n, y_n). Global error O(h)."""
    n, t, y = _setup(t0, y0, t_end, h)
    for i in range(n):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return {"t": t, "y": y, "h": h, "steps": n, "method": "euler"}


def rk4_solve(f, t0, y0, t_end, h):
    """Classical Runge-Kutta 4: four slope evaluations per step. Global error O(h^4)."""
    n, t, y = _setup(t0, y0, t_end, h)
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return {"t": t, "y": y, "h": h, "steps": n, "method": "rk4"}


def compare_with_exact(f, exact, t0, y0, t_end, hs):
    """Run both solvers for each h and report the error against the exact solution."""
    rows = []
    for h in hs:
        for solver in (euler_solve, rk4_solve):
            res = solver(f, t0, y0, t_end, h)
            err = np.abs(res["y"] - exact(res["t"]))
            rows.append({"method": res["method"], "h": h, "steps": res["steps"],
                         "final": float(res["y"][-1]), "exact_final": float(exact(res["t"][-1])),
                         "final_error": float(err[-1]), "max_error": float(err.max()),
                         "path": res})
    return rows


def plot_comparison(rows, exact, t0, t_end, path, ylabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tt = np.linspace(t0, t_end, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(tt, exact(tt), "k-", lw=2, label="exact")
    for r in rows:
        ax1.plot(r["path"]["t"], r["path"]["y"], "--" if r["method"] == "euler" else ":",
                 label=f"{r['method']} h={r['h']:g}")
        ax2.semilogy(r["path"]["t"], np.abs(r["path"]["y"] - exact(r["path"]["t"])) + 1e-16,
                     label=f"{r['method']} h={r['h']:g}")
    ax1.set_xlabel("time (min)"); ax1.set_ylabel(ylabel); ax1.legend(); ax1.grid(alpha=.3)
    ax2.set_xlabel("time (min)"); ax2.set_ylabel("absolute error"); ax2.legend(); ax2.grid(alpha=.3, which="both")
    ax1.set_title("Trajectories"); ax2.set_title("Error vs exact solution")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

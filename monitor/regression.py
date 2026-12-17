# Student responsibility: Ahmed Mohamed Ahmed Abdelhafez
# Assigned work: least-squares power trend, exponential queue fit, and fit diagnostics.

"""Role C -- least squares and trend (Lecture 4).

Model: y = a + b*x, with a = intercept, b = slope (units: y-units per x-unit).
Normal equations solved by hand:
    b = S_xy / S_xx,   a = y_mean - b * x_mean
"""
import numpy as np


def _check_xy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if len(x) < 2:
        raise ValueError("need at least 2 points")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must be finite (remove NaN/missing values first)")
    return x, y


def line_fit(x, y):
    """Least-squares line. Returns a, b, fitted values, residuals, SSE, R^2."""
    x, y = _check_xy(x, y)
    xm, ym = x.mean(), y.mean()
    sxx = np.sum((x - xm) ** 2)
    if sxx == 0:
        raise ValueError("all x values are equal: slope is undefined")
    b = np.sum((x - xm) * (y - ym)) / sxx
    a = ym - b * xm
    y_hat = a + b * x
    resid = y - y_hat
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    return {"a": float(a), "b": float(b), "y_hat": y_hat, "residuals": resid,
            "sse": sse, "r2": r2, "n": len(x)}


def fit_exponential(x, y):
    """Fit y = A * exp(r*x) by a straight-line fit of ln(y) against x.

    Needs y > 0.  The log transform turns multiplicative (percentage) noise into
    roughly constant noise, so the straight-line fit is appropriate.
    """
    x, y = _check_xy(x, y)
    if np.any(y <= 0):
        raise ValueError("exponential fit needs y > 0 everywhere")
    res = line_fit(x, np.log(y))
    return {"A": float(np.exp(res["a"])), "r": res["b"], "log_fit": res}


def plot_line_fit(x, y, result, path, xlabel, ylabel, title):
    """Observations, fitted line, and residuals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(x, y, "o", ms=4, label="observations")
    ax1.plot(x, result["y_hat"], "-", label=f"fit: y = {result['a']:.3f} + {result['b']:.4f} x")
    ax1.set_ylabel(ylabel); ax1.set_title(title); ax1.legend(); ax1.grid(alpha=.3)
    ax2.axhline(0, color="k", lw=.8)
    ax2.plot(x, result["residuals"], "o", ms=3)
    ax2.set_xlabel(xlabel); ax2.set_ylabel("residual"); ax2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

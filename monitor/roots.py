# Student responsibility: Aboelyazed Hatem Aboelyazed
# Assigned work: Bisection and Newton-Raphson root-finding methods and safeguards.

"""Role D -- root finding and the decision point (Lecture 5)."""
import math


def bisection(f, a, b, tol=1e-8, max_iter=200):
    """Bisection on [a, b]; requires a sign change.

    The n-th midpoint is within (b-a)/2^n of the root, so the error bound is known
    in advance and needs no knowledge of f'.
    """
    if not (math.isfinite(a) and math.isfinite(b)) or a >= b:
        raise ValueError("need finite a < b")
    if tol <= 0:
        raise ValueError("tol must be positive")
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"no sign change on [{a}, {b}]: f(a)={fa:.4g}, f(b)={fb:.4g}; "
                         "bisection cannot guarantee a root")
    history = []
    if fa == 0 or fb == 0:
        r = a if fa == 0 else b
        return {"root": r, "iterations": 0, "error_bound": 0.0, "residual": 0.0,
                "converged": True, "method": "bisection", "history": history}
    n, root, bound, converged = 0, 0.5 * (a + b), 0.5 * (b - a), False
    while n < max_iter:
        n += 1
        m = 0.5 * (a + b)
        fm = f(m)
        history.append(m)
        root, bound = m, 0.5 * (b - a)      # |m - true root| <= half the current interval
        if fm == 0:
            bound, converged = 0.0, True
            break
        if bound < tol:
            converged = True
            break
        if fa * fm < 0:
            b = m
        else:
            a, fa = m, fm
    return {"root": root, "iterations": n, "error_bound": bound, "residual": abs(f(root)),
            "converged": converged, "method": "bisection", "history": history}


def newton(f, df, x0, tol=1e-8, max_iter=50):
    """Newton's method x_{k+1} = x_k - f(x_k)/f'(x_k).

    Fast (quadratic) near a simple root but not guaranteed: a zero derivative or
    a poor start can fail, which is reported rather than hidden.
    """
    if not math.isfinite(x0):
        raise ValueError("x0 must be finite")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    x = x0
    history = [x]
    for k in range(1, max_iter + 1):
        fx, d = f(x), df(x)
        if not (math.isfinite(fx) and math.isfinite(d)):
            raise ValueError(f"f or f' returned a non-finite value at x={x:.6g}")
        if d == 0:
            raise ValueError(f"f'({x:.6g}) = 0: Newton step undefined; choose another x0")
        x_new = x - fx / d
        history.append(x_new)
        if not math.isfinite(x_new):
            raise ArithmeticError("Newton iteration diverged")
        step = abs(x_new - x)
        if step < tol:
            return {"root": x_new, "iterations": k, "error_bound": step,
                    "residual": abs(f(x_new)), "converged": True,
                    "method": "newton", "history": history}
        x = x_new
    return {"root": x, "iterations": max_iter, "error_bound": abs(history[-1] - history[-2]),
            "residual": abs(f(x)), "converged": False, "method": "newton", "history": history}

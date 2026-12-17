"""Student responsibility: Aboelyazed Hatem Aboelyazed — tests for Bisection and Newton-Raphson."""
import math
import pytest
from monitor.roots import bisection, newton

f = lambda x: x * x - 2
df = lambda x: 2 * x


def test_valid_bracket_both_methods_find_sqrt2():                # required case 3 (valid half)
    b = bisection(f, 1, 2, tol=1e-8)
    n = newton(f, df, 1.5, tol=1e-8)
    assert b["root"] == pytest.approx(math.sqrt(2), abs=1e-7)
    assert n["root"] == pytest.approx(math.sqrt(2), abs=1e-9)
    assert n["iterations"] < b["iterations"]                    # Newton is much faster here
    assert b["error_bound"] < 1e-8


def test_root_at_endpoint_and_error_bound_formula():
    assert bisection(lambda x: x - 1, 1, 3)["iterations"] == 0
    r = bisection(f, 1, 2, tol=1e-3)
    assert r["error_bound"] <= (2 - 1) / 2 ** r["iterations"] + 1e-15


def test_interval_without_sign_change_is_rejected():            # required case 3 (invalid half)
    with pytest.raises(ValueError, match="sign change"):
        bisection(f, 2, 3)
    with pytest.raises(ValueError):
        bisection(f, 2, 1)


def test_newton_hand_iterates_and_zero_derivative():
    # x0=1: x1 = 1.5, x2 = 17/12 = 1.416667
    h = newton(f, df, 1.0, tol=1e-12)["history"]
    assert h[1] == pytest.approx(1.5) and h[2] == pytest.approx(17 / 12)
    with pytest.raises(ValueError):
        newton(f, df, 0.0)                                       # f'(0) = 0
    # f = x^3 - 2x + 2 from x0 = 0 cycles 0 -> 1 -> 0 -> ...: failure is reported, not hidden
    cyc = newton(lambda x: x ** 3 - 2 * x + 2, lambda x: 3 * x ** 2 - 2, 0.0, max_iter=20)
    assert cyc["converged"] is False

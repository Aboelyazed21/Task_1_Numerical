"""Student responsibility: Hassan Sebai Mohamed — tests for Euler and RK4 ODE solvers."""
import numpy as np
import pytest
from monitor.ode import euler_solve, rk4_solve, compare_with_exact

f = lambda t, y: y
exact = lambda t: np.exp(t)


def test_lecture_validation_table_values():
    assert euler_solve(f, 0, 1, 0.1, 0.1)["y"][-1] == pytest.approx(1.1)
    assert euler_solve(f, 0, 1, 0.1, 0.05)["y"][-1] == pytest.approx(1.1025)
    assert rk4_solve(f, 0, 1, 0.1, 0.1)["y"][-1] == pytest.approx(1.1051708, abs=1e-7)


def test_lecture_rk4_queue_step():
    q = rk4_solve(lambda t, y: -0.2 * y, 0, 100, 1, 1.0)["y"][-1]
    assert q == pytest.approx(81.87333, abs=1e-4)         # exact 81.87308


def test_returns_whole_path():
    r = euler_solve(f, 0, 1, 1, 0.25)
    assert len(r["t"]) == len(r["y"]) == 5 and r["steps"] == 4


@pytest.mark.parametrize("args", [(0, 1, 1, 0), (0, 1, 1, -0.1), (1, 1, 1, 0.1), (0, 1, 1, 0.3)])
def test_invalid_step_or_interval_rejected(args):
    with pytest.raises(ValueError):
        euler_solve(f, *args)
    with pytest.raises(ValueError):
        rk4_solve(f, *args)


def test_error_comparison_at_h_05_and_01():                # required case 5
    rows = compare_with_exact(f, exact, 0, 1, 1, [0.5, 0.1])
    err = {(r["method"], r["h"]): r["final_error"] for r in rows}
    assert err[("rk4", 0.5)] < err[("euler", 0.5)] / 10
    assert err[("euler", 0.1)] < err[("euler", 0.5)] / 3     # roughly first-order: 5x smaller h
    assert err[("rk4", 0.1)] < err[("rk4", 0.5)] / 100       # fourth-order

"""Student responsibility: Ghanem Hassan Mohammed — tests for least-squares and exponential regression."""
import numpy as np
import pytest
from monitor.regression import line_fit, fit_exponential


def test_perfect_line_recovered():
    x = np.arange(6.0)
    r = line_fit(x, 2 + 3 * x)
    assert r["a"] == pytest.approx(2) and r["b"] == pytest.approx(3)
    assert r["sse"] == pytest.approx(0, abs=1e-20)


def test_hand_solution_three_points():
    # (0,1),(1,3),(2,4): b = 1.5, a = 7/6, SSE = 1/6
    r = line_fit([0, 1, 2], [1, 3, 4])
    assert r["b"] == pytest.approx(1.5) and r["a"] == pytest.approx(7 / 6)
    assert r["sse"] == pytest.approx(1 / 6)
    assert r["residuals"].sum() == pytest.approx(0, abs=1e-12)


def test_matches_numpy_lstsq_on_noisy_data():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 10, 30)
    y = 1.5 + 0.7 * x + rng.normal(0, 0.3, 30)
    r = line_fit(x, y)
    A = np.column_stack([np.ones_like(x), x])
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    assert r["a"] == pytest.approx(a) and r["b"] == pytest.approx(b)


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        line_fit([2, 2, 2], [1, 2, 3])          # all x equal
    with pytest.raises(ValueError):
        line_fit([1, 2, 3], [1, 2])             # length mismatch
    with pytest.raises(ValueError):
        line_fit([1, 2, float("nan")], [1, 2, 3])
    with pytest.raises(ValueError):
        fit_exponential([0, 1], [1, 0])         # ln(0)


def test_exponential_fit_recovers_decay_rate():
    t = np.arange(0, 20.0)
    r = fit_exponential(t, 200 * np.exp(-0.1 * t))
    assert r["A"] == pytest.approx(200) and r["r"] == pytest.approx(-0.1)

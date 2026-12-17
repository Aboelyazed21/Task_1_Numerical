"""Student responsibility: Aboelyazed Hatem Aboelyazed — tests for finite differences and step-size study."""
import math
import pytest
from monitor.differentiation import (forward_diff, backward_diff, central_diff,
                                     second_diff, sampled_derivative, h_study)

sq = lambda x: x * x


def test_hand_values_for_x_squared_at_3():
    assert forward_diff(sq, 3, 1) == pytest.approx(7)     # exact 6, error h
    assert backward_diff(sq, 3, 1) == pytest.approx(5)
    assert central_diff(sq, 3, 1) == pytest.approx(6)     # exact for quadratics
    assert second_diff(sq, 3, 1) == pytest.approx(2)


def test_lecture_queue_example():                          # Q'(5) = 9.5 requests/min
    d = sampled_derivative([42, 50, 61], 1.0)
    assert d[1] == pytest.approx(9.5)
    assert d[0] == pytest.approx(8) and d[2] == pytest.approx(11)   # one-sided ends


@pytest.mark.parametrize("h", [0, -0.1, float("nan"), float("inf")])
def test_non_positive_or_nonfinite_h_rejected(h):
    with pytest.raises(ValueError):
        central_diff(math.sin, 1.0, h)
    with pytest.raises(ValueError):
        sampled_derivative([1, 2, 3], h)


def test_h_study_shows_truncation_then_rounding():
    rows = h_study(math.exp, math.exp, 1.0, [1e-1, 1e-5, 1e-12])
    fwd = [r["forward_error"] for r in rows]
    assert fwd[1] < fwd[0] and fwd[1] < fwd[2]             # V-shaped: best in the middle
    assert all(r["central_error"] < r["forward_error"] for r in rows[:2])

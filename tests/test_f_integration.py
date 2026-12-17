"""Student responsibility: Aboelyazed Hatem Aboelyazed — tests for numerical integration and energy conversion."""
import numpy as np
import pytest
from monitor.integration import trapz, simpson, energy_kwh, trapz_error_estimate


def test_lecture_energy_example_is_9_5_kwh():
    assert trapz([0, 1, 2, 3], [2.0, 3.0, 4.0, 3.0]) == pytest.approx(9.5)


def test_lecture_architecture_example_is_7_75_not_7_95():
    # (2.0+2.4)/2 + (2.4+2.8)/2 + (2.8+3.1)/2 = 2.2 + 2.6 + 2.95 = 7.75
    assert trapz([0, 1, 2, 3], [2.0, 2.4, 2.8, 3.1]) == pytest.approx(7.75)


def test_simpson_exact_for_quadratic_and_trapz_is_not():
    x = np.linspace(0, 2, 3)
    assert simpson(x, x ** 2) == pytest.approx(8 / 3)
    assert trapz(x, x ** 2) == pytest.approx(3.0)          # exact is 8/3: error 1/3 with 2 intervals


def test_simpson_rejects_odd_intervals_and_uneven_spacing():   # required case 4
    with pytest.raises(ValueError, match="even"):
        simpson([0, 1, 2, 3], [0, 1, 4, 9])
    with pytest.raises(ValueError, match="equally spaced"):
        simpson([0, 1, 3, 4, 5], [0, 1, 2, 3, 4])


def test_invalid_x_rejected_and_trapz_allows_uneven():
    with pytest.raises(ValueError):
        trapz([0, 1, 1], [1, 2, 3])                          # repeated timestamp
    with pytest.raises(ValueError):
        trapz([2, 1, 0], [1, 2, 3])                          # not increasing
    assert trapz([0, 1, 3], [1, 1, 1]) == pytest.approx(3.0)


def test_energy_units_minutes_to_kwh():
    # constant 3 kW for 60 minutes = 3 kWh
    t = np.linspace(0, 60, 61)
    assert energy_kwh(t, np.full(61, 3.0), "simpson") == pytest.approx(3.0)
    assert energy_kwh(t, np.full(61, 3.0), "trapezoid") == pytest.approx(3.0)


def test_richardson_estimate_matches_real_error():
    x = np.linspace(0, 1, 9)
    corr = trapz_error_estimate(x, np.exp(x))           # estimated correction: I - T_h
    real_error = trapz(x, np.exp(x)) - (np.e - 1)       # T_h - I
    assert corr == pytest.approx(-real_error, rel=0.1)

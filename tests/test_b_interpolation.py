"""Student responsibility: Ghanem Hassan Mohammed — tests for interpolation and extrapolation."""
import pytest
from monitor.interpolation import interpolate, fill_missing


def test_lecture_latency_example():                       # L(3) = 150 ms
    r = interpolate([2, 4], [120, 180], 3)
    assert r["value"] == pytest.approx(150.0)
    assert r["kind"] == "interpolation"


def test_boundary_nodes_return_data_values():
    x, y = [0, 1, 2], [5, 7, 4]
    assert interpolate(x, y, 0)["value"] == 5 and interpolate(x, y, 2)["value"] == 4
    assert interpolate(x, y, 1)["kind"] == "interpolation"


def test_repeated_x_and_bad_data_are_rejected():
    with pytest.raises(ValueError):
        interpolate([1, 1, 2], [3, 4, 5], 1.5)
    with pytest.raises(ValueError):
        interpolate([1, 2], [3, float("nan")], 1.5)
    with pytest.raises(ValueError):
        interpolate([1], [3], 1.0)


def test_extrapolation_is_flagged_with_larger_error_estimate():   # required case 2
    x, y = [0, 1, 2, 3, 4], [0, 1, 4, 9, 16]                       # y = x^2
    inside = interpolate(x, y, 2.5)
    outside = interpolate(x, y, 6.0)
    assert inside["kind"] == "interpolation" and outside["kind"] == "extrapolation"
    assert outside["error_estimate"] > 10 * inside["error_estimate"]
    assert inside["value"] == pytest.approx(6.5)       # true 6.25, linear gives 6.5
    assert outside["value"] == pytest.approx(30.0)     # last segment (3,9)-(4,16), slope 7; true value 36


def test_multiple_missing_samples_are_filled_from_original_observations():
    x = [0, 1, 2, 3, 4]
    y = [0.0, float("nan"), 4.0, float("nan"), 16.0]
    filled, audit = fill_missing(x, y)
    assert filled.tolist() == pytest.approx([0.0, 2.0, 4.0, 10.0, 16.0])
    assert set(audit) == {1, 3}
    assert audit[1]["kind"] == "interpolation"
    assert audit[3]["kind"] == "interpolation"


def test_fill_missing_rejects_too_few_observations():
    with pytest.raises(ValueError):
        fill_missing([0, 1, 2], [float("nan"), 1.0, float("nan")])

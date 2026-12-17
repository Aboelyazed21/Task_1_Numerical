"""Student responsibility: Ghanem Hassan Mohammed — tests for data validation and cleaning."""
import math
import pytest
from monitor.data_tools import report_error, clean_raw_file, load_clean_csv


def test_valid_four_percent_error_is_accepted():          # required case 1
    r = report_error(3.952, 3.8, 5)
    assert r["percent_error"] == pytest.approx(4.0)
    assert r["accepted"] is True


def test_boundary_error_equal_to_tolerance_is_accepted():
    r = report_error(105, 100, 5)
    assert r["percent_error"] == pytest.approx(5.0) and r["accepted"]


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        report_error(5, 0, 5)                  # relative error undefined
    with pytest.raises(ValueError):
        report_error(float("nan"), 5, 5)
    with pytest.raises(ValueError):
        report_error(5, 4, -1)
    with pytest.raises(TypeError):
        report_error("5", 4, 1)


def test_hand_solution_rejected_case():
    # |9.5 - 10| = 0.5 ; 0.5/10 = 0.05 ; 5% > 4% -> rejected
    r = report_error(9.5, 10, 4)
    assert r["absolute_error"] == pytest.approx(0.5)
    assert r["relative_error"] == pytest.approx(0.05)
    assert r["accepted"] is False


def test_cleaning_sorts_dedupes_and_flags_missing(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("t_min,power_kW,queue_requests\n1,2.0,90\n0,1.0,100\n1,2.0,90\n2,,80\n3,-4,70\n")
    out = tmp_path / "clean.csv"
    log = clean_raw_file(raw, out)
    d = load_clean_csv(out)
    assert list(d["t"]) == [0, 1, 2, 3]                       # sorted, duplicate removed
    assert d["power_status"][2] == "missing" and math.isnan(d["power"][2])
    assert d["power_status"][3] == "flagged"                  # negative power is implausible
    assert any("duplicate" in line for line in log)
    assert "1.0" in raw.read_text() or "0,1.0" in raw.read_text()  # raw file untouched

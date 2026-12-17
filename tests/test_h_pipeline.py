"""Student responsibility: Hassan Sebai Mohamed — end-to-end pipeline and collective requirement tests."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_main_runs_end_to_end_and_covers_all_loops():
    subprocess.run([sys.executable, "generate_data.py"], cwd=ROOT, check=True, capture_output=True)
    res = subprocess.run([sys.executable, "main.py"], cwd=ROOT, check=True,
                         capture_output=True, text=True)
    for marker in ["A. Measurement", "B. The gap", "C. The trend", "D. The decision",
                   "E. The rate", "F. Accumulated", "G. Forecast", "Decision memo",
                   "[required case 3]", "[required case 4]"]:
        assert marker in res.stdout, marker
    out = json.loads((ROOT / "outputs" / "results.json").read_text())
    assert out["A_report_error"]["accepted"] is True
    # both root finders agree on the queue recovery time
    a, b = out["D_roots"]["queue_sla_bisection"]["root"], out["D_roots"]["queue_sla_newton"]["root"]
    assert abs(a - b) < 1e-6
    # simpson and trapezoid energies agree to within 1%
    e = out["F_energy"]
    assert abs(e["simpson_kWh"] - e["trapezoid_kWh"]) < 0.01 * e["simpson_kWh"]
    for fig in ["C_power_fit.png", "E_h_study.png", "G_ode_comparison.png"]:
        assert (ROOT / "outputs" / "figures" / fig).exists()

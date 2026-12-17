# Student responsibility: Ghanem Hassan Mohammed
# Assigned work: reproducible synthetic dataset, ground-truth validation functions,
# injected data-quality cases, and generation/cleaning hand-off.

"""Role A -- reproducible synthetic data for the team (run once, commit the output).

System: a server recovering from an incident.
  * power_kW        ramps up as the backlog is processed
  * queue_requests  drains exponentially
Both get 2% Gaussian (multiplicative) noise.  Known defects are injected on
purpose so the cleaning and checking steps have something real to do:
  * one missing power reading (t = 17 min)
  * rows out of order (t = 10, 11 swapped) and one duplicate timestamp (t = 25)
  * one power reading (t = 30) that is 4% above a calibrated reference meter

The noise-free "truth" functions are kept ONLY to validate results on this
synthetic set; real data would have no truth to compare with.
"""
import csv
import json
from pathlib import Path

import numpy as np

from monitor.data_tools import clean_raw_file

SEED = 4104
N_READINGS = 49          # t = 0..48 min -> 48 intervals (even: Simpson is allowed)
NOISE = 0.02
MISSING_T = 17
CAL_T = 30
CAL_ERROR = 0.04

DATA = Path(__file__).parent / "data"


def true_power(t):      # kW
    return 2.0 + 0.045 * np.asarray(t, dtype=float) + 0.0005 * np.asarray(t, dtype=float) ** 2


def true_queue(t):      # requests
    return 200.0 * np.exp(-0.1 * np.asarray(t, dtype=float))


def main():
    rng = np.random.default_rng(SEED)
    t = np.arange(N_READINGS, dtype=float)
    power = true_power(t) * (1 + NOISE * rng.standard_normal(N_READINGS))
    queue = true_queue(t) * (1 + NOISE * rng.standard_normal(N_READINGS))

    reference_kw = float(true_power(CAL_T))
    power[CAL_T] = reference_kw * (1 + CAL_ERROR)

    rows = [[f"{ti:g}", f"{p:.4f}", f"{q:.2f}"] for ti, p, q in zip(t, power, queue)]
    rows[MISSING_T][1] = ""                       # missing power reading
    rows[10], rows[11] = rows[11], rows[10]       # out of order
    rows.append(list(rows[25]))                   # duplicate timestamp

    DATA.mkdir(exist_ok=True)
    raw = DATA / "data_raw.csv"
    with open(raw, "w", newline="") as fh:        # untouched original copy
        w = csv.writer(fh)
        w.writerow(["t_min", "power_kW", "queue_requests"])
        w.writerows(rows)
    (DATA / "calibration.json").write_text(json.dumps({
        "t_min": CAL_T, "sensor_kW": round(float(power[CAL_T]), 4),
        "reference_kW": round(reference_kw, 4), "tolerance_pct": 5.0,
        "note": "sensor compared against a calibrated reference meter"}, indent=2))
    log = clean_raw_file(raw, DATA / "data.csv", DATA / "cleaning_log.txt")
    print("\n".join(log))


if __name__ == "__main__":
    main()

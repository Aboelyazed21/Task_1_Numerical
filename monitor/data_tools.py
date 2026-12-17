# Student responsibility: Ghanem Hassan Mohammed
# Assigned work: measurement-error calculations, raw-data validation, cleaning,
# timestamp ordering, duplicate handling, missing-value flags, and cleaning log.

"""Role A -- data collection, cleaning, and error reporting (Lecture 1).

Rule from Lecture 9: clean first, compute second, and never silently replace
a missing value.  Missing values stay as NaN with a status flag; only the
interpolation step (role B) is allowed to fill them, and it records that it did.
"""
import csv
import math
from pathlib import Path

import numpy as np

RAW_FIELDS = ["t_min", "power_kW", "queue_requests"]
CLEAN_FIELDS = ["t_min", "power_kW", "queue_requests", "power_status", "queue_status"]


# --------------------------------------------------------------------------
# report_error
# --------------------------------------------------------------------------
def _check_number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def report_error(measured, true_value, tolerance_pct):
    """Compare a reading with a reference value.

    absolute error = |measured - true|
    relative error = absolute / |true|
    percent error  = 100 * relative
    accepted       = percent error <= tolerance_pct   (boundary is accepted)
    """
    _check_number("measured", measured)
    _check_number("true_value", true_value)
    _check_number("tolerance_pct", tolerance_pct)
    if true_value == 0:
        raise ValueError("true_value is 0: relative error is undefined")
    if tolerance_pct < 0:
        raise ValueError("tolerance_pct must be >= 0")

    absolute = abs(measured - true_value)
    relative = absolute / abs(true_value)
    percent = 100.0 * relative
    accepted = percent <= tolerance_pct + 1e-12  # tiny slack for float rounding at the boundary
    return {
        "measured": float(measured),
        "true_value": float(true_value),
        "absolute_error": absolute,
        "relative_error": relative,
        "percent_error": percent,
        "tolerance_pct": float(tolerance_pct),
        "accepted": bool(accepted),
        "verdict": (
            f"ACCEPTED: {percent:.2f}% <= {tolerance_pct:g}%"
            if accepted
            else f"REJECTED: {percent:.2f}% > {tolerance_pct:g}%"
        ),
    }


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def _parse(text):
    text = (text or "").strip()
    if text == "" or text.lower() in {"nan", "na", "missing"}:
        return float("nan")
    return float(text)


def clean_raw_file(raw_path, clean_path, log_path=None,
                   power_range=(0.0, 50.0), queue_range=(0.0, 10_000.0)):
    """Read the untouched raw CSV, write a documented clean CSV, return the log.

    Steps (each one is logged): sort by time -> drop duplicate timestamps ->
    flag implausible values -> mark missing values -> check spacing.
    The raw file is never modified.
    """
    log = []
    with open(raw_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing_cols = set(RAW_FIELDS) - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(f"raw file lacks columns: {sorted(missing_cols)}")
        rows = [{k: _parse(r[k]) for k in RAW_FIELDS} for r in reader]
    log.append(f"read {len(rows)} raw rows from {Path(raw_path).name}")

    if any(math.isnan(r["t_min"]) for r in rows):
        raise ValueError("a row has no timestamp; cannot continue")

    if any(rows[i]["t_min"] > rows[i + 1]["t_min"] for i in range(len(rows) - 1)):
        log.append("rows were out of time order -> sorted by t_min")
    rows.sort(key=lambda r: r["t_min"])

    kept, seen = [], set()
    for r in rows:
        if r["t_min"] in seen:
            log.append(f"duplicate timestamp t={r['t_min']:g} min -> later copy removed")
            continue
        seen.add(r["t_min"])
        kept.append(r)

    out = []
    for r in kept:
        row = {"t_min": r["t_min"]}
        for name, status_name, (lo, hi) in (
            ("power_kW", "power_status", power_range),
            ("queue_requests", "queue_status", queue_range),
        ):
            v = r[name]
            if math.isnan(v):
                row[name], row[status_name] = float("nan"), "missing"
                log.append(f"t={r['t_min']:g}: {name} is missing -> flagged, NOT filled")
            elif not lo <= v <= hi:
                row[name], row[status_name] = float("nan"), "flagged"
                log.append(f"t={r['t_min']:g}: {name}={v:g} outside [{lo:g},{hi:g}] -> flagged")
            else:
                row[name], row[status_name] = v, "observed"
        out.append(row)

    steps = np.diff([r["t_min"] for r in out])
    if len(steps) and np.allclose(steps, steps[0]):
        log.append(f"spacing is uniform: h = {steps[0]:g} min")
    else:
        log.append("spacing is NOT uniform -> Simpson and finite differences need care")

    with open(clean_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CLEAN_FIELDS)
        for r in out:
            writer.writerow([
                f"{r['t_min']:g}",
                "" if math.isnan(r["power_kW"]) else f"{r['power_kW']:.6g}",
                "" if math.isnan(r["queue_requests"]) else f"{r['queue_requests']:.6g}",
                r["power_status"], r["queue_status"],
            ])
    log.append(f"wrote {len(out)} clean rows to {Path(clean_path).name}")
    if log_path:
        Path(log_path).write_text("\n".join(log) + "\n", encoding="utf-8")
    return log


def load_clean_csv(path):
    """Load data.csv into arrays. Missing/flagged values come back as NaN."""
    t, p, q, ps, qs = [], [], [], [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t.append(float(r["t_min"]))
            p.append(_parse(r["power_kW"]))
            q.append(_parse(r["queue_requests"]))
            ps.append(r["power_status"])
            qs.append(r["queue_status"])
    if not t:
        raise ValueError(f"{path} contains no rows")
    return {"t": np.array(t), "power": np.array(p), "queue": np.array(q),
            "power_status": np.array(ps), "queue_status": np.array(qs)}

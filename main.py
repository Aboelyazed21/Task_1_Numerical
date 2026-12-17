# Student responsibility: Hassan Sebai Mohamed
# Assigned work: integrate all modules into the end-to-end pipeline, produce outputs
# and figures, run collective scenarios, and prepare the decision summary.

"""Role H -- integration: runs the seven loops on the team's one data series.

    python generate_data.py     # once: writes data/data_raw.csv and data/data.csv
    python main.py              # full pipeline + the five required collective cases
Outputs: console report, outputs/results.json, outputs/figures/*.png
"""
import json
import math
from pathlib import Path

import numpy as np

from generate_data import true_power, true_queue
from monitor import (data_tools, differentiation, integration, interpolation,
                     ode, regression, roots)

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
QUEUE_SLA = 20.0      # requests: the queue is "recovered" below this level
POWER_CAP = 5.0       # kW: the rack's power limit


def title(text):
    print(f"\n{'=' * 72}\n{text}\n{'=' * 72}")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    results = {}
    d = data_tools.load_clean_csv(ROOT / "data" / "data.csv")
    t, P, Q = d["t"], d["power"].copy(), d["queue"]
    h = float(t[1] - t[0])
    print(f"Loaded {len(t)} readings, t = {t[0]:g}..{t[-1]:g} min, step {h:g} min")
    print(f"Missing power at t = {t[np.isnan(P)].tolist()} min (flagged, not silently filled)")

    # Ghanem Hassan Mohammed — Section A: measurement confidence and data quality.
    # ---- A: measurement confidence ------------------------------------
    title("A. Measurement confidence  (report_error)")
    cal = json.loads((ROOT / "data" / "calibration.json").read_text())
    rep = data_tools.report_error(cal["sensor_kW"], cal["reference_kW"], cal["tolerance_pct"])
    print(f"sensor {rep['measured']} kW vs reference {rep['true_value']} kW at t={cal['t_min']} min")
    print(f"absolute {rep['absolute_error']:.4f} kW | relative {rep['relative_error']:.4f} | "
          f"percent {rep['percent_error']:.2f}% | {rep['verdict']}")
    results["A_report_error"] = {k: v for k, v in rep.items()}

    # Ahmed Mohamed Ahmed Abdelhafez — Section B: interpolation and extrapolation.
    # ---- B: the gap ---------------------------------------------------
    title("B. The gap  (interpolate)")
    # Ghanem Hassan Mohammed: estimate every missing/flagged power reading separately.
    # Use the same original observed points for each estimate so one filled value does
    # not become an artificial observation for the next missing timestamp.
    ok = np.isfinite(P)
    missing_indices = np.flatnonzero(~ok)
    P, indexed_estimates = interpolation.fill_missing(t, P)
    inside_estimates = {}
    for missing_idx, estimate in indexed_estimates.items():
        d["power_status"][missing_idx] = "interpolated"
        inside_estimates[float(t[missing_idx])] = estimate

    # Keep one representative gap in the printed demonstration; the complete set
    # of estimates is retained in results.json.
    if missing_indices.size:
        t_gap = float(t[missing_indices[0]])
        inside = inside_estimates[t_gap]
        print(f"INSIDE  t={t_gap:g}: P = {inside['value']:.4f} kW  ({inside['kind']}, "
              f"estimated error ~{inside['error_estimate']:.4f} kW)")
        print(f"        validation vs noise-free truth: {float(true_power(t_gap)):.4f} kW")
    else:
        inside = None
        print("INSIDE  no missing power readings required interpolation.")
    outside = interpolation.interpolate(t[ok], P[ok], t[-1] + 4)
    print(f"OUTSIDE t={t[-1] + 4:g}: P = {outside['value']:.4f} kW  ({outside['kind']}, "
          f"estimated error ~{outside['error_estimate']:.4f} kW)")
    print(f"        validation vs noise-free truth: {float(true_power(t[-1] + 4)):.4f} kW")
    print("=> confidence gap: the extrapolated estimate has a much larger error estimate and "
          "assumes the trend continues.")
    results["B_interpolation"] = {
        "inside_estimates": {str(k): v for k, v in inside_estimates.items()},
        "outside": outside,
    }

    # Ahmed Mohamed Ahmed Abdelhafez — Section C: regression and trend fitting.
    # ---- C: the trend -------------------------------------------------
    title("C. The trend  (line_fit, fit_exponential)")
    pf = regression.line_fit(t, P)
    print(f"Power: P = {pf['a']:.4f} + {pf['b']:.4f} t   SSE = {pf['sse']:.4f}   R^2 = {pf['r2']:.4f}")
    print(f"  slope {pf['b']:.4f} kW per minute = {pf['b'] * 60:.2f} kW per hour "
          "(residuals curve upward: true growth is mildly convex, a line is an approximation)")
    regression.plot_line_fit(t, P, pf, FIG / "C_power_fit.png", "time (min)", "power (kW)",
                             "Power trend: least-squares line")
    qf = regression.fit_exponential(t, Q)
    A_q, k_q = qf["A"], -qf["r"]
    print(f"Queue: Q = {A_q:.2f} * exp(-{k_q:.4f} t)  (decay rate k = {k_q:.4f} per min, "
          f"ln-fit SSE = {qf['log_fit']['sse']:.5f})")
    results["C_trend"] = {"power_a": pf["a"], "power_b": pf["b"], "power_sse": pf["sse"],
                          "queue_A": A_q, "queue_k": k_q}

    # Aboelyazed Hatem Aboelyazed — Section D: numerical root finding.
    # ---- D: the decision point ---------------------------------------
    title("D. The decision point  (bisection vs Newton)")
    fq = lambda x: A_q * math.exp(-k_q * x) - QUEUE_SLA
    dfq = lambda x: -k_q * A_q * math.exp(-k_q * x)
    bi = roots.bisection(fq, float(t[0]), float(t[-1]), tol=1e-8)
    ne = roots.newton(fq, dfq, float(t[0]), tol=1e-8)
    print(f"Queue reaches {QUEUE_SLA:g} requests (recovery) at:")
    print(f"  bisection t = {bi['root']:.6f} min  in {bi['iterations']} iterations "
          f"(error bound {bi['error_bound']:.1e})")
    print(f"  newton    t = {ne['root']:.6f} min  in {ne['iterations']} iterations")
    print(f"  agreement |t_bis - t_new| = {abs(bi['root'] - ne['root']):.2e} min; "
          f"residuals bisection {bi['residual']:.1e} / newton {ne['residual']:.1e}")
    fp = lambda x: pf["a"] + pf["b"] * x - POWER_CAP
    dfp = lambda x: pf["b"]
    bp = roots.bisection(fp, float(t[0]), float(t[-1]))
    npw = roots.newton(fp, dfp, float(t[0]))
    print(f"Power crosses the {POWER_CAP:g} kW cap (from the fitted line) at "
          f"t = {bp['root']:.3f} min (bisection {bp['iterations']} it., newton {npw['iterations']} it.)")
    print(f"  noise-free truth crosses it at t ~ "
          f"{roots.bisection(lambda x: float(true_power(x)) - POWER_CAP, 0, 48)['root']:.3f} min "
          "-> the linear model is biased for this convex data")
    results["D_roots"] = {"queue_sla_bisection": {k: v for k, v in bi.items() if k != "history"},
                          "queue_sla_newton": {k: v for k, v in ne.items() if k != "history"},
                          "power_cap_bisection": {k: v for k, v in bp.items() if k != "history"},
                          "power_cap_newton": {k: v for k, v in npw.items() if k != "history"}}
    try:
        roots.bisection(fq, 30.0, 48.0)
    except ValueError as exc:
        print(f"[required case 3] invalid bracket rejected: {exc}")

    # Aboelyazed Hatem Aboelyazed — Section E: numerical differentiation.
    # ---- E: the rate --------------------------------------------------
    title("E. The rate of change  (finite differences)")
    dQ = differentiation.sampled_derivative(Q, h)
    i = 10
    print(f"dQ/dt at t={t[i]:g} (central, h={h:g} min): {dQ[i]:.3f} requests/min; "
          f"model value {-k_q * A_q * math.exp(-k_q * t[i]):.3f}")
    print("  (the sampled estimate is ~9% off the model rate: differentiation amplifies the 2% "
          "data noise, since the noise is divided by 2h)")
    dP = differentiation.sampled_derivative(P, h)
    print(f"dP/dt at t={t[i]:g} (central, h={h:g} min): {dP[i]:.4f} kW/min")
    f_ex = lambda x: 200.0 * math.exp(-0.1 * x)
    df_ex = lambda x: -20.0 * math.exp(-0.1 * x)
    table = differentiation.h_study(f_ex, df_ex, 10.0, [1e-1, 1e-5, 1e-12])
    print("h study on f(t) = 200 exp(-0.1 t) at t = 10 (exact f' = %.10f):" % df_ex(10.0))
    print(f"  {'h':>8} {'forward err':>14} {'central err':>14}")
    for r in table:
        print(f"  {r['h']:>8.0e} {r['forward_error']:>14.3e} {r['central_error']:>14.3e}")
    print("  h=1e-1: truncation dominates | h=1e-5: near the sweet spot | h=1e-12: rounding dominates")
    differentiation.plot_h_study(f_ex, df_ex, 10.0, FIG / "E_h_study.png")
    results["E_h_study"] = table
    results["E_rates"] = {"dQ_dt_at_t10": float(dQ[i]), "dP_dt_at_t10": float(dP[i])}

    # Hassan Sebai Mohamed — Section F: numerical integration.
    # ---- F: the total -------------------------------------------------
    title("F. Accumulated energy  (trapz, simpson)")
    e_t = integration.energy_kwh(t, P, "trapezoid")
    e_s = integration.energy_kwh(t, P, "simpson")
    est = integration.trapz_error_estimate(t / 60.0, P)
    # analytic integral of the noise-free truth: 2*48 + 0.0225*48^2 + (0.0005/3)*48^3 kW*min
    exact_e = (2.0 * 48 + 0.0225 * 48 ** 2 + 0.0005 / 3 * 48 ** 3) / 60.0
    print(f"Energy over {t[-1] - t[0]:g} min:  trapezoid = {e_t:.5f} kWh   simpson = {e_s:.5f} kWh")
    print(f"  difference {abs(e_t - e_s):.2e} kWh; Richardson estimate of the trapezoid error {abs(est):.2e} kWh")
    print(f"  exact integral of the noise-free truth = {exact_e:.5f} kWh -> sensor noise (2%) dominates "
          "the method error")
    try:
        integration.simpson(t[:-1], P[:-1])
    except ValueError as exc:
        print(f"[required case 4] odd number of intervals rejected: {exc}")
    results["F_energy"] = {"trapezoid_kWh": e_t, "simpson_kWh": e_s, "richardson_error": abs(est)}

    # Hassan Sebai Mohamed — Section G: ODE modelling and numerical solvers.
    # ---- G: the forecast ----------------------------------------------
    title("G. Forecast  (Euler vs RK4)")
    fode = lambda tt, q: -k_q * q
    exact = lambda tt: A_q * np.exp(-k_q * np.asarray(tt))
    rows = ode.compare_with_exact(fode, exact, 0.0, A_q, 10.0, [0.5, 0.1])
    print(f"Model Q' = -{k_q:.4f} Q, Q(0) = {A_q:.2f}; error at t = 10 min against the exact solution")
    print(f"  {'method':>6} {'h':>5} {'steps':>6} {'Q(10)':>10} {'exact':>10} {'error':>11}")
    for r in rows:
        print(f"  {r['method']:>6} {r['h']:>5g} {r['steps']:>6d} {r['final']:>10.5f} "
              f"{r['exact_final']:>10.5f} {r['final_error']:>11.2e}")
    ode.plot_comparison(rows, exact, 0.0, 10.0, FIG / "G_ode_comparison.png", "queue (requests)")
    results["G_ode"] = [{k: v for k, v in r.items() if k != "path"} for r in rows]

    # Hassan Sebai Mohamed — Section H: end-to-end pipeline and decision memo.
    # ---- Decision memo -------------------------------------------------
    title("Decision memo")
    print(f"* Queue is expected to fall below {QUEUE_SLA:g} requests at t = {bi['root']:.1f} min "
          f"(+/- model uncertainty; both root finders agree).")
    print(f"* Power rises {pf['b'] * 60:.2f} kW per hour; energy so far {e_s:.3f} kWh. "
          f"Cap check: linear trend says {bp['root']:.0f} min, noise-free truth says "
          f"{roots.bisection(lambda x: float(true_power(x)) - POWER_CAP, 0, 48)['root']:.0f} min.")
    print("* Sensitivity: the decision times depend on the fitted k and slope, which carry 2% data "
          "noise. Re-run with another noise seed to see how much they move.")

    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"\nSaved {OUT / 'results.json'} and figures in {FIG}")


if __name__ == "__main__":
    main()

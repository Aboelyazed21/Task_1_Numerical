# Integrated Numerical Monitor (CSC4104 team project)

One series of server measurements, seven numerical loops, one pipeline:
raw data -> confidence -> gap -> trend -> decision point -> rate -> total -> forecast.

## Run
```bash
pip install -r requirements.txt
python generate_data.py     # writes data/data_raw.csv, data/data.csv, data/cleaning_log.txt
python main.py | tee outputs/console_report.txt  # full pipeline + saved console transcript
python -m pytest -q         # automated tests
```
Outputs: console report, `outputs/results.json`, `outputs/figures/*.png`.

## Who owns what

The four students have an equal planned allocation of **25% each**. Full details are in
[`TEAM_ASSIGNMENTS.md`](TEAM_ASSIGNMENTS.md), and named responsibility comments appear
in the source modules and relevant sections of `main.py`.

- **Ghanem Hassan Mohammed:** synthetic data generation and data validation/cleaning.
- **Ahmed Mohamed Ahmed Abdelhafez:** interpolation and regression (Sections B–C).
- **Aboelyazed Hatem Aboelyazed:** root finding and numerical differentiation (Sections D–E).
- **Hassan Sebai Mohamed:** numerical integration, ODE solvers, pipeline integration, figures and tests (Sections F–H).

All four members should review the complete project and be ready to explain the full workflow.

## Rules followed
* Every function validates its inputs (no sign change, h <= 0, repeated x, odd Simpson intervals, uneven spacing for Simpson, non-finite data).
* Methods are hand-programmed. Only NumPy is used for vector operations; `scipy.integrate`, `odeint`, `scipy.optimize` are **not** used. (The brief's wording on `scipy.optimize` is garbled in the PDF; confirm with the instructor before using it.)
* Every numerical result is reported with its error estimate, iteration count, or method limit.
* Effect of h at three values (1e-1, 1e-5, 1e-12) shows truncation vs rounding error (section E of the output, `E_h_study.png`).

## Data
Synthetic, reproducible (seed 4104). See `DATA_CARD.md`.

## Known limitations
* The linear power model is biased because the generated growth is mildly convex (see the C residual plot and the D cap-crossing comparison).
* Finite differences on noisy samples amplify noise (noise / 2h).
* The error estimate for extrapolation uses a noisy second difference, so it is a rough indicator, not a bound.
* Lecture 9, slide 11 states total energy ~7.95 kWh for P = [2.0, 2.4, 2.8, 3.1] at t = 0..3 h; the trapezoid rule gives 7.75 (hand check: 2.2 + 2.6 + 2.95). Our test uses 7.75.

## AI-use disclosure (required by the brief)
The initial project README records that the first draft of the code skeleton, tests and README
was produced with Claude (Anthropic). ChatGPT was subsequently used to review the supplied
project, add named student-responsibility comments, improve handling of multiple missing power
readings in the pipeline, and update the submission documentation. The team must review and
understand all changes and follow the instructor's AI-use policy. See `TEAM_ASSIGNMENTS.md`.

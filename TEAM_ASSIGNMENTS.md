# Team responsibilities and contribution map

Project: Integrated Numerical Monitor — CSC4104 Numerical Methods (P09)

The project is allocated across four students, with an equal planned share of **25% each**. Source modules and matching pipeline sections identify the assigned student. All members should review and understand the complete project.

## Ghanem Hassan Mohammed — 25%
- `generate_data.py`: reproducible synthetic dataset, reference functions, and injected data-quality cases.
- `monitor/data_tools.py`: measurement error, validation, sorting, duplicate handling, missing-value flags, and cleaning log.
- Integrated Section A in `main.py` (measurement confidence).

## Ahmed Mohamed Ahmed Abdelhafez — 25%
- `monitor/interpolation.py`: linear interpolation/extrapolation and missing-value estimation.
- `monitor/regression.py`: least-squares power trend, exponential queue fit, and fit diagnostics.
- Integrated Sections B–C in `main.py`.

## Aboelyazed Hatem Aboelyazed — 25%
- `monitor/roots.py`: Bisection and Newton–Raphson root-finding methods.
- `monitor/differentiation.py`: finite differences, sampled rates, and step-size error study.
- Integrated Sections D–E in `main.py`.

## Hassan Sebai Mohamed — 25%
- `monitor/integration.py`: Composite Trapezoidal and Simpson's 1/3 rules, energy conversion, and Richardson estimate.
- `monitor/ode.py`: Euler and RK4 solvers, exact-solution comparison, and error reporting.
- `main.py`: end-to-end pipeline, output generation, figures, collective scenarios, and decision memo (Sections F–H).
- `tests/`: automated test suite coordination and pipeline validation.

## Shared responsibility
All four members jointly review the final output, verify units and numerical results, proofread the submission, and prepare for the discussion. The allocation is exactly one-quarter per member (25% each), 100% total.

## Validation performed on the prepared submission copy
- `python -m pytest -q`: **43 passed**.
- `python main.py`: completed successfully (exit code 0).
- The console transcript is saved in `outputs/console_report.txt`.

## Submission notes
- Dataset is synthetic and reproducible (seed 4104); it is not real production-server telemetry.
- Passing tests cover only the cases included in the test suite.
- A 4% calibration deviation is accepted under the configured 5% tolerance; acceptance does not mean the reading is exact.
- Linear power regression approximates a mildly convex generating function; interpret the cap-crossing estimate with model uncertainty.
- Extrapolation beyond the observed time range is low-confidence.

## AI-use disclosure
The original project README records that the initial code skeleton, tests, and README draft were produced with Claude. ChatGPT was subsequently used to review the supplied project, add student-responsibility comments, improve handling of multiple missing power readings, and update submission documentation. The team must review and understand all changes and follow the instructor's AI-use policy.

# Cross-test scores

Output of `python -m src.crosstest` on other teams' datasets (the datasets themselves are not in this repository); summary and discussion in `reports/crosstest.md`.

- `advanced_v2.csv`: dataset `advanced` (re-uploaded), 19 flights, methods B1 and RPM-Notch.
- `ringdown_v2.csv`: dataset `DSP_261_Ringdown_v2`, 4 flights, methods B1, RPM-Notch and RPM-Notch with degraded RPM.
- `rotation.csv`: how much each flight rotates, RMS of LP80(true gyro) in °/s, after the 0.5 s edge cut and mean removal, pooled over the 3 axes (the M1 convention of `src/evaluator/metrics.py`). Computed from the truth files, which are not here.

`web/build_web.py` reads these files for the Cross-test section of the website.

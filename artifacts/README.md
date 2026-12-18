# Artifacts

| Item | Content | Created by |
|---|---|---|
| `results/` | B0/B1 scores (`scores_<method>.csv`), results table `summary.md`, figures `fig_time`, `fig_psd`, `fig_cases` | `python -m src.run_all` |
| `results/challenge/` | the same for the challenge data 0.5.0 (9 cases, 64 datasets), B0, B1, RPM-Notch and RPM-Notch-degraded | `python -m src.run_all --data data/challenge --out artifacts/results/challenge` (docs/usage.md) |
| `raw_check/` | spectrogram, PSD, time series and aliasing figures of the team data; `raw_summary.csv` | `make_data`, `plot_check` |
| `data_viewer/` | NeuroBEM data viewer: Clean and Raw, FFT | `export_viewer` |
| `insane_viewer/` | viewer of real vibration measurements from the INSANE dataset | `insane_viewer/export_insane.py` |
| `compare_viewer/` | comparison of simulated and real vibration | `export_compare` |
| `common_review/` | review of the common generator UAV-IMU-COMMON; stress-test trajectory | `common_review/analyze_common.py` |
| `baseline_viewer/` | interactive baseline viewer: data ladder L0 → L4, advanced cases and COMMON; signal decomposition, B0/B1 and a low-pass sweep scored with the repository scorer | `baseline_viewer/export_baseline.py` (after `src.run_all`) |
| `*.html` (top level) | standalone versions of the pages, open by double-click | `build_standalone.py` |

Exported page data and the standalone `*.html` files are not committed (they contain NeuroBEM and INSANE data). Exception: the baseline viewer uses only the team's synthetic data and COMMON, so its standalone copy is committed as `web/baseline_viewer.html` for the website (built by `web/build_web.py`). This folder does not replace source code or work logs.

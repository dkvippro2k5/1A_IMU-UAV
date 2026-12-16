# Shared evaluation kit from Team-01: format, baselines, scorer, reference results

Repository: https://github.com/dkvippro2k5/uav-imu (public). Interface version **0.2.4**, data format **UAV-IMU-COMMON 1.0.0** (commit `c470593`).

We **propose** that all teams use the same output format, baselines and scorer, so results can be compared directly. Everything below can be checked in a few minutes. The agreed scope in one page: `docs/shared-baseline.md`. Please send us comments, especially on the two rules in section 8.

## 1. What we share

| Item | Files |
|---|---|
| Specification (format, rules, scoring) | `docs/interface.md` (full), `docs/evaluation-summary.md` (one-page scoring summary) |
| Baselines B0, B1 and runner | `src/algorithm/baseline.py`, `src/algorithm/run.py` |
| Scorer M0–M3 and gate | `src/evaluator/metrics.py`, `src/evaluator/score.py` (`report.py`: optional tables and figures) |
| Version settings (read by runner and scorer) | `configs/project.yaml` |
| Tests | `tests/test_algorithm.py`, `tests/test_evaluator_metrics.py`, `tests/test_evaluator_score.py` |
| Reference results | `artifacts/results/scores_B0.csv`, `scores_B1.csv`, `summary.md` |

Requirements: Python ≥ 3.10 with numpy, scipy, pyyaml (matplotlib only for `report.py`).

## 2. Quick start

```bash
pip install numpy scipy pyyaml pytest
python -m pytest tests/test_algorithm.py tests/test_evaluator_metrics.py tests/test_evaluator_score.py

# COMMON data: put <name>_input.npz and <name>_truth.npz in data/baseline/
python -m src.algorithm.run --method b1 --data data/baseline --out submissions/B1
python -m src.evaluator.score --submission submissions/B1 --data data/baseline --out B1_check.csv
```

`B1_check.csv` should match the reference values in section 6. To score your own method, write your outputs as in section 3, then run the same `score` command with `--submission submissions/<your team>`.

## 3. Output format (what the scorer reads)

One file per dataset: `submissions/<team>/<name>.npz` for COMMON (team data: `submissions/<team>/<case>/<maneuver>.npz`).

| Key | Shape | Unit | Content |
|---|---|---|---|
| `gyro_filt` | (N, 3) | rad/s | same length and timestamps as `gyro_meas` |
| `acc_filt` | (N, 3) | m/s² | same length and timestamps as `acc_meas` |
| `meta` | JSON string | | `team`, `method_name`, `uses_rpm` (true/false), `interface_version` = `"0.2.4"` (`"0.2.3"` still accepted) |

The scorer rejects a file ("NOT SCORED", with the reason) if a key is missing, the shape differs, it contains NaN, or `interface_version` is not 0.2.4 or 0.2.3.

## 4. Rules

1. **Causal:** output at sample n uses inputs up to n only; no `filtfilt`, no look-ahead.
2. Read only `_input.npz` (`t`, `gyro_meas`, `acc_meas`, `motor_speed`, `meta`). The truth file is for scoring only.
3. Read the sampling rate from `meta["fs"]`; do not assume 2000 Hz.
4. The first 1 s (hover) may be used for calibration.
5. Declare `uses_rpm` in `meta` if you use `motor_speed`.

## 5. Baselines and metrics

| Code | Definition |
|---|---|
| B0 | no filter: output = measurement |
| **B1** | causal 2nd-order Butterworth low-pass, gyro 100 Hz, accel 50 Hz; `butter(2, fc, fs=fs, output="sos")` + `sosfilt`, state initialised with `sosfilt_zi(sos) * x[0]`, each axis separately |

Error e = filtered − true. LP80 = 4th-order Butterworth, 80 Hz, zero-phase, used **only for scoring**.

| Code | Meaning | Computation | Better |
|---|---|---|---|
| M0 | bias | mean of e per axis, after cutting 0.5 s at each end (no LP80) | near 0 |
| **M1** | accuracy on the true motion | e → LP80 over the **whole** record → cut 0.5 s at each end → subtract the mean → RMS pooled over 3 axes | lower |
| **M2** | delay | shift τ in 0–20 ms minimising RMS(LP80(filtered)(t) − LP80(true)(t − τ)), refined by a parabolic fit | lower |
| M3 | residual vibration | power filtered / power measured in 100 Hz – min(1000, 0.9·fs/2), 3 axes pooled, in dB | more negative |

**Ranking (gyro only):** a method is ranked if, on **every** COMMON dataset, M2 ≤ 3 ms and M3 ≤ M3 of B1 (B1 is recomputed on each dataset). Ranked methods are ordered by gyro M1 averaged over the COMMON datasets.

Why the gate: M1 alone rewards doing nothing. LP80 removes most of the vibration from the error, while every causal filter adds lag error, so B0 beats B1 on M1. The M3 condition removes B0, and the M2 condition stops a method from winning by filtering harder at the cost of delay. The accelerometer is reported but not ranked (accel B1 already has about 4.5 ms of delay).

## 6. Reference values (COMMON 1.0.0, gyro)

| Dataset | M1 B0 (°/s) | M1 B1 (°/s) | M2 B1 (ms) | M3 B1 (dB) |
|---|---|---|---|---|
| line | 0.0844 | 0.1163 | 2.22 | −9.44 |
| circle | 0.0838 | 0.0844 | 2.25 | −9.03 |
| demo | 0.0844 | 0.5047 | 2.22 | −9.66 |
| hover | 0.0926 | 0.0710 | n/a (see 8.1) | −8.75 |

B0 always has M3 = 0 dB. Theoretical B1 gyro delay: 2.23 ms at 2 kHz.

## 7. Extra data from our generator (optional)

Same file format as COMMON, generated from analytic quadrotor flights. Not in git. Download from Drive `Projects/Project-1/Team-01/`, or regenerate with `python -m src.data_generator.make_data` and `python -m src.data_generator.levels`; check with `sha256sum -c MANIFEST.sha256`.

- `advanced/`: 5 cases × 8 maneuvers. Cases: `light`, `medium`, `heavy` vibration; `medium_alias` (1 kHz, no on-chip low-pass: aliasing); `heavy_sat` (accel range ±4 g: saturation).
- `levels/`: L0 (harmonics and white noise, like COMMON), L1 (+ motors differ by ±3 %), L2 (+ broadband vibration and 140 Hz frame resonance).

These data are for testing robustness; we propose they are reported, not used for the ranking.

## 8. Two rules added in interface 0.2.4 (already in the scorer)

### 8.1 M2 when there is no rotation: skip it

**Problem.** On COMMON `hover` the true gyro is zero, so every shift τ fits equally well and M2 is meaningless: B0, which does nothing, gets 5.0 ms, and B1 gets 5.6 ms although its real delay is 2.2 ms. Since the gate needs every COMMON dataset, under 0.2.3 **no method could be ranked, not even B1**.

**Rule.** Compute M2 only when the true motion is large enough: RMS of LP80(true), after the 0.5 s cut and mean removal, ≥ **0.5 °/s** (gyro) or ≥ **0.02 m/s²** (accel). Otherwise M2 = **n/a**, and on that dataset the gate checks M3 only.

**Why these thresholds.** Datasets without rotation have exactly zero true motion, while the smallest real motion in COMMON (`line`) is 6.3 °/s, more than 10 times the threshold. With this rule B1 passes the gate on all four COMMON datasets and B0 fails it (no vibration removed), which is the intended outcome.

### 8.2 Use of RPM: allowed, declared, one ranking, plus a robustness report

**Problem.** `motor_speed` is a legitimate input (real drones get it from the ESC telemetry), but in COMMON it is exact: no delay, no noise. This favours methods that use it.

**Rule.**
1. Using `motor_speed` is allowed. Set `uses_rpm = true` in `meta`; the results table shows this flag.
2. **One ranking** for all methods, on the data as given, so every team is compared under the same conditions.
3. A method with `uses_rpm = true` must also submit a second run with degraded RPM, reported next to the ranking but not ranked:
   `rpm_d[n] = rpm[n − d] · (1 + 0.01 · w[n])`, with `d = round(0.002 · fs)` (2 ms delay; the first d samples use `rpm[0]`) and `w` standard Gaussian noise drawn with `numpy.random.default_rng(0)`, one value per sample and motor.

**Why.** A separate ranking would split a small class into even smaller groups. The degraded run shows whether a method still works with realistic telemetry, which is what matters on a real drone.

---

These two rules are released as interface 0.2.4 and implemented in the scorer (rerun results: B1 ranked with mean M1 0.194 °/s, B0 not ranked). If you disagree, please send your alternative. Questions about the scorer: open an issue on the repository or contact Team-01.

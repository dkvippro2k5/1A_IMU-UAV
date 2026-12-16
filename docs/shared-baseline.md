# Shared baseline for the topic "UAV IMU Vibration Suppression"

**Interface 0.2.4 · data format UAV-IMU-COMMON 1.0.0 (commit `c470593`) · proposed by Team-01, 2026-12-16**

This page fixes what every team in the topic shares: the scope of the data generator, the scope of the algorithm, the data interface, and the evaluation (metrics and figures). Each team then upgrades its own generator and algorithm on top of it. Details and code: `docs/interface.md` and `docs/for-other-teams.md` in https://github.com/dkvippro2k5/uav-imu.

## 1. Data generator: shared scope

The shared baseline data are produced by the common generator [UAV-IMU-COMMON](https://github.com/tktran05/UAV-IMU-COMMON) 1.0.0 and are the same for all teams: datasets `line`, `circle`, `demo`, `hover`.

| Included in the baseline generator | Left to each team's upgrade |
|---|---|
| Reference trajectory from segments (goto, circle, figure-8, yaw spin, random, waypoints) | Motor-to-motor speed differences |
| Quadrotor 6-DoF simulation with a geometric controller, RK4 at 0.5 ms, 20 ms motor lag | Broadband vibration, frame resonance |
| Motor vibration: harmonics k = 1, 2, 3 of each motor's speed, amplitude ∝ (speed / hover speed)² | Sensor bias and drift, quantization, saturation |
| White sensor noise | Other sampling rates, aliasing, missing or delayed RPM |
| Output at fs = 2000 Hz, IMU at the centre of mass | Any other effect that challenges filters |

**Rule for upgrades:** a team's data must keep the format of section 3 so that every algorithm can run on it unchanged. A team states in its generator document which effects it adds and how strong they are.

## 2. Algorithm: shared scope

- **Task:** from the measured IMU signals, output filtered gyro and accel signals that keep the true motion and remove the vibration.
- **Causal:** the output at sample n uses inputs up to n only (no `filtfilt`, no look-ahead).
- **Inputs allowed:** only the `_input.npz` file. The truth file is used for scoring only.
- **Sampling rate:** read from `meta["fs"]`; never assume 2000 Hz.
- **Calibration:** the first 1 s (hover) may be used.
- **RPM:** using `motor_speed` is allowed and must be declared (`uses_rpm = true`). Such a method also reports a run with degraded RPM: `rpm_d[n] = rpm[n − d] · (1 + 0.01 · w[n])`, d = round(0.002 · fs), first d samples use `rpm[0]`, w standard Gaussian from `numpy.random.default_rng(0)`, one value per sample and motor. This run is reported, not ranked.
- **Tuning:** on team data, tune on `group = tune` only, one parameter set for all cases.

**Baselines** (fixed, never tuned):

| Code | Definition |
|---|---|
| B0 | no filter: output = measurement |
| **B1** | causal 2nd-order Butterworth low-pass, gyro 100 Hz, accel 50 Hz: `butter(2, fc, fs=fs, output="sos")` + `sosfilt`, state `sosfilt_zi(sos) * x[0]`, each axis separately |

## 3. Data interface

**Input** `<name>_input.npz` (what an algorithm reads):

| Key | Shape | Unit |
|---|---|---|
| `t` | (N,) | s, uniform step 1/fs |
| `gyro_meas` | (N, 3) | rad/s, body frame FLU |
| `acc_meas` | (N, 3) | m/s², specific force (≈ [0, 0, +9.81] at rest) |
| `motor_speed` | (N, 4) | rad/s, motors 1 front-left, 2 front-right, 3 rear-right, 4 rear-left |
| `meta` | JSON | contains at least `fs` |

**Truth** `<name>_truth.npz` (scoring only): `gyro_true`, `acc_true`, `gyro_vib`, `acc_vib`, `gyro_noise`, `acc_noise`, with `meas = true + vib + noise`; plus `p`, `v`, `q`, `p_ref`, `yaw_ref`, `seg_id`, `seg_names`.

**Algorithm output** `submissions/<team>/<name>.npz`: `gyro_filt` (N, 3), `acc_filt` (N, 3), same length as the input, no NaN; `meta` JSON with `team`, `method_name`, `uses_rpm`, `interface_version` (`"0.2.4"`; `"0.2.3"` is still accepted because the file format did not change).

## 4. Evaluation

Error e = filtered − true. LP80 = 4th-order Butterworth, 80 Hz, zero-phase, applied to the whole record, **for scoring only**. The first and last 0.5 s are discarded.

| Code | Meaning | Computation | Better |
|---|---|---|---|
| M0 | bias | mean of e per axis (no LP80) | near 0 |
| **M1** | error on the true motion (0–80 Hz) | LP80(e) → cut → subtract mean → RMS pooled over 3 axes | lower |
| M2 | delay | shift τ ∈ 0–20 ms minimising RMS(LP80(filtered)(t) − LP80(true)(t − τ)), parabolic refinement. **n/a** if RMS of LP80(true) after cut and mean removal is below 0.5 °/s (gyro) or 0.02 m/s² (accel) | lower |
| M3 | residual vibration | power filtered / power measured in 100 Hz – min(1000, 0.9·fs/2), 3 axes pooled, dB | more negative |

**Ranking (gyro):** a method is ranked if, on every COMMON dataset, M3 ≤ M3 of B1 and, where M2 is defined, M2 ≤ 3 ms. Ranked methods are ordered by gyro M1 averaged over the COMMON datasets. Accelerometer and team data are reported, not ranked.

**Reference results (gyro, COMMON):** B1 passes the gate on all four datasets; B0 fails it (M3 = 0 dB). B1: M1 = 0.1163 / 0.0844 / 0.5047 / 0.0710 °/s and M3 = −9.44 / −9.03 / −9.66 / −8.75 dB on line / circle / demo / hover; M2 = 2.2 ms (n/a on hover).

**Figures every team shows** (same layout, so results can be put side by side):

1. **Time:** gyro x, true vs measured vs filtered, 1 s window during a manoeuvre.
2. **Spectrum:** PSD of true, measured and filtered gyro, with the 0–80 Hz band (M1) and the 100 Hz – 1 kHz band (M3) marked.
3. **Trade-off:** M2 against M3 per dataset, with the gate region (M2 ≤ 3 ms, M3 ≤ B1) shaded, B0 and B1 included.
4. **Table:** M0–M3 per dataset and sensor, with the gate result, as written by the scorer (`src/evaluator/score.py`, CSV).

**Cross-test report** (after the final version): for each data set received from another team, run the algorithm unchanged and report the four items above plus **pass / fail** of the gate, the cause of any failure and the proposed fix.

---

Unless a team objects, this is the shared baseline. Please reply with objections or proposed changes to Team-01.

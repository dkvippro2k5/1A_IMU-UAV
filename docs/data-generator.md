# Data generator (Team-01)

The team's generator produces synthetic quadrotor flights in the file format of the shared generator UAV-IMU-COMMON 1.0.0, so every team's algorithm runs on them unchanged. This document gives the scope, the models with their equations and parameter values, the data sets, how to regenerate them, the checks, and the limits. File format: [interface.md §2](interface.md); shared scope: [shared-baseline.md §1](shared-baseline.md).

## 1. Scope

| Shared baseline generator (UAV-IMU-COMMON, all teams) | Added by the team generator |
|---|---|
| 6-DoF simulation with a controller, 4 trajectories | 8 analytic maneuvers (4 tune, 4 eval) with up to 850 °/s and 4 g |
| Harmonics k = 1, 2, 3 of each motor, amplitude ∝ Ω² | Same, plus per-motor and per-axis gains, and motors that differ by ±3 % |
| White sensor noise | Broadband vibration, frame resonance |
| | Real sensor: bias and drift, on-chip low-pass, 16-bit quantization, range limit |
| | Edge cases: aliasing (1 kHz, no anti-alias filter), accelerometer saturation |
| | **Challenge 0.4.0:** faulty RPM telemetry, drifting resonance |

All data are synthetic. NeuroBEM and INSANE flight data were used only as references for realistic ranges (RPM, motion, vibration level); no recorded data enters the files.

## 2. Pipeline

```text
maneuver (position, yaw)  ──► differential flatness ──► true gyro, true accel, motor speeds Ω_m(t)
                                                              │
vibration(Ω_m, phase) + broadband + resonance ◄──────────────┘
                │
true + vibration + bias + white noise ──► clip ──► on-chip low-pass ──► decimate 12 kHz → 2 kHz ──► quantize
                │
COMMON files: _input.npz (meas, motor_speed)   _truth.npz (true, vib, noise, p, v, q, bias)
```

Code: `src/data_generator/flight_model.py` (motion), `generator.py` (vibration and sensor), `common_format.py` (files), `make_data.py`, `levels.py`, `challenge.py` (data sets).

## 3. Motion: analytic flights and differential flatness

Each maneuver is a closed-form position and yaw: sums of sines, p(t) = Σ A sin(2π f t + φ) per axis. A degree-9 smoothstep envelope holds hover for the first and last 1.5 s, so velocity to snap start and end at zero.

| Group | Maneuver | Description | Length |
|---|---|---|---|
| tune | `t1_circle` | horizontal circle, radius 2 m, 0.45 Hz, fixed heading | 30 s |
| tune | `t2_line_osc` | back and forth along x, 3.2 m at 0.5 Hz (thrust up to 4 g) | 30 s |
| tune | `t3_vertical_osc` | up and down, 0.46 m at 0.7 Hz (no rotation) | 30 s |
| tune | `t4_random` | random multisine in x, y, z and yaw (seed 11) | 40 s |
| eval | `e1_lemniscate` | figure-eight, 1.8 m × 0.9 m at 0.3 Hz | 30 s |
| eval | `e2_spin_climb` | yaw spin at 2 rad/s with vertical and sideways oscillation | 30 s |
| eval | `e3_random` | random multisine (seed 23) | 40 s |
| eval | `e4_side_osc` | sideways along y, 3.2 m at 0.5 Hz, slow vertical motion | 30 s |

Every signal then follows by differential flatness with linear rotor drag (Faessler, Franchi, Scaramuzza, RA-L 2018):

1. Thrust direction and attitude from acceleration a, velocity v (drag D = diag(0.40, 0.40, 0.10) s⁻¹) and yaw ψ.
2. Body rates ω from the attitude, by central differences on SO(3) at 4 kHz.
3. Torques from Euler's equation: τ = J ω̇ + ω × J ω.
4. Motor forces from the X mixer, motor speeds Ω_m = √(F_m / k_f,m); the four thrust coefficients differ (scale 1.03, 0.98, 1.015, 0.975), so the four spectral lines never coincide.

Outputs: `gyro_true` = ω; `acc_true` = Rᵀ(a + g z_W) (specific force, body frame FLU); `motor_speed` in COMMON order FL, FR, RR, RL. Airframe (assumed, 5-inch class): 0.75 kg, J = diag(2.5, 2.1, 4.3)·10⁻³ kg m², arm 0.08 m, hover 210 rev/s. Motor speed over all maneuvers: 59–406 Hz. A maneuver is refused if a motor leaves 40–470 Hz.

## 4. Vibration

Simulated at f_sim = 12 kHz. For motor m with speed Ω_m(t) and phase θ_m(t) = ∫ Ω_m dt (not Ω·t, so the phase stays continuous when the speed changes):

**Harmonics**

    v_h(t) = Σ_m Σ_k A · (Ω_m / (2π · 200 Hz))² · r_k · g_m,k · sin(k θ_m(t) + φ_m,k),   k = 1, 2, 3

- r = (1, 0.35, 0.5); k = 3 is the blade-pass frequency of a 3-blade propeller.
- g_m,k ~ U(0.4, 1) per motor, harmonic and axis: a property of the airframe (fixed seed 7, the same for every flight).
- φ_m,k ~ U(0, 2π): a property of the flight.
- A = first-harmonic amplitude per motor at 200 Hz (table in §6).

**Broadband** (airflow, ESC switching): white noise band-passed 50–1000 Hz (Butterworth 2, zero-phase), normalised to unit RMS, then scaled by 0.3 A · mean_m(Ω_m²) / (2π · 200)².

**Frame resonance**: all vibration passes x + (G − 1) · BP(x), BP = 2nd-order peak filter (iirpeak) at f_r = 140 Hz, Q = 8, G = 4. The response is ×4 at 140 Hz and ≈ 1 far from it.

## 5. Sensor (BMI270)

    y = clip(true + vibration + bias + white noise, ±range) → low-pass (Butterworth 2) → decimate → round to 16 bits

| Parameter | Gyroscope | Accelerometer | Source |
|---|---|---|---|
| noise density | 0.007 °/s/√Hz | 160 µg/√Hz | datasheet BST-BMI270-DS000-07 |
| constant bias | U(±0.5 °/s) | U(±20 mg) | datasheet (offset) |
| bias drift | random walk, 5·10⁻⁴ °/s/√s | 2·10⁻⁴ m/s²/√s | assumption |
| range | ±2000 °/s | ±16 g | datasheet |
| on-chip low-pass | 751 Hz | 740 Hz | datasheet; order 2 is an assumption |
| output rate | 2 kHz | 2 kHz | assumption (COMMON format; a real BMI270 uses 3.2 / 1.6 kHz) |

White noise is added at f_sim with standard deviation density · √(f_sim / 2) and then passes the on-chip low-pass, so after decimation its density matches the datasheet.

Truth file keys: `*_vib` = vibration as it appears in `*_meas` (after the low-pass); `*_noise` = everything else (noise, bias, quantization, clipping, low-pass lag on the motion); always `meas = true + vib + noise`. Extra keys: `*_bias`, `*_vib_prefilter`.

## 6. Data sets

**Cases** (data 0.3.0, `data/advanced/<case>/`, 8 maneuvers each)

| Case | A gyro / accel at 200 Hz | Special |
|---|---|---|
| `light` | 5 °/s / 1 m/s² | |
| `medium` | 15 °/s / 4 m/s² | |
| `heavy` | 40 °/s / 10 m/s² | |
| `medium_alias` | as medium | 1 kHz, no on-chip low-pass: harmonics fold |
| `heavy_sat` | as heavy | accelerometer range ±4 g: saturation |

**Levels** (`data/levels/<level>/`, medium amplitude, same maneuvers and random streams, so neighbouring levels differ only by the added effect)

| Level | Adds |
|---|---|
| L0 | motion + harmonics + white noise; four identical motors, ideal ADC (comparable to COMMON) |
| L1 | motors that differ (±3 %): close lines, beating |
| L2 | broadband vibration + 140 Hz resonance |
| L3 | real sensor: bias, drift, quantization, range (= case `medium`) |
| L4 | aliasing, saturation (= `medium_alias`, `heavy_sat`) |

**Challenge 0.4.0** (`data/challenge/<case>/`, base `medium`, 8 maneuvers each). Written for the cross-test: effects that a filter on a real drone must survive and that the shared baseline does not contain.

| Case | Effect | Why it is realistic | What it tests |
|---|---|---|---|
| `rpm_telemetry` | `motor_speed` is ESC telemetry: 10 ms late, updated at 100 Hz and held between updates, 1 % noise per update, three 0.3 s drop-outs where all motors read 0. The vibration still follows the real speed (truth key `motor_speed_true`) | RPM comes from ESC telemetry (bidirectional DShot or serial), which is delayed, slower than the IMU and loses frames | methods that use RPM: tracking with stale values, detecting and surviving invalid telemetry |
| `resonance_drift` | frame resonance centred at 170 + 50 sin(2π t / 20 s) Hz, moving between 120 and 220 Hz, instead of fixed at 140 Hz | frame modes shift with temperature, battery and payload; here exaggerated to make the effect visible within one flight | filters tuned once (fixed notch, calibration at start) |

`meta.challenge` gives the effect, its parameters and, for `rpm_telemetry`, the drop-out times; `meta.version` = `uav-imu-challenge 0.4.0`. The telemetry parameters are typical hobby-ESC values, not measured.

## 7. Regenerate and check

```bash
python -m src.data_generator.make_data      # data/advanced (0.3.0), ~0.8 GB
python -m src.data_generator.levels         # data/levels, ~0.5 GB
python -m src.data_generator.challenge      # data/challenge (0.4.0)
cd data/<folder> && sha256sum -c MANIFEST.sha256
```

Seeds are fixed, so the same code produces bit-identical arrays. Adding the challenge effects did not change data 0.3.0 (checked by regenerating `medium/t1_circle`: identical `gyro_meas`, `acc_meas`, `motor_speed`). Data files are not in git; download from Drive `Projects/Project-1/Team-01/` or regenerate.

## 8. Checks

- **Motion** (`tests/test_flight_model.py`): integrating gyro and accel alone gives back attitude (< 0.1°), velocity and position (< 5 mm); hover equilibrium; mixer round trip; motor order and roll sign after conversion to COMMON; clean motion has ≤ 10⁻⁶ of its power above 30 Hz.
- **Vibration and sensor** (`tests/test_generator.py`): peaks at the motor orders; amplitude ∝ Ω²; a chirp follows the RPM; aliasing lands where predicted; noise density after the sensor; saturation flagged and clipped; broadband ∝ Ω²; resonance peak; COMMON keys, shapes and `meas = true + vib + noise`.
- **Challenge** (`tests/test_challenge.py`): drift 0 reproduces the fixed resonance exactly; the drifting peak is at 220 Hz and 120 Hz at the expected times; telemetry delay, hold, noise and drop-outs; the format and the true speed are kept.
- **Against references**: vibration peaks track the RPM (median offset 1.0–6.4 Hz per maneuver); motor range 59–406 Hz vs 61–437 Hz in NeuroBEM; vibration ∝ RPM^1.92 in INSANE, which supports A ∝ Ω²; real vibration at ≈ 197 Hz (INSANE) ≈ 14 m/s² RMS, between `medium` and `heavy`.

## 9. Limits

- **Not calibrated against a real sensor:** vibration amplitude, harmonic ratios, resonance frequency and gain, telemetry parameters.
- **Not simulated:** phase correlation between gyro and accel vibration, 1/f noise, axis misalignment, scale-factor error, dropped IMU samples, temperature effects on the IMU.
- **Idealised motion:** perfect tracking, no wind, no motor lag, no controller corrections; the shared COMMON data cover the closed-loop case.
- `p_ref = p` and a single segment (a real flight has no reference trajectory).

Conclusions drawn from these data hold only within the effects and levels listed here.

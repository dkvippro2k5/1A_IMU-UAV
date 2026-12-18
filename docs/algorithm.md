# Team algorithm: RPM-Notch

Code: [`src/algorithm/rpm_notch.py`](../src/algorithm/rpm_notch.py). Tests: [`tests/test_rpm_notch.py`](../tests/test_rpm_notch.py). Tuning table: [`reports/rpm_notch_tuning.md`](../reports/rpm_notch_tuning.md).

```
python -m src.algorithm.run --method rpm_notch          --data data/baseline --out submissions/RPM-Notch
python -m src.algorithm.run --method rpm_notch_degraded --data data/baseline --out submissions/RPM-Notch-degraded
python -m src.run_all --methods b0 b1 rpm_notch rpm_notch_degraded
```

## 1. Idea

Most of the vibration comes from the motors: lines at k·f_m, where f_m = ω_m/2π is the speed of motor m and k = 1, 2, 3. `motor_speed` tells us exactly where these lines are, so a **notch** at each line can remove it with almost no delay (about 0.1 ms per notch). A low-pass such as B1 removes them too, but delays the motion by 2.25 ms.

Notches cannot remove **broadband** vibration (airflow, ESC, the frame resonance at 140 Hz in the team data). There we need some low-pass, and the question is how much. The method answers it **while flying**. It runs B1 on the input in parallel, as a reference. Over the last 0.25 s it adds just enough low-pass to keep the vibration left 1 dB below what B1 would leave. That is the ranking gate (M3 ≤ M3 of B1), checked locally and continuously.

| | B1 | RPM-Notch |
|---|---|---|
| removes motor lines | partly (−8 dB at 150 Hz) | yes (−40 dB and more) |
| removes broadband vibration | yes | only as much as needed to beat B1 |
| delay on the motion | 2.25 ms always | 0.65 ms (lines only) to about 1.5 ms (team data) |

## 2. Block diagram

```mermaid
flowchart LR
    W[motor_speed ω_m] --> A[RPM average<br/>last 2 ms, in Hz]
    A --> P[notch plan per 2 ms block<br/>k·f_m, folding, on/off]
    X[gyro_meas x] --> N[12 notches in cascade<br/>4 motors × 3 harmonics]
    P --> N
    N -- y_n --> L[low-pass = B1 filter<br/>2nd order, 100 Hz]
    L -- y_l --> M(("y = (1−α)·y_n + α·y_l"))
    N -- y_n --> M
    X --> R[B1 on the input<br/>reference]
    N -. y_n .-> D[running decision<br/>band power 100 Hz..0.45 fs<br/>over the last 0.25 s]
    L -. y_l .-> D
    R -. ref .-> D
    D -- α --> M
    M --> Y[gyro_filt]
```

For the chalk version on the board: `x → [notches(RPM)] → y_n → [LP 100 Hz] → y_l`, the two mixed by α, and α comes from a power comparison with `B1(x)`.

## 3. Equations

### 3.1 RPM and notch frequencies

```
f_m[n]   = mean of ω_m[j] / 2π over the last L samples (j = n−L+1 .. n), L = round(0.002 fs)    (non-finite samples skipped)
f_m,k    = k · f_m,        k = 1, 2, 3
```

Notch coefficients are updated once per block of 2 ms (4 samples at 2 kHz). The block starting at n₀ uses f_m[n₀] only: no RPM sample after n₀ is used.

**Smoothing of the RPM.** The exact RPM needs none. A short average helps with the degraded RPM of interface rule 5 (1 % noise per sample): 4 samples halve the noise. A 10 ms average lags too much when the speed changes (tuning table: M1 2.636 instead of 2.603 with degraded RPM).

### 3.2 Frequency folding

Without an anti-alias filter (case `medium_alias`, fs = 1 kHz), a line above fs/2 appears at its alias. The notch is placed there:

```
f_a = | f − fs · round(f / fs) |          e.g. 3 × 200 Hz = 600 Hz at fs = 1000 Hz  →  f_a = 400 Hz
```

A notch is skipped if f_a < 30 Hz (it would cut the motion band) or f_a > 0.49 fs (too close to Nyquist).

### 3.3 Notch design

Second-order notch at f₀ = f_a with −3 dB bandwidth B = f₀ / Q, Q = 12 (the design of `scipy.signal.iirnotch`):

```
ω₀ = 2π f₀ / fs,    g = 1 / (1 + tan(π B / fs))

         1 − 2 cos ω₀ z⁻¹ + z⁻²
H(z) = g · ─────────────────────────────────
         1 − 2 g cos ω₀ z⁻¹ + (2g − 1) z⁻²
```

- Zeros on the unit circle at e^{±jω₀}: the gain at f₀ is exactly 0.
- Poles at the same angle, radius √(2g − 1) ≈ 1 − πB/fs: just inside the circle, so the notch is narrow and stable.
- Gain 1 at DC (H(1) = 1), so gravity and the motion pass unchanged.
- Delay at low frequency ≈ 1 / (2π Q f₀): 0.088 ms at 150 Hz (checked against `scipy.signal.group_delay`: 0.090 ms). With 12 notches at 150 / 300 / 450 Hz the total is 4 · (1 + ½ + ⅓) · 0.088 ms = **0.65 ms**, the M2 measured on COMMON.

The bandwidth comes from the **folded** frequency (B = f_a/Q). In the first version it came from the unfolded one, so a 3rd harmonic at 900 Hz folded to 100 Hz got a 112 Hz wide notch with about 1.6 ms of delay (medium_alias t1_circle: M2 = 3.64 ms, gate failed).

### 3.4 Coefficients that change during the flight (and plan task C2)

The 12 sections run in one `scipy.signal.sosfilt` call per block, and each section keeps its state between blocks.

- **Fallback per block (C2).** In a block where a motor's speed is below 20 Hz or not finite (idle at take-off or landing, missing samples), its 3 notches are replaced by `[1, 0, 0, 1, 0, 0]` (pass) for that block only. They come back on at the first block where the speed is valid again.
- **State correction.** `sosfilt` keeps the state in transposed direct form II, where the state for a constant input c is `S·c` with `S = [b₁ − a₁ + b₂ − a₂, b₂ − a₂]` (for a notch, S = [1 − g, 1 − g]). S depends on the coefficients. Without a correction, every coefficient change with gravity on the accelerometer (9.81 m/s²) leaves a wrong state that rings in the narrow notch. Our first version had a 4.6 m/s² transient when the motors stopped. At each block we therefore add `(S_new − S_old) · x[n₀ − 1]` to the state. This keeps the slow part consistent, as direct form I does by construction (flight-controller firmware such as Betaflight uses direct form I for notches whose frequency changes). The test `test_switching_the_notches_off_and_on_adds_no_transient_to_the_motion` checks that a 2 Hz motion with gravity goes through an idle block with no step and no ringing.

### 3.5 Low-pass choice: the running decision (plan task C1)

The low-pass branch is the B1 filter itself (2nd-order Butterworth, 100 Hz gyro / 50 Hz accel) applied to the notched signal:

```
y_l = LP(y_n),        y = (1 − α) · y_n + α · y_l,        α ∈ [0, 1] per axis and per sample
```

For the decision, the band-pass `BP` (4th-order Butterworth over the M3 band, 100 Hz .. min(1000, 0.45 fs)) and a running mean ⟨·⟩ over the last 0.25 s give

```
Pnn = ⟨BP(y_n)²⟩,  Pll = ⟨BP(y_l)²⟩,  Pnl = ⟨BP(y_n)·BP(y_l)⟩,  Pref = ⟨BP(B1(x))²⟩

P(α) = (1 − α)² Pnn + 2α(1 − α) Pnl + α² Pll           (vibration power of y in the window)
```

α is the smallest value with P(α) ≤ 10^(−1/10) · Pref, that is 1 dB under B1. If P(0) is already below, α = 0; if no α ≤ 1 reaches it, α = 1. P is a quadratic in α, so this is the smaller root of `(Pnn − 2Pnl + Pll) α² − 2(Pnn − Pnl) α + (Pnn − target) = 0`.

Why this design:

- **Gate checked locally, not proven.** M3 is the band power of the whole flight, close to the sum of the window powers, so keeping each window 1 dB under B1 aims at the gate. The 1 dB margin covers the difference between the internal estimate (band-pass, running mean) and the evaluator's Welch PSD. This held on every dataset we ran (all synthetic: COMMON, team, levels, challenge), but it is **not a guarantee**: section 7 gives two counterexamples.
- **A floor in practice, not in theory.** α = 1 gives notches followed by B1. With fixed notches that leaves no more vibration than B1, because a notch only removes power. With notches that change or switch off and on during the flight it can leave more (section 7, RPM dropouts). Without any valid RPM the notches stay off and the output is a blend of x and B1(x). It stayed at or under B1 in our tests (`test_without_rpm_there_is_no_more_vibration_than_b1`), but this is not proven either: on the 60 Hz counterexample of section 7 without RPM it is 0.0005 dB above B1.
- **Delay.** For slow motion the blend is delayed by about τ_notches + α · 2.25 ms. α is only as large as the vibration requires: 0 on COMMON (0.65 ms), 0.3 on average on team data (1.35–1.55 ms).
- **Why not decide once.** The version before C1 chose the low-pass once, from the first second (hover). Hover is the quietest part of a flight: the motors are slow and broadband vibration grows with Ω². The figure shows α at 0–0.3 in hover and 0.4–0.65 during the manoeuvres. Deciding at hover only passes the gate on 6/20 tune datasets.

![Running decision](../reports/figures/rpm_notch_decision.png)

*Team data medium / t2_line_osc (tune), gyro. Top: motor speeds. Middle: α per axis. Bottom: vibration power over the last 0.25 s, relative to the input. Notches alone (orange) leave the broadband vibration; the output (green) stays just under B1 (black).*

## 4. Causality

Sample n of the output depends on input and RPM samples up to n only:

| Step | Uses |
|---|---|
| RPM average f_m[n] | ω_m[n−L+1 .. n] |
| notch coefficients of the block starting at n₀ | f_m[n₀] |
| state correction at n₀ | x[n₀ − 1] |
| notches, low-pass, B1 reference, band-pass | causal IIR filters (`sosfilt`), past and present samples |
| running means, α[n] | samples up to n |
| degraded RPM | ω[n − d], d = round(0.002 fs) |

No `filtfilt`, no FFT over the record, no truth file. Test: `test_output_before_k_does_not_depend_on_samples_after_k` (in `tests/test_algorithm.py`) changes gyro, accel **and motor_speed** after k = 2500. It checks that the output before k is bit-identical, for every method and at fs = 2000 and 1000 Hz.

## 5. Parameters and how they were chosen

Tuned **only on the 20 team datasets with `group = tune`** (5 cases × t1–t4), gyro, with the scorer's metrics. The eval group, COMMON and the levels were run once, after the choice. Reproduce with `python -m src.algorithm.tune_rpm_notch --jobs 8`.

| Parameter | Value | Why |
|---|---|---|
| harmonics k | 1, 2, 3 | the generators put lines at k = 1, 2, 3; k = 1–2 leaves the 3rd harmonic (M1 2.631), k = 1–4 adds delay for nothing (2.502) |
| Q | 12 | narrower notches add less delay; Q 6: M2 1.79 ms, M1 2.496; Q 16: no gain (2.470) |
| RPM average | 2 ms | robust to degraded RPM; 10 ms lags (M1 2.636 degraded) |
| block | 2 ms | coefficients follow the RPM; 5 ms: M1 2.498 |
| RPM below which a motor is off | 20 Hz | plan C2 |
| notch floor | 30 Hz | 20 Hz is better with exact RPM (2.394) but worse with degraded RPM (2.623 vs 2.603); 50 Hz loses folded lines (2.541) |
| low-pass branch | B1 filter (100 Hz gyro, 50 Hz accel) | α = 1 then means notches + B1; 120 Hz: M1 2.513; 150 Hz cannot reach B1 (12/20) |
| window | 0.25 s | follows the flight faster than 0.5 s (M1 2.483) or 1 s (2.488) |
| margin | 1 dB | 0 dB fails on 9/20 (window power ≠ Welch power); 0.5 dB passes but with only 0.4 dB left in the worst case |

Tuning table (gyro, 20 tune datasets; "gate" counts M3 ≤ M3 of B1 and M2 ≤ 3 ms):

| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |
|---|---|---|---|---|---|---|
| **chosen** | **20/20** | **2.450** | **0.835** | 1.54 | 1.78 | −0.9 |
| chosen, degraded RPM | 20/20 | 2.603 | 0.865 | 1.58 | 1.88 | −0.9 |
| decision from the first 1 s only (before C1) | 6/20 | 2.461 | 0.828 | 1.05 | 1.28 | +4.6 |
| notches only (α = 0) | 1/20 | 2.510 | 0.845 | 0.79 | 0.87 | +6.2 |
| notches + B1 always (α = 1) | 11/20 | 2.861 | 1.019 | 3.01 | 3.05 | −2.8 |
| q = 6 | 20/20 | 2.496 | 0.861 | 1.79 | 2.15 | −0.9 |
| q = 8 | 20/20 | 2.459 | 0.842 | 1.63 | 1.91 | −0.9 |
| q = 16 | 20/20 | 2.470 | 0.844 | 1.53 | 1.75 | −0.9 |
| window 0.5 s | 20/20 | 2.483 | 0.849 | 1.57 | 1.95 | −0.7 |
| window 1 s | 20/20 | 2.488 | 0.853 | 1.57 | 1.96 | −0.8 |
| margin 0 dB | 11/20 | 2.442 | 0.831 | 1.40 | 1.64 | +0.0 |
| margin 0.5 dB | 20/20 | 2.446 | 0.833 | 1.47 | 1.71 | −0.4 |
| margin 2 dB | 20/20 | 2.463 | 0.841 | 1.69 | 1.91 | −1.8 |
| low-pass branch 120 Hz | 20/20 | 2.513 | 0.854 | 1.46 | 1.68 | −0.3 |
| low-pass branch 150 Hz | 12/20 | 2.624 | 0.897 | 1.57 | 1.97 | +1.8 |
| harmonics 1-2 | 20/20 | 2.631 | 0.859 | 1.84 | 2.01 | −0.8 |
| harmonics 1-4 | 20/20 | 2.502 | 0.857 | 1.68 | 2.06 | −0.9 |
| notch floor 50 Hz | 20/20 | 2.541 | 0.844 | 1.54 | 1.78 | −0.9 |
| notch floor 20 Hz | 20/20 | 2.394 | 0.829 | 1.55 | 1.87 | −0.9 |
| notch floor 20 Hz, degraded RPM | 20/20 | 2.623 | 0.867 | 1.59 | 2.03 | −0.9 |
| RPM average 10 ms, degraded RPM | 20/20 | 2.636 | 0.879 | 1.65 | 1.92 | −0.9 |
| block 5 ms | 20/20 | 2.498 | 0.843 | 1.57 | 1.85 | −0.9 |

Rejected earlier, before the table (fixed in the code):
- bandwidth from the unfolded frequency: 19/20 (medium_alias t1_circle M2 = 3.64 ms);
- `sosfilt` state not corrected when the coefficients change: 4.6 m/s² ringing on the accelerometer when the motors stop.

### 5.1 Against comparison baselines (chosen on tune, evaluated once)

Does each part of the method earn its place? Three baselines were chosen on the 20 team tune datasets only, frozen, then run once on the held-out data ([reports/rpm_notch_baselines.md](../reports/rpm_notch_baselines.md), full grid there). Mean gyro M1 (°/s) · mean M2 (ms) · gate:

| Method | COMMON (4) | team eval (20) | levels eval (12) | challenge eval (32) |
|---|---|---|---|---|
| B1 | 0.194 · 2.23 · 4/4 | 2.536 · 2.46 · 20/20 | 1.461 · 2.52 · 12/12 | 2.213 · 2.52 · 32/32 |
| **RPM-Notch** | **0.094 · 0.68 · 4/4** | **2.089 · 1.36 · 20/20** | **0.747 · 1.06 · 12/12** | **1.854 · 1.49 · 32/32** |
| constant α = 0.5 (no running decision) | 0.161 · 1.81 · 4/4 | 2.150 · 1.92 · 20/20 | 1.152 · 1.95 · 12/12 | 1.918 · 1.93 · 27/32 |
| fixed notches at hover speed, running α | 0.147 · 0.98 · 4/4 | 2.433 · 2.35 · 20/20 | 1.420 · 2.37 · 12/12 | 2.133 · 2.37 · 32/32 |
| fixed notches at hover speed, α = 0.9 | 0.223 · 2.70 · 4/4 | 2.599 · 2.81 · 20/20 | 1.609 · 2.86 · 12/12 | 2.320 · 2.83 · 32/32 |
| notches only (α = 0) | 0.094 · 0.68 · 4/4 | 2.116 · 0.81 · 0/20 | 0.682 · 0.84 · 8/12 | 1.713 · 0.82 · 8/32 |

- **Tuned Butterworth = B1.** Over orders 1–4 and cut-offs 60–200 Hz, only order 2 at 90 or 100 Hz passes on all 20 tune datasets, and 100 Hz has the lower M1. Order 1 never leaves as little vibration as B1; orders 3–4 pass less often and add delay. This holds within Butterworth orders 1–4 and the cut-offs tried, and is partly by construction: the gate is M3 ≤ M3 of B1, so a 2nd-order filter above 100 Hz fails by definition.
- **RPM tracking is worth it.** Notches frozen at the hover speed lose most of the gain (team eval 2.433 vs 2.089; COMMON 0.147 vs 0.094), because the motor speed changes during manoeuvres.
- **The running decision is worth it.** A constant α has to be large enough for the worst tune flight, so it adds delay everywhere (1.9 ms instead of 1.4 ms) and still fails 5 of 32 challenge flights.
- **Notches alone** (α = 0) fail the gate wherever broadband vibration is left (team eval 0/20, challenge eval 8/32). Their M1 is lower than RPM-Notch on levels (0.682 vs 0.747) and challenge (1.713 vs 1.854), slightly higher on team eval (2.116 vs 2.089).

## 6. Results (evaluated once)

Scorer of interface 0.2.4 (`src/evaluator/score.py`), gyro. Team data and levels: mean over the 4 `eval` maneuvers of each case. "Degraded RPM" is the second run required by interface rule 5 (2 ms delay, 1 % noise, seed 0); it is reported, not ranked.

**Ranking on COMMON** (mean gyro M1 over hover, line, circle and demo, only if every dataset passes the gate):

| Method | mean M1 (°/s) | ranked |
|---|---|---|
| B0 | 0.0863 | no (M3 = 0 dB, above B1 everywhere) |
| B1 | 0.1941 | yes |
| **RPM-Notch** | **0.0943** | **yes (−51 % vs B1)** |
| RPM-Notch, degraded RPM | 0.1076 | yes |

| Data | Method | M1 (°/s) | M2 (ms) | M3 (dB) | gate |
|---|---|---|---|---|---|
| COMMON hover | B0 | 0.0926 | n/a | 0.0 | 0/1 |
|  | B1 | 0.0710 | n/a | −8.8 | 1/1 |
|  | **RPM-Notch** | **0.0682** | n/a | −35.7 | 1/1 |
|  | degraded RPM | 0.0869 | n/a | −33.3 | 1/1 |
| COMMON line | B0 | 0.0844 | 0.00 | 0.0 | 0/1 |
|  | B1 | 0.1163 | 2.22 | −9.4 | 1/1 |
|  | **RPM-Notch** | **0.0738** | 0.68 | −33.0 | 1/1 |
|  | degraded RPM | 0.0868 | 0.68 | −31.4 | 1/1 |
| COMMON circle | B0 | 0.0838 | 0.00 | 0.0 | 0/1 |
|  | B1 | 0.0844 | 2.25 | −9.0 | 1/1 |
|  | **RPM-Notch** | **0.0693** | 0.70 | −34.9 | 1/1 |
|  | degraded RPM | 0.0847 | 0.67 | −32.8 | 1/1 |
| COMMON demo | B0 | 0.0844 | 0.00 | 0.0 | 0/1 |
|  | B1 | 0.5047 | 2.22 | −9.7 | 1/1 |
|  | **RPM-Notch** | **0.1660** | 0.65 | −24.6 | 1/1 |
|  | degraded RPM | 0.1719 | 0.65 | −24.2 | 1/1 |

**Team data, eval group** (4 maneuvers per case):

| Case | Method | M1 (°/s) | M2 (ms) | M3 (dB) | gate |
|---|---|---|---|---|---|
| light | B0 | 0.3860 | 0.30 | 0.0 | 0/4 |
|  | B1 | 1.3978 | 2.53 | −15.6 | 4/4 |
|  | **RPM-Notch** | **0.8599** | 1.35 | −16.5 | 4/4 |
|  | degraded RPM | 0.8838 | 1.39 | −16.5 | 4/4 |
| medium | B0 | 1.0481 | 0.30 | 0.0 | 0/4 |
|  | B1 | 1.6624 | 2.53 | −15.6 | 4/4 |
|  | **RPM-Notch** | **1.2283** | 1.35 | −16.5 | 4/4 |
|  | degraded RPM | 1.2541 | 1.39 | −16.5 | 4/4 |
| heavy | B0 | 2.7620 | 0.30 | 0.0 | 0/4 |
|  | B1 | 2.8597 | 2.53 | −15.6 | 4/4 |
|  | **RPM-Notch** | **2.5699** | 1.35 | −16.5 | 4/4 |
|  | degraded RPM | 2.6098 | 1.39 | −16.5 | 4/4 |
| medium_alias (1 kHz) | B0 | 3.8146 | 0.00 | 0.0 | 0/4 |
|  | B1 | 3.8989 | 2.16 | −15.7 | 4/4 |
|  | **RPM-Notch** | **3.2186** | 1.38 | −16.7 | 4/4 |
|  | degraded RPM | 3.6881 | 1.42 | −16.7 | 4/4 |
| heavy_sat | B0 | 2.7620 | 0.30 | 0.0 | 0/4 |
|  | B1 | 2.8597 | 2.53 | −15.6 | 4/4 |
|  | **RPM-Notch** | **2.5699** | 1.35 | −16.5 | 4/4 |
|  | degraded RPM | 2.6098 | 1.39 | −16.5 | 4/4 |

(`heavy_sat` differs from `heavy` only by the accelerometer range, so the gyro rows are identical.)

**Generator levels, eval group:**

| Level | Method | M1 (°/s) | M2 (ms) | M3 (dB) | gate |
|---|---|---|---|---|---|
| L0_base | B0 | 0.1745 | 0.32 | 0.0 | 0/4 |
|  | B1 | 1.3605 | 2.52 | −17.4 | 4/4 |
|  | **RPM-Notch** | **0.4991** | 0.91 | −24.3 | 4/4 |
|  | degraded RPM | 0.5424 | 0.93 | −23.2 | 4/4 |
| L1_motor_spread | B0 | 0.1747 | 0.32 | 0.0 | 0/4 |
|  | B1 | 1.3605 | 2.52 | −17.4 | 4/4 |
|  | **RPM-Notch** | **0.5137** | 0.92 | −23.8 | 4/4 |
|  | degraded RPM | 0.5737 | 0.95 | −22.7 | 4/4 |
| L2_broadband_resonance | B0 | 1.0481 | 0.30 | 0.0 | 0/4 |
|  | B1 | 1.6623 | 2.53 | −15.6 | 4/4 |
|  | **RPM-Notch** | **1.2283** | 1.35 | −16.5 | 4/4 |
|  | degraded RPM | 1.2541 | 1.39 | −16.5 | 4/4 |

**Gate over all 68 datasets (gyro):** RPM-Notch 68/68, with degraded RPM 68/68, B1 68/68, B0 0/68. The version before C1 passed 4/8 datasets per team case.

**Accelerometer** (not ranked; same method with the 50 Hz B1-acc filter as reference and low-pass branch):

| Data | Method | M1 (m/s²) | M2 (ms) | M3 (dB) |
|---|---|---|---|---|
| COMMON (4) | B1 | 0.0121 | 4.89 | −21.1 |
|  | RPM-Notch | 0.0135 | 1.46 | −31.5 |
| team eval (20) | B1 | 0.5858 | 4.15 | −27.1 |
|  | RPM-Notch | 0.5354 | 3.76 | −28.0 |
| levels eval (12) | B1 | 0.0946 | 4.81 | −28.9 |
|  | RPM-Notch | 0.0728 | 3.28 | −29.9 |

## 7. Limits

Two counterexamples come first: they contradict claims made in earlier versions of this document. Both are synthetic signals (`tests/test_rpm_notch.py`, section (e)), but they show what can happen in flight.

- **Motion that falls on a folded harmonic is removed.** The notch floor is 30 Hz, but the motion band is 0–80 Hz, so a folded harmonic between 30 and 80 Hz is notched together with any motion at that frequency. Example at fs = 1 kHz: motion = 60 Hz sine of amplitude 1, one motor at 313.3 Hz, whose 3rd harmonic (940 Hz) folds to 60 Hz. B1 keeps 0.945 of the 60 Hz motion, RPM-Notch keeps 0.000006. It does happen in our data: on `medium_alias` (1 kHz) 27–33 % of the 2 ms blocks of t1, t2 and e4 have a notch under 80 Hz (9 % on t3 at both 1 and 2 kHz). There the 30–80 Hz content at those frequencies is folded vibration, not motion, and notching it helps. Raising the floor to 80 Hz makes M1 worse on medium_alias (e4 8.21 → 10.08, t1 7.70 → 9.34, t2 8.11 → 9.98, t3 1.49 → 1.56 °/s; e1, e2, e3 and t4 are unchanged). The method cannot tell motion from a folded line at the same frequency; it assumes the motion has no strong component there.
- **"Vibration ≤ B1" is not guaranteed.** On the same signal with a small 200 Hz line as the only vibration, RPM-Notch leaves M3 = −0.6 dB against −14.2 dB for B1. The strong 60 Hz motion leaks into the internal band-pass estimate of B1's vibration, so the target looks easy and α stays near 0 (mean 0.002). The evaluator's Welch PSD separates the two and sees the 200 Hz line almost untouched. If the RPM is also lost for 0.3 s of every second, the notches switch off and on. Their transients give +10.3 dB for RPM-Notch, and +0.8 dB even at α = 1 (notches + B1). The state correction of section 3.4 keeps the slow part consistent, not the oscillating part. On every dataset we ran (all synthetic) the gate passed, but the cross-test may find a case where it fails.
- **Where the COMMON gain comes from.** The mean gyro M1 drops from 0.194 (B1) to 0.094 °/s (−51 %). The `demo` dataset alone gives 85 % of the total absolute reduction (0.505 → 0.166). Without demo the mean M1 goes from 0.091 to 0.070 °/s, about −22 % (per dataset: circle −18 %, hover −4 %, line −37 %). The method beats B1 on all four.
- **Degraded RPM on COMMON.** With degraded RPM the gyro M1 is above B1 on hover (0.0869 vs 0.0710 °/s) and about equal on circle (0.0848 vs 0.0844). The gain then comes from line and demo.

- **Broadband vibration.** Notches remove lines only. On team data α ≈ 0.3 on average, so part of the B1 delay comes back (M2 1.35–1.55 ms instead of 0.65 ms). M1 is 10–38 % lower than B1 (heavy −10 %, light −38 %), but on light and medium B0 has an even lower M1. M1 only looks at 0–80 Hz, where a filter can only add delay; B0 fails the gate everywhere.
- **140 Hz frame resonance.** It amplifies the broadband vibration ×4 just above the 100 Hz cut-off, where B1 attenuates only about 7 dB, and no notch targets it. A next step would be a dynamic notch on the largest peak left after the RPM notches, from a running spectrum of the last 0.5 s (as Betaflight and PX4 do). It would remove most of this power for about 0.3 ms of delay instead of raising α. We tried it after the final version as a prototype, not merged into main (one peak above 200 Hz, Q = 5, tuned on tune data, evaluated once): better on challenge cases with high-frequency vibration (fast motion M1 1.78 → 1.61, strong odd orders 1.57 → 1.50, 260 Hz resonance 1.25 → 1.21), worse on COMMON (0.0943 → 0.0993), team eval (2.089 → 2.109) and levels (0.747 → 0.780). Not adopted: the remaining error is mostly broadband vibration, which only a low-pass removes.
- **Aliasing (fs = 1 kHz).** Folded lines are notched (M1 3.22 vs 3.90 °/s for B1), but folded broadband vibration lands in 0–80 Hz and nothing causal can separate it from the motion. With degraded RPM the gain is smaller (3.69), because the RPM error is multiplied by k and the alias of a high harmonic moves fast.
- **Vibration not at the harmonics but RPM present.** α goes to 1 and the delay becomes 0.65 + 2.25 ≈ 2.9–3.1 ms (row "notches + B1 always": max 3.05 ms). On another team's data with mostly broadband vibration, M2 could then exceed 3 ms. To watch in the cross-test.
- **α without vibration.** With no in-band power at all (a synthetic signal without noise), the decision compares two numbers close to 0 and α can take any value in [0, 1]. Harmless: the output stays between the notched signal and notches + B1.
- **Accelerometer.** Not tuned. On COMMON its M1 is above B1-acc (0.0135 vs 0.0121 m/s², +12 %; worse on 3 of 4 datasets, better only on demo; with degraded RPM 0.0158, worse on 4 of 4). With α = 0 the white noise between 50 and 80 Hz is not filtered. The accelerometer gains on delay (M2 1.3–1.7 ms vs 4.4–5.3 ms for B1), not on error.
- **Model.** The lines are assumed at k · f_m with k = 1, 2, 3, as in both generators. A real airframe may have other orders (blade-pass with 2 or 4 blades, bearing tones). Runtime: 0.7 s per sensor for a 30 s flight at 2 kHz (Python loop over 2 ms blocks).
- **On a flight controller (counted, not measured).** [reports/rpm_notch_runtime.md](../reports/rpm_notch_runtime.md): 26 biquads per axis (12 notches, 2 low-passes, 3 × 4 band-pass sections of the running decision), about 1,550 flops per sample for gyro + accelerometer, 3.1 Mflop/s at 2 kHz. The 0.25 s ring buffers of the running means need 48 kB in float32 at 2 kHz, far more than the filter states (1.3 kB); an exponential average would remove them but changes the decision (not tested). The whole method rerun in float32, with ring-buffer running sums as a microcontroller would compute them, gives the same M1 and M3 as float64 to the digits reported, for the gyro and the accelerometer (largest differences in the report). Streaming: the output up to sample k does not change when anything after k changes (test `test_output_before_k_does_not_depend_on_samples_after_k`), so a sample-by-sample run gives the same output up to rounding. Not measured: execution time and worst case on a real microcontroller. M2 is the signal delay, not the computing time.
- **Generated data.** The vibration in our data is generated from motor harmonics, the same model the notches use, which favours the method. The challenge cases (other orders, resonances, damage, late RPM) reduce this but come from the same simulator. In the advanced set, `heavy` and `heavy_sat` differ only in the accelerometer range, so their gyro results are identical: 16 distinct gyro signals among the 20 eval datasets, not 20. Level L2 is built from the same effects as team `medium`, and its gyro results agree to about 4 digits (eval M1 1.2283 vs 1.2283 °/s for RPM-Notch): the levels add L0 and L1, not a third independent set. In the challenge data, `rpm_telemetry` has the IMU signals of `medium` (only `motor_speed` differs).

# How we score vibration filters: summary for all teams

From Team-01 (IMU UAV). This page summarises the scoring in [interface.md §5](interface.md) (version 0.2.4). The full specification is there. We **propose** that every team use the same scoring, so results can be compared across teams. Comments are welcome.

## What is scored

Gyro and accelerometer are scored separately, on every dataset, from your output file (`gyro_filt`, `acc_filt`; format in [interface.md §3](interface.md)) and the truth file. Your algorithm may read only `_input.npz`. The truth file is used for scoring only.

## Two baselines

| Code | Definition | Purpose |
|---|---|---|
| B0 | no filter: output = measurement | shows how much harm the vibration does |
| **B1** | causal 2nd-order Butterworth low-pass, gyro 100 Hz, accel 50 Hz (`butter` + `sosfilt`, state started at `sosfilt_zi · x[0]`) | the main reference to beat |

## Four metrics

Error e = filtered − true, per axis. "LP80" = 4th-order Butterworth low-pass at 80 Hz, zero-phase (`sosfiltfilt`), used **only for scoring**.

| Code | Meaning | How it is computed | Better |
|---|---|---|---|
| M0 | bias | mean of e per axis, after cutting 0.5 s at each end (no LP80) | closer to 0 |
| **M1** | accuracy on the true motion (0–80 Hz) | e → LP80 over the **whole** record → cut 0.5 s at each end → subtract the mean → RMS over the 3 axes | lower |
| **M2** | delay | shift τ in 0–20 ms that minimises RMS(LP80(filtered)(t) − LP80(true)(t − τ)), refined by a parabolic fit | lower |
| M3 | residual vibration | power of filtered / power of measured in 100 Hz – min(1000, 0.9·fs/2), 3 axes pooled, in dB | more negative |

The order in M1 matters: filtering after the cut adds edge errors and made B0's M1 35–73 % too high on COMMON.

## Ranking [proposal]

Gyro only. A method is ranked if it passes **both** conditions on **every** COMMON dataset:

1. **M2 ≤ 3 ms** (B1's delay of 2.23 ms plus a margin), where M2 is defined (see below);
2. **M3 ≤ M3 of B1** on the same dataset (at least as much vibration removed as B1).

Ranked methods are then ordered by gyro **M1** averaged over the COMMON datasets (lower is better).

**Why a gate and not M1 alone:** LP80 removes most of the vibration from the error, while any causal filter adds lag error on the true motion. With M1 alone, doing nothing (B0) beats B1 on most datasets. The M3 condition removes B0, and the M2 condition stops a method from winning by filtering harder at the cost of delay.

The accelerometer is reported (M0–M3) but not ranked: accel B1 already has about 4.5 ms of delay.

## Reference values on COMMON 1.0.0 (gyro)

Use these to check your own scorer.

| Dataset | M1 B0 (°/s) | M1 B1 (°/s) | M2 B1 (ms) | M3 B1 (dB) |
|---|---|---|---|---|
| line | 0.0844 | 0.1163 | 2.22 | −9.44 |
| circle | 0.0838 | 0.0844 | 2.25 | −9.03 |
| demo | 0.0844 | 0.5047 | 2.22 | −9.66 |
| hover | 0.0926 | 0.0710 | n/a | −8.75 |

B0 always has M3 = 0 dB.

## M2 when there is no rotation (interface 0.2.4)

On `hover` the true gyro is zero. Every shift τ then fits equally well, so M2 is undefined (before 0.2.4 it gave an arbitrary 5.61 ms for B1, and no method could be ranked). Rule: compute M2 only when the true motion is large enough, that is RMS of LP80(true), after the cut and mean removal, ≥ 0.5 °/s (gyro) or ≥ 0.02 m/s² (accel). Otherwise M2 = n/a, and on that dataset the gate checks M3 only. Datasets without rotation have exactly zero motion. The smallest real motion (`line`) is 6.3 °/s, far above the threshold. With this rule B1 passes the gate on all four COMMON datasets and is ranked (mean M1 0.194 °/s); B0 does not. Implemented in our scorer; the CSV writes `n/a`.

## Run it

Our scorer is in this repository:

```text
python -m src.evaluator.score --submission submissions/<team> --data data/baseline --out <your file>.csv
```

It checks the output format, computes M0–M3 for every dataset, recomputes B1 as the M3 reference, and applies the gate.

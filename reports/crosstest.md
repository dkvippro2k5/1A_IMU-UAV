# Cross-test results

Our methods run unchanged on datasets made by other teams, scored with our evaluator (`src/evaluator`), gyro gate as in `docs/interface.md` §5: M2 ≤ 3 ms (n/a when the true motion has no rotation) and M3 no worse than B1 on the same dataset.

Reproduce: `python -m src.crosstest --data <folder> --methods b1 rpm_notch --out <file.csv>`. The other teams' data is not in this repository.

## Dataset `advanced` (re-uploaded version, received 2026-12-21)

- Provided by: another team of the course (name not recorded).
- 19 input/truth pairs, fs = 2000 Hz, all with `motor_speed`; 10–257 s long.
- Run on commit `447b3bf`, 2026-12-21. The algorithm is the one frozen at tag `v1.0-final` (18/12): since then `src/algorithm/rpm_notch.py` changed only in its docstring; `src/crosstest.py` and `score.py` only gained checks for name clashes and mixed submissions, which do not change any score.

### Summary

- RPM-Notch passes the gate on **19/19** datasets; B1 passes on 19/19 (it defines the M3 limit).
- RPM-Notch has a lower gyro M1 than B1 on **14/19** datasets. Mean M1: 0.359 °/s vs 0.547 °/s for B1.
- Delay: RPM-Notch 0.51–1.02 ms, B1 about 2.2 ms.
- Remaining vibration (M3): RPM-Notch −14 to −36 dB, B1 about −9 dB.
- B1 has the lower M1 on 5 datasets, by 1–4 %. Four of them have the least rotation of the set (RMS of the true gyro under 80 Hz below 3 °/s): there B1's delay costs almost nothing in M1, and RPM-Notch's advantage shows only in M3. The fifth, `adv_medium_spiral_climb` (15 °/s), is lost by 1 %. On every dataset with 20 °/s or more, RPM-Notch has 5–61 % lower M1.

### Per dataset (gyro)

M1 in °/s (lower is better), M2 in ms, M3 in dB (more negative is cleaner). ΔM1 = RPM-Notch relative to B1.

| Dataset | B1 M1 | B1 M2 | B1 M3 | RPM-Notch M1 | RPM-Notch M2 | RPM-Notch M3 | ΔM1 | Gate (B1 / RPM-Notch) |
|---|---|---|---|---|---|---|---|---|
| `adv_easy_ascending` | 0.122 | 2.04 | -9.1 | 0.124 | 0.51 | -31.0 | +2 % | PASS / PASS |
| `adv_easy_circle` | 0.141 | 2.22 | -9.5 | 0.131 | 0.67 | -31.0 | -7 % | PASS / PASS |
| `adv_easy_hover` | 0.121 | n/a | -9.1 | 0.124 | n/a | -31.2 | +2 % | PASS / PASS |
| `adv_easy_straight` | 0.123 | 2.10 | -9.1 | 0.124 | 0.56 | -30.7 | +1 % | PASS / PASS |
| `adv_easy_zigzag` | 0.499 | 2.22 | -9.3 | 0.194 | 0.66 | -28.9 | -61 % | PASS / PASS |
| `adv_hard_aggressive_mix` | 1.466 | 2.24 | -9.8 | 0.944 | 0.91 | -16.2 | -36 % | PASS / PASS |
| `adv_hard_endurance_90s` | 0.256 | 2.23 | -9.2 | 0.144 | 0.67 | -30.5 | -44 % | PASS / PASS |
| `adv_hard_long_180s` | 0.604 | 2.23 | -9.0 | 0.437 | 0.68 | -21.3 | -28 % | PASS / PASS |
| `adv_hard_max_300s` | 0.783 | 2.23 | -8.9 | 0.743 | 0.68 | -17.1 | -5 % | PASS / PASS |
| `adv_hard_transition_stress` | 2.674 | 2.23 | -10.0 | 1.485 | 1.02 | -14.2 | -44 % | PASS / PASS |
| `adv_medium_circle_tilt` | 0.590 | 2.23 | -9.3 | 0.371 | 0.71 | -23.0 | -37 % | PASS / PASS |
| `adv_medium_coupled_motion` | 0.605 | 2.23 | -9.0 | 0.360 | 0.68 | -21.8 | -40 % | PASS / PASS |
| `adv_medium_spiral_climb` | 0.317 | 2.21 | -8.9 | 0.319 | 0.68 | -23.6 | +1 % | PASS / PASS |
| `adv_medium_straight_roll` | 0.983 | 2.23 | -9.1 | 0.433 | 0.68 | -21.3 | -56 % | PASS / PASS |
| `adv_medium_waypoints` | 0.314 | n/a | -8.8 | 0.327 | n/a | -22.7 | +4 % | PASS / PASS |
| `adv_medium_zigzag_long` | 0.584 | 2.23 | -9.3 | 0.358 | 0.66 | -22.2 | -39 % | PASS / PASS |
| `adv_none_hover` | 0.068 | n/a | -8.8 | 0.067 | n/a | -33.4 | -1 % | PASS / PASS |
| `adv_none_straight` | 0.076 | 2.35 | -8.8 | 0.069 | 0.80 | -35.7 | -9 % | PASS / PASS |
| `motor_mismatch` | 0.071 | 2.15 | -9.1 | 0.068 | 0.61 | -34.1 | -4 % | PASS / PASS |

M2 is n/a on `adv_easy_hover`, `adv_none_hover` and `adv_medium_waypoints`: the true gyro signal has no rotation there, so there is no delay to measure.

## Dataset `DSP_261_Ringdown_v2` (team DSP_261, profile `ringdown`, seed 261)

- 4 input/truth pairs built on the four COMMON flights: `tune/hover`, `tune/line`, `test/circle`, `test/demo`; fs = 2000 Hz, with `motor_speed`. Only the `.npz` files were read; the provider's code was not run.
- What it adds to COMMON (provider's README): load-dependent frame vibration 110–130 Hz (6 % of the motor-vibration RMS) and damped ring-downs at **68–86 Hz** (time constant 70–140 ms, a burst every 1.5 s; 1.8 % of the RMS). Part of the ring-down lies inside the M1 band (0–80 Hz) and is not tied to the motor speed.
- Run with `--methods b1 rpm_notch rpm_notch_degraded` on commit `447b3bf` (algorithm frozen at `v1.0-final`), 2026-12-22.

### Summary

- Gate: **12/12** (B1, RPM-Notch and RPM-Notch with degraded RPM, 4/4 each).
- Mean gyro M1 over the 4 flights: RPM-Notch **0.161** °/s, B1 0.239 (−33 %); degraded RPM 0.168.
- RPM-Notch is better on `line` (−11 %) and `demo` (−60 %), worse on `hover` (+8 %) and `circle` (+3 %). On the provider's test pair (circle, demo): 0.178 vs 0.331.
- Delay 0.66–0.68 ms (B1 2.2 ms); vibration −22 to −25 dB (B1 −9 dB).
- Likely cause of the two losses (not verified separately): the 68–86 Hz ring-down is not at a motor harmonic, so the notches leave it, while B1 already attenuates it a little near its 100 Hz cut-off; with little rotation (hover, steady circle) B1's delay costs almost nothing, so that small attenuation decides M1. This is the limit stated in `docs/algorithm.md` §7: vibration inside the motion band that is not a motor line cannot be separated from motion.

### Per dataset (gyro)

| Dataset | B1 M1 | B1 M2 | B1 M3 | RPM-Notch M1 | M2 | M3 | ΔM1 | degraded M1 | Gate |
|---|---|---|---|---|---|---|---|---|---|
| `tune/hover` | 0.138 | n/a | -8.7 | 0.149 | n/a | -24.8 | +8 % | 0.159 | PASS (all 3) |
| `tune/line` | 0.154 | 2.22 | -9.4 | 0.137 | 0.67 | -24.4 | -11 % | 0.145 | PASS (all 3) |
| `test/circle` | 0.146 | 2.24 | -9.0 | 0.150 | 0.68 | -24.6 | +3 % | 0.158 | PASS (all 3) |
| `test/demo` | 0.516 | 2.23 | -9.6 | 0.207 | 0.66 | -21.8 | -60 % | 0.211 | PASS (all 3) |

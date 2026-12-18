# RPM-Notch against comparison baselines (gyro)

Generated with `src/algorithm/tune_rpm_notch.py`. Protocol: the baselines are chosen on the 20 team **tune** datasets
only (`--table grid`), frozen in the script (`BUTTER_CHOSEN`, `ALPHA_CHOSEN`, `FIXED_ALPHA_CHOSEN`), then run **once** on
COMMON and on the **eval** parts of the team data, the levels and the challenge data (`--table baselines`).

Baselines:
- **Butterworth tuned**: order 1-4 x cut-off 60-200 Hz; the lowest mean M1 among those passing the gate on all 20.
  Result: order 2, 100 Hz, which is B1 itself. Order 1 never reaches the vibration of B1; orders 3-4 cost more delay.
- **Constant alpha** (RPM notches, no running decision): smallest constant passing on all 20, alpha = 0.5.
- **Fixed notches**: notch centres frozen at the mean motor speed of the first 1 s (hover), no RPM tracking.
  With a constant alpha it needs 0.9 to pass on all 20; also shown with the running decision.
- The dynamic notch (FFT peak tracking, no RPM) was tried separately: docs/algorithm.md section 7.

Columns: gate = M3 <= M3 of B1 and M2 <= 3 ms where defined; M1 / M1 of B1 is the mean of per-dataset ratios.

## Evaluation (run once)

4 datasets of data/baseline (group all).

| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |
|---|---|---|---|---|---|---|
| B1 = Butterworth tuned on tune data (2, 100 Hz) | 4/4 | 0.194 | 1.000 | 2.23 | 2.25 | +0.0 |
| RPM-Notch (chosen) | 4/4 | 0.094 | 0.686 | 0.68 | 0.70 | -14.9 |
| RPM-Notch, degraded RPM | 4/4 | 0.108 | 0.829 | 0.67 | 0.68 | -14.5 |
| notches only (alpha = 0) | 4/4 | 0.094 | 0.686 | 0.68 | 0.70 | -14.9 |
| notches + B1 always (alpha = 1) | 4/4 | 0.238 | 1.129 | 2.92 | 2.93 | -24.4 |
| RPM notches, constant alpha = 0.5 | 4/4 | 0.161 | 0.860 | 1.81 | 1.82 | -22.1 |
| fixed notches (hover speed), constant alpha = 0.9 | 4/4 | 0.223 | 1.072 | 2.70 | 2.72 | -10.6 |
| fixed notches (hover speed), running alpha | 4/4 | 0.147 | 0.790 | 0.98 | 1.56 | -3.1 |

20 datasets of data/advanced (group eval).

| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |
|---|---|---|---|---|---|---|
| B1 = Butterworth tuned on tune data (2, 100 Hz) | 20/20 | 2.536 | 1.000 | 2.46 | 2.53 | +0.0 |
| RPM-Notch (chosen) | 20/20 | 2.089 | 0.805 | 1.36 | 1.63 | -0.9 |
| RPM-Notch, degraded RPM | 20/20 | 2.209 | 0.835 | 1.39 | 1.72 | -0.9 |
| notches only (alpha = 0) | 0/20 | 2.116 | 0.801 | 0.81 | 0.87 | +6.0 |
| notches + B1 always (alpha = 1) | 4/20 | 2.636 | 1.093 | 3.03 | 3.10 | -3.0 |
| RPM notches, constant alpha = 0.5 | 20/20 | 2.150 | 0.855 | 1.92 | 1.98 | -0.8 |
| fixed notches (hover speed), constant alpha = 0.9 | 20/20 | 2.599 | 1.041 | 2.81 | 2.84 | -2.3 |
| fixed notches (hover speed), running alpha | 20/20 | 2.433 | 0.948 | 2.35 | 2.58 | -0.6 |

12 datasets of data/levels (group eval).

| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |
|---|---|---|---|---|---|---|
| B1 = Butterworth tuned on tune data (2, 100 Hz) | 12/12 | 1.461 | 1.000 | 2.52 | 2.53 | +0.0 |
| RPM-Notch (chosen) | 12/12 | 0.747 | 0.492 | 1.06 | 1.63 | -0.9 |
| RPM-Notch, degraded RPM | 12/12 | 0.790 | 0.516 | 1.09 | 1.71 | -0.9 |
| notches only (alpha = 0) | 8/12 | 0.682 | 0.459 | 0.84 | 0.89 | +5.9 |
| notches + B1 always (alpha = 1) | 0/12 | 1.730 | 1.185 | 3.04 | 3.10 | -3.0 |
| RPM notches, constant alpha = 0.5 | 12/12 | 1.152 | 0.788 | 1.95 | 1.99 | -0.8 |
| fixed notches (hover speed), constant alpha = 0.9 | 12/12 | 1.609 | 1.101 | 2.86 | 2.87 | -3.1 |
| fixed notches (hover speed), running alpha | 12/12 | 1.420 | 0.947 | 2.37 | 2.60 | -0.7 |

32 datasets of data/challenge (group eval).

| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |
|---|---|---|---|---|---|---|
| B1 = Butterworth tuned on tune data (2, 100 Hz) | 32/32 | 2.213 | 1.000 | 2.52 | 2.54 | +0.0 |
| RPM-Notch (chosen) | 32/32 | 1.854 | 0.802 | 1.49 | 2.39 | -0.8 |
| RPM-Notch, degraded RPM | 32/32 | 1.887 | 0.819 | 1.52 | 2.39 | -0.8 |
| notches only (alpha = 0) | 8/32 | 1.713 | 0.738 | 0.82 | 0.86 | +10.3 |
| notches + B1 always (alpha = 1) | 1/32 | 2.447 | 1.126 | 3.05 | 3.10 | -2.4 |
| RPM notches, constant alpha = 0.5 | 27/32 | 1.918 | 0.837 | 1.93 | 1.98 | +4.2 |
| fixed notches (hover speed), constant alpha = 0.9 | 32/32 | 2.320 | 1.056 | 2.83 | 2.85 | -2.6 |
| fixed notches (hover speed), running alpha | 32/32 | 2.133 | 0.946 | 2.37 | 2.67 | -0.4 |

## Choice on tune data (grid)

20 datasets of data/advanced (group tune).

| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |
|---|---|---|---|---|---|---|
| Butterworth 1, 60 Hz | 0/20 | 2.633 | 0.903 | 2.88 | 2.95 | +3.2 |
| Butterworth 1, 70 Hz | 0/20 | 2.618 | 0.887 | 2.49 | 2.56 | +4.4 |
| Butterworth 1, 80 Hz | 0/20 | 2.619 | 0.879 | 2.21 | 2.28 | +5.5 |
| Butterworth 1, 90 Hz | 0/20 | 2.627 | 0.876 | 1.99 | 2.05 | +6.4 |
| Butterworth 1, 100 Hz | 0/20 | 2.637 | 0.875 | 1.81 | 1.89 | +7.2 |
| Butterworth 1, 110 Hz | 0/20 | 2.648 | 0.875 | 1.66 | 1.73 | +8.0 |
| Butterworth 1, 120 Hz | 0/20 | 2.658 | 0.876 | 1.54 | 1.61 | +8.6 |
| Butterworth 1, 140 Hz | 0/20 | 2.674 | 0.877 | 1.35 | 1.42 | +9.7 |
| Butterworth 1, 160 Hz | 0/20 | 2.687 | 0.879 | 1.20 | 1.27 | +10.6 |
| Butterworth 1, 200 Hz | 0/20 | 2.704 | 0.881 | 0.99 | 1.07 | +12.1 |
| Butterworth 2, 60 Hz | 5/20 | 2.988 | 1.049 | 3.97 | 4.04 | -8.2 |
| Butterworth 2, 70 Hz | 5/20 | 2.959 | 1.027 | 3.43 | 3.50 | -5.6 |
| Butterworth 2, 80 Hz | 8/20 | 2.952 | 1.015 | 3.03 | 3.10 | -3.4 |
| Butterworth 2, 90 Hz | 20/20 | 2.948 | 1.007 | 2.71 | 2.79 | -1.6 |
| Butterworth 2, 100 Hz | 20/20 | 2.942 | 1.000 | 2.46 | 2.53 | +0.0 |
| Butterworth 2, 110 Hz | 0/20 | 2.933 | 0.993 | 2.25 | 2.33 | +1.6 |
| Butterworth 2, 120 Hz | 0/20 | 2.923 | 0.985 | 2.08 | 2.15 | +3.1 |
| Butterworth 2, 140 Hz | 0/20 | 2.900 | 0.971 | 1.80 | 1.89 | +5.6 |
| Butterworth 2, 160 Hz | 0/20 | 2.878 | 0.959 | 1.59 | 1.68 | +7.8 |
| Butterworth 2, 200 Hz | 0/20 | 2.840 | 0.939 | 1.30 | 1.40 | +11.0 |
| Butterworth 3, 60 Hz | 5/20 | 3.521 | 1.274 | 5.52 | 5.59 | -15.1 |
| Butterworth 3, 70 Hz | 5/20 | 3.420 | 1.224 | 4.76 | 4.84 | -11.1 |
| Butterworth 3, 80 Hz | 5/20 | 3.359 | 1.191 | 4.18 | 4.26 | -7.7 |
| Butterworth 3, 90 Hz | 5/20 | 3.307 | 1.164 | 3.74 | 3.82 | -4.9 |
| Butterworth 3, 100 Hz | 5/20 | 3.257 | 1.139 | 3.38 | 3.46 | -2.5 |
| Butterworth 3, 110 Hz | 8/20 | 3.209 | 1.115 | 3.08 | 3.16 | -0.5 |
| Butterworth 3, 120 Hz | 13/20 | 3.164 | 1.094 | 2.84 | 2.93 | +1.2 |
| Butterworth 3, 140 Hz | 0/20 | 3.087 | 1.057 | 2.45 | 2.54 | +3.6 |
| Butterworth 3, 160 Hz | 0/20 | 3.025 | 1.027 | 2.16 | 2.25 | +5.6 |
| Butterworth 3, 200 Hz | 0/20 | 2.939 | 0.986 | 1.74 | 1.85 | +10.4 |
| Butterworth 4, 60 Hz | 5/20 | 4.117 | 1.523 | 7.14 | 7.21 | -21.3 |
| Butterworth 4, 70 Hz | 5/20 | 3.923 | 1.438 | 6.14 | 6.22 | -15.8 |
| Butterworth 4, 80 Hz | 5/20 | 3.791 | 1.378 | 5.39 | 5.47 | -11.2 |
| Butterworth 4, 90 Hz | 5/20 | 3.679 | 1.327 | 4.81 | 4.90 | -7.3 |
| Butterworth 4, 100 Hz | 5/20 | 3.578 | 1.281 | 4.34 | 4.43 | -4.1 |
| Butterworth 4, 110 Hz | 5/20 | 3.486 | 1.239 | 3.96 | 4.04 | -1.6 |
| Butterworth 4, 120 Hz | 5/20 | 3.406 | 1.203 | 3.64 | 3.72 | +0.3 |
| Butterworth 4, 140 Hz | 0/20 | 3.276 | 1.144 | 3.13 | 3.22 | +3.4 |
| Butterworth 4, 160 Hz | 0/20 | 3.178 | 1.099 | 2.75 | 2.85 | +5.3 |
| Butterworth 4, 200 Hz | 0/20 | 3.046 | 1.037 | 2.21 | 2.32 | +9.8 |
| RPM notches, constant alpha = 0.0 | 1/20 | 2.510 | 0.845 | 0.79 | 0.87 | +6.2 |
| RPM notches, constant alpha = 0.1 | 9/20 | 2.458 | 0.828 | 1.01 | 1.08 | +5.1 |
| RPM notches, constant alpha = 0.2 | 11/20 | 2.426 | 0.818 | 1.23 | 1.30 | +3.9 |
| RPM notches, constant alpha = 0.3 | 12/20 | 2.414 | 0.817 | 1.45 | 1.52 | +2.6 |
| RPM notches, constant alpha = 0.4 | 16/20 | 2.421 | 0.824 | 1.67 | 1.74 | +1.1 |
| RPM notches, constant alpha = 0.5 | 20/20 | 2.449 | 0.838 | 1.90 | 1.96 | -0.6 |
| RPM notches, constant alpha = 0.6 | 20/20 | 2.496 | 0.860 | 2.12 | 2.17 | -2.4 |
| RPM notches, constant alpha = 0.7 | 20/20 | 2.563 | 0.890 | 2.34 | 2.39 | -4.2 |
| RPM notches, constant alpha = 0.8 | 20/20 | 2.647 | 0.927 | 2.56 | 2.61 | -5.1 |
| RPM notches, constant alpha = 0.9 | 20/20 | 2.747 | 0.970 | 2.79 | 2.83 | -4.5 |
| RPM notches, constant alpha = 1.0 | 11/20 | 2.861 | 1.019 | 3.01 | 3.05 | -2.8 |
| fixed notches (hover speed), constant alpha = 0.0 | 0/20 | 2.758 | 0.898 | 0.81 | 0.83 | +16.3 |
| fixed notches (hover speed), constant alpha = 0.1 | 0/20 | 2.694 | 0.877 | 1.03 | 1.05 | +15.3 |
| fixed notches (hover speed), constant alpha = 0.2 | 0/20 | 2.650 | 0.865 | 1.26 | 1.27 | +14.2 |
| fixed notches (hover speed), constant alpha = 0.3 | 0/20 | 2.629 | 0.861 | 1.48 | 1.49 | +12.9 |
| fixed notches (hover speed), constant alpha = 0.4 | 0/20 | 2.630 | 0.866 | 1.70 | 1.72 | +11.3 |
| fixed notches (hover speed), constant alpha = 0.5 | 0/20 | 2.654 | 0.880 | 1.92 | 1.95 | +9.5 |
| fixed notches (hover speed), constant alpha = 0.6 | 0/20 | 2.700 | 0.902 | 2.14 | 2.16 | +7.2 |
| fixed notches (hover speed), constant alpha = 0.7 | 7/20 | 2.767 | 0.932 | 2.37 | 2.40 | +4.4 |
| fixed notches (hover speed), constant alpha = 0.8 | 12/20 | 2.855 | 0.970 | 2.59 | 2.61 | +0.6 |
| fixed notches (hover speed), constant alpha = 0.9 | 20/20 | 2.961 | 1.014 | 2.81 | 2.85 | -2.3 |
| fixed notches (hover speed), constant alpha = 1.0 | 8/20 | 3.084 | 1.065 | 3.03 | 3.06 | -0.7 |

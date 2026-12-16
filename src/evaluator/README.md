# IMU result scoring

The evaluator compares each filter output with the matching ground-truth file. The filter must read only the `_input.npz`; the evaluator uses `_truth.npz` after filtering to score the result.

```bash
python -m src.algorithm.run --method b1 --data data/baseline data/advanced --out submissions/B1
python -m src.evaluator.score --submission submissions/B1 --data data/baseline   # or data/advanced, or data
```

Output files are looked up as in interface §3, the same rule the algorithm runner uses: `<submission>/<name>.npz` for a shared baseline dataset (its meta has no `case`) and `<submission>/<case>/<maneuver>.npz` for team data. For example, `data/baseline/line_input.npz` maps to `submissions/B1/line.npz` and `data/advanced/medium/t1_circle_input.npz` to `submissions/B1/medium/t1_circle.npz`, whichever `--data` folder is given. The default CSV is `artifacts/results/scores.csv`; use `--out path/to/results.csv` to choose another location.

Each submission NPZ must contain `gyro_filt`, `acc_filt`, and JSON `meta` with `team`, `method_name`, `uses_rpm`, and `interface_version`, which must equal `interface_version` in `configs/project.yaml` (currently 0.2.4; 0.2.3 is also accepted because the file format is unchanged). Input and truth files must contain matching `t` vectors and valid `meta` JSON. Invalid or missing dataset files are reported as “NOT SCORED” and recorded in the CSV with an error.

## Metrics

- **M0:** signed mean error per axis, after dropping 0.5 s at each end. The CSV has `M0_x`, `M0_y`, and `M0_z`; `M0` is their mean.
- **M1:** subtract truth, apply LP80 (4th-order Butterworth, 80 Hz, zero-phase `sosfiltfilt`) to the whole error, drop 0.5 s at each end, remove each axis's residual mean, then pool RMS across axes. Gyro is reported in °/s; accelerometer in m/s².
- **M2:** delay from 0 to 20 ms that minimizes pooled three-axis RMS between LP80(filtered)(t) and LP80(truth)(t − τ), with parabolic refinement, after dropping 0.5 s at each end. LP80 is zero-phase, so it adds no delay of its own. Positive means the filter output lags truth.
- **M3:** Welch power in 100 Hz to `min(1000 Hz, 0.9 × fs/2)`, pooled across three axes and reported as `10 log10(filtered power / measured-input power)`. Thus B0 is 0 dB and more negative means less power remains in the band.

The evaluator recreates the fixed B1 Butterworth reference from each measured input. A method passes the baseline ranking gate only when its **gyro** M2 is at most 3 ms and its **gyro** M3 is no greater than B1's on every baseline dataset. The `BASELINE_AVERAGE` CSV row reports mean gyro M1 and this all-dataset gate. Compare that mean across methods to rank them. Accelerometer metrics are reported but do not affect ranking.

## Sanity checks

```bash
python -m pytest tests/test_evaluator_metrics.py tests/test_evaluator_score.py
```

The tests check B0 M2/M3, zero M1 for a perfect output, recovery of a known pure delay and of the B1 delay, LP80 against a direct scipy reference, edge trimming, the expected M0/M1 behavior for a constant offset, and that the scorer reads what the algorithm runner writes.

For a COMMON baseline run, the plan's reference checks are: B0 M3 = 0 dB and M2 = 0 ms; gyro B1 M2 ≈ 2.23 ms and M3 ≈ −9 dB. The expected gyro M1 values are 0.084 / 0.116 °/s for B0 / B1 on `line`, and 0.084 / 0.505 °/s on `demo`. These are reference targets; regenerate the CSV from the current data before presenting results. Measured with this evaluator on the current COMMON data: B0 / B1 gyro M1 0.0843 / 0.1162 °/s (`line`) and 0.0844 / 0.5046 °/s (`demo`); B1 M2 2.22–2.25 ms and M3 −9.0 to −9.7 dB on `line`, `demo`, `circle`.

**Datasets without rotation (interface 0.2.4).** On COMMON `hover` (gyro and accel), and on team `t3_vertical_osc` (gyro) in every case and level, the true motion is exactly zero, so a delay cannot be measured (before 0.2.4 M2 returned an arbitrary lag: COMMON `hover` B0 5.0 ms, B1 5.6 ms). M2 is now `n/a` when the RMS of LP80(true), after the 0.5 s cut and mean removal, pooled over 3 axes, is below 0.5 °/s (gyro) or 0.02 m/s² (accel) (`M2_MIN_MOTION` in `metrics.py`); the gate then checks M3 only on that dataset. On every dataset with rotation, B1 M2 is 2.13–2.53 ms. B1 is ranked, B0 is not.

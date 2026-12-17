# Algorithm

| File | Content |
|---|---|
| `baseline.py` | B0 (no filter) and B1 (2nd-order Butterworth low-pass), exactly as defined in [docs/interface.md §5](../../docs/interface.md) |
| `run.py` | runs one method on every dataset of a folder, reads only `_input.npz` (§2.1), writes the outputs of §3 |

The team algorithm will be added here later.

## Baselines

| Code | Definition |
|---|---|
| B0 | `filt = meas` |
| B1 | `scipy.signal.butter(2, fc, fs=fs, output="sos")` + `sosfilt`, state initialised with `sosfilt_zi(sos) * x[0]`, each axis independently; gyro fc = 100 Hz, accel fc = 50 Hz |

`fs` is read from `meta["fs"]` of each file (team case `medium_alias` is sampled at 1 kHz).
Both are causal and use no information from the data (no PSD, no RPM): `uses_rpm = false`.

## Command

Run from the repository root.

```text
python -m src.algorithm.run --method b1 --data data/baseline data/advanced --out submissions/B1
python -m src.algorithm.run --method b0 --data data/baseline data/advanced --out submissions/B0
python -m src.algorithm.run --method b1 --data data/baseline/demo --out submissions/B1     # one dataset
```

- `--data`: one or more folders (searched recursively for `*_input.npz`), input files or dataset prefixes.
- `--out`: the submission folder. Use one folder per method (`submissions/B0`, `submissions/B1`), since every
  method writes the same file names.
- `--team`: team code written in `meta`; default `group_id` in [configs/project.yaml](../../configs/project.yaml).

Output (interface §3), `submissions/` is git-ignored:

```text
submissions/B1/demo.npz                      # shared baseline: <name>.npz
submissions/B1/medium/e1_lemniscate.npz      # team data: <case>/<maneuver>.npz, case from meta["case"]
```

Each file holds `gyro_filt` (N, 3) rad/s, `acc_filt` (N, 3) m/s², same length as the input, and `meta`
(JSON): `team`, `method_name` (`B0`/`B1`), `uses_rpm`, `interface_version` (from `configs/project.yaml`).

Example:

```text
$ python -m src.algorithm.run --method b1 --data data/baseline --out submissions/B1
  B1  data/baseline/circle_input.npz  ->  submissions/B1/circle.npz   (fs 2000 Hz, 43001 samples, 0.02 s)
  B1  data/baseline/demo_input.npz  ->  submissions/B1/demo.npz   (fs 2000 Hz, 88480 samples, 0.03 s)
  B1  data/baseline/hover_input.npz  ->  submissions/B1/hover.npz   (fs 2000 Hz, 40001 samples, 0.01 s)
  B1  data/baseline/line_input.npz  ->  submissions/B1/line.npz   (fs 2000 Hz, 30001 samples, 0.01 s)
[run] B1: 4 dataset(s) written to submissions/B1/
```

Gyro M1 of these outputs, computed with the interface §5 steps, matches the plan's sanity values:
B0 / B1 = 0.084 / 0.116 °/s on `line`, 0.084 / 0.505 °/s on `demo`; gyro B1 M3 ≈ −9 dB.

## Adding a method

Write `run_<name>(inp) -> {"gyro_filt": ..., "acc_filt": ...}`, where `inp` holds the keys of the input file
(`t`, `gyro_meas`, `acc_meas`, optional `motor_speed`, decoded `meta`), and register it in `METHODS` in
`baseline.py` (or import it there) with its `method_name` and `uses_rpm`. The runner checks shape and NaN/inf
before writing. Methods that do not use RPM can run when `motor_speed` is absent.

## Tests

```text
python -m pytest tests/test_algorithm.py
```

Causality (changing samples after k leaves the output before k unchanged), B1 equal to a direct `scipy`
reference at 2 kHz and 1 kHz, B1 delay 2.23 ms (gyro) / 4.5 ms (accel), gain −3 dB at fc and −8/−20/−29 dB
at 150/300/450 Hz, output files, keys, shapes and meta, and the runner never opening a truth file.

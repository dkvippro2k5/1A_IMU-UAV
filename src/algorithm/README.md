# Algorithm

| File | Content |
|---|---|
| `baseline.py` | B0 (no filter) and B1 (2nd-order Butterworth low-pass), exactly as defined in [docs/interface.md §5](../../docs/interface.md) |
| `rpm_notch.py` | team algorithm RPM-Notch: notches at the motor harmonics + causal running low-pass decision; see [docs/algorithm.md](../../docs/algorithm.md) |
| `methods.py` | the list of methods the runner knows (`b0`, `b1`, `rpm_notch`, `rpm_notch_degraded`) |
| `run.py` | runs one method on every dataset of a folder, reads only `_input.npz` (§2.1), writes the outputs of §3 |
| `tune_rpm_notch.py` | parameter table of RPM-Notch on the `tune` group only (reads truth files: tuning, never in the method) |

## RPM-Notch

```text
python -m src.algorithm.run --method rpm_notch          --data data/baseline data/advanced --out submissions/RPM-Notch
python -m src.algorithm.run --method rpm_notch_degraded --data data/baseline data/advanced --out submissions/RPM-Notch-degraded
python -m src.algorithm.tune_rpm_notch --jobs 8         # tuning table, about 2 min
```

`uses_rpm = true`. `rpm_notch_degraded` is the same method fed with the degraded RPM of interface rule 5
(2 ms delay, 1 % noise, seed 0), reported next to the main run. Gyro on COMMON: mean M1 0.0943 °/s, ranked
(B1 0.1941); gate passed on all 68 datasets. Details, equations and results: [docs/algorithm.md](../../docs/algorithm.md).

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
(`t`, `gyro_meas`, `acc_meas`, `motor_speed` if the file has it, decoded `meta`), and register it in `METHODS` in `methods.py`
with its `method_name` and `uses_rpm`. The runner checks shape and NaN/inf before writing. Methods that do not use RPM can run when
`motor_speed` is absent.

## Tests

```text
python -m pytest tests/test_algorithm.py tests/test_rpm_notch.py
```

Causality (changing samples after k leaves the output before k unchanged), B1 equal to a direct `scipy`
reference at 2 kHz and 1 kHz, B1 delay 2.23 ms (gyro) / 4.5 ms (accel), gain −3 dB at fc and −8/−20/−29 dB
at 150/300/450 Hz, output files, keys, shapes and meta, and the runner never opening a truth file.
The causality test covers every method in `methods.py` and also changes `motor_speed` after k.
`test_rpm_notch.py`: line removal, RPM tracking, frequency folding at 1 kHz, notches off only in blocks with a
stopped or missing motor (C2) without transient, the running decision (α = 0 with lines only, α rises when
broadband vibration starts, never more vibration than B1, also without RPM), degraded RPM of rule 5, runner meta.

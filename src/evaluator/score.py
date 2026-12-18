"""Validate filtering submissions, calculate M0-M3, and write a results CSV.

Examples:
    python -m src.evaluator.score --submission submissions/B1 --data data/baseline
    python -m src.evaluator.score --submission submissions/B1 --data data/advanced
    python -m src.evaluator.score --submission submissions/B1 --data data      # everything

Output files are looked up as in interface §3 (the same rule as src/algorithm/run.py):
<submission>/<name>.npz for the shared baseline, <submission>/<case>/<maneuver>.npz for team data,
with `case` read from the input meta. A dataset without `case` in its meta is a shared baseline dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from .metrics import butterworth_b1, compute_all_metrics

REQUIRED_META = {"team", "method_name", "uses_rpm", "interface_version"}
PROJECT_FILE = Path(__file__).resolve().parents[2] / "configs" / "project.yaml"
# single source of truth, shared with the algorithm runner
SUPPORTED_INTERFACE_VERSION = str(yaml.safe_load(PROJECT_FILE.read_text())["project"]["interface_version"])
# Older versions whose output file format is identical (0.2.4 changed only the scoring of M2).
ACCEPTED_INTERFACE_VERSIONS = {SUPPORTED_INTERFACE_VERSION, "0.2.3"}
CSV_FIELDS = ["dataset", "team", "method", "sensor", "M0", "M0_x", "M0_y", "M0_z", "M1", "M2_ms",
              "M3_db", "eligible", "error"]


def _json_meta(raw, label: str) -> dict:
    try:
        value = json.loads(str(raw))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}: meta is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label}: meta must contain a JSON object")
    return value


def _load_npz(path: Path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except Exception as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc


def _validate_signal(arrays: dict, key: str, n: int, label: str) -> np.ndarray:
    if key not in arrays:
        raise ValueError(f"{label}: missing required array '{key}'")
    x = np.asarray(arrays[key], dtype=np.float64)
    if x.shape != (n, 3):
        raise ValueError(f"{label}: '{key}' must have shape ({n}, 3), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{label}: '{key}' contains NaN or infinite values")
    return x


def _input_case(input_path: Path):
    """`case` from the input meta, or None for a shared baseline dataset (COMMON has no case)."""
    try:
        with np.load(input_path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
    except Exception:
        return None                 # unreadable input: _score_one reports the real error
    return meta.get("case") if isinstance(meta, dict) else None


def _submission_path(submission_root: Path, input_path: Path, case) -> Path:
    """Interface §3: <name>.npz (shared baseline) or <case>/<maneuver>.npz (team data)."""
    name = input_path.name[:-len("_input.npz")] + ".npz"
    return submission_root / case / name if case else submission_root / name


def _dataset_label(input_path: Path, data_root: Path) -> str:
    rel = input_path.relative_to(data_root)
    return rel.as_posix()[:-len("_input.npz")]


def _score_one(input_path: Path, truth_path: Path, output_path: Path,
               data_root: Path) -> list[dict]:
    label = _dataset_label(input_path, data_root)
    inp = _load_npz(input_path)
    truth = _load_npz(truth_path)
    out = _load_npz(output_path)
    for filename, arrays in ((input_path.name, inp), (truth_path.name, truth),
                             (output_path.name, out)):
        if "meta" not in arrays:
            raise ValueError(f"{filename}: missing meta")
    input_meta = _json_meta(inp["meta"], input_path.name)
    truth_meta = _json_meta(truth["meta"], truth_path.name)
    output_meta = _json_meta(out["meta"], output_path.name)
    missing_meta = REQUIRED_META - output_meta.keys()
    if missing_meta:
        raise ValueError(f"{output_path.name}: meta missing {sorted(missing_meta)}")
    if not isinstance(output_meta["team"], str) or not output_meta["team"]:
        raise ValueError(f"{output_path.name}: meta.team must be a non-empty string")
    if not isinstance(output_meta["method_name"], str) or not output_meta["method_name"]:
        raise ValueError(f"{output_path.name}: meta.method_name must be a non-empty string")
    if not isinstance(output_meta["uses_rpm"], bool):
        raise ValueError(f"{output_path.name}: meta.uses_rpm must be boolean")
    if not isinstance(output_meta["interface_version"], str):
        raise ValueError(f"{output_path.name}: meta.interface_version must be a string")
    if output_meta["interface_version"] not in ACCEPTED_INTERFACE_VERSIONS:
        raise ValueError(f"{output_path.name}: unsupported interface_version "
                         f"{output_meta['interface_version']!r}; expected {SUPPORTED_INTERFACE_VERSION}")

    if "t" not in inp or "t" not in truth:
        raise ValueError(f"{label}: input and truth must both contain 't'")
    if "fs" not in input_meta or "fs" not in truth_meta:
        raise ValueError(f"{label}: input and truth meta must both contain fs")
    t = np.asarray(inp["t"], dtype=np.float64)
    tt = np.asarray(truth["t"], dtype=np.float64)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all():
        raise ValueError(f"{input_path.name}: invalid time vector")
    if tt.shape != t.shape or not np.isfinite(tt).all():
        raise ValueError(f"{truth_path.name}: time vector does not match input")
    n = len(t)
    if not np.allclose(t, tt, rtol=0, atol=1e-10):
        raise ValueError(f"{label}: truth time vector differs from input")
    fs = float(input_meta.get("fs", 1.0 / np.median(np.diff(t))))
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"{label}: invalid sampling rate in input metadata")
    if not np.allclose(np.diff(t), 1.0 / fs, rtol=1e-4, atol=1e-10):
        raise ValueError(f"{label}: time vector is not uniform at metadata fs={fs:g} Hz")
    if not np.isclose(float(truth_meta["fs"]), fs, rtol=0, atol=1e-9):
        raise ValueError(f"{label}: input/truth sampling rates differ")
    if "seed" not in input_meta or "seed" not in truth_meta or truth_meta["seed"] != input_meta["seed"]:
        raise ValueError(f"{label}: input/truth metadata seeds differ")

    signals = {
        "gyro": (_validate_signal(inp, "gyro_meas", n, input_path.name),
                 _validate_signal(truth, "gyro_true", n, truth_path.name),
                 _validate_signal(out, "gyro_filt", n, output_path.name)),
        "acc": (_validate_signal(inp, "acc_meas", n, input_path.name),
                _validate_signal(truth, "acc_true", n, truth_path.name),
                _validate_signal(out, "acc_filt", n, output_path.name)),
    }

    rows = []
    for sensor, (measured, clean, filtered) in signals.items():
        m = compute_all_metrics(filtered, clean, measured, fs, gyro=(sensor == "gyro"))
        b1 = butterworth_b1(measured, fs, sensor)
        b1_m3 = compute_all_metrics(b1, clean, measured, fs, gyro=(sensor == "gyro"))["M3"]["value"]
        eligible = None
        m2 = m["M2"]["value"]           # None (n/a) when there is no true motion (interface 0.2.4)
        if sensor == "gyro":
            eligible = ((m2 is None or m2 <= 3.0 + 1e-9) and
                        m["M3"]["value"] <= b1_m3 + 1e-9)
        m0_axes = m["M0"]["per_axis"]
        rows.append({"dataset": label, "team": output_meta["team"],
                     "method": output_meta["method_name"], "sensor": sensor,
                     "M0": m["M0"]["value"], "M0_x": m0_axes[0], "M0_y": m0_axes[1], "M0_z": m0_axes[2],
                     "M1": m["M1"]["value"],
                     "M2_ms": "n/a" if m2 is None else m2, "M3_db": m["M3"]["value"],
                     "eligible": "yes" if eligible else "no" if eligible is False else "",
                     "error": ""})
    return rows


def score(submission: Path, data: Path, out_csv: Path) -> tuple[list[dict], list[str]]:
    submission, data, out_csv = submission.resolve(), data.resolve(), out_csv.resolve()
    if not submission.is_dir():
        raise ValueError(f"submission directory not found: {submission}")
    if not data.is_dir():
        raise ValueError(f"data directory not found: {data}")
    input_files = sorted(data.rglob("*_input.npz"))
    if not input_files:
        raise ValueError(f"no *_input.npz datasets found under {data}")
    rows, errors = [], []
    gyro_baseline = []
    cases = {ip: _input_case(ip) for ip in input_files}
    baseline_files = [ip for ip in input_files if not cases[ip]]
    baseline_failure = False
    for ip in input_files:
        tp = ip.with_name(ip.name[:-len("_input.npz")] + "_truth.npz")
        op = _submission_path(submission, ip, cases[ip])
        label = _dataset_label(ip, data)
        if not tp.is_file():
            message = f"{label}: missing truth file {tp}"
        elif not op.is_file():
            message = f"{label}: missing submission file {op}"
        else:
            try:
                scored_rows = _score_one(ip, tp, op, data)
                rows.extend(scored_rows)
                if not cases[ip]:
                    gyro_row = next(r for r in scored_rows if r["sensor"] == "gyro")
                    gyro_baseline.append(gyro_row)
                continue
            except (ValueError, OSError, KeyError, TypeError) as exc:
                message = f"{label}: {exc}"
        errors.append(message)
        if not cases[ip]:
            baseline_failure = True
        rows.append({"dataset": label, "team": "", "method": "", "sensor": "",
                     "M0": "", "M0_x": "", "M0_y": "", "M0_z": "", "M1": "", "M2_ms": "", "M3_db": "",
                     "eligible": "not scored", "error": message})

    # A submission folder holds one method of one team; mixed outputs would be averaged and ranked together.
    who = sorted({(r["team"], r["method"]) for r in rows if r["sensor"]})
    if len(who) > 1:
        errors.append(f"submission mixes outputs of several teams/methods: {who}")
        baseline_failure = True

    # The plan ranks a method only if it passes every shared baseline dataset.
    if baseline_files:
        ranked = (not baseline_failure and len(gyro_baseline) == len(baseline_files) and
                  all(row["eligible"] == "yes" for row in gyro_baseline))
        scored_baseline = bool(gyro_baseline) and len(gyro_baseline) == len(baseline_files)
        rows.append({"dataset": "BASELINE_AVERAGE",
                     "team": gyro_baseline[0]["team"] if gyro_baseline else "",
                     "method": gyro_baseline[0]["method"] if gyro_baseline else "", "sensor": "gyro",
                     "M0": "", "M0_x": "", "M0_y": "", "M0_z": "",
                     "M1": float(np.mean([row["M1"] for row in gyro_baseline])) if scored_baseline else "",
                     "M2_ms": "", "M3_db": "",
                     "eligible": "yes" if ranked else "no" if scored_baseline else "not scored",
                     "error": "all baseline datasets" if ranked else
                     "submission mixes teams/methods" if len(who) > 1 else
                     "failed at least one baseline dataset" if scored_baseline else "baseline dataset missing or invalid"})

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows, errors


def _fmt_m2(value) -> str:
    return value if isinstance(value, str) else f"{value:.4g} ms"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submission", required=True, type=Path,
                    help="submission directory for one team/method")
    ap.add_argument("--data", required=True, type=Path,
                    help="root directory containing input/truth NPZ pairs")
    ap.add_argument("--out", type=Path,
                    default=Path("artifacts/results/scores.csv"),
                    help="CSV output path (default: artifacts/results/scores.csv)")
    args = ap.parse_args(argv)
    try:
        rows, errors = score(args.submission, args.data, args.out)
    except ValueError as exc:
        print(f"[score] error: {exc}", file=sys.stderr)
        return 2
    scored = sum(bool(row["sensor"]) and row["dataset"] != "BASELINE_AVERAGE" for row in rows)
    print(f"[score] wrote {args.out} ({scored} sensor results, {len(errors)} dataset errors)")
    for error in errors:
        print(f"[score] NOT SCORED: {error}", file=sys.stderr)
    for row in rows:
        if row["sensor"] and row["dataset"] != "BASELINE_AVERAGE":
            eligibility = f", eligible={row['eligible']}" if row["sensor"] == "gyro" else ""
            print(f"  {row['dataset']} {row['sensor']}: M0={row['M0']:.5g}, "
                  f"M0=({row['M0_x']:.4g}, {row['M0_y']:.4g}, {row['M0_z']:.4g}), "
                  f"M1={row['M1']:.5g}, M2={_fmt_m2(row['M2_ms'])}, "
                  f"M3={row['M3_db']:.4g} dB{eligibility}")
        elif row["dataset"] == "BASELINE_AVERAGE":
            print(f"  baseline average gyro: M1={row['M1']:.5g}, eligible={row['eligible']}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())


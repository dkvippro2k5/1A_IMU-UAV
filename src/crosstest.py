"""Run selected methods on an external COMMON-format folder and report the gate per dataset.

Examples::

    python -m src.crosstest --data data/other-team --methods b1
    python -m src.crosstest --data data/other-team --methods b1 rpm_notch

Each method is run unchanged, also on a dataset without ``motor_speed``: an RPM method then runs
without RPM (RPM-Notch switches its notches off and keeps its low-pass decision), and the CSV says so.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from .algorithm.methods import METHODS
from .algorithm.run import find_inputs, output_name, run
from .evaluator.metrics import butterworth_b1, compute_m3
from .evaluator.score import score

CSV_FIELDS = [
    "dataset", "requested_method", "method_run", "fs_hz", "gate", "result", "reason",
    "gyro_M0", "gyro_M1", "gyro_M2_ms", "gyro_M3_db",
    "acc_M0", "acc_M1", "acc_M2_ms", "acc_M3_db", "error",
]


def _metadata(path: Path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["meta"]))
    except Exception as exc:
        raise ValueError(f"{path}: cannot read metadata: {exc}") from exc


def _has_motor_speed(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            return "motor_speed" in data.files
    except Exception:
        return False


def _label(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()[:-len("_input.npz")]


def _gate_reason(gyro_row: dict, b1_m3: float) -> str:
    reasons = []
    m2 = gyro_row["M2_ms"]
    if m2 != "n/a" and float(m2) > 3.0 + 1e-9:
        reasons.append(f"M2 is {float(m2):.3g} ms, above 3 ms")
    m3 = float(gyro_row["M3_db"])
    if m3 > b1_m3 + 1e-9:
        reasons.append(f"M3 is {m3 - b1_m3:.2f} dB above B1")
    return "; ".join(reasons) if reasons else "passes the gyro gate (M2 limit and M3 no worse than B1)"


def _b1_gyro_m3(input_path: Path) -> float:
    with np.load(input_path, allow_pickle=False) as data:
        measured = np.asarray(data["gyro_meas"], dtype=np.float64)
        fs = float(json.loads(str(data["meta"]))["fs"])
    reference = butterworth_b1(measured, fs, "gyro")
    return float(compute_m3(reference, measured, fs)["value"])


def cross_test(data: Path, methods: list[str], out_csv: Path) -> tuple[list[dict], list[str]]:
    """Run and score methods against one dataset tree; return report rows and errors."""
    data = Path(data).resolve()
    out_csv = Path(out_csv).resolve()
    if not data.is_dir():
        raise ValueError(f"data directory not found: {data}")
    inputs = find_inputs(data)
    if not methods:
        raise ValueError("select at least one method")
    method_keys = [m.lower() for m in methods]
    for method in method_keys:
        if method not in METHODS:
            raise ValueError(f"unknown method '{method}'; available methods: {', '.join(sorted(METHODS))}")

    rows: list[dict] = []
    errors: list[str] = []
    # Interface §3 names an output <name>.npz, or <case>/<name>.npz when meta.case is set. Two inputs with the same
    # name and no distinguishing case (e.g. tune/circle and test/circle without meta.case) would share one output
    # file and be scored against the same filter output. Refuse them by name instead of reporting a wrong score.
    by_output: dict[str, list[Path]] = {}
    for input_path in inputs:
        try:
            by_output.setdefault(output_name(input_path, _metadata(input_path)), []).append(input_path)
        except Exception:
            pass                        # unreadable input: reported per dataset below
    clashes = {p: [q for q in group if q != p] for group in by_output.values() if len(group) > 1 for p in group}
    with tempfile.TemporaryDirectory(prefix="uav_imu_crosstest_") as temp:
        temp_root = Path(temp)
        for requested in method_keys:
            requested_name, uses_rpm, _ = METHODS[requested]
            submission = temp_root / requested
            execution: dict[str, tuple[str, str]] = {}
            for input_path in inputs:
                label = _label(input_path, data)
                meta = {}
                try:
                    if input_path in clashes:
                        others = ", ".join(_label(q, data) for q in clashes[input_path])
                        raise ValueError(f"same output name as {others} (no meta.case to tell them apart); "
                                         "run each folder separately")
                    meta = _metadata(input_path)
                    fs = float(meta["fs"])
                    note = ("no motor_speed in the data; method run without RPM"
                            if uses_rpm and not _has_motor_speed(input_path) else "")
                    run(requested, [input_path], submission, verbose=False)
                    execution[label] = (requested_name, note)
                except Exception as exc:
                    fs = meta.get("fs", "")
                    message = f"{label}: {exc}"
                    errors.append(message)
                    rows.append({"dataset": label, "requested_method": requested_name,
                                 "method_run": "", "fs_hz": fs, "gate": "not scored",
                                 "result": "ERROR", "reason": "method could not run",
                                 "gyro_M0": "", "gyro_M1": "", "gyro_M2_ms": "", "gyro_M3_db": "",
                                 "acc_M0": "", "acc_M1": "", "acc_M2_ms": "", "acc_M3_db": "",
                                 "error": message})

            # score() follows the COMMON interface paths from the dataset's meta.case.
            scored_path = temp_root / f"scores_{requested}.csv"
            try:
                scored, score_errors = score(submission, data, scored_path)
            except Exception as exc:
                message = f"{requested_name}: scoring failed: {exc}"
                errors.append(message)
                continue
            errors.extend(score_errors)
            by_dataset: dict[str, dict[str, dict]] = {}
            for r in scored:
                if r["dataset"] != "BASELINE_AVERAGE" and r["sensor"]:
                    by_dataset.setdefault(r["dataset"], {})[r["sensor"]] = r
            already = {r["dataset"] for r in rows if r["requested_method"] == requested_name}
            for input_path in inputs:
                label = _label(input_path, data)
                if label in already:
                    continue
                sensor_rows = by_dataset.get(label, {})
                gyro, acc = sensor_rows.get("gyro"), sensor_rows.get("acc")
                actual, fallback_note = execution.get(label, ("", ""))
                try:
                    fs = float(_metadata(input_path)["fs"])
                except Exception:
                    fs = ""
                if gyro is None or acc is None:
                    err = next((e for e in score_errors if label in e), "scorer returned no sensor results")
                    rows.append({"dataset": label, "requested_method": requested_name,
                                 "method_run": actual, "fs_hz": fs, "gate": "not scored",
                                 "result": "ERROR", "reason": fallback_note or "dataset validation failed",
                                 "gyro_M0": "", "gyro_M1": "", "gyro_M2_ms": "", "gyro_M3_db": "",
                                 "acc_M0": "", "acc_M1": "", "acc_M2_ms": "", "acc_M3_db": "",
                                 "error": err})
                    continue
                gate = gyro["eligible"]
                try:
                    reason = _gate_reason(gyro, _b1_gyro_m3(input_path))
                except Exception as exc:
                    reason = f"could not determine B1 comparison: {exc}"
                if fallback_note:
                    reason = f"{fallback_note}; {reason}"
                result = "PASS" if gate == "yes" else "FAIL"
                if fs == 1000:
                    reason += "; fs = 1000 Hz"
                rows.append({"dataset": label, "requested_method": requested_name,
                             "method_run": actual, "fs_hz": fs, "gate": gate,
                             "result": result, "reason": reason,
                             "gyro_M0": gyro["M0"], "gyro_M1": gyro["M1"],
                             "gyro_M2_ms": gyro["M2_ms"], "gyro_M3_db": gyro["M3_db"],
                             "acc_M0": acc["M0"], "acc_M1": acc["M1"],
                             "acc_M2_ms": acc["M2_ms"], "acc_M3_db": acc["M3_db"], "error": ""})

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows, errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder containing COMMON-format datasets")
    ap.add_argument("--methods", required=True, nargs="+", help=f"registered methods: {', '.join(sorted(METHODS))}")
    ap.add_argument("--out", type=Path, default=Path("artifacts/results/crosstest.csv"),
                    help="CSV path (default: artifacts/results/crosstest.csv)")
    args = ap.parse_args(argv)
    try:
        rows, errors = cross_test(args.data, args.methods, args.out)
    except (ValueError, FileNotFoundError) as exc:
        print(f"[crosstest] error: {exc}", file=sys.stderr)
        return 2
    passed = sum(r["result"] == "PASS" for r in rows)
    failed = sum(r["result"] == "FAIL" for r in rows)
    not_scored = sum(r["result"] == "ERROR" for r in rows)
    print(f"[crosstest] wrote {args.out}: {passed} pass, {failed} fail, {not_scored} error")
    for row in rows:
        print(f"  {row['dataset']} {row['requested_method']}: {row['result']} — {row['reason']}")
    for error in errors:
        print(f"[crosstest] detail: {error}", file=sys.stderr)
    return 1 if errors or failed or not_scored else 0


if __name__ == "__main__":
    raise SystemExit(main())

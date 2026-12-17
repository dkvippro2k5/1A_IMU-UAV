"""Parameter table of RPM-Notch on the tune group only (plan task C3).

    python -m src.algorithm.tune_rpm_notch                    # gyro, team data with group = tune
    python -m src.algorithm.tune_rpm_notch --jobs 8 --out reports/rpm_notch_tuning.md

Each row changes one thing from the chosen parameters (row "chosen") and reports, over the 20 tune datasets:
gate passes (M3 <= M3 of B1 and M2 <= 3 ms where defined), mean M1 and mean M1 relative to B1, M2, and the
worst M3 margin to B1. Uses the scorer's metrics, so it reads the truth files: tuning only, never in the method.
The eval group, COMMON and the levels are not read here.
"""
import argparse
import json
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..evaluator.metrics import butterworth_b1, compute_all_metrics
from . import rpm_notch as R

ROOT = Path(__file__).resolve().parents[2]


def first_second_alpha(yn, yl, ref, fs, p):
    """The decision before C1, for comparison only: one alpha per axis from the first 1 s, held for the flight."""
    a = R.blend_alpha(yn, yl, ref, fs, replace(p, window_s=1.0))
    return np.broadcast_to(a[min(int(fs), len(a) - 1)], a.shape)


STAGE2 = {
    "running": R.blend_alpha,
    "first_second": first_second_alpha,
    "notches_only": lambda yn, yl, ref, fs, p: np.zeros_like(yn),
    "always_lowpass": lambda yn, yl, ref, fs, p: np.ones_like(yn),
}

# (label, parameter changes, stage-2 rule, degraded RPM)
VARIANTS = [
    ("chosen", {}, "running", False),
    ("chosen, degraded RPM", {}, "running", True),
    ("decision from the first 1 s only (before C1)", {}, "first_second", False),
    ("notches only (alpha = 0)", {}, "notches_only", False),
    ("notches + B1 always (alpha = 1)", {}, "always_lowpass", False),
    ("q = 6", {"q": 6.0}, "running", False),
    ("q = 8", {"q": 8.0}, "running", False),
    ("q = 16", {"q": 16.0}, "running", False),
    ("window 0.5 s", {"window_s": 0.5}, "running", False),
    ("window 1 s", {"window_s": 1.0}, "running", False),
    ("margin 0 dB", {"margin_db": 0.0}, "running", False),
    ("margin 0.5 dB", {"margin_db": 0.5}, "running", False),
    ("margin 2 dB", {"margin_db": 2.0}, "running", False),
    ("low-pass branch 120 Hz", {"lp_fc_gyro": 120.0}, "running", False),
    ("low-pass branch 150 Hz", {"lp_fc_gyro": 150.0}, "running", False),
    ("harmonics 1-2", {"orders": (1, 2)}, "running", False),
    ("harmonics 1-4", {"orders": (1, 2, 3, 4)}, "running", False),
    ("notch floor 50 Hz", {"notch_min_hz": 50.0}, "running", False),
    ("notch floor 20 Hz", {"notch_min_hz": 20.0}, "running", False),
    ("notch floor 20 Hz, degraded RPM", {"notch_min_hz": 20.0}, "running", True),
    ("RPM average 10 ms, degraded RPM", {"rpm_avg_s": 0.010}, "running", True),
    ("block 5 ms", {"block_s": 0.005}, "running", False),
]


def tune_files(data=ROOT / "data" / "advanced"):
    files = []
    for f in sorted(Path(data).rglob("*_input.npz")):
        with np.load(f) as z:
            if json.loads(str(z["meta"])).get("group") == "tune":
                files.append(f)
    return files


def score_one(args):
    path, params, rule, degraded = args
    p = R.Params(**params)
    with np.load(path) as zi, np.load(str(path).replace("_input.npz", "_truth.npz")) as zt:
        fs = float(json.loads(str(zi["meta"]))["fs"])
        x, truth, speed = zi["gyro_meas"], zt["gyro_true"], zi["motor_speed"]
    if degraded:
        speed = R.degrade_rpm(speed, fs)
    yn = R.notch_stage(x, R.rpm_hz(speed, fs, p), fs, p)
    yl = R._lowpass(yn, p.lp_fc_gyro, fs, p.lp_order)
    ref = R._lowpass(x, R.B1_FC_HZ["gyro"], fs, R.B1_ORDER)
    y = yn + STAGE2[rule](yn, yl, ref, fs, p) * (yl - yn)
    m = compute_all_metrics(y, truth, x, fs, gyro=True)
    b1 = compute_all_metrics(butterworth_b1(x, fs, "gyro"), truth, x, fs, gyro=True)
    m2 = m["M2"]["value"]
    return {"M1": m["M1"]["value"], "B1M1": b1["M1"]["value"], "M2": m2,
            "dM3": m["M3"]["value"] - b1["M3"]["value"],
            "gate": (m2 is None or m2 <= 3.0 + 1e-9) and m["M3"]["value"] <= b1["M3"]["value"] + 1e-9}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help="also write the table to this file")
    a = ap.parse_args()
    files = tune_files()
    lines = [f"RPM-Notch, gyro, {len(files)} tune datasets. Chosen: {asdict(R.DEFAULT)}", "",
             "| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |",
             "|---|---|---|---|---|---|---|"]
    print("\n".join(lines), flush=True)
    with Pool(a.jobs) as pool:
        for label, change, rule, degraded in VARIANTS:
            params = asdict(replace(R.DEFAULT, **change))
            rows = pool.map(score_one, [(f, params, rule, degraded) for f in files])
            m2 = [r["M2"] for r in rows if r["M2"] is not None]
            line = (f"| {label} | {sum(r['gate'] for r in rows)}/{len(rows)} | {np.mean([r['M1'] for r in rows]):.3f} | "
                    f"{np.mean([r['M1'] / r['B1M1'] for r in rows]):.3f} | {np.mean(m2):.2f} | {np.max(m2):.2f} | "
                    f"{np.max([r['dM3'] for r in rows]):+.1f} |")
            print(line, flush=True)
            lines.append(line)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Parameter table of RPM-Notch on the tune group only (plan task C3), and the comparison baselines.

    python -m src.algorithm.tune_rpm_notch                    # gyro, team data with group = tune
    python -m src.algorithm.tune_rpm_notch --jobs 8 --out reports/rpm_notch_tuning.md
    python -m src.algorithm.tune_rpm_notch --table grid --jobs 8          # choose the baselines, tune data only
    python -m src.algorithm.tune_rpm_notch --table baselines --jobs 8 \
        --sets baseline:all advanced:eval levels:eval challenge:eval     # evaluate them once
    python -m src.algorithm.tune_rpm_notch --table report --jobs 8 --out reports/rpm_notch_baselines.md   # both

Each row changes one thing from the chosen parameters (row "chosen") and reports, over the 20 tune datasets:
gate passes (M3 <= M3 of B1 and M2 <= 3 ms where defined), mean M1 and mean M1 relative to B1, M2, and the
worst M3 margin to B1. Uses the scorer's metrics, so it reads the truth files: tuning only, never in the method.
With the default arguments the eval group, COMMON and the levels are not read.

--table grid chooses three comparison baselines on the 20 team tune datasets: a Butterworth low-pass with the
order and cut-off of lowest mean M1 among those that pass the gate on all 20; a constant alpha (smallest that passes
on all 20); and the same constant with notches frozen at the hover motor speed. --table baselines then runs them,
with B1 and RPM-Notch and its two extreme stage-2 rules, once on the sets given by --sets.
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


def fixed_alpha(value):
    return lambda yn, yl, ref, fs, p: np.full_like(yn, value)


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
# a rule "butter:<order>:<fc>" is a plain causal Butterworth low-pass (no notch); "fixed_alpha:<a>" a constant alpha;
# "fixed_notch:<a>" notches frozen at the mean motor speed of the first 1 s (hover), constant alpha a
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


# chosen by --table grid on the 20 team tune datasets (reports/rpm_notch_baselines.md); frozen before eval
BUTTER_CHOSEN = (2, 100.0)      # only (2, 90) and (2, 100) pass on 20/20; 100 Hz has the lower M1: B1 itself
ALPHA_CHOSEN = 0.5               # smallest constant alpha with RPM notches that passes on 20/20
FIXED_ALPHA_CHOSEN = 0.9         # the same for notches frozen at the hover speed


def baseline_variants():
    o, fc = BUTTER_CHOSEN
    return [
        (f"B1 = Butterworth tuned on tune data ({o}, {fc:g} Hz)", {}, f"butter:{o}:{fc:g}", False),
        ("RPM-Notch (chosen)", {}, "running", False),
        ("RPM-Notch, degraded RPM", {}, "running", True),
        ("notches only (alpha = 0)", {}, "notches_only", False),
        ("notches + B1 always (alpha = 1)", {}, "always_lowpass", False),
        (f"RPM notches, constant alpha = {ALPHA_CHOSEN:g}", {}, f"fixed_alpha:{ALPHA_CHOSEN:g}", False),
        (f"fixed notches (hover speed), constant alpha = {FIXED_ALPHA_CHOSEN:g}", {},
         f"fixed_notch:{FIXED_ALPHA_CHOSEN:g}", False),
        ("fixed notches (hover speed), running alpha", {}, "fixed_notch:running", False),
    ]


def grid_variants():
    rows = [(f"Butterworth {o}, {fc} Hz", {}, f"butter:{o}:{fc}", False)
            for o in (1, 2, 3, 4) for fc in (60, 70, 80, 90, 100, 110, 120, 140, 160, 200)]
    rows += [(f"RPM notches, constant alpha = {a:.1f}", {}, f"fixed_alpha:{a:.1f}", False)
             for a in np.arange(0.0, 1.01, 0.1)]
    rows += [(f"fixed notches (hover speed), constant alpha = {a:.1f}", {}, f"fixed_notch:{a:.1f}", False)
             for a in np.arange(0.0, 1.01, 0.1)]
    return rows


def tune_files(data=ROOT / "data" / "advanced", group="tune"):
    """Input files under data whose meta group is `group` ("all": every file, also COMMON, which has no group)."""
    files = []
    for f in sorted(Path(data).rglob("*_input.npz")):
        with np.load(f) as z:
            if group == "all" or json.loads(str(z["meta"])).get("group") == group:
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
    kind, _, arg = rule.partition(":")
    alpha_mean = None
    if kind == "butter":
        order, fc = arg.split(":")
        y = R._lowpass(x, float(fc), fs, int(order))
    else:
        f_motor = R.rpm_hz(speed, fs, p)
        if kind == "fixed_notch":       # notch centres frozen at the hover speed of the first second
            f_motor = np.broadcast_to(np.nanmean(f_motor[:int(fs)], axis=0), f_motor.shape)
            kind, rule_fn = ("running", R.blend_alpha) if arg == "running" else ("fixed", fixed_alpha(float(arg)))
        elif kind == "fixed_alpha":
            rule_fn = fixed_alpha(float(arg))
        else:
            rule_fn = STAGE2[rule]
        yn = R.notch_stage(x, f_motor, fs, p)
        yl = R._lowpass(yn, p.lp_fc_gyro, fs, p.lp_order)
        ref = R._lowpass(x, R.B1_FC_HZ["gyro"], fs, R.B1_ORDER)
        alpha = rule_fn(yn, yl, ref, fs, p)
        alpha_mean = float(np.mean(alpha))
        y = yn + alpha * (yl - yn)
    m = compute_all_metrics(y, truth, x, fs, gyro=True)
    b1 = compute_all_metrics(butterworth_b1(x, fs, "gyro"), truth, x, fs, gyro=True)
    m2 = m["M2"]["value"]
    return {"M1": m["M1"]["value"], "B1M1": b1["M1"]["value"], "M2": m2, "alpha": alpha_mean,
            "dM3": m["M3"]["value"] - b1["M3"]["value"],
            "gate": (m2 is None or m2 <= 3.0 + 1e-9) and m["M3"]["value"] <= b1["M3"]["value"] + 1e-9}


REPORT_HEAD = """# RPM-Notch against comparison baselines (gyro)

Generated by `python -m src.algorithm.tune_rpm_notch --table report --jobs 8 --out reports/rpm_notch_baselines.md`.
Protocol: the baselines are chosen on the 20 team **tune** datasets only (grid at the end of this file), frozen in the
script (`BUTTER_CHOSEN`, `ALPHA_CHOSEN`, `FIXED_ALPHA_CHOSEN`), then run **once** on COMMON and on the **eval** parts of
the team data, the levels and the challenge data.

Baselines:
- **Butterworth tuned**: order 1-4 x cut-off 60-200 Hz; the lowest mean M1 among those passing the gate on all 20.
  Result: order 2, 100 Hz, which is B1 itself. Order 1 never reaches the vibration of B1; orders 3-4 cost more delay.
  Partly by construction: the gate is M3 <= M3 of B1, so a 2nd-order filter above 100 Hz fails by definition.
- **Constant alpha** (RPM notches, no running decision): smallest constant passing on all 20.
- **Fixed notches**: notch centres frozen at the mean motor speed of the first 1 s (hover), no RPM tracking, with the
  smallest constant alpha passing on all 20, and with the running decision. The hover mean is applied from t = 0, so
  this baseline sees up to 1 s ahead at the start: an advantage for it, not for RPM-Notch.
- The dynamic notch (FFT peak tracking, no RPM) was tried separately: docs/algorithm.md section 7.

Columns: gate = M3 <= M3 of B1 and M2 <= 3 ms where defined; M1 / M1 of B1 is the mean of per-dataset ratios
(on COMMON 0.686, i.e. -31 %, while the ratio of the means is 0.094 / 0.194, i.e. -51 %).
"""
REPORT_SETS = ["baseline:all", "advanced:eval", "levels:eval", "challenge:eval"]


def table(files, variants, pool, title):
    lines = [title, "",
             "| Variant | gate | mean M1 (°/s) | M1 / M1 of B1 | mean M2 (ms) | max M2 (ms) | worst M3 − M3 of B1 (dB) |",
             "|---|---|---|---|---|---|---|"]
    print("\n".join(lines), flush=True)
    for label, change, rule, degraded in variants:
        params = asdict(replace(R.DEFAULT, **change))
        rows = pool.map(score_one, [(f, params, rule, degraded) for f in files])
        m2 = [r["M2"] for r in rows if r["M2"] is not None]
        line = (f"| {label} | {sum(r['gate'] for r in rows)}/{len(rows)} | {np.mean([r['M1'] for r in rows]):.3f} | "
                f"{np.mean([r['M1'] / r['B1M1'] for r in rows]):.3f} | {np.mean(m2):.2f} | {np.max(m2):.2f} | "
                f"{np.max([r['dM3'] for r in rows]):+.1f} |")
        print(line, flush=True)
        lines.append(line)
    return lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help="also write the table to this file")
    ap.add_argument("--table", choices=["params", "grid", "baselines", "report"], default="params")
    ap.add_argument("--sets", nargs="+", default=["advanced:tune"],
                    help="<folder under data>:<tune|eval|all>, one table each (default advanced:tune)")
    a = ap.parse_args()
    if a.table in ("params", "grid") and a.sets != ["advanced:tune"]:
        ap.error("--table params and grid are for choosing: they run on advanced:tune only")
    if a.table == "report":
        if a.sets != ["advanced:tune"]:
            ap.error("--table report uses its own sets")
        lines = [REPORT_HEAD, "## Evaluation (run once)", ""]
        with Pool(a.jobs) as pool:
            for spec in REPORT_SETS:
                folder, _, group = spec.partition(":")
                files = tune_files(ROOT / "data" / folder, group)
                lines += table(files, baseline_variants(), pool, f"{len(files)} datasets of data/{folder} (group {group}).")
            files = tune_files()
            lines += ["## Choice on tune data (grid)", ""]
            lines += table(files, grid_variants(), pool, f"{len(files)} datasets of data/advanced (group tune).")
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text("\n".join(lines), encoding="utf-8")
        return
    variants = {"params": VARIANTS, "grid": grid_variants(), "baselines": baseline_variants()}[a.table]
    lines = []
    with Pool(a.jobs) as pool:
        for spec in a.sets:
            folder, _, group = spec.partition(":")
            files = tune_files(ROOT / "data" / folder, group or "all")
            head = f"RPM-Notch, gyro, {len(files)} datasets of data/{folder} (group {group or 'all'})."
            if a.table == "params":
                head += f" Chosen: {asdict(R.DEFAULT)}"
            lines += table(files, variants, pool, head)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

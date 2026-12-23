"""Build the data of the project website (index.html at the repository root).

    python -m src.run_all --methods b0 b1 rpm_notch rpm_notch_degraded    # scores -> artifacts/results/
    python web/build_web.py                                               # -> web/data/results.js, web/baseline_viewer.html

Every number on the website comes from this script: the scorer's CSV files (artifacts/results/scores_<method>.csv and
artifacts/results/challenge/), the baseline comparison (reports/rpm_notch_baselines.md, written by
src/algorithm/tune_rpm_notch.py), the cost count (src/algorithm/runtime_check.py), and examples computed here:
the cross-test scores (reports/crosstest/), COMMON `demo` (spectrum, time window), one team flight (motor speeds and the running decision over time) and the
synthetic counterexample of tests/test_rpm_notch.py (motion on a folded harmonic).
Run it again after any new result; never edit web/data/results.js by hand.
Needs data/baseline (COMMON) for the example; the rest needs only the CSV files.
"""
import csv
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.algorithm.run import METHODS, load_input          # noqa: E402
from dataclasses import asdict                             # noqa: E402
from src.algorithm.rpm_notch import DEFAULT                # noqa: E402
from src.evaluator.report import gate_row, read_scores, summarise   # noqa: E402
from src.algorithm import rpm_notch as RN                  # noqa: E402
from src.algorithm.baseline import b1_lowpass, B1_FC_HZ    # noqa: E402
from src.algorithm.runtime_check import cost               # noqa: E402
from src.evaluator.metrics import compute_m3               # noqa: E402

RESULTS = ROOT / "artifacts" / "results"
BASELINES_MD = ROOT / "reports" / "rpm_notch_baselines.md"
RUNTIME_MD = ROOT / "reports" / "rpm_notch_runtime.md"
TIMELINE = ROOT / "data" / "advanced" / "medium" / "e3_random"
OUT = ROOT / "web"
ORDER = ["B0", "B1", "RPM-Notch", "RPM-Notch-degraded"]
EXAMPLE = ROOT / "data" / "baseline" / "demo_input.npz"


def git_commit() -> str:
    """'commit abc1234' or 'tag v1.0-final', plus a warning if the working tree has uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        head = git("rev-parse", "--short", "HEAD")
        tag = subprocess.run(["git", "describe", "--tags", "--exact-match"], cwd=ROOT, capture_output=True,
                             text=True).stdout.strip()
        dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", "src", "configs"))
        untracked = bool(git("ls-files", "--others", "--exclude-standard", "--", "src"))
    except (OSError, subprocess.CalledProcessError):
        return ""
    where = f"tag {tag}" if tag else f"commit {head}"
    return f"uncommitted code on top of {where}" if (dirty or untracked) else where


def num(v):
    if v in ("", "n/a", None):
        return None
    return round(float(v), 6)


def scores():
    by_method = {}
    for name in ORDER:
        path = RESULTS / f"scores_{name}.csv"
        if path.is_file():
            by_method[name] = read_scores(path)
    if not by_method:
        raise SystemExit("no scores in artifacts/results: run python -m src.run_all first")
    rows = {m: [{"dataset": r["dataset"], "sensor": r["sensor"], "M0": num(r["M0"]), "M1": num(r["M1"]),
                 "M2": num(r["M2_ms"]), "M3": num(r["M3_db"]), "eligible": r["eligible"]}
                for r in rs if r["sensor"] and r["dataset"] != "BASELINE_AVERAGE"] for m, rs in by_method.items()}
    groups = {}
    for sensor in ("gyro", "acc"):
        for g, per in summarise(by_method, sensor).items():
            for m, s in per.items():
                groups.setdefault(sensor, {}).setdefault(g, {})[m] = {
                    "M1": round(float(s["M1"]), 6), "M2": None if s["M2"] is None else round(s["M2"], 4),
                    "M3": round(float(s["M3"]), 3), "pass": int(s["eligible"]), "n": int(s["n"])}
    ranking = []
    for m, rs in by_method.items():
        g = gate_row(rs)
        if g:
            ranking.append({"method": m, "M1": num(g["M1"]), "ranked": g["eligible"] == "yes"})
    return list(by_method), rows, groups, ranking


def example(methods):
    """Spectrum and a short time window of COMMON demo, gyro: measured, true, and each filter."""
    if not EXAMPLE.is_file():
        print(f"[web] {EXAMPLE} not found: example skipped")
        return None
    inp = load_input(EXAMPLE)
    with np.load(EXAMPLE.with_name("demo_truth.npz")) as z:
        true = z["gyro_true"]
    fs = float(inp["meta"]["fs"])
    keys = {"B1": "b1", "RPM-Notch": "rpm_notch"}
    outs = {name: METHODS[k][2](inp)["gyro_filt"] for name, k in keys.items() if name in methods}
    series = {"measured": inp["gyro_meas"], "true": true, **outs}
    psd = {}
    for name, x in series.items():
        f, p = welch(x, fs=fs, axis=0, nperseg=int(fs))       # 1 Hz bins
        keep = f <= min(1000.0, fs / 2)
        psd[name] = [round(float(v), 2) for v in 10 * np.log10(p[keep].sum(axis=1) * (180 / np.pi) ** 2 + 1e-30)]
    # window: 0.1 s around the fastest change of the true roll rate (where the delay shows)
    rate = np.abs(np.diff(true[:, 0]))
    margin = int(fs)
    c = margin + int(np.argmax(rate[margin:-margin]))
    n = int(0.1 * fs)
    s0 = c - n // 2
    win = {name: [round(float(v), 3) for v in np.rad2deg(x[s0:s0 + n, 0])] for name, x in series.items()}
    motor_hz = inp["motor_speed"][s0:s0 + n].mean(axis=0) / (2 * np.pi)
    return {"dataset": "COMMON demo", "fs": fs, "df": 1.0, "psd": psd,
            "window": {"t0": round(s0 / fs, 4), "dt": 1 / fs, "axis": "x", "series": win},
            "motor_hz": [round(float(v), 1) for v in motor_hz]}


def challenge_rows():
    """Per-dataset gyro and accel rows of the challenge run (artifacts/results/challenge), if present."""
    out = {}
    for name in ORDER:
        path = RESULTS / "challenge" / f"scores_{name}.csv"
        if path.is_file():
            out[name] = [{"dataset": r["dataset"], "sensor": r["sensor"], "M1": num(r["M1"]), "M2": num(r["M2_ms"]),
                          "M3": num(r["M3_db"]), "eligible": r["eligible"]}
                         for r in read_scores(path) if r["sensor"] and r["dataset"] != "BASELINE_AVERAGE"]
    return out


def baselines():
    """Evaluation tables of reports/rpm_notch_baselines.md: {set: [{variant, pass, n, M1, ratio, M2, M2max, dM3}]}."""
    if not BASELINES_MD.is_file():
        return None
    text = BASELINES_MD.read_text(encoding="utf-8").split("## Choice on tune data")[0]
    sets, current = {}, None
    names = {"baseline": "COMMON", "advanced": "team eval", "levels": "levels eval", "challenge": "challenge eval"}
    for line in text.splitlines():
        if " datasets of data/" in line:
            current = names[line.split("data/")[1].split(" ")[0]]
            sets[current] = []
        elif current and line.startswith("| ") and not line.startswith("| Variant"):
            c = [x.strip() for x in line.strip("|").split("|")]
            k, n = c[1].split("/")
            sets[current].append({"variant": c[0], "pass": int(k), "n": int(n), "M1": float(c[2]), "ratio": float(c[3]),
                                  "M2": float(c[4]), "M2max": float(c[5]), "dM3": float(c[6].replace("−", "-"))})
    return sets


def runtime():
    """Operation and memory count, and the largest float32 - float64 difference of reports/rpm_notch_runtime.md."""
    c = cost(2000.0)
    out = {"biquads": c["biquads per axis"], "flops": c["flops per sample (2 sensors x 3 axes)"],
           "mflops": round([v for k, v in c.items() if k.startswith("Mflop/s")][0], 2),
           "state_bytes": c["filter state (bytes)"], "ring_bytes": c["ring buffers (bytes)"]}
    if RUNTIME_MD.is_file():
        rows = [ln.split("|") for ln in RUNTIME_MD.read_text(encoding="utf-8").split("## 3.")[1].splitlines()
                if ln.startswith("| ") and ("gyro" in ln or "acc" in ln) and "sensor" not in ln]
        out["f32_max_diff"] = {s: max(float(r[3]) for r in rows if r[2].strip() == s) for s in ("gyro", "acc")}
        out["f32_same_m1"] = all(r[4].strip() == r[5].strip() for r in rows)
    return out


def timeline():
    """One team flight: motor speeds, active notches and the running decision alpha, every 50 ms (gyro)."""
    path = Path(f"{TIMELINE}_input.npz")
    if not path.is_file():
        print(f"[web] {path} not found: timeline skipped")
        return None
    inp = load_input(path)
    with np.load(f"{TIMELINE}_truth.npz") as z:
        true = z["gyro_true"]
    fs = float(inp["meta"]["fs"])
    f_motor = RN.rpm_hz(inp["motor_speed"], fs)
    y, d = RN.filter_sensor(inp["gyro_meas"], f_motor, fs, "gyro", details=True)
    step = int(round(0.05 * fs))
    seg = lambda a: a[: len(a) // step * step].reshape(-1, step, *a.shape[1:]).mean(axis=1)
    rate = np.rad2deg(np.linalg.norm(true, axis=1))
    return {"dataset": "team medium / e3_random (eval)", "dt": 0.05,
            "motor_hz": [[round(float(v), 1) for v in col] for col in seg(f_motor).T],
            "alpha": [round(float(v), 3) for v in seg(d["alpha"].mean(axis=1))],
            "rate": [round(float(v), 1) for v in seg(rate)]}


def counterexample():
    """Synthetic limit of tests/test_rpm_notch.py: 60 Hz motion on the folded 3rd harmonic of a 313.3 Hz motor."""
    fs = 1000.0
    t = np.arange(5000) / fs
    motion = np.sin(2 * np.pi * 60 * t)
    x = np.repeat((motion + 0.01 * np.sin(2 * np.pi * 200 * t))[:, None], 3, axis=1)
    w = 2 * np.pi * np.tile([940 / 3, 280, 290, 300], (len(t), 1))
    y = RN.filter_sensor(x, RN.rpm_hz(w, fs), fs, "gyro")
    b1 = b1_lowpass(x, B1_FC_HZ["gyro"], fs)
    amp = lambda s: float(2 * abs((s[500:-500, 0] * np.exp(-2j * np.pi * 60 * t[500:-500])).mean()))
    s0, n = 3000, 60
    return {"fs": fs, "t0": s0 / fs, "series": {k: [round(float(v), 4) for v in s[s0:s0 + n, 0]]
                                                for k, s in (("true", x - 0.01 * np.sin(2 * np.pi * 200 * t)[:, None]),
                                                             ("B1", b1), ("RPM-Notch", y))},
            "amp": {"B1": round(amp(b1), 4), "RPM-Notch": round(amp(y), 6)},
            "m3": {k: round(compute_m3(v, x, fs)["value"], 2) for k, v in (("B1", b1), ("RPM-Notch", y))}}


def crosstest():
    """Cross-test on other teams' data (reports/crosstest/): per flight gyro scores of B1 and RPM-Notch, and rotation."""
    base = ROOT / "reports" / "crosstest"
    rot_path = base / "rotation.csv"
    if not rot_path.is_file():
        return None
    rot = {(r["set"], r["dataset"]): float(r["rotation_dps"]) for r in csv.DictReader(open(rot_path, encoding="utf-8"))}
    sets = []
    for key, name, provider in (("advanced_v2", "advanced v2", "another team"),
                                ("ringdown_v2", "ring-down v2", "DSP_261")):
        path = base / f"{key}.csv"
        if not path.is_file():
            continue
        by = {}
        for r in csv.DictReader(open(path, encoding="utf-8")):
            by.setdefault(r["dataset"], {})[r["method_run"]] = r
        flights = []
        for ds, m in sorted(by.items()):
            b, t = m["B1"], m["RPM-Notch"]
            flights.append({"dataset": ds, "rot": rot[(key, ds)], "B1": num(b["gyro_M1"]), "M1": num(t["gyro_M1"]),
                            "M2": num(t["gyro_M2_ms"]), "M3": num(t["gyro_M3_db"]), "B1_M3": num(b["gyro_M3_db"]),
                            "pass": t["result"] == "PASS", "b1_pass": b["result"] == "PASS"})
        sets.append({"key": key, "name": name, "provider": provider, "flights": flights})
    return sets


def viewer():
    """Standalone copy of the baseline viewer (team and COMMON data only, no NeuroBEM/INSANE)."""
    subprocess.run([sys.executable, str(ROOT / "artifacts" / "build_standalone.py"), "baseline_viewer"],
                   cwd=ROOT, check=True, capture_output=True)
    shutil.copyfile(ROOT / "artifacts" / "baseline_viewer.html", OUT / "baseline_viewer.html")


def main():
    project = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text())["project"]
    methods, rows, groups, ranking = scores()
    data = {"built": date.today().isoformat(), "commit": git_commit(),
            "interface_version": project["interface_version"], "data_version": "0.3.0",
            "methods": methods, "rows": rows, "groups": groups, "ranking": ranking,
            "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(DEFAULT).items()},
            "example": example(methods), "challenge": challenge_rows(), "baselines": baselines(),
            "runtime": runtime(), "timeline": timeline(), "counterexample": counterexample(),
            "crosstest": crosstest()}
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    js = "// generated by web/build_web.py; do not edit\nwindow.RESULTS = " + json.dumps(data, ensure_ascii=False) + ";\n"
    (OUT / "data" / "results.js").write_text(js, encoding="utf-8")
    viewer()
    print(f"[web] methods {methods}; wrote web/data/results.js ({len(js) / 1024:.0f} kB) and web/baseline_viewer.html")


if __name__ == "__main__":
    main()

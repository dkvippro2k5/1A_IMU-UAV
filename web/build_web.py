"""Build the data of the project website (index.html at the repository root).

    python -m src.run_all --methods b0 b1 rpm_notch rpm_notch_degraded    # scores -> artifacts/results/
    python web/build_web.py                                               # -> web/data/results.js, web/baseline_viewer.html

Every number on the website comes from this script: the scorer's CSV files (artifacts/results/scores_<method>.csv)
and one example computed here on COMMON `demo` (spectrum and a time window of B1 and the team method).
Run it again after any new result; never edit web/data/results.js by hand.
Needs data/baseline (COMMON) for the example; the rest needs only the CSV files.
"""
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

RESULTS = ROOT / "artifacts" / "results"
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
            "example": example(methods)}
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    js = "// generated by web/build_web.py; do not edit\nwindow.RESULTS = " + json.dumps(data, ensure_ascii=False) + ";\n"
    (OUT / "data" / "results.js").write_text(js, encoding="utf-8")
    viewer()
    print(f"[web] methods {methods}; wrote web/data/results.js ({len(js) / 1024:.0f} kB) and web/baseline_viewer.html")


if __name__ == "__main__":
    main()

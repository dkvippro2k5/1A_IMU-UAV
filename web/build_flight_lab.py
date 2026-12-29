"""Export the data of the Flight Lab page (web/flight_lab.html).

    python web/build_flight_lab.py                 # every dataset (COMMON, team, levels, challenge)
    python web/build_flight_lab.py --only baseline advanced    # a subset, by top folder

Writes web/data/flightlab/catalog.js (list of datasets, generator parameters, scores) and one
web/data/flightlab/<id>.js per dataset (pose, motor speeds, gyro windows, spectra), loaded on demand by the page.
Plain JS files, no fetch(): the page works when opened from file://.

Filter outputs are recomputed here with the same functions as src.algorithm.run (B1, RPM-Notch and RPM-Notch
with degraded RPM). Scores M0-M3 are NOT recomputed: they are read from the scorer CSVs in artifacts/results/.
Only this team's datasets are exported; other teams' cross-test data never are.
"""
import argparse
import ast
import base64
import csv
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.algorithm.baseline import B1_FC_HZ, b1_lowpass                          # noqa: E402
from src.algorithm.rpm_notch import DEFAULT, degrade_rpm, filter_sensor, rpm_hz  # noqa: E402
from src.evaluator.metrics import EDGE_S, lowpass_error                           # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "web" / "data" / "flightlab"
SCORES = [ROOT / "artifacts" / "results", ROOT / "artifacts" / "results" / "challenge"]
METHODS = ["B0", "B1", "RPM-Notch", "RPM-Notch-degraded"]
SOURCES = ["baseline", "advanced", "levels", "challenge"]

TRACK_HZ = 20          # pose, motor speeds, true gyro, alpha
ENV_HZ = 20            # min/max envelope of the gyro signals
WIN_EVERY_S = 3.0      # one full-rate gyro window every 3 s
WIN_LEN_S = 0.1        # of 0.1 s
PSD_POINTS = 240
RAD2DEG = 180 / np.pi


def meta_of(z):
    m = json.loads(str(z["meta"]))
    for k, v in list(m.items()):          # some generators store nested dicts as Python repr strings
        if isinstance(v, str) and v[:1] in "{[":
            try:
                m[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                pass
    return m


def enc(a):
    """(n, c) float array -> {'s': per-channel scale, 'b': base64 int16, row-major}. value = int16 * s."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    s = np.abs(a).max(axis=0) / 32000.0
    s[s == 0] = 1.0
    q = np.clip(np.round(a / s), -32767, 32767).astype("<i2")
    return {"s": [float(f"{v:.6g}") for v in s], "c": a.shape[1], "b": base64.b64encode(q.tobytes()).decode()}


def enc_u8(a):
    return base64.b64encode(np.clip(np.round(a), 0, 255).astype(np.uint8).tobytes()).decode()


def scores():
    out = {}
    for folder in SCORES:
        for m in METHODS:
            f = folder / f"scores_{m}.csv"
            if not f.exists():
                continue
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r["dataset"] in ("BASELINE_AVERAGE", "dataset") or not r["M1"]:
                    continue
                num = lambda k: float(r[k]) if r.get(k) not in (None, "", "n/a", "nan") else None
                out.setdefault(r["dataset"], {}).setdefault(m, {})[r["sensor"]] = {
                    "M0": num("M0"), "M1": num("M1"), "M2": num("M2_ms"), "M3": num("M3_db"),
                    "gate": (r.get("eligible") or "").lower() in ("yes", "true", "1") if r["sensor"] == "gyro" else None}
    return out


def datasets(only):
    for src in only:
        for f in sorted((DATA / src).rglob("*_input.npz")):
            rel = f.relative_to(DATA).as_posix()[: -len("_input.npz")]
            yield src, rel, f, f.with_name(f.name.replace("_input.npz", "_truth.npz"))


def psd_log(x, fs, grid):
    f, p = signal.welch(x, fs, nperseg=min(2048, len(x)), axis=0)
    p = p.sum(axis=1)                                    # 3 axes summed, as on the website
    return np.round(np.log10(np.interp(grid, f, p) + 1e-20), 3).tolist()


def params_of(meta, src):
    c = meta.get("common") or {}
    vib = c.get("vibration") or (c.get("generator") or {}).get("vib") or {}
    sn = c.get("sensor_noise") or {}
    drone = c.get("drone") or {}
    p = {"fs": meta.get("fs"), "hover_hz": drone.get("hover_rotor_hz")}
    if vib:
        p.update({"gyro_amp_dps": vib.get("gyro_amp") and vib["gyro_amp"] * RAD2DEG, "acc_amp": vib.get("acc_amp"),
                  "orders": vib.get("orders") or [1, 2, 3], "rel_amp": vib.get("rel_amp") or vib.get("harmonics"), "ref_hz": vib.get("ref_hz"),
                  "bb_gyro_dps": vib.get("bb_gyro") and vib["bb_gyro"] * RAD2DEG, "bb_band": vib.get("bb_band"),
                  "res_hz": vib.get("res_hz"), "res_q": vib.get("res_q"), "res_gain": vib.get("res_gain")})
    if sn:
        p.update({"gyro_density_dps": sn.get("gyro_density") and sn["gyro_density"] * RAD2DEG,
                  "acc_density_ug": sn.get("acc_density") and sn["acc_density"] / 9.80665 * 1e6})
    sensor = c.get("sensor") or {}
    for k in ("gyro_range_dps", "acc_range_g", "lpf_gyro_hz", "lpf_acc_hz", "odr_hz", "adc_bits"):
        if k in sensor:
            p[k] = sensor[k]
    if src == "baseline":                                  # COMMON 1.0.0 meta has its own layout
        p["model"] = "UAV-IMU-COMMON 1.0.0"
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items() if v is not None}


def build_one(src, rel, f_in, f_tr, sc):
    zi, zt = np.load(f_in, allow_pickle=False), np.load(f_tr, allow_pickle=False)
    meta = meta_of(zi)
    fs = float(meta["fs"])
    t = zi["t"] - zi["t"][0]
    n = len(t)
    gm, am, ms = zi["gyro_meas"], zi["acc_meas"], zi["motor_speed"]
    gt, at = zt["gyro_true"], zt["acc_true"]
    p, q = zt["p"], zt["q"]

    f_motor = rpm_hz(ms, fs, DEFAULT)
    f_deg = rpm_hz(degrade_rpm(ms, fs), fs, DEFAULT)
    gb1 = b1_lowpass(gm, B1_FC_HZ["gyro"], fs)
    ab1 = b1_lowpass(am, B1_FC_HZ["acc"], fs)
    gn, det = filter_sensor(gm, f_motor, fs, "gyro", DEFAULT, details=True)
    an = filter_sensor(am, f_motor, fs, "acc", DEFAULT)
    gd = filter_sensor(gm, f_deg, fs, "gyro", DEFAULT)
    ad = filter_sensor(am, f_deg, fs, "acc", DEFAULT)

    # pose track
    step = max(1, int(round(fs / TRACK_HZ)))
    idx = np.arange(0, n, step)
    hz = ms / (2 * np.pi)
    track = np.column_stack([p[idx], q[idx], hz[idx], gt[idx] * RAD2DEG, det["alpha"][idx].mean(axis=1)])

    # min/max envelope of measured, B1 and RPM-Notch gyro (deg/s)
    eb = max(1, int(round(fs / ENV_HZ)))
    m = (n // eb) * eb
    env = []
    for y in (gm, gb1, gn, gd):
        r = (y[:m] * RAD2DEG).reshape(-1, eb, 3)
        env += [r.min(axis=1), r.max(axis=1)]
    env = np.column_stack(env)       # min xyz, max xyz for: measured, B1, RPM-Notch, RPM-Notch with degraded RPM

    # error over time, same blocks: the scored error (LP80, demeaned per axis as in M1) per axis, and the
    # vibration left above 80 Hz pooled over the axes (deg/s RMS per 50 ms block). The mean square of the
    # scored error over the blocks inside the 0.5 s edges is M1 squared (checked below against the CSV).
    trim = int(round(EDGE_S * fs))
    err, m1_check = [], {}
    for name, y in zip(("B0", "B1", "RPM-Notch", "RPM-Notch-degraded"), (gm, gb1, gn, gd)):
        e = y - gt
        lo = lowpass_error(e, fs)
        lo = lo - lo[trim:n - trim].mean(axis=0)
        hi = e - lowpass_error(e, fs)
        r_lo = np.sqrt(((lo[:m] * RAD2DEG) ** 2).reshape(-1, eb, 3).mean(axis=1))
        r_hi = np.sqrt(((hi[:m] * RAD2DEG) ** 2).reshape(-1, eb, 3).mean(axis=(1, 2)))
        err += [r_lo, r_hi[:, None]]
        m1_check[name] = float(np.sqrt(np.mean((lo[trim:n - trim] * RAD2DEG) ** 2)))
    err = np.column_stack(err)       # per method B0, B1, RPM-Notch, degraded: scored error x, y, z, then vibration left
    for name, v in m1_check.items():
        ref = sc.get(rel, {}).get(name, {}).get("gyro", {}).get("M1")
        if ref and abs(v / ref - 1) > 0.01:
            print(f"  WARNING {rel} {name}: error curve gives M1 {v:.4f}, CSV {ref:.4f}")
    # moment where RPM-Notch gains most over B1 (2 s average of the pooled scored error), to start a talk there
    pool = lambda k: np.sqrt((err[:, 4 * k:4 * k + 3] ** 2).mean(axis=1))
    gap = np.convolve(pool(1) - pool(2), np.ones(int(2 * ENV_HZ)) / (2 * ENV_HZ), mode="same")
    edge = int(ENV_HZ)
    best_t = float((edge + np.argmax(gap[edge:-edge])) / (fs / eb)) if len(gap) > 2 * edge + 1 else 0.0

    # full-rate gyro windows: true, measured, B1, RPM-Notch, degraded RPM (deg/s), 3 axes each
    wl = int(round(WIN_LEN_S * fs))
    centres = np.arange(1.5, t[-1] - 1.0, WIN_EVERY_S)
    wins = []
    for c in centres:
        i0 = int(round(c * fs)) - wl // 2
        sl = slice(i0, i0 + wl)
        wins.append({"t0": round(float(t[i0]), 4),
                     "d": enc(np.column_stack([gt[sl], gm[sl], gb1[sl], gn[sl], gd[sl]]) * RAD2DEG)})

    # spectrograms of measured, B1, RPM-Notch and degraded-RPM gyro (3 axes summed), dB scaled to 0-255 over 60 dB
    nper = 256 if fs >= 2000 else 128
    hop = max(nper // 2, int(n / 140))
    specs, top = [], None
    for y in (gm, gb1, gn, gd):
        fsg, tsg, s = signal.spectrogram(y, fs, nperseg=nper, noverlap=nper - hop, axis=0)
        s = 10 * np.log10(s.sum(axis=1) + 1e-20)            # (freq, time)
        top = s.max() if top is None else top
        specs.append(s)
    spec = {"f": [round(float(fsg[1]), 4), int(len(fsg))], "t": [round(float(tsg[0]), 4), round(float(tsg[1] - tsg[0]), 5), int(len(tsg))],
            **{k: enc_u8((sp.T - (top - 60)) / 60 * 255) for k, sp in zip(("meas", "B1", "RPM-Notch", "RPM-Notch-degraded"), specs)}}

    grid = np.geomspace(2.0, fs / 2, PSD_POINTS)
    psd = {"f0": 2.0, "f1": fs / 2, "n": PSD_POINTS,
           "gyro": {k: psd_log(v * RAD2DEG, fs, grid) for k, v in
                    (("true", gt), ("meas", gm), ("B1", gb1), ("RPM-Notch", gn), ("RPM-Notch-degraded", gd))},
           "acc": {k: psd_log(v, fs, grid) for k, v in
                   (("true", at), ("meas", am), ("B1", ab1), ("RPM-Notch", an), ("RPM-Notch-degraded", ad))}}

    parts = rel.split("/")
    sub = parts[1] if len(parts) == 3 else ""
    traj = meta.get("trajectory") if isinstance(meta.get("trajectory"), dict) else {}
    ch = meta.get("challenge") if isinstance(meta.get("challenge"), dict) else {}
    desc = traj.get("description") or (", ".join(s.get("type", "") for s in traj.get("segments", [])) if traj.get("segments") else "")
    did = rel.replace("/", "__")
    item = {"id": did, "key": rel, "source": src, "sub": sub, "name": parts[-1],
            "group": meta.get("group") or ("ranking" if src == "baseline" else ""), "level": meta.get("level"),
            "desc": desc, "challenge": ch.get("description", ""), "fs": fs, "duration": round(float(t[-1]), 3),
            "motor_hz": [round(float(hz.min()), 1), round(float(hz.max()), 1)],
            "gyro_true_max_dps": round(float(np.abs(gt).max() * RAD2DEG), 1),
            "params": params_of(meta, src), "scores": sc.get(rel, {})}
    data = {"id": did, "fs": fs, "track_hz": fs / step, "track": enc(track), "env_hz": fs / eb, "env": enc(env), "err": enc(err), "best_t": round(best_t, 2),
            "win_len": wl, "wins": wins, "spec": spec, "psd": psd}
    return item, data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=SOURCES, default=SOURCES)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sc = scores()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    catalog, total = [], 0
    for src, rel, f_in, f_tr in datasets(args.only):
        item, data = build_one(src, rel, f_in, f_tr, sc)
        js = f"window.FLIGHTLAB_DATA=window.FLIGHTLAB_DATA||{{}};window.FLIGHTLAB_DATA[{json.dumps(item['id'])}]={json.dumps(data, separators=(',', ':'))};\n"
        (OUT / f"{item['id']}.js").write_text(js, encoding="utf-8")
        total += len(js)
        catalog.append(item)
        print(f"  {rel:55s} {len(js) / 1024:7.0f} KB")
    cat = {"built": date.today().isoformat(), "commit": commit, "methods": METHODS, "datasets": catalog}
    js = f"window.FLIGHTLAB={json.dumps(cat, separators=(',', ':'))};\n"
    (OUT / "catalog.js").write_text(js, encoding="utf-8")
    print(f"[flight lab] {len(catalog)} datasets, {total / 1e6:.1f} MB + catalog {len(js) / 1024:.0f} KB -> {OUT}")


if __name__ == "__main__":
    main()

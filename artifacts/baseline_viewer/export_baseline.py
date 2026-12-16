"""Export the data of the baseline viewer page (artifacts/baseline_viewer/) from the generated datasets and scores.

    python -m src.run_all                                   # scores_B0/B1.csv must exist
    python artifacts/baseline_viewer/export_baseline.py
    python artifacts/build_standalone.py                    # -> artifacts/baseline_viewer.html

Everything on the page is computed here from the real files: data/levels, data/advanced, data/baseline,
artifacts/results/scores_B*.csv. The cut-off sweep uses the repository's own scorer (compute_all_metrics).
"""
import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.algorithm.baseline import B1_FC_HZ, b1_lowpass  # noqa: E402
from src.evaluator.metrics import compute_all_metrics  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
DATA = ROOT / "data"
RESULTS = ROOT / "artifacts" / "results"
DEG = np.degrees(1.0)

MANEUVERS = ["t1_circle", "t2_line_osc", "t3_vertical_osc", "t4_random",
             "e1_lemniscate", "e2_spin_climb", "e3_random", "e4_side_osc"]
LEVEL_DIRS = {"L0": "levels/L0_base", "L1": "levels/L1_motor_spread", "L2": "levels/L2_broadband_resonance"}
CASES = ["light", "medium", "heavy", "medium_alias", "heavy_sat"]
COMMON = ["circle", "demo", "hover", "line"]
LADDER = [  # id, label, folder, parent (for the "what this level adds" diff)
    ("L0", "L0 · baseline", "levels/L0_base", None),
    ("L1", "L1 · motor spread", "levels/L1_motor_spread", "L0"),
    ("L2", "L2 · broadband + resonance", "levels/L2_broadband_resonance", "L1"),
    ("L3", "L3 · sensor errors (= medium)", "advanced/medium", "L2"),
    ("L4a", "L4 · aliasing (medium_alias)", "advanced/medium_alias", "L3"),
    ("L4b", "L4 · saturation (heavy_sat)", "advanced/heavy_sat", "heavy"),
]
GRID_HZ = [30, 40, 50, 60, 70, 80, 100, 120, 150, 200, 250, 300]   # gyro, order 2, scored with the real scorer
WIN_START, WIN_PRE, WIN_LEN = 10.0, 0.5, 1.0                       # s: display window, pre-roll for the JS filter
GYRO_AXIS, ACC_AXIS = 0, 2                                           # gyro x (roll rate), accel z


def b64_i16(x):
    """Quantize to int16 with one scale per series; returns (base64, scale)."""
    x = np.asarray(x, dtype=float)
    scale = float(np.max(np.abs(x))) / 32000 or 1.0
    q = np.round(x / scale).astype("<i2")
    return {"b64": base64.b64encode(q.tobytes()).decode(), "scale": scale}


def b64_u8(x):
    return base64.b64encode(np.asarray(x, dtype=np.uint8).tobytes()).decode()


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p + k + "."))
        else:
            out[p + k] = v
    return out


def load(key):
    inp = np.load(DATA / f"{key}_input.npz", allow_pickle=True)
    tru = np.load(DATA / f"{key}_truth.npz", allow_pickle=True)
    meta = json.loads(str(inp["meta"]))
    return inp, tru, meta


def read_scores():
    rows = {}
    for method in ("B0", "B1"):
        with open(RESULTS / f"scores_{method}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["dataset"] == "BASELINE_AVERAGE":
                    continue
                rows.setdefault(r["dataset"], {}).setdefault(method, {})[r["sensor"]] = {
                    k: (float(r[k]) if r[k] not in ("", "nan", "n/a") else None) for k in ("M0", "M1", "M2_ms", "M3_db")
                } | {"eligible": r["eligible"] or None}
    return rows


def psd_db(x, fs):
    """Welch PSD, 1 Hz bins, 3 axes pooled (sum), in dB."""
    f, p = signal.welch(x, fs, nperseg=int(fs), axis=0)
    return f, 10 * np.log10(p.sum(axis=1) + 1e-14)


PARAMS = {  # meta key -> (label, unit, factor)
    "vib.gyro_amp": ("gyro harmonic amplitude at 200 Hz", "°/s", DEG),
    "vib.acc_amp": ("accel harmonic amplitude at 200 Hz", "m/s²", 1),
    "vib.bb_gyro": ("gyro broadband vibration", "°/s", DEG),
    "vib.bb_acc": ("accel broadband vibration", "m/s²", 1),
    "vib.res_gain": ("140 Hz frame resonance gain (1 = none)", "", 1),
    "gyro.bias_max": ("gyro constant bias (max)", "°/s", DEG),
    "gyro.bias_walk": ("gyro bias drift", "°/s/√s", DEG),
    "acc.bias_max": ("accel constant bias (max)", "m/s²", 1),
    "acc.bias_walk": ("accel bias drift", "m/s²/√s", 1),
    "gyro.full_scale": ("gyro range", "°/s", DEG),
    "acc.full_scale": ("accel range", "m/s²", 1),
    "gyro.odr": ("gyro sample rate", "Hz", 1),
    "acc.odr": ("accel sample rate", "Hz", 1),
    "gyro.lpf_hz": ("gyro on-chip low-pass", "Hz", 1),
    "acc.lpf_hz": ("accel on-chip low-pass", "Hz", 1),
}


def fmt(v, factor):
    if v is None:
        return "none"
    if isinstance(v, float) and np.isinf(v):
        return "unlimited"
    v = v * factor
    return f"{v:.4g}"


def diff(meta_a, meta_b):
    a, b = flat(meta_a["common"]["generator"]), flat(meta_b["common"]["generator"])
    out = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            label, unit, fac = PARAMS.get(k, (k, "", 1))
            out.append({"key": k, "label": label, "unit": unit,
                        "before": fmt(a.get(k), fac), "after": fmt(b.get(k), fac)})
    return out


def export_dataset(key, scores, spec_store):
    inp, tru, meta = load(key)
    fs = float(meta["fs"])
    t = inp["t"]
    gm, am = inp["gyro_meas"], inp["acc_meas"]
    gt, at = tru["gyro_true"], tru["acc_true"]
    gv, av = tru["gyro_vib"], tru["acc_vib"]
    b1 = {"gyro": b1_lowpass(gm, B1_FC_HZ["gyro"], fs), "acc": b1_lowpass(am, B1_FC_HZ["acc"], fs)}

    i0 = int(round((WIN_START - WIN_PRE) * fs))
    n_pre, n_win = int(round(WIN_PRE * fs)), int(round(WIN_LEN * fs))
    sl, sd = slice(i0, i0 + n_pre + n_win), slice(i0 + n_pre, i0 + n_pre + n_win)
    win = {}
    for s, m, tt, vv, ax, k in (("gyro", gm, gt, gv, GYRO_AXIS, DEG), ("acc", am, at, av, ACC_AXIS, 1.0)):
        win[s] = {"meas": b64_i16(m[sl, ax] * k), "true": b64_i16(tt[sd, ax] * k), "vib": b64_i16(vv[sd, ax] * k),
                  "resid": b64_i16((m[sd, ax] - tt[sd, ax] - vv[sd, ax]) * k), "b1": b64_i16(b1[s][sd, ax] * k)}

    psd = {}
    for s, m, tt, k in (("gyro", gm, gt, DEG), ("acc", am, at, 1.0)):
        f, pm = psd_db(m * k, fs)
        _, pt = psd_db(tt * k, fs)
        psd[s] = {"meas": b64_i16(pm), "true": b64_i16(np.maximum(pt, -120)), "df": float(f[1] - f[0]), "n": len(f)}

    nper = 256 if fs >= 2000 else 128
    fsp, tsp, sxx = signal.spectrogram(gm[:, GYRO_AXIS] * DEG, fs, nperseg=nper, noverlap=0, window="hann")
    cols = min(160, sxx.shape[1])
    edges = np.linspace(0, sxx.shape[1], cols + 1).astype(int)
    sxx = np.stack([sxx[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])], 1)
    spec_store[key] = 10 * np.log10(sxx + 1e-14)

    step = int(fs / 20)
    motor = inp["motor_speed"][::step] / 2 / np.pi
    ms = inp["motor_speed"].mean(0)
    p = tru["p"][::step]

    grid = []
    for fc in GRID_HZ:
        sos = signal.butter(2, fc, fs=fs, output="sos")
        y, _ = signal.sosfilt(sos, gm, axis=0, zi=signal.sosfilt_zi(sos)[:, :, None] * gm[0])
        m = compute_all_metrics(y, gt, gm, fs, gyro=True)
        grid.append({"fc": fc, "M1": m["M1"]["value"], "M2": m["M2"]["value"], "M3": m["M3"]["value"]})

    true_rms = float(np.sqrt(np.mean((gt - gt.mean(0)) ** 2)) * DEG)
    traj = meta.get("trajectory", {})
    return {
        "key": key, "name": meta.get("name", key), "fs": fs, "duration": float(t[-1] - t[0]),
        "description": traj.get("description", ""), "group": meta.get("group", "common"),
        "noise_contains": meta.get("noise_contains", ""),
        "motor_hz": [float(motor.min()), float(motor.max())],
        "motor_dev_pct": [float(v) for v in (ms / ms.mean() - 1) * 100],   # mean speed of each motor vs their average
        "gyro_true_rms": true_rms,
        "acc_sat_frac": float(meta.get("summary", {}).get("acc_sat_frac", 0.0)),
        "win": {"t0": WIN_START, "pre": n_pre, "n": n_win, "axis": {"gyro": "x", "acc": "z"}, **win},
        "psd": psd,
        "spec": {"t": [float(tsp[0]), float(tsp[-1])], "fmax": float(fsp[-1]), "rows": sxx.shape[0], "cols": cols},
        "motor": {"dt": step / fs, "series": [b64_i16(motor[:, i]) for i in range(4)]},
        "traj": {"dt": step / fs, "xyz": [b64_i16(p[:, i]) for i in range(3)]},
        "grid": grid,
        "scores": scores.get(key, {}),
    }, b1


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = read_scores()
    keys = ([f"{d}/{m}" for d in LEVEL_DIRS.values() for m in MANEUVERS]
            + [f"advanced/{c}/{m}" for c in CASES for m in MANEUVERS]
            + [f"baseline/{c}" for c in COMMON])
    missing = [k for k in keys if k not in scores]
    if missing:
        sys.exit(f"no scores for {missing[:3]}...; run python -m src.run_all first")

    spec_store, docs = {}, {}
    for k in keys:
        docs[k], b1 = export_dataset(k, scores, spec_store)
        g = next(r for r in docs[k]["grid"] if r["fc"] == 100)
        ref = scores[k]["B1"]["gyro"]
        assert abs(g["M1"] - ref["M1"]) < 1e-9 and abs(g["M3"] - ref["M3_db"]) < 1e-9, (k, g, ref)
        print("exported", k)

    allv = np.concatenate([v.ravel() for v in spec_store.values()])
    lo, hi = np.percentile(allv, [2, 99.8])
    for k, doc in docs.items():
        q = np.clip((spec_store[k] - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        doc["spec"]["img"] = b64_u8(q[::-1].T.ravel())   # column-major per time column, high frequency first
        name = "ds_" + k.replace("/", "__") + ".json"
        (OUT / name).write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")

    metas = {lid: load(f"{folder}/t1_circle")[2] for lid, _, folder, _ in LADDER}
    metas["heavy"] = load("advanced/heavy/t1_circle")[2]
    ladder = []
    for lid, label, folder, parent in LADDER:
        ladder.append({"id": lid, "label": label, "folder": folder, "parent": parent,
                       "diff": diff(metas[parent], metas[lid]) if parent else []})
    case_diff = {c: diff(metas["L3"], load(f"advanced/{c}/t1_circle")[2]) for c in CASES if c != "medium"}

    # checks of the claims made on the slides
    d = {x["id"]: [r["key"] for r in x["diff"]] for x in ladder}
    assert d["L1"] == [], d["L1"]
    assert set(d["L2"]) == {"vib.bb_gyro", "vib.bb_acc", "vib.res_gain"}, d["L2"]
    assert set(d["L3"]) <= {"gyro.bias_max", "gyro.bias_walk", "acc.bias_max", "acc.bias_walk",
                            "gyro.full_scale", "acc.full_scale"}, d["L3"]
    assert d["L4b"] == ["acc.full_scale"], d["L4b"]
    dev = {lid: docs[f"{f}/t1_circle"]["motor_dev_pct"] for lid, _, f, _ in LADDER[:2]}
    print("mean speed of each motor vs average (%):", {k: [round(v, 2) for v in x] for k, x in dev.items()})
    assert max(map(abs, dev["L0"])) < 0.1 < max(map(abs, dev["L1"])), dev

    index = {
        "maneuvers": [{"id": m, "group": "tune" if m.startswith("t") else "eval",
                       "description": docs[f"levels/L0_base/{m}"]["description"]} for m in MANEUVERS],
        "ladder": ladder, "cases": CASES, "case_diff": case_diff, "common": COMMON,
        "grid_hz": GRID_HZ, "b1_fc": B1_FC_HZ, "spec_db": [float(lo), float(hi)],
        "source": "data 0.3.0, interface 0.2.4; scores from artifacts/results/scores_B0.csv and scores_B1.csv",
    }
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.glob("*.json")) / 1e6
    print(f"wrote {len(docs) + 1} files to {OUT} ({size:.1f} MB)")

    # the page filters the window in JavaScript (2nd-order bilinear Butterworth, steady-state start after a
    # pre-roll); check that this matches the real B1 output on the display window
    k = "baseline/line"
    inp, _, meta = load(k)
    fs = float(meta["fs"])
    x = inp["gyro_meas"][int((WIN_START - WIN_PRE) * fs):int((WIN_START + WIN_LEN) * fs), GYRO_AXIS] * DEG
    kk = np.tan(np.pi * 100 / fs)
    nrm = 1 / (1 + np.sqrt(2) * kk + kk * kk)
    b = np.array([kk * kk, 2 * kk * kk, kk * kk]) * nrm
    a = np.array([1, 2 * (kk * kk - 1) * nrm, (1 - np.sqrt(2) * kk + kk * kk) * nrm])
    y, _ = signal.lfilter(b, a, x, zi=signal.lfilter_zi(b, a) * x[0])
    ref = b1_lowpass(inp["gyro_meas"], 100, fs)[int(WIN_START * fs):int((WIN_START + WIN_LEN) * fs), GYRO_AXIS] * DEG
    err = np.max(np.abs(y[int(WIN_PRE * fs):] - ref))
    print(f"JS-style filter vs real B1 on {k}: max |diff| = {err:.2e} °/s (signal rms {np.std(ref):.2f})")


if __name__ == "__main__":
    main()

"""Cost of RPM-Notch on a flight controller, as far as it can be shown without one.

    python -m src.algorithm.runtime_check --out reports/rpm_notch_runtime.md

Writes three things:
1. Operations and memory per sample, counted from the filter structure (not measured on a microcontroller).
2. Python time per sample of the reference implementation (a PC, numpy: an order of magnitude only).
3. float32: the whole method rerun in single precision, written as a microcontroller would run it: filter
   coefficients and states in float32, and the 0.25 s running means as a running sum over a ring buffer
   (add the new sample, subtract the one leaving the window), not as a difference of two long cumulative sums.
   Compared with the float64 reference on COMMON and on the team datasets with the lowest folded notches.

Streaming: the reference implementation takes a whole flight, but every output sample uses past input and RPM only.
tests/test_algorithm.py (test_output_before_k_does_not_depend_on_samples_after_k) checks that the output up to k is
the same when everything after k is changed, so a sample-by-sample run gives the same output up to rounding.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from ..evaluator.metrics import compute_m1, compute_m3
from . import rpm_notch as R

ROOT = Path(__file__).resolve().parents[2]
F32 = np.float32
FLOPS_PER_BIQUAD = 9          # transposed direct form II: 5 multiplications, 4 additions


# ------------------------------------------------------------------ 1. operation and memory count
def cost(fs, p: R.Params = R.DEFAULT, motors=4, axes=3, sensors=2, bytes_per_value=4):
    notches = motors * len(p.orders)
    bp_sections = len(butter(4, [R.M3_BAND_LOW_HZ, min(1000.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos"))
    lp_sections = len(butter(p.lp_order, 100.0, fs=fs, output="sos"))
    biquads = notches + lp_sections + lp_sections + 3 * bp_sections   # notches, LP branch, B1 reference, 3 band-passes
    window = int(round(p.window_s * fs))
    running = 4                                                      # hn², hl², hn·hl, hr²
    per_sensor = {
        "biquads per axis": biquads,
        "flops per axis (biquads)": biquads * FLOPS_PER_BIQUAD,
        "flops per axis (powers, alpha, blend), estimate": running * 3 + 12,   # products, running sums, root, blend
    }
    flops_sample = sensors * axes * (per_sensor["flops per axis (biquads)"] + per_sensor["flops per axis (powers, alpha, blend), estimate"])
    state_values = sensors * axes * (2 * biquads + running)           # 2 states per biquad, 4 running sums
    ring_values = sensors * axes * running * window
    block = max(1, int(round(p.block_s * fs)))
    return {"fs": fs, "notches": notches, "band-pass sections": bp_sections, **per_sensor,
            "flops per sample (2 sensors x 3 axes)": flops_sample,
            "Mflop/s (without coefficient updates)": flops_sample * fs / 1e6,
            "notch coefficient updates per second (one cos and one tan each)": notches * fs / block,   # one cos + one tan per notch and block
            "filter state (bytes)": state_values * bytes_per_value,
            "ring buffers (bytes)": ring_values * bytes_per_value,
            "window (samples)": window}


# ------------------------------------------------------------------ 3. float32 version
def _sos32(sos):
    return np.asarray(sos, dtype=F32)


def notch_stage32(x, f_motor, fs, p=R.DEFAULT):
    x = np.asarray(x, dtype=F32)
    block = max(1, int(round(p.block_s * fs)))
    n_sec = f_motor.shape[1] * len(p.orders)
    sos = np.tile(R.PASS, (n_sec, 1)).astype(F32)
    zi = np.zeros((n_sec, 2, x.shape[1]), dtype=F32)
    steady_prev = np.zeros((n_sec, 2), dtype=F32)
    y = np.empty_like(x)
    for s0 in range(0, len(x), block):
        fa, bw, on = R.notch_plan(f_motor[s0], fs, p)       # coefficients designed in float64, stored in float32
        sos[on] = _sos32(R.notch_sos(fa[on], bw[on], fs))
        sos[~on] = R.PASS
        steady = R.dc_steady_state(sos).astype(F32)
        zi += ((steady - steady_prev)[:, :, None] * x[max(s0 - 1, 0)][None, None, :]).astype(F32)
        steady_prev = steady
        y[s0:s0 + block], zi = sosfilt(sos, x[s0:s0 + block], axis=0, zi=zi)
        zi = zi.astype(F32)
    return y


def lowpass32(x, fc, fs, order=2, btype="lowpass"):
    sos = _sos32(butter(order, fc, btype=btype, fs=fs, output="sos"))
    zi = (sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]).astype(F32)
    return sosfilt(sos, x, axis=0, zi=zi)[0].astype(F32)


def running_mean32(e, width):
    """Running sum over a ring buffer in float32: s += e[n] - e[n - width], as on a microcontroller."""
    e = np.asarray(e, dtype=F32)
    out = np.empty_like(e)
    s = np.zeros(e.shape[1], dtype=F32)
    for n in range(len(e)):
        s += e[n]
        if n >= width:
            s -= e[n - width]
        out[n] = s / F32(min(n + 1, width))
    return out


def filter_sensor32(x, f_motor, fs, sensor, p=R.DEFAULT):
    x = np.asarray(x, dtype=F32)
    yn = notch_stage32(x, f_motor, fs, p)
    fc = p.lp_fc_gyro if sensor == "gyro" else p.lp_fc_acc
    yl = lowpass32(yn, fc, fs, p.lp_order)
    ref = lowpass32(x, R.B1_FC_HZ[sensor], fs, R.B1_ORDER)
    high = min(1000.0, 0.45 * fs)
    hn, hl, hr = (lowpass32(s, [R.M3_BAND_LOW_HZ, high], fs, 4, "bandpass") for s in (yn, yl, ref))
    width = max(1, int(round(p.window_s * fs)))
    snn, sll, snl = running_mean32(hn * hn, width), running_mean32(hl * hl, width), running_mean32(hn * hl, width)
    target = F32(10 ** (-p.margin_db / 10)) * running_mean32(hr * hr, width)
    a = np.maximum(snn - 2 * snl + sll, F32(0))
    b, c = snn - snl, snn - target
    disc = b * b - a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        root = (b - np.sqrt(np.maximum(disc, F32(0)))) / a
    alpha = np.clip(np.nan_to_num(np.where(c <= 0, F32(0), np.where((disc >= 0) & (a > 0), root, F32(1))), nan=1.0), 0, 1)
    return (yn + alpha.astype(F32) * (yl - yn)).astype(F32)


def load(stem, sensor="gyro"):
    with np.load(f"{stem}_input.npz") as zi, np.load(f"{stem}_truth.npz") as zt:
        fs = float(json.loads(str(zi["meta"]))["fs"])
        return fs, zi[f"{sensor}_meas"].copy(), zt[f"{sensor}_true"].copy(), zi["motor_speed"].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    L = ["# RPM-Notch: cost on a flight controller and float32", "",
         "Generated by `python -m src.algorithm.runtime_check`. Counted and simulated on a PC; "
         "**nothing here was measured on a microcontroller.**", "",
         "## 1. Operations and memory (gyro + accelerometer, 3 axes each, 4 motors)", "",
         "| | fs = 2 kHz | fs = 1 kHz |", "|---|---|---|"]
    c2, c1 = cost(2000.0), cost(1000.0)
    for k in c2:
        if k == "fs":
            continue
        fmt = (lambda v: f"{v:.2f}") if k.startswith("Mflop/s") else (lambda v: f"{v:,.0f}")
        L.append(f"| {k} | {fmt(c2[k])} | {fmt(c1[k])} |")
    L += ["", "The band-pass filters of the running decision (3 signals x 4 sections) cost as much as the 12 notches. "
          "The ring buffers of the 0.25 s window dominate the memory; an exponential average instead of the "
          "rectangular window would need 4 values per axis, but changes the decision (not tested).", ""]

    stems = [ROOT / "data/baseline" / n for n in ("circle", "demo", "hover", "line")]
    stems += [ROOT / "data/advanced/medium_alias" / n for n in ("e4_side_osc", "t1_circle")]
    stems += [ROOT / "data/advanced/heavy" / "e1_lemniscate"]
    L += ["## 2. Python time of the reference implementation", "",
          "| dataset | samples | s per gyro run | µs per sample (3 axes) |", "|---|---|---|---|"]
    rows32 = []
    for stem in stems:
        fs, x, truth, speed = load(stem)
        name = str(stem.relative_to(ROOT / "data")).replace("\\", "/")
        f_motor = R.rpm_hz(speed, fs)
        t0 = time.perf_counter()
        y64 = R.filter_sensor(x, f_motor, fs, "gyro")
        dt = time.perf_counter() - t0
        L.append(f"| {name} | {len(x)} | {dt:.2f} | {dt / len(x) * 1e6:.1f} |")
        for sensor in ("gyro", "acc"):
            if sensor == "acc":
                fs, x, truth, speed = load(stem, "acc")
                y64 = R.filter_sensor(x, f_motor, fs, "acc")
            y32 = filter_sensor32(x, f_motor, fs, sensor)
            g = sensor == "gyro"
            m1_64, m1_32 = (compute_m1(y, truth, fs, gyro=g)["value"] for y in (y64, y32.astype(float)))
            m3_64, m3_32 = (compute_m3(y, x, fs)["value"] for y in (y64, y32.astype(float)))
            rows32.append(f"| {name} | {sensor} | {np.max(np.abs(y32 - y64)):.2e} | {m1_64:.5f} | {m1_32:.5f} | "
                          f"{m3_64:.3f} | {m3_32:.3f} |")
    L += ["", "numpy on a PC, loop over 2 ms blocks; the time is dominated by Python, not by arithmetic.", "",
          "## 3. float32 against float64", "",
          "| dataset | sensor | max abs difference (°/s, m/s²) | M1 float64 | M1 float32 | M3 float64 (dB) | "
          "M3 float32 (dB) |", "|---|---|---|---|---|---|---|"] + rows32
    L += ["", "medium_alias (1 kHz) has the lowest folded notches (down to 30 Hz, poles closest to the unit circle). "
          "The accelerometer carries gravity (9.81 m/s²), which the state correction of every coefficient change "
          "multiplies.", ""]
    text = "\n".join(L)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

"""RPM-Notch: notch filters that follow the motor speed, then a causal running low-pass decision.

    python -m src.algorithm.run --method rpm_notch          --data data/baseline --out submissions/RPM-Notch
    python -m src.algorithm.run --method rpm_notch_degraded --data data/baseline --out submissions/RPM-Notch-degraded

Stage 1, notches (per axis, the same for gyro and accel):
    every block of `block_s`, for each motor m and harmonic k, a 2nd-order notch at k * f_m, where f_m is the
    motor speed in Hz averaged over the last `rpm_avg_s`. A frequency above fs/2 is folded back to where its
    alias lands. Notches of a motor whose speed is below `rpm_min_hz` or not finite are switched off for that
    block only (motors idle, missing samples); a notch that would land below `notch_min_hz` (in the motion
    band) is skipped.
Stage 2, running low-pass decision (per axis):
    the notched signal y_n and the same signal through the B1 low-pass, y_l = LP(y_n), are blended:
        y = (1 - alpha) * y_n + alpha * y_l
    alpha is the smallest value in [0, 1] for which the residual vibration of y over the last `window_s`
    (power in the M3 band, 100 Hz .. min(1000, 0.45 fs)) is at most `margin_db` below that of B1 run on the
    raw input over the same window. Where the notches already beat B1 (lines only, COMMON), alpha = 0 and the
    output is the notched signal; where broadband vibration is left, alpha rises just enough.
    alpha = 1 gives notches + B1. With fixed notches that has no more vibration than B1; with notches that switch
    off and on it can have more, and the internal estimate is not the evaluator's Welch PSD: the gate is aimed at,
    not guaranteed (counterexamples in docs/algorithm.md section 7 and tests/test_rpm_notch.py). Without any
    valid RPM the notches are off and the output is a blend of the raw input and B1, close to B1's vibration
    (at or under it in our tests, not proven).
    notch_min_hz (30 Hz) is inside the 0-80 Hz motion band: motion at a folded harmonic there is removed too.

Everything is causal: sample n of the output uses input and RPM samples up to n only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from .baseline import B1_FC_HZ, B1_ORDER

PASS = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])        # biquad that passes its input unchanged
M3_BAND_LOW_HZ = 100.0                                 # same band as M3 (interface §5)


@dataclass(frozen=True)
class Params:
    orders: tuple = (1, 2, 3)      # motor harmonics to notch
    q: float = 12.0                # notch quality factor: bandwidth = (notch frequency after folding) / q
    rpm_avg_s: float = 0.002       # moving average of the motor speed
    block_s: float = 0.002         # notch coefficients are updated once per block
    rpm_min_hz: float = 20.0       # below this a motor counts as stopped: its notches are off in that block
    notch_min_hz: float = 30.0     # a (folded) notch below this would cut the motion: skipped
    lp_order: int = B1_ORDER       # low-pass branch of stage 2 (default: the B1 filter itself)
    lp_fc_gyro: float = B1_FC_HZ["gyro"]
    lp_fc_acc: float = B1_FC_HZ["acc"]
    window_s: float = 0.25         # window of the running power estimates
    margin_db: float = 1.0         # target: this many dB below B1 in the window


DEFAULT = Params()


def rpm_hz(motor_speed, fs, p: Params = DEFAULT):
    """Motor speed in Hz, causal moving average over the last `rpm_avg_s`; NaN where the window has no finite sample."""
    f = np.asarray(motor_speed, dtype=float) / (2 * np.pi)
    if f.ndim != 2:
        raise ValueError(f"motor_speed must have shape (N, motors), got {f.shape}")
    ok = np.isfinite(f)
    length = max(1, int(round(p.rpm_avg_s * fs)))
    zeros = np.zeros((1, f.shape[1]))
    csum = np.vstack([zeros, np.cumsum(np.where(ok, f, 0.0), axis=0)])
    ccount = np.vstack([zeros, np.cumsum(ok, axis=0)])
    i = np.arange(1, len(f) + 1)
    j = np.maximum(i - length, 0)
    total, count = csum[i] - csum[j], ccount[i] - ccount[j]
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = total / count
    avg[count == 0] = np.nan
    return avg


def fold(f, fs):
    """Frequency where a sinusoid at f appears after sampling at fs (0 .. fs/2)."""
    return np.abs(f - fs * np.round(f / fs))


def notch_sos(f0, bw, fs):
    """2nd-order notch at f0 with -3 dB bandwidth bw (same design as scipy.signal.iirnotch), one row per notch."""
    w0 = 2 * np.pi * np.asarray(f0, dtype=float) / fs
    beta = np.tan(np.pi * np.asarray(bw, dtype=float) / fs)
    g = 1.0 / (1.0 + beta)
    c = np.cos(w0)
    one = np.ones_like(w0)
    return np.stack([g, -2 * g * c, g, one, -2 * g * c, 2 * g - 1], axis=-1)


def notch_plan(f_motor, fs, p: Params = DEFAULT):
    """Notch frequencies, bandwidths and on/off flags for one block. f_motor: (motors,) in Hz (NaN allowed)."""
    orders = np.asarray(p.orders, dtype=float)
    valid = np.isfinite(f_motor) & (f_motor >= p.rpm_min_hz)
    fk = np.where(valid, f_motor, 0.0)[:, None] * orders[None, :]     # (motors, harmonics), unfolded
    fa = fold(fk, fs)
    on = valid[:, None] & (fa >= p.notch_min_hz) & (fa <= 0.49 * fs)
    bw = fa / p.q        # Q of the folded notch: a wide notch at a low folded frequency would add delay
    return fa.ravel(), bw.ravel(), on.ravel()


def notch_stage(x, f_motor, fs, p: Params = DEFAULT, return_count=False):
    """Stage 1: cascade of notches at the motor harmonics, coefficients updated every block.

    x: (N, axes). f_motor: (N, motors) smoothed motor speed in Hz, see rpm_hz().
    Block b uses f_motor at its first sample only, so the output never depends on a later RPM sample.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    block = max(1, int(round(p.block_s * fs)))
    n_sec = f_motor.shape[1] * len(p.orders)
    sos = np.tile(PASS, (n_sec, 1))
    zi = np.zeros((n_sec, 2, x.shape[1]))
    steady_prev = np.zeros((n_sec, 2))
    y = np.empty_like(x)
    count = np.zeros(n, dtype=np.int16)
    for s0 in range(0, n, block):
        fa, bw, on = notch_plan(f_motor[s0], fs, p)
        sos[on] = notch_sos(fa[on], bw[on], fs)
        sos[~on] = PASS
        # sosfilt keeps its state in transposed direct form II, where the state for a constant input depends on
        # the coefficients. Moving each section's state by (new - old steady state) x the current input level
        # keeps the slow part (gravity, motion) consistent when the coefficients change, as direct form I would;
        # otherwise the mismatch rings in the narrow notch. At s0 = 0 this starts every notch in steady state.
        steady = dc_steady_state(sos)
        level = x[max(s0 - 1, 0)]
        zi += (steady - steady_prev)[:, :, None] * level[None, None, :]
        steady_prev = steady
        y[s0:s0 + block], zi = sosfilt(sos, x[s0:s0 + block], axis=0, zi=zi)
        count[s0:s0 + block] = on.sum()
    return (y, count) if return_count else y


def dc_steady_state(sos):
    """State of each section (transposed direct form II, as sosfilt) for a constant input of 1.

    Every section here has DC gain 1 (notch or pass), so its output is also 1:
    z1 = b2 - a2,  z0 = (b1 - a1) + z1.
    """
    z1 = sos[:, 2] - sos[:, 5]
    return np.stack([sos[:, 1] - sos[:, 4] + z1, z1], axis=1)


def _lowpass(x, fc, fs, order=2, btype="lowpass"):
    """Causal Butterworth, started in the steady state of the first sample (as B1)."""
    sos = butter(order, fc, btype=btype, fs=fs, output="sos")
    zi = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
    return sosfilt(sos, x, axis=0, zi=zi)[0]


def _running_mean(e, width):
    """Mean of e over the last `width` samples (fewer at the start), per column. Causal."""
    c = np.cumsum(e, axis=0)
    out = c.copy()
    out[width:] -= c[:-width]
    count = np.minimum(np.arange(1, len(e) + 1), width)[:, None]
    return out / count


def blend_alpha(yn, yl, ref, fs, p: Params = DEFAULT):
    """Stage 2 weight alpha (N, axes): smallest alpha with band power of the blend <= margin * band power of ref."""
    high = min(1000.0, 0.45 * fs)
    # band-pass started in its steady state for the first sample, so a DC level (gravity) is not seen as a step
    hn, hl, hr = (_lowpass(s, [M3_BAND_LOW_HZ, high], fs, 4, "bandpass") for s in (yn, yl, ref))
    width = max(1, int(round(p.window_s * fs)))
    snn = _running_mean(hn * hn, width)
    sll = _running_mean(hl * hl, width)
    snl = _running_mean(hn * hl, width)
    target = 10 ** (-p.margin_db / 10) * _running_mean(hr * hr, width)
    # P(alpha) = snn - 2 alpha (snn - snl) + alpha^2 (snn - 2 snl + sll); solve P(alpha) = target
    a = np.maximum(snn - 2 * snl + sll, 0.0)
    b = snn - snl
    c = snn - target
    disc = b * b - a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        root = (b - np.sqrt(np.maximum(disc, 0.0))) / a
    alpha = np.where(c <= 0, 0.0, np.where((disc >= 0) & (a > 0), root, 1.0))
    return np.clip(np.nan_to_num(alpha, nan=1.0), 0.0, 1.0)


def filter_sensor(x, f_motor, fs, sensor, p: Params = DEFAULT, details=False):
    """RPM-Notch for one sensor. x: (N, 3); f_motor: (N, motors) in Hz from rpm_hz(); sensor: 'gyro' or 'acc'."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError(f"expected a non-empty (N, axes) array, got shape {x.shape}")
    yn, count = notch_stage(x, f_motor, fs, p, return_count=True)
    fc = p.lp_fc_gyro if sensor == "gyro" else p.lp_fc_acc
    yl = _lowpass(yn, fc, fs, p.lp_order)
    ref = _lowpass(x, B1_FC_HZ[sensor], fs, B1_ORDER)       # B1 on the raw input: the reference to beat
    alpha = blend_alpha(yn, yl, ref, fs, p)
    y = yn + alpha * (yl - yn)
    if details:
        return y, {"notched": yn, "lowpassed": yl, "alpha": alpha, "notches_on": count}
    return y


def degrade_rpm(motor_speed, fs):
    """Degraded RPM of interface rule 5: delay round(0.002 fs) samples, 1 % Gaussian noise, rng seed 0."""
    w = np.asarray(motor_speed, dtype=float)
    d = int(round(0.002 * fs))
    delayed = np.vstack([np.repeat(w[:1], d, axis=0), w[:len(w) - d]]) if d else w.copy()
    noise = np.random.default_rng(0).standard_normal(w.shape)
    return delayed * (1 + 0.01 * noise)


def _motor_hz(inp, fs, p):
    speed = inp.get("motor_speed")
    if speed is None:                                     # no RPM at all: stage 1 is off, stage 2 alone
        return np.full((len(inp["gyro_meas"]), 1), np.nan)
    return rpm_hz(speed, fs, p)


def run_rpm_notch(inp, p: Params = DEFAULT):
    fs = float(inp["meta"]["fs"])
    f_motor = _motor_hz(inp, fs, p)
    return {"gyro_filt": filter_sensor(inp["gyro_meas"], f_motor, fs, "gyro", p),
            "acc_filt": filter_sensor(inp["acc_meas"], f_motor, fs, "acc", p)}


def run_rpm_notch_degraded(inp, p: Params = DEFAULT):
    """Same method with the degraded RPM of interface rule 5 (reported next to the main run, not ranked)."""
    fs = float(inp["meta"]["fs"])
    if inp.get("motor_speed") is None:                   # nothing to degrade
        return run_rpm_notch(inp, p)
    return run_rpm_notch({**inp, "motor_speed": degrade_rpm(inp["motor_speed"], fs)}, p)


# key -> (method_name written to the output meta, uses_rpm, function)
METHODS = {
    "rpm_notch": ("RPM-Notch", True, run_rpm_notch),
    "rpm_notch_degraded": ("RPM-Notch-degraded", True, run_rpm_notch_degraded),
}

"""Shared evaluation metrics for causal IMU filters.

Signals use shape (samples, axes). Input data is in SI units; M1 is reported
in degrees/second for gyro and m/s^2 for accelerometer, M2 in milliseconds,
and M3 in dB relative to the measured input's power in the vibration band.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt, welch

LP80_ORDER = 4
EDGE_S = 0.5      # seconds discarded at each end (filter start-up and LP80 edge effect)
# Interface 0.2.4: M2 is undefined (n/a) when the true motion is too small for a delay to be measured.
# RMS of LP80(true) after the edge cut and mean removal, pooled over the 3 axes, in SI units.
M2_MIN_MOTION = {"gyro": np.deg2rad(0.5), "acc": 0.02}


def _signals(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    result = tuple(np.asarray(a, dtype=np.float64) for a in arrays)
    if any(a.ndim != 2 or a.shape[1] != 3 for a in result):
        raise ValueError("signals must have shape (N, 3)")
    if len({a.shape for a in result}) != 1:
        raise ValueError("signals must have identical shapes")
    if any(not np.isfinite(a).all() for a in result):
        raise ValueError("signals contain NaN or infinite values")
    if result[0].shape[0] < 2:
        raise ValueError("signals must contain at least two samples")
    return result


def lowpass_error(error: np.ndarray, fs: float, cutoff_hz: float = 80.0) -> np.ndarray:
    """LP80 of interface 0.2.4 §5: 4th-order Butterworth, 80 Hz, zero-phase (sosfiltfilt), whole recording.

    Scoring only, never inside an algorithm. Zero-phase means LP80 itself adds no delay, so M2 measures
    the delay of the filter under test alone.
    """
    if fs <= 0 or cutoff_hz <= 0 or cutoff_hz >= fs / 2:
        raise ValueError("LP80 cutoff must be between 0 and Nyquist")
    sos = butter(LP80_ORDER, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, error, axis=0)


def compute_m0(filtered: np.ndarray, truth: np.ndarray, fs: float, *, gyro: bool = False) -> dict:
    """Signed mean error per axis after the transient trim, before demeaning."""
    filtered, truth = _signals(filtered, truth)
    if fs <= 0:
        raise ValueError("fs must be positive")
    err = filtered - truth
    trim = int(round(EDGE_S * fs))
    if len(err) - 2 * trim < 1:
        raise ValueError("signal is too short: M0 needs at least 1 s plus 1 sample")
    err = err[trim:-trim] if trim else err
    scale = 180.0 / np.pi if gyro else 1.0
    per_axis = np.mean(err, axis=0) * scale
    return {"value": float(np.mean(per_axis)), "per_axis": per_axis.tolist()}


def compute_m1(filtered: np.ndarray, truth: np.ndarray, fs: float, *, gyro: bool = False) -> dict:
    """LP80 the full error, trim 0.5 s at each end, demean per axis, then pool RMS."""
    filtered, truth = _signals(filtered, truth)
    err = lowpass_error(filtered - truth, fs)
    skip = int(round(EDGE_S * fs))
    if len(err) - 2 * skip < 2:
        raise ValueError("signal is too short: M1 needs 1 s plus 2 samples")
    err = err[skip:-skip] if skip else err
    err = err - np.mean(err, axis=0, keepdims=True)
    scale = 180.0 / np.pi if gyro else 1.0
    per_axis = np.sqrt(np.mean(err**2, axis=0)) * scale
    return {"value": float(np.sqrt(np.mean(err**2)) * scale),
            "per_axis": per_axis.tolist()}


def _lag_error(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled RMS for a candidate lag; positive lag means output a lags b."""
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compute_m2(filtered: np.ndarray, truth: np.ndarray, fs: float, *,
               min_motion: float | None = None) -> dict:
    """Estimate delay over 0..20 ms on LP80 signals, with parabolic refinement.

    With min_motion (interface 0.2.4), M2 is n/a (value None) when the RMS of LP80(true), after the edge cut
    and mean removal and pooled over 3 axes, is below it:
    without motion every shift fits equally well and the delay is not measurable.
    """
    filtered, truth = _signals(filtered, truth)
    if fs <= 0:
        raise ValueError("fs must be positive")
    a = lowpass_error(filtered, fs)
    b = lowpass_error(truth, fs)
    # Same edge cut as M1, at both ends: start-up of the filter under test and the LP80 edge effect.
    skip = int(round(EDGE_S * fs))
    if len(a) - 2 * skip <= int(np.floor(0.020 * fs)) + 1:
        raise ValueError("signal is too short: M2 needs 1 s plus the 20 ms search range")
    a, b = (a[skip:-skip], b[skip:-skip]) if skip else (a, b)
    if min_motion is not None:
        motion = float(np.sqrt(np.mean((b - np.mean(b, axis=0, keepdims=True)) ** 2)))
        if motion < min_motion:
            return {"value": None, "lag_samples": None, "integer_lag_samples": None,
                    "true_motion_rms": motion, "reason": "true motion below the M2 threshold"}
    max_lag = int(np.floor(0.020 * fs))
    scores = []
    for lag in range(max_lag + 1):
        if lag:
            aa, bb = a[lag:], b[:-lag]
        else:
            aa, bb = a, b
        scores.append(_lag_error(aa, bb))
    idx = int(np.argmin(scores))
    frac = 0.0
    if 0 < idx < len(scores) - 1:
        left, center, right = scores[idx - 1:idx + 2]
        denom = left - 2.0 * center + right
        if np.isfinite(denom) and abs(denom) > 1e-15:
            frac = float(np.clip(0.5 * (left - right) / denom, -1.0, 1.0))
    lag_samples = max(0.0, idx + frac)
    return {"value": float(lag_samples * 1000.0 / fs),
            "lag_samples": float(lag_samples), "integer_lag_samples": idx}


def band_power(signal: np.ndarray, fs: float) -> tuple[float, tuple[float, float]]:
    """Welch power pooled across axes in the plan's vibration-frequency band."""
    signal, = _signals(signal)
    if fs <= 0:
        raise ValueError("fs must be positive")
    low_hz = 100.0
    high_hz = min(1000.0, 0.9 * fs / 2.0)
    if high_hz <= low_hz:
        raise ValueError(f"sampling rate {fs:g} Hz has no M3 band above 100 Hz")
    nperseg = min(len(signal), max(8, int(round(fs))))
    freq, psd = welch(signal, fs=fs, axis=0, nperseg=nperseg, detrend="constant")
    band = (freq >= low_hz) & (freq <= high_hz)
    if not np.any(band):
        raise ValueError("no Welch frequency bins fall inside the M3 band")
    # Integrate each axis PSD over frequency, then pool axis powers.
    power = float(np.sum(trapezoid(psd[band], freq[band], axis=0)))
    return power, (low_hz, high_hz)


def compute_m3(filtered: np.ndarray, measured: np.ndarray, fs: float) -> dict:
    """Output vibration-band power relative to measured input, in dB."""
    filtered, measured = _signals(filtered, measured)
    out_power, band = band_power(filtered, fs)
    in_power, _ = band_power(measured, fs)
    if in_power <= 0:
        raise ValueError("input has zero power in the M3 band")
    # A tiny positive floor makes an exactly zero output finite and CSV-safe.
    ratio = max(out_power / in_power, np.finfo(float).tiny)
    return {"value": float(10.0 * np.log10(ratio)),
            "band_hz": [float(band[0]), float(band[1])],
            "output_power": out_power, "input_power": in_power}


def butterworth_b1(measured: np.ndarray, fs: float, sensor: str) -> np.ndarray:
    """Recreate the fixed B1 reference for eligibility comparisons."""
    measured, = _signals(measured)
    cutoff = {"gyro": 100.0, "acc": 50.0}[sensor]
    if cutoff >= fs / 2:
        raise ValueError(f"B1 cutoff {cutoff:g} Hz is not below Nyquist for fs={fs:g}")
    sos = butter(2, cutoff, btype="lowpass", fs=fs, output="sos")
    zi = sosfilt_zi(sos)[:, :, None] * measured[0][None, None, :]
    out, _ = sosfilt(sos, measured, axis=0, zi=zi)
    return out


def compute_all_metrics(filtered: np.ndarray, truth: np.ndarray,
                        measured: np.ndarray, fs: float, *, gyro: bool = False) -> dict:
    filtered, truth, measured = _signals(filtered, truth, measured)
    return {"M0": compute_m0(filtered, truth, fs, gyro=gyro),
            "M1": compute_m1(filtered, truth, fs, gyro=gyro),
            "M2": compute_m2(filtered, truth, fs,
                             min_motion=M2_MIN_MOTION["gyro" if gyro else "acc"]),
            "M3": compute_m3(filtered, measured, fs)}


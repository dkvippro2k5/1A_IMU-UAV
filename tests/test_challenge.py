"""Tests of the challenge data 0.4.0 (src/data_generator/challenge.py and the drifting resonance in generator.py)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_generator.challenge import CASES, TELEMETRY, build, esc_telemetry
from src.data_generator.generator import VIB, frame_resonance

FS_SIM = 12000.0


def _peak(x, fs, lo=60, hi=400):
    f, p = signal.welch(x, fs, nperseg=4096)
    m = (f >= lo) & (f <= hi)
    return f[m][np.argmax(p[m])]


def test_fixed_resonance_unchanged_when_drift_is_zero():
    """Data 0.3.0 must be reproducible: drift 0 gives exactly the former fixed resonance."""
    x = np.random.default_rng(0).standard_normal((24000, 3))
    spec = VIB["medium"]
    b, a = signal.iirpeak(spec.res_hz, spec.res_q, fs=FS_SIM)
    assert np.array_equal(frame_resonance(x, spec, FS_SIM), x + (spec.res_gain - 1) * signal.lfilter(b, a, x, axis=0))


def test_drifting_resonance_moves_with_time():
    spec = replace(VIB["medium"], res_hz=170.0, res_drift_hz=50.0, res_drift_period_s=20.0)
    x = np.random.default_rng(1).standard_normal((int(20 * FS_SIM), 1))
    y = frame_resonance(x, spec, FS_SIM)[:, 0]
    win = int(1.0 * FS_SIM)
    at = lambda t0: _peak(y[int(t0 * FS_SIM):int(t0 * FS_SIM) + win], FS_SIM)
    assert abs(at(4.5) - 220) < 15          # sin peak at t = 5 s
    assert abs(at(14.5) - 120) < 15         # sin trough at t = 15 s


def test_esc_telemetry_delay_hold_noise_and_dropouts():
    fs, n = 2000.0, 20000
    motor = np.tile(np.linspace(1000, 2000, n)[:, None], (1, 4))
    out, drops = esc_telemetry(motor, fs, TELEMETRY, seed=3)
    again, _ = esc_telemetry(motor, fs, TELEMETRY, seed=3)
    assert np.array_equal(out, again)
    assert len(drops) == TELEMETRY["dropouts"]
    zero = np.all(out == 0, axis=1)
    assert zero.sum() == TELEMETRY["dropouts"] * int(TELEMETRY["dropout_s"] * fs)
    hold = int(fs / TELEMETRY["rate_hz"])
    live = ~zero
    # held between updates: constant within each 10 ms update period
    seg = out[:hold * (n // hold)].reshape(-1, hold, 4)
    ok = live[:hold * (n // hold)].reshape(-1, hold).all(axis=1)
    assert np.all(np.ptp(seg[ok], axis=1) == 0)
    # late by the delay: at an update instant it reports the true speed of delay_s earlier, within the noise
    k = 5000
    lag = int(TELEMETRY["delay_s"] * fs)
    assert abs(out[k, 0] / motor[k - lag, 0] - 1) < 5 * TELEMETRY["noise_frac"]


def test_rpm_telemetry_case_keeps_the_format_and_the_true_speed():
    inp, truth, meta = build("rpm_telemetry", "t1_circle")
    assert set(inp) == {"t", "gyro_meas", "acc_meas", "motor_speed"}
    assert "motor_speed_true" in truth and truth["motor_speed_true"].shape == inp["motor_speed"].shape
    assert np.any(inp["motor_speed"] == 0) and np.all(truth["motor_speed_true"] > 0)
    for s in ("gyro", "acc"):
        assert np.allclose(inp[f"{s}_meas"], truth[f"{s}_true"] + truth[f"{s}_vib"] + truth[f"{s}_noise"])
    assert meta["version"].endswith("0.4.0") and meta["challenge"]["case"] == "rpm_telemetry"
    assert set(CASES) == {"rpm_telemetry", "resonance_drift"}

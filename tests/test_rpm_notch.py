"""Tests of the team algorithm RPM-Notch (src/algorithm/rpm_notch.py).

Causality of every method, including the RPM input, is tested in test_algorithm.py. Here:
(a) the notches remove the motor lines and follow the RPM, with frequency folding;
(b) C2: notches are switched off only in the blocks where a motor is stopped or its RPM is missing;
(c) C1: the running decision adds low-pass only when the notches alone leave more vibration than B1,
    and stays under B1 on these signals, also without any RPM;
(d) the degraded RPM follows interface rule 5; the runner writes the method meta;
(e) known limits (docs/algorithm.md section 7): two counterexamples, kept so that the docs do not promise
    more than the method does. If a change of the method makes one of them fail, update section 7.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithm.baseline import B1_FC_HZ, b1_lowpass
from src.algorithm.rpm_notch import (DEFAULT, Params, degrade_rpm, filter_sensor, fold, notch_plan,
                                     notch_stage, rpm_hz, run_rpm_notch)
from src.algorithm.run import run
from src.evaluator.metrics import compute_m3

FS = 2000.0
MOTORS_HZ = (150.0, 157.0, 163.0, 171.0)


def lines(n, fs, motors_hz, orders=(1, 2, 3), amp=(1.0, 0.5, 0.3)):
    """Vibration lines at the motor harmonics, a different phase on each axis."""
    t = np.arange(n) / fs
    x = np.zeros((n, 3))
    for m, f in enumerate(motors_hz):
        for k, a in zip(orders, amp):
            x += a * np.sin(2 * np.pi * k * f * t[:, None] + np.array([0.3, 1.1, 2.0]) * (m + k))
    return x


def speed(n, motors_hz):
    return np.tile(2 * np.pi * np.asarray(motors_hz), (n, 1))


def tail_power(x, start):
    return float(np.mean(x[start:] ** 2))


# ------------------------------------------------------------------ (a) notches
def test_fold_maps_a_frequency_to_its_alias():
    np.testing.assert_allclose(fold(np.array([100.0, 600.0, 900.0, 1200.0, 1000.0]), 1000.0),
                               [100.0, 400.0, 100.0, 200.0, 0.0])


def test_notches_remove_the_motor_lines():
    n = 8000
    x = lines(n, FS, MOTORS_HZ)
    y = notch_stage(x, rpm_hz(speed(n, MOTORS_HZ), FS), FS)
    assert 10 * np.log10(tail_power(y, 4000) / tail_power(x, 4000)) < -40


def test_notches_follow_a_changing_rpm():
    """Motor speed ramps 120 -> 240 Hz; the phase is the integral of the speed, as in the generator."""
    n = int(4 * FS)
    f = np.linspace(120.0, 240.0, n)[:, None] * np.array([1.0, 1.03, 0.98, 1.05])
    phase = 2 * np.pi * np.cumsum(f, axis=0) / FS
    x = sum(np.sin(k * phase) @ np.ones((4, 3)) * a for k, a in ((1, 1.0), (2, 0.5), (3, 0.3)))
    y = notch_stage(x, rpm_hz(2 * np.pi * f, FS), FS)
    assert 10 * np.log10(tail_power(y, 2000) / tail_power(x, 2000)) < -30


def test_folded_harmonics_are_notched_at_1khz():
    """fs = 1 kHz without anti-alias filter: the 3rd harmonic of 200 Hz (600 Hz) appears at 400 Hz."""
    fs, n = 1000.0, 4000
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 400.0 * t)[:, None] * np.ones(3)       # the alias of 3 x 200 Hz
    p = Params(orders=(3,))
    y = notch_stage(x, rpm_hz(speed(n, (200.0,)), fs, p), fs, p)
    assert 10 * np.log10(tail_power(y, 2000) / tail_power(x, 2000)) < -40


def test_a_notch_that_would_land_in_the_motion_band_is_skipped():
    # 2 x 510 Hz = 1020 Hz sampled at 1 kHz appears at 20 Hz, below notch_min_hz
    fa, _, on = notch_plan(np.array([510.0]), 1000.0, Params(orders=(2,)))
    assert fa[0] == pytest.approx(20.0) and not on[0]


def test_notches_leave_the_slow_motion_almost_unchanged():
    n = 8000
    t = np.arange(n) / FS
    motion = np.column_stack([np.sin(2 * np.pi * f * t) for f in (1.0, 2.5, 4.0)])
    y = notch_stage(motion, rpm_hz(speed(n, MOTORS_HZ), FS), FS)
    lag = int(round(0.001 * FS))                    # well under 1 ms of delay
    assert np.max(np.abs(y[2000 + lag:] - motion[2000:-lag])) < 0.02


# ------------------------------------------------------------------ (b) C2: per-block fallback
def test_notches_are_off_only_in_blocks_with_stopped_or_missing_rpm():
    n = 6000
    rpm = speed(n, MOTORS_HZ)
    rpm[:1000] = 2 * np.pi * 10.0             # all motors idle (below 20 Hz) during the first 0.5 s
    rpm[3000:3400, 0] = np.nan                # motor 0: RPM missing for 0.2 s
    _, count = notch_stage(np.zeros((n, 3)), rpm_hz(rpm, FS), FS, return_count=True)
    per_motor = len(DEFAULT.orders)
    assert np.all(count[:1000] == 0)
    assert np.all(count[1010:2990] == 4 * per_motor)
    assert np.all(count[3010:3400] == 3 * per_motor)          # only motor 0 is off
    assert np.all(count[3410:] == 4 * per_motor)              # back on right after the gap


def test_switching_the_notches_off_and_on_adds_no_transient_to_the_motion():
    n = 6000
    t = np.arange(n) / FS
    motion = np.sin(2 * np.pi * 2.0 * t)[:, None] * np.ones(3) + [0.0, 0.0, 9.81]
    rpm = speed(n, MOTORS_HZ)
    rpm[2000:2400] = 0.0                      # motors idle for 0.2 s
    y = notch_stage(motion, rpm_hz(rpm, FS), FS)
    # amplitude 1 at 2 Hz: the error is the ~1 ms delay only (0.013), no step and no ringing at the switches
    assert np.max(np.abs(y - motion)) < 0.015
    assert np.isfinite(filter_sensor(motion, rpm_hz(rpm, FS), FS, "acc")).all()


# ------------------------------------------------------------------ (c) C1: running low-pass decision
def test_lines_only_keep_the_notched_signal_without_low_pass():
    n = 8000
    x = lines(n, FS, MOTORS_HZ) + 0.001 * np.random.default_rng(1).standard_normal((n, 3))
    _, d = filter_sensor(x, rpm_hz(speed(n, MOTORS_HZ), FS), FS, "gyro", details=True)
    assert np.max(d["alpha"][2000:]) == 0.0


def test_broadband_vibration_raises_alpha_and_never_beats_b1_by_less_than_the_margin():
    """White noise only: the notches cannot help, so the decision must add the low-pass branch."""
    n = 20000
    x = np.random.default_rng(2).standard_normal((n, 3))
    y, d = filter_sensor(x, rpm_hz(speed(n, MOTORS_HZ), FS), FS, "gyro", details=True)
    assert np.mean(d["alpha"][2000:]) > 0.5
    ours = compute_m3(y, x, FS)["value"]
    b1 = compute_m3(b1_lowpass(x, B1_FC_HZ["gyro"], FS), x, FS)["value"]
    assert ours <= b1


def test_alpha_follows_a_change_of_vibration_during_the_flight():
    """Lines only for 4 s, then broadband noise starts: alpha is 0 before and rises after."""
    n = 16000
    x = lines(n, FS, MOTORS_HZ)
    x[8000:] += 2.0 * np.random.default_rng(3).standard_normal((8000, 3))     # more than B1 leaves of the lines
    _, d = filter_sensor(x, rpm_hz(speed(n, MOTORS_HZ), FS), FS, "gyro", details=True)
    assert np.max(d["alpha"][2000:8000]) == 0.0
    assert np.mean(d["alpha"][9000:]) > 0.3


@pytest.mark.parametrize("missing", ["nan", "key"])
def test_without_rpm_there_is_no_more_vibration_than_b1(missing):
    n = 8000
    x = lines(n, FS, MOTORS_HZ) + 0.3 * np.random.default_rng(4).standard_normal((n, 3))
    inp = {"gyro_meas": x, "acc_meas": x + [0, 0, 9.81], "motor_speed": np.full((n, 4), np.nan),
           "meta": {"fs": FS}}
    if missing == "key":
        del inp["motor_speed"]
    out = run_rpm_notch(inp)
    for s, sensor in (("gyro_filt", "gyro"), ("acc_filt", "acc")):
        src = inp[s.replace("filt", "meas")]
        assert compute_m3(out[s], src, FS)["value"] <= compute_m3(
            b1_lowpass(src, B1_FC_HZ[sensor], FS), src, FS)["value"]


# ------------------------------------------------------------------ (d) degraded RPM and runner
def test_degraded_rpm_follows_interface_rule_5():
    n, fs = 1000, 2000.0
    w = np.tile(np.linspace(900.0, 1100.0, n)[:, None], (1, 4))
    d = int(round(0.002 * fs))
    noise = np.random.default_rng(0).standard_normal((n, 4))
    expected = np.vstack([np.repeat(w[:1], d, axis=0), w[:-d]]) * (1 + 0.01 * noise)
    np.testing.assert_allclose(degrade_rpm(w, fs), expected, rtol=1e-15)
    np.testing.assert_array_equal(degrade_rpm(w, fs), degrade_rpm(w, fs))     # same seed every time


def test_runner_writes_the_method_meta(tmp_path):
    n = 3000
    t = np.arange(n) / FS
    folder = tmp_path / "data"
    folder.mkdir()
    meta = {"version": "1.0.0", "fs": FS, "seed": 0, "name": "x"}
    np.savez(folder / "x_input.npz", t=t, gyro_meas=lines(n, FS, MOTORS_HZ), acc_meas=lines(n, FS, MOTORS_HZ),
             motor_speed=speed(n, MOTORS_HZ), meta=json.dumps(meta))
    for key, name in (("rpm_notch", "RPM-Notch"), ("rpm_notch_degraded", "RPM-Notch-degraded")):
        out = tmp_path / name
        (dest,) = run(key, [folder], out, verbose=False)
        with np.load(dest) as z:
            m = json.loads(str(z["meta"]))
            assert z["gyro_filt"].shape == (n, 3) and np.isfinite(z["gyro_filt"]).all()
        assert m["method_name"] == name and m["uses_rpm"] is True


# ------------------------------------------------------------------ (e) known limits (counterexamples)
def _alias_counterexample(fs=1000.0, seconds=5.0):
    """Motion: 60 Hz sine, amplitude 1. One motor at 940/3 Hz: its 3rd harmonic (940 Hz) folds to 60 Hz at 1 kHz.
    A small 200 Hz line is the only vibration in the M3 band."""
    t = np.arange(int(seconds * fs)) / fs
    motion = np.sin(2 * np.pi * 60 * t)
    x = np.repeat((motion + 0.01 * np.sin(2 * np.pi * 200 * t))[:, None], 3, axis=1)
    w = 2 * np.pi * np.tile([940 / 3, 280, 290, 300], (len(t), 1))
    return t, x, w, fs


def _amp_60(t, y):
    c = y[:, 0] * np.exp(-2j * np.pi * 60 * t)
    return 2 * abs(c[500:-500].mean())


def test_known_limit_motion_at_a_folded_harmonic_is_removed():
    """notch_min_hz = 30 Hz is below the 80 Hz motion band: a folded harmonic that lands at 30-80 Hz is notched,
    and motion at that frequency goes with it. B1 keeps it. (On the team data the 30-80 Hz content at those
    frequencies is folded vibration, and raising the floor to 80 Hz makes M1 worse: docs section 7.)"""
    t, x, w, fs = _alias_counterexample()
    y = filter_sensor(x, rpm_hz(w, fs), fs, "gyro")
    assert _amp_60(t, b1_lowpass(x, B1_FC_HZ["gyro"], fs)) > 0.9
    assert _amp_60(t, y) < 0.01


@pytest.mark.parametrize("dropout", [False, True])
def test_known_limit_vibration_under_b1_is_not_guaranteed(dropout):
    """The running decision does not guarantee M3 <= M3 of B1.
    Without dropout: strong 60 Hz motion leaks into the internal band-pass estimate of B1's vibration, the target
    looks easy and alpha stays near 0, while the evaluator (Welch) sees the 200 Hz line almost untouched.
    With RPM lost 0.3 s of every second: notches switch off and on, and their transients exceed B1 even at
    alpha = 1 (notches + B1), so the 'alpha = 1 is never worse than B1' argument does not hold either."""
    t, x, w, fs = _alias_counterexample()
    if dropout:
        w[np.arange(len(t)) % int(fs) >= 700] = 0
    y, d = filter_sensor(x, rpm_hz(w, fs), fs, "gyro", details=True)
    m3_b1 = compute_m3(b1_lowpass(x, B1_FC_HZ["gyro"], fs), x, fs)["value"]
    assert compute_m3(y, x, fs)["value"] > m3_b1 + 10
    if dropout:
        assert compute_m3(d["lowpassed"], x, fs)["value"] > m3_b1

"""Tests of the comparison-baseline script (tune_rpm_notch.py) and the cost / float32 check (runtime_check.py)."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithm import rpm_notch as R
from src.algorithm.runtime_check import cost, filter_sensor32
from src.algorithm.tune_rpm_notch import score_one
from src.evaluator.metrics import butterworth_b1, compute_m1

FS = 2000.0


def flight(n=8000, fs=FS):
    """Slow true motion, motor lines at 150-171 Hz and their harmonics, some broadband noise."""
    t = np.arange(n) / fs
    truth = np.column_stack([0.5 * np.sin(2 * np.pi * f * t) for f in (1.0, 1.5, 2.0)])
    motors = np.array([150.0, 157.0, 163.0, 171.0])
    vib = sum(0.3 / k * np.sin(2 * np.pi * k * f * t)[:, None] * [1.0, 0.7, 0.4]
              for f in motors for k in (1, 2, 3))
    x = truth + vib + 0.02 * np.random.default_rng(3).standard_normal((n, 3))
    return t, x, truth, np.tile(2 * np.pi * motors, (n, 1))


def test_butterworth_rule_2_100_is_b1(tmp_path):
    t, x, truth, speed = flight()
    meta = json.dumps({"fs": FS, "seed": 0})
    np.savez(tmp_path / "f_input.npz", t=t, gyro_meas=x, motor_speed=speed, meta=meta)
    np.savez(tmp_path / "f_truth.npz", t=t, gyro_true=truth, meta=meta)
    r = score_one((tmp_path / "f_input.npz", asdict(R.DEFAULT), "butter:2:100", False))
    assert r["M1"] == r["B1M1"] and r["dM3"] == 0.0
    assert r["M1"] == compute_m1(butterworth_b1(x, FS, "gyro"), truth, FS, gyro=True)["value"]


def test_cost_counts_the_filter_structure():
    c = cost(2000.0)
    assert c["biquads per axis"] == 12 + 1 + 1 + 3 * 4       # notches, LP branch, B1 reference, 3 band-passes
    assert c["ring buffers (bytes)"] == 2 * 3 * 4 * 500 * 4   # sensors x axes x running sums x window x float32
    assert cost(1000.0)["ring buffers (bytes)"] == c["ring buffers (bytes)"] // 2


def test_float32_version_matches_the_reference():
    _, x, truth, speed = flight()
    f_motor = R.rpm_hz(speed, FS)
    y64 = R.filter_sensor(x, f_motor, FS, "gyro")
    y32 = filter_sensor32(x, f_motor, FS, "gyro")
    assert y32.dtype == np.float32
    assert np.max(np.abs(y32 - y64)) < 1e-3

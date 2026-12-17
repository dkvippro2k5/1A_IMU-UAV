"""Tests of the baselines and the runner (src/algorithm/).

(a) causality: changing samples after index k does not change the output before k;
(b) B1 equals a direct scipy reference, and matches the filter's own textbook properties;
(c) the runner writes the files, keys, shapes and meta of interface §3, and reads only _input.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithm.baseline import B1_FC_HZ, b0, b1_lowpass, run_b1
from src.algorithm.methods import METHODS
from src.algorithm.run import project_info, run

RNG = np.random.default_rng(0)


def fake_input(n=4000, fs=2000.0, case=None):
    """A dataset in the COMMON input format: slow motion + 150 Hz vibration + white noise."""
    t = np.arange(n) / fs
    slow = np.column_stack([np.sin(2 * np.pi * f * t) for f in (1.0, 2.5, 4.0)])
    vib = 0.3 * np.sin(2 * np.pi * 150 * t)[:, None]
    meta = {"version": "1.0.0", "fs": fs, "seed": 0, "name": "fake"}
    if case:
        meta.update(case=case, group="tune")
    return {"t": t,
            "gyro_meas": slow + vib + 0.01 * RNG.standard_normal((n, 3)),
            "acc_meas": slow + [0, 0, 9.81] + 3 * vib + 0.05 * RNG.standard_normal((n, 3)),
            "motor_speed": np.full((n, 4), 2 * np.pi * 150.0),
            "meta": meta}


def write_input(folder, name, inp):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{name}_input.npz", meta=json.dumps(inp["meta"]),
             **{k: v for k, v in inp.items() if k != "meta"})


# ------------------------------------------------------------------ (a) causality
@pytest.mark.parametrize("key", sorted(METHODS))
@pytest.mark.parametrize("fs", [2000.0, 1000.0])
def test_output_before_k_does_not_depend_on_samples_after_k(key, fs):
    _, _, fn = METHODS[key]
    inp = fake_input(fs=fs)
    k = 2500
    changed = {**inp, "gyro_meas": inp["gyro_meas"].copy(), "acc_meas": inp["acc_meas"].copy(),
               "motor_speed": inp["motor_speed"].copy()}
    changed["gyro_meas"][k:] = RNG.standard_normal((len(inp["t"]) - k, 3)) * 100
    changed["acc_meas"][k:] = 0.0
    changed["motor_speed"][k:] *= 1.5                  # methods that use the RPM must not look ahead either
    a, b = fn(inp), fn(changed)
    for s in ("gyro_filt", "acc_filt"):
        np.testing.assert_array_equal(a[s][:k], b[s][:k])
        assert not np.allclose(a[s][k:], b[s][k:])       # the change is seen from k on


def test_b0_is_the_measurement_and_a_copy():
    x = RNG.standard_normal((100, 3))
    y = b0(x)
    np.testing.assert_array_equal(y, x)
    y[0, 0] = 1e9
    assert x[0, 0] != 1e9


# ------------------------------------------------------------------ (b) B1 against scipy and theory
@pytest.mark.parametrize("fs", [2000.0, 1000.0])
@pytest.mark.parametrize("sensor", ["gyro", "acc"])
def test_b1_equals_a_direct_scipy_reference(fs, sensor):
    """Interface §5 written out literally, one axis at a time."""
    x = RNG.standard_normal((3000, 3)) + [0.5, -2.0, 9.81]
    fc = B1_FC_HZ[sensor]
    sos = signal.butter(2, fc, fs=fs, output="sos")
    ref = np.column_stack([signal.sosfilt(sos, x[:, i], zi=signal.sosfilt_zi(sos) * x[0, i])[0]
                           for i in range(3)])
    np.testing.assert_allclose(b1_lowpass(x, fc, fs), ref, rtol=0, atol=1e-12)


def test_b1_uses_fs_from_the_data():
    inp = fake_input(fs=1000.0)
    out = run_b1(inp)
    np.testing.assert_allclose(out["gyro_filt"], b1_lowpass(inp["gyro_meas"], 100.0, 1000.0))
    assert not np.allclose(out["gyro_filt"], b1_lowpass(inp["gyro_meas"], 100.0, 2000.0))


def test_b1_constant_input_passes_unchanged_from_the_first_sample():
    """sosfilt_zi(sos) * x[0] starts the filter in steady state: no start-up transient."""
    x = np.tile([0.3, -0.1, 9.81], (500, 1))
    np.testing.assert_allclose(b1_lowpass(x, 50.0, 2000.0), x, atol=1e-12)


@pytest.mark.parametrize("fc, delay_ms", [(100.0, 2.23), (50.0, 4.50)])
def test_b1_low_frequency_delay_matches_the_plan(fc, delay_ms):
    """Sanity values of the plan: gyro B1 ≈ 2.23 ms, accel B1 ≈ 4.5 ms (phase delay at 1 Hz, fs = 2 kHz)."""
    sos = signal.butter(2, fc, fs=2000.0, output="sos")
    _, h = signal.sosfreqz(sos, worN=[1.0], fs=2000.0)
    assert -np.angle(h[0]) / (2 * np.pi * 1.0) * 1e3 == pytest.approx(delay_ms, abs=0.02)


def test_b1_gain_at_cutoff_and_vibration_lines():
    """-3 dB at fc; gyro B1 -8 / -20 / -29 dB at 150 / 300 / 450 Hz (interface §5)."""
    sos = signal.butter(2, 100.0, fs=2000.0, output="sos")
    _, h = signal.sosfreqz(sos, worN=[100.0, 150.0, 300.0, 450.0], fs=2000.0)
    db = 20 * np.log10(np.abs(h))
    np.testing.assert_allclose(db, [-3.01, -8.0, -20.3, -29.3], atol=0.1)


def test_b1_rejects_a_cutoff_above_nyquist():
    with pytest.raises(ValueError):
        b1_lowpass(np.zeros((10, 3)), 600.0, 1000.0)


# ------------------------------------------------------------------ (c) runner and output format
def test_runner_writes_interface_files(tmp_path):
    data = tmp_path / "data"
    base, team = fake_input(n=3000), fake_input(n=1500, fs=1000.0, case="medium_alias")
    write_input(data / "baseline", "demo", base)
    write_input(data / "advanced" / "medium_alias", "t1_circle", team)
    (data / "baseline" / "demo_truth.npz").write_bytes(b"not a valid npz: the runner must never open it")

    written = run("b1", [data], tmp_path / "submissions" / "B1", verbose=False)

    sub = tmp_path / "submissions" / "B1"
    assert sorted(written) == sorted([sub / "demo.npz", sub / "medium_alias" / "t1_circle.npz"])
    team_id, interface_version = project_info()
    for f, src in ((sub / "demo.npz", base), (sub / "medium_alias" / "t1_circle.npz", team)):
        with np.load(f, allow_pickle=False) as z:
            assert sorted(z.files) == ["acc_filt", "gyro_filt", "meta"]
            assert z["gyro_filt"].shape == src["gyro_meas"].shape
            assert z["acc_filt"].shape == src["acc_meas"].shape
            assert z["gyro_filt"].dtype == np.float64
            meta = json.loads(str(z["meta"]))
            np.testing.assert_allclose(z["gyro_filt"], b1_lowpass(src["gyro_meas"], 100.0, src["meta"]["fs"]))
    assert meta == {"team": team_id, "method_name": "B1", "uses_rpm": False,
                    "interface_version": interface_version}


def test_runner_accepts_a_single_dataset_prefix_and_team_override(tmp_path):
    write_input(tmp_path / "baseline", "line", fake_input(n=1000))
    written = run("B0", [tmp_path / "baseline" / "line"], tmp_path / "out", team="Team-01", verbose=False)
    assert written == [tmp_path / "out" / "line.npz"]
    with np.load(written[0]) as z:
        assert json.loads(str(z["meta"]))["team"] == "Team-01"


def test_runner_errors_are_clear(tmp_path):
    with pytest.raises(KeyError, match="unknown method"):
        run("b9", [tmp_path], tmp_path / "out", verbose=False)
    with pytest.raises(FileNotFoundError):
        run("b1", [tmp_path / "nothing_here"], tmp_path / "out", verbose=False)
    bad = fake_input(n=100)
    np.savez(tmp_path / "bad_input.npz", t=bad["t"], gyro_meas=bad["gyro_meas"], meta=json.dumps(bad["meta"]))
    with pytest.raises(KeyError, match="missing key"):
        run("b1", [tmp_path / "bad"], tmp_path / "out", verbose=False)


@pytest.mark.parametrize("key", sorted(METHODS))
def test_runner_accepts_an_input_without_motor_speed(tmp_path, key):
    """motor_speed is optional in the runner: every method still writes finite output of the right shape."""
    inp = fake_input()
    del inp["motor_speed"]
    write_input(tmp_path / "data", "norpm", inp)
    written = run(key, [tmp_path / "data"], tmp_path / "out", verbose=False)
    assert len(written) == 1
    with np.load(written[0]) as z:
        for s in ("gyro_filt", "acc_filt"):
            assert z[s].shape == inp[s.replace("filt", "meas")].shape
            assert np.all(np.isfinite(z[s]))

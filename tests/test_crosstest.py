import json

import numpy as np

from src.algorithm.baseline import run_b0
from src.crosstest import cross_test


def _write_dataset(root, name="flight", fs=1000.0, motor_speed=True):
    n = int(3.0 * fs)
    t = np.arange(n) / fs
    truth_gyro = np.column_stack([np.sin(2 * np.pi * f * t) for f in (2.0, 3.0, 4.0)])
    truth_acc = np.column_stack([0.2 * truth_gyro[:, 0], 0.2 * truth_gyro[:, 1],
                                 9.81 + 0.2 * truth_gyro[:, 2]])
    vibration = 0.3 * np.sin(2 * np.pi * 180 * t)[:, None]
    measured_gyro = truth_gyro + vibration
    measured_acc = truth_acc + vibration
    meta = json.dumps({"fs": fs, "seed": 7, "name": name})
    root.mkdir(parents=True, exist_ok=True)
    values = {"t": t, "gyro_meas": measured_gyro, "acc_meas": measured_acc, "meta": meta}
    if motor_speed:
        values["motor_speed"] = np.full((n, 4), 2 * np.pi * 180)
    np.savez(root / f"{name}_input.npz", **values)
    np.savez(root / f"{name}_truth.npz", t=t, gyro_true=truth_gyro, acc_true=truth_acc, meta=meta)


def test_crosstest_runs_1khz_common_data_without_motor_speed(tmp_path):
    data = tmp_path / "other_team"
    _write_dataset(data, fs=1000.0, motor_speed=False)

    rows, errors = cross_test(data, ["b1"], tmp_path / "report.csv")

    assert errors == []
    assert len(rows) == 1
    row = rows[0]
    assert row["result"] == "PASS"
    assert row["method_run"] == "B1"
    assert row["fs_hz"] == 1000.0
    assert "fs = 1000 Hz" in row["reason"]
    assert (tmp_path / "report.csv").is_file()


def test_rpm_method_runs_unchanged_without_motor_speed(tmp_path):
    """No B1 substitute: RPM-Notch itself runs on data without RPM and still passes the gate."""
    data = tmp_path / "other_team"
    _write_dataset(data, motor_speed=False)

    rows, errors = cross_test(data, ["rpm_notch"], tmp_path / "report.csv")

    assert errors == []
    assert len(rows) == 1
    assert rows[0]["method_run"] == "RPM-Notch"
    assert rows[0]["result"] == "PASS"
    assert "no motor_speed in the data; method run without RPM" in rows[0]["reason"]


def test_crosstest_marks_b0_fail_with_m3_reason(tmp_path, monkeypatch):
    from src.algorithm import methods
    from src import crosstest

    monkeypatch.setitem(methods.METHODS, "raw_test", ("Raw-Test", False, run_b0))
    data = tmp_path / "other_team"
    _write_dataset(data)

    rows, errors = crosstest.cross_test(data, ["raw_test"], tmp_path / "report.csv")

    assert errors == []
    assert rows[0]["result"] == "FAIL"
    assert "M3 is" in rows[0]["reason"] and "above B1" in rows[0]["reason"]


def test_inputs_that_would_share_an_output_file_are_refused_not_mixed(tmp_path):
    """tune/circle and test/circle without meta.case map to the same <name>.npz: report both, score neither."""
    data = tmp_path / "other_team"
    _write_dataset(data / "tune", name="circle")
    _write_dataset(data / "test", name="circle")
    _write_dataset(data / "test", name="line")

    rows, errors = cross_test(data, ["b1"], tmp_path / "report.csv")

    by = {r["dataset"]: r for r in rows}
    assert by["test/line"]["result"] == "PASS"
    for label, other in (("tune/circle", "test/circle"), ("test/circle", "tune/circle")):
        assert by[label]["result"] == "ERROR"
        assert other in by[label]["error"] and "same output name" in by[label]["error"]

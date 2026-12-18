"""Tests of the scorer (src/evaluator/score.py), including the hand-over from the algorithm runner."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithm.run import run
from src.evaluator.score import SUPPORTED_INTERFACE_VERSION, _score_one, score


def _write_dataset(tmp_path, interface_version=SUPPORTED_INTERFACE_VERSION):
    n, fs = 3000, 1000.0
    t = np.arange(n) / fs
    x = np.column_stack([np.sin(2 * np.pi * 180 * t + phase) for phase in (0, .4, .8)])
    meta = json.dumps({"fs": fs, "seed": 1})
    common = {"t": t, "meta": meta}
    input_path = tmp_path / "case_input.npz"
    truth_path = tmp_path / "case_truth.npz"
    output_path = tmp_path / "case.npz"
    np.savez(input_path, **common, gyro_meas=x, acc_meas=x)
    np.savez(truth_path, **common, gyro_true=x, acc_true=x)
    out_meta = json.dumps({"team": "test", "method_name": "b0", "uses_rpm": False,
                           "interface_version": interface_version})
    np.savez(output_path, meta=out_meta, gyro_filt=x, acc_filt=x)
    return input_path, truth_path, output_path


def test_score_one_emits_both_sensors_and_axis_mean_errors(tmp_path):
    input_path, truth_path, output_path = _write_dataset(tmp_path)
    rows = _score_one(input_path, truth_path, output_path, tmp_path)
    assert [row["sensor"] for row in rows] == ["gyro", "acc"]
    assert all(row["M0_x"] == 0 and row["M0_y"] == 0 and row["M0_z"] == 0 for row in rows)


def test_score_one_rejects_unsupported_interface_version(tmp_path):
    input_path, truth_path, output_path = _write_dataset(tmp_path, "0.9.0")
    with pytest.raises(ValueError, match="unsupported interface_version"):
        _score_one(input_path, truth_path, output_path, tmp_path)


def _write_pair(folder, name, n, fs, case=None, seed=0):
    """Input/truth pair: slow motion + 300 Hz vibration on the measurement."""
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(n) / fs
    true = np.column_stack([np.sin(2 * np.pi * f * t) for f in (0.8, 1.7, 2.9)])
    meas = true + 0.2 * np.sin(2 * np.pi * 300 * t)[:, None]
    meta = {"fs": fs, "seed": seed, **({"case": case} if case else {})}
    np.savez(folder / f"{name}_input.npz", t=t, gyro_meas=meas, acc_meas=meas + 9.81,
             motor_speed=np.full((n, 4), 1000.0), meta=json.dumps(meta))
    np.savez(folder / f"{name}_truth.npz", t=t, gyro_true=true, acc_true=true + 9.81, meta=json.dumps(meta))


def test_scorer_reads_what_the_runner_writes(tmp_path):
    """Runner output (interface §3 layout and version) is scored without error, from any --data level."""
    data, sub = tmp_path / "data", tmp_path / "sub"
    _write_pair(data / "baseline", "line", 6000, 2000.0)
    _write_pair(data / "advanced" / "medium", "t1_circle", 6000, 2000.0, case="medium")
    run("b1", [data], sub, verbose=False)
    for spec in (data, data / "baseline", data / "advanced"):
        rows, errors = score(sub, spec, tmp_path / "scores.csv")
        assert errors == [], errors
    rows, _ = score(sub, data, tmp_path / "scores.csv")
    gyro = {r["dataset"]: r for r in rows if r["sensor"] == "gyro"}
    assert gyro["baseline/line"]["eligible"] == "yes"          # B1 against itself: M2 ~ 2.2 ms, M3 = B1
    assert abs(gyro["baseline/line"]["M2_ms"] - 2.23) < 0.1
    assert gyro["BASELINE_AVERAGE"]["eligible"] == "yes"
    assert gyro["advanced/medium/t1_circle"]["M3_db"] < -15


def test_report_writes_summary_and_case_figure(tmp_path):
    """src.evaluator.report turns the scorer's CSV files into summary.md and fig_cases.png."""
    from src.evaluator.report import make_report
    data, sub, out = tmp_path / "data", tmp_path / "sub", tmp_path / "results"
    _write_pair(data / "baseline", "line", 6000, 2000.0)
    _write_pair(data / "advanced" / "medium", "t1_circle", 6000, 2000.0, case="medium")
    scores = {}
    for key, name in (("b0", "B0"), ("b1", "B1")):
        run(key, [data], sub / name, verbose=False)
        score(sub / name, data, out / f"scores_{name}.csv")
        scores[name] = out / f"scores_{name}.csv"
    written = make_report(scores, data, {"B0": sub / "B0", "B1": sub / "B1"}, out)
    assert {p.name for p in written} == {"summary.md", "fig_time.png", "fig_psd.png", "fig_tradeoff.png", "fig_cases.png"}
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "| COMMON line |" in text and "| team medium |" in text


def test_score_accepts_previous_interface_version(tmp_path):
    """0.2.4 changed only the scoring of M2; files written as 0.2.3 are still scored."""
    input_path, truth_path, output_path = _write_dataset(tmp_path, "0.2.3")
    assert len(_score_one(input_path, truth_path, output_path, tmp_path)) == 2


def test_zero_rotation_dataset_has_na_m2_and_b1_passes_the_gate(tmp_path):
    """Hover-like COMMON dataset (true gyro = 0): M2 = n/a, the gate checks M3 only, so B1 is ranked."""
    data, sub = tmp_path / "data", tmp_path / "sub"
    _write_pair(data / "baseline", "line", 6000, 2000.0)
    folder, n, fs = data / "baseline", 6000, 2000.0
    t = np.arange(n) / fs
    vib = 0.2 * np.sin(2 * np.pi * 300 * t)[:, None] * np.ones(3)
    meta = json.dumps({"fs": fs, "seed": 5})
    np.savez(folder / "hover_input.npz", t=t, gyro_meas=vib, acc_meas=vib + [0, 0, 9.81],
             motor_speed=np.full((n, 4), 1000.0), meta=meta)
    np.savez(folder / "hover_truth.npz", t=t, gyro_true=np.zeros((n, 3)),
             acc_true=np.tile([0, 0, 9.81], (n, 1)), meta=meta)
    run("b1", [data], sub, verbose=False)
    rows, errors = score(sub, data, tmp_path / "scores.csv")
    assert errors == []
    by = {(r["dataset"], r["sensor"]): r for r in rows}
    assert by[("baseline/hover", "gyro")]["M2_ms"] == "n/a"
    assert by[("baseline/hover", "acc")]["M2_ms"] == "n/a"
    assert by[("baseline/hover", "gyro")]["eligible"] == "yes"
    assert isinstance(by[("baseline/line", "gyro")]["M2_ms"], float)
    assert by[("BASELINE_AVERAGE", "gyro")]["eligible"] == "yes"
    run("b0", [data], tmp_path / "sub0", verbose=False)
    rows0, _ = score(tmp_path / "sub0", data, tmp_path / "s0.csv")
    assert next(r for r in rows0 if r["dataset"] == "BASELINE_AVERAGE")["eligible"] == "no"


def test_a_submission_mixing_methods_is_not_ranked(tmp_path):
    data, sub = tmp_path / "data", tmp_path / "sub"
    _write_pair(data / "baseline", "line", 6000, 2000.0)
    _write_pair(data / "baseline", "circle", 6000, 2000.0)
    run("b1", [data / "baseline" / "line"], sub, verbose=False)
    run("b0", [data / "baseline" / "circle"], sub, verbose=False)
    rows, errors = score(sub, data, tmp_path / "scores.csv")
    assert any("mixes" in e for e in errors)
    avg = next(r for r in rows if r["dataset"] == "BASELINE_AVERAGE")
    assert avg["eligible"] != "yes" and "mixes" in avg["error"]

"""Tests of the report tables: tune and eval apart, challenge groups, scoring errors listed (src/evaluator/report.py)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluator.report import error_lines, group_of, split_table, write_summary


def row(dataset, method_m1, eligible="yes", error=""):
    return {"dataset": dataset, "sensor": "gyro", "M1": str(method_m1), "M2_ms": "1.0", "M3_db": "-20",
            "eligible": eligible, "error": error}


def write_meta(root, dataset, group):
    path = root / f"{dataset}_input.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.array(json.dumps({"fs": 2000.0, "group": group})))


def test_challenge_datasets_are_grouped_by_case():
    assert group_of("challenge/prop_damage/e1_lemniscate") == "challenge prop_damage"
    assert group_of("advanced/medium/t1_circle") == "team medium"
    assert group_of("baseline/demo") == "COMMON demo"


def test_tune_and_eval_come_from_the_meta_not_the_name(tmp_path):
    # p1 is tune and p3 is eval in the challenge data: a t*/e* name rule would miss both
    write_meta(tmp_path, "challenge/throttle_punch/p1_punch_circle", "tune")
    write_meta(tmp_path, "challenge/throttle_punch/p3_punch_lemniscate", "eval")
    rows = {"B1": [row("challenge/throttle_punch/p1_punch_circle", 1.0),
                   row("challenge/throttle_punch/p3_punch_lemniscate", 3.0, eligible="no")]}
    text = "\n".join(split_table(rows, tmp_path))
    assert "| challenge throttle_punch | tune | 1 | 1.0000 | 1/1 |" in text
    assert "| challenge throttle_punch | eval | 1 | 3.0000 | 0/1 |" in text


def test_scoring_errors_are_listed_not_dropped_silently(tmp_path):
    rows = {"B1": [row("baseline/demo", 0.5), row("baseline/line", "", error="missing output")]}
    assert any("baseline/line" in line and "missing output" in line for line in error_lines(rows))
    write_summary(rows, tmp_path)
    assert "missing output" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert error_lines({"B1": [row("baseline/demo", 0.5)]})[0].startswith("No scoring errors")

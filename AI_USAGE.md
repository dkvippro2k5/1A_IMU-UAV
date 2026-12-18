# AI usage declaration

The team may use AI during development, but must verify the results and remains responsible for the submission.

| Date | Tool / model | Purpose | Affected parts | How the team verified |
|---|---|---|---|---|
| 2026-11-25 | Claude Code (Claude Opus) | Topic analysis; searching and comparing datasets; reading the NeuroBEM Betaflight log header | Dataset choice, `docs/data-model.md` | TODO |
| 2026-11-25 | Claude Code (Claude Opus) | Download script, Raw generator, BMI270 model, tests, check figures | `src/data_generator/`, `tests/` | AI wrote and ran 15 automated tests and checked parameters against the BMI270 datasheet; team: TODO |
| 2026-12-02 | Claude Code (Claude Opus) | Broadband noise and frame resonance; shared specification; repository reorganised to the template | `src/data_generator/`, `docs/` | TODO |
| 2026-12-04 | Claude Code (Claude Opus) | Review of the common generator UAV-IMU-COMMON; v1.1 proposal with patch; team data moved to the COMMON format; INSANE and comparison viewer pages | `docs/`, `src/data_generator/`, `tests/`, `artifacts/` | AI ran COMMON's 9 tests and the team's 18 tests, and checked with COMMON's plotting tool; team: TODO |
| 2026-12-07 | Claude Code (Claude Opus) | Translated the repository into English; removed the Vietnamese duplicate of the interface specification | whole repository | AI reran the 18 tests and checked that regenerated data are unchanged; team: TODO |
| 2026-12-08 | Claude Code (Claude Opus) | Generator levels L0–L2 (baseline and step-by-step upgrades) | `src/data_generator/levels.py`, `generator.py`, `tests/`, `docs/` | AI ran 27 tests and checked that `data/advanced` (0.3.0) is unchanged; team: TODO |
| 2026-12-17 | Claude Code (Claude Opus) | Challenge data 0.4.0 (faulty RPM telemetry, drifting resonance); generator document | `src/data_generator/challenge.py`, `generator.py`, `tests/test_challenge.py`, `docs/data-generator.md`, `data/challenge/README.md` | AI wrote 4 tests, checked that regenerated 0.3.0 data are bit-identical, and ran B1 on the new data (passes the gate on 16/16); team (Trần Trung Kiên): TODO |
| 2026-12-08 | Claude Code (Claude Opus) | Review and fixes of the task C evaluator after merging: interface version, LP80 as specified (4th-order zero-phase), M2 edge cut, output paths as in interface §3, tests moved to `tests/` | `src/evaluator/`, `tests/`, `docs/interface.md` | AI ran 55 tests and ran B0/B1 + scorer on all 68 datasets; COMMON M1 values match interface §5; team: TODO |
| 2026-12-08 | Claude Code (Claude Opus) | Task D: one-command chain `src/run_all.py`, results table and figures `src/evaluator/report.py`, work log 2026-12-08, demo script; README/usage updated | `src/`, `artifacts/results/`, `logs/`, `docs/`, `README.md` | AI ran 56 tests, ran the chain on 68 datasets and checked the sanity values of the plan; figures inspected visually; team: TODO |
| 2026-12-17 | Claude Code (Claude Opus) | Plan tasks C1–C4: team algorithm RPM-Notch (notches at the motor harmonics with frequency folding, per-block fallback when a motor is stopped or its RPM missing, causal running low-pass decision against B1), tuning on the `tune` group, algorithm document | `src/algorithm/rpm_notch.py`, `methods.py`, `tune_rpm_notch.py`, `run.py`, `src/run_all.py`, `tests/`, `docs/algorithm.md`, `reports/` | AI ran 79 tests (causality with RPM changed after k, line removal, C2 fallback without transient, never more vibration than B1), tuned only on the 20 `tune` datasets, then scored once all 68 datasets with the 0.2.4 scorer, with exact and degraded RPM (gate 68/68, COMMON M1 0.0943 ranked); notch delay formula checked against scipy; Husson: TODO |
| 2026-12-17 | Codex (GPT-6) | D1 cross-test command, per-dataset gate/reason CSV, and fallback to B1 when an RPM method receives data without `motor_speed` | `src/crosstest.py`, `src/algorithm/run.py`, `tests/test_crosstest.py`, `docs/usage.md` | Codex added integration tests for 1 kHz data and missing-RPM fallback; team review pending |
| 2026-12-17 | Codex (GPT-6) | D2 report generalized to arbitrary scored methods; added the M2–M3 trade-off figure with B1 gate reference | `src/evaluator/report.py`, `tests/test_evaluator_score.py` | Report test generated summary and figures from synthetic test data; team review pending |
| 2026-12-18 | Claude Code (Claude Opus) | Integration of tasks D1–D2 after the team algorithm: cross-test uses the full method registry; no B1 substitute when `motor_speed` is missing (every method runs unchanged) | `src/crosstest.py`, `tests/test_crosstest.py`, `docs/usage.md` | AI ran 90 tests; cross-test dry run on COMMON (8/8 pass), challenge 0.4.0 (RPM-Notch 16/16) and COMMON demo without `motor_speed` (RPM-Notch passes, M1 0.343 vs B1 0.505 °/s); Nguyễn Tiến Đạt: TODO |

## Team commitment

The team confirms that all submitted code, data, results and reasoning have been checked, are understood, and can be explained in the presentation and individual oral examination.

Team representative:
Last updated:

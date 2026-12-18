# AI usage declaration

The team may use AI during development, but must verify the results and remains responsible for the submission.

## Work by team members

| Member | Work | Where |
|---|---|---|
| Dương Văn Kiên | Planning and task split, integration and merges, release; decisions below | `logs/`, git history |
| Charles Husson | Baselines B0/B1 and the algorithm runner; RPM-Notch on his branch | commits `ee53b1f` (08/12), `4d3118b` (17/12) |
| Nguyễn Tiến Đạt | Metrics M0–M3 and scorer; cross-test command and trade-off report | commits `dc66208` (08/12), `dce238a` (17/12) |
| Trần Trung Kiên | TODO | |

## Team decisions

| Date | Decision | Source |
|---|---|---|
| 25/11 | No drone: simulate a BMI270; NeuroBEM `raw_data` is not raw | `logs/work/worklog-2026-11-25.md` |
| 02/12–04/12 | Shared baseline = UAV-IMU-COMMON with B0/B1 only; team algorithm kept out of shared docs | worklogs 02/12, 04/12 |
| 07/12 | Data generated from equations, NeuroBEM/INSANE as references only (lecturer); ranking rule, M1 order, degraded-RPM test | `logs/meetings/plan-2026-12-09.md` |
| 16/12 | Running low-pass decision; tune only on `tune`, evaluate once | `logs/meetings/plan-2026-12-16.md` |
| 18/12 | No B1 substitute without `motor_speed`; challenge cases chosen; limits stated openly; dynamic notch not merged; cross-test results not published early | `docs/algorithm.md` §7, `data/challenge/README.md` |

## AI use

| Date | Tool | Purpose | Parts | Verified |
|---|---|---|---|---|
| 25/11 | Claude Code (Opus) | Dataset search and comparison; reading the NeuroBEM log header | `docs/data-model.md` | team review: TODO (Trần Trung Kiên) |
| 25/11 | Claude Code (Opus) | First generator, BMI270 sensor model, tests, check figures | `src/data_generator/`, `tests/` | AI: 15 tests, BMI270 values against the datasheet; team review: TODO (Trần Trung Kiên) |
| 02/12 | Claude Code (Opus) | Broadband noise and frame resonance; repository moved to the course template | `src/data_generator/`, `docs/` | team review: TODO (Trần Trung Kiên) |
| 04/12 | Claude Code (Opus) | Review of UAV-IMU-COMMON and v1.1 proposal; team data in the COMMON format; INSANE comparison | `docs/`, `src/data_generator/`, `artifacts/` | AI: COMMON's 9 tests and the team's 18 tests; team review: TODO (Dương Văn Kiên) |
| 07/12 | Claude Code (Opus) | Translation of the repository into English | whole repository | AI: tests rerun, regenerated data unchanged; team review: TODO (Charles Husson) |
| 08/12 | Claude Code (Opus) | Generator levels L0–L2, one effect added per level | `src/data_generator/levels.py` | AI: 27 tests, data 0.3.0 unchanged; team review: TODO (Dương Văn Kiên) |
| 08/12 | Claude Code (Opus) | Evaluator fixes after merging (interface version, LP80, M2 edge cut) | `src/evaluator/` | AI: 55 tests, COMMON M1 as in interface §5; team review: TODO (Nguyễn Tiến Đạt) |
| 08/12 | Claude Code (Opus) | One-command chain `run_all`, results table and figures | `src/run_all.py`, `src/evaluator/report.py` | AI: chain run on 68 datasets, figures inspected; team review: TODO (Dương Văn Kiên) |
| 17/12 | Claude Code (Opus) | Challenge data 0.4.0 (faulty RPM telemetry, drifting resonance); generator document | `src/data_generator/challenge.py`, `docs/data-generator.md` | AI: 4 tests, B1 passes 16/16; team review: TODO (Trần Trung Kiên) |
| 17/12 | Claude Code (Opus) | RPM-Notch (plan C1–C4): notches, running decision, tuning, algorithm document | `src/algorithm/`, `docs/algorithm.md` | AI: 79 tests incl. causality, tuned on `tune` only, gate 68/68; team review: TODO (Charles Husson) |
| 17/12 | Codex (GPT-6) | Cross-test command with per-dataset gate and reason | `src/crosstest.py` | Codex: tests for 1 kHz data and missing RPM; team review: TODO (Nguyễn Tiến Đạt) |
| 17/12 | Codex (GPT-6) | Report for any scored method; M2–M3 trade-off figure | `src/evaluator/report.py` | Codex: report test; team review: TODO (Nguyễn Tiến Đạt) |
| 18/12 | Claude Code (Opus) | Cross-test integration with every method, no B1 substitute | `src/crosstest.py` | AI: 90 tests, dry runs on COMMON and challenge; team review: TODO (Charles Husson) |
| 18/12 | Claude Code (Opus) | Challenge data 0.5.0 (seven new effects) | `src/data_generator/`, `data/challenge/` | AI: byte check against the manifests, 99 tests; team review: TODO (Trần Trung Kiên) |
| 18/12 | Claude Code (Opus) | Response to an external critique: claims corrected, limits and counterexamples | `docs/algorithm.md`, `tests/test_rpm_notch.py`, web, poster | AI: counterexamples kept as tests, 102 tests; team review: TODO (Charles Husson) |
| 18/12 | Claude Code (Opus) | Comparison baselines, tune/eval report, operation count, float32 check | `src/algorithm/`, `src/evaluator/`, `reports/` | AI: eval run once after tuning, 105 tests; team review: TODO (Nguyễn Tiến Đạt) |
| 18/12 | Claude Code (Opus) | Pre-release checks (portable data test, README, stamps) | `tests/`, `README.md` | AI: 105 tests in a fresh clone; team review: TODO (Dương Văn Kiên) |
| 18/12 | Claude Code (Opus) | Code review fixes (cross-test name clashes, ranking row, mixed submissions) | `src/crosstest.py`, `src/run_all.py`, `src/evaluator/score.py` | AI: scores rescored identical, 107 tests; team review: TODO (Nguyễn Tiến Đạt) |
| 18/12 | Claude Code (Opus) | Generator review, script tests, website for the defence, cleanup | `docs/`, `web/`, `index.html`, `src/` | AI: 110 tests, website rendered in a browser; team review: TODO (Dương Văn Kiên) |

## Team commitment

The team confirms that all submitted code, data, results and reasoning have been checked, are understood, and can be explained in the presentation and individual oral examination.

Team representative:
Last updated:

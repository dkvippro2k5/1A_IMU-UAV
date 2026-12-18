"""One command for the whole baseline chain (plan tasks A5 and D4).

    python -m src.run_all                      # B0 and B1 on data/baseline, data/advanced (and data/levels if present)
    python -m src.run_all --methods b1 --data data/baseline

Steps, for each method:
    1. src.algorithm.run       -> submissions/<METHOD>/              (git-ignored)
    2. src.evaluator.score     -> artifacts/results/scores_<METHOD>.csv
then src.evaluator.report      -> artifacts/results/summary.md and fig_*.png
"""
import argparse
import csv
from pathlib import Path

from .algorithm.methods import METHODS
from .algorithm.run import run
from .evaluator.report import make_report
from .evaluator.score import CSV_FIELDS, _input_case, score

ROOT = Path(__file__).resolve().parents[1]


def write_csv(rows, path):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["b0", "b1"], help=f"from {sorted(METHODS)}")
    ap.add_argument("--data", nargs="+", type=Path, default=None,
                    help="data folders (default: data/baseline, data/advanced and data/levels when present)")
    ap.add_argument("--submissions", type=Path, default=ROOT / "submissions")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "results")
    a = ap.parse_args()

    data_root = ROOT / "data"
    if a.data:
        folders = [f.resolve() for f in a.data]
    else:
        folders = [data_root / d for d in ("baseline", "advanced", "levels") if (data_root / d).is_dir()]
    outside = [f for f in folders if data_root != f and data_root not in f.parents]
    if outside:
        ap.error(f"data folders must be inside {data_root}: {outside}")

    # the scorer treats every input without meta.case as a COMMON dataset (interface §3); one outside data/baseline
    # (e.g. another team's data unpacked under data/) would count as a missing COMMON dataset in the ranking row
    stray = [p.relative_to(data_root).as_posix() for p in sorted(data_root.rglob("*_input.npz"))
             if (data_root / "baseline") not in p.parents and not _input_case(p)]
    if stray:
        print(f"[run_all] warning: inputs without meta.case outside data/baseline count as COMMON for the ranking; "
              f"move them out of data/: {', '.join(stray[:5])}{' ...' if len(stray) > 5 else ''}")
    scores, subs = {}, {}
    for key in a.methods:
        name = METHODS[key.lower()][0]
        sub = a.submissions / name
        print(f"[run_all] {name}: filtering {', '.join(str(f.relative_to(data_root)) for f in folders)}")
        run(key, folders, sub, verbose=False)
        # score from data/ so dataset labels read baseline/..., advanced/<case>/..., levels/<level>/...;
        # datasets that were not filtered this time are reported as missing and dropped from the CSV
        csv_path = a.out / f"scores_{name}.csv"
        rows, errors = score(sub, data_root, csv_path)
        wanted = {str(f.relative_to(data_root)).replace("\\", "/") for f in folders}
        # the ranking row only when COMMON was filtered in this run: otherwise it would come from old outputs
        # left in the submission folder by an earlier run
        common_run = any(w in (".", "baseline") for w in wanted)
        keep = [r for r in rows if (r["dataset"] == "BASELINE_AVERAGE" and common_run) or
                any(r["dataset"] == w or r["dataset"].startswith(w + "/") or w == "." for w in wanted)]
        errors = [e for e in errors if any(e.startswith(w + "/") or e.startswith(w + ":") for w in wanted)]
        if len(keep) != len(rows):
            write_csv(keep, csv_path)
        print(f"[run_all] {name}: scored -> {csv_path} ({len(errors)} error(s))")
        for e in errors:
            print(f"    NOT SCORED: {e}")
        scores[name], subs[name] = csv_path, sub
    for p in make_report(scores, data_root, subs, a.out):
        print(f"[run_all] wrote {p}")


if __name__ == "__main__":
    main()

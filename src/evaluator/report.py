"""Results table and figures from the scorer's CSV files (plan task D4).

    python -m src.evaluator.report --scores artifacts/results/scores_B0.csv artifacts/results/scores_B1.csv \
        --data data --out artifacts/results

Writes into --out:
    summary.md      gyro and accel tables, one row per COMMON dataset, per team case, per generator level and
                    per challenge case; then tune and eval apart, and the rows the scorer could not score
    fig_time.png       gyro, true vs measured vs every selected method
    fig_psd.png        gyro PSD with the LP80/M1 and M3 bands
    fig_tradeoff.png   M2 vs M3 with the per-dataset B1 gate
    summary.md         M0-M3 table

The figures read the submissions written by src/algorithm/run.py (path given by --submissions).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

# fixed colours: entity -> colour (validated categorical pair; text stays in text inks)
COLOR = {"B0": "#257de0", "B1": "#f47230", "true": "#3a3a3a"}
TEXT, GRID = "#1f1f1f", "#d9d9d9"
CASE_ORDER = ["light", "medium", "heavy", "medium_alias", "heavy_sat"]
METHOD_COLORS = plt.get_cmap("tab10")


# ------------------------------------------------------------------ table
def read_scores(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_of(dataset: str) -> str:
    """COMMON datasets stay alone; team data are grouped by case, levels by level."""
    parts = dataset.split("/")
    if parts[0] == "baseline":
        return f"COMMON {parts[-1]}"
    if parts[0] == "advanced" and len(parts) >= 3:
        return f"team {parts[1]}"
    if parts[0] == "levels" and len(parts) >= 3:
        return f"level {parts[1]}"
    if parts[0] == "challenge" and len(parts) >= 3:
        return f"challenge {parts[1]}"
    return dataset


def split_of(dataset: str, data: Path | None) -> str:
    """'tune' or 'eval' from the dataset's meta (COMMON has none: ''). Needs the data folder."""
    if data is None:
        return ""
    path = Path(data) / f"{dataset}_input.npz"
    if not path.is_file():
        return ""
    with np.load(path) as z:
        return json.loads(str(z["meta"])).get("group", "") or ""


def group_sort_key(g: str):
    kind, _, name = g.partition(" ")
    order = {"COMMON": 0, "level": 1, "team": 2, "challenge": 3}.get(kind, 4)
    sub = CASE_ORDER.index(name) if kind == "team" and name in CASE_ORDER else 0
    return order, sub, name


def summarise(rows_by_method: dict[str, list[dict]], sensor: str) -> dict:
    """{group: {method: {"M1": mean, "M2": mean, "M3": mean, "eligible": k, "n": n}}}"""
    out = defaultdict(dict)
    for method, rows in rows_by_method.items():
        acc = defaultdict(list)
        for r in rows:
            if r["sensor"] != sensor or r["dataset"] == "BASELINE_AVERAGE" or r["error"]:
                continue
            acc[group_of(r["dataset"])].append(r)
        for g, rs in acc.items():
            m2 = [float(r["M2_ms"]) for r in rs if r["M2_ms"] not in ("", "n/a")]
            out[g][method] = {"M1": np.mean([float(r["M1"]) for r in rs]),
                              # mean over datasets where M2 is defined; None if n/a on all (interface 0.2.4)
                              "M2": float(np.mean(m2)) if m2 else None, "M2_na": len(rs) - len(m2),
                              "M3": np.mean([float(r["M3_db"]) for r in rs]),
                              "eligible": sum(r["eligible"] == "yes" for r in rs), "n": len(rs)}
    return dict(sorted(out.items(), key=lambda kv: group_sort_key(kv[0])))


def _m2_cell(stats: dict) -> str:
    if stats["M2"] is None:
        return "n/a"
    return f"{stats['M2']:.2f}" + (f" ({stats['M2_na']} n/a)" if stats["M2_na"] else "")


def gate_row(rows: list[dict]) -> dict | None:
    return next((r for r in rows if r["dataset"] == "BASELINE_AVERAGE"), None)


def split_table(rows_by_method: dict[str, list[dict]], data: Path | None) -> list[str]:
    """Gyro M1 and gate per group, tune and eval apart (the parameters were chosen on tune only)."""
    if data is None:
        return []
    split = {}
    acc = defaultdict(lambda: defaultdict(list))        # (group, part) -> method -> rows
    for method, rows in rows_by_method.items():
        for r in rows:
            if r["sensor"] != "gyro" or r["dataset"] == "BASELINE_AVERAGE" or r["error"]:
                continue
            if r["dataset"] not in split:
                split[r["dataset"]] = split_of(r["dataset"], data)
            if split[r["dataset"]]:
                acc[(group_of(r["dataset"]), split[r["dataset"]])][method].append(r)
    if not acc:
        return []
    methods = list(rows_by_method)
    head = ["Group", "part", "n"] + [f"M1 {m} (°/s)" for m in methods] + [f"gate {m}" for m in methods]
    lines = ["## Tune and eval apart (gyro)", "",
             "Parameters of the team method were chosen on `tune` datasets only; `eval` is the held-out part. "
             "The tables above mix both.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (g, part) in sorted(acc, key=lambda k: (group_sort_key(k[0]), k[1] != "tune")):
        per = acc[(g, part)]
        n = max(len(v) for v in per.values())
        cells = [g, part, str(n)]
        cells += [f"{np.mean([float(r['M1']) for r in per[m]]):.4f}" if per.get(m) else "" for m in methods]
        cells += [f"{sum(r['eligible'] == 'yes' for r in per[m])}/{len(per[m])}" if per.get(m) else ""
                  for m in methods]
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def error_lines(rows_by_method: dict[str, list[dict]]) -> list[str]:
    """Rows the scorer could not score are left out of every mean; list them instead of dropping them silently."""
    errs = [(m, r["dataset"], r["sensor"], r["error"]) for m, rows in rows_by_method.items() for r in rows
            if r["error"] and r["dataset"] != "BASELINE_AVERAGE"]
    if not errs:
        return ["No scoring errors: every mean above uses all its datasets.", ""]
    return (["## Rows with scoring errors (left out of the means)", "", "| Method | dataset | sensor | error |",
             "|---|---|---|---|"] + [f"| {m} | {d} | {s} | {e} |" for m, d, s, e in errs] + [""])


def write_summary(rows_by_method: dict[str, list[dict]], out: Path, data: Path | None = None) -> Path:
    unit = {"gyro": "°/s", "acc": "m/s²"}
    lines = ["# Evaluation results",
             "",
             "Generated by `python -m src.evaluator.report` from the scorer's CSV files "
             "(`scores_<method>.csv`, one row per dataset and sensor). Do not edit by hand: rerun `python -m src.run_all`.",
             "",
             "- Team data: mean over the 8 maneuvers of each case (4 tune + 4 eval). Levels: mean over the 8 maneuvers.",
             "- M1 lower is better; M2 is the delay in ms; M3 is residual vibration in dB (B0 = 0 dB, lower is better).",
             "- M2 is n/a where the true motion is below 0.5 °/s (gyro) or 0.02 m/s² (accel) (interface 0.2.4); "
             "the M2 mean is over the other datasets, and `(k n/a)` counts the excluded ones.",
             "- *gate*: number of datasets with M3 ≤ M3 of B1 and, where M2 is defined, M2 ≤ 3 ms "
             "(gyro only; the ranking rule uses COMMON datasets).",
             ""]
    methods = list(rows_by_method)
    for sensor in ("gyro", "acc"):
        s = summarise(rows_by_method, sensor)
        head = ["Group"] + [f"M1 {m} ({unit[sensor]})" for m in methods] + \
               [f"M2 {m} (ms)" for m in methods] + [f"M3 {m} (dB)" for m in methods]
        if sensor == "gyro":
            head += [f"gate {m}" for m in methods]
        lines += [f"## {'Gyroscope' if sensor == 'gyro' else 'Accelerometer'}", "",
                  "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for g, per in s.items():
            cells = [g]
            cells += [f"{per[m]['M1']:.4f}" if m in per else "" for m in methods]
            cells += [_m2_cell(per[m]) if m in per else "" for m in methods]
            cells += [f"{per[m]['M3']:.1f}" if m in per else "" for m in methods]
            if sensor == "gyro":
                cells += [f"{per[m]['eligible']}/{per[m]['n']}" if m in per else "" for m in methods]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    has_common = any(r["dataset"].startswith("baseline/") for rows in rows_by_method.values() for r in rows)
    lines += ["## Ranking gate on the COMMON datasets (gyro)", ""]
    if has_common:
        lines += ["| Method | mean M1 (°/s) | ranked | note |", "|---|---|---|---|"]
    else:
        lines += ["COMMON (`data/baseline`) was not part of this run: no ranking here."]
    for m, rows in rows_by_method.items():
        g = gate_row(rows)
        if g and has_common:
            m1 = f"{float(g['M1']):.4f}" if g["M1"] else ""
            lines.append(f"| {m} | {m1} | {g['eligible']} | {g['error']} |")
    lines += ["",
              "M2 = n/a: on COMMON `hover` (gyro and accel) and team `t3_vertical_osc` (gyro) the true motion is zero, "
              "so no delay can be measured; there the gate checks M3 only (interface 0.2.4).", ""]
    lines += split_table(rows_by_method, data)
    lines += error_lines(rows_by_method)
    path = out / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8a8a8a")
    ax.tick_params(colors=TEXT, labelsize=9)


def _resolve_plot_dataset(data: Path, submissions: dict[str, Path], rows_by_method: dict[str, list[dict]]):
    candidates = []
    for rows in rows_by_method.values():
        candidates.extend(r["dataset"] for r in rows if r["sensor"] == "gyro" and r["dataset"] != "BASELINE_AVERAGE" and not r["error"])
    # Prefer a maneuver with rotation and a clearly visible vibration; otherwise use the first valid dataset.
    preferred = ["advanced/medium/t1_circle", "baseline/demo"]
    candidates = list(dict.fromkeys(preferred + candidates))
    for label in candidates:
        parts = label.split("/")
        input_path = data.joinpath(*parts[:-1], parts[-1] + "_input.npz")
        truth_path = data.joinpath(*parts[:-1], parts[-1] + "_truth.npz")
        if not input_path.is_file() or not truth_path.is_file():
            continue
        with np.load(input_path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            case = meta.get("case")
        output_rel = Path(case) / f"{parts[-1]}.npz" if case else Path(f"{parts[-1]}.npz")
        if all((folder / output_rel).is_file() for folder in submissions.values()):
            return label, input_path, truth_path, output_rel
    return None


def _load_dataset(data: Path, submissions: dict[str, Path], rows_by_method: dict[str, list[dict]]):
    resolved = _resolve_plot_dataset(data, submissions, rows_by_method)
    if resolved is None:
        raise FileNotFoundError("no dataset has input, truth, and output files for every reported method")
    label, input_path, truth_path, output_rel = resolved
    with np.load(input_path, allow_pickle=False) as z:
        inp = {k: z[k] for k in z.files}
    with np.load(truth_path, allow_pickle=False) as z:
        truth = {k: z[k] for k in z.files}
    fs = float(json.loads(str(inp["meta"]))["fs"])
    filt = {m: np.load(p / output_rel, allow_pickle=False)["gyro_filt"] for m, p in submissions.items()}
    return label, inp, truth, fs, filt


def fig_time(data: Path, submissions: dict[str, Path], rows_by_method: dict[str, list[dict]], out: Path) -> Path:
    label, inp, truth, fs, filt = _load_dataset(data, submissions, rows_by_method)
    t, true = inp["t"], np.degrees(truth["gyro_true"])
    axis = int(np.argmax(true.std(0)))                   # the axis with the most real motion
    win = (t >= min(1.5, t[-1] / 4)) & (t < min(2.5, t[-1] / 2))
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    _style(ax)
    ax.plot(t[win], np.degrees(inp["gyro_meas"][win, axis]), color="#888888", lw=0.8, label="measured")
    for i, (method, signal) in enumerate(filt.items()):
        ax.plot(t[win], np.degrees(signal[win, axis]), color=METHOD_COLORS(i % 10), lw=1.4, label=method)
    ax.plot(t[win], true[win, axis], color=COLOR["true"], lw=1.8, ls="--", label="true")
    ax.set_xlabel("time (s)", color=TEXT)
    ax.set_ylabel(f"gyro {'xyz'[axis]} (°/s)", color=TEXT)
    ax.set_title(f"Gyro {'xyz'[axis]} vs time — {label}", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    fig.tight_layout()
    path = out / "fig_time.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_psd(data: Path, submissions: dict[str, Path], rows_by_method: dict[str, list[dict]], out: Path) -> Path:
    label, inp, truth, fs, filt = _load_dataset(data, submissions, rows_by_method)
    nper = int(fs)                                        # 1 Hz resolution, as M3
    def psd(x):
        f, p = welch(np.degrees(x), fs=fs, nperseg=nper, axis=0)
        return f, p.sum(axis=1)                           # 3 axes pooled, as M3
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    _style(ax)
    m3_hi = min(1000.0, 0.9 * fs / 2)
    ax.axvspan(0, 80, color="#eeeeee", lw=0)
    ax.axvspan(100, m3_hi, color="#f6f6f6", lw=0)
    for i, (key, x) in enumerate([("true", truth["gyro_true"]), ("measured", inp["gyro_meas"]), *filt.items()]):
        f, p = psd(x)
        color = COLOR["true"] if key == "true" else "#888888" if key == "measured" else METHOD_COLORS((i - 2) % 10)
        ax.semilogy(f[1:], p[1:], color=color, lw=1.2, label=key)
    ax.set_xlim(0, fs / 2)
    ax.set_ylim(1e-8, 1e6)
    ax.text(40, 0.97, "LP80\n(M1, M2)",transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color=TEXT)
    ax.text((100 + m3_hi) / 2, 0.97, "M3 band", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color=TEXT)
    ax.set_xlabel("frequency (Hz)", color=TEXT)
    ax.set_ylabel("gyro PSD, 3 axes ((°/s)²/Hz)", color=TEXT)
    ax.set_title(f"Gyro spectrum — {label}", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    path = out / "fig_psd.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_cases(rows_by_method: dict[str, list[dict]], out: Path) -> Path:
    s = summarise(rows_by_method, "gyro")
    groups = [g for g in s if all(m in s[g] for m in rows_by_method)]
    labels = [g.replace("COMMON ", "C: ").replace("team ", "").replace("level ", "") for g in groups]
    methods = list(rows_by_method)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), dpi=150, sharex=True)
    x = np.arange(len(groups))
    w = 0.38
    for ax, metric, ylabel in ((axes[0], "M1", "gyro M1 (°/s), lower is better"),
                               (axes[1], "M3", "gyro M3 (dB), lower is better")):
        _style(ax)
        for i, m in enumerate(methods):
            vals = [s[g][m][metric] for g in groups]
            ax.bar(x + (i - 0.5) * w, vals, width=w - 0.03, color=COLOR.get(m, "#888888"), label=m,
                   edgecolor="white", linewidth=1.0)
        ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
        ax.axhline(0, color="#8a8a8a", lw=0.8)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.92))
    axes[1].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    # thin separators between COMMON, levels and team data
    kinds = [g.partition(" ")[0] for g in groups]
    for i in range(1, len(kinds)):
        if kinds[i] != kinds[i - 1]:
            for ax in axes:
                ax.axvline(i - 0.5, color="#8a8a8a", lw=0.8, ls=":")
    for i, k in enumerate(kinds):
        if i == 0 or k != kinds[i - 1]:
            n = kinds.count(k)
            axes[0].text(i + (n - 1) / 2, 1.0, {"COMMON": "COMMON (shared)", "level": "generator levels",
                                                "team": "team data, by case"}.get(k, k),
                         transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                         fontsize=8, color=TEXT)
    axes[1].text(0.995, 0.04, "B0 = 0 dB by definition", transform=axes[1].transAxes, ha="right",
                 fontsize=8, color=TEXT)
    fig.suptitle("Gyro M1 and M3 by group: B1 cuts vibration everywhere (M3), "
                 "but its lag gives it a higher M1 than B0 almost everywhere",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out / "fig_cases.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_tradeoff(rows_by_method: dict[str, list[dict]], out: Path) -> Path:
    """Plot gyro M2 vs M3; use paired B1 rows for each dataset's M3 threshold."""
    b1_rows = {r["dataset"]: r for r in rows_by_method.get("B1", [])
               if r["sensor"] == "gyro" and r["dataset"] != "BASELINE_AVERAGE" and
               not r["error"] and r["M2_ms"] != "n/a"}
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    _style(ax)
    thresholds = [float(r["M3_db"]) for r in b1_rows.values()]
    if thresholds:
        y_gate = float(np.median(thresholds))
        all_m3 = [float(r["M3_db"]) for rows in rows_by_method.values() for r in rows
                  if r["sensor"] == "gyro" and r["dataset"] != "BASELINE_AVERAGE" and
                  not r["error"] and r["M3_db"] not in ("", "n/a")]
        ymin = min(all_m3 + thresholds) - 1.0
        ymax = max(all_m3 + thresholds) + 1.0
        ax.set_ylim(ymin, ymax)
        ax.axvspan(0, 3, color="#e6f4ea", alpha=0.75, zorder=0, label="M2 ≤ 3 ms")
        ax.axhspan(ymin, y_gate, color="#e6f4ea", alpha=0.4, zorder=0)
        ax.axhline(y_gate, color="#477a55", ls="--", lw=1.0,
                   label=f"median B1 M3 gate ({y_gate:.1f} dB)")
    for i, (method, rows) in enumerate(rows_by_method.items()):
        points = [r for r in rows if r["sensor"] == "gyro" and r["dataset"] in b1_rows
                  and r["dataset"] != "BASELINE_AVERAGE" and not r["error"]
                  and r["M2_ms"] not in ("", "n/a")]
        if not points:
            continue
        edge = ["#27834a" if r["eligible"] == "yes" else "#c43d3d" for r in points]
        ax.scatter([float(r["M2_ms"]) for r in points], [float(r["M3_db"]) for r in points],
                   s=42, color=METHOD_COLORS(i % 10), edgecolors=edge, linewidths=1.6,
                   label=method, zorder=3)
    # Show the actual B1 M3 threshold for each dataset as a short horizontal marker.
    for dataset, row in b1_rows.items():
        y = float(row["M3_db"])
        ax.plot([0, 3], [y, y], color="#666666", alpha=0.28, lw=0.8, zorder=1)
    ax.axvline(3, color="#555555", ls=":", lw=1.0)
    ax.set_xlim(left=0)
    ax.set_xlabel("gyro M2 delay (ms)", color=TEXT)
    ax.set_ylabel("gyro M3 residual vibration (dB)", color=TEXT)
    ax.set_title("Delay vs residual vibration; colored outlines show the per-dataset gate", color=TEXT,
                 fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out / "fig_tradeoff.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_report(scores: dict[str, Path], data: Path, submissions: dict[str, Path], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rows = {m: read_scores(p) for m, p in scores.items()}
    written = [write_summary(rows, out, data)]
    if submissions and _resolve_plot_dataset(data, submissions, rows) is not None:
        written += [fig_time(data, submissions, rows, out), fig_psd(data, submissions, rows, out)]
    written.append(fig_tradeoff(rows, out))
    written.append(fig_cases(rows, out))
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True, type=Path, help="scores_<method>.csv files")
    ap.add_argument("--data", default=Path("data"), type=Path)
    ap.add_argument("--submissions", default=Path("submissions"), type=Path,
                    help="folder holding one sub-folder per method")
    ap.add_argument("--out", default=Path("artifacts/results"), type=Path)
    a = ap.parse_args()
    scores = {p.stem.removeprefix("scores_"): p for p in a.scores}
    subs = {m: a.submissions / m for m in scores if (a.submissions / m).is_dir()}
    for p in make_report(scores, a.data, subs, a.out):
        print(f"[report] wrote {p}")


if __name__ == "__main__":
    main()

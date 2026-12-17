"""Run one method on every dataset of a data folder and write the outputs (docs/interface.md §3).

    python -m src.algorithm.run --method b1 --data data/baseline --out submissions/B1
    python -m src.algorithm.run --method b1 --data data/advanced --out submissions/B1
    python -m src.algorithm.run --method b0 --data data --out submissions/B0      # baseline + advanced
    python -m src.algorithm.run --method b1 --data data/baseline/demo --out submissions/B1   # one dataset

Only `<name>_input.npz` files are read; the truth files are never opened (interface §4, rule 2).
Outputs: `<out>/<name>.npz` for the shared baseline, `<out>/<case>/<maneuver>.npz` for team data
(`case` read from the input meta), each with `gyro_filt`, `acc_filt` and `meta`
(`team`, `method_name`, `uses_rpm`, `interface_version`).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .methods import METHODS

ROOT = Path(__file__).resolve().parents[2]
PROJECT_FILE = ROOT / "configs" / "project.yaml"
INPUT_SUFFIX = "_input.npz"
INPUT_KEYS = ("t", "gyro_meas", "acc_meas", "meta")      # required
OPTIONAL_KEYS = ("motor_speed",)                         # RPM methods run without it (notches off)


def project_info(path=PROJECT_FILE):
    """Team code and interface version from configs/project.yaml (single source of truth)."""
    p = yaml.safe_load(Path(path).read_text())["project"]
    return str(p["group_id"]), str(p["interface_version"])


def find_inputs(spec):
    """All input files for one --data argument: a folder (searched recursively), an input file,
    or a dataset prefix such as data/baseline/demo."""
    spec = Path(spec)
    if spec.is_dir():
        files = sorted(spec.rglob(f"*{INPUT_SUFFIX}"))
        if not files:
            raise FileNotFoundError(f"no *{INPUT_SUFFIX} file under {spec}")
        return files
    for cand in (spec, Path(f"{spec}{INPUT_SUFFIX}")):
        if cand.is_file() and cand.name.endswith(INPUT_SUFFIX):
            return [cand]
    raise FileNotFoundError(f"{spec}: not a folder, an *{INPUT_SUFFIX} file or a dataset prefix")


def load_input(path):
    """Read one _input.npz (and nothing else); meta is decoded from JSON."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in INPUT_KEYS if k not in z.files]
        if missing:
            raise KeyError(f"{path}: missing key(s) {missing}")
        inp = {k: z[k] for k in INPUT_KEYS + OPTIONAL_KEYS if k in z.files}
    inp["meta"] = json.loads(str(inp["meta"]))
    if "fs" not in inp["meta"]:
        raise KeyError(f"{path}: meta has no 'fs'")
    return inp


def output_name(path, meta):
    """<name> for the shared baseline, <case>/<maneuver> for team data (interface §3)."""
    name = Path(path).name[: -len(INPUT_SUFFIX)]
    return f"{meta['case']}/{name}" if meta.get("case") else name


def check_output(out, inp, path):
    for k, src in (("gyro_filt", "gyro_meas"), ("acc_filt", "acc_meas")):
        y = np.asarray(out[k])
        if y.shape != inp[src].shape:
            raise ValueError(f"{path}: {k} has shape {y.shape}, expected {inp[src].shape}")
        if not np.isfinite(y).all():
            raise ValueError(f"{path}: {k} contains NaN or inf")


def run(method, data_specs, out_dir, team=None, verbose=True):
    """Run `method` on every input file found in `data_specs`; return the list of files written."""
    key = method.lower()
    if key not in METHODS:
        raise KeyError(f"unknown method '{method}', choose from {sorted(METHODS)}")
    method_name, uses_rpm, fn = METHODS[key]
    team_id, interface_version = project_info()
    meta_out = {"team": team or team_id, "method_name": method_name, "uses_rpm": uses_rpm,
                "interface_version": interface_version}

    inputs = [f for spec in data_specs for f in find_inputs(spec)]
    out_dir = Path(out_dir)
    targets = {}
    for f in inputs:                        # resolve every name first: two inputs must not share an output
        dest = out_dir / f"{output_name(f, load_input(f)['meta'])}.npz"
        if dest in targets:
            raise ValueError(f"{f} and {targets[dest]} would both be written to {dest}")
        targets[dest] = f

    written = []
    for dest, f in targets.items():
        t0 = time.perf_counter()
        inp = load_input(f)
        out = fn(inp)
        check_output(out, inp, f)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, gyro_filt=np.asarray(out["gyro_filt"], dtype=np.float64),
                 acc_filt=np.asarray(out["acc_filt"], dtype=np.float64),
                 meta=json.dumps(meta_out))
        written.append(dest)
        if verbose:
            print(f"  {method_name}  {f}  ->  {dest}   "
                  f"(fs {inp['meta']['fs']:g} Hz, {len(inp['t'])} samples, {time.perf_counter() - t0:.2f} s)")
    if verbose:
        print(f"[run] {method_name}: {len(written)} dataset(s) written to {out_dir}/")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help=f"method to run: {', '.join(sorted(METHODS))}")
    ap.add_argument("--data", required=True, nargs="+",
                    help="data folder(s) (searched recursively), input file(s) or dataset prefix(es)")
    ap.add_argument("--out", required=True, help="submission folder, e.g. submissions/B1")
    ap.add_argument("--team", help="team code written in meta (default: group_id in configs/project.yaml)")
    a = ap.parse_args()
    run(a.method, a.data, a.out, team=a.team)


if __name__ == "__main__":
    main()

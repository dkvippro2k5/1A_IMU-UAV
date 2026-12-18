"""Shared data paths, following the DSP Challenge repository layout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"            # NeuroBEM processed_data: reference only (viewer pages), not generator input
ADVANCED = ROOT / "data" / "advanced"      # team data: synthetic quadrotor flights (flight_model.py), COMMON format
LEVELS_DIR = ROOT / "data" / "levels"        # generator levels L0-L2 (levels.py); L3, L4 are cases in ADVANCED
ARTIFACTS = ROOT / "artifacts" / "raw_check"

NOMINAL_CASES = ("light", "medium", "heavy")      # three vibration levels
EDGE_CASES = ("medium_alias", "heavy_sat")          # aliasing, saturation
CASES = NOMINAL_CASES + EDGE_CASES


def case_dir(case):
    """Folder of one team-data case: data/advanced/<case>/ holds <segment>_input.npz and _truth.npz."""
    if case not in CASES:
        raise KeyError(f"unknown case: {case}")
    return ADVANCED / case


def case_prefix(case, flight):
    return case_dir(case) / flight

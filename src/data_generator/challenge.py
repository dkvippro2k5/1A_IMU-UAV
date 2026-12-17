"""Challenge data 0.4.0: two effects that a vibration filter for a real drone must survive.

    python -m src.data_generator.challenge

| Case              | Base     | Challenge                                                                       |
|-------------------|----------|---------------------------------------------------------------------------------|
| rpm_telemetry     | medium   | motor_speed as ESC telemetry: 10 ms late, updated at 100 Hz, 1 % noise, and three  |
|                   |          | 0.3 s drop-outs where it reads 0. The vibration still follows the real speed.    |
| resonance_drift   | medium   | frame resonance moves between 120 and 220 Hz (sine, period 20 s) instead of      |
|                   |          | sitting at 140 Hz, so it crosses the first motor harmonic during the flight.     |

Both cases keep the COMMON file format and the 8 maneuvers of data 0.3.0 (tune t1-t4, eval e1-e4).
Extra keys in the truth file of rpm_telemetry: motor_speed_true (what the motors really did).
meta.challenge describes the effect and its parameters. data/advanced (0.3.0) and data/levels are not touched.

Writes data/challenge/<case>/<maneuver>_input.npz and _truth.npz, and data/challenge/MANIFEST.sha256.
"""
import sys
import zlib
from dataclasses import replace

import numpy as np

from .common_format import save_pair, to_common
from .flight_model import EVAL, MANEUVERS, TUNE, synth_flight
from .generator import VIB, Config, generate
from .make_data import write_manifest
from .paths import ROOT

CHALLENGE_DIR = ROOT / "data" / "challenge"
DATA_VERSION = "uav-imu-challenge 0.4.0"

# ESC telemetry (bidirectional DShot or serial telemetry). ASSUMPTIONS: values typical of hobby ESCs, not measured.
TELEMETRY = {"delay_s": 0.010, "rate_hz": 100.0, "noise_frac": 0.01, "dropouts": 3, "dropout_s": 0.3}
DRIFT = {"res_hz": 170.0, "res_drift_hz": 50.0, "res_drift_period_s": 20.0}

CASES = {
    "rpm_telemetry": {
        "config": Config(VIB["medium"]),
        "telemetry": TELEMETRY,
        "description": "motor_speed is ESC telemetry: {delay_s} s late, updated at {rate_hz} Hz (held between "
                       "updates), {noise_frac} relative noise, {dropouts} drop-outs of {dropout_s} s reading 0 on all "
                       "motors. The vibration follows the real motor speed (truth key motor_speed_true).",
    },
    "resonance_drift": {
        "config": Config(replace(VIB["medium"], **DRIFT)),
        "telemetry": None,
        "description": "frame resonance (gain 4, Q 8) centred at {res_hz} + {res_drift_hz} * sin(2 pi t / "
                       "{res_drift_period_s}) Hz, i.e. moving between 120 and 220 Hz, instead of fixed at 140 Hz.",
    },
}


def esc_telemetry(motor, fs, params, seed):
    """Motor speed (N, 4) as reported by ESC telemetry: delayed, sampled and held, noisy, with drop-outs to 0.

    Each update at time k / rate reports the true speed at k / rate - delay times (1 + noise_frac * w);
    the value is held until the next update. Drop-outs: `dropouts` windows of `dropout_s`, placed at random
    in the flight away from the first and last 2 s, where every motor reads 0.
    """
    rng = np.random.default_rng(seed)
    n = len(motor)
    hold = int(round(fs / params["rate_hz"]))                              # samples between updates
    k = np.arange(n) // hold                                               # index of the last update
    src = np.clip(k * hold - int(round(params["delay_s"] * fs)), 0, n - 1)  # sample it reports
    w = rng.standard_normal((k[-1] + 1, motor.shape[1]))                   # one noise draw per update
    out = motor[src] * (1 + params["noise_frac"] * w[k])
    length = int(round(params["dropout_s"] * fs))
    lo, hi = int(2 * fs), n - int(2 * fs) - length
    starts = []
    while len(starts) < params["dropouts"] and hi > lo:
        s = int(rng.integers(lo, hi))
        if all(abs(s - s0) > 2 * length for s0 in starts):
            starts.append(s)
    for s in starts:
        out[s:s + length] = 0.0
    return out, sorted(s / fs for s in starts)


def build(case, name):
    """(input, truth, meta) of one maneuver of one challenge case, in the COMMON format."""
    spec = CASES[case]
    fl = synth_flight(name)
    out = generate(fl, spec["config"], case)
    inp, truth, meta = to_common(out, fl, case, MANEUVERS[name].group, MANEUVERS[name].desc)
    params = spec["telemetry"] or DRIFT
    challenge = {"case": case, "description": spec["description"].format(**params), "parameters": params}
    if spec["telemetry"]:
        truth["motor_speed_true"] = inp["motor_speed"].copy()
        seed = zlib.crc32(f"{case}/{name}".encode())
        inp["motor_speed"], drops = esc_telemetry(inp["motor_speed"], meta["fs"], spec["telemetry"], seed)
        challenge["dropouts_start_s"] = drops
        meta["summary"]["motor_hz_min"] = float(inp["motor_speed"].min() / 2 / np.pi)
        meta["summary"]["motor_hz_max"] = float(inp["motor_speed"].max() / 2 / np.pi)
    meta["version"] = DATA_VERSION
    meta["common"]["version"] = DATA_VERSION
    meta["challenge"] = challenge
    return inp, truth, meta


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for case in CASES:
        for name in TUNE + EVAL:
            inp, truth, meta = build(case, name)
            save_pair(CHALLENGE_DIR / case / name, inp, truth, meta)
            vib = np.degrees(np.sqrt(np.mean(truth["gyro_vib"] ** 2)))
            print(f"{case:16s} {name:16s} gyro vib {vib:6.2f} dps", flush=True)
    write_manifest(CHALLENGE_DIR)


if __name__ == "__main__":
    main()

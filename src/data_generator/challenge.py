"""Challenge data 0.5.0: effects that a vibration filter for a real drone must survive.

    python -m src.data_generator.challenge

| Case              | Base     | Challenge                                                                       |
|-------------------|----------|---------------------------------------------------------------------------------|
| rpm_telemetry     | medium   | motor_speed as ESC telemetry: 10 ms late, updated at 100 Hz, 1 % noise, and three  |
|                   |          | (IMU signals identical to medium: only motor_speed differs)                      |
|                   |          | 0.3 s drop-outs where it reads 0. The vibration still follows the real speed.    |
| resonance_drift   | medium   | frame resonance moves between 120 and 220 Hz (sine, period 20 s) instead of      |
|                   |          | sitting at 140 Hz, so it crosses the first motor harmonic during the flight.     |
| prop_damage       | medium   | one damaged or unbalanced propeller: the front-right motor (COMMON index 1)      |
|                   |          | vibrates 4 times more than the three others, on every harmonic.                  |
| other_orders      | medium   | vibration at orders 4 and 6 too (gains of 1-3 drawn again) (other blade counts) and 3.6 (a bearing tone,   |
|                   |          | not a whole multiple of the motor speed), above 1 kHz before the sensor filter.  |
| throttle_punch    | medium   | new maneuvers p1-p4: throttle punches, all motors up by ~250 Hz in 0.2 s, and    |
|                   |          | horizontal dashes. Vibration jumps with the motor speed.                         |
| fast_motion       | medium   | new maneuvers f1-f4: fast motion, multisine 1.5-4 Hz or 3-6 Hz in x and y (up to |
|                   |          | ~200 deg/s), so the true motion itself has content where a delay costs most.     |
| resonance_sweep   | medium   | a strong, wide frame mode at 260 Hz (gain 8, Q 6): the first motor harmonic       |
|                   |          | sweeps through it whenever the throttle rises, and it amplifies broadband noise. |
| strong_orders     | medium   | orders 4, 6 and 3.6 as strong as the first harmonic (1.2, 0.8, 1.0).              |
| gyro_saturation   | heavy    | gyro range set to +-500 deg/s instead of +-2000: fast maneuvers and strong        |
|                   |          | vibration are clipped.                                                           |

rpm_telemetry, resonance_drift, prop_damage, other_orders, resonance_sweep, strong_orders and gyro_saturation keep the 8 maneuvers of data 0.3.0 (tune t1-t4,
eval e1-e4); throttle_punch and fast_motion have their own 4 (tune p1-p2 / f1-f2, eval p3-p4 / f3-f4).
All keep the COMMON file format.
Extra keys in the truth file of rpm_telemetry: motor_speed_true (what the motors really did).
meta.challenge describes the effect and its parameters. data/advanced (0.3.0) and data/levels are not touched.

Writes data/challenge/<case>/<maneuver>_input.npz and _truth.npz, and data/challenge/MANIFEST.sha256.
"""
import sys
import zlib
from dataclasses import replace

import numpy as np

from .common_format import save_pair, to_common
from .flight_model import ALL_MANEUVERS, CHALLENGE_MANEUVERS, EVAL, TUNE, synth_flight
from .generator import GYRO_BMI270, VIB, Config, generate
from .make_data import write_manifest
from .paths import ROOT

CHALLENGE_DIR = ROOT / "data" / "challenge"
DATA_VERSION = "uav-imu-challenge 0.5.0"

# ESC telemetry (bidirectional DShot or serial telemetry). ASSUMPTIONS: values typical of hobby ESCs, not measured.
TELEMETRY = {"delay_s": 0.010, "rate_hz": 100.0, "noise_frac": 0.01, "dropouts": 3, "dropout_s": 0.3}
DRIFT = {"res_hz": 170.0, "res_drift_hz": 50.0, "res_drift_period_s": 20.0}
# ASSUMPTIONS (orders of magnitude, not measured): an unbalanced propeller multiplies its motor's vibration by a few;
# 2- and 4-blade propellers put lines at 2x and 4x, a 6-blade or a doubled 3-blade pattern at 6x, and a bearing
# defect at a non-integer order (here 3.6x).
DAMAGE = {"motor_gain": (1.0, 4.0, 1.0, 1.0), "damaged_motor_common_index": 1}
ORDERS = {"orders": (1, 2, 3, 4, 6, 3.6), "rel_amp": (1.0, 0.35, 0.5, 0.4, 0.25, 0.3)}
# A strong frame mode above hover speed, rotor lines comparable to the fundamental (e.g. a 4-blade propeller), and a
# gyro range left at +-500 deg/s (BMI270 offers 125-2000 deg/s). ASSUMPTIONS, plausible but not measured.
SWEEP = {"res_hz": 260.0, "res_gain": 8.0, "res_q": 6.0}
STRONG = {"orders": (1, 2, 3, 4, 6, 3.6), "rel_amp": (1.0, 0.35, 0.5, 1.2, 0.8, 1.0)}
SAT = {"base": "heavy", "gyro_full_scale_dps": 500.0}
STANDARD = TUNE + EVAL
PUNCH = [n for n in CHALLENGE_MANEUVERS if n.startswith("p")]
FAST = [n for n in CHALLENGE_MANEUVERS if n.startswith("f")]

CASES = {
    "rpm_telemetry": {
        "config": Config(VIB["medium"]),
        "telemetry": TELEMETRY,
        "params": TELEMETRY,
        "maneuvers": STANDARD,
        "description": "motor_speed is ESC telemetry: {delay_s} s late, updated at {rate_hz} Hz (held between "
                       "updates), {noise_frac} relative noise, {dropouts} drop-outs of {dropout_s} s reading 0 on all "
                       "motors. The vibration follows the real motor speed (truth key motor_speed_true).",
    },
    "resonance_drift": {
        "config": Config(replace(VIB["medium"], **DRIFT)),
        "telemetry": None,
        "params": DRIFT,
        "maneuvers": STANDARD,
        "description": "frame resonance (gain 4, Q 8) centred at {res_hz} + {res_drift_hz} * sin(2 pi t / "
                       "{res_drift_period_s}) Hz, i.e. moving between 120 and 220 Hz, instead of fixed at 140 Hz.",
    },
    "prop_damage": {
        # motor_gain is in the generator's motor order (NeuroBEM): column 1 is COMMON index 1, front-right.
        "config": Config(replace(VIB["medium"], motor_gain=DAMAGE["motor_gain"])),
        "telemetry": None,
        "params": DAMAGE,
        "maneuvers": STANDARD,
        "description": "one damaged or unbalanced propeller: motor_speed column {damaged_motor_common_index} "
                       "(front-right) vibrates 4 times more than the others, on every harmonic.",
    },
    "other_orders": {
        "config": Config(replace(VIB["medium"], **ORDERS)),
        "telemetry": None,
        "params": ORDERS,
        "maneuvers": STANDARD,
        "description": "vibration at orders {orders} of each motor speed, relative amplitudes {rel_amp}: orders 4 "
                       "and 6 (other blade counts) and 3.6 (a bearing tone, not a whole multiple).",
    },
    "throttle_punch": {
        "config": Config(VIB["medium"]),
        "telemetry": None,
        "params": {"maneuvers": PUNCH},
        "maneuvers": PUNCH,
        "description": "throttle punches (all motors up by about 250 Hz in 0.2 s, then a gentle stop and a hard "
                       "brake) and horizontal dashes; maneuvers {maneuvers}.",
    },
    "fast_motion": {
        "config": Config(VIB["medium"]),
        "telemetry": None,
        "params": {"maneuvers": FAST},
        "maneuvers": FAST,
        "description": "fast motion: random multisine at 1.5-4 Hz or 3-6 Hz in x and y, up to about 200 deg/s, "
                       "so that a delay of the filter costs much more error on the true motion; maneuvers {maneuvers}.",
    },
    "resonance_sweep": {
        "config": Config(replace(VIB["medium"], **SWEEP)),
        "telemetry": None,
        "params": SWEEP,
        "maneuvers": STANDARD,
        "description": "strong, wide frame resonance at {res_hz} Hz (gain {res_gain}, Q {res_q}) above hover speed: the "
                       "first motor harmonic sweeps through it when the throttle rises, and it amplifies the broadband "
                       "vibration that no RPM notch removes.",
    },
    "strong_orders": {
        "config": Config(replace(VIB["medium"], **STRONG)),
        "telemetry": None,
        "params": STRONG,
        "maneuvers": STANDARD,
        "description": "vibration at orders {orders} with relative amplitudes {rel_amp}: orders 4, 6 and 3.6 as strong "
                       "as the first harmonic.",
    },
    "gyro_saturation": {
        "config": Config(VIB["heavy"], gyro=replace(GYRO_BMI270, full_scale=np.deg2rad(SAT["gyro_full_scale_dps"]))),
        "telemetry": None,
        "params": SAT,
        "maneuvers": STANDARD,
        "description": "heavy vibration with the gyro range set to +-{gyro_full_scale_dps} deg/s instead of +-2000: fast "
                       "rotation and vibration peaks are clipped (meta.summary.gyro_sat_frac).",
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
    inp, truth, meta = to_common(out, fl, case, ALL_MANEUVERS[name].group, ALL_MANEUVERS[name].desc)
    params = spec["params"]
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
        for name in CASES[case]["maneuvers"]:
            inp, truth, meta = build(case, name)
            save_pair(CHALLENGE_DIR / case / name, inp, truth, meta)
            vib = np.degrees(np.sqrt(np.mean(truth["gyro_vib"] ** 2)))
            print(f"{case:16s} {name:16s} gyro vib {vib:6.2f} dps", flush=True)
    write_manifest(CHALLENGE_DIR)


if __name__ == "__main__":
    main()

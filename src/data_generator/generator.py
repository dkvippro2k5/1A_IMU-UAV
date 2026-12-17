"""Generate semi-synthetic raw IMU signals: clean + RPM-locked vibration + bias + noise, through a sensor model.

Output is sampled at 2 kHz for both gyro and accel, on one time base, to match the format of the common
generator (UAV-IMU-COMMON). Files are written in that format: see common_format.py.

Simulation order (same as the hardware chain):
  true motion + vibration + bias + noise  (fs_sim)  ->  clipping  ->  on-chip low-pass
  ->  decimate to ODR  ->  16-bit quantization
"""
import zlib
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

from .neurobem import G, Flight

DEG = np.pi / 180


@dataclass(frozen=True)
class SensorSpec:
    odr: float            # Hz
    noise_density: float  # unit/sqrt(Hz)
    bias_max: float       # constant bias, uniform in [-max, max]
    bias_walk: float      # unit/sqrt(s)
    full_scale: float     # clipped beyond +-full_scale
    lpf_hz: float | None  # on-chip low-pass cutoff; None = none
    lpf_order: int = 2


# BMI270: noise, offset, range and cutoff from datasheet BST-BMI270-DS000-07
# (gyro: performance mode, bwp=normal; cutoffs for ODR 3.2 kHz / 1.6 kHz).
# ASSUMPTIONS: a common 2 kHz ODR for both (to match the COMMON format, not the native BMI270 ODR),
# filter order, bias_walk.
FS_OUT = 2000.0
GYRO_BMI270 = SensorSpec(FS_OUT, 0.007 * DEG, 0.5 * DEG, 5e-4 * DEG, 2000 * DEG, 751.0)
ACC_BMI270 = SensorSpec(FS_OUT, 160e-6 * G, 20e-3 * G, 2e-4, 16 * G, 740.0)


@dataclass(frozen=True)
class VibSpec:
    """ASSUMPTION, not calibrated against a real sensor: 1st-harmonic amplitude per motor at ref_hz."""
    gyro_amp: float = 0.0  # rad/s
    acc_amp: float = 0.0   # m/s^2
    orders: tuple = (1, 2, 3)          # k=3 is the blade-pass frequency for 3-blade propellers
    rel_amp: tuple = (1.0, 0.35, 0.5)  # relative amplitude of each harmonic
    ref_hz: float = 200.0              # amplitude scales as (f/ref)^2
    # Broadband noise (airflow, ESC): RMS per axis when all 4 motors run at ref_hz, scales with mean(Omega^2).
    bb_gyro: float = 0.0               # rad/s
    bb_acc: float = 0.0                # m/s^2
    bb_band: tuple = (50.0, 1000.0)    # Hz
    # Frame resonance: all vibration (harmonics + broadband) is amplified res_gain times at res_hz.
    res_hz: float = 140.0
    res_q: float = 8.0
    res_gain: float = 1.0              # 1 = no resonance
    # Drifting resonance (challenge data 0.4.0): centre res_hz + res_drift_hz * sin(2 pi t / res_drift_period_s).
    # 0 = fixed resonance (data 0.3.0 unchanged).
    res_drift_hz: float = 0.0
    res_drift_period_s: float = 20.0


def _level(gyro_dps, acc):
    return VibSpec(gyro_dps * DEG, acc, bb_gyro=0.3 * gyro_dps * DEG, bb_acc=0.3 * acc, res_gain=4.0)


VIB = {
    "none": VibSpec(),
    "light": _level(5, 1.0),
    "medium": _level(15, 4.0),
    "heavy": _level(40, 10.0),
}


@dataclass(frozen=True)
class Config:
    vib: VibSpec
    gyro: SensorSpec = GYRO_BMI270
    acc: SensorSpec = ACC_BMI270
    fs_sim: float = 12000.0  # divisible by 2000 and 1000
    airframe_seed: int = 7  # fixed: the same "airframe" for every flight
    seed: int = 0


def make_cases():
    """Experiment cases. *_alias: no low-pass, 1 kHz sampling; *_sat: wrong accel range (±4 g)."""
    c = {k: Config(VIB[k]) for k in ("light", "medium", "heavy")}
    c["medium_alias"] = Config(
        VIB["medium"],
        gyro=replace(GYRO_BMI270, odr=1000.0, lpf_hz=None),
        acc=replace(ACC_BMI270, odr=1000.0, lpf_hz=None))
    c["heavy_sat"] = Config(VIB["heavy"], acc=replace(ACC_BMI270, full_scale=4 * G))
    return c


def vibration(speed, phase, amp, spec, gain, phi0):
    """Vibration (n,3). speed, phase: (n,4) rad/s and rad; gain, phi0: (4, n_orders, 3)."""
    out = np.zeros((len(speed), 3))
    if amp == 0:
        return out
    for m in range(4):
        scale = amp * (speed[:, m] / (2 * np.pi * spec.ref_hz)) ** 2
        for j, (k, rel) in enumerate(zip(spec.orders, spec.rel_amp)):
            out += (scale * rel)[:, None] * gain[m, j] * np.sin(k * phase[:, m, None] + phi0[m, j])
    return out


def broadband(speed, rms, spec, fs_sim, rng):
    """Band-pass noise (n,3), RMS = rms * mean_m(Omega_m^2) / (2*pi*ref)^2."""
    if rms == 0:
        return np.zeros((len(speed), 3))
    sos = signal.butter(2, spec.bb_band, btype="bandpass", fs=fs_sim, output="sos")
    w = signal.sosfiltfilt(sos, rng.normal(size=(len(speed), 3)), axis=0)
    w /= w[len(w) // 10:].std(0)
    scale = rms * np.mean(speed**2, axis=1) / (2 * np.pi * spec.ref_hz) ** 2
    return scale[:, None] * w


def frame_resonance(x, spec, fs_sim):
    """x + (G-1) * narrow band-pass at res_hz: amplitude times G at resonance, ~1 far away.

    With res_drift_hz > 0 the centre frequency moves sinusoidally; the band-pass coefficients are updated every
    10 ms and its state is carried over, so the response changes smoothly.
    """
    if spec.res_gain == 1 or not x.any():
        return x
    if not spec.res_drift_hz:
        b, a = signal.iirpeak(spec.res_hz, spec.res_q, fs=fs_sim)
        return x + (spec.res_gain - 1) * signal.lfilter(b, a, x, axis=0)
    block = int(round(0.010 * fs_sim))
    y = np.empty_like(x)
    zi = np.zeros((2, x.shape[1]))
    for n0 in range(0, len(x), block):
        f0 = spec.res_hz + spec.res_drift_hz * np.sin(2 * np.pi * (n0 / fs_sim) / spec.res_drift_period_s)
        b, a = signal.iirpeak(f0, spec.res_q, fs=fs_sim)
        y[n0:n0 + block], zi = signal.lfilter(b, a, x[n0:n0 + block], axis=0, zi=zi)
    return x + (spec.res_gain - 1) * y


def lowpass(y, spec, fs_sim):
    """On-chip low-pass (causal, initialised at steady state on the first sample). Linear in y."""
    if not spec.lpf_hz:
        return y
    sos = signal.butter(spec.lpf_order, spec.lpf_hz, fs=fs_sim, output="sos")
    zi = signal.sosfilt_zi(sos)[:, :, None] * y[0]
    return signal.sosfilt(sos, y, axis=0, zi=zi)[0]


def sense(x, spec, fs_sim, rng):
    """Sensor model for a physical signal x (n,3) at fs_sim.

    Returns (measured, bias, fraction of clipped samples).
    """
    step = round(fs_sim / spec.odr)
    if abs(fs_sim / spec.odr - step) > 1e-9:
        raise ValueError(f"fs_sim={fs_sim} is not divisible by ODR={spec.odr}")
    bias = rng.uniform(-spec.bias_max, spec.bias_max, 3) + np.cumsum(
        rng.normal(0, spec.bias_walk / np.sqrt(fs_sim), x.shape), axis=0)
    y = x + bias + rng.normal(0, spec.noise_density * np.sqrt(fs_sim / 2), x.shape)
    sat = float(np.mean(np.any(abs(y) >= spec.full_scale, axis=1)))
    y = np.clip(y, -spec.full_scale, spec.full_scale)
    y = lowpass(y, spec, fs_sim)
    if np.isinf(spec.full_scale):          # ideal ADC (generator levels L0-L2): no range limit, no quantization
        return y[::step], bias[::step], sat
    lsb = spec.full_scale / 32768
    return np.round(y[::step] / lsb) * lsb, bias[::step], sat


def generate(flight: Flight, cfg: Config, case: str = ""):
    """Return a dict with *_meas (corrupted), *_true (clean, same instants), vibration, bias, RPM and parameters."""
    root = np.random.SeedSequence([zlib.crc32(flight.name.encode()), cfg.seed])
    rng_phase, rng_gyro, rng_acc, rng_bb = (np.random.default_rng(s) for s in root.spawn(4))
    rng_air = np.random.default_rng(cfg.airframe_seed)

    t = np.arange(int(np.floor(flight.t[-1] * cfg.fs_sim + 1e-6)) + 1) / cfg.fs_sim
    # Cubic spline: the 400 Hz source has almost no energy above 60 Hz, so interpolation is safe.
    truth = {"gyro": CubicSpline(flight.t, flight.gyro)(t),
             "acc": CubicSpline(flight.t, flight.acc)(t)}
    sp = CubicSpline(flight.t, flight.motor)
    speed, phase = sp(t), sp.antiderivative()(t)  # phase = integral of speed, not omega*t

    shape = (4, len(cfg.vib.orders), 3)
    out = {"case": case, "flight": flight.name, "config": asdict(cfg)}
    for name, spec, amp, bb, rng in (
            ("gyro", cfg.gyro, cfg.vib.gyro_amp, cfg.vib.bb_gyro, rng_gyro),
            ("acc", cfg.acc, cfg.vib.acc_amp, cfg.vib.bb_acc, rng_acc)):
        gain = rng_air.uniform(0.4, 1.0, shape)           # property of the airframe
        phi0 = rng_phase.uniform(0, 2 * np.pi, shape)     # property of the flight
        vib = vibration(speed, phase, amp, cfg.vib, gain, phi0)
        vib = vib + broadband(speed, bb, cfg.vib, cfg.fs_sim, rng_bb)
        vib = frame_resonance(vib, cfg.vib, cfg.fs_sim)
        meas, bias, sat = sense(truth[name] + vib, spec, cfg.fs_sim, rng)
        step = round(cfg.fs_sim / spec.odr)
        # *_vib: vibration as it appears in meas (after the on-chip low-pass and decimation, before quantization
        # and clipping), so meas - true - vib holds only noise, bias, quantization, clipping and low-pass lag on motion.
        out |= {f"t_{name}": t[::step], f"{name}_meas": meas, f"{name}_true": truth[name][::step],
                f"{name}_vib": lowpass(vib, spec, cfg.fs_sim)[::step], f"{name}_vib_prefilter": vib[::step],
                f"{name}_bias": bias, f"{name}_sat_frac": sat,
                f"motor_{name}": speed[::step]}
    return out

"""
core.py — Control library and CLI for the Eurosmart Sysam-SP5 data acquisition
unit (via pycanum) to characterize a hard-clipping cell (series resistor R_S
and configurable diode clipping network).

Architecture:
- Mode 1 (I-V Characteristic): generates a low-frequency triangle ramp on SA1,
  with differential voltage measurements across R_S (EA0 - EA4) and across the
  clipping dipole (EA1 - EA5, or single-ended EA1 referenced to GND).
- Mode 2 (AC Response): generates a sine wave either in steady-state mode
  (continuous hardware loop on SA1) or in transient mode (delayed start
  synchronized with ADC sampling, with optional hardware triggering).
- Automatic filename generation embedding all active circuit and measurement
  parameters, plus structured HDF5 (.h5) export storing raw channel waveforms,
  derived quantities, and full measurement/circuit metadata.
- Includes a physical circuit simulator (Shockley diode model + 12-bit ADC
  quantization) to test the full pipeline without connected SP5 hardware.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
import time
from typing import Optional
import numpy as np

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    h5py = None
    H5PY_AVAILABLE = False

try:
    import pycanum.main as pycan
    PYCANUM_AVAILABLE = True
except ImportError:
    pycan = None
    PYCANUM_AVAILABLE = False


# Documented hardware limits of the Sysam-SP5 and pycanum
SP5_MAX_TOTAL_SAMPLES = 262_142   # 2^18 - 2 total samples across all active channels
SP5_MAX_DAC_SAMPLES = 200_000     # SIGNAL_MAX_SIZE in pycanum.main
SP5_VALID_RANGES = (0.2, 2.0, 5.0, 10.0)
SP5_MAX_VOLTAGE = 10.0
SP5_MIN_TS_US = 0.1               # 10 MHz max sampling rate
VALID_DIODE_MODES = ("mode1", "mode2")


@dataclass
class ClipperCircuitParams:
    """Physical component values and diode mode switches for filename & HDF5 metadata."""
    r_p1_kohm: float = 10.0       # Parallel/pad resistor 1 (kOhm)
    r_p2_kohm: float = 10.0       # Parallel/pad resistor 2 (kOhm)
    r_k1_kohm: float = 1.0        # Knee/series resistor 1 (kOhm)
    r_k2_kohm: float = 1.0        # Knee/series resistor 2 (kOhm)
    r_alpha1_kohm: float = 5.0    # Asymmetry/bias resistor 1 (kOhm)
    r_alpha2_kohm: float = 5.0    # Asymmetry/bias resistor 2 (kOhm)
    c_gamma1_nf: float = 10.0     # Compensation/junction capacitor 1 (nF)
    c_gamma2_nf: float = 10.0     # Compensation/junction capacitor 2 (nF)
    diode1_mode: str = "mode1"    # Switch state for diode 1 ("mode1" or "mode2")
    diode2_mode: str = "mode1"    # Switch state for diode 2 ("mode1" or "mode2")

    def validate(self) -> None:
        if self.diode1_mode not in VALID_DIODE_MODES:
            raise ValueError(f"Invalid diode1_mode '{self.diode1_mode}'. Must be in {VALID_DIODE_MODES}.")
        if self.diode2_mode not in VALID_DIODE_MODES:
            raise ValueError(f"Invalid diode2_mode '{self.diode2_mode}'. Must be in {VALID_DIODE_MODES}.")
        for name, val in (
            ("R_p1", self.r_p1_kohm),
            ("R_p2", self.r_p2_kohm),
            ("R_k1", self.r_k1_kohm),
            ("R_k2", self.r_k2_kohm),
            ("R_alpha1", self.r_alpha1_kohm),
            ("R_alpha2", self.r_alpha2_kohm),
            ("C_gamma1", self.c_gamma1_nf),
            ("C_gamma2", self.c_gamma2_nf),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0.")


@dataclass
class RampConfig:
    """Acquisition parameters for the I-V characteristic measurement."""
    v_pos: float = 5.0            # Positive ramp peak amplitude (V)
    v_neg: float = 5.0            # Negative ramp peak amplitude (V, positive magnitude)
    freq: float = 1.0             # Ramp frequency (Hz)
    fs: float = 10_000.0          # ADC sampling frequency (Hz)
    nb_points: int = 10_000       # Number of ADC samples per channel
    r_s: float = 10_000.0         # Series sense resistance R_S (Ohm)
    range_rs: float = 10.0        # Input range for R_S differential channel (V)
    range_clipper: float = 2.0    # Input range for clipper dipole channel (V)
    diff_clipper: bool = True     # True: EA1-EA5 differential, False: EA1 single-ended
    circuit: ClipperCircuitParams = field(default_factory=ClipperCircuitParams)


@dataclass
class ACConfig:
    """Acquisition parameters for the time-domain sine wave response."""
    mode: str = "steady"          # "steady" or "transient"
    amplitude: float = 5.0        # Sine wave peak amplitude (V)
    freq: float = 500.0           # Sine wave frequency (Hz)
    fs: float = 50_000.0          # ADC sampling frequency (Hz)
    nb_points: int = 5_000        # Number of ADC samples per channel
    r_s: float = 10_000.0         # Series sense resistance R_S (Ohm)
    delay: float = 0.002          # Sine start delay in transient mode (s)
    use_trigger: bool = False     # Enable hardware threshold trigger on Ch 0
    trig_level: float = 0.1       # Trigger threshold voltage (V)
    trig_pretrigger: int = 250    # Number of pre-trigger samples
    range_gen: float = 10.0       # Input range for R_S / generator channel (V)
    range_clipper: float = 2.0    # Input range for clipper dipole channel (V)
    diff_clipper: bool = True     # True: EA1-EA5 differential, False: EA1 single-ended
    circuit: ClipperCircuitParams = field(default_factory=ClipperCircuitParams)


@dataclass
class RampResult:
    """Raw and derived data from an I-V ramp measurement."""
    t: np.ndarray                 # Time vector (s)
    v_rs: np.ndarray              # Raw Ch0 voltage across series resistor R_S (V)
    v_clipper: np.ndarray         # Raw Ch1 voltage across clipping dipole (V)
    v_gen: np.ndarray             # Reconstructed generator voltage V_RS + V_clipper (V)
    i_ma: np.ndarray              # Branch current (mA)
    config: RampConfig
    timestamp: str
    simulated: bool = False

    def recompute_current(self, r_s: float) -> np.ndarray:
        """Recomputes branch current in mA for an updated R_S value (in Ohm)."""
        if r_s <= 0:
            raise ValueError("R_S must be strictly positive.")
        self.config.r_s = float(r_s)
        self.i_ma = (self.v_rs / self.config.r_s) * 1e3
        return self.i_ma


@dataclass
class ACResult:
    """Raw and derived data from a time-domain AC acquisition."""
    t: np.ndarray                 # Time vector (s)
    v_gen: np.ndarray             # Reconstructed generator voltage V_RS + V_clipper (V)
    v_clipper: np.ndarray         # Raw Ch1 voltage across clipping dipole (V)
    v_rs: np.ndarray              # Raw Ch0 voltage across series resistor R_S (V)
    i_ma: np.ndarray              # Branch current (mA)
    config: ACConfig
    timestamp: str
    simulated: bool = False


def _fmt_num(val: float) -> str:
    """Formats a float compactly for filenames (e.g., 10.0 -> '10', 2.5 -> '2p5')."""
    text = f"{val:g}"
    return text.replace(".", "p")


def format_circuit_tag(circuit: ClipperCircuitParams) -> str:
    """Builds a filename-safe tag encoding all clipper circuit parameters."""
    circuit.validate()
    return (
        f"Rp1-{_fmt_num(circuit.r_p1_kohm)}k_"
        f"Rp2-{_fmt_num(circuit.r_p2_kohm)}k_"
        f"Rk1-{_fmt_num(circuit.r_k1_kohm)}k_"
        f"Rk2-{_fmt_num(circuit.r_k2_kohm)}k_"
        f"Ra1-{_fmt_num(circuit.r_alpha1_kohm)}k_"
        f"Ra2-{_fmt_num(circuit.r_alpha2_kohm)}k_"
        f"Cg1-{_fmt_num(circuit.c_gamma1_nf)}nF_"
        f"Cg2-{_fmt_num(circuit.c_gamma2_nf)}nF_"
        f"D1-{circuit.diode1_mode}_"
        f"D2-{circuit.diode2_mode}"
    )


def build_measurement_filename(
    result: RampResult | ACResult,
    ext: str = ".h5",
    include_timestamp: bool = True,
) -> str:
    """
    Generates a descriptive, filesystem-safe filename containing the experiment
    type, stimulus parameters, series resistor R_S, and all clipper circuit parameters.
    """
    ext = ext if ext.startswith(".") else f".{ext}"
    circuit_tag = format_circuit_tag(result.config.circuit)
    rs_kohm = result.config.r_s / 1e3

    if isinstance(result, RampResult):
        cfg = result.config
        stim_tag = (
            f"iv_Vp{_fmt_num(cfg.v_pos)}V_Vn{_fmt_num(cfg.v_neg)}V_"
            f"f{_fmt_num(cfg.freq)}Hz_Rs{_fmt_num(rs_kohm)}k"
        )
    else:
        cfg = result.config
        stim_tag = (
            f"ac_{cfg.mode}_A{_fmt_num(cfg.amplitude)}V_"
            f"f{_fmt_num(cfg.freq)}Hz_Rs{_fmt_num(rs_kohm)}k"
        )

    parts = [stim_tag, circuit_tag]
    if include_timestamp:
        ts_clean = result.timestamp.replace("-", "").replace(":", "").replace("T", "_")
        parts.append(ts_clean)

    return "_".join(parts) + ext


def validate_common_adc(fs: float, nb_points: int, n_channels: int = 2,
                        sync_dac: bool = False) -> float:
    """Validates fs and nb_points against SP5 hardware limits. Returns ts_us."""
    if fs <= 0:
        raise ValueError("Sampling frequency fs must be > 0 Hz.")
    ts_us = 1e6 / fs
    if ts_us < SP5_MIN_TS_US:
        raise ValueError(
            f"Sampling frequency too high ({fs} Hz). "
            f"Minimum SP5 sampling period is {SP5_MIN_TS_US} µs (10 MHz)."
        )
    if nb_points < 10:
        raise ValueError("Number of ADC points must be >= 10.")
    if n_channels * nb_points > SP5_MAX_TOTAL_SAMPLES:
        max_pts = SP5_MAX_TOTAL_SAMPLES // n_channels
        raise ValueError(
            f"SP5 internal buffer exceeded: {n_channels} channels x {nb_points} pts = "
            f"{n_channels * nb_points} > {SP5_MAX_TOTAL_SAMPLES} max samples. "
            f"Reduce nb_points <= {max_pts}."
        )
    if sync_dac and nb_points > SP5_MAX_DAC_SAMPLES:
        raise ValueError(
            f"DAC buffer is limited to {SP5_MAX_DAC_SAMPLES} points in synchronous mode."
        )
    return ts_us


def validate_range(voltage_range: float) -> float:
    """Checks that voltage_range is one of the supported SP5 input ranges."""
    r = float(voltage_range)
    if r not in SP5_VALID_RANGES:
        raise ValueError(
            f"Invalid input range ({r} V). Supported values: {SP5_VALID_RANGES}."
        )
    return r


def generate_ramp_waveform(t: np.ndarray, v_pos: float, v_neg: float,
                           freq: float) -> np.ndarray:
    """
    Generates an asymmetric triangle ramp with constant |dV/dt|:
    0 -> +v_pos -> -v_neg -> 0 over each period T = 1 / freq.
    Starts and ends at 0 V to avoid voltage steps on analog output SA1.
    """
    if v_pos < 0 or v_neg < 0:
        raise ValueError("Amplitudes v_pos and v_neg must be >= 0 V.")
    if v_pos > SP5_MAX_VOLTAGE or v_neg > SP5_MAX_VOLTAGE:
        raise ValueError(f"Amplitudes cannot exceed ±{SP5_MAX_VOLTAGE} V.")
    if freq <= 0:
        raise ValueError("Ramp frequency must be > 0 Hz.")
    if v_pos == 0 and v_neg == 0:
        return np.zeros_like(t, dtype=np.float64)

    period = 1.0 / freq
    v_pp = v_pos + v_neg
    tau = np.mod(t, period) / period

    f1 = v_pos / (2.0 * v_pp)          # End of rising edge 0 -> +v_pos
    f2 = f1 + 0.5                      # End of falling edge +v_pos -> -v_neg

    s = np.empty_like(tau, dtype=np.float64)
    m1 = tau <= f1
    m2 = (tau > f1) & (tau <= f2)
    m3 = tau > f2

    if f1 > 0:
        s[m1] = v_pos * (tau[m1] / f1)
    else:
        s[m1] = 0.0
    s[m2] = v_pos - v_pp * ((tau[m2] - f1) / 0.5)
    if (1.0 - f2) > 0:
        s[m3] = -v_neg + v_neg * ((tau[m3] - f2) / (1.0 - f2))
    else:
        s[m3] = 0.0

    return s


def generate_ac_waveform(t: np.ndarray, amplitude: float, freq: float,
                         mode: str = "steady", delay: float = 0.0) -> np.ndarray:
    """Generates a sine waveform for steady-state or delayed transient mode."""
    if abs(amplitude) > SP5_MAX_VOLTAGE:
        raise ValueError(f"Amplitude cannot exceed ±{SP5_MAX_VOLTAGE} V.")
    if freq <= 0:
        raise ValueError("Signal frequency must be > 0 Hz.")
    if mode not in ("steady", "transient"):
        raise ValueError("AC mode must be 'steady' or 'transient'.")

    if mode == "steady":
        return amplitude * np.sin(2.0 * np.pi * freq * t)

    if delay < 0:
        raise ValueError("Start delay must be >= 0 s.")
    out = np.zeros_like(t, dtype=np.float64)
    mask = t >= delay
    out[mask] = amplitude * np.sin(2.0 * np.pi * freq * (t[mask] - delay))
    return out


def _simulate_clipper_circuit(v_gen: np.ndarray, r_s: float,
                              range_0: float, range_1: float,
                              circuit: ClipperCircuitParams,
                              i_s: float = 4e-9, n_ideality: float = 1.85,
                              v_th: float = 0.02585) -> tuple[np.ndarray, np.ndarray]:
    """
    Numerically solves the loop equation V_gen = R_S * I + V_d for two
    anti-parallel branches (Shockley model) with mode1/mode2 asymmetry
    and applies 12-bit ADC quantization and input range saturation.
    """
    n_vt_pos = n_ideality * v_th * (1.0 if circuit.diode1_mode == "mode1" else 1.45)
    n_vt_neg = n_ideality * v_th * (1.0 if circuit.diode2_mode == "mode1" else 1.45)
    v_d = np.clip(v_gen, -0.9, 0.9).astype(np.float64)

    for _ in range(18):
        arg_pos = np.clip(v_d / n_vt_pos, -40.0, 40.0)
        arg_neg = np.clip(-v_d / n_vt_neg, -40.0, 40.0)
        i_d = i_s * (np.exp(arg_pos) - np.exp(arg_neg))
        g_d = i_s * (np.exp(arg_pos) / n_vt_pos + np.exp(arg_neg) / n_vt_neg)
        f_val = v_d + r_s * i_d - v_gen
        df_val = 1.0 + r_s * g_d
        v_d -= f_val / df_val

    v_rs = v_gen - v_d
    rng = np.random.default_rng()

    def quantize_12bit(sig: np.ndarray, v_range: float) -> np.ndarray:
        lsb = (2.0 * v_range) / 4096.0
        noisy = sig + rng.normal(0.0, 0.35 * lsb, size=sig.shape)
        clipped = np.clip(noisy, -v_range, v_range)
        return np.round(clipped / lsb) * lsb

    return quantize_12bit(v_rs, range_0), quantize_12bit(v_d, range_1)


class SP5ClipperBench:
    """
    High-level controller for the Sysam-SP5 hard-clipping test bench.

    Recommended wiring (shared across both experiment modes):
    - Output SA1         -> Top of R_S (generator node)
    - SP5 Ground (GND)   -> Bottom of anti-parallel diodes
    - Channel 0 (EA0-EA4)-> EA0 at SA1 (top of R_S), EA4 at R_S/diode junction
    - Channel 1 (EA1-EA5)-> EA1 at R_S/diode junction, EA5 at GND
    Thus: u[0] = V_RS, u[1] = V_clipper, and V_gen = u[0] + u[1].
    """

    def __init__(self, simulate: bool = False):
        self.simulate = bool(simulate)
        self.sys = None
        if not self.simulate:
            if not PYCANUM_AVAILABLE:
                raise RuntimeError(
                    "Module 'pycanum' not found. Install it (pip install pycanum) "
                    "or enable simulation mode (simulate=True)."
                )
            self.sys = pycan.Sysam("SP5")
            self.sys.config_quantification(12)

    def __enter__(self) -> "SP5ClipperBench":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Resets analog outputs to 0 V and cleanly terminates sysamhttp.exe."""
        if self.sys is not None:
            try:
                self.sys.stopper_sorties(1, 1)
            except Exception:
                pass
            try:
                self.sys.ecrire(1, 0.0, 2, 0.0)
            except Exception:
                pass
            try:
                self.sys.fermer()
            finally:
                self.sys = None

    def measure_iv_ramp(self, cfg: RampConfig) -> RampResult:
        """Runs a synchronized LF ramp acquisition and returns the I-V curve."""
        if cfg.r_s <= 0:
            raise ValueError("R_S must be strictly positive.")
        cfg.circuit.validate()
        ts_us = validate_common_adc(cfg.fs, cfg.nb_points, n_channels=2, sync_dac=True)
        r0 = validate_range(cfg.range_rs)
        r1 = validate_range(cfg.range_clipper)

        t_theo = np.arange(cfg.nb_points, dtype=np.float64) / cfg.fs
        s_ramp = generate_ramp_waveform(t_theo, cfg.v_pos, cfg.v_neg, cfg.freq)

        if self.simulate:
            v_rs, v_clipper = _simulate_clipper_circuit(
                s_ramp, cfg.r_s, r0, r1, cfg.circuit
            )
            t = t_theo
        else:
            diff = [0, 1] if cfg.diff_clipper else [0]
            self.sys.config_entrees([0, 1], [r0, r1], diff=diff)
            self.sys.config_echantillon(ts_us, cfg.nb_points)
            try:
                self.sys.acquerir_avec_sorties(s_ramp, None)
                t_arr = self.sys.temps()
                u_arr = self.sys.entrees()
            finally:
                self.sys.ecrire(1, 0.0, 2, 0.0)

            t = t_arr[0]
            v_rs = u_arr[0]
            v_clipper = u_arr[1]

        v_gen = v_rs + v_clipper
        i_ma = (v_rs / cfg.r_s) * 1e3
        ts = datetime.now().isoformat(timespec="seconds")

        return RampResult(
            t=t,
            v_rs=v_rs,
            v_clipper=v_clipper,
            v_gen=v_gen,
            i_ma=i_ma,
            config=cfg,
            timestamp=ts,
            simulated=self.simulate,
        )

    def measure_ac(self, cfg: ACConfig) -> ACResult:
        """Measures time-domain response to a steady-state or transient sine wave."""
        if cfg.r_s <= 0:
            raise ValueError("R_S must be strictly positive.")
        cfg.circuit.validate()
        sync_dac = (cfg.mode == "transient")
        ts_us = validate_common_adc(cfg.fs, cfg.nb_points, n_channels=2, sync_dac=sync_dac)
        r0 = validate_range(cfg.range_gen)
        r1 = validate_range(cfg.range_clipper)

        t_theo = np.arange(cfg.nb_points, dtype=np.float64) / cfg.fs
        s_ac = generate_ac_waveform(
            t_theo, cfg.amplitude, cfg.freq, mode=cfg.mode, delay=cfg.delay
        )

        if self.simulate:
            if cfg.mode == "steady" and cfg.use_trigger:
                if abs(cfg.trig_level) < abs(cfg.amplitude):
                    phi0 = np.arcsin(cfg.trig_level / cfg.amplitude)
                    t_pre = cfg.trig_pretrigger / cfg.fs
                    s_ac = cfg.amplitude * np.sin(2.0 * np.pi * cfg.freq * (t_theo - t_pre) + phi0)
            v_rs, v_clipper = _simulate_clipper_circuit(
                s_ac, cfg.r_s, r0, r1, cfg.circuit
            )
            t = t_theo
        else:
            diff = [1, 1 if cfg.diff_clipper else 0]
            self.sys.config_entrees([0, 1], [r0, r1], diff=diff)
            self.sys.config_echantillon(ts_us, cfg.nb_points)

            if cfg.use_trigger:
                self.sys.config_trigger(
                    voie=0,
                    seuil=float(cfg.trig_level),
                    montant=1,
                    pretrigger=int(cfg.trig_pretrigger),
                )

            if cfg.mode == "steady":
                fs_dac_target = min(max(cfg.freq * 200.0, 10_000.0), 1_000_000.0)
                n_per = max(20, int(round(fs_dac_target / cfg.freq)))
                n_per = min(n_per, SP5_MAX_DAC_SAMPLES)
                ts_dac_us = 1e6 / (cfg.freq * n_per)
                t_per = np.arange(n_per, dtype=np.float64) * (ts_dac_us * 1e-6)
                s_per = cfg.amplitude * np.sin(2.0 * np.pi * cfg.freq * t_per)

                try:
                    self.sys.config_sortie(1, ts_dac_us, s_per, repetition=-1)
                    self.sys.declencher_sorties(1, 0)
                    time.sleep(max(0.03, 3.0 / cfg.freq))
                    self.sys.acquerir()
                    t_arr = self.sys.temps()
                    u_arr = self.sys.entrees()
                finally:
                    self.sys.stopper_sorties(1, 0)
                    self.sys.ecrire(1, 0.0, 2, 0.0)
            else:
                try:
                    self.sys.acquerir_avec_sorties(s_ac, None)
                    t_arr = self.sys.temps()
                    u_arr = self.sys.entrees()
                finally:
                    self.sys.ecrire(1, 0.0, 2, 0.0)

            t = t_arr[0]
            v_rs = u_arr[0]
            v_clipper = u_arr[1]

        v_gen = v_rs + v_clipper
        i_ma = (v_rs / cfg.r_s) * 1e3
        ts = datetime.now().isoformat(timespec="seconds")

        return ACResult(
            t=t,
            v_gen=v_gen,
            v_clipper=v_clipper,
            v_rs=v_rs,
            i_ma=i_ma,
            config=cfg,
            timestamp=ts,
            simulated=self.simulate,
        )


def save_result_hdf5(
    result: RampResult | ACResult,
    filepath: str | Path | None = None,
) -> Path:
    """
    Saves raw ADC channel recordings, derived signals, and all acquisition +
    clipper circuit parameters into a structured HDF5 (.h5) file.

    If `filepath` is None or points to an existing directory, an automatic
    filename embedding all current parameters is generated inside it.
    """
    if not H5PY_AVAILABLE:
        raise RuntimeError(
            "Module 'h5py' is required for HDF5 export. Install it via `pip install h5py`."
        )

    auto_name = build_measurement_filename(result, ext=".h5", include_timestamp=True)
    if filepath is None:
        path = Path(auto_name)
    else:
        candidate = Path(filepath)
        if candidate.is_dir():
            path = candidate / auto_name
        else:
            path = candidate

    path.parent.mkdir(parents=True, exist_ok=True)
    is_ramp = isinstance(result, RampResult)

    with h5py.File(path, "w") as h5f:
        # Root metadata attributes
        h5f.attrs["measurement_type"] = "iv_characteristic" if is_ramp else "ac_response"
        h5f.attrs["timestamp"] = result.timestamp
        h5f.attrs["simulated"] = bool(result.simulated)
        h5f.attrs["adc_resolution_bits"] = 12
        h5f.attrs["wiring"] = "SA1 -> R_S | Ch0 (EA0-EA4): V_RS | Ch1 (EA1-EA5): V_clipper"

        # 1. Raw ADC channels group
        grp_raw = h5f.create_group("raw_channels")
        ds_t = grp_raw.create_dataset("t_s", data=result.t, compression="gzip")
        ds_t.attrs["units"] = "s"
        ds_t.attrs["description"] = "ADC sampling timestamps"

        ds_ch0 = grp_raw.create_dataset("ch0_v_rs_V", data=result.v_rs, compression="gzip")
        ds_ch0.attrs["units"] = "V"
        ds_ch0.attrs["physical_channel"] = "EA0-EA4 (differential)"
        ds_ch0.attrs["description"] = "Raw voltage across series sense resistor R_S"

        ds_ch1 = grp_raw.create_dataset("ch1_v_clipper_V", data=result.v_clipper, compression="gzip")
        ds_ch1.attrs["units"] = "V"
        ds_ch1.attrs["physical_channel"] = (
            "EA1-EA5 (differential)" if result.config.diff_clipper else "EA1 (single-ended)"
        )
        ds_ch1.attrs["description"] = "Raw voltage across clipping dipole"

        raw_stack = np.vstack((result.v_rs, result.v_clipper))
        ds_stack = grp_raw.create_dataset("adc_raw_V", data=raw_stack, compression="gzip")
        ds_stack.attrs["units"] = "V"
        ds_stack.attrs["rows"] = ["ch0_v_rs_V", "ch1_v_clipper_V"]

        # 2. Derived quantities group
        grp_der = h5f.create_group("derived")
        ds_vgen = grp_der.create_dataset("v_gen_V", data=result.v_gen, compression="gzip")
        ds_vgen.attrs["units"] = "V"
        ds_vgen.attrs["formula"] = "ch0_v_rs_V + ch1_v_clipper_V"

        ds_ima = grp_der.create_dataset("i_mA", data=result.i_ma, compression="gzip")
        ds_ima.attrs["units"] = "mA"
        ds_ima.attrs["formula"] = "(ch0_v_rs_V / R_S_Ohm) * 1e3"

        # 3. Measurement & Circuit parameters group
        grp_params = h5f.create_group("parameters")
        grp_acq = grp_params.create_group("acquisition")
        cfg_dict = asdict(result.config)
        circuit_dict = cfg_dict.pop("circuit")
        for k, v in cfg_dict.items():
            grp_acq.attrs[k] = v

        grp_circ = grp_params.create_group("circuit")
        for k, v in circuit_dict.items():
            grp_circ.attrs[k] = v
        grp_circ.attrs["r_s_ohm"] = float(result.config.r_s)

    return path


def save_ramp_csv(result: RampResult, filepath: str | Path) -> Path:
    """Saves raw and derived I-V ramp data to a CSV file with metadata comments."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(result.config)
    circuit_dict = cfg_dict.pop("circuit")
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write("# Type: Hard_Clipping_IV_Characteristic\n")
        f.write(f"# Timestamp: {result.timestamp} (simulated={result.simulated})\n")
        for k, v in cfg_dict.items():
            f.write(f"# {k}: {v}\n")
        for k, v in circuit_dict.items():
            f.write(f"# circuit.{k}: {v}\n")
        writer = csv.writer(f, delimiter=",")
        writer.writerow(["t_s", "v_gen_V", "v_rs_V", "v_clipper_V", "i_mA"])
        for row in zip(result.t, result.v_gen, result.v_rs, result.v_clipper, result.i_ma):
            writer.writerow([f"{val:.8g}" for val in row])
    return path


def save_ac_csv(result: ACResult, filepath: str | Path) -> Path:
    """Saves raw and derived AC time-domain data to a CSV file with metadata comments."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(result.config)
    circuit_dict = cfg_dict.pop("circuit")
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write("# Type: Hard_Clipping_AC_Response\n")
        f.write(f"# Timestamp: {result.timestamp} (simulated={result.simulated})\n")
        for k, v in cfg_dict.items():
            f.write(f"# {k}: {v}\n")
        for k, v in circuit_dict.items():
            f.write(f"# circuit.{k}: {v}\n")
        writer = csv.writer(f, delimiter=",")
        writer.writerow(["t_s", "v_gen_V", "v_clipper_V", "v_rs_V", "i_mA"])
        for row in zip(result.t, result.v_gen, result.v_clipper, result.v_rs, result.i_ma):
            writer.writerow([f"{val:.8g}" for val in row])
    return path


def _add_circuit_cli_args(parser: argparse.ArgumentParser) -> None:
    """Adds clipper circuit component and diode mode arguments to a subparser."""
    parser.add_argument("--rp1", type=float, default=10.0, help="R_p1 (kOhm)")
    parser.add_argument("--rp2", type=float, default=10.0, help="R_p2 (kOhm)")
    parser.add_argument("--rk1", type=float, default=1.0, help="R_k1 (kOhm)")
    parser.add_argument("--rk2", type=float, default=1.0, help="R_k2 (kOhm)")
    parser.add_argument("--ralpha1", type=float, default=5.0, help="R_alpha1 (kOhm)")
    parser.add_argument("--ralpha2", type=float, default=5.0, help="R_alpha2 (kOhm)")
    parser.add_argument("--cgamma1", type=float, default=10.0, help="C_gamma1 (nF)")
    parser.add_argument("--cgamma2", type=float, default=10.0, help="C_gamma2 (nF)")
    parser.add_argument("--d1-mode", choices=VALID_DIODE_MODES, default="mode1", help="Diode 1 switch")
    parser.add_argument("--d2-mode", choices=VALID_DIODE_MODES, default="mode1", help="Diode 2 switch")


def _circuit_from_args(args: argparse.Namespace) -> ClipperCircuitParams:
    return ClipperCircuitParams(
        r_p1_kohm=args.rp1,
        r_p2_kohm=args.rp2,
        r_k1_kohm=args.rk1,
        r_k2_kohm=args.rk2,
        r_alpha1_kohm=args.ralpha1,
        r_alpha2_kohm=args.ralpha2,
        c_gamma1_nf=args.cgamma1,
        c_gamma2_nf=args.cgamma2,
        diode1_mode=args.d1_mode,
        diode2_mode=args.d2_mode,
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI controller for Sysam-SP5 hard-clipping measurements (HDF5/CSV)."
    )
    parser.add_argument(
        "--simulate", action="store_true",
        help="Run physical circuit simulation without connected SP5 hardware."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # I-V subcommand
    p_iv = sub.add_parser("iv", help="Measure I-V characteristic using a low-frequency ramp.")
    p_iv.add_argument("--vpos", type=float, default=5.0, help="Positive ramp amplitude V+ (V)")
    p_iv.add_argument("--vneg", type=float, default=5.0, help="Negative ramp amplitude V- (V)")
    p_iv.add_argument("--freq", type=float, default=1.0, help="Ramp frequency (Hz)")
    p_iv.add_argument("--fs", type=float, default=10_000.0, help="ADC sampling frequency (Hz)")
    p_iv.add_argument("--npts", type=int, default=10_000, help="Number of ADC samples")
    p_iv.add_argument("--rs", type=float, default=10_000.0, help="Series resistance R_S (Ohm)")
    p_iv.add_argument(
        "--out", type=str, default=None,
        help="Output .h5 (or .csv) file or target directory. Defaults to auto-named .h5."
    )
    _add_circuit_cli_args(p_iv)

    # AC subcommand
    p_ac = sub.add_parser("ac", help="Measure time-domain response to a sine wave.")
    p_ac.add_argument("--mode", choices=["steady", "transient"], default="steady")
    p_ac.add_argument("--amp", type=float, default=5.0, help="Sine peak amplitude (V)")
    p_ac.add_argument("--freq", type=float, default=500.0, help="Sine frequency (Hz)")
    p_ac.add_argument("--fs", type=float, default=50_000.0, help="ADC sampling frequency (Hz)")
    p_ac.add_argument("--npts", type=int, default=5_000, help="Number of ADC samples")
    p_ac.add_argument("--rs", type=float, default=10_000.0, help="Series resistance R_S (Ohm)")
    p_ac.add_argument("--delay", type=float, default=0.002, help="Transient start delay (s)")
    p_ac.add_argument("--trigger", action="store_true", help="Enable hardware trigger on Ch 0")
    p_ac.add_argument("--trig-level", type=float, default=0.1, help="Trigger threshold (V)")
    p_ac.add_argument("--pretrigger", type=int, default=250, help="Pre-trigger sample count")
    p_ac.add_argument(
        "--out", type=str, default=None,
        help="Output .h5 (or .csv) file or target directory. Defaults to auto-named .h5."
    )
    _add_circuit_cli_args(p_ac)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    circuit = _circuit_from_args(args)

    with SP5ClipperBench(simulate=args.simulate) as bench:
        if args.command == "iv":
            cfg = RampConfig(
                v_pos=args.vpos,
                v_neg=args.vneg,
                freq=args.freq,
                fs=args.fs,
                nb_points=args.npts,
                r_s=args.rs,
                circuit=circuit,
            )
            res = bench.measure_iv_ramp(cfg)
            if args.out and args.out.lower().endswith(".csv"):
                out_path = save_ramp_csv(res, args.out)
            else:
                out_path = save_result_hdf5(res, args.out)
            print(f"[OK] I-V measurement complete ({len(res.t)} pts, fs={cfg.fs} Hz, R_S={cfg.r_s} Ohm)")
            print(f"     V_clipper : [{res.v_clipper.min():.3f} V, {res.v_clipper.max():.3f} V]")
            print(f"     Current I : [{res.i_ma.min():.3f} mA, {res.i_ma.max():.3f} mA]")
            print(f"     Saved to  : {out_path.resolve()}")

        elif args.command == "ac":
            cfg = ACConfig(
                mode=args.mode,
                amplitude=args.amp,
                freq=args.freq,
                fs=args.fs,
                nb_points=args.npts,
                r_s=args.rs,
                delay=args.delay,
                use_trigger=args.trigger,
                trig_level=args.trig_level,
                trig_pretrigger=args.pretrigger,
                circuit=circuit,
            )
            res = bench.measure_ac(cfg)
            if args.out and args.out.lower().endswith(".csv"):
                out_path = save_ac_csv(res, args.out)
            else:
                out_path = save_result_hdf5(res, args.out)
            print(f"[OK] AC measurement ({cfg.mode}) complete ({len(res.t)} pts, f={cfg.freq} Hz, fs={cfg.fs} Hz)")
            print(f"     V_gen     : [{res.v_gen.min():.3f} V, {res.v_gen.max():.3f} V]")
            print(f"     V_clipper : [{res.v_clipper.min():.3f} V, {res.v_clipper.max():.3f} V]")
            print(f"     Saved to  : {out_path.resolve()}")


if __name__ == "__main__":
    main()
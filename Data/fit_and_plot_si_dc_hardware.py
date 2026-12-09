#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
RUBBER ZENER — GLOBAL EBERS-MOLL FIT & EXPERIMENTAL DC FIGURE FOR SI
===============================================================================
Reads Sysam-SP5 DC HDF5 acquisitions (`iv_*.h5`) from:
  - Data/DC/Alpha/
  - Data/DC/Knee/
  - Data/DC/Rp/
Uses `rubber_zener_core.solve_ebers_moll_step` directly inside a global
Levenberg-Marquardt (`lmfit`) optimization across all DC traces simultaneously:
  - Shared global semiconductor parameters: log10(Is), Bf, Br (BJT) and
    log10(IsD), Rd (Schottky diode).
  - Global nominal 50 kOhm potentiometer track resistance `R_pot_tot`
    bounded within standard carbon-track manufacturer tolerance (+/- 20%).
  - Per-trace passive components (R_up = R_alpha1, R_k, R_p, R_s) bounded
    within +/- 1% of the multimeter-measured values stored in each HDF5 file.
  - No stopper resistors (R_T1 = R_T2 = 0): R_up = R_alpha1 and
    R_low = max(R_pot_tot - R_up, 1.0 Ohm).
Generates the 3-column static DC composite figure (`fig_si_dc_hardware.png`
and `.pdf`) with residual panels for the median curve of each regime.
===============================================================================
"""

from __future__ import annotations

from pathlib import Path
import sys
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from lmfit import Parameters, minimize, fit_report

# Import unified solver engine from ../NumericalSimulation/rubber_zener_core.py
SCRIPT_DIR = Path(__file__).resolve().parent
NUMSIM_DIR = SCRIPT_DIR.parent / "NumericalSimulation"
if str(NUMSIM_DIR) not in sys.path:
    sys.path.insert(0, str(NUMSIM_DIR))

import rubber_zener_core as rz_core  # noqa: E402

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
BASE_DIR = SCRIPT_DIR / "DC"
OUT_PNG = SCRIPT_DIR / "fig_si_dc_hardware.png"
OUT_PDF = SCRIPT_DIR / "fig_si_dc_hardware.pdf"
SI_FIG_DIR = NUMSIM_DIR / "figure" / "SI"

R_POT_NOMINAL = 50.0e3  # Nominal 50 kOhm potentiometer value
TOL_POT_TRACK = 0.20    # +/- 20% standard carbon-track potentiometer tolerance
TOL_PASSIVES = 0.01     # +/- 1% tolerance around multimeter-measured resistors
VT_THERMAL = 0.02585    # Thermal voltage at ~27 °C (V)
N_BINS_FIT = 140        # Voltage bins per DC trace for uniform weighting
N_BINS_PLOT = 180       # Voltage bins per DC trace for clean plotting


# =============================================================================
# 2. HDF5 LOADER & DATA BINNING
# =============================================================================
def _decode_attr(val):
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def load_h5(filepath: Path) -> dict:
    with h5py.File(filepath, "r") as h5f:
        t_s = np.asarray(h5f["raw_channels"]["t_s"][:], dtype=np.float64)
        ch0 = np.asarray(h5f["raw_channels"]["ch0_v_rs_V"][:], dtype=np.float64)
        ch1 = np.asarray(h5f["raw_channels"]["ch1_v_clipper_V"][:], dtype=np.float64)

        acq = {}
        circ = {}
        if "parameters" in h5f:
            if "acquisition" in h5f["parameters"]:
                acq = {k: _decode_attr(v) for k, v in h5f["parameters"]["acquisition"].attrs.items()}
            if "circuit" in h5f["parameters"]:
                circ = {k: _decode_attr(v) for k, v in h5f["parameters"]["circuit"].attrs.items()}

        r_s_ohm = float(circ.get("r_s_ohm", acq.get("r_s", 10_000.0)))
        if "derived" in h5f and "v_gen_V" in h5f["derived"]:
            v_gen = np.asarray(h5f["derived"]["v_gen_V"][:], dtype=np.float64)
        else:
            v_gen = ch0 + ch1

        # Remove tiny ADC zero-point offset near V_gen ~ 0 (~1 mV)
        zero_mask = np.abs(v_gen) < 0.02
        if np.any(zero_mask):
            ch0_corr = ch0 - np.mean(ch0[zero_mask])
            ch1_corr = ch1 - np.mean(ch1[zero_mask])
        else:
            ch0_corr = ch0
            ch1_corr = ch1

        v_gen_corr = ch0_corr + ch1_corr
        i_mA_corr = (ch0_corr / r_s_ohm) * 1e3

        # Subtract finite Ch1 differential input-impedance leakage measured on V_out < -0.5 V
        neg_mask = ch1_corr < -0.5
        if np.sum(neg_mask) > 20:
            g_leak_mA_per_V = float(np.polyfit(ch1_corr[neg_mask], i_mA_corr[neg_mask], 1)[0])
            if g_leak_mA_per_V > 0.0:
                i_mA_corr = i_mA_corr - g_leak_mA_per_V * ch1_corr

    return {
        "path": filepath,
        "t_s": t_s,
        "v_out": ch1_corr,
        "v_gen": v_gen_corr,
        "i_mA": i_mA_corr,
        "r_s_ohm": r_s_ohm,
        "acq": acq,
        "circ": circ,
    }


def bin_positive_iv(v_gen: np.ndarray, v_out: np.ndarray, i_mA: np.ndarray, n_bins: int):
    """Extracts the positive half-wave I(V_out) branch and averages ADC quantization noise."""
    mask = (v_gen >= 0.0) & (v_out >= 0.0)
    vo = v_out[mask]
    io = i_mA[mask]
    if len(vo) == 0:
        return np.array([]), np.array([])

    bins = np.linspace(0.0, vo.max(), n_bins + 1)
    idx = np.digitize(vo, bins)
    vo_b, io_b = [], []
    for k in range(1, len(bins)):
        sel = (idx == k)
        if np.any(sel):
            vo_b.append(np.mean(vo[sel]))
            io_b.append(np.mean(io[sel]))
    return np.asarray(vo_b), np.asarray(io_b)


# =============================================================================
# 3. CORE-BACKED STATIC DC EVALUATION (DELEGATING TO `rubber_zener_core`)
# =============================================================================
def _sync_core_constants(Is: float, Bf: float, Br: float, IsD: float, Rd: float, Vt: float = VT_THERMAL) -> None:
    """Updates `rubber_zener_core.CONSTANTS` with current semiconductor parameters."""
    rz_core.CONSTANTS["Vt"] = Vt
    rz_core.CONSTANTS["Is"] = Is
    rz_core.CONSTANTS["Bf"] = Bf
    rz_core.CONSTANTS["Br"] = Br
    rz_core.CONSTANTS["IsD"] = IsD
    rz_core.CONSTANTS["Rd"] = Rd


def solve_dc_sweep_via_core(
    vin_grid: np.ndarray,
    Is: float,
    Bf: float,
    Br: float,
    IsD: float,
    Rd: float,
    R_up: float,
    R_low: float,
    R_k: float,
    R_p: float,
    R_in: float = 10_000.0,
    Vt: float = VT_THERMAL,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes static (V_out, I_mA) across `vin_grid >= 0` by calling
    `rubber_zener_core.solve_ebers_moll_step` directly with C = 0.
    """
    _sync_core_constants(Is, Bf, Br, IsD, Rd, Vt=Vt)
    R_s_tot = R_in + R_k + Rd

    v_out = np.zeros_like(vin_grid)
    i_mA = np.zeros_like(vin_grid)
    X = np.zeros(4, dtype=np.float64)

    for idx, vin in enumerate(vin_grid):
        X = rz_core.solve_ebers_moll_step(
            X, float(vin), 1.0, 0.0, R_up, R_low, R_p, R_s_tot,
            cap_pos="up", use_adaa=False, line_search=False,
        )
        evd = np.exp(np.clip(X[3] / Vt, -100.0, 80.0))
        iD = IsD * (evd - 1.0)
        v_out[idx] = vin - R_in * iD
        i_mA[idx] = iD * 1000.0

    return v_out, i_mA


def eval_model_iv(
    v_out_target: np.ndarray,
    Is: float, Bf: float, Br: float, IsD: float, Rd: float,
    R_up: float, R_low: float, R_k: float, R_p: float, R_in: float,
    v_in_max: float = 9.0,
) -> np.ndarray:
    """Evaluates modeled current I_in (mA) at `v_out_target`."""
    vin_grid = np.linspace(0.0, max(v_in_max * 1.05, 9.0), 240)
    vo_arr, io_arr = solve_dc_sweep_via_core(vin_grid, Is, Bf, Br, IsD, Rd, R_up, R_low, R_k, R_p, R_in=R_in)
    vo_unique, idx = np.unique(vo_arr, return_index=True)
    io_unique = io_arr[idx]
    fn = interp1d(vo_unique, io_unique, kind="cubic", bounds_error=False, fill_value=(0.0, io_unique[-1]))
    return fn(v_out_target)


# =============================================================================
# 4. GLOBAL MULTI-TRACE LMFIT OPTIMIZATION
# =============================================================================
def collect_all_dc_traces(base_dir: Path) -> list[dict]:
    """Loads all `iv_*.h5` files across Alpha/, Knee/, and Rp/."""
    traces = []
    for folder_name, sort_key in [("Alpha", "r_alpha1_kohm"), ("Knee", "r_k1_kohm"), ("Rp", "r_p1_kohm")]:
        folder = base_dir / folder_name
        files = sorted(folder.glob("iv_*.h5"))
        loaded = [load_h5(p) for p in files]
        loaded.sort(key=lambda d: float(d["circ"].get(sort_key, 0.0)))
        for idx, d in enumerate(loaded):
            vo_fit, io_fit = bin_positive_iv(d["v_gen"], d["v_out"], d["i_mA"], n_bins=N_BINS_FIT)
            vo_plt, io_plt = bin_positive_iv(d["v_gen"], d["v_out"], d["i_mA"], n_bins=N_BINS_PLOT)
            d["folder"] = folder_name
            d["sort_key"] = sort_key
            d["order_idx"] = idx
            d["vo_fit"] = vo_fit
            d["io_fit"] = io_fit
            d["vo_plt"] = vo_plt
            d["io_plt"] = io_plt
            d["v_gen_max"] = float(np.max(d["v_gen"]))
            traces.append(d)
    return traces


def build_global_parameters(traces: list[dict]) -> Parameters:
    """Initializes shared BJT/Schottky parameters, nominal 50k pot track, and +/-1% passives."""
    params = Parameters()

    # 1. Global shared semiconductor parameters (unknown BJT + BAT54)
    params.add("log_Is",  value=-14.15, min=-16.0, max=-12.0)
    params.add("Bf",      value=450.0,  min=50.0,  max=900.0)
    params.add("Br",      value=2.88,   min=0.2,   max=15.0)
    params.add("log_IsD", value=np.log10(21.0e-9), min=-9.0, max=-6.5)
    params.add("Rd",      value=1.0,    min=0.0,   max=30.0)

    # Global total potentiometer track resistance: 50 kOhm +/- 20% (carbon-track spec)
    r_max_obs = max(float(t["circ"].get("r_alpha1_kohm", 0.0)) * 1e3 for t in traces)
    r_pot_min = max(R_POT_NOMINAL * (1.0 - TOL_POT_TRACK), r_max_obs + 100.0)
    r_pot_max = R_POT_NOMINAL * (1.0 + TOL_POT_TRACK)
    params.add(
        "R_pot_tot",
        value=max(46.0e3, r_max_obs + 1.0e3),
        min=r_pot_min,
        max=r_pot_max,
    )

    # 2. Local per-trace passive tolerances (+/- 1% around multimeter-measured values)
    for i, tr in enumerate(traces):
        prefix = f"t{i}_"
        c = tr["circ"]
        r_up_nom = float(c.get("r_alpha1_kohm", 0.0)) * 1e3
        r_k_nom  = float(c.get("r_k1_kohm", 0.0)) * 1e3
        r_p_nom  = float(c.get("r_p1_kohm", 0.0)) * 1e3

        params.add(f"{prefix}d_Rup", value=0.0, min=-TOL_PASSIVES, max=TOL_PASSIVES, vary=(r_up_nom > 0))
        params.add(f"{prefix}d_Rk",  value=0.0, min=-TOL_PASSIVES, max=TOL_PASSIVES, vary=(r_k_nom > 0))
        params.add(f"{prefix}d_Rp",  value=0.0, min=-TOL_PASSIVES, max=TOL_PASSIVES, vary=(r_p_nom > 0))
        params.add(f"{prefix}d_Rs",  value=0.0, min=-TOL_PASSIVES, max=TOL_PASSIVES, vary=True)

    return params


def get_trace_resolved_passives(params: Parameters, idx: int, tr: dict) -> tuple[float, float, float, float, float]:
    """Returns (R_up, R_low, R_k, R_p, R_s) in Ohms for trace `idx`."""
    prefix = f"t{idx}_"
    c = tr["circ"]
    r_pot = params["R_pot_tot"].value

    r_up = float(c.get("r_alpha1_kohm", 0.0)) * 1e3 * (1.0 + params[f"{prefix}d_Rup"].value)
    r_low = max(r_pot - r_up, 1.0)
    r_k = float(c.get("r_k1_kohm", 0.0)) * 1e3 * (1.0 + params[f"{prefix}d_Rk"].value)
    r_p = float(c.get("r_p1_kohm", 0.0)) * 1e3 * (1.0 + params[f"{prefix}d_Rp"].value)
    r_s = tr["r_s_ohm"] * (1.0 + params[f"{prefix}d_Rs"].value)
    return r_up, r_low, r_k, r_p, r_s


def global_dc_residual(params: Parameters, traces: list[dict]) -> np.ndarray:
    Is  = 10.0 ** params["log_Is"].value
    Bf  = params["Bf"].value
    Br  = params["Br"].value
    IsD = 10.0 ** params["log_IsD"].value
    Rd  = params["Rd"].value

    res_all = []
    sigma_i_mA = 0.002  # ~2 uA current noise floor

    for i, tr in enumerate(traces):
        r_up, r_low, r_k, r_p, r_s = get_trace_resolved_passives(params, i, tr)
        io_pred = eval_model_iv(
            tr["vo_fit"], Is, Bf, Br, IsD, Rd, r_up, r_low, r_k, r_p, r_s, v_in_max=tr["v_gen_max"]
        )
        res_all.append((tr["io_fit"] - io_pred) / sigma_i_mA)

    return np.concatenate(res_all)


# =============================================================================
# 5. MAIN EXECUTION & COMPOSITE PLOTTING (DC ONLY)
# =============================================================================
def main():
    traces = collect_all_dc_traces(BASE_DIR)
    if not traces:
        raise FileNotFoundError(f"No iv_*.h5 files found under {BASE_DIR.resolve()}/{{Alpha,Knee,Rp}}")

    print("=" * 84)
    print(f"GLOBAL EBERS-MOLL DC FIT ACROSS {len(traces)} EXPERIMENTAL TRACES (+/-{TOL_PASSIVES*100:.0f}% PASSIVES)")
    print("=" * 84)

    params = build_global_parameters(traces)
    n_free = sum(1 for p in params.values() if p.vary)
    print(f"Total free parameters: {n_free} (5 global semiconductor + 1 R_pot_tot + {n_free - 6} local +/-1% passives)")

    result = minimize(global_dc_residual, params, args=(traces,), method="leastsq", max_nfev=600)
    print("\n" + fit_report(result))

    p_opt = result.params
    Is_opt   = 10.0 ** p_opt["log_Is"].value
    Bf_opt   = p_opt["Bf"].value
    Br_opt   = p_opt["Br"].value
    IsD_opt  = 10.0 ** p_opt["log_IsD"].value
    Rd_opt   = p_opt["Rd"].value
    Rpot_opt = p_opt["R_pot_tot"].value
    pot_dev_pct = 100.0 * (Rpot_opt - R_POT_NOMINAL) / R_POT_NOMINAL

    print("-" * 84)
    print("IDENTIFIED GLOBAL SEMICONDUCTOR & POTENTIOMETER PARAMETERS:")
    print(f"  BJT Is      = {Is_opt:.3e} A (log10 Is = {p_opt['log_Is'].value:.3f})")
    print(f"  BJT Beta_F  = {Bf_opt:.1f}")
    print(f"  BJT Beta_R  = {Br_opt:.2f}")
    print(f"  BAT54 Is,D  = {IsD_opt:.3e} A (log10 IsD = {p_opt['log_IsD'].value:.3f})")
    print(f"  BAT54 Rd    = {Rd_opt:.2f} Ohm")
    print(f"  R_pot_tot   = {Rpot_opt/1e3:.3f} kOhm ({pot_dev_pct:+.1f}% vs. 50 kOhm nominal)")
    print("-" * 84)

    columns = [
        {"letter": "A", "title": r"Regime A: Threshold Scaling ($\gamma$ translation)", "folder": "Alpha"},
        {"letter": "B", "title": r"Regime B: Soft-Knee Transition ($R_K$ compression)", "folder": "Knee"},
        {"letter": "C", "title": r"Regime C: Collector Current Plateau ($R_P$ saturation)", "folder": "Rp"},
    ]

    fig = plt.figure(figsize=(15.0, 5.2))
    outer_grid = fig.add_gridspec(
        1, 3, wspace=0.25, left=0.06, right=0.98, top=0.91, bottom=0.12,
    )

    colors = ["darkblue", "crimson", "forestgreen", "darkorange"]
    all_rmse_uA = []
    all_nrmse_pct = []

    for col_idx, col_cfg in enumerate(columns):
        gs_col = outer_grid[0, col_idx].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.08)
        ax_main = fig.add_subplot(gs_col[0])
        ax_res = fig.add_subplot(gs_col[1], sharex=ax_main)
        ax_main.tick_params(labelbottom=False)

        col_items = [(i, tr) for i, tr in enumerate(traces) if tr["folder"] == col_cfg["folder"]]
        median_idx = len(col_items) // 2
        y_max_all = 0.0
        x_max_all = 0.0

        print(f"\n[{col_cfg['letter']}] {col_cfg['title']}:")

        for k, (global_idx, tr) in enumerate(col_items):
            col = colors[k % len(colors)]
            r_up, r_low, r_k, r_p, r_s = get_trace_resolved_passives(p_opt, global_idx, tr)
            c_nom = tr["circ"]

            if col_cfg["folder"] == "Alpha":
                alpha_val = min(r_up / Rpot_opt, 1.0)
                lbl_param = f"$R_{{up}}={c_nom['r_alpha1_kohm']:.2f}\\,\\mathrm{{k\\Omega}}$ ($\\alpha={alpha_val:.2f}$)"
            elif col_cfg["folder"] == "Knee":
                lbl_param = f"$R_K={c_nom['r_k1_kohm']:.2f}\\,\\mathrm{{k\\Omega}}$"
            else:
                lbl_param = f"$R_P={c_nom['r_p1_kohm']:.2f}\\,\\mathrm{{k\\Omega}}$"

            vo_exp = tr["vo_plt"]
            io_exp = tr["io_plt"]
            io_mod_aligned = eval_model_iv(
                vo_exp, Is_opt, Bf_opt, Br_opt, IsD_opt, Rd_opt, r_up, r_low, r_k, r_p, r_s,
                v_in_max=tr["v_gen_max"],
            )

            rmse_mA = float(np.sqrt(np.mean((io_exp - io_mod_aligned) ** 2)))
            nrmse_pct = 100.0 * rmse_mA / max(float(np.std(io_exp)), 1e-9)
            all_rmse_uA.append(rmse_mA * 1e3)
            all_nrmse_pct.append(nrmse_pct)
            print(f"  {lbl_param:38s} -> RMSE = {rmse_mA*1e3:6.2f} uA | NRMSE = {nrmse_pct:5.2f}%")

            y_max_all = max(y_max_all, float(np.max(io_exp)) * 1.12)
            x_max_all = max(x_max_all, float(np.max(vo_exp)) * 1.02)

            v_smooth = np.linspace(0.0, float(np.max(vo_exp)), 250)
            io_mod_smooth = eval_model_iv(
                v_smooth, Is_opt, Bf_opt, Br_opt, IsD_opt, Rd_opt, r_up, r_low, r_k, r_p, r_s,
                v_in_max=tr["v_gen_max"],
            )

            ax_main.plot(vo_exp, io_exp, color=col, lw=2.2, alpha=0.65, label=f"Exp.: {lbl_param}")
            ax_main.plot(v_smooth, io_mod_smooth, color=col, ls="--", lw=1.4, label=f"Model: {lbl_param}")

            # Median trace: plot DC current residual
            if k == median_idx:
                res_mA = io_exp - io_mod_aligned
                ax_res.plot(vo_exp, res_mA, color=col, lw=1.4, label=f"Residual (RMSE={rmse_mA*1e3:.1f} $\\mu$A)")

        ax_main.set_title(f"({col_cfg['letter']}) {col_cfg['title']}", fontsize=10.5, fontweight="bold", pad=6)
        ax_main.set_ylabel(r"Current $I_{\mathrm{in}}$ (mA)", fontsize=10.5)
        ax_main.legend(fontsize=6.6, loc="upper left", framealpha=0.9)
        ax_main.grid(True, ls=":", alpha=0.5)
        ax_main.set_xlim(0.0, x_max_all)
        if y_max_all > 0:
            ax_main.set_ylim(0.0, y_max_all)

        ax_res.set_ylabel("Error (mA)", fontsize=10.5)
        ax_res.set_xlabel(r"Output Voltage $V_{\mathrm{out}}$ (V)", fontsize=10.5)
        ax_res.axhline(0, color="black", lw=0.8, ls="--")
        ax_res.legend(fontsize=6.8, loc="lower right", framealpha=0.9)
        ax_res.grid(True, ls=":", alpha=0.5)

    print(f"\nOverall DC fit across {len(traces)} curves: "
          f"Mean RMSE = {np.mean(all_rmse_uA):.2f} uA (Max = {np.max(all_rmse_uA):.2f} uA) | "
          f"Mean NRMSE = {np.mean(all_nrmse_pct):.2f}%")

    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    if SI_FIG_DIR.exists():
        fig.savefig(SI_FIG_DIR / OUT_PNG.name, dpi=300)
    print(f"[OK] Saved '{OUT_PNG}' & '{OUT_PDF}'")
    plt.show()


if __name__ == "__main__":
    main()

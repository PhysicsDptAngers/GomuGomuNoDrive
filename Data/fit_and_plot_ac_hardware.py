#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
RUBBER ZENER — GLOBAL DUAL-BRANCH AC EBERS-MOLL FIT & PAPER/SI FIGURES
===============================================================================
Reads Sysam-SP5 dual-branch AC HDF5 acquisitions (`M*_ac_*.h5`) from `Data/AC/`
and delegates all ODE steps directly to `rubber_zener_core.solve_ebers_moll_step`.

Handles mixed ADC wiring transparently:
  - "Vgen" : ch0 = Vin (buffer/generator output), ch1 = Vout (clipper)
  - "Rs"   : ch0 = V_Rs (differential across R_S), ch1 = Vout => Vin = ch0 + ch1
===============================================================================
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import time
import h5py
import numpy as np
import matplotlib.pyplot as plt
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
AC_DIR = SCRIPT_DIR / "AC"
SI_FIG_DIR = NUMSIM_DIR / "figure" / "SI"
MAIN_FIG_OUT = SCRIPT_DIR / "fig_reactive_modes"

# Câblage ADC par fichier :
#   "auto" : teste "Vgen" (Vin = ch0) et "Rs" (Vin = ch0 + ch1) et prend le meilleur
#   "Vgen" : force Vin = ch0
#   "Rs"   : force Vin = ch0 + ch1
DEFAULT_WIRING = "auto"
WIRING_OVERRIDE: dict[str, str] = {}

# Exclusion manuelle ou automatique d'outliers hors du fit Stage 1
EXCLUDE_IDS: list[str] = []
EXCLUDE_PREAUDIT_OUTLIERS = True
PREAUDIT_OUTLIER_NRMSE_PCT = 25.0

# Diagnostic non destructif des inversions de branches / potentiomètres
AUTO_APPLY_BEST_PERM = False
AUTO_FIX_MODE_MISMATCH = False

# False = fit global épuré à 10 paramètres ; True = ajoute +/-1% sur chaque Ra/Rp/Rk
FIT_LOCAL_RESISTORS = False

# Décharge non linéaire exacte de la branche inactive (alignée sur le solveur 8D)
EXACT_CROSS_DISCHARGE = True

# Valeurs nominales & tolérances composants (potentiomètres mesurés ~ 44 kOhm)
R_POT_NOMINAL = 44.0e3
TOL_POT_TRACK = 0.15    # +/- 15% autour de 44 kOhm -> [37.4 kOhm, 50.6 kOhm]
TOL_RESISTOR = 0.01     # +/- 1% résistances mesurées au multimètre
TOL_CAP = 0.03          # +/- 3% capacités mesurées à l'impédancemètre
VT_THERMAL = 0.02585    # Tension thermique (~27 °C)
RD_FIXED = 1.0          # Résistance série BAT54 (négligeable devant Rs = 9.99 kOhm)

# Fenêtre d'évaluation et chauffe (warm-up)
N_EVAL_PERIODS = 2.0
N_WARMUP_FIT = 5
N_WARMUP_FINAL = 10
TARGET_PTS_PER_CYCLE_FIT = 80

# Traces sélectionnées pour la figure 2 panneaux de main.tex (`fig_reactive_modes`)
MAIN_PAPER_SELECTORS = [
    ("M9_", r"Reactive modes ($+$: Mode 2, $-$: Mode 1; $f = 400\,\mathrm{Hz}$)"),
    ("M10_", r"Flipped modes ($+$: Mode 1, $-$: Mode 2) + $R_K, R_P$ ($f = 400\,\mathrm{Hz}$)"),
]


# =============================================================================
# 2. HDF5 LOADER & DUAL-WIRING CANDIDATE BUILDER
# =============================================================================
def _decode_attr(val):
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def _extract_sort_key(filepath: Path) -> tuple[int, str]:
    m = re.match(r"^M(\d+)_", filepath.name)
    return (int(m.group(1)) if m else 999, filepath.name)


def _prepare_vin_candidate(t_s: np.ndarray, ch1: np.ndarray, vin_raw: np.ndarray,
                           freq: float, dt: float, fs: float) -> dict:
    """Computes sine fit, evaluation window alignment, and FFT frequency for a candidate Vin."""
    w = 2.0 * np.pi * freq
    M = np.column_stack([np.cos(w * t_s), np.sin(w * t_s), np.ones_like(t_s)])
    coeffs, _, _, _ = np.linalg.lstsq(M, vin_raw, rcond=None)
    sine_resid_mV = float(np.std(vin_raw - M @ coeffs)) * 1e3
    amp_meas = float(np.hypot(coeffs[0], coeffs[1]))
    phi_sin = float(np.arctan2(coeffs[0], coeffs[1]))

    spec = np.abs(np.fft.rfft(vin_raw - np.mean(vin_raw)))
    freq_fft = float(np.fft.rfftfreq(len(vin_raw), d=dt)[np.argmax(spec)])

    pts_per_cycle = int(round(fs / freq))
    n_eval = max(20, int(round(N_EVAL_PERIODS * pts_per_cycle)))
    t_target = t_s[-1] - (N_EVAL_PERIODS + 0.5) / freq
    k_start = int(np.floor((w * t_target + phi_sin) / (2.0 * np.pi)))
    t0 = (2.0 * np.pi * k_start - phi_sin) / w
    i0 = int(np.clip(round(t0 / dt), 0, max(0, len(t_s) - n_eval - 2)))

    return {
        "vin_raw": vin_raw,
        "sine_resid_mV": sine_resid_mV,
        "amp_meas": amp_meas,
        "freq_fft": freq_fft,
        "i0": i0,
        "n_eval": n_eval,
        "t_rel_ms": (t_s[i0 : i0 + n_eval] - t_s[i0]) * 1e3,
        "vout_win": ch1[i0 : i0 + n_eval],
    }


def apply_wiring_choice(tr: dict, mode: str, source_tag: str) -> None:
    """Activates either 'Vgen' (vin = ch0) or 'Rs' (vin = ch0 + ch1) on `tr`."""
    cand = tr["candidates"][mode]
    tr["wiring_mode"] = mode
    tr["wiring_tag"] = source_tag
    for k, v in cand.items():
        tr[k] = v


def load_ac_h5(filepath: Path) -> dict:
    with h5py.File(filepath, "r") as h5f:
        t_s = np.asarray(h5f["raw_channels"]["t_s"][:], dtype=np.float64)
        ch0 = np.asarray(h5f["raw_channels"]["ch0_v_rs_V"][:], dtype=np.float64)
        ch1 = np.asarray(h5f["raw_channels"]["ch1_v_clipper_V"][:], dtype=np.float64)

        acq, circ = {}, {}
        if "parameters" in h5f:
            if "acquisition" in h5f["parameters"]:
                acq = {k: _decode_attr(v) for k, v in h5f["parameters"]["acquisition"].attrs.items()}
            if "circuit" in h5f["parameters"]:
                circ = {k: _decode_attr(v) for k, v in h5f["parameters"]["circuit"].attrs.items()}

    dt = float(t_s[1] - t_s[0])
    fs = 1.0 / dt
    freq = float(acq.get("freq", 500.0))
    amp_nom = float(acq.get("amplitude", 6.0))
    pts_per_cycle = int(round(fs / freq))
    decim_fit = max(1, pts_per_cycle // TARGET_PTS_PER_CYCLE_FIT)

    def _mode_to_pos(m_str: str) -> str:
        return "down" if "2" in str(m_str) else "up"

    m_match = re.match(r"^(M\d+)_", filepath.name)
    short_id = m_match.group(1) if m_match else filepath.stem[:6]

    candidates = {
        "Vgen": _prepare_vin_candidate(t_s, ch1, ch0, freq, dt, fs),
        "Rs": _prepare_vin_candidate(t_s, ch1, ch0 + ch1, freq, dt, fs),
    }

    tr = {
        "path": filepath,
        "short_id": short_id,
        "acq": acq,
        "circ": circ,
        "t_s": t_s,
        "ch0": ch0,
        "ch1": ch1,
        "dt": dt,
        "fs": fs,
        "freq": freq,
        "amp_nom": amp_nom,
        "decim_fit": decim_fit,
        "candidates": candidates,
        "pos_up_h5": _mode_to_pos(circ.get("diode1_mode", "mode1")),
        "pos_dn_h5": _mode_to_pos(circ.get("diode2_mode", "mode1")),
        "pos_up": _mode_to_pos(circ.get("diode1_mode", "mode1")),
        "pos_dn": _mode_to_pos(circ.get("diode2_mode", "mode1")),
        "perm_applied": "orig",
        "excluded": False,
        "r_s_nom": float(circ.get("r_s_ohm", acq.get("r_s", 9990.0))),
        "ra1_nom": float(circ.get("r_alpha1_kohm", 12.0)) * 1e3,
        "ra2_nom": float(circ.get("r_alpha2_kohm", 24.0)) * 1e3,
        "rk1_nom": float(circ.get("r_k1_kohm", 0.0)) * 1e3,
        "rk2_nom": float(circ.get("r_k2_kohm", 0.0)) * 1e3,
        "rp1_nom": float(circ.get("r_p1_kohm", 0.0)) * 1e3,
        "rp2_nom": float(circ.get("r_p2_kohm", 0.0)) * 1e3,
        "cg1_nom": float(circ.get("c_gamma1_nf", 0.0)) * 1e-9,
        "cg2_nom": float(circ.get("c_gamma2_nf", 0.0)) * 1e-9,
    }
    apply_wiring_choice(tr, "Vgen", "init")
    return tr


def make_unique_labels(traces: list[dict]) -> None:
    counts: dict[str, int] = {}
    for tr in traces:
        counts[tr["short_id"]] = counts.get(tr["short_id"], 0) + 1
    seen: dict[str, int] = {}
    for tr in traces:
        sid = tr["short_id"]
        if counts[sid] > 1:
            idx = seen.get(sid, 0)
            tr["label_id"] = f"{sid}{chr(ord('a') + idx)}"
            seen[sid] = idx + 1
        else:
            tr["label_id"] = sid


# =============================================================================
# 3. CORE-BACKED DUAL-BRANCH SOLVER (`rubber_zener_core.py`)
# =============================================================================
def _sync_core_constants(Is: float, Bf: float, Br: float, IsD: float, Rd: float = RD_FIXED) -> None:
    rz_core.CONSTANTS["Vt"] = VT_THERMAL
    rz_core.CONSTANTS["Is"] = Is
    rz_core.CONSTANTS["Bf"] = Bf
    rz_core.CONSTANTS["Br"] = Br
    rz_core.CONSTANTS["IsD"] = IsD
    rz_core.CONSTANTS["Rd"] = Rd


def simulate_dual_branch_via_core(
    tr: dict,
    Is: float, Bf: float, Br: float, IsD: float,
    R_up1: float, R_low1: float, R_k1: float, R_p1: float, C1: float, pos_up: str,
    R_up2: float, R_low2: float, R_k2: float, R_p2: float, C2: float, pos_dn: str,
    R_in: float,
    tau_skew_s: float = 0.0,
    decim: int = 1,
    n_warmup: int = N_WARMUP_FIT,
    exact_cross: bool = EXACT_CROSS_DISCHARGE,
) -> np.ndarray:
    """
    Simulates the anti-parallel dual-branch circuit directly on `tr["vin_raw"]`
    (using preceding real samples for warm-up) via `solve_ebers_moll_step`.
    """
    _sync_core_constants(Is, Bf, Br, IsD, RD_FIXED)
    Vt = VT_THERMAL

    i0, n_eval = tr["i0"], tr["n_eval"]
    dt = tr["dt"] * decim
    has_cap = (C1 > 0.0) or (C2 > 0.0)

    if has_cap and n_warmup > 0:
        n_warm_steps = min(i0 // decim, max(1, int(round(n_warmup / (tr["freq"] * dt)))))
    else:
        n_warm_steps = 0

    i_start = i0 - n_warm_steps * decim
    idx_sim = np.arange(i_start, i0 + n_eval, decim)
    t_sim = tr["t_s"][idx_sim]

    # Reconstructed Vin(t) with optional sub-sample ADC inter-channel skew
    vin_sim = np.interp(t_sim - tau_skew_s, tr["t_s"], tr["vin_raw"])

    R_s1 = R_in + R_k1 + RD_FIXED
    R_s2 = R_in + R_k2 + RD_FIXED
    X_up = np.zeros(4, dtype=np.float64)
    X_dn = np.zeros(4, dtype=np.float64)
    v_out = np.zeros(len(vin_sim), dtype=np.float64)

    solve_step = rz_core.solve_ebers_moll_step

    for n, vin in enumerate(vin_sim):
        if vin >= 0.0:
            X_up = solve_step(X_up, float(vin), dt, C1, R_up1, R_low1, R_p1, R_s1,
                              cap_pos=pos_up, use_adaa=False, line_search=False)
            iD = IsD * (np.exp(np.clip(X_up[3] / Vt, -100.0, 80.0)) - 1.0)
            vo = vin - R_in * iD
            v_out[n] = vo

            if exact_cross and C2 > 0.0:
                X_dn = solve_step(X_dn, float(-vo), dt, C2, R_up2, R_low2, R_p2, R_s2,
                                  cap_pos=pos_dn, use_adaa=False, line_search=False)
            else:
                if C2 > 0.0:
                    R_bleed = R_up2 if pos_dn == "up" else R_low2
                    s_idx = 0 if pos_dn == "up" else 1
                    X_dn[s_idx] *= np.exp(-dt / (R_bleed * C2))
                    X_dn[1 - s_idx] = 0.0
                else:
                    X_dn[0] = X_dn[1] = 0.0
                X_dn[2] = X_dn[3] = 0.0
        else:
            X_dn = solve_step(X_dn, float(-vin), dt, C2, R_up2, R_low2, R_p2, R_s2,
                              cap_pos=pos_dn, use_adaa=False, line_search=False)
            iD = IsD * (np.exp(np.clip(X_dn[3] / Vt, -100.0, 80.0)) - 1.0)
            vo = vin + R_in * iD
            v_out[n] = vo

            if exact_cross and C1 > 0.0:
                X_up = solve_step(X_up, float(vo), dt, C1, R_up1, R_low1, R_p1, R_s1,
                                  cap_pos=pos_up, use_adaa=False, line_search=False)
            else:
                if C1 > 0.0:
                    R_bleed = R_up1 if pos_up == "up" else R_low1
                    s_idx = 0 if pos_up == "up" else 1
                    X_up[s_idx] *= np.exp(-dt / (R_bleed * C1))
                    X_up[1 - s_idx] = 0.0
                else:
                    X_up[0] = X_up[1] = 0.0
                X_up[2] = X_up[3] = 0.0

    return v_out[n_warm_steps:]


# =============================================================================
# 4. STAGE 0: PRE-AUDIT (WIRING SELECTION + MODE & SWAP DIAGNOSTIC)
# =============================================================================
def _build_wiring_permutation(tr: dict, perm_name: str, rpot: float) -> dict:
    t = tr.copy()
    if "swap" in perm_name:
        for k1, k2 in [
            ("ra1_nom", "ra2_nom"),
            ("rk1_nom", "rk2_nom"),
            ("rp1_nom", "rp2_nom"),
            ("cg1_nom", "cg2_nom"),
            ("pos_up_h5", "pos_dn_h5"),
        ]:
            t[k1], t[k2] = tr[k2], tr[k1]
    if "inv" in perm_name:
        t["ra1_nom"] = max(rpot - t["ra1_nom"], 100.0)
        t["ra2_nom"] = max(rpot - t["ra2_nom"], 100.0)
    t["pos_up"] = t["pos_up_h5"]
    t["pos_dn"] = t["pos_dn_h5"]
    return t


def run_stage0_preaudit(traces: list[dict]) -> None:
    print("=" * 130)
    print("STAGE 0: PRE-AUDIT (WIRING Vgen vs Rs, SINE PURITY, H5 MODES & SWAP DIAGNOSTIC)")
    print("=" * 130)

    # Baseline semiconductor & potentiometer values (44 kOhm measured track)
    Is0, Bf0, Br0, IsD0 = 2.17e-14, 495.0, 2.26, 4.5e-8
    Rpot0 = R_POT_NOMINAL

    hdr = (f"{'ID':<5} | {'Wiring':<11} | {'SinErr':>7} | {'A_nom/Vin':>10} | "
           f"{'H5 Modes':<8} | {'Pre-RMSE':>9} | {'Best Perm':<16} | {'NRMSE':>6} | Status")
    print(hdr)
    print("-" * len(hdr))

    mode_pairs = [("up", "up"), ("up", "down"), ("down", "up"), ("down", "down")]
    perm_names = ["orig", "swap12", "inv_pot", "swap+inv"]
    to_m = lambda p: "M1" if p == "up" else "M2"
    rescued_msgs = []

    for tr in traces:
        has_cap = (tr["cg1_nom"] > 0.0) or (tr["cg2_nom"] > 0.0)
        h5_pair = (tr["pos_up_h5"], tr["pos_dn_h5"]) if has_cap else ("up", "up")
        h5_str = f"{to_m(h5_pair[0])}/{to_m(h5_pair[1])}" if has_cap else "C=0"

        # 1. Select wiring ("Vgen" = ch0 vs "Rs" = ch0 + ch1)
        override = WIRING_OVERRIDE.get(tr["label_id"]) or WIRING_OVERRIDE.get(tr["short_id"])
        if override in ("Vgen", "Rs"):
            apply_wiring_choice(tr, override, f"FORCED({override})")
        elif DEFAULT_WIRING in ("Vgen", "Rs"):
            apply_wiring_choice(tr, DEFAULT_WIRING, f"CFG({DEFAULT_WIRING})")
        else:
            wiring_scores = {}
            for wmode in ("Vgen", "Rs"):
                apply_wiring_choice(tr, wmode, f"auto->{wmode}")
                y_exp_w = tr["vout_win"][::tr["decim_fit"]]
                vo_w = simulate_dual_branch_via_core(
                    tr, Is0, Bf0, Br0, IsD0,
                    tr["ra1_nom"], max(Rpot0 - tr["ra1_nom"], 100.0), tr["rk1_nom"], tr["rp1_nom"], tr["cg1_nom"], h5_pair[0],
                    tr["ra2_nom"], max(Rpot0 - tr["ra2_nom"], 100.0), tr["rk2_nom"], tr["rp2_nom"], tr["cg2_nom"], h5_pair[1],
                    tr["r_s_nom"], tau_skew_s=3.0e-6, decim=tr["decim_fit"], n_warmup=4 if has_cap else 0,
                )
                rmse_w = float(np.sqrt(np.mean((y_exp_w - vo_w) ** 2))) * 1e3
                wiring_scores[wmode] = rmse_w + 2.0 * tr["sine_resid_mV"]
            best_w = min(wiring_scores, key=wiring_scores.get)
            apply_wiring_choice(tr, best_w, f"auto->{best_w}")

        # 2. Evaluate all (permutation, mode_pair) hypotheses on the selected wiring
        y_exp = tr["vout_win"][::tr["decim_fit"]]
        y_std = max(float(np.std(y_exp)), 1e-9)

        all_scores: dict[tuple[str, str, str], float] = {}
        for pname in perm_names:
            tp = _build_wiring_permutation(tr, pname, Rpot0)
            candidates = mode_pairs if has_cap else [("up", "up")]
            for p_up, p_dn in candidates:
                vo = simulate_dual_branch_via_core(
                    tp, Is0, Bf0, Br0, IsD0,
                    tp["ra1_nom"], max(Rpot0 - tp["ra1_nom"], 100.0), tp["rk1_nom"], tp["rp1_nom"], tp["cg1_nom"], p_up,
                    tp["ra2_nom"], max(Rpot0 - tp["ra2_nom"], 100.0), tp["rk2_nom"], tp["rp2_nom"], tp["cg2_nom"], p_dn,
                    tp["r_s_nom"], tau_skew_s=3.0e-6, decim=tp["decim_fit"], n_warmup=4 if has_cap else 0,
                )
                all_scores[(pname, p_up, p_dn)] = float(np.sqrt(np.mean((y_exp - vo) ** 2))) * 1e3

        h5_rmse = all_scores[("orig", h5_pair[0], h5_pair[1])]
        best_perm, best_pup, best_pdn = min(all_scores, key=all_scores.get)
        best_rmse = all_scores[(best_perm, best_pup, best_pdn)]

        active_rmse = h5_rmse
        if AUTO_APPLY_BEST_PERM and best_perm != "orig" and best_rmse < 0.5 * h5_rmse:
            tp_best = _build_wiring_permutation(tr, best_perm, Rpot0)
            for k in ["ra1_nom", "ra2_nom", "rk1_nom", "rk2_nom", "rp1_nom", "rp2_nom", "cg1_nom", "cg2_nom"]:
                tr[k] = tp_best[k]
            tr["pos_up"], tr["pos_dn"] = best_pup, best_pdn
            tr["perm_applied"] = best_perm
            active_rmse = best_rmse
        elif AUTO_FIX_MODE_MISMATCH and has_cap:
            orig_modes = {k: v for k, v in all_scores.items() if k[0] == "orig"}
            bm = min(orig_modes, key=orig_modes.get)
            tr["pos_up"], tr["pos_dn"] = bm[1], bm[2]
            active_rmse = orig_modes[bm]

        active_nrmse = 100.0 * (active_rmse * 1e-3) / y_std
        best_nrmse = 100.0 * (best_rmse * 1e-3) / y_std

        notes = []
        if abs(tr["freq_fft"] - tr["freq"]) / tr["freq"] > 0.02:
            notes.append(f"FREQ_DIFF({tr['freq_fft']:.0f}Hz)")
        if tr["sine_resid_mV"] > 60.0:
            notes.append(f"VIN_DIST({tr['sine_resid_mV']:.0f}mV)")

        if best_perm != "orig" and best_nrmse <= PREAUDIT_OUTLIER_NRMSE_PCT and (100.0 * h5_rmse * 1e-3 / y_std) > PREAUDIT_OUTLIER_NRMSE_PCT:
            if AUTO_APPLY_BEST_PERM:
                notes.append(f"PERM_APPLIED({best_perm})")
            else:
                notes.append(f"RESCUABLE_BY({best_perm})")
            rescued_msgs.append(
                f"  -> {tr['label_id']}: H5={h5_rmse:.1f} mV -> {best_perm} ({to_m(best_pup)}/{to_m(best_pdn)}) = {best_rmse:.1f} mV ({best_nrmse:.2f}%)"
            )
        elif has_cap and (best_pup, best_pdn) != h5_pair and best_perm == "orig" and h5_rmse > 1.8 * best_rmse:
            notes.append(f"MODE_WARN({to_m(best_pup)}/{to_m(best_pdn)})")

        if tr["label_id"] in EXCLUDE_IDS or tr["short_id"] in EXCLUDE_IDS:
            tr["excluded"] = True
            notes.append("EXCLUDED(manual)")
        elif EXCLUDE_PREAUDIT_OUTLIERS and active_nrmse > PREAUDIT_OUTLIER_NRMSE_PCT:
            tr["excluded"] = True
            notes.append("EXCLUDED(outlier)")

        status = " | ".join(notes) if notes else "OK"
        best_m_str = f"{to_m(best_pup)}/{to_m(best_pdn)}" if has_cap else "C=0"
        best_perm_disp = f"{best_perm}({best_m_str})"
        print(f"{tr['label_id']:<5} | {tr['wiring_tag']:<11} | {tr['sine_resid_mV']:5.1f}mV | "
              f"{tr['amp_nom']:4.1f}/{tr['amp_meas']:5.2f} | {h5_str:<8} | {active_rmse:7.1f}mV | "
              f"{best_perm_disp:<16} | {active_nrmse:5.2f}% | {status}")
    print("-" * len(hdr))
    if rescued_msgs:
        print("PERMUTATION DIAGNOSTIC — TRACES RESCUED BY SWAP / POT INVERSION:")
        for msg in rescued_msgs:
            print(msg)
        print("-" * len(hdr))


# =============================================================================
# 5. GLOBAL PARAMETER BUILDER (LEAN 10-PARAM PHYSICAL MODEL)
# =============================================================================
def _val_key(val: float, scale: float) -> str:
    return f"{round(val / scale, 3):g}".replace(".", "p")


def build_global_ac_parameters(traces: list[dict]) -> tuple[Parameters, dict]:
    params = Parameters()
    mapping = {"ra1": {}, "ra2": {}, "rp1": {}, "rp2": {}, "rk1": {}, "rk2": {}}

    # 1. Global semiconductor parameters (4 free params; Rd fixed at 1 Ohm)
    params.add("log_Is",  value=-14.20, min=-15.5, max=-12.5)
    params.add("Bf",      value=495.0,  min=150.0, max=800.0)
    params.add("Br",      value=2.26,   min=0.5,   max=10.0)
    params.add("log_IsD", value=-7.00,  min=-8.8,  max=-6.5)

    # 2. Global ~44 kOhm potentiometer total tracks (2 free params, +/- 15%)
    max_ra1 = max(tr["ra1_nom"] for tr in traces)
    max_ra2 = max(tr["ra2_nom"] for tr in traces)
    pot_max = R_POT_NOMINAL * (1.0 + TOL_POT_TRACK)
    pot_min1 = min(max(R_POT_NOMINAL * (1.0 - TOL_POT_TRACK), max_ra1 + 500.0), pot_max - 500.0)
    pot_min2 = min(max(R_POT_NOMINAL * (1.0 - TOL_POT_TRACK), max_ra2 + 500.0), pot_max - 500.0)
    params.add("R_pot1_tot", value=R_POT_NOMINAL, min=pot_min1, max=pot_max)
    params.add("R_pot2_tot", value=R_POT_NOMINAL, min=pot_min2, max=pot_max)

    # 3. Shared global passives & ADC inter-channel skew (4 free params)
    params.add("d_Rs",  value=0.0, min=-TOL_RESISTOR, max=TOL_RESISTOR)
    params.add("d_Cg1", value=0.0, min=-TOL_CAP, max=TOL_CAP, vary=any(tr["cg1_nom"] > 0 for tr in traces))
    params.add("d_Cg2", value=0.0, min=-TOL_CAP, max=TOL_CAP, vary=any(tr["cg2_nom"] > 0 for tr in traces))
    params.add("tau_skew_us", value=2.9, min=-15.0, max=15.0)

    # 4. Optional +/- 1% local tolerances on measured resistors
    for tr in traces:
        lid = tr["label_id"]
        for field, gk in [
            ("ra1_nom", "ra1"), ("ra2_nom", "ra2"),
            ("rp1_nom", "rp1"), ("rp2_nom", "rp2"),
            ("rk1_nom", "rk1"), ("rk2_nom", "rk2"),
        ]:
            val = tr[field]
            if FIT_LOCAL_RESISTORS and val > 0.0:
                pname = f"d_{gk}_{_val_key(val, 1e3)}k"
                if pname not in params:
                    params.add(pname, value=0.0, min=-TOL_RESISTOR, max=TOL_RESISTOR)
                mapping[gk][lid] = pname
            else:
                mapping[gk][lid] = None

    return params, mapping


def resolve_trace_params(params: Parameters, mapping: dict, tr: dict) -> dict:
    lid = tr["label_id"]

    def _rel(gk: str) -> float:
        pn = mapping[gk].get(lid)
        return params[pn].value if (pn is not None and pn in params) else 0.0

    r_up1 = tr["ra1_nom"] * (1.0 + _rel("ra1"))
    r_low1 = max(params["R_pot1_tot"].value - r_up1, 50.0)
    r_up2 = tr["ra2_nom"] * (1.0 + _rel("ra2"))
    r_low2 = max(params["R_pot2_tot"].value - r_up2, 50.0)

    return {
        "Is": 10.0 ** params["log_Is"].value,
        "Bf": params["Bf"].value,
        "Br": params["Br"].value,
        "IsD": 10.0 ** params["log_IsD"].value,
        "R_in": tr["r_s_nom"] * (1.0 + params["d_Rs"].value),
        "R_up1": r_up1, "R_low1": r_low1,
        "R_k1": tr["rk1_nom"] * (1.0 + _rel("rk1")),
        "R_p1": tr["rp1_nom"] * (1.0 + _rel("rp1")),
        "C1": tr["cg1_nom"] * (1.0 + params["d_Cg1"].value),
        "R_up2": r_up2, "R_low2": r_low2,
        "R_k2": tr["rk2_nom"] * (1.0 + _rel("rk2")),
        "R_p2": tr["rp2_nom"] * (1.0 + _rel("rp2")),
        "C2": tr["cg2_nom"] * (1.0 + params["d_Cg2"].value),
        "tau_skew_s": params["tau_skew_us"].value * 1e-6,
    }


def global_ac_residual(params: Parameters, fit_traces: list[dict], mapping: dict, tracker: dict) -> np.ndarray:
    res_list = []
    sigma_v = 0.015

    for tr in fit_traces:
        rp = resolve_trace_params(params, mapping, tr)
        v_pred = simulate_dual_branch_via_core(
            tr, rp["Is"], rp["Bf"], rp["Br"], rp["IsD"],
            rp["R_up1"], rp["R_low1"], rp["R_k1"], rp["R_p1"], rp["C1"], tr["pos_up"],
            rp["R_up2"], rp["R_low2"], rp["R_k2"], rp["R_p2"], rp["C2"], tr["pos_dn"],
            rp["R_in"], tau_skew_s=rp["tau_skew_s"],
            decim=tr["decim_fit"], n_warmup=N_WARMUP_FIT,
        )
        v_meas = tr["vout_win"][::tr["decim_fit"]]
        res_list.append((v_meas - v_pred) / sigma_v)

    res = np.concatenate(res_list)
    tracker["nfev"] += 1
    rmse_mV = float(np.sqrt(np.mean((res * sigma_v) ** 2))) * 1e3
    if tracker["nfev"] == 1 or rmse_mV < tracker["best_rmse"] - 0.5 or tracker["nfev"] % 20 == 0:
        if rmse_mV < tracker["best_rmse"]:
            tracker["best_rmse"] = rmse_mV
        dt_s = time.time() - tracker["t0"]
        print(f"  [nfev={tracker['nfev']:3d} | {dt_s:5.1f}s] Fit RMSE = {rmse_mV:6.2f} mV "
              f"(best={tracker['best_rmse']:6.2f} mV) | "
              f"Rpot1={params['R_pot1_tot'].value/1e3:.2f}k, Rpot2={params['R_pot2_tot'].value/1e3:.2f}k, "
              f"skew={params['tau_skew_us'].value:+.2f}us")
    return res


# =============================================================================
# 6. PLOTTING: (1) MAIN PAPER 2-PANEL FIGURE & (2) 10 INDIVIDUAL SI FIGURES
# =============================================================================
def _mode_short(pos: str, c_val: float) -> str:
    if c_val <= 0.0:
        return "C=0"
    return "Mode 1" if pos == "up" else "Mode 2"


def _plot_waveform_pair(
    ax_top,
    ax_bot,
    res_item: dict,
    title: str,
    show_legend: bool = True,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    title_fs: float = 10.2,
    title_color: str = "black",
    legend_fs: float = 8.2,
    badge_fs: float = 7.8,
    badge_text: str | None = None,
) -> None:
    """Identical panel layout and aspect ratio for main paper and individual SI figures."""
    tr = res_item["tr"]
    t_ms = tr["t_rel_ms"]
    vin = res_item["vin_aligned"]
    vout = tr["vout_win"]
    vmod = res_item["v_pred"]
    err_mV = (vout - vmod) * 1e3

    ax_top.axhline(0.0, color="#666666", lw=0.65, alpha=0.75, zorder=1)
    ax_top.plot(t_ms, vin, color="#666666", ls="--", lw=1.15, alpha=0.85,
                label=r"$V_{\mathrm{in}}$", zorder=2)
    ax_top.plot(t_ms, vout, color="#1f77b4", ls="-", lw=1.85, alpha=0.95,
                label="Hardware", zorder=3)
    ax_top.plot(t_ms, vmod, color="#d62728", ls="--", lw=1.60,
                label="Model (Ebers-Moll)", zorder=4)

    ax_top.set_title(title, fontsize=title_fs, fontweight="bold", color=title_color, pad=5)
    if show_ylabel:
        ax_top.set_ylabel("Voltage (V)")
    ax_top.grid(True, ls="--", lw=0.5, alpha=0.45)

    v_peak = max(float(np.max(np.abs(vin))), float(np.max(np.abs(vout))))
    v_lim = max(v_peak * 1.12, 3.0)
    ax_top.set_ylim(-v_lim, v_lim)

    if show_legend:
        ax_top.legend(loc="lower right", fontsize=legend_fs, framealpha=0.92, edgecolor="#cccccc")

    ax_bot.axhline(0.0, color="#d62728", ls="--", lw=0.85, zorder=1)
    ax_bot.plot(t_ms, err_mV, color="#111111", lw=0.85, zorder=2)
    if show_ylabel:
        ax_bot.set_ylabel("Res. (mV)")
    ax_bot.grid(True, ls="--", lw=0.5, alpha=0.45)

    max_e = max(float(np.percentile(np.abs(err_mV), 99.6)) * 1.35, 35.0)
    ax_bot.set_ylim(-max_e, max_e)
    ax_bot.set_xlim(0.0, float(t_ms[-1]))

    b_txt = badge_text or f"RMSE = {res_item['rmse_mV']:.1f} mV ({res_item['nrmse_pct']:.2f}%)"
    ax_bot.text(
        0.985, 0.87, b_txt,
        ha="right", va="top", fontsize=badge_fs, transform=ax_bot.transAxes,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.90),
    )

    if show_xlabel:
        ax_bot.set_xlabel("Time (ms)")


def plot_main_paper_figure(eval_results: list[dict]) -> None:
    selected = []
    for substr, subtitle in MAIN_PAPER_SELECTORS:
        match = next(
            (r for r in eval_results if (substr in r["tr"]["label_id"] or substr in r["tr"]["path"].name) and not r["is_outlier"]),
            None,
        )
        if match is not None and all(match["tr"]["path"] != s[0]["tr"]["path"] for s in selected):
            selected.append((match, subtitle))
        if len(selected) == 2:
            break

    if len(selected) < 2:
        reactive = [r for r in eval_results if (r["tr"]["cg1_nom"] > 0 or r["tr"]["cg2_nom"] > 0) and not r["is_outlier"]]
        for r in reactive:
            if all(r["tr"]["path"] != s[0]["tr"]["path"] for s in selected):
                selected.append((r, f"{r['tr']['label_id']} ($f = {r['tr']['freq']:.0f}\\,\\mathrm{{Hz}}$)"))
            if len(selected) == 2:
                break

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    fig = plt.figure(figsize=(5.2, 7.6))
    outer = fig.add_gridspec(2, 1, hspace=0.30, left=0.15, right=0.97, top=0.95, bottom=0.07)

    letters = ["(a)", "(b)"]
    for idx, (res_item, subtitle) in enumerate(selected[:2]):
        gs = outer[idx].subgridspec(2, 1, height_ratios=[3.4, 1.05], hspace=0.07)
        ax_top = fig.add_subplot(gs[0])
        ax_bot = fig.add_subplot(gs[1], sharex=ax_top)
        ax_top.tick_params(labelbottom=False)

        _plot_waveform_pair(
            ax_top, ax_bot, res_item,
            title=f"{letters[idx]} {subtitle}",
            show_legend=True,
            show_ylabel=True,
            show_xlabel=(idx == 1),
            title_fs=10.2,
            legend_fs=8.2,
            badge_fs=7.8,
        )

    fig.savefig(MAIN_FIG_OUT.with_suffix(".png"), dpi=300)
    fig.savefig(MAIN_FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
    if SI_FIG_DIR.exists():
        fig.savefig(SI_FIG_DIR / MAIN_FIG_OUT.with_suffix(".png").name, dpi=300)
    print(f"[OK] Saved main-paper figure: '{MAIN_FIG_OUT}.png' & '.pdf'")


def plot_si_individual_figures(eval_results: list[dict]) -> None:
    """Saves one individual figure per acquisition (fig_si_ac_M1..M10) with the exact single-panel aspect ratio of the main figure."""
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    for res_item in eval_results:
        tr = res_item["tr"]
        lid = tr["label_id"]
        out_base = SCRIPT_DIR / f"fig_si_ac_{lid}"

        fig = plt.figure(figsize=(5.2, 3.85))
        gs = fig.add_gridspec(
            2, 1, height_ratios=[3.4, 1.05], hspace=0.07,
            left=0.15, right=0.97, top=0.90, bottom=0.13,
        )
        ax_top = fig.add_subplot(gs[0])
        ax_bot = fig.add_subplot(gs[1], sharex=ax_top)
        ax_top.tick_params(labelbottom=False)

        m1 = _mode_short(tr["pos_up"], tr["cg1_nom"])
        m2 = _mode_short(tr["pos_dn"], tr["cg2_nom"])
        extras = []
        if tr["rp1_nom"] > 0 or tr["rp2_nom"] > 0:
            extras.append(f"$R_P={tr['rp1_nom']/1e3:g}/{tr['rp2_nom']/1e3:g}\\,\\mathrm{{k\\Omega}}$")
        if tr["rk1_nom"] > 0 or tr["rk2_nom"] > 0:
            extras.append(f"$R_K={tr['rk1_nom']/1e3:g}/{tr['rk2_nom']/1e3:g}\\,\\mathrm{{k\\Omega}}$")
        extra_str = (" | " + ", ".join(extras)) if extras else ""

        title_str = (
            f"{lid}: $f={tr['freq']:.0f}\\,\\mathrm{{Hz}}$, $A={tr['amp_meas']:.1f}\\,\\mathrm{{V}}$ "
            f"($+$:{m1}, $-$:{m2}){extra_str}"
        )

        _plot_waveform_pair(
            ax_top, ax_bot, res_item,
            title=title_str,
            show_legend=True,
            show_ylabel=True,
            show_xlabel=True,
            title_fs=9.8,
            title_color=("darkred" if res_item["is_outlier"] else "black"),
            legend_fs=8.2,
            badge_fs=7.8,
        )

        fig.savefig(out_base.with_suffix(".png"), dpi=300)
        fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
        if SI_FIG_DIR.exists():
            fig.savefig(SI_FIG_DIR / out_base.with_suffix(".png").name, dpi=300)
        plt.close(fig)

    print(f"[OK] Saved {len(eval_results)} individual SI figures: 'fig_si_ac_M1..M{len(eval_results)}.png' & '.pdf'")


# =============================================================================
# 7. MAIN ENTRY POINT
# =============================================================================
def main():
    h5_files = sorted(AC_DIR.glob("*.h5"), key=_extract_sort_key)
    if not h5_files:
        raise FileNotFoundError(f"No AC HDF5 files found in {AC_DIR.resolve()}")

    print(f"Found {len(h5_files)} AC HDF5 acquisitions in {AC_DIR.resolve()}")
    traces = [load_ac_h5(p) for p in h5_files]
    make_unique_labels(traces)

    # --- Stage 0: Pre-audit ---
    run_stage0_preaudit(traces)
    fit_traces = [tr for tr in traces if not tr["excluded"]]
    if not fit_traces:
        raise RuntimeError("All traces were excluded in Stage 0! Check PREAUDIT_OUTLIER_NRMSE_PCT.")

    # --- Stage 1: Global LMFIT optimization ---
    params, mapping = build_global_ac_parameters(fit_traces)
    n_free = sum(1 for p in params.values() if p.vary)
    print("\n" + "=" * 130)
    print(f"STAGE 1: GLOBAL EBERS-MOLL AC FIT ACROSS {len(fit_traces)}/{len(traces)} TRACES "
          f"({n_free} FREE PARAMETERS | EXACT_CROSS={EXACT_CROSS_DISCHARGE})")
    print("=" * 130)

    tracker = {"nfev": 0, "best_rmse": 1e9, "t0": time.time()}
    result = minimize(
        global_ac_residual,
        params,
        args=(fit_traces, mapping, tracker),
        method="least_squares",
        diff_step=1e-4,
        x_scale="jac",
        max_nfev=350,
    )

    print("\n" + "=" * 130)
    print("LMFIT GLOBAL OPTIMIZATION REPORT")
    print("=" * 130)
    print(fit_report(result))

    p_opt = result.params
    print("-" * 130)
    print("IDENTIFIED GLOBAL HARDWARE PARAMETERS:")
    print(f"  BJT Is        = {10.0**p_opt['log_Is'].value:.3e} A  (log10 Is  = {p_opt['log_Is'].value:.3f})")
    print(f"  BJT Beta_F    = {p_opt['Bf'].value:.1f}")
    print(f"  BJT Beta_R    = {p_opt['Br'].value:.2f}")
    print(f"  BAT54 Is,D    = {10.0**p_opt['log_IsD'].value:.3e} A  (log10 IsD = {p_opt['log_IsD'].value:.3f})")
    print(f"  R_pot1_tot    = {p_opt['R_pot1_tot'].value/1e3:.3f} kOhm  ({(p_opt['R_pot1_tot'].value/R_POT_NOMINAL - 1)*100:+.1f}% vs {R_POT_NOMINAL/1e3:.0f}k)")
    print(f"  R_pot2_tot    = {p_opt['R_pot2_tot'].value/1e3:.3f} kOhm  ({(p_opt['R_pot2_tot'].value/R_POT_NOMINAL - 1)*100:+.1f}% vs {R_POT_NOMINAL/1e3:.0f}k)")
    print(f"  d_Rs          = {p_opt['d_Rs'].value*100:+.2f}%  |  d_Cg1 = {p_opt['d_Cg1'].value*100:+.2f}%  |  d_Cg2 = {p_opt['d_Cg2'].value*100:+.2f}%")
    print(f"  ADC tau_skew  = {p_opt['tau_skew_us'].value:+.2f} us")
    print("-" * 130)

    # --- Stage 2: Full native-rate evaluation across ALL traces ---
    print("\n" + "=" * 130)
    print("STAGE 2: FULL NATIVE-RATE (100 kHz) VALIDATION")
    print("=" * 130)

    eval_results = []
    for tr in traces:
        rp = resolve_trace_params(p_opt, mapping, tr)
        v_pred = simulate_dual_branch_via_core(
            tr, rp["Is"], rp["Bf"], rp["Br"], rp["IsD"],
            rp["R_up1"], rp["R_low1"], rp["R_k1"], rp["R_p1"], rp["C1"], tr["pos_up"],
            rp["R_up2"], rp["R_low2"], rp["R_k2"], rp["R_p2"], rp["C2"], tr["pos_dn"],
            rp["R_in"], tau_skew_s=rp["tau_skew_s"],
            decim=1, n_warmup=N_WARMUP_FINAL,
        )
        t_win = tr["t_s"][tr["i0"] : tr["i0"] + tr["n_eval"]]
        vin_aligned = np.interp(t_win - rp["tau_skew_s"], tr["t_s"], tr["vin_raw"])
        err = tr["vout_win"] - v_pred
        rmse_mV = float(np.sqrt(np.mean(err ** 2))) * 1e3
        max_err_mV = float(np.max(np.abs(err))) * 1e3
        v_std = float(np.std(tr["vout_win"]))
        v_pp = float(np.max(tr["vout_win"]) - np.min(tr["vout_win"]))

        eval_results.append({
            "tr": tr,
            "rp": rp,
            "vin_aligned": vin_aligned,
            "v_pred": v_pred,
            "rmse_mV": rmse_mV,
            "max_err_mV": max_err_mV,
            "nrmse_pct": 100.0 * (rmse_mV * 1e-3) / max(v_std, 1e-9),
            "nrmse_pp_pct": 100.0 * (rmse_mV * 1e-3) / max(v_pp, 1e-9),
            "is_outlier": tr["excluded"],
        })

    hdr = (f"{'ID':<5} | {'Wiring':<10} | {'Modes (+ / -)':<15} | {'f (Hz)':>6} | {'RMSE (mV)':>9} | "
           f"{'Max|e| (mV)':>11} | {'NRMSE_std':>9} | {'NRMSE_pp':>8} | {'Rup1/Rup2 (k)':>14} | Status")
    print(hdr)
    print("-" * len(hdr))
    for r in eval_results:
        tr = r["tr"]
        m_str = f"{_mode_short(tr['pos_up'], tr['cg1_nom'])}/{_mode_short(tr['pos_dn'], tr['cg2_nom'])}"
        status = "EXCLUDED" if r["is_outlier"] else "OK"
        rup_str = f"{tr['ra1_nom']/1e3:.2f}/{tr['ra2_nom']/1e3:.2f}"
        print(f"{tr['label_id']:<5} | {tr['wiring_mode']:<10} | {m_str:<15} | {tr['freq']:6.0f} | {r['rmse_mV']:9.2f} | "
              f"{r['max_err_mV']:11.1f} | {r['nrmse_pct']:8.2f}% | {r['nrmse_pp_pct']:7.2f}% | {rup_str:>14} | {status}")
    print("-" * len(hdr))

    inliers = [r for r in eval_results if not r["is_outlier"]]
    print(f"INLIER AC FIT ({len(inliers)}/{len(eval_results)} traces): "
          f"Mean RMSE = {np.mean([r['rmse_mV'] for r in inliers]):.2f} mV | "
          f"Mean NRMSE(std) = {np.mean([r['nrmse_pct'] for r in inliers]):.2f}% | "
          f"Mean NRMSE(p-p) = {np.mean([r['nrmse_pp_pct'] for r in inliers]):.2f}%")

    plot_main_paper_figure(eval_results)
    plot_si_individual_figures(eval_results)


if __name__ == "__main__":
    main()

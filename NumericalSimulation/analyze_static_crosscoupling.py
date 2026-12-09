#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quantitative static cross-coupling analysis (C_gamma = 0) using rubber_zener_core:
  - Extracts effective clipping threshold V_th (at peak curvature)
  - Extracts knee width W_knee (V), peak curvature kappa_max (1/V), and post-knee slope g_clip
  - Quantifies how R_P and R_K interact with the potentiometer threshold setting alpha
"""

import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
from rubber_zener_core import simulate_ode_dc, CONSTANTS


def extract_threshold_and_knee(vin, vout, v_eval_od=10.0):
    """
    Extracts geometric threshold and knee metrics from a static V_out(V_in) curve (vin >= 0):
      - V_th      : V_out at the primary turn-on knee (first major peak of |d2V_out/dV_in2|)
      - W_knee    : Effective transition width (g0 - g_clip) / kappa_max (V)
      - kappa_max : Peak curvature |d2V_out/dV_in2| at primary knee (1/V)
      - g_clip    : Incremental slope dV_out/dV_in at V_in = v_eval_od
      - V_od      : Output ceiling V_out at V_in = v_eval_od (V)
      - V_th2     : Secondary saturation knee voltage (if R_P induces a second inflection), else NaN
    """
    g = np.gradient(vout, vin)
    d2v = np.gradient(g, vin)
    curv = np.abs(d2v)

    # Ignore numerical boundary near V_in = 0
    valid = vin >= 0.25
    vin_v = vin[valid]
    curv_v = curv[valid]

    peaks, props = signal.find_peaks(curv_v, prominence=0.05, distance=int(0.15 / (vin[1] - vin[0])))
    if len(peaks) == 0:
        idx_k1 = np.argmax(curv)
        idx_k2 = None
    else:
        idx_k1 = np.where(valid)[0][peaks[0]]
        idx_k2 = np.where(valid)[0][peaks[1]] if len(peaks) > 1 else None

    g0 = g[5]  # Off-state ohmic divider slope (~0.848)
    g_clip = float(np.interp(v_eval_od, vin, g))
    v_od = float(np.interp(v_eval_od, vin, vout))

    v_th = float(vout[idx_k1])
    kappa_max = float(curv[idx_k1])
    w_knee = float((g0 - g_clip) / max(kappa_max, 1e-9))
    v_th2 = float(vout[idx_k2]) if idx_k2 is not None else np.nan

    return {
        'V_th': v_th,
        'V_in_knee': float(vin[idx_k1]),
        'W_knee': w_knee,
        'kappa_max': kappa_max,
        'g_clip': g_clip,
        'V_od': v_od,
        'V_th2': v_th2,
        'g': g,
        'curv': curv
    }


if __name__ == "__main__":
    vin = np.linspace(0.0, 15.0, 3001)  # 5 mV grid

    # 1. Pure threshold sweep (alpha) with R_K = 0, R_P = 0
    print("=" * 88)
    print("1. NOMINAL THRESHOLD SWEEP (alpha in [0, 1], R_K = 0, R_P = 0)")
    print("=" * 88)
    print(f"{'alpha':>6s} | {'V_th (V)':>9s} | {'W_knee (V)':>10s} | {'kappa_max (1/V)':>15s} | {'g_clip @10V':>11s} | {'V_out @10V (V)':>14s}")
    print("-" * 88)
    for alpha in [0.0, 0.25, 0.50, 0.75, 1.0]:
        vout, _ = simulate_ode_dc(vin, alpha_up=alpha, r_k_up=0.0, r_p_up=0.0)
        m = extract_threshold_and_knee(vin, vout)
        print(f"{alpha:6.2f} | {m['V_th']:9.3f} | {m['W_knee']:10.3f} | {m['kappa_max']:15.2f} | {m['g_clip']:11.4f} | {m['V_od']:14.3f}")

    # 2. Knee resistor sweep (R_K) at fixed alpha = 0.30, R_P = 0
    print("\n" + "=" * 88)
    print("2. KNEE RESISTOR COUPLING (R_K sweep at alpha = 0.30, R_P = 0)")
    print("=" * 88)
    print(f"{'R_K (kOhm)':>10s} | {'V_th (V)':>9s} | {'dV_th (%)':>9s} | {'W_knee (V)':>10s} | {'g_clip @10V':>11s} | {'V_out @10V (V)':>14s}")
    print("-" * 88)
    vth_ref_rk = None
    for rk in [0.0, 1.0e3, 5.0e3, 10.0e3]:
        vout, _ = simulate_ode_dc(vin, alpha_up=0.30, r_k_up=rk, r_p_up=0.0)
        m = extract_threshold_and_knee(vin, vout)
        if vth_ref_rk is None:
            vth_ref_rk = m['V_th']
        dv_pct = 100.0 * (m['V_th'] - vth_ref_rk) / vth_ref_rk
        print(f"{rk/1e3:10.1f} | {m['V_th']:9.3f} | {dv_pct:+8.2f}% | {m['W_knee']:10.3f} | {m['g_clip']:11.4f} | {m['V_od']:14.3f}")

    # 3. Plateau resistor coupling (R_P) across LOW, MEDIUM, and HIGH threshold settings (alpha)
    print("\n" + "=" * 88)
    print("3. PLATEAU RESISTOR COUPLING (R_P sweep across alpha = 0.00, 0.25, 0.75; R_K = 0)")
    print("=" * 88)
    print(f"{'alpha':>6s} | {'R_P (kOhm)':>10s} | {'V_th1 (V)':>9s} | {'dV_th1 (%)':>10s} | {'V_th2 sat (V)':>13s} | {'W_knee (V)':>10s} | {'g_clip @10V':>11s} | {'V_out @10V (V)':>14s}")
    print("-" * 88)

    plt.rcParams.update({
        'font.size': 13,
        'axes.titlesize': 14,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 11,
    })

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex=True)
    alphas_test = [0.00, 0.25, 0.75]
    rps_test = [0.0, 5.0e3, 10.0e3, 15.0e3]
    colors = ['k', 'tab:blue', 'tab:orange', 'tab:red']

    for col, alpha in enumerate(alphas_test):
        vth_base = None
        for rp, c in zip(rps_test, colors):
            vout, _ = simulate_ode_dc(vin, alpha_up=alpha, r_k_up=0.0, r_p_up=rp)
            m = extract_threshold_and_knee(vin, vout)
            if vth_base is None:
                vth_base = m['V_th']
            dv1 = 100.0 * (m['V_th'] - vth_base) / vth_base
            vth2_str = f"{m['V_th2']:13.3f}" if not np.isnan(m['V_th2']) else f"{'None (>15V)':>13s}"
            print(f"{alpha:6.2f} | {rp/1e3:10.1f} | {m['V_th']:9.3f} | {dv1:+9.2f}% | {vth2_str} | {m['W_knee']:10.3f} | {m['g_clip']:11.4f} | {m['V_od']:14.3f}")

            lbl = f"$R_P = {rp/1e3:.0f}\\,\\mathrm{{k\\Omega}}$"
            axes[0, col].plot(vin, vout, color=c, lw=1.8, label=lbl)
            axes[0, col].plot(m['V_in_knee'], m['V_th'], 'o', color=c, ms=6)
            axes[1, col].plot(vin, m['g'], color=c, lw=1.8, label=lbl)

        axes[0, col].set_title(f"$\\alpha = {1.0 - alpha:.2f}$ ($V_{{\\mathrm{{th}},0}} = {vth_base:.2f}\\,\\mathrm{{V}}$)")
        axes[0, col].grid(True, ls=':', alpha=0.6)
        axes[1, col].grid(True, ls=':', alpha=0.6)
        axes[1, col].set_xlabel("$V_{\\mathrm{in}}$ (V)")
        if col == 0:
            axes[0, col].set_ylabel("$V_{\\mathrm{out}}$ (V)")
            axes[1, col].set_ylabel("Incremental Gain $\\mathrm{d}V_{\\mathrm{out}}/\\mathrm{d}V_{\\mathrm{in}}$")
            axes[0, col].legend(framealpha=0.9)

    plt.tight_layout()
    plt.savefig("static_crosscoupling_analysis.png", dpi=300)
    print("\nSaved figure to figure/SI/static_crosscoupling_analysis.png")

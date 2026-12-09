#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
RUBBER ZENER DIODE - TRANSIENT ASYMMETRY, BASELINE SHIFT & H2(t) EVOLUTION
===============================================================================
Authors: Dominique Guichaoua & Matthieu Loumaigne
Date: 2026
===============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

from rubber_zener_core import simulate_spice_transient, simulate_ode_transient

# =============================================================================
# SIMULATION ENGINE SELECTION
# =============================================================================
ENGINE = 'SPICE'     # 'SPICE' or 'ODE'
OVS = 2              # Oversampling factor (when ENGINE='ODE')

# =============================================================================
# TONE-BURST SIMULATION (MODE 1: C_gamma || R_up)
# =============================================================================
def simulate_burst(freq_hz, c_val_nF, a_up=0.8, a_dn=0.2, v_in=5.0, duration=0.06):
    num_periods = max(duration * freq_hz, 25.0)
    if ENGINE == 'SPICE':
        t, _, vout = simulate_spice_transient(
            v_in_peak=v_in, freq_hz=freq_hz, num_periods=num_periods,
            alpha_up=a_up, alpha_dn=a_dn, c_up=c_val_nF * 1e-9, c_dn=c_val_nF * 1e-9,
            pos_up='up', pos_dn='up', r_p_up=10.0, r_p_dn=10.0
        )
        return t, vout
    else:
        Fs = 48000.0
        total_time = num_periods / freq_hz
        t = np.linspace(0.0, total_time, int(total_time * Fs), endpoint=False)
        vin = v_in * np.sin(2.0 * np.pi * freq_hz * t)
        vout = simulate_ode_transient(
            vin, Fs, alpha_up=a_up, alpha_dn=a_dn,
            c_up=c_val_nF * 1e-9, c_dn=c_val_nF * 1e-9,
            pos_up='up', pos_dn='up', r_p_up=10.0, r_p_dn=10.0,
            ovs=OVS, filter_type='hb41'
        )
        return t, vout


def extract_cycle_metrics(t_raw, v_raw, freq_hz, max_time_s=0.04):
    """
    Extracts cycle-by-cycle metrics over exact integer periods (leak-free):
      - v_dc    : cycle-averaged baseline <V_out>_T (V)
      - v_pos   : cycle positive peak (V)
      - v_neg   : cycle negative peak (V)
      - h2_dbc  : second-harmonic level 20*log10(|H2|/|H1|) in dBc (AC-coupling invariant)
    """
    dt = 1e-6
    t_uni = np.arange(0.0, min(max_time_s, t_raw[-1]), dt)
    v_uni = interp1d(t_raw, v_raw, kind='cubic')(t_uni)

    pts_per_cycle = int(round((1.0 / freq_hz) / dt))
    num_cycles = len(t_uni) // pts_per_cycle

    v_cycles = v_uni[:num_cycles * pts_per_cycle].reshape(num_cycles, pts_per_cycle)
    v_dc = np.mean(v_cycles, axis=1)
    v_pos = np.max(v_cycles, axis=1)
    v_neg = np.min(v_cycles, axis=1)

    # Exact integer-period FFT per cycle (bins 1, 2, 3 = H1, H2, H3; invariant to DC offset)
    fft_mag = np.abs(np.fft.rfft(v_cycles, axis=1)) * (2.0 / pts_per_cycle)
    h1 = fft_mag[:, 1]
    h2 = fft_mag[:, 2]
    h2_dbc = 20.0 * np.log10((h2 + 1e-12) / (h1 + 1e-12))

    t_cyc_ms = (np.arange(num_cycles) + 0.5) * (1.0 / freq_hz) * 1000.0
    return t_uni * 1000.0, v_uni, t_cyc_ms, v_dc, v_pos, v_neg, h2_dbc


def extract_tau(t_raw, v_raw, freq_hz):
    dt = min(1e-6, (1.0 / freq_hz) / 200.0)
    t_uni = np.arange(0.0, t_raw[-1], dt)
    v_uni = interp1d(t_raw, v_raw, kind='cubic')(t_uni)

    pts_per_cycle = int(round((1.0 / freq_hz) / dt))
    num_cycles = len(t_uni) // pts_per_cycle
    if num_cycles < 5:
        return 0.0

    v_reshaped = v_uni[:num_cycles * pts_per_cycle].reshape(num_cycles, pts_per_cycle)
    v_dc = np.mean(v_reshaped, axis=1)
    t_dc_ms = (np.arange(num_cycles) + 0.5) * (1.0 / freq_hz) * 1000.0

    v_final = np.mean(v_dc[-max(1, int(num_cycles * 0.2)):])
    v_target = 0.632 * v_final

    for i in range(len(v_dc)):
        if v_dc[i] >= v_target:
            if i == 0:
                return v_target / (v_dc[0] / t_dc_ms[0])
            slope = (v_dc[i] - v_dc[i - 1]) / (t_dc_ms[i] - t_dc_ms[i - 1])
            return t_dc_ms[i - 1] + (v_target - v_dc[i - 1]) / slope
    return t_dc_ms[-1]


if __name__ == "__main__":
    FREQ_BURST = 1000.0
    C_MAIN = 100.0
    T_WINDOW_MS = 40.0

    print(f"Simulating Mode 1 tone burst using ENGINE = '{ENGINE}'...")
    t_raw, v_raw = simulate_burst(FREQ_BURST, C_MAIN, duration=0.06)
    t_wave_ms, v_wave, t_cyc_ms, v_dc, v_pos, v_neg, h2_dbc = extract_cycle_metrics(
        t_raw, v_raw, FREQ_BURST, max_time_s=T_WINDOW_MS / 1000.0
    )

    print(f"  Cycle 1  (t = 0.5 ms) : V+ = {v_pos[0]:+.3f} V, V- = {v_neg[0]:+.3f} V, <V_out> = {v_dc[0]:+.3f} V, H2 = {h2_dbc[0]:.1f} dBc")
    print(f"  Cycle 40 (t = 39.5 ms): V+ = {v_pos[-1]:+.3f} V, V- = {v_neg[-1]:+.3f} V, <V_out> = {v_dc[-1]:+.3f} V, H2 = {h2_dbc[-1]:.1f} dBc")
    print(f"  Delta H2 across burst : {h2_dbc[-1] - h2_dbc[0]:+.1f} dB")

    print("Sweeping settling time constant tau across frequency...")
    freqs_sweep = np.logspace(np.log10(50.0), np.log10(5000.0), 12)
    capacitors = [22.0, 100.0]
    tau_results = {c: [] for c in capacitors}
    for c in capacitors:
        for f in freqs_sweep:
            t_f, v_f = simulate_burst(f, c, duration=0.10)
            tau_results[c].append(extract_tau(t_f, v_f, f))

    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12.5, 'legend.fontsize': 9.5, 'lines.linewidth': 1.8})
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True,
                                         gridspec_kw={'height_ratios': [1.35, 1.0], 'hspace': 0.12})

    # Top panel: Output waveform + Running DC baseline
    ax_top.plot(t_wave_ms, v_wave, color='#2b5c8f', lw=1.1, alpha=0.55, label=r'Output Waveform $V_{\mathrm{out}}(t)$ (Mode 1)')
    ax_top.plot(t_cyc_ms, v_dc, color='#d95f02', lw=2.5, label=r'Cycle-Averaged Mean $\langle V_{\mathrm{out}} \rangle_T$')
    ax_top.set_xlim(0.0, T_WINDOW_MS)
    ax_top.set_ylim(-1.4, 3.2)
    ax_top.set_ylabel(r'$V_{\mathrm{out}}$ (V)')
    ax_top.grid(True, ls=':', alpha=0.6)
    ax_top.legend(loc='upper left', framealpha=0.95)

    # Inset in top panel: tau(f)
    ax_ins = ax_top.inset_axes([0.52, 0.48, 0.45, 0.46])
    ax_ins.patch.set_facecolor('#ffffff')
    ax_ins.plot(freqs_sweep, tau_results[22.0], 'o-', color='crimson', lw=1.6, markersize=5, label=r'$C_{\gamma} = 22\,\mathrm{nF}$')
    ax_ins.plot(freqs_sweep, tau_results[100.0], 's-', color='darkblue', lw=1.6, markersize=5, label=r'$C_{\gamma} = 100\,\mathrm{nF}$')
    ax_ins.set_xscale('log')
    ax_ins.set_xlim(45, 5500)
    ax_ins.set_ylim(0, max(tau_results[100.0]) * 1.25)
    ax_ins.set_xlabel('Frequency (Hz)', fontsize=9.5, labelpad=1)
    ax_ins.set_ylabel(r'$\tau$ (ms)', fontsize=9.5, labelpad=1)
    ax_ins.set_title(r'Settling Time Constant $\tau(f)$', fontsize=10, pad=3, fontweight='bold')
    ax_ins.tick_params(labelsize=8.5, pad=2)
    ax_ins.grid(True, which="both", ls=':', alpha=0.6)
    ax_ins.legend(fontsize=8.5, loc='upper right', framealpha=0.9)

    # Bottom panel: Cycle-by-cycle H2(t) (AC-coupling invariant asymmetry metric)
    ax_bot.plot(t_cyc_ms, h2_dbc, 'o-', color='#1b9e77', lw=2.2, markersize=4.5,
                label=r'Second Harmonic $H_2(t)$ ($\mathrm{dBc}$ re. $H_1$, AC-coupling invariant)')
    ax_bot.set_ylabel(r'$H_2 / H_1$ (dBc)')
    ax_bot.set_xlabel('Time (ms)')
    ax_bot.grid(True, ls=':', alpha=0.6)
    ax_bot.legend(loc='lower right', framealpha=0.95)

    plt.savefig('exp4_transient_sag_composite.png', dpi=300, bbox_inches='tight')
    plt.savefig('exp4_transient_sag_composite.pdf', bbox_inches='tight')
    print("[OK] Saved updated 'exp4_transient_sag_composite.png' & '.pdf'")

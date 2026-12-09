#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
RUBBER ZENER DIODE - HARMONIC BALANCE & EVEN/ODD CONTROL
===============================================================================
Authors: Dominique Guichaoua & Matthieu Loumaigne
Date: 2026

Simulates steady-state harmonic generation under symmetric and asymmetric clipping.
Generates:
  (a) Steady-state waveforms
  (b) FFT spectra + 2D contour map inset of H2/H3
  (c) Cycle-by-cycle H2/H3 evolution across an exponentially decaying note
===============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from rubber_zener_core import (
    simulate_spice_transient, simulate_ode_transient,
    extract_steady_state, compute_leak_free_fft
)

# =============================================================================
# CHOIX DU MOTEUR DE SIMULATION
# =============================================================================
ENGINE = 'SPICE'     # 'SPICE' ou 'ODE' (pour panneaux a & b)
OVS = 2              # Facteur OVS (si ENGINE='ODE')
USE_ADAA = False     # ADAA d'ordre 1 (si ENGINE='ODE')

# =============================================================================
# WRAPPER TRANSIENT UNIFIÉ
# =============================================================================
def run_simulation(v_in_amp, freq_hz, a_up, a_dn, num_periods=15):
    if ENGINE == 'SPICE':
        t, vin, vout = simulate_spice_transient(
            v_in_peak=v_in_amp, freq_hz=freq_hz, num_periods=num_periods,
            alpha_up=a_up, alpha_dn=a_dn, r_p_up=10.0, r_p_dn=10.0
        )
        return t, vin, vout
    else:
        Fs = 96000
        total_time = num_periods / freq_hz
        t = np.linspace(0.0, total_time, int(total_time * Fs), endpoint=False)
        vin = v_in_amp * np.sin(2.0 * np.pi * freq_hz * t)
        vout = simulate_ode_transient(
            vin, Fs, alpha_up=a_up, alpha_dn=a_dn, r_p_up=10.0, r_p_dn=10.0,
            ovs=OVS, use_adaa=USE_ADAA, filter_type='hb41'
        )
        return t, vin, vout


def get_h2_h3_ratio(t, vout, freq_hz, num_periods=4):
    t_uni, v_uni = extract_steady_state(t, vout, freq_hz, num_periods=num_periods, n_pts=2048)
    yf = np.abs(np.fft.rfft(v_uni)) * (2.0 / len(v_uni))
    h2 = yf[2 * num_periods]
    h3 = yf[3 * num_periods]
    ratio_dB = 20.0 * np.log10(max(h2, 1e-6) / max(h3, 1e-6))
    return np.clip(ratio_dB, -60.0, 4.0)


def compute_decay_h2_h3(freq_hz=1000.0, v0=9.0, tau_s=0.055, dur_s=0.18,
                        a_up=0.65, a_dn=1.0, Fs=96000, win_cycles=4, step_cycles=2):
    """Calcule l'évolution temporelle de H2/H3 sur une sinusoïde amortie."""
    t = np.arange(int(dur_s * Fs)) / Fs
    env = v0 * np.exp(-t / tau_s)
    vin = env * np.sin(2.0 * np.pi * freq_hz * t)

    vout = simulate_ode_transient(
        vin, Fs, alpha_up=a_up, alpha_dn=a_dn, r_p_up=10.0, r_p_dn=10.0,
        ovs=2, use_adaa=False, filter_type='hb41'
    )

    spc = int(round(Fs / freq_hz))
    win_len = win_cycles * spc
    step_len = step_cycles * spc
    w = np.hanning(win_len)

    t_centers, ratios = [], []
    for start in range(0, len(vout) - win_len, step_len):
        seg = vout[start:start + win_len]
        yf = np.abs(np.fft.rfft(seg * w)) * (4.0 / win_len)
        h1 = yf[win_cycles]
        h2 = yf[2 * win_cycles]
        h3 = yf[3 * win_cycles]

        # Retour propre au plancher dès que le signal repasse en régime linéaire
        if max(h2, h3) < 1.5e-3 * max(h1, 1e-6):
            ratio_db = -60.0
        else:
            ratio_db = np.clip(20.0 * np.log10(max(h2, 1e-9) / max(h3, 1e-9)), -60.0, 12.0)

        t_centers.append((start + 0.5 * win_len) / Fs * 1000.0)
        ratios.append(ratio_db)

    return t * 1000.0, env, np.array(t_centers), np.array(ratios)


# =============================================================================
# EXÉCUTION DU CALCUL & PLOT
# =============================================================================
if __name__ == "__main__":
    FREQ = 1000.0
    VIN_AMP = 7.0
    N_DISP = 2
    N_FFT = 5

    # Convention Eq. (2): R_up = R_T1 + alpha * R_Z
    alpha_sym = (0.75, 0.75)
    alpha_asym = (0.65, 1.0)

    print(f"Running Harmonic Balance using ENGINE = '{ENGINE}' (OVS={OVS}, ADAA={USE_ADAA})...")

    t_s, vin_s, vout_s = run_simulation(VIN_AMP, FREQ, alpha_sym[0], alpha_sym[1], num_periods=16)
    t_a, vin_a, vout_a = run_simulation(VIN_AMP, FREQ, alpha_asym[0], alpha_asym[1], num_periods=16)

    # Extraction temporelle
    t_uni_s, v_uni_s = extract_steady_state(t_s, vout_s, FREQ, num_periods=N_DISP, n_pts=2048)
    t_uni_a, v_uni_a = extract_steady_state(t_a, vout_a, FREQ, num_periods=N_DISP, n_pts=2048)
    _, vin_uni = extract_steady_state(t_s, vin_s, FREQ, num_periods=N_DISP, n_pts=2048)

    # Extraction spectrale
    t_fft_s, v_fft_s = extract_steady_state(t_s, vout_s, FREQ, num_periods=N_FFT, n_pts=4096)
    t_fft_a, v_fft_a = extract_steady_state(t_a, vout_a, FREQ, num_periods=N_FFT, n_pts=4096)
    xf_s, mag_s = compute_leak_free_fft(t_fft_s, v_fft_s, FREQ)
    xf_a, mag_a = compute_leak_free_fft(t_fft_a, v_fft_a, FREQ)

    # Cartographie 2D sur tout l'espace [0, 1]^2 (pas de 0.05)
    print("Computing 2D H2/H3 parameter space map...")
    alpha_min, alpha_max = 0.0, 1.0
    N_GRID = 21
    alphas = np.linspace(alpha_min, alpha_max, N_GRID)
    A_UP, A_DN = np.meshgrid(alphas, alphas)
    H2_H3_grid = np.zeros_like(A_UP)

    for i in range(N_GRID):
        for j in range(N_GRID):
            t_cell, _, v_cell = run_simulation(VIN_AMP, FREQ, A_UP[i, j], A_DN[i, j], num_periods=8)
            H2_H3_grid[i, j] = get_h2_h3_ratio(t_cell, v_cell, FREQ, num_periods=4)

    # Évolution sur note décroissante exponentiellement
    print("Computing exponential note-decay H2/H3 trajectories...")
    decay_cases = [
        ((0.75, 0.75), 'Symmetric (0.75, 0.75)', 'black', '-', 2.0),
        ((0.55, 0.75), 'Moderate asym. (0.55, 0.75)', '#005A9C', '-.', 2.0),
        ((0.65, 1.00), 'Strong asym. (0.65, 1.0)', '#C8102E', '--', 2.2),
    ]
    decay_results = []
    t_env_ms, env_v = None, None
    for (au, ad), lbl, col, ls, lw in decay_cases:
        t_env_ms, env_v, tc, rat = compute_decay_h2_h3(
            freq_hz=FREQ, v0=9.0, tau_s=0.055, dur_s=0.18, a_up=au, a_dn=ad
        )
        decay_results.append((tc, rat, lbl, col, ls, lw))

    # =========================================================================
    # TRACÉ COMPACT 3 PANNEAUX
    # =========================================================================
    plt.rcParams.update({
        'font.size': 10.5, 'axes.labelsize': 11.5, 'axes.titlesize': 12,
        'legend.fontsize': 9.5, 'lines.linewidth': 2.0
    })

    fig, (ax_time, ax_fft, ax_decay) = plt.subplots(
        3, 1, figsize=(8.0, 8.4),
        gridspec_kw={'height_ratios': [0.95, 1.30, 0.90]}
    )
    plt.subplots_adjust(left=0.10, right=0.90, top=0.96, bottom=0.065, hspace=0.46)

    # --- Panel (a) ---
    t_ms = (t_uni_s - t_uni_s[0]) * 1000.0
    ax_time.plot(t_ms, vin_uni, color='gray', ls=':', lw=1.5, alpha=0.8, label=r'$V_{\mathrm{in}}$')
    ax_time.plot(t_ms, v_uni_s, color='black', lw=2.2, label='Symmetric')
    ax_time.plot(t_ms, v_uni_a, color='#C8102E', ls='--', lw=2.2, label='Asymmetric')
    ax_time.set_xlim(0.0, (N_DISP / FREQ) * 1000.0)
    ax_time.set_ylim(-VIN_AMP * 1.15, VIN_AMP * 1.15)
    ax_time.set_xlabel('Time (ms)')
    ax_time.set_ylabel(r'$V_{\mathrm{out}}$ (V)')
    ax_time.grid(True, ls=':', alpha=0.7)
    ax_time.legend(loc='upper right', framealpha=0.95)
    ax_time.set_title(f'(a) Steady-state waveforms ({FREQ/1000:.1f} kHz)', loc='left', fontweight='bold')

    # --- Panel (b) ---
    ax_fft.fill_between(xf_s / 1000.0, -80.0, mag_s, color='black', alpha=0.10)
    h_idx_s = [np.argmin(np.abs(xf_s - k * FREQ)) for k in range(1, 8)]
    ax_fft.plot(xf_s / 1000.0, mag_s, color='black', lw=2.2, ls='-', label='Symmetric')
    ax_fft.plot(range(1, 8), mag_s[h_idx_s], 'o', color='black', markersize=6.0)

    h_idx_a = [np.argmin(np.abs(xf_a - k * FREQ)) for k in range(1, 8)]
    ax_fft.plot(xf_a / 1000.0, mag_a, color='#C8102E', lw=2.0, ls='--', label='Asymmetric')
    ax_fft.plot(range(1, 8), mag_a[h_idx_a], 's', color='#C8102E', markersize=5.5)

    ax_fft.set_xlim(0.0, 7.0)
    ax_fft.set_ylim(-85.0, 14.0)
    ax_fft.set_xlabel('Frequency (kHz)')
    ax_fft.set_ylabel('Magnitude (dB)')
    ax_fft.grid(True, ls=':', alpha=0.7)
    ax_fft.legend(loc='lower left', framealpha=0.95)
    ax_fft.set_title('(b) Harmonic spectra and even/odd balance', loc='left', fontweight='bold')

    h2_val = mag_a[h_idx_a[1]]
    ax_fft.annotate(fr'$H_2$' + '\n' + fr'(${h2_val:.1f}\,\mathrm{{dB}}$)',
                    xy=(2.0, h2_val), xytext=(2.20, -24),
                    arrowprops=dict(arrowstyle='->', lw=1.6, color='#C8102E'),
                    fontsize=9.5, color='#C8102E', fontweight='bold', ha='left')
    ax_fft.annotate(r'No $H_2$' + '\n' + r'($<-80\,\mathrm{dB}$)',
                    xy=(2.0, -78.0), xytext=(2.18, -66),
                    arrowprops=dict(arrowstyle='->', lw=1.6, color='black'),
                    fontsize=9.5, ha='left')

    # Inset 2D map sur [0, 1]^2
    halo = [pe.withStroke(linewidth=2.8, foreground='white')]
    ax_ins = ax_fft.inset_axes([0.56, 0.35, 0.35, 0.52])
    ax_ins.patch.set_facecolor('white')
    cp = ax_ins.contourf(A_UP, A_DN, H2_H3_grid, levels=np.linspace(-60, 0, 13), cmap='RdYlBu_r', extend='both')
    ax_ins.plot([alpha_min, alpha_max], [alpha_min, alpha_max], 'k--', lw=1.4)
    ax_ins.plot(alpha_sym[0], alpha_sym[1], 'o', color='black', markersize=6.0, markeredgecolor='white', clip_on=False)
    ax_ins.plot(alpha_asym[0], alpha_asym[1], 's', color='#C8102E', markersize=6.0, markeredgecolor='white', clip_on=False)
    ax_ins.set_xlim(alpha_min, alpha_max)
    ax_ins.set_ylim(alpha_min, alpha_max)
    ax_ins.set_xticks([0.0, 0.5, 1.0])
    ax_ins.set_yticks([0.0, 0.5, 1.0])
    ax_ins.tick_params(direction='out', which='both', labelsize=8.5, pad=2)
    for lbl in ax_ins.get_xticklabels() + ax_ins.get_yticklabels():
        lbl.set_path_effects(halo)
        lbl.set_fontweight('bold')

    txt_x = ax_ins.set_xlabel(r'$\alpha_{\mathrm{UP}}$', fontsize=11, labelpad=1)
    txt_y = ax_ins.set_ylabel(r'$\alpha_{\mathrm{DN}}$', fontsize=11, labelpad=1)
    txt_t = ax_ins.set_title(r'$H_2 / H_3\ \mathrm{(dB)}$', fontsize=10.5, pad=3, fontweight='bold')
    txt_x.set_path_effects(halo); txt_y.set_path_effects(halo); txt_t.set_path_effects(halo)

    cax = ax_ins.inset_axes([1.05, 0.0, 0.08, 1.0])
    cbar = fig.colorbar(cp, cax=cax)
    cbar.ax.tick_params(labelsize=8.0)
    for t_lbl in cbar.ax.get_yticklabels():
        t_lbl.set_path_effects(halo)

    # --- Panel (c): Decay trajectory + shaded +/- envelope ---
    ax_env = ax_decay.twinx()
    ax_env.fill_between(t_env_ms, -env_v, env_v, color='dimgray', alpha=0.13, label=r'$\pm V_{\mathrm{in}}(t)$ env.')
    ax_env.plot(t_env_ms, env_v, color='dimgray', lw=0.9, ls=':', alpha=0.55)
    ax_env.plot(t_env_ms, -env_v, color='dimgray', lw=0.9, ls=':', alpha=0.55)
    ax_env.set_ylim(-10.5, 10.5)
    ax_env.set_ylabel(r'$V_{\mathrm{in}}$ env. (V)', color='dimgray')
    ax_env.tick_params(axis='y', colors='dimgray', labelsize=9.5)

    for tc, rat, lbl, col, ls, lw in decay_results:
        ax_decay.plot(tc, rat, color=col, ls=ls, lw=lw, label=lbl)

    ax_decay.set_xlim(0.0, t_env_ms[-1])
    ax_decay.set_ylim(-64.0, 13.0)
    ax_decay.set_xlabel('Decay time (ms)')
    ax_decay.set_ylabel(r'$H_2 / H_3$ (dB)')
    ax_decay.grid(True, ls=':', alpha=0.7)
    ax_decay.set_zorder(ax_env.get_zorder() + 1)
    ax_decay.patch.set_visible(False)
    ax_decay.legend(loc='upper right', framealpha=0.92, ncol=1)
    ax_decay.set_title(r'(c) $H_2 / H_3$ trajectory during exponential note decay ($V_0 = 9\,\mathrm{V}$, $\tau = 55\,\mathrm{ms}$)',
                       loc='left', fontweight='bold')

    plt.savefig('exp1_harmonic_balance_composite.png', dpi=300)
    plt.savefig('exp1_harmonic_balance_composite.pdf')
    print("[OK] Saved 'exp1_harmonic_balance_composite.png' & '.pdf'")
    plt.show()

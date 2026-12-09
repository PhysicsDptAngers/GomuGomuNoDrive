#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forensic characterization of the C++ 41-tap Half-Band FIR filter,
origin of the -46 dBc TAD floor, Backward Euler vs. Trapezoidal rule,
and band-limited vs. non-bandlimited reference comparison.
"""

import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
from rubber_zener_core import CONSTANTS, get_pot_resistances


# =============================================================================
# 1. EXACT PYTHON PORT OF C++ HalfBandFilter (41-tap Blackman-Harris + Variable Order)
# =============================================================================
def design_halfband_bh(num_taps=41):
    """
    Designs the exact Blackman-Harris windowed half-band FIR filter used in C++.
    num_taps must be of form 4*K + 1 (e.g. 41 -> 10 odd coeffs, 121 -> 30 odd coeffs).
    """
    assert (num_taps - 1) % 4 == 0, "num_taps must be 4*K + 1"
    order = num_taps - 1
    half = order // 2
    num_coeffs = half // 2

    raw = np.zeros(num_coeffs)
    for i in range(num_coeffs):
        k = 2 * i + 1
        n = half - k
        theta = 2.0 * np.pi * n / order
        w = (0.35875 - 0.48829 * np.cos(theta)
                     + 0.14128 * np.cos(2.0 * theta)
                     - 0.01168 * np.cos(3.0 * theta))
        sinc = np.sin(0.5 * np.pi * k) / (np.pi * k)
        raw[i] = sinc * w

    c = raw * (0.25 / np.sum(raw))

    h = np.zeros(num_taps)
    h[half] = 0.5
    for i in range(num_coeffs):
        k = 2 * i + 1
        h[half - k] = c[i]
        h[half + k] = c[i]
    return h, c


class HalfBandStage:
    """Bit-accurate Python equivalent of C++ HalfBandFilter (generalized to any 4K+1 taps)."""
    def __init__(self, num_taps=41):
        self.h, self.c = design_halfband_bh(num_taps)
        self.num_taps = num_taps
        self.half = (num_taps - 1) // 2

    def upsample_array(self, x):
        # Zero-stuff and filter by 2*h (causal, matching C++ HalfBandFilter::upsample)
        up = np.zeros(2 * len(x))
        up[0::2] = x
        return signal.lfilter(2.0 * self.h, 1.0, up)

    def downsample_array(self, x):
        # Filter by h and decimate by 2 (causal, matching C++ HalfBandFilter::downsample)
        y = signal.lfilter(self.h, 1.0, x)
        return y[1::2]


def process_multirate(x, core_fn, Fs, ovs=2, num_taps_stage1=41, num_taps_outer=41):
    """Cascaded 2x/4x/8x causal half-band processor matching C++ RubberZenerProcessor."""
    dt = 1.0 / (Fs * ovs)
    if ovs == 1:
        return core_fn(x, dt)

    stages = []
    n_stages = int(np.log2(ovs))
    for s in range(n_stages):
        taps = num_taps_stage1 if s == 0 else num_taps_outer
        stages.append(HalfBandStage(taps))

    sig = x
    for st in stages:
        sig = st.upsample_array(sig)

    sig = core_fn(sig, dt)

    for st in reversed(stages):
        sig = st.downsample_array(sig)
    return sig


# =============================================================================
# 2. 4D EBERS-MOLL SOLVER: BACKWARD EULER vs TRAPEZOIDAL + CONFIGURABLE TOL
# =============================================================================
def run_ebers_moll_chain(Vin, dt, alpha=0.5, R_k=10.0, R_p=1000.0, C=100e-9,
                         R_in=10e3, cap_pos='up', tol=1e-6, method='be'):
    """
    Runs the 4D decoupled solver using either:
      - method='be'   : Backward Euler (as in manuscript/C++)
      - method='trap' : Trapezoidal / Bilinear rule (for Reviewer #2 comparison)
    """
    Vt, Is, Bf, Br, IsD, Rd = (CONSTANTS['Vt'], CONSTANTS['Is'], CONSTANTS['Bf'],
                               CONSTANTS['Br'], CONSTANTS['IsD'], CONSTANTS['Rd'])
    R_up, R_low = get_pot_resistances(alpha)
    R_s = R_in + R_k + Rd

    V_out = np.zeros_like(Vin)
    X_up = np.zeros(4)
    X_dn = np.zeros(4)
    # Historical RHS g[n-1] for Trapezoidal rule (Mode 1: Vbe/Rlow + ib - Vup/Rup)
    g_prev_up = 0.0
    g_prev_dn = 0.0

    def solve_one(X_prev, g_prev, vin):
        X = np.copy(X_prev)
        c_coeff = (2.0 * C / dt) if (method == 'trap' and C > 0.0) else (C / dt)
        for _ in range(50):
            Vup, Vbe, Vbc, Vd = X
            evbe = np.exp(np.clip(Vbe / Vt, -100.0, 80.0))
            evbc = np.exp(np.clip(Vbc / Vt, -100.0, 80.0))
            evd  = np.exp(np.clip(Vd  / Vt, -100.0, 80.0))

            ic = Is * (evbe - evbc) - (Is / Br) * (evbc - 1.0)
            ib = (Is / Bf) * (evbe - 1.0) + (Is / Br) * (evbc - 1.0)
            iD = IsD * (evd - 1.0)

            dic_dvbe = Is * evbe / Vt
            dic_dvbc = -(Is + Is / Br) * evbc / Vt
            dib_dvbe = (Is / Bf) * evbe / Vt
            dib_dvbc = (Is / Br) * evbc / Vt
            diD_dvd  = IsD * evd / Vt

            f1 = Vbc - R_p * ic + Vup
            g_curr = Vbe / R_low + ib - Vup / R_up  # Mode 1 RHS of C * dVup/dt = g
            if C > 0.0:
                if method == 'trap':
                    f2 = c_coeff * (Vup - X_prev[0]) - g_curr - g_prev
                else:
                    f2 = c_coeff * (Vup - X_prev[0]) - g_curr
                df2_dvup = c_coeff + 1.0 / R_up
            else:
                f2 = -g_curr
                df2_dvup = 1.0 / R_up
            df2_dvbe = -1.0 / R_low - dib_dvbe
            df2_dvbc = -dib_dvbc

            f3 = iD - ic - ib - Vbe / R_low
            f4 = vin - R_s * iD - Vd - Vup - Vbe

            F = np.array([f1, f2, f3, f4])
            J = np.array([
                [1.0,      -R_p * dic_dvbe,               1.0 - R_p * dic_dvbc, 0.0],
                [df2_dvup, df2_dvbe,                      df2_dvbc,             0.0],
                [0.0,      -dic_dvbe - dib_dvbe - 1/R_low,-dic_dvbc - dib_dvbc, diD_dvd],
                [-1.0,     -1.0,                          0.0,                  -R_s * diD_dvd - 1.0]
            ])
            try:
                dX = np.linalg.solve(J, F)
            except np.linalg.LinAlgError:
                dX = F * 0.01

            step = np.clip(dX, -1.0, 1.0)
            X -= step
            X[1] = min(X[1], 0.9)
            X[2] = min(X[2], 0.9)
            X[3] = min(X[3], 0.9)
            if np.max(np.abs(step)) < tol:
                break

        # Final g_curr & iD
        evbe = np.exp(np.clip(X[1] / Vt, -100.0, 80.0))
        evbc = np.exp(np.clip(X[2] / Vt, -100.0, 80.0))
        evd  = np.exp(np.clip(X[3] / Vt, -100.0, 80.0))
        ib = (Is / Bf) * (evbe - 1.0) + (Is / Br) * (evbc - 1.0)
        iD = IsD * (evd - 1.0)
        g_new = X[1] / R_low + ib - X[0] / R_up
        return X, g_new, iD

    for n, vin in enumerate(Vin):
        if vin >= 0.0:
            X_up, g_prev_up, iD = solve_one(X_up, g_prev_up, vin)
            V_out[n] = vin - R_in * iD
            if C > 0.0:
                X_dn[0] *= np.exp(-dt / (R_up * C))
                g_prev_dn = -X_dn[0] / R_up
            else:
                X_dn[0] = 0.0
            X_dn[1:] = 0.0
        else:
            X_dn, g_prev_dn, iD = solve_one(X_dn, g_prev_dn, -vin)
            V_out[n] = vin + R_in * iD
            if C > 0.0:
                X_up[0] *= np.exp(-dt / (R_up * C))
                g_prev_up = -X_up[0] / R_up
            else:
                X_up[0] = 0.0
            X_up[1:] = 0.0

    return V_out


# =============================================================================
# 3. TAD METRIC (EXPLICIT FORMULA + PEAK DIAGNOSTICS)
# =============================================================================
def compute_tad(y, Fs, f0, notch_hz=45.0, discard_samples=2000):
    """
    Computes Total Aliasing Distortion (TAD) using a 4-term Blackman-Harris window.
    Reports TAD relative to:
      - fundamental power |Y(f0)|^2  (dBc_fund)
      - total in-band harmonic power sum_{k>=1} |Y(k*f0)|^2 (dBc_harm)
    Also returns the strongest aliased spur (freq, level_dBc) for forensic analysis.
    """
    sig = y[discard_samples:]
    sig = sig - np.mean(sig)
    N = len(sig)
    w = signal.windows.blackmanharris(N, sym=False)
    Y = np.fft.rfft(sig * w)
    P = np.abs(Y) ** 2
    freqs = np.fft.rfftfreq(N, 1.0 / Fs)

    # Identify legitimate harmonics k*f0 < Fs/2
    harm_mask = np.zeros_like(freqs, dtype=bool)
    fund_mask = np.abs(freqs - f0) <= notch_hz
    dc_mask   = freqs <= notch_hz

    k = 1
    while k * f0 < Fs / 2.0:
        harm_mask |= (np.abs(freqs - k * f0) <= notch_hz)
        k += 1

    alias_mask = ~(harm_mask | dc_mask)

    P_fund = np.sum(P[fund_mask])
    P_harm = np.sum(P[harm_mask])
    P_alias = np.sum(P[alias_mask])

    tad_vs_fund = 10.0 * np.log10((P_alias + 1e-30) / (P_fund + 1e-30))
    tad_vs_harm = 10.0 * np.log10((P_alias + 1e-30) / (P_harm + 1e-30))

    # Locate the single largest aliased spectral component
    P_alias_spec = np.where(alias_mask, P, 0.0)
    idx_max = np.argmax(P_alias_spec)
    spur_freq = freqs[idx_max]
    spur_dbc = 10.0 * np.log10((P_alias_spec[idx_max] + 1e-30) / (P_fund + 1e-30))

    # Normalized magnitude spectrum in dBc (ref = peak of fundamental)
    mag_dbc = 10.0 * np.log10((P + 1e-30) / (np.max(P[fund_mask]) + 1e-30))
    return tad_vs_fund, tad_vs_harm, spur_freq, spur_dbc, freqs, mag_dbc


# =============================================================================
# 4. MAIN DIAGNOSTIC EXECUTION
# =============================================================================
if __name__ == "__main__":
    Fs = 48000.0
    f0 = 2500.0

    # --- A. FILTER CHARACTERIZATION & EXACT LATENCY ---
    print("=" * 75)
    print("A. HALF-BAND FILTER CHARACTERIZATION (C++ 41-tap vs 121-tap vs SciPy)")
    print("=" * 75)
    h41, _ = design_halfband_bh(41)
    h121, _ = design_halfband_bh(121)

    w41, H41 = signal.freqz(h41, worN=8192, fs=2.0 * Fs)
    w121, H121 = signal.freqz(h121, worN=8192, fs=2.0 * Fs)

    # Check attenuation at H11 (27.5 kHz) and H13 (32.5 kHz)
    for f_check, label in [(20000, "20.0 kHz (audio edge)"),
                           (24000, "24.0 kHz (Nyquist)"),
                           (27500, "27.5 kHz (H11 of 2.5kHz)"),
                           (32500, "32.5 kHz (H13 of 2.5kHz)")]:
        a41 = 20.0 * np.log10(np.abs(np.interp(f_check, w41, H41)) + 1e-15)
        a121 = 20.0 * np.log10(np.abs(np.interp(f_check, w121, H121)) + 1e-15)
        print(f"  Attenuation at {label:25s}: 41-tap = {a41:6.2f} dB | 121-tap = {a121:6.2f} dB")

    # Measure exact round-trip latency on a unit impulse (identity core)
    imp = np.zeros(256)
    imp[0] = 1.0
    print("\n  Exact round-trip group delay (C++ 41-tap HalfBandFilter):")
    for ovs in [2, 4, 8]:
        y_imp = process_multirate(imp, lambda x, dt: x, Fs, ovs=ovs, num_taps_stage1=41, num_taps_outer=41)
        delay_samples = np.argmax(y_imp)
        print(f"    OVS {ovs}x : {delay_samples:2d} samples at {Fs/1e3:.0f} kHz ({delay_samples/Fs*1e3:.3f} ms)")

    # --- B. FORENSIC INVESTIGATION OF THE -46 dBc TAD FLOOR ---
    print("\n" + "=" * 75)
    print("B. FORENSIC INVESTIGATION OF THE TAD FLOOR (f0=2.5 kHz, Vin=10 Vpk)")
    print("=" * 75)
    N = int(0.20 * Fs)  # 200 ms matching C++
    t = np.arange(N) / Fs
    Vin = 10.0 * np.sin(2.0 * np.pi * f0 * t)

    tests = [
        ("C++ 41-tap (BE, tol=1e-6)  1x", 1, 41,  1e-6, 'be'),
        ("C++ 41-tap (BE, tol=1e-6)  2x", 2, 41,  1e-6, 'be'),
        ("C++ 41-tap (BE, tol=1e-6)  4x", 4, 41,  1e-6, 'be'),
        ("C++ 41-tap (BE, tol=1e-6)  8x", 8, 41,  1e-6, 'be'),
        ("Tight Newton (tol=1e-11)   4x", 4, 41,  1e-11,'be'),
        ("Trapezoidal rule (41-tap)  2x", 2, 41,  1e-6, 'trap'),
        ("Trapezoidal rule (41-tap)  4x", 4, 41,  1e-6, 'trap'),
        ("Sharp hb1 (121-tap, BE)    2x", 2, 121, 1e-6, 'be'),
        ("Sharp hb1 (121-tap, BE)    4x", 4, 121, 1e-6, 'be'),
        ("Sharp hb1 (121-tap, BE)    8x", 8, 121, 1e-6, 'be'),
    ]

    spectra = {}
    for label, ovs, taps1, tol, meth in tests:
        y = process_multirate(
            Vin,
            lambda x, dt: run_ebers_moll_chain(x, dt, tol=tol, method=meth),
            Fs, ovs=ovs, num_taps_stage1=taps1, num_taps_outer=41
        )
        tad_f, tad_h, sf, sd, freqs, mag = compute_tad(y, Fs, f0)
        spectra[label] = (freqs, mag, tad_f)
        print(f"  {label:32s} | TAD(vs H1)={tad_f:6.2f} dBc | TAD(vs Htot)={tad_h:6.2f} dBc "
              f"| Max Spur: {sf/1e3:5.2f} kHz ({sd:6.2f} dBc)")

    # --- C. PLOTS ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Filter magnitude response + harmonics of 2.5 kHz
    ax = axes[0]
    ax.plot(w41 / 1e3, 20 * np.log10(np.abs(H41) + 1e-15), 'r-', lw=2, label='C++ hb1 (41-tap Blackman-Harris)')
    ax.plot(w121 / 1e3, 20 * np.log10(np.abs(H121) + 1e-15), 'b--', lw=1.8, label='Steeper hb1 (121-tap Blackman-Harris)')
    ax.axvline(24.0, color='k', ls=':', lw=1, label='Base Nyquist (24 kHz)')
    ax.axvspan(24.0, 33.5, color='red', alpha=0.10, label='41-tap stopband transition (leakage zone)')
    for k in [9, 11, 13]:
        ax.axvline(k * 2.5, color='gray', ls='--', lw=0.9)
        ax.text(k * 2.5 + 0.3, -10, f'$H_{{{k}}}$\n({k*2.5:.1f}k)', fontsize=8)
    ax.set_xlim(0, 48)
    ax.set_ylim(-110, 5)
    ax.set_xlabel('Frequency at 2x Rate (kHz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title('Half-Band Decimation Filter Response (hb1)')
    ax.grid(True, ls=':', alpha=0.6)
    ax.legend(loc='lower left', fontsize=8)

    # Panel 2: Output FFT showing the folded H11 spur at 20.5 kHz
    ax = axes[1]
    for key, col, lw in [
        ("C++ 41-tap (BE, tol=1e-6)  1x", '0.75', 1.0),
        ("C++ 41-tap (BE, tol=1e-6)  2x", 'tab:orange', 1.4),
        ("C++ 41-tap (BE, tol=1e-6)  8x", 'tab:red', 1.4),
        ("Sharp hb1 (121-tap, BE)    8x", 'tab:blue', 1.4),
    ]:
        f_ax, m_ax, tad_val = spectra[key]
        ax.plot(f_ax / 1e3, m_ax, color=col, lw=lw, label=f"{key.strip()} (TAD={tad_val:.1f} dBc)")
    ax.annotate('Folded $H_{11}$ (48 - 27.5 = 20.5 kHz)\nleaking through 41-tap hb1!',
                xy=(20.5, -45), xytext=(9.5, -22),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                fontsize=8.5, color='darkred', fontweight='bold')
    ax.set_xlim(0, 24)
    ax.set_ylim(-120, 5)
    ax.set_xlabel('Baseband Frequency (kHz)')
    ax.set_ylabel('Magnitude (dBc)')
    ax.set_title('Origin of the -46 dBc TAD Floor')
    ax.grid(True, ls=':', alpha=0.6)
    ax.legend(loc='lower left', fontsize=7.5)

    plt.tight_layout()
    plt.savefig('filter_and_tad_forensics.png', dpi=200)
    plt.show()

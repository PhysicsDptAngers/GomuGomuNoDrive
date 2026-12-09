#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quantitative investigation for Reviewer #2 Comment 6:
  Part 1: Backward Euler vs. Trapezoidal rule (audio-band accuracy vs SPICE & switching damping)
  Part 2: Table 2 forensics (non-bandlimited vs band-limited SPICE reference, group-delay
          alignment with C++ 41-tap HalfBandFilter, and in-band spectral error < 20 kHz)
"""

import numpy as np
import scipy.signal as signal
from rubber_zener_core import (
    CONSTANTS,
    get_pot_resistances,
    simulate_spice_transient,
)


# =============================================================================
# 1. C++ 41-TAP HALF-BAND FILTER & MULTIRATE CASCADE
# =============================================================================
def design_halfband_bh(num_taps=41):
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
    return h


H41 = design_halfband_bh(41)


def upsample_hb41(x):
    """Matches C++ HalfBandFilter::upsample (exact delay: 10 base samples = 20 OVS samples)."""
    up = np.zeros(2 * len(x))
    up[0::2] = x
    return signal.lfilter(2.0 * H41, 1.0, up)


def downsample_hb41(x):
    """Matches C++ HalfBandFilter::downsample (hist_dn[21] selects even phase y[0::2])."""
    y = signal.lfilter(H41, 1.0, x)
    return y[0::2]


def decimate_cascade_hb41(x_high, ovs):
    """Decimates an oversampled signal down to 1x using the exact C++ 41-tap cascade."""
    if ovs == 1:
        return x_high, 0.0
    sig = x_high
    n_stages = int(np.log2(ovs))
    for _ in range(n_stages):
        sig = downsample_hb41(sig)
    # Exact downsample-only group delay in 1x samples: 10 (2x), 15 (4x), 17.5 (8x)
    delay_down = {2: 10.0, 4: 15.0, 8: 17.5}[ovs]
    return sig, delay_down


def process_cpp_ovs(Vin, core_fn, Fs, ovs=2):
    """Exact replica of C++ RubberZenerProcessor::process_block (41-tap HalfBandFilter)."""
    dt = 1.0 / (Fs * ovs)
    if ovs == 1:
        return core_fn(Vin, dt), 0
    n_stages = int(np.log2(ovs))
    sig = Vin
    for _ in range(n_stages):
        sig = upsample_hb41(sig)
    sig = core_fn(sig, dt)
    for _ in range(n_stages):
        sig = downsample_hb41(sig)
    # Exact round-trip group delay in 1x samples: 20 (2x), 30 (4x), 35 (8x)
    roundtrip_delay = {2: 20, 4: 30, 8: 35}[ovs]
    return sig, roundtrip_delay


# =============================================================================
# 2. UNIFIED 4D SOLVER (MODE 1 & MODE 2, BACKWARD EULER vs TRAPEZOIDAL)
# =============================================================================
def solve_ode_chain(Vin, dt, alpha_up=0.5, r_k_up=0.0, r_p_up=0.0, c_up=0.0, pos_up='up',
                    alpha_dn=None, r_k_dn=None, r_p_dn=None, c_dn=None, pos_dn=None,
                    R_in=CONSTANTS['R_in'], method='be', tol=1e-6):
    if alpha_dn is None: alpha_dn = alpha_up
    if r_k_dn is None:   r_k_dn = r_k_up
    if r_p_dn is None:   r_p_dn = r_p_up
    if c_dn is None:     c_dn = c_up
    if pos_dn is None:   pos_dn = pos_up

    Vt, Is, Bf, Br, IsD, Rd = (CONSTANTS['Vt'], CONSTANTS['Is'], CONSTANTS['Bf'],
                               CONSTANTS['Br'], CONSTANTS['IsD'], CONSTANTS['Rd'])
    R_up_U, R_low_U = get_pot_resistances(alpha_up)
    R_s_U = R_in + r_k_up + Rd
    R_up_D, R_low_D = get_pot_resistances(alpha_dn)
    R_s_D = R_in + r_k_dn + Rd

    V_out = np.zeros_like(Vin)
    X_up = np.zeros(4)
    X_dn = np.zeros(4)
    g_prev_up = 0.0
    g_prev_dn = 0.0

    def step_branch(X_prev, g_prev, vin, C, R_up, R_low, R_p, R_s, cap_pos):
        X = np.copy(X_prev)
        c_gain = (2.0 * C / dt) if (method == 'trap' and C > 0.0) else (C / dt)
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

            if cap_pos == 'up':
                g_curr = Vbe / R_low + ib - Vup / R_up
                if C > 0.0:
                    rhs = (g_curr + g_prev) if method == 'trap' else g_curr
                    f2 = c_gain * (Vup - X_prev[0]) - rhs
                    df2_dvup = c_gain + 1.0 / R_up
                else:
                    f2 = -g_curr
                    df2_dvup = 1.0 / R_up
                df2_dvbe = -1.0 / R_low - dib_dvbe
                df2_dvbc = -dib_dvbc

                f3 = iD - ic - ib - Vbe / R_low
                df3_dvup, df3_dvbe, df3_dvbc = 0.0, -dic_dvbe - dib_dvbe - 1.0 / R_low, -dic_dvbc - dib_dvbc
            else:
                g_curr = Vup / R_up - Vbe / R_low - ib
                if C > 0.0:
                    rhs = (g_curr + g_prev) if method == 'trap' else g_curr
                    f2 = c_gain * (Vbe - X_prev[1]) - rhs
                    df2_dvbe = c_gain + 1.0 / R_low + dib_dvbe
                else:
                    f2 = -g_curr
                    df2_dvbe = 1.0 / R_low + dib_dvbe
                df2_dvup = -1.0 / R_up
                df2_dvbc = dib_dvbc

                f3 = iD - ic - Vup / R_up
                df3_dvup, df3_dvbe, df3_dvbc = -1.0 / R_up, -dic_dvbe, -dic_dvbc

            f4 = vin - R_s * iD - Vd - Vup - Vbe

            F = np.array([f1, f2, f3, f4])
            J = np.array([
                [1.0,      -R_p * dic_dvbe, 1.0 - R_p * dic_dvbc, 0.0],
                [df2_dvup, df2_dvbe,        df2_dvbc,             0.0],
                [df3_dvup, df3_dvbe,        df3_dvbc,             diD_dvd],
                [-1.0,     -1.0,            0.0,                  -R_s * diD_dvd - 1.0]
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

        evbe = np.exp(np.clip(X[1] / Vt, -100.0, 80.0))
        evbc = np.exp(np.clip(X[2] / Vt, -100.0, 80.0))
        evd  = np.exp(np.clip(X[3] / Vt, -100.0, 80.0))
        ib = (Is / Bf) * (evbe - 1.0) + (Is / Br) * (evbc - 1.0)
        iD = IsD * (evd - 1.0)
        g_new = (X[1] / R_low + ib - X[0] / R_up) if cap_pos == 'up' else (X[0] / R_up - X[1] / R_low - ib)
        return X, g_new, iD

    for n, vin in enumerate(Vin):
        if vin >= 0.0:
            X_up, g_prev_up, iD = step_branch(X_up, g_prev_up, vin, c_up, R_up_U, R_low_U, r_p_up, R_s_U, pos_up)
            V_out[n] = vin - R_in * iD
            if c_dn > 0.0:
                R_b = R_up_D if pos_dn == 'up' else R_low_D
                idx = 0 if pos_dn == 'up' else 1
                X_dn[idx] *= np.exp(-dt / (R_b * c_dn))
                X_dn[1 if pos_dn == 'up' else 0] = 0.0
                g_prev_dn = -X_dn[idx] / R_b
            else:
                X_dn[0] = X_dn[1] = 0.0
                g_prev_dn = 0.0
            X_dn[2:] = 0.0
        else:
            X_dn, g_prev_dn, iD = step_branch(X_dn, g_prev_dn, -vin, c_dn, R_up_D, R_low_D, r_p_dn, R_s_D, pos_dn)
            V_out[n] = vin + R_in * iD
            if c_up > 0.0:
                R_b = R_up_U if pos_up == 'up' else R_low_U
                idx = 0 if pos_up == 'up' else 1
                X_up[idx] *= np.exp(-dt / (R_b * c_up))
                X_up[1 if pos_up == 'up' else 0] = 0.0
                g_prev_up = -X_up[idx] / R_b
            else:
                X_up[0] = X_up[1] = 0.0
                g_prev_up = 0.0
            X_up[2:] = 0.0
    return V_out


# =============================================================================
# 3. ERROR METRICS (TIME-DOMAIN NRMSE & AUDIO-BAND SPECTRAL ERROR)
# =============================================================================
def nrmse_pct(y_ref, y_est):
    denom = np.std(y_ref)
    if denom < 1e-9:
        return 0.0
    return 100.0 * np.sqrt(np.mean((y_ref - y_est) ** 2)) / denom


def spectral_error_inband(y_ref, y_est, Fs, f_max=20000.0):
    """Spectral NRMSE (%) across all FFT bins in [0, 20 kHz]."""
    N = min(len(y_ref), len(y_est))
    w = signal.windows.blackmanharris(N, sym=False)
    Y_ref = np.fft.rfft(y_ref[:N] * w)
    Y_est = np.fft.rfft(y_est[:N] * w)
    freqs = np.fft.rfftfreq(N, 1.0 / Fs)
    mask = freqs <= f_max

    spec_nrmse = 100.0 * np.linalg.norm(Y_ref[mask] - Y_est[mask]) / (np.linalg.norm(Y_ref[mask]) + 1e-30)
    return spec_nrmse


# =============================================================================
# PART 1: BACKWARD EULER vs TRAPEZOIDAL RULE
# =============================================================================
print("=" * 98)
print("PART 1: BACKWARD EULER vs. TRAPEZOIDAL RULE (AT 2x OVS = 96 kHz, C = 100 nF)")
print("=" * 98)

Fs = 48000.0
for mode_label, pos_str in [("Mode 1 (C || Rup)", "up"), ("Mode 2 (C || Rlow)", "down")]:
    print(f"\n--- {mode_label} ---")
    for freq in [100.0, 1000.0, 3500.0]:
        period = 1.0 / freq
        t_settle = max(10 * period, 0.150)
        sim_time = t_settle + 3 * period
        n_samp = int(sim_time * Fs)
        t_ode = np.arange(n_samp) / Fs
        Vin = 5.0 * np.sin(2 * np.pi * freq * t_ode)

        # SPICE reference (raw and 41-tap band-limited)
        t_sp, _, v_sp = simulate_spice_transient(
            v_in_peak=5.0, freq_hz=freq, num_periods=(sim_time / period) + 0.5,
            alpha_up=0.7, r_k_up=100.0, r_p_up=1000.0, c_up=100e-9, pos_up=pos_str,
            alpha_dn=0.7, r_k_dn=100.0, r_p_dn=1000.0, c_dn=100e-9, pos_dn=pos_str
        )
        v_sp_grid = np.interp(t_ode, t_sp, v_sp)
        t_hi = np.arange(n_samp * 2) / (Fs * 2.0)
        v_sp_bl, d_bl = decimate_cascade_hb41(np.interp(t_hi, t_sp, v_sp), ovs=2)
        d_bl = int(d_bl)  # 10 samples at 2x

        y_be, delay = process_cpp_ovs(
            Vin, lambda x, dt: solve_ode_chain(x, dt, 0.7, 100.0, 1000.0, 100e-9, pos_str, method='be'),
            Fs, ovs=2
        )
        y_tr, _ = process_cpp_ovs(
            Vin, lambda x, dt: solve_ode_chain(x, dt, 0.7, 100.0, 1000.0, 100e-9, pos_str, method='trap'),
            Fs, ovs=2
        )

        # Align exact group delay (20 samples round-trip vs 10 samples decimation-only)
        i0 = int(t_settle * Fs)
        i1 = n_samp - delay
        err_be_raw = nrmse_pct(v_sp_grid[i0:i1], y_be[i0 + delay:i1 + delay])
        err_tr_raw = nrmse_pct(v_sp_grid[i0:i1], y_tr[i0 + delay:i1 + delay])
        err_be_bl  = nrmse_pct(v_sp_bl[i0 + d_bl:i1 + d_bl], y_be[i0 + delay:i1 + delay])
        err_tr_bl  = nrmse_pct(v_sp_bl[i0 + d_bl:i1 + d_bl], y_tr[i0 + delay:i1 + delay])
        diff_be_tr = nrmse_pct(y_tr[i0 + delay:i1 + delay], y_be[i0 + delay:i1 + delay])
        print(
            f"  f0 = {freq:6.1f} Hz | BE vs Raw: {err_be_raw:.3f}% | Trap vs Raw: {err_tr_raw:.3f}% | "
            f"BE vs BL: {err_be_bl:.3f}% | Trap vs BL: {err_tr_bl:.3f}% | BE vs Trap: {diff_be_tr:.4f}%"
        )

# Stiff switching oscillation test (small C = 1 nF + discontinuous +/-10 V square wave)
t_sq = np.arange(int(0.01 * Fs)) / Fs
Vin_sq = 10.0 * np.sign(np.sin(2 * np.pi * 1000.0 * t_sq))
y_be_sq = solve_ode_chain(Vin_sq, 1.0 / (2 * Fs), 0.8, 0.0, 2000.0, 1e-9, 'down', method='be')
y_tr_sq = solve_ode_chain(Vin_sq, 1.0 / (2 * Fs), 0.8, 0.0, 2000.0, 1e-9, 'down', method='trap')
osc_be = np.sqrt(np.mean(np.diff(y_be_sq, n=2) ** 2))
osc_tr = np.sqrt(np.mean(np.diff(y_tr_sq, n=2) ** 2))
print(f"\n  Stiff Square-Wave Switching (C = 1 nF, Mode 2): 2nd-diff roughness BE = {osc_be:.4f} V vs Trap = {osc_tr:.4f} V")


# =============================================================================
# PART 2: TABLE 2 FORENSICS (RAW vs BAND-LIMITED SPICE & IN-BAND SPECTRAL ERROR)
# =============================================================================
print("\n" + "=" * 98)
print("PART 2: TABLE 2 FORENSICS (N = 30 RANDOMIZED RUNS, STEADY-STATE, C != 0)")
print("=" * 98)

rng = np.random.default_rng(123)
ovs_list = [1, 2, 4, 8]
res_raw_nrmse  = {o: [] for o in ovs_list}
res_bl_nrmse   = {o: [] for o in ovs_list}
res_spec_err   = {o: [] for o in ovs_list}

for run in range(30):
    a_u, a_d = rng.uniform(0.0, 1.0, size=2)
    rk_u, rk_d = rng.uniform(0.0, 10e3, size=2)
    rp_u, rp_d = rng.uniform(1.0, 5e3, size=2)
    p_u, p_d = rng.choice(['up', 'down'], size=2)
    if rng.random() > 0.5:
        c_u, c_d = rng.uniform(1e-9, 220e-9), 0.0
    else:
        c_u, c_d = 0.0, rng.uniform(1e-9, 220e-9)
    vpk = rng.uniform(1.0, 7.0)
    freq = 10 ** rng.uniform(np.log10(40.0), np.log10(2500.0))

    period = 1.0 / freq
    t_settle = max(10 * period, 0.150)
    sim_time = t_settle + 3 * period
    n_samp = int(sim_time * Fs)
    t_ode = np.arange(n_samp) / Fs
    Vin = vpk * np.sin(2 * np.pi * freq * t_ode)

    t_sp, _, v_sp = simulate_spice_transient(
        v_in_peak=vpk, freq_hz=freq, num_periods=(sim_time / period) + 0.5,
        alpha_up=a_u, r_k_up=rk_u, r_p_up=rp_u, c_up=c_u, pos_up=p_u,
        alpha_dn=a_d, r_k_dn=rk_d, r_p_dn=rp_d, c_dn=c_d, pos_dn=p_d
    )
    v_sp_1x_raw = np.interp(t_ode, t_sp, v_sp)
    i0 = int(t_settle * Fs)

    for ovs in ovs_list:
        y_mod, rt_delay = process_cpp_ovs(
            Vin,
            lambda x, dt: solve_ode_chain(x, dt, a_u, rk_u, rp_u, c_u, p_u, a_d, rk_d, rp_d, c_d, p_d, method='be'),
            Fs, ovs=ovs
        )

        # 1. Against RAW non-bandlimited SPICE (with exact group delay aligned)
        i1_raw = n_samp - rt_delay
        err_raw = nrmse_pct(v_sp_1x_raw[i0:i1_raw], y_mod[i0 + rt_delay:i1_raw + rt_delay])
        res_raw_nrmse[ovs].append(err_raw)

        # 2. Against BAND-LIMITED SPICE (sampled at Fs*ovs and decimated with same H41 filter)
        if ovs == 1:
            v_sp_bl = v_sp_1x_raw
            d_bl = 0.0
        else:
            t_hi = np.arange(n_samp * ovs) / (Fs * ovs)
            v_sp_hi = np.interp(t_hi, t_sp, v_sp)
            v_sp_bl, d_bl = decimate_cascade_hb41(v_sp_hi, ovs)

        # Align exact group delay (handles integer 10/15 and half-integer 17.5 at 8x)
        max_d = int(np.ceil(max(rt_delay, d_bl)))
        i1_bl = n_samp - max_d
        idx_ref = np.arange(i0, i1_bl)
        y_seg = y_mod[idx_ref + rt_delay]
        if d_bl == int(d_bl):
            sp_seg = v_sp_bl[idx_ref + int(d_bl)]
        else:
            sp_seg = np.interp(idx_ref + d_bl, np.arange(len(v_sp_bl)), v_sp_bl)

        err_bl = nrmse_pct(sp_seg, y_seg)
        res_bl_nrmse[ovs].append(err_bl)

        # 3. In-band spectral error (f <= 20 kHz) against band-limited SPICE
        err_sp = spectral_error_inband(sp_seg, y_seg, Fs, f_max=20000.0)
        res_spec_err[ovs].append(err_sp)

print(f"\n{'OVS':>4s} | {'Time NRMSE vs Raw SPICE':>24s} | {'Time NRMSE vs Band-Lim SPICE':>28s} | {'In-Band Spectral Error (<20kHz)':>31s}")
print("-" * 96)
for ovs in ovs_list:
    r_m, r_s = np.mean(res_raw_nrmse[ovs]), np.std(res_raw_nrmse[ovs]) / np.sqrt(30)
    b_m, b_s = np.mean(res_bl_nrmse[ovs]),  np.std(res_bl_nrmse[ovs])  / np.sqrt(30)
    s_m, s_s = np.mean(res_spec_err[ovs]),  np.std(res_spec_err[ovs])  / np.sqrt(30)
    print(f" {ovs}x  | {r_m:10.3f}% +/- {r_s:.3f}%   | {b_m:12.3f}% +/- {b_s:.3f}%     | {s_m:14.3f}% +/- {s_s:.3f}%")

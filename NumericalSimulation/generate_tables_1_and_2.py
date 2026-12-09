
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates exact numerical metrics for revised Table 1 (full-band vs audible-band TAD
and filter latency) and revised Table 2 (time-domain NRMSE + audio-band spectral NRMSE
against band-limited, group-delay-aligned SPICE reference) using the unified 41-tap
half-band polyphase filter ('hb41').
"""

import time
import concurrent.futures
import numpy as np
import scipy.signal as signal
from scipy.interpolate import CubicSpline

from rubber_zener_core import (
    simulate_spice_transient,
    simulate_ode_transient,
    decimate_reference_hb41,
)


# =============================================================================
# 1. TAD COMPUTATION (FULL-BAND [0, 24 kHz] vs AUDIBLE-BAND [0, 20 kHz])
# =============================================================================
def compute_tad_metrics(y, Fs, f0, notch_hz=45.0, discard_samples=2000):
    sig = y[discard_samples:]
    sig = sig - np.mean(sig)
    N = len(sig)
    w = signal.windows.blackmanharris(N, sym=False)
    P = np.abs(np.fft.rfft(sig * w)) ** 2
    freqs = np.fft.rfftfreq(N, 1.0 / Fs)

    harm_mask = np.zeros_like(freqs, dtype=bool)
    dc_mask = freqs <= notch_hz
    k = 1
    while k * f0 < Fs / 2.0:
        harm_mask |= (np.abs(freqs - k * f0) <= notch_hz)
        k += 1

    alias_full_mask = (~harm_mask) & (~dc_mask)
    alias_aud_mask  = alias_full_mask & (freqs <= 20000.0)

    P_harm = np.sum(P[harm_mask])
    tad_full = 10.0 * np.log10((np.sum(P[alias_full_mask]) + 1e-30) / (P_harm + 1e-30))
    tad_aud  = 10.0 * np.log10((np.sum(P[alias_aud_mask])  + 1e-30) / (P_harm + 1e-30))
    return tad_full, tad_aud


# =============================================================================
# 2. ERROR METRICS FOR TABLE 2
# =============================================================================
def compute_time_nrmse(y_ref, y_est):
    denom = np.std(y_ref)
    if denom < 1e-9:
        return 0.0
    return 100.0 * np.sqrt(np.mean((y_ref - y_est) ** 2)) / denom


def compute_audible_spectral_nrmse(y_ref, y_est, Fs, f_max=20000.0):
    """Magnitude spectral NRMSE (%) across (0, 20 kHz] using a Blackman-Harris window."""
    N = min(len(y_ref), len(y_est))
    w = signal.windows.blackmanharris(N, sym=False)
    mag_ref = np.abs(np.fft.rfft(y_ref[:N] * w))
    mag_est = np.abs(np.fft.rfft(y_est[:N] * w))
    freqs = np.fft.rfftfreq(N, 1.0 / Fs)
    mask = (freqs > 0.0) & (freqs <= f_max)
    denom = np.linalg.norm(mag_ref[mask])
    if denom < 1e-12:
        return 0.0
    return 100.0 * np.linalg.norm(mag_ref[mask] - mag_est[mask]) / denom


# =============================================================================
# 3. PARALLEL MONTE CARLO WORKER FOR TABLE 2
# =============================================================================
def _mc_worker(args):
    seed, c_mode, regime = args
    rng = np.random.default_rng(seed)

    alpha_up = rng.uniform(0.0, 1.0)
    r_k_up   = rng.uniform(0.0, 10e3)
    r_p_up   = rng.uniform(1.0, 5e3)
    alpha_dn = rng.uniform(0.0, 1.0)
    r_k_dn   = rng.uniform(0.0, 10e3)
    r_p_dn   = rng.uniform(1.0, 5e3)
    pos_up   = rng.choice(['up', 'down'])
    pos_dn   = rng.choice(['up', 'down'])

    if c_mode == 'zero':
        c_up, c_dn = 0.0, 0.0
    else:
        if rng.random() > 0.5:
            c_up, c_dn = rng.uniform(1e-9, 220e-9), 0.0
        else:
            c_up, c_dn = 0.0, rng.uniform(1e-9, 220e-9)

    v_in_peak = rng.uniform(1.0, 7.0)
    freq = 10 ** rng.uniform(np.log10(40.0), np.log10(2500.0))

    Fs = 48000.0
    period = 1.0 / freq
    n_eval = 3

    if regime == 'attack':
        t_settle = 0.0
        sim_time = n_eval * period
    else:
        t_settle = max(10 * period, 0.150)
        sim_time = t_settle + n_eval * period

    # Ensure SPICE covers the full padded horizon (+45 base samples) even at 2.5 kHz
    num_periods_sim = ((sim_time + 45.0 / Fs) / period) + 0.2
    n_samples = max(int(sim_time * Fs), 32)
    t_ode = np.arange(n_samples) / Fs
    Vin_ode = v_in_peak * np.sin(2.0 * np.pi * freq * t_ode)

    # Single golden SPICE simulation per parameter set
    t_sp, _, v_sp = simulate_spice_transient(
        v_in_peak=v_in_peak, freq_hz=freq, num_periods=num_periods_sim,
        alpha_up=alpha_up, r_k_up=r_k_up, r_p_up=r_p_up, c_up=c_up, pos_up=pos_up,
        alpha_dn=alpha_dn, r_k_dn=r_k_dn, r_p_dn=r_p_dn, c_dn=c_dn, pos_dn=pos_dn
    )

    out = {}
    for ovs in [1, 2, 4, 8]:
        v_ode = simulate_ode_transient(
            Vin_ode, Fs,
            alpha_up=alpha_up, r_k_up=r_k_up, r_p_up=r_p_up, c_up=c_up, pos_up=pos_up,
            alpha_dn=alpha_dn, r_k_dn=r_k_dn, r_p_dn=r_p_dn, c_dn=c_dn, pos_dn=pos_dn,
            ovs=ovs, filter_type='hb41'
        )

        # Band-limit SPICE with the exact same 41-tap decimation cascade & align group delay
        if ovs == 1:
            v_sp_ref = np.interp(t_ode, t_sp, v_sp)
        else:
            t_hi = np.arange((n_samples + 40) * ovs) / (Fs * ovs)
            v_sp_hi = np.interp(t_hi, t_sp, v_sp)
            v_sp_dec, d_down = decimate_reference_hb41(v_sp_hi, ovs)
            t_dec = np.arange(len(v_sp_dec)) / Fs
            cs = CubicSpline(t_dec, v_sp_dec, extrapolate=True)
            v_sp_ref = cs(t_ode + d_down / Fs)

        mask = (t_ode >= t_settle)
        y_r = v_sp_ref[mask]
        y_m = v_ode[mask]

        t_err = compute_time_nrmse(y_r, y_m)
        s_err = compute_audible_spectral_nrmse(y_r, y_m, Fs, f_max=20000.0)
        out[ovs] = (t_err, s_err)

    return out


if __name__ == "__main__":
    Fs = 48000.0

    # --- PART 1: TABLE 1 (FULL-BAND vs AUDIBLE-BAND TAD WITH 'hb41') ---
    print("=" * 84)
    print("TABLE 1: ALIASING REJECTION (f0 = 2.5 kHz, Vin = 10 Vpk, Fs = 48 kHz, filter='hb41')")
    print("=" * 84)
    N_t1 = int(0.20 * Fs)
    t1 = np.arange(N_t1) / Fs
    Vin_t1 = 10.0 * np.sin(2.0 * np.pi * 2500.0 * t1)

    for ovs in [1, 2, 4, 8]:
        y_t1 = simulate_ode_transient(
            Vin_t1, Fs,
            alpha_up=0.5, r_k_up=10.0, r_p_up=1000.0, c_up=100e-9,
            ovs=ovs, filter_type='hb41'
        )
        tad_f, tad_a = compute_tad_metrics(y_t1, Fs, 2500.0)
        lat_samp = {1: 0, 2: 20, 4: 30, 8: 35}[ovs]
        print(f"  OVS {ovs}x | Latency: {lat_samp:2d} samp ({lat_samp/Fs*1e3:.2f} ms) | "
              f"Full-Band TAD [0-24kHz]: {tad_f:6.2f} dBc | Audible TAD [0-20kHz]: {tad_a:6.2f} dBc")

    # --- PART 2: TABLE 2 (MONTE CARLO VALIDATION, N = 200 RUNS PER CONDITION) ---
    N_RUNS = 200
    print(f"\n" + "=" * 84)
    print(f"TABLE 2: MONTE CARLO VALIDATION (N = {N_RUNS} runs/regime, Band-Limited SPICE, filter='hb41')")
    print("=" * 84)

    t0 = time.time()
    for c_mode, c_label in [('zero', 'C = 0 (Memoryless)'), ('single', 'C != 0 (Reactive Dynamic)')]:
        print(f"\n--- {c_label} ---")
        results = {}
        for regime in ['attack', 'steady_state']:
            tasks = [
                (10000 * (1 if c_mode == 'zero' else 2) + (0 if regime == 'attack' else 5000) + i, c_mode, regime)
                for i in range(N_RUNS)
            ]
            res_ovs = {o: {'t': [], 's': []} for o in [1, 2, 4, 8]}
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                for item in ex.map(_mc_worker, tasks):
                    for o in [1, 2, 4, 8]:
                        res_ovs[o]['t'].append(item[o][0])
                        res_ovs[o]['s'].append(item[o][1])
            results[regime] = res_ovs

        for o in [1, 2, 4, 8]:
            at_t = np.array(results['attack'][o]['t'])
            at_s = np.array(results['attack'][o]['s'])
            st_t = np.array(results['steady_state'][o]['t'])
            st_s = np.array(results['steady_state'][o]['s'])
            print(
                f"  OVS {o}x | Attack: Time={at_t.mean():.2f} +/- {at_t.std()/np.sqrt(N_RUNS):.2f}% "
                f"(Max {at_t.max():.2f}%), Spec(<20k)={at_s.mean():.2f} +/- {at_s.std()/np.sqrt(N_RUNS):.2f}% | "
                f"Steady: Time={st_t.mean():.2f} +/- {st_t.std()/np.sqrt(N_RUNS):.2f}% "
                f"(Max {st_t.max():.2f}%), Spec(<20k)={st_s.mean():.2f} +/- {st_s.std()/np.sqrt(N_RUNS):.2f}%"
            )

    print(f"\nCompleted in {time.time() - t0:.1f} s.")

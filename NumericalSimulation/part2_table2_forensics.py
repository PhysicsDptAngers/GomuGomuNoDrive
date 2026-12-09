#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import scipy.signal as signal
from rubber_zener_core import CONSTANTS, simulate_spice_transient
from benchmark_be_trap_and_spice import H41, solve_ode_chain, nrmse_pct, spectral_error_inband

def process_cpp_exact(Vin, core_fn, Fs, ovs=2):
    dt = 1.0 / (Fs * ovs)
    if ovs == 1:
        return core_fn(Vin, dt), 0
    sig = Vin
    for _ in range(int(np.log2(ovs))):
        up = np.zeros(2 * len(sig))
        up[0::2] = sig
        sig = signal.lfilter(2.0 * H41, 1.0, up)
    sig = core_fn(sig, dt)
    for _ in range(int(np.log2(ovs))):
        sig = signal.lfilter(H41, 1.0, sig)[0::2]
    # Exact round-trip group delay of C++ HalfBandFilter: 20 (2x), 30 (4x), 35 (8x)
    return sig, {2: 20, 4: 30, 8: 35}[ovs]

Fs = 48000.0
rng = np.random.default_rng(123)
ovs_list = [1, 2, 4, 8]
res_raw, res_bl, res_spec = ({o: [] for o in ovs_list} for _ in range(3))

for _ in range(30):
    a_u, a_d = rng.uniform(0.0, 1.0, size=2)
    rk_u, rk_d = rng.uniform(0.0, 10e3, size=2)
    rp_u, rp_d = rng.uniform(1.0, 5e3, size=2)
    p_u, p_d = rng.choice(['up', 'down'], size=2)
    c_u, c_d = (rng.uniform(1e-9, 220e-9), 0.0) if rng.random() > 0.5 else (0.0, rng.uniform(1e-9, 220e-9))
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
        y_mod, rt_delay = process_cpp_exact(
            Vin,
            lambda x, dt: solve_ode_chain(x, dt, a_u, rk_u, rp_u, c_u, p_u, a_d, rk_d, rp_d, c_d, p_d, method='be'),
            Fs, ovs=ovs
        )
        i1 = n_samp - rt_delay
        y_seg = y_mod[i0 + rt_delay:i1 + rt_delay]

        # 1. Against RAW non-bandlimited SPICE
        res_raw[ovs].append(nrmse_pct(v_sp_1x_raw[i0:i1], y_seg))

        # 2. Against BAND-LIMITED SPICE (decimated with identical H41 filter & exact fractional delay alignment)
        if ovs == 1:
            sp_seg = v_sp_1x_raw[i0:i1]
        else:
            t_hi = np.arange(n_samp * ovs) / (Fs * ovs)
            sig_sp = np.interp(t_hi, t_sp, v_sp)
            for _ in range(int(np.log2(ovs))):
                sig_sp = signal.lfilter(H41, 1.0, sig_sp)[0::2]
            # Exact downsampling delay: 10 (2x), 15 (4x), 17.5 (8x)
            d_down = {2: 10.0, 4: 15.0, 8: 17.5}[ovs]
            sp_seg = np.interp(t_ode[i0:i1] + d_down / Fs, t_ode, sig_sp)

        res_bl[ovs].append(nrmse_pct(sp_seg, y_seg))
        res_spec[ovs].append(spectral_error_inband(sp_seg, y_seg, Fs, f_max=20000.0))

print(f"\n{'OVS':>4s} | {'Time NRMSE vs Raw SPICE':>24s} | {'Time NRMSE vs Band-Lim SPICE':>28s} | {'In-Band Spectral Error (<20kHz)':>31s}")
print("-" * 96)
for ovs in ovs_list:
    r_m, r_s = np.mean(res_raw[ovs]),  np.std(res_raw[ovs])  / np.sqrt(30)
    b_m, b_s = np.mean(res_bl[ovs]),   np.std(res_bl[ovs])   / np.sqrt(30)
    s_m, s_s = np.mean(res_spec[ovs]), np.std(res_spec[ovs]) / np.sqrt(30)
    print(f" {ovs}x  | {r_m:10.3f}% +/- {r_s:.3f}%   | {b_m:12.3f}% +/- {b_s:.3f}%     | {s_m:14.3f}% +/- {s_s:.3f}%")

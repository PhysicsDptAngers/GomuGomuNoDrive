
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Worst-case convergence and numerical stability benchmark for the 4D Ebers-Moll solver.
Tests extreme circuit corners, deep BJT saturation, and discontinuous square-wave transients.
"""

import numpy as np
import scipy.signal as signal
from rubber_zener_core import CONSTANTS, get_pot_resistances


def solve_step_instrumented(X_prev, vin, dt, C, R_up, R_low, R_p, R_s, cap_pos='up', max_iter=50, tol=1e-6):
    """Instrumented version of solve_ebers_moll_step recording solver diagnostics."""
    Vt = CONSTANTS['Vt']
    Is = CONSTANTS['Is']
    Bf = CONSTANTS['Bf']
    Br = CONSTANTS['Br']
    IsD = CONSTANTS['IsD']

    X = np.copy(X_prev)
    final_step = np.zeros(4)
    converged = False
    singular_count = 0
    clamp_transient_hits = 0

    for it in range(1, max_iter + 1):
        Vup, Vbe, Vbc, Vd = X

        evbe = np.exp(np.clip(Vbe / Vt, -100.0, 80.0))
        evbc = np.exp(np.clip(Vbc / Vt, -100.0, 80.0))
        evd  = np.exp(np.clip(Vd  / Vt, -100.0, 80.0))

        ic = Is * (evbe - evbc) - (Is / Br) * (evbc - 1.0)
        ib = (Is / Bf) * (evbe - 1.0) + (Is / Br) * (evbc - 1.0)
        iD = IsD * (evd - 1.0)

        dic_dvbe = Is * (evbe / Vt)
        dic_dvbc = -Is * (evbc / Vt) - (Is / Br) * (evbc / Vt)
        dib_dvbe = (Is / Bf) * (evbe / Vt)
        dib_dvbc = (Is / Br) * (evbc / Vt)
        diD_dvd  = IsD * (evd / Vt)

        f1 = Vbc - R_p * ic + Vup
        if C > 0.0:
            if cap_pos == 'up':
                f2 = C * (Vup - X_prev[0]) / dt - Vbe / R_low - ib + Vup / R_up
                df2_dvup = C / dt + 1.0 / R_up
                df2_dvbe = -1.0 / R_low - dib_dvbe
                df2_dvbc = -dib_dvbc
            else:
                f2 = C * (Vbe - X_prev[1]) / dt + Vbe / R_low + ib - Vup / R_up
                df2_dvup = -1.0 / R_up
                df2_dvbe = C / dt + 1.0 / R_low + dib_dvbe
                df2_dvbc = dib_dvbc
        else:
            f2 = -Vbe / R_low - ib + Vup / R_up
            df2_dvup = 1.0 / R_up
            df2_dvbe = -1.0 / R_low - dib_dvbe
            df2_dvbc = -dib_dvbc

        if cap_pos == 'up':
            f3 = iD - ic - ib - Vbe / R_low
            df3_dvup, df3_dvbe, df3_dvbc = 0.0, -dic_dvbe - dib_dvbe - 1.0 / R_low, -dic_dvbc - dib_dvbc
        else:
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
            singular_count += 1
            dX = F * 0.01

        final_step = np.clip(dX, -1.0, 1.0)
        X -= final_step

        if X[1] > 0.9 or X[2] > 0.9 or X[3] > 0.9:
            clamp_transient_hits += 1
            X[1] = min(X[1], 0.9)
            X[2] = min(X[2], 0.9)
            X[3] = min(X[3], 0.9)

        if np.max(np.abs(final_step)) < tol:
            converged = True
            break

    # Evaluate final residual norm at converged state
    Vup, Vbe, Vbc, Vd = X
    evbe = np.exp(np.clip(Vbe / Vt, -100.0, 80.0))
    evbc = np.exp(np.clip(Vbc / Vt, -100.0, 80.0))
    evd  = np.exp(np.clip(Vd  / Vt, -100.0, 80.0))
    ic = Is * (evbe - evbc) - (Is / Br) * (evbc - 1.0)
    ib = (Is / Bf) * (evbe - 1.0) + (Is / Br) * (evbc - 1.0)
    iD = IsD * (evd - 1.0)
    f1 = Vbc - R_p * ic + Vup
    if C > 0.0:
        f2 = (C * (Vup - X_prev[0]) / dt - Vbe / R_low - ib + Vup / R_up) if cap_pos == 'up' else \
             (C * (Vbe - X_prev[1]) / dt + Vbe / R_low + ib - Vup / R_up)
    else:
        f2 = -Vbe / R_low - ib + Vup / R_up
    f3 = (iD - ic - ib - Vbe / R_low) if cap_pos == 'up' else (iD - ic - Vup / R_up)
    f4 = vin - R_s * iD - Vd - Vup - Vbe

    res_v = max(abs(f1), abs(f4))  # KVL voltage residual (V)
    res_i = max(abs(f2), abs(f3))  # KCL current residual (A)
    clamp_active_at_sol = (X[1] >= 0.9 - 1e-12) or (X[2] >= 0.9 - 1e-12) or (X[3] >= 0.9 - 1e-12)
    has_nan = not np.all(np.isfinite(X))

    stats = {
        'iters': it,
        'converged': converged,
        'singular': singular_count,
        'clamp_transient': clamp_transient_hits,
        'clamp_final': int(clamp_active_at_sol),
        'res_v': res_v,
        'res_i': res_i,
        'nan': int(has_nan)
    }
    return X, stats


def run_trajectory(Vin, Fs, alpha_up, r_k_up, r_p_up, c_up, pos_up,
                   alpha_dn, r_k_dn, r_p_dn, c_dn, pos_dn, R_in=10e3, ovs=2):
    Vin_proc = signal.resample_poly(Vin, ovs, 1) if ovs > 1 else Vin
    dt = 1.0 / (Fs * ovs)

    R_up_U, R_low_U = get_pot_resistances(alpha_up)
    R_s_U = R_in + r_k_up + CONSTANTS['Rd']
    R_up_D, R_low_D = get_pot_resistances(alpha_dn)
    R_s_D = R_in + r_k_dn + CONSTANTS['Rd']

    X_up = np.zeros(4)
    X_dn = np.zeros(4)
    all_stats = []

    for vin in Vin_proc:
        if vin >= 0.0:
            X_up, st = solve_step_instrumented(X_up, vin, dt, c_up, R_up_U, R_low_U, r_p_up, R_s_U, pos_up)
            if c_dn > 0.0:
                R_bleed = R_up_D if pos_dn == 'up' else R_low_D
                idx = 0 if pos_dn == 'up' else 1
                X_dn[idx] *= np.exp(-dt / (R_bleed * c_dn))
                X_dn[1 if pos_dn == 'up' else 0] = 0.0
            else:
                X_dn[0] = X_dn[1] = 0.0
            X_dn[2:] = 0.0
        else:
            X_dn, st = solve_step_instrumented(X_dn, -vin, dt, c_dn, R_up_D, R_low_D, r_p_dn, R_s_D, pos_dn)
            if c_up > 0.0:
                R_bleed = R_up_U if pos_up == 'up' else R_low_U
                idx = 0 if pos_up == 'up' else 1
                X_up[idx] *= np.exp(-dt / (R_bleed * c_up))
                X_up[1 if pos_up == 'up' else 0] = 0.0
            else:
                X_up[0] = X_up[1] = 0.0
            X_up[2:] = 0.0
        all_stats.append(st)
    return all_stats


def summarize(name, stats_list):
    iters = np.array([s['iters'] for s in stats_list])
    conv = np.array([s['converged'] for s in stats_list])
    sing = sum(s['singular'] for s in stats_list)
    cl_tr = sum(1 for s in stats_list if s['clamp_transient'] > 0)
    cl_fi = sum(s['clamp_final'] for s in stats_list)
    nans = sum(s['nan'] for s in stats_list)
    max_rv = max(s['res_v'] for s in stats_list)
    max_ri = max(s['res_i'] for s in stats_list)
    n_tot = len(stats_list)

    print(f"=== {name} (N = {n_tot:,} solves) ===")
    print(f"  Iterations : mean = {iters.mean():.2f}, P99 = {np.percentile(iters, 99):.0f}, max = {iters.max()}")
    print(f"  Failures   : non-conv = {np.sum(~conv)} ({100*np.mean(~conv):.4f}%), NaN = {nans}, singular J = {sing}")
    print(f"  0.9V Clamp : transient steps = {cl_tr} ({100*cl_tr/n_tot:.2f}%), AT FINAL SOLUTION = {cl_fi} ({100*cl_fi/n_tot:.4f}%)")
    print(f"  Max Resid. : KVL = {max_rv:.2e} V, KCL = {max_ri:.2e} A\n")


if __name__ == "__main__":
    Fs = 48000.0
    t = np.arange(int(0.05 * Fs)) / Fs  # 50 ms bursts (4800 OVS 2x samples per run)

    # 1. Stiffest exponential regime (low R_in = 100 Ohm, min threshold, 20 Vpk sine at 2.5 kHz)
    vin_sine = 20.0 * np.sin(2 * np.pi * 2500.0 * t)
    st_stiff = run_trajectory(vin_sine, Fs, 1.0, 0.0, 0.0, 0.0, 'up', 1.0, 0.0, 0.0, 0.0, 'up', R_in=100.0)
    summarize("Edge Case 1: Stiff Exponential (R_S=100 Ohm, 20 Vpk, 2.5 kHz)", st_stiff)

    # 2. Deep BJT saturation + max threshold + large C_gamma (Mode 1 & Mode 2)
    st_sat1 = run_trajectory(vin_sine, Fs, 0.0, 0.0, 15e3, 220e-9, 'up', 0.0, 0.0, 15e3, 220e-9, 'up', R_in=1.48e3)
    summarize("Edge Case 2a: Deep Saturation + Mode 1 (R_P=15k, C=220nF, 20 Vpk)", st_sat1)

    st_sat2 = run_trajectory(vin_sine, Fs, 0.0, 0.0, 15e3, 220e-9, 'down', 0.0, 0.0, 15e3, 220e-9, 'down', R_in=1.48e3)
    summarize("Edge Case 2b: Deep Saturation + Mode 2 (R_P=15k, C=220nF, 20 Vpk)", st_sat2)

    # 3. Discontinuous square-wave transient (+/- 15 V, asymmetric, reactive)
    vin_sq = 15.0 * np.sign(np.sin(2 * np.pi * 1000.0 * t))
    st_sq = run_trajectory(vin_sq, Fs, 0.0, 0.0, 10e3, 100e-9, 'down', 1.0, 0.0, 10e3, 100e-9, 'down', R_in=1.48e3)
    summarize("Edge Case 3: Discontinuous Square Wave (+/-15 V, Asymmetric, Mode 2)", st_sq)

    # 4. Monte Carlo Parameter Extremes (N = 250 corner/interior runs -> 1.2M solves)
    rng = np.random.default_rng(42)
    mc_stats = []
    for _ in range(250):
        a_u, a_d = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=2)
        rk_u, rk_d = rng.choice([0.0, 1e3, 10e3], size=2)
        rp_u, rp_d = rng.choice([0.0, 5e3, 15e3], size=2)
        c_u = rng.choice([0.0, 1e-9, 22e-9, 220e-9])
        c_d = rng.choice([0.0, 1e-9, 22e-9, 220e-9])
        p_u, p_d = rng.choice(['up', 'down'], size=2)
        r_in = rng.choice([100.0, 1.48e3, 10e3])
        vpk = rng.uniform(0.5, 20.0)
        f0 = 10 ** rng.uniform(np.log10(40.0), np.log10(5000.0))
        vin_mc = vpk * np.sin(2 * np.pi * f0 * t)
        mc_stats.extend(run_trajectory(vin_mc, Fs, a_u, rk_u, rp_u, c_u, p_u, a_d, rk_d, rp_d, c_d, p_d, R_in=r_in))
    summarize("Monte Carlo Extreme-Corner Sweep (250 runs, 1.2M solves)", mc_stats)

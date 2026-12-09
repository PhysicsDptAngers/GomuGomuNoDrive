#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import concurrent.futures
import numpy as np
import rubber_zener_core as rzc

def nrmse_pct(y_ref, y_est):
    denom = np.std(y_ref)
    return 0.0 if denom < 1e-9 else 100.0 * np.sqrt(np.mean((y_ref - y_est) ** 2)) / denom

def run_8d_exact_node_voltage(Vin, Fs, alpha_up, r_k_up, r_p_up, c_up, pos_up,
                              alpha_dn, r_k_dn, r_p_dn, c_dn, pos_dn, ovs=2):
    """Référence 8D séquentielle avec la bonne résistance série (Rk + Rd) sur la branche inactive."""
    R_in = rzc.CONSTANTS['R_in']
    Rd = rzc.CONSTANTS['Rd']
    R_up_U, R_low_U = rzc.get_pot_resistances(alpha_up)
    R_up_D, R_low_D = rzc.get_pot_resistances(alpha_dn)

    R_s_U_act, R_s_U_inact = R_in + r_k_up + Rd, r_k_up + Rd
    R_s_D_act, R_s_D_inact = R_in + r_k_dn + Rd, r_k_dn + Rd

    rt_delay = {1: 0, 2: 20, 4: 30, 8: 35}[ovs]
    if ovs > 1:
        Vin_proc = np.pad(Vin, (0, rt_delay), mode='edge')
        for _ in range(int(np.log2(ovs))):
            Vin_proc = rzc.upsample_hb41(Vin_proc)
    else:
        Vin_proc = Vin

    dt = 1.0 / (Fs * ovs)
    V_out_proc = np.zeros_like(Vin_proc)
    X_up = np.zeros(4)
    X_dn = np.zeros(4)

    for n, vin in enumerate(Vin_proc):
        if vin >= 0.0:
            X_up = rzc.solve_ebers_moll_step(X_up, vin, dt, c_up, R_up_U, R_low_U, r_p_up, R_s_U_act, pos_up)
            evd = np.exp(np.clip(X_up[3] / rzc.CONSTANTS['Vt'], -100.0, 80.0))
            vout = vin - R_in * rzc.CONSTANTS['IsD'] * (evd - 1.0)
            V_out_proc[n] = vout
            X_dn = rzc.solve_ebers_moll_step(X_dn, -vout, dt, c_dn, R_up_D, R_low_D, r_p_dn, R_s_D_inact, pos_dn)
        else:
            X_dn = rzc.solve_ebers_moll_step(X_dn, -vin, dt, c_dn, R_up_D, R_low_D, r_p_dn, R_s_D_act, pos_dn)
            evd = np.exp(np.clip(X_dn[3] / rzc.CONSTANTS['Vt'], -100.0, 80.0))
            vout = vin + R_in * rzc.CONSTANTS['IsD'] * (evd - 1.0)
            V_out_proc[n] = vout
            X_up = rzc.solve_ebers_moll_step(X_up, vout, dt, c_up, R_up_U, R_low_U, r_p_up, R_s_U_inact, pos_up)

    if ovs > 1:
        sig_dn = V_out_proc
        for _ in range(int(np.log2(ovs))):
            sig_dn = rzc.downsample_hb41(sig_dn)
        return sig_dn[rt_delay : rt_delay + len(Vin)]
    return V_out_proc

def _worker(i):
    Fs = 48000.0
    seed = 10000 * 2 + 5000 + i  # mêmes seeds que Table 1 (steady-state C != 0)
    rng = np.random.default_rng(seed)

    alpha_up = rng.uniform(0.0, 1.0)
    r_k_up   = rng.uniform(0.0, 10e3)
    r_p_up   = rng.uniform(1.0, 5e3)
    alpha_dn = rng.uniform(0.0, 1.0)
    r_k_dn   = rng.uniform(0.0, 10e3)
    r_p_dn   = rng.uniform(1.0, 5e3)
    pos_up   = rng.choice(['up', 'down'])
    pos_dn   = rng.choice(['up', 'down'])

    if rng.random() > 0.5:
        c_up, c_dn = rng.uniform(1e-9, 220e-9), 0.0
        active_pos, a_act, rp_act = pos_up, alpha_up, r_p_up
    else:
        c_up, c_dn = 0.0, rng.uniform(1e-9, 220e-9)
        active_pos, a_act, rp_act = pos_dn, alpha_dn, r_p_dn

    v_in_peak = rng.uniform(1.0, 7.0)
    freq = 10 ** rng.uniform(np.log10(40.0), np.log10(2500.0))

    period = 1.0 / freq
    t_settle = max(10 * period, 0.150)
    sim_time = t_settle + 3 * period
    t = np.arange(max(int(sim_time * Fs), 32)) / Fs
    Vin = v_in_peak * np.sin(2.0 * np.pi * freq * t)
    mask = t >= t_settle

    y_4d = rzc.simulate_ode_transient(
        Vin, Fs, alpha_up, r_k_up, r_p_up, c_up, pos_up,
        alpha_dn, r_k_dn, r_p_dn, c_dn, pos_dn,
        ovs=2, exact_cross_discharge=False, filter_type='hb41'
    )[mask]

    y_8d = run_8d_exact_node_voltage(
        Vin, Fs, alpha_up, r_k_up, r_p_up, c_up, pos_up,
        alpha_dn, r_k_dn, r_p_dn, c_dn, pos_dn, ovs=2
    )[mask]

    err = nrmse_pct(y_8d, y_4d)
    return (i, active_pos, err, freq, v_in_peak, a_act, rp_act, max(c_up, c_dn) * 1e9, len(Vin))

if __name__ == "__main__":
    N_RUNS = 200
    t0 = time.time()
    print(f"Lancement benchmark 4D vs 8D ({N_RUNS} runs, 8 workers)...", flush=True)

    err_m1, err_m2 = [], []
    worst_m2 = (0.0, None)

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for done, res in enumerate(ex.map(_worker, range(N_RUNS)), 1):
            i, mode, err, freq, vpk, a_act, rp_act, c_nf, n_samp = res
            if mode == 'up':
                err_m1.append(err)
            else:
                err_m2.append(err)
                if err > worst_m2[0]:
                    worst_m2 = (err, (i, freq, vpk, a_act, rp_act, c_nf))

            if done % 10 == 0 or err > 0.5:
                print(f"[{done:3d}/{N_RUNS}] run={i:3d} | mode={mode:4s} | f={freq:6.1f}Hz | "
                      f"a={a_act:.2f} | C={c_nf:5.1f}nF | NRMSE={err:.4f}% ({time.time()-t0:.1f}s)",
                      flush=True)

    print("\n" + "=" * 72)
    print(f"Terminé en {time.time() - t0:.1f} s")
    print(f"Mode 1 (N={len(err_m1)}): mean={np.mean(err_m1):.4f}%, max={np.max(err_m1):.4f}%")
    print(f"Mode 2 (N={len(err_m2)}): mean={np.mean(err_m2):.4f}%, median={np.median(err_m2):.4f}%, "
          f"P95={np.percentile(err_m2, 95):.4f}%, max={np.max(err_m2):.4f}%")
    print(f"Pire cas Mode 2 (run, f_Hz, Vin, alpha, Rp_Ohm, C_nF): {worst_m2[1]}")

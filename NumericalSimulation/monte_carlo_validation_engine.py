#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
RUBBER ZENER DIODE - PARAMETRIC MONTE CARLO ENGINE (LOG-FREQ & DUAL REGIME)
===============================================================================
Authors: Dominique Guichaoua & Matthieu Loumaigne
Date: 2026

Parametric multiprocessing validation engine comparing the discrete ODE twin
against golden-reference PySpice simulations.

Supported Evaluation Regimes:
  - 'attack': Evaluates initial attack transient over the first N cycles 
    starting from t = 0 (identical to CircuitSimulation GUI).
  - 'steady_state': Enforces dynamic settling of at least max(N cycles, 150 ms)
    to ensure full absorption of envelope sag before evaluating steady state.

Capacitive Regimes:
  - 'zero': C = 0 (Memoryless)
  - 'single' / 'reactive': C != 0 (Reactive Dynamic on active half-wave)

Frequency sampling follows a strictly log-uniform distribution over [40, 2500] Hz.
===============================================================================
"""

import sys
import time
import numpy as np
import concurrent.futures
import warnings
warnings.filterwarnings("ignore")

# Import unified simulation core
from rubber_zener_core import (
    simulate_spice_transient,
    simulate_ode_transient,
    CONSTANTS
)

def compute_nrmse(y_ref, y_test):
    """
    Computes the Normalized Root Mean Square Error (NRMSE in %) 
    between reference and estimated waveforms.
    """
    rmse = np.sqrt(np.mean((y_ref - y_test)**2))
    std_ref = np.std(y_ref)
    if std_ref < 1e-6:
        return 0.0
    return (rmse / std_ref) * 100.0

def _simulate_worker(args):
    """
    Unit simulation task executed across parallel worker processes.
    Generates random physical parameters and evaluates NRMSE.
    """
    test_id, cfg = args

    # 1. Randomization of potentiometer bridge resistors
    alpha_up = np.random.uniform(0.0, 1.0)
    R_k_up   = np.random.uniform(0.0, 10.0)      # Knee resistor (kOhm)
    R_p_up   = np.random.uniform(1.0, 5000.0)    # Saturation plateau resistor (Ohm)
    
    alpha_dn = np.random.uniform(0.0, 1.0)
    R_k_dn   = np.random.uniform(0.0, 10.0)      # Knee resistor (kOhm)
    R_p_dn   = np.random.uniform(1.0, 5000.0)    # Saturation plateau resistor (Ohm)
    
    pos_up   = np.random.choice(['up', 'down'])
    pos_dn   = np.random.choice(['up', 'down'])
    
    # 2. Capacitive coupling configuration (Memoryless vs Reactive Dynamic)
    c_mode = cfg.get('c_mode', 'single')
    if c_mode in ['zero', 'memoryless']:
        C_up, C_dn = 0.0, 0.0
    elif c_mode in ['single', 'reactive']:
        # Assign reactive capacitance to either UP or DOWN branch
        if np.random.rand() > 0.5:
            C_up = np.random.uniform(1.0, 220.0)
            C_dn = 0.0
        else:
            C_up = 0.0
            C_dn = np.random.uniform(1.0, 220.0)
    else:  # Fallback si 'dual' est explicitement forcé
        C_up = np.random.uniform(1.0, 220.0)
        C_dn = np.random.uniform(1.0, 220.0)
        
    v_in_peak = np.random.uniform(cfg.get('v_in_min', 1.0), cfg.get('v_in_max', 7.0))
    
    # Log-uniform frequency sampling across guitar/bass audio register [40, 2500] Hz
    freq_min = cfg.get('freq_min', 40.0)
    freq_max = cfg.get('freq_max', 2500.0)
    freq     = 10 ** np.random.uniform(np.log10(freq_min), np.log10(freq_max))
    
    # Unit conversions conforming to rubber_zener_core API
    r_k_up_ohm = R_k_up * 1e3
    r_k_dn_ohm = R_k_dn * 1e3
    c_up_farad = C_up * 1e-9
    c_dn_farad = C_dn * 1e-9
    
    fs_internal = cfg.get('fs_internal', 48000)
    regime      = cfg.get('regime', 'steady_state')
    n_eval      = cfg.get('n_periods_eval', 3)
    period_s    = 1.0 / freq
    
    # 3. Temporal scheduling based on evaluated regime
    if regime == 'attack':
        # Regime 1: Attack Transient from rest (t = 0)
        t_settle_s      = 0.0
        sim_time        = n_eval * period_s
        num_periods_sim = n_eval + 0.2  # Safety margin for SPICE interpolation
    else:
        # Regime 2: Deep Steady State with guaranteed sag absorption
        n_settle        = cfg.get('n_periods_settle', 10)
        t_min_settle_s  = cfg.get('t_min_settle_ms', 150.0) / 1000.0
        t_settle_s      = max(n_settle * period_s, t_min_settle_s)
        sim_time        = t_settle_s + (n_eval * period_s)
        num_periods_sim = (sim_time / period_s) + 0.5
    
    try:
        # A. Reference PySpice transient simulation
        t_sp, _, v_sp = simulate_spice_transient(
            v_in_peak=v_in_peak, freq_hz=freq, num_periods=num_periods_sim,
            alpha_up=alpha_up, r_k_up=r_k_up_ohm, r_p_up=R_p_up, c_up=c_up_farad, pos_up=pos_up,
            alpha_dn=alpha_dn, r_k_dn=r_k_dn_ohm, r_p_dn=R_p_dn, c_dn=c_dn_farad, pos_dn=pos_dn
        )

        # B. Numerical ODE twin simulation
        n_samples = max(int(sim_time * fs_internal), 10)
        t_ode = np.linspace(0.0, sim_time, n_samples, endpoint=False)
        Vin_ode = v_in_peak * np.sin(2.0 * np.pi * freq * t_ode)
        
        v_ode = simulate_ode_transient(
            Vin_ode, fs_internal,
            alpha_up=alpha_up, r_k_up=r_k_up_ohm, r_p_up=R_p_up, c_up=c_up_farad, pos_up=pos_up,
            alpha_dn=alpha_dn, r_k_dn=r_k_dn_ohm, r_p_dn=R_p_dn, c_dn=c_dn_farad, pos_dn=pos_dn,
            ovs=cfg.get('ovs', 1),
            use_adaa=cfg.get('use_adaa', False),
            exact_cross_discharge=cfg.get('exact_cross_discharge', False),
            line_search=cfg.get('line_search', False)
        )
        
        # C. Interpolate onto discrete solver grid and isolate evaluation window
        v_sp_interp = np.interp(t_ode, t_sp, v_sp)
        if regime == 'attack':
            eval_mask = np.ones(len(t_ode), dtype=bool)
        else:
            eval_mask = (t_ode >= t_settle_s)
        
        err = compute_nrmse(v_sp_interp[eval_mask], v_ode[eval_mask])
        
        line_str = (f"{alpha_up:.4f}\t{R_k_up:.4f}\t{R_p_up:.1f}\t{C_up:.1f}\t{pos_up}\t"
                    f"{alpha_dn:.4f}\t{R_k_dn:.4f}\t{R_p_dn:.1f}\t{C_dn:.1f}\t{pos_dn}\t"
                    f"{v_in_peak:.2f}\t{freq:.1f}\t{err:.6f}\n")
        return (test_id, err, line_str, freq, v_in_peak, None)
        
    except Exception as e:
        return (test_id, None, None, freq, v_in_peak, str(e))

def run_monte_carlo(cfg, output_file="monte_carlo_results.txt", num_workers=4, verbose=True):
    """
    Executes a complete Monte Carlo validation run for a specific configuration.
    """
    n_tests      = cfg.get('n_tests', 1000)
    regime       = cfg.get('regime', 'steady_state')
    n_settle     = cfg.get('n_periods_settle', 10)
    n_eval       = cfg.get('n_periods_eval', 3)
    t_min_settle = cfg.get('t_min_settle_ms', 150.0)
    
    if verbose:
        reg_title = "ATTACK TRANSIENT (3 Cycles from t=0)" if regime == 'attack' else f"STEADY-STATE (Settling: max({n_settle} cycles, {t_min_settle:.1f} ms))"
        print("=" * 80)
        print(f" MONTE CARLO SWEEP: {cfg.get('name', 'Custom')}")
        print(f"  - Regime:             {reg_title}")
        print(f"  - Capacitive Regime:  {cfg.get('c_mode', 'single')}")
        print(f"  - Solver Engine:      OVS {cfg.get('ovs', 1)}x | ADAA: {cfg.get('use_adaa', False)}")
        print(f"  - Freq Range (Log):   [{cfg.get('freq_min', 40.0):.0f} Hz - {cfg.get('freq_max', 2500.0):.0f} Hz]")
        print(f"  - Sample Population:  {n_tests} runs | CPU Workers: {num_workers}")
        print("=" * 80)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("AlphaU\tRkU(kOhm)\tRpU(Ohm)\tCu(nF)\tPosU\tAlphaD\tRkD(kOhm)\tRpD(Ohm)\tCd(nF)\tPosD\tVinPeak(V)\tFreq(Hz)\tNRMSE(%)\n")

    nrmse_list = []
    completed = 0
    t0 = time.time()
    
    tasks = [(i, cfg) for i in range(n_tests)]
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_simulate_worker, task): task[0] for task in tasks}
        
        for future in concurrent.futures.as_completed(futures):
            test_id, err, line_str, freq, v_in_peak, exception = future.result()
            completed += 1
            
            if exception is not None:
                if verbose:
                    sys.stdout.write(f"\r[!] Simulation failed at iter {test_id}: {exception[:30]}...".ljust(80))
                    sys.stdout.flush()
                continue
                
            nrmse_list.append(err)
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(line_str)
                
            if verbose:
                sys.stdout.write(f"\r[{completed}/{n_tests}] Freq: {freq:4.0f}Hz | Vin: {v_in_peak:4.1f}V | NRMSE: {err:6.3f}%   ")
                sys.stdout.flush()

    duration = time.time() - t0
    
    if len(nrmse_list) == 0:
        return {'success': False, 'mean': np.nan, 'ste': np.nan, 'max': np.nan, 'duration_s': duration}
        
    stats = {
        'success': True,
        'name': cfg.get('name', 'Custom'),
        'regime': regime,
        'c_mode': cfg.get('c_mode', 'single'),
        'ovs': cfg.get('ovs', 1),
        'adaa': cfg.get('use_adaa', False),
        'n_tests': len(nrmse_list),
        'n_periods_eval': n_eval,
        'mean': float(np.mean(nrmse_list)),
        'ste': float(np.std(nrmse_list) / np.sqrt(len(nrmse_list))),
        'max': float(np.max(nrmse_list)),
        'duration_s': duration,
        'output_file': output_file
    }
    
    if verbose:
        print("\n\n" + "-" * 70)
        print(f" RESULTS: Mean NRMSE = {stats['mean']:.4f}% ± {stats['ste']:.4f}% | Max = {stats['max']:.4f}%")
        print(f" Execution Time: {duration:.1f} s | Saved to: {output_file}")
        print("-" * 70 + "\n")
        
    return stats

if __name__ == "__main__":
    test_cfg = {
        'name': 'SelfTest_Attack_Reactive_OVS2x',
        'regime': 'attack',
        'n_tests': 20,
        'c_mode': 'single',
        'ovs': 2,
        'use_adaa': False,
        'n_periods_eval': 3,
        'freq_min': 40.0,
        'freq_max': 2500.0,
        'fs_internal': 48000
    }
    run_monte_carlo(test_cfg, output_file="selftest_mc_results.txt", num_workers=4)
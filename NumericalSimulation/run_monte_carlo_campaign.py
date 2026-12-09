#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
RUBBER ZENER DIODE - MONTE CARLO CAMPAIGN RUNNER (DUAL REGIME & LOG-FREQ)
===============================================================================
Authors: Dominique Guichaoua & Matthieu Loumaigne
Date: 2026

Executes comprehensive Monte Carlo sweeps comparing PySpice vs. ODE twin across:
  - 2 Evaluation Regimes: Attack Transient (3 initial cycles) vs. Deep Steady-State
  - 2 Capacitive Modes: C = 0 (Memoryless) and C != 0 (Reactive Dynamic)
  - 6 DSP Topologies: Standard OVS (1x, 2x, 4x, 8x) and ADAA (1x, 2x)
  = Total of 24 experimental conditions.

Generates consolidated Markdown comparison tables formatted for JAES publication.
===============================================================================
"""

import os
import time
from monte_carlo_validation_engine import run_monte_carlo

# =============================================================================
# GLOBAL CAMPAIGN HYPERPARAMETERS
# =============================================================================
N_TESTS_PER_RUN = 1000       # Points per batch (e.g. 400 for standard, 1000 for overnight)
NUM_WORKERS = max(1, 4)     # Parallel CPU worker threads
FS_INTERNAL = 48000         # Base sampling rate (48 kHz nominal)

# Frequency distribution: Log-uniform across electric guitar/bass fundamental register
FREQ_MIN = 40.0             # Low E/B string fundamental with margin (Hz)
FREQ_MAX = 4000.0           # High fret fundamentals & harmonics (Hz)

# Settle schedule for Steady-State regime
N_PERIODS_SETTLE = 10       
T_MIN_SETTLE_MS  = 150.0    # Guaranteed envelope sag absorption (5 * tau_env)
N_PERIODS_EVAL   = 3        # Number of cycles evaluated for NRMSE

# Which regimes to execute in this campaign: choose from ['attack', 'steady_state']
ACTIVE_REGIMES = ['attack', 'steady_state']

OUTPUT_DIR = "monte_carlo_campaign_data"
SUMMARY_MD_FILE = "monte_carlo_campaign_summary.md"

# =============================================================================
# PARAMETRIC TEST MATRIX (12 Topologies per regime = 24 total runs)
# =============================================================================
DSP_CONFIGS = [
    {"label": "Standard 1x",      "ovs": 1, "use_adaa": False},
    {"label": "ADAA 1x",          "ovs": 1, "use_adaa": True},
    {"label": "Standard 2x",      "ovs": 2, "use_adaa": False},
    {"label": "ADAA + OVS 2x",    "ovs": 2, "use_adaa": True},
    {"label": "Standard 4x",      "ovs": 4, "use_adaa": False},
    {"label": "Standard 8x",      "ovs": 8, "use_adaa": False},
]

CAP_MODES = [
    {"mode": "zero",   "title": "C = 0 (Memoryless)"},
    {"mode": "single", "title": "C != 0 (Reactive Dynamic)"},
]

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results = []
    
    total_runs = len(ACTIVE_REGIMES) * len(CAP_MODES) * len(DSP_CONFIGS)
    print("=" * 80)
    print(f"STARTING COMPREHENSIVE MONTE CARLO CAMPAIGN: {total_runs} RUNS")
    print(f"  - Active Regimes:       {ACTIVE_REGIMES}")
    print(f"  - Points per condition: {N_TESTS_PER_RUN}")
    print(f"  - Freq Range (Log):     [{FREQ_MIN:.0f} Hz - {FREQ_MAX:.0f} Hz]")
    print(f"  - Steady Settling:      max({N_PERIODS_SETTLE} cycles, {T_MIN_SETTLE_MS:.1f} ms)")
    print(f"  - Base Sample Rate:     {FS_INTERNAL} Hz")
    print(f"  - Parallel Workers:     {NUM_WORKERS}")
    print("=" * 80)
    
    run_idx = 1
    t_start_total = time.time()
    
    for regime in ACTIVE_REGIMES:
        regime_title = "Attack Transient (Initial 3 Cycles)" if regime == 'attack' else "Steady-State (150 ms Settled)"
        print(f"\n==================== REGIME: {regime_title.upper()} ====================")
        
        for c_entry in CAP_MODES:
            c_mode = c_entry["mode"]
            c_title = c_entry["title"]
            
            for dsp in DSP_CONFIGS:
                adaa_str = "adaa" if dsp["use_adaa"] else "noadaa"
                run_name = f"{regime}_ovs{dsp['ovs']}x_{adaa_str}_c_{c_mode}"
                txt_filename = os.path.join(OUTPUT_DIR, f"mc_results_{run_name}.txt")
                
                cfg = {
                    'name': f"{dsp['label']} [{c_title}]",
                    'regime': regime,
                    'n_tests': N_TESTS_PER_RUN,
                    'c_mode': c_mode,
                    'ovs': dsp['ovs'],
                    'use_adaa': dsp['use_adaa'],
                    'freq_min': FREQ_MIN,
                    'freq_max': FREQ_MAX,
                    'n_periods_settle': N_PERIODS_SETTLE,
                    't_min_settle_ms': T_MIN_SETTLE_MS,
                    'n_periods_eval': N_PERIODS_EVAL,
                    'line_search': False,
                    'exact_cross_discharge': False,
                    'fs_internal': FS_INTERNAL
                }
                
                print(f"\n>>> [{run_idx}/{total_runs}] Launching: [{regime.upper()}] {cfg['name']}")
                stats = run_monte_carlo(cfg, output_file=txt_filename, num_workers=NUM_WORKERS, verbose=True)
                stats['dsp_label'] = dsp['label']
                stats['c_title'] = c_title
                stats['regime'] = regime
                all_results.append(stats)
                
                run_idx += 1
                
    total_duration = time.time() - t_start_total
    
    # =========================================================================
    # MARKDOWN SUMMARY REPORT EXPORT (JAES COMPLIANT)
    # =========================================================================
    md = "# Monte Carlo Phase-Space Validation Summary Report\n\n"
    md += f"- **Date & Time:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    md += f"- **Sample Size per Run:** {N_TESTS_PER_RUN} random points\n"
    md += f"- **Excitation Frequency:** Log-uniform distribution over [{FREQ_MIN:.0f} Hz, {FREQ_MAX:.0f} Hz]\n"
    md += f"- **Base Sampling Rate ($F_s$):** {FS_INTERNAL} Hz\n"
    md += f"- **Total Execution Time:** {total_duration / 60.0:.2f} minutes\n\n"
    
    for regime in ACTIVE_REGIMES:
        reg_title = "Attack Transient Regime ($t \\in [0, 3T]$ from Rest)" if regime == 'attack' else "Steady-State Regime ($t_{\\mathrm{settle}} \\ge 150$ ms)"
        md += f"## Table: {reg_title}\n\n"
        md += "| Capacitive Regime | DSP Configuration | OVS Factor | ADAA Mode | Mean NRMSE (%) | Std Error (STE) | Max NRMSE (%) | Wall Time (s) |\n"
        md += "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        
        regime_results = [r for r in all_results if r.get('regime') == regime]
        for r in regime_results:
            adaa_txt = "1st Order" if r['adaa'] else "None"
            md += (f"| **{r['c_title']}** | {r['dsp_label']} | {r['ovs']}x | {adaa_txt} | "
                   f"**{r['mean']:.4f}%** | ±{r['ste']:.4f}% | {r['max']:.4f}% | {r['duration_s']:.1f}s |\n")
        md += "\n---\n\n"

    with open(SUMMARY_MD_FILE, "w", encoding="utf-8") as f:
        f.write(md)

    print("\n" + "=" * 80)
    print(f" CAMPAIGN COMPLETED SUCCESSFULLY IN {total_duration/60.0:.1f} MINUTES")
    print(f"  -> Consolidated summary report: {SUMMARY_MD_FILE}")
    print(f"  -> Raw dataset files stored in: {OUTPUT_DIR}/")
    print("=" * 80)

if __name__ == "__main__":
    main()
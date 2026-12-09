#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repository integrity & regression test suite for NumericalSimulation/.
Checks:
  1. Python AST syntax across all .py scripts
  2. C++ compilation check for all .cpp benchmarks
  3. Static audit for leftover (1 - alpha) conventions, ADAA flags, and hardcoded alphas
  4. Core physics, filter group-delay, 4D/8D solver, and SPICE regression tests
"""

import os
os.environ["MPLBACKEND"] = "Agg"

import ast
import re
import sys
import glob
import shutil
import tempfile
import subprocess
import numpy as np

PASS = "\033[92m[PASS]\033[0m"
WARN = "\033[93m[WARN]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"

errors = []
warnings = []

print("=" * 80)
print("1. PYTHON SYNTAX CHECK (ALL .py FILES)")
print("=" * 80)
py_files = sorted(glob.glob("*.py"))
for f in py_files:
    try:
        with open(f, "r", encoding="utf-8") as fh:
            ast.parse(fh.read(), filename=f)
        print(f"  {PASS} {f}")
    except SyntaxError as e:
        msg = f"{f}: SyntaxError line {e.lineno}: {e.msg}"
        errors.append(msg)
        print(f"  {FAIL} {msg}")

print("\n" + "=" * 80)
print("2. C++ COMPILATION CHECK (ALL .cpp FILES)")
print("=" * 80)
cpp_files = sorted(glob.glob("*.cpp"))
gpp = shutil.which("g++")
if gpp is None:
    warnings.append("g++ not found in PATH; skipping C++ compilation check.")
    print(f"  {WARN} g++ not found")
else:
    with tempfile.TemporaryDirectory() as tmpdir:
        for f in cpp_files:
            out_bin = os.path.join(tmpdir, os.path.splitext(f)[0])
            res = subprocess.run(
                [gpp, "-O3", "-std=c++17", f, "-o", out_bin],
                capture_output=True, text=True
            )
            if res.returncode == 0:
                print(f"  {PASS} {f} compiled cleanly")
            else:
                msg = f"{f} failed to compile:\n{res.stderr.strip()}"
                errors.append(msg)
                print(f"  {FAIL} {msg}")

print("\n" + "=" * 80)
print("3. STATIC AUDIT: ALPHA CONVENTIONS, HARDCODED ALPHAS & LEFTOVER ADAA")
print("=" * 80)
inv_alpha_pat = re.compile(r"\bR_?up\b.*\(\s*1(?:\.0)?\s*-\s*[a-zA-Z0-9_.]*alpha[a-zA-Z0-9_]*\s*\)\s*\*\s*(?:R_pot|50)")
adaa_pat = re.compile(r"use_adaa\s*=\s*True")
hard_alpha_pat = re.compile(r"\balpha(?:_up|_dn)?\s*=\s*([0-9]*\.[0-9]+)")

for f in py_files + cpp_files:
    if f == os.path.basename(__file__):
        continue
    with open(f, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    file_notes = []
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith(("#", "//")):
            continue
        if inv_alpha_pat.search(line):
            msg = f"{f}:{idx}: Inverted R_up convention found -> {stripped}"
            errors.append(msg)
            file_notes.append(f"    {FAIL} L{idx}: {stripped}")
        if adaa_pat.search(line):
            msg = f"{f}:{idx}: Active use_adaa=True call -> {stripped}"
            warnings.append(msg)
            file_notes.append(f"    {WARN} L{idx} (ADAA enabled): {stripped}")
        for m in hard_alpha_pat.finditer(line):
            val = float(m.group(1))
            if val not in (0.0, 0.5, 1.0):
                file_notes.append(f"    [INFO] L{idx} hardcoded alpha={val}: {stripped}")

    if file_notes:
        print(f"  * {f}:")
        for note in file_notes:
            print(note)
    else:
        print(f"  {PASS} {f}: clean")

print("\n" + "=" * 80)
print("4. CORE ENGINE PHYSICS & NUMERICAL REGRESSION TESTS")
print("=" * 80)
try:
    import rubber_zener_core as core

    # 4a. Potentiometer convention Eq. (2)
    r_up0, r_low0 = core.get_pot_resistances(0.0)
    r_up1, r_low1 = core.get_pot_resistances(1.0)
    assert np.isclose(r_up0, 1e3) and np.isclose(r_low0, 54.7e3), f"Unexpected alpha=0: {(r_up0, r_low0)}"
    assert np.isclose(r_up1, 51e3) and np.isclose(r_low1, 4.7e3), f"Unexpected alpha=1: {(r_up1, r_low1)}"
    print(f"  {PASS} Eq. (2) convention: alpha=0 -> (1.0, 54.7) kOhm | alpha=1 -> (51.0, 4.7) kOhm")

    # 4b. Analytical gamma(omega) Modes 1 & 2
    g1_dc = core.compute_gamma(0.75, C_F=100e-9, freq_hz=1e-3, mode='up')
    g1_hf = core.compute_gamma(0.75, C_F=100e-9, freq_hz=1e6, mode='up')
    g2_hf = core.compute_gamma(0.75, C_F=100e-9, freq_hz=1e5, mode='down')
    assert np.isclose(g1_dc, 1.0 + 38.5 / 17.2, rtol=1e-3), f"Mode 1 DC gamma mismatch: {g1_dc}"
    assert np.isclose(g1_hf, 1.0, atol=1e-2), f"Mode 1 HF gamma should approach 1: {g1_hf}"
    assert g2_hf > 100.0, f"Mode 2 HF gamma should grow with frequency: {g2_hf}"
    print(f"  {PASS} Analytical gamma(omega): Mode 1 DC={g1_dc:.2f} -> HF={g1_hf:.3f}; Mode 2 HF={g2_hf:.1f}")

    # 4c. 41-tap half-band round-trip group delay (20, 30, 35 samples)
    imp = np.zeros(128)
    imp[20] = 1.0
    for ovs, expected_delay in [(2, 20), (4, 30), (8, 35)]:
        sig = np.pad(imp, (0, expected_delay))
        for _ in range(int(np.log2(ovs))):
            sig = core.upsample_hb41(sig)
        for _ in range(int(np.log2(ovs))):
            sig = core.downsample_hb41(sig)
        measured_delay = int(np.argmax(sig)) - 20
        assert measured_delay == expected_delay, f"OVS {ovs}x delay={measured_delay}, expected={expected_delay}"
    print(f"  {PASS} Half-band 41-tap FIR round-trip group delays: 20 (2x), 30 (4x), 35 (8x) samples")

    # 4d. 4D vs 8D solver consistency & NaN check across Mode 1 & Mode 2
    Fs = 48000.0
    t = np.arange(int(0.05 * Fs)) / Fs
    vin = 6.0 * np.sin(2 * np.pi * 500.0 * t)
    for mode in ['up', 'down']:
        y4 = core.simulate_ode_transient(
            vin, Fs, alpha_up=0.75, alpha_dn=0.65, r_p_up=2e3, r_p_dn=2e3,
            c_up=47e-9, pos_up=mode, c_dn=47e-9, pos_dn=mode,
            ovs=2, exact_cross_discharge=False, filter_type='hb41'
        )
        y8 = core.simulate_ode_transient(
            vin, Fs, alpha_up=0.75, alpha_dn=0.65, r_p_up=2e3, r_p_dn=2e3,
            c_up=47e-9, pos_up=mode, c_dn=47e-9, pos_dn=mode,
            ovs=2, exact_cross_discharge=True, filter_type='hb41'
        )
        assert not np.any(np.isnan(y4)) and not np.any(np.isnan(y8)), f"NaN in mode {mode}"
        diff_pct = 100.0 * np.sqrt(np.mean((y4[480:] - y8[480:]) ** 2)) / np.std(y8[480:])
        assert diff_pct < 0.25, f"4D vs 8D discrepancy too large in mode {mode}: {diff_pct:.3f}%"
        print(f"  {PASS} 4D vs 8D solver (mode='{mode}', 500 Hz, 47 nF): NRMSE diff = {diff_pct:.4f}%")

    # 4e. Quick SPICE vs ODE sanity check (DC + 1 kHz transient)
    vin_dc = np.linspace(-8.0, 8.0, 321)
    _, vout_sp_dc, _ = core.simulate_spice_dc(v_max=8.0, step=0.05, alpha_up=0.75, r_k_up=1e3, r_p_up=5e3)
    vout_ode_dc, _ = core.simulate_ode_dc(vin_dc, alpha_up=0.75, r_k_up=1e3, r_p_up=5e3)
    dc_nrmse = 100.0 * np.sqrt(np.mean((vout_sp_dc - vout_ode_dc) ** 2)) / np.std(vout_sp_dc)
    assert dc_nrmse < 0.5, f"DC SPICE vs ODE NRMSE too high: {dc_nrmse:.3f}%"
    print(f"  {PASS} SPICE vs ODE DC check (alpha=0.75, Rk=1k, Rp=5k): NRMSE = {dc_nrmse:.3f}%")

    t_sp, _, v_sp = core.simulate_spice_transient(
        v_in_peak=5.0, freq_hz=1000.0, num_periods=30.0,
        alpha_up=0.75, r_k_up=500.0, r_p_up=2e3, c_up=47e-9, pos_up='up'
    )
    t_ode = np.arange(int(0.03 * Fs)) / Fs
    vin_tr = 5.0 * np.sin(2 * np.pi * 1000.0 * t_ode)
    v_ode = core.simulate_ode_transient(
        vin_tr, Fs, alpha_up=0.75, r_k_up=500.0, r_p_up=2e3, c_up=47e-9, pos_up='up',
        ovs=2, filter_type='hb41'
    )
    v_sp_grid = np.interp(t_ode, t_sp, v_sp)
    tr_nrmse = 100.0 * np.sqrt(np.mean((v_sp_grid[960:] - v_ode[960:]) ** 2)) / np.std(v_sp_grid[960:])
    assert tr_nrmse < 1.0, f"Transient SPICE vs ODE NRMSE too high: {tr_nrmse:.3f}%"
    print(f"  {PASS} SPICE vs ODE transient check (1 kHz, Mode 1, 2x OVS): NRMSE = {tr_nrmse:.3f}%")

except Exception as exc:
    errors.append(f"Core regression failure: {exc}")
    print(f"  {FAIL} {exc}")

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"  Errors  : {len(errors)}")
print(f"  Warnings: {len(warnings)}")
if errors:
    for e in errors:
        print(f"   - {e}")
    sys.exit(1)
print("  All checks passed.")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===============================================================================
RUBBER ZENER DIODE - INTERACTIVE PHASE SPACE EXPLORER & RESIDUAL AUTOPSY
===============================================================================
Authors: Dominique Guichaoua & Matthieu Loumaigne
Date: 2026

Features:
  1. Interactive GUI with an "Open File" button defaulting to /monte_carlo_campaign_data.
  2. Automatic feature importance extraction via DecisionTreeRegressor.
  3. Interactive Seaborn corner pairplot displaying critical phase space.
  4. Click-to-autopsy callback: clicking any point triggers a live SPICE vs. ODE
     time-domain comparison using period-based steady-state settling.
===============================================================================
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor

# Standard Tkinter file dialog
import tkinter as tk
from tkinter import filedialog

# Unified simulation engine
from rubber_zener_core import (
    simulate_spice_transient,
    simulate_ode_transient,
    CONSTANTS
)

# =============================================================================
# GLOBAL SIMULATION & ANALYSIS CONFIGURATION
# =============================================================================
DEFAULT_DIR = os.path.abspath("monte_carlo_campaign_data")
DEFAULT_FILE = "monte_carlo_results.txt"

ERROR_THRESHOLD = 2.0           # Red alert threshold (% NRMSE)
FS_INTERNAL = 48000 * 2         # Internal host sampling rate (96 kHz)
OVS_FACTOR = 2                  # Multirate oversampling factor
USE_ADAA = False                # Enable/disable 1st-order ADAA in live autopsy
EXACT_CROSS_DISCHARGE = False   # False: 4D decoupled (real-time) | True: 8D exact
LINE_SEARCH = True              # Backtracking Line Search for stiff convergence

# Period-based settling protocol (matching the Monte Carlo campaign)
N_PERIODS_SETTLE = 10           # Cycles discarded to allow DC bias sag to stabilize
N_PERIODS_EVAL   = 3            # Cycles evaluated for live steady-state NRMSE


class PhaseSpaceExplorer:
    """
    Main interactive dashboard class managing dataset loading,
    decision tree sensitivity analysis, pairplot visualization, and live autopsy.
    """
    def __init__(self, initial_file=None):
        self.current_file = None
        self.df = None
        self.top_features = []
        self.features = [
            'AlphaU', 'RkU(kOhm)', 'RpU(Ohm)', 'Cu(nF)', 'PosU_bin',
            'AlphaD', 'RkD(kOhm)', 'RpD(Ohm)', 'Cd(nF)', 'PosD_bin',
            'VinPeak(V)', 'Freq(Hz)'
        ]
        
        self.fig = None
        self.btn_ax = None
        self.btn_open = None  # Persistent reference to avoid garbage collection

        # Select initial file
        target_file = initial_file if initial_file and os.path.isfile(initial_file) else DEFAULT_FILE
        if not os.path.isfile(target_file) and os.path.isdir(DEFAULT_DIR):
            txt_files = [f for f in os.listdir(DEFAULT_DIR) if f.endswith(".txt")]
            if txt_files:
                target_file = os.path.join(DEFAULT_DIR, txt_files[0])

        if os.path.isfile(target_file):
            self.load_dataset(target_file)
            self.render_dashboard()
        else:
            print(f"[!] Warning: No default dataset found. Please open a file via dialog.")
            self.select_file_dialog()

    def load_dataset(self, file_path):
        """
        Loads dataset, maps topological positions, and trains a Decision Tree
        to extract the top 3 error-driving physical parameters.
        """
        print(f"\nLoading dataset: {file_path} ...")
        try:
            df_raw = pd.read_csv(file_path, sep='\t')
        except Exception as e:
            print(f"[!] Error reading file: {e}")
            return False

        # Map categorical switch positions to binary variables
        df_raw['PosU_bin'] = df_raw['PosU'].map({'up': 1, 'down': 0})
        df_raw['PosD_bin'] = df_raw['PosD'].map({'up': 1, 'down': 0})

        # Filter valid numerical entries
        clean_df = df_raw.dropna(subset=self.features + ['NRMSE(%)']).copy()
        if len(clean_df) < 10:
            print("[!] Error: Insufficient data points in file.")
            return False

        self.df = clean_df
        self.current_file = file_path

        # Sensitivity autopsy via Decision Tree
        X = self.df[self.features]
        y = self.df['NRMSE(%)']
        tree = DecisionTreeRegressor(max_depth=3, random_state=42)
        tree.fit(X, y)

        importances = pd.Series(tree.feature_importances_, index=self.features).sort_values(ascending=False)
        self.top_features = importances.head(3).index.tolist()

        print(f"Dataset successfully loaded ({len(self.df)} points).")
        print("Top 3 error drivers (Feature Importance):")
        for rank, (feat, val) in enumerate(importances.head(3).items(), 1):
            print(f"  {rank}. {feat:<15} ({val*100:.1f}%)")

        return True

    def select_file_dialog(self):
        """
        Opens a Tkinter file chooser dialog defaulting to /monte_carlo_campaign_data.
        """
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)

        initial_dir = DEFAULT_DIR if os.path.isdir(DEFAULT_DIR) else os.path.abspath(".")
        selected_path = filedialog.askopenfilename(
            initialdir=initial_dir,
            title="Select Monte Carlo Results File",
            filetypes=[("Text files", "*.txt"), ("CSV files", "*.csv"), ("All files", "*.*")]
        )
        root.destroy()

        if selected_path and os.path.isfile(selected_path):
            if self.load_dataset(selected_path):
                self.render_dashboard()

    def render_dashboard(self):
        """
        Builds the Seaborn pairplot and mounts the interactive 'Open File' button.
        """
        old_fig = self.fig

        sns.set_theme(style="whitegrid", context="paper")
        self.df['Status'] = np.where(
            self.df['NRMSE(%)'] > ERROR_THRESHOLD, 
            f'Fail (>{ERROR_THRESHOLD}%)', 
            f'Safe (<={ERROR_THRESHOLD}%)'
        )
        palette = {
            f'Safe (<={ERROR_THRESHOLD}%)': '#b0b0b0', 
            f'Fail (>{ERROR_THRESHOLD}%)': '#d62728'
        }

        print("Generating interactive phase-space pairplot...")
        pairgrid = sns.pairplot(
            self.df, vars=self.top_features, hue='Status', palette=palette,
            plot_kws={'alpha': 0.65, 's': 22, 'picker': True}, corner=True, height=2.8
        )
        self.fig = pairgrid.fig

        # Title instructions
        fname = os.path.basename(self.current_file)
        self.fig.suptitle(
            f"Phase Space Autopsy [{fname}] — Click on any point to trigger live comparison",
            y=1.02, fontsize=11, fontweight='bold', color='#1a1a1a'
        )

        # Place the 'Open File' button in the empty upper-right quadrant
        self.btn_ax = self.fig.add_axes([0.62, 0.85, 0.28, 0.055])
        self.btn_open = Button(self.btn_ax, "Open Results File...", color='#f5f5f5', hovercolor='#d0e4ff')
        self.btn_open.on_clicked(lambda event: self.select_file_dialog())

        # Display summary statistics in the vacant area
        mean_nrmse = self.df['NRMSE(%)'].mean()
        max_nrmse = self.df['NRMSE(%)'].max()
        fail_pct = (self.df['NRMSE(%)'] > ERROR_THRESHOLD).mean() * 100.0

        summary_box = (
            f"Active File: {fname}\n"
            f"Sample Population: {len(self.df):,} points\n"
            f"Mean NRMSE: {mean_nrmse:.4f}%\n"
            f"Max NRMSE:  {max_nrmse:.2f}%\n"
            f"Fail Rate (>{ERROR_THRESHOLD}%): {fail_pct:.1f}%\n\n"
            f"Key Sensitivity Factors:\n"
            f" 1. {self.top_features[0]}\n"
            f" 2. {self.top_features[1]}\n"
            f" 3. {self.top_features[2]}"
        )
        self.fig.text(
            0.62, 0.58, summary_box, fontsize=9.5, family='monospace',
            verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#ffffff', edgecolor='#cccccc', alpha=0.95)
        )

        # Connect click event handler
        self.fig.canvas.mpl_connect('button_press_event', self.on_plot_click)

        # Close previous figure if reloading a dataset
        if old_fig is not None:
            plt.close(old_fig)

        plt.show(block=False)

    def on_plot_click(self, event):
        """
        Matches clicked coordinates on any scatter subplot to the nearest dataset entry.
        """
        if event.inaxes is None or event.button != 1 or event.inaxes == self.btn_ax:
            return

        ax = event.inaxes
        x_col = ax.get_xlabel()
        y_col = ax.get_ylabel()

        if x_col not in self.df.columns or y_col not in self.df.columns or x_col == y_col:
            return

        # Normalize distance calculation to avoid dimensional scaling bias
        x_data = self.df[x_col]
        y_data = self.df[y_col]
        dx = (x_data - event.xdata) / (x_data.max() - x_data.min() + 1e-9)
        dy = (y_data - event.ydata) / (y_data.max() - y_data.min() + 1e-9)

        best_idx = (dx**2 + dy**2).idxmin()
        target_row = self.df.loc[best_idx]

        print(f"\n[+] Point locked! Index: {best_idx} | Stored NRMSE: {target_row['NRMSE(%)']:.3f}%")
        self.recalculate_and_plot(target_row)

    def recalculate_and_plot(self, row):
        """
        Runs SPICE and ODE simulations on-the-fly for the clicked operating point
        using strict cycle-based settling (N_PERIODS_SETTLE + N_PERIODS_EVAL).
        """
        alpha_up   = row['AlphaU']
        R_k_up_ohm = row['RkU(kOhm)'] * 1e3
        R_p_up     = row['RpU(Ohm)']
        C_up_F     = row['Cu(nF)'] * 1e-9
        pos_up     = row['PosU']

        alpha_dn   = row['AlphaD']
        R_k_dn_ohm = row['RkD(kOhm)'] * 1e3
        R_p_dn     = row['RpD(Ohm)']
        C_dn_F     = row['Cd(nF)'] * 1e-9
        pos_dn     = row['PosD']

        v_in_peak  = row['VinPeak(V)']
        freq       = row['Freq(Hz)']

        # Calculate cycle-based duration
        period_s   = 1.0 / freq
        n_total    = N_PERIODS_SETTLE + N_PERIODS_EVAL
        sim_time_s = n_total * period_s
        t_settle_s = N_PERIODS_SETTLE * period_s

        print(f" -> Simulating: Vin={v_in_peak:.2f}V, Freq={freq:.0f}Hz, "
              f"Cycles={n_total} ({N_PERIODS_SETTLE} settle + {N_PERIODS_EVAL} eval)...")

        # 1. Golden Reference SPICE transient
        t_sp, _, v_sp = simulate_spice_transient(
            v_in_peak=v_in_peak, freq_hz=freq, num_periods=n_total + 1.0,
            alpha_up=alpha_up, r_k_up=R_k_up_ohm, r_p_up=R_p_up, c_up=C_up_F, pos_up=pos_up,
            alpha_dn=alpha_dn, r_k_dn=R_k_dn_ohm, r_p_dn=R_p_dn, c_dn=C_dn_F, pos_dn=pos_dn
        )

        # 2. Discrete-time ODE Solver twin
        n_samples = int(sim_time_s * FS_INTERNAL)
        t_ode_s = np.linspace(0.0, sim_time_s, n_samples, endpoint=False)
        Vin_ode = v_in_peak * np.sin(2.0 * np.pi * freq * t_ode_s)

        v_ode = simulate_ode_transient(
            Vin_ode, FS_INTERNAL,
            alpha_up=alpha_up, r_k_up=R_k_up_ohm, r_p_up=R_p_up, c_up=C_up_F, pos_up=pos_up,
            alpha_dn=alpha_dn, r_k_dn=R_k_dn_ohm, r_p_dn=R_p_dn, c_dn=C_dn_F, pos_dn=pos_dn,
            ovs=OVS_FACTOR,
            use_adaa=USE_ADAA,
            exact_cross_discharge=EXACT_CROSS_DISCHARGE,
            line_search=LINE_SEARCH
        )

        # 3. Interpolation and steady-state NRMSE evaluation
        v_sp_interp = np.interp(t_ode_s, t_sp, v_sp)
        residual = v_sp_interp - v_ode

        eval_mask = (t_ode_s >= t_settle_s)
        rmse_live = np.sqrt(np.mean(residual[eval_mask]**2))
        std_sp = np.std(v_sp_interp[eval_mask])
        nrmse_live = (rmse_live / std_sp) * 100.0 if std_sp > 1e-6 else 0.0

        # 4. Display autopsy window
        fig_sim, (ax_sig, ax_res) = plt.subplots(
            2, 1, figsize=(10, 7.5), gridspec_kw={'height_ratios': [2.8, 1.2]}
        )
        fig_sim.canvas.manager.set_window_title(f"Autopsy: Vin={v_in_peak:.2f}V, {freq:.0f}Hz")

        t_ode_ms = t_ode_s * 1000.0
        t_sp_ms  = t_sp * 1000.0

        ax_sig.plot(t_sp_ms, v_sp, 'k-', lw=3, alpha=0.35, label='SPICE (Golden Ref)')
        lbl_ode = f"ODE Twin ({OVS_FACTOR}x OVS, {'8D Exact' if EXACT_CROSS_DISCHARGE else '4D Decoupled'})"
        ax_sig.plot(t_ode_ms, v_ode, 'r--', lw=1.6, label=lbl_ode)

        # Highlight evaluated steady-state window
        ax_sig.axvspan(
            t_settle_s * 1000.0, sim_time_s * 1000.0, 
            color='#2ca02c', alpha=0.12, label='Evaluation Window (Steady State)'
        )

        ax_sig.set_title(
            f"Stored NRMSE = {row['NRMSE(%)']:.3f}% | Live Steady-State NRMSE = {nrmse_live:.3f}%\n"
            f"Conditions: Freq = {freq:.1f} Hz | Vin = {v_in_peak:.2f} V | "
            f"Cu = {row['Cu(nF)']:.1f} nF ({row['PosU']}) | Cd = {row['Cd(nF)']:.1f} nF ({row['PosD']})",
            fontsize=10.5, fontweight='bold'
        )
        ax_sig.set_ylabel("Voltage (V)")
        ax_sig.set_xlim(0.0, sim_time_s * 1000.0)
        ax_sig.grid(True, ls=':', alpha=0.6)
        ax_sig.legend(loc='upper right', framealpha=0.9)

        # Lower panel: millivolt residuals
        ax_res.plot(t_ode_ms, residual * 1000.0, color='royalblue', lw=1.2, label=r'Residual $V_{\mathrm{SPICE}} - V_{\mathrm{ODE}}$')
        ax_res.axhline(0, color='black', lw=0.8, ls='--')
        ax_res.axvspan(t_settle_s * 1000.0, sim_time_s * 1000.0, color='#2ca02c', alpha=0.12)
        ax_res.set_xlabel("Time (ms)")
        ax_res.set_ylabel("Residual (mV)")
        ax_res.set_xlim(0.0, sim_time_s * 1000.0)
        ax_res.grid(True, ls=':', alpha=0.6)
        ax_res.legend(loc='lower right', framealpha=0.9)

        plt.tight_layout()
        plt.show(block=False)


if __name__ == "__main__":
    initial_path = sys.argv[1] if len(sys.argv) > 1 else None
    app = PhaseSpaceExplorer(initial_file=initial_path)
    plt.show()

#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

hist_df = pd.read_csv('nr_iter_hist_2x.csv')
times_df = pd.read_csv('block_times_2x.csv')

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10.5,
})

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

# (a) Histogramme des itérations Newton-Raphson
ax = axes[0]
valid = hist_df[hist_df['iters'] >= 1]
pct = 100.0 * valid['count'] / valid['count'].sum()

ax.bar(valid['iters'], pct, width=0.82, color='#2b5c8f', edgecolor='none', alpha=0.9)
ax.set_yscale('log')
ax.set_ylim(1e-5, 100)
ax.set_xlim(0, 51)
ax.axvline(7.82, color='#d95f02', ls='--', lw=1.8, label='Mean: $7.82$ iters')
ax.axvline(31, color='#1b9e77', ls='-.', lw=1.8, label='P99: $31$ iters')
ax.axvline(40, color='#e7298a', ls=':', lw=2.0, label='Max: $40$ ($N_{\\max}=50$)')
ax.set_xlabel('Newton--Raphson Iterations per Oversampled Step')
ax.set_ylabel('Fraction of Solves (%) [log scale]')
ax.set_title('(a) Convergence Distribution ($N = 2.56 \\times 10^6$ Steps)')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(loc='upper right', framealpha=0.92)

# (b) Distribution des temps d'exécution par bloc
ax = axes[1]
t = times_df['block_us'].values
bins = np.linspace(140, 560, 55)
ax.hist(t, bins=bins, color='#2b5c8f', edgecolor='white', linewidth=0.4, alpha=0.9)
ax.set_yscale('log')
ax.set_ylim(0.7, 5000)
ax.axvline(t.mean(), color='#d95f02', ls='--', lw=1.8, label=f'Mean: ${t.mean():.1f}\\,\\mu\\mathrm{{s}}$ ($6.92\\%$)')
ax.axvline(np.percentile(t, 99), color='#1b9e77', ls='-.', lw=1.8, label=f'P99: ${np.percentile(t, 99):.1f}\\,\\mu\\mathrm{{s}}$ ($9.89\\%$)')
ax.axvline(t.max(), color='#e7298a', ls=':', lw=2.0, label=f'Max: ${t.max():.1f}\\,\\mu\\mathrm{{s}}$ ($20.21\\%$)')
ax.set_xlabel('Block Execution Time ($\\mu\\mathrm{s}$ per $128$-Sample Block)')
ax.set_ylabel('Block Count (out of $10{,}000$) [log scale]')
ax.set_title('(b) Real-Time Block Latency ($2.67\\,\\mathrm{ms}$ Deadline)')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(loc='upper right', framealpha=0.92)

plt.tight_layout()
out_path = 'figure/SI/fig_si_nr_timing_histograms.png'
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=300)
print(f"Saved {out_path}")

"""
h5_viewer.py — Tkinter GUI to inspect HDF5 (.h5) measurements produced by
`core.py`, generate publication-ready Matplotlib figures (vector PDF/SVG/EPS
and high-DPI PNG/TIFF), and export raw ADC data to CSV.

Usage:
    python h5_viewer.py
    python h5_viewer.py path/to/measurement.h5
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Any

import h5py
import numpy as np

import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


@dataclass
class H5Measurement:
    """In-memory representation of a saved SP5 hard-clipping HDF5 dataset."""
    filepath: Path
    measurement_type: str
    timestamp: str
    simulated: bool
    adc_bits: int
    wiring: str
    t_s: np.ndarray
    ch0_v_rs_V: np.ndarray
    ch1_v_clipper_V: np.ndarray
    adc_raw_V: np.ndarray
    v_gen_V: np.ndarray
    i_mA: np.ndarray
    acq_params: dict[str, Any] = field(default_factory=dict)
    circuit_params: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            d1 = self.circuit_params.get("diode1_mode", "?")
            d2 = self.circuit_params.get("diode2_mode", "?")
            rp1 = self.circuit_params.get("r_p1_kohm", "?")
            cg1 = self.circuit_params.get("c_gamma1_nf", "?")
            freq = self.acq_params.get("freq", "?")
            self.label = f"{self.filepath.stem[:36]} (f={freq}Hz, {d1}/{d2}, Rp1={rp1}k, Cg1={cg1}nF)"

    def config_rs_kohm(self) -> float:
        r_ohm = float(self.circuit_params.get("r_s_ohm", self.acq_params.get("r_s", 10_000.0)))
        return r_ohm / 1e3


@dataclass
class PublicationStyle:
    """Formatting options for journal-ready Matplotlib figures."""
    plot_layout: str = "primary"      # "primary", "two_panel", "secondary"
    width_in: float = 3.5             # Single-column IEEE/JAES ~3.5 in, double-column ~7.0 in
    height_in: float = 2.6
    font_family: str = "serif"        # "serif" or "sans-serif"
    font_size: float = 9.0
    line_width: float = 1.2
    dpi: int = 300
    show_grid: bool = True
    show_title: bool = False          # Usually False for papers (caption in LaTeX)
    show_legend: bool = True
    time_unit: str = "ms"             # "ms" or "s"
    xlim_str: str = ""                # Optional "xmin, xmax"
    ylim_str: str = ""                # Optional "ymin, ymax"


def _decode_attr(val: Any) -> Any:
    """Converts HDF5 scalar/bytes attributes into native Python types."""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def load_hdf5_measurement(filepath: str | Path) -> H5Measurement:
    """Loads raw channels, derived arrays, and metadata from a `core.py` HDF5 file."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with h5py.File(path, "r") as h5f:
        m_type = str(_decode_attr(h5f.attrs.get("measurement_type", "unknown")))
        timestamp = str(_decode_attr(h5f.attrs.get("timestamp", "")))
        simulated = bool(_decode_attr(h5f.attrs.get("simulated", False)))
        adc_bits = int(_decode_attr(h5f.attrs.get("adc_resolution_bits", 12)))
        wiring = str(_decode_attr(h5f.attrs.get("wiring", "")))

        if "raw_channels" not in h5f:
            raise ValueError("Invalid HDF5 structure: missing '/raw_channels' group.")

        grp_raw = h5f["raw_channels"]
        t_s = np.asarray(grp_raw["t_s"][:], dtype=np.float64)
        ch0 = np.asarray(grp_raw["ch0_v_rs_V"][:], dtype=np.float64)
        ch1 = np.asarray(grp_raw["ch1_v_clipper_V"][:], dtype=np.float64)
        if "adc_raw_V" in grp_raw:
            adc_raw = np.asarray(grp_raw["adc_raw_V"][:], dtype=np.float64)
        else:
            adc_raw = np.vstack((ch0, ch1))

        acq_params: dict[str, Any] = {}
        circuit_params: dict[str, Any] = {}
        if "parameters" in h5f:
            if "acquisition" in h5f["parameters"]:
                acq_params = {
                    k: _decode_attr(v) for k, v in h5f["parameters"]["acquisition"].attrs.items()
                }
            if "circuit" in h5f["parameters"]:
                circuit_params = {
                    k: _decode_attr(v) for k, v in h5f["parameters"]["circuit"].attrs.items()
                }

        if "derived" in h5f and "v_gen_V" in h5f["derived"]:
            v_gen = np.asarray(h5f["derived"]["v_gen_V"][:], dtype=np.float64)
        else:
            v_gen = ch0 + ch1

        if "derived" in h5f and "i_mA" in h5f["derived"]:
            i_mA = np.asarray(h5f["derived"]["i_mA"][:], dtype=np.float64)
        else:
            r_s = float(circuit_params.get("r_s_ohm", acq_params.get("r_s", 10_000.0)))
            i_mA = (ch0 / r_s) * 1e3

    return H5Measurement(
        filepath=path,
        measurement_type=m_type,
        timestamp=timestamp,
        simulated=simulated,
        adc_bits=adc_bits,
        wiring=wiring,
        t_s=t_s,
        ch0_v_rs_V=ch0,
        ch1_v_clipper_V=ch1,
        adc_raw_V=adc_raw,
        v_gen_V=v_gen,
        i_mA=i_mA,
        acq_params=acq_params,
        circuit_params=circuit_params,
    )


def export_raw_csv(
    meas: H5Measurement,
    filepath: str | Path,
    include_derived: bool = True,
) -> Path:
    """
    Exports raw ADC channels (and optionally derived V_gen and I_mA) plus all
    HDF5 metadata attributes to a comma-separated CSV file.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        f.write(f"# Source HDF5: {meas.filepath.name}\n")
        f.write(f"# Measurement Type: {meas.measurement_type}\n")
        f.write(f"# Timestamp: {meas.timestamp} (simulated={meas.simulated})\n")
        f.write(f"# ADC Resolution: {meas.adc_bits} bits\n")
        if meas.wiring:
            f.write(f"# Wiring: {meas.wiring}\n")
        for k, v in meas.acq_params.items():
            f.write(f"# acquisition.{k}: {v}\n")
        for k, v in meas.circuit_params.items():
            f.write(f"# circuit.{k}: {v}\n")

        writer = csv.writer(f, delimiter=",")
        if include_derived:
            writer.writerow(["t_s", "ch0_v_rs_V", "ch1_v_clipper_V", "v_gen_V", "i_mA"])
            for row in zip(
                meas.t_s, meas.ch0_v_rs_V, meas.ch1_v_clipper_V, meas.v_gen_V, meas.i_mA
            ):
                writer.writerow([f"{val:.8g}" for val in row])
        else:
            writer.writerow(["t_s", "ch0_v_rs_V", "ch1_v_clipper_V"])
            for row in zip(meas.t_s, meas.ch0_v_rs_V, meas.ch1_v_clipper_V):
                writer.writerow([f"{val:.8g}" for val in row])

    return path


def _parse_limits(lim_str: str) -> tuple[float, float] | None:
    """Parses 'min, max' string into a float tuple, or returns None if empty."""
    txt = lim_str.strip()
    if not txt:
        return None
    parts = [p.strip() for p in txt.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Axis limits must be formatted as 'min, max' (got '{lim_str}').")
    lo, hi = float(parts[0]), float(parts[1])
    if lo >= hi:
        raise ValueError(f"Lower limit ({lo}) must be strictly less than upper limit ({hi}).")
    return lo, hi


def get_publication_rcparams(style: PublicationStyle) -> dict[str, Any]:
    """Returns clean journal-style Matplotlib rcParams."""
    font_list = (
        ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"]
        if style.font_family == "serif"
        else ["DejaVu Sans", "Arial", "Helvetica"]
    )
    return {
        "font.family": style.font_family,
        f"font.{style.font_family}": font_list,
        "mathtext.fontset": "stix" if style.font_family == "serif" else "dejavusans",
        "font.size": style.font_size,
        "axes.labelsize": style.font_size,
        "axes.titlesize": style.font_size + 0.5,
        "xtick.labelsize": style.font_size - 0.5,
        "ytick.labelsize": style.font_size - 0.5,
        "legend.fontsize": style.font_size - 1.0,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#cccccc",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }


def render_publication_figure(
    fig: Figure,
    datasets: list[H5Measurement],
    style: PublicationStyle,
) -> None:
    """
    Populates `fig` with a publication-formatted plot for one or more HDF5 datasets.
    """
    fig.clear()
    if not datasets:
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5, "Open an HDF5 (.h5) measurement file to display data",
            ha="center", va="center", color="#666666", transform=ax.transAxes
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    primary = datasets[0]
    is_iv = (primary.measurement_type == "iv_characteristic")
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

    xlim = _parse_limits(style.xlim_str)
    ylim = _parse_limits(style.ylim_str)

    def apply_grid_and_ticks(ax: matplotlib.axes.Axes) -> None:
        ax.tick_params(
            axis="both", which="both", direction="in", top=True, right=True,
            labelsize=style.font_size - 0.5
        )
        ax.minorticks_on()
        if style.show_grid:
            ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.45)
        else:
            ax.grid(False)

    if is_iv:
        if style.plot_layout == "two_panel":
            ax1 = fig.add_subplot(121)
            ax2 = fig.add_subplot(122)

            for idx, ds in enumerate(datasets):
                col = palette[idx % len(palette)]
                lbl = ds.label if len(datasets) > 1 else f"$R_S = {ds.config_rs_kohm():g}\\,\\mathrm{{k\\Omega}}$"
                ax1.plot(ds.ch1_v_clipper_V, ds.i_mA, color=col, lw=style.line_width, label=lbl)
                ax2.plot(ds.t_s, ds.v_gen_V, color="#666666", lw=style.line_width * 0.85,
                         linestyle="--", label="$V_{\\mathrm{gen}}(t)$" if idx == 0 else None)
                ax2.plot(ds.t_s, ds.ch1_v_clipper_V, color=col, lw=style.line_width,
                         label=f"$V_{{\\mathrm{{clipper}}}}(t)$ ({idx+1})" if len(datasets) > 1 else "$V_{\\mathrm{clipper}}(t)$")

            ax1.axhline(0, color="#888888", lw=0.6)
            ax1.axvline(0, color="#888888", lw=0.6)
            ax1.set_xlabel("Clipper voltage $V_{\\mathrm{clipper}}$ (V)", fontsize=style.font_size)
            ax1.set_ylabel("Current $I$ (mA)", fontsize=style.font_size)
            if xlim:
                ax1.set_xlim(xlim)
            if ylim:
                ax1.set_ylim(ylim)
            apply_grid_and_ticks(ax1)
            if style.show_legend:
                ax1.legend(loc="best", fontsize=style.font_size - 1.0)

            ax2.set_xlabel("Time $t$ (s)", fontsize=style.font_size)
            ax2.set_ylabel("Voltage (V)", fontsize=style.font_size)
            apply_grid_and_ticks(ax2)
            if style.show_legend:
                ax2.legend(loc="best", fontsize=style.font_size - 1.0)

            if style.show_title:
                fig.suptitle("Hard-Clipping Cell: I-V Characteristic & Waveforms", fontsize=style.font_size + 1)
            fig.tight_layout()

        elif style.plot_layout == "secondary":
            # Time-domain ramp waveforms
            ax = fig.add_subplot(111)
            for idx, ds in enumerate(datasets):
                col = palette[idx % len(palette)]
                if idx == 0:
                    ax.plot(ds.t_s, ds.v_gen_V, color="#555555", lw=style.line_width * 0.9,
                            linestyle="--", label="$V_{\\mathrm{gen}}(t)$")
                lbl = f"$V_{{\\mathrm{{clipper}}}}(t)$ — {ds.label}" if len(datasets) > 1 else "$V_{\\mathrm{clipper}}(t)$"
                ax.plot(ds.t_s, ds.ch1_v_clipper_V, color=col, lw=style.line_width, label=lbl)

            ax.set_xlabel("Time $t$ (s)", fontsize=style.font_size)
            ax.set_ylabel("Voltage (V)", fontsize=style.font_size)
            if xlim:
                ax.set_xlim(xlim)
            if ylim:
                ax.set_ylim(ylim)
            apply_grid_and_ticks(ax)
            if style.show_legend:
                ax.legend(loc="best", fontsize=style.font_size - 1.0)
            if style.show_title:
                ax.set_title("Low-Frequency Ramp Response", fontsize=style.font_size + 0.5)
            fig.tight_layout()

        else:
            # Primary: I(V) curve
            ax = fig.add_subplot(111)
            for idx, ds in enumerate(datasets):
                col = palette[idx % len(palette)]
                d1 = ds.circuit_params.get("diode1_mode", "")
                d2 = ds.circuit_params.get("diode2_mode", "")
                lbl = ds.label if len(datasets) > 1 else f"Measured ({d1}/{d2})"
                ax.plot(ds.ch1_v_clipper_V, ds.i_mA, color=col, lw=style.line_width, label=lbl)

            ax.axhline(0, color="#888888", lw=0.6)
            ax.axvline(0, color="#888888", lw=0.6)
            ax.set_xlabel("Clipper voltage $V_{\\mathrm{clipper}}$ (V)", fontsize=style.font_size)
            ax.set_ylabel("Current $I$ (mA)", fontsize=style.font_size)
            if xlim:
                ax.set_xlim(xlim)
            if ylim:
                ax.set_ylim(ylim)
            apply_grid_and_ticks(ax)
            if style.show_legend:
                ax.legend(loc="best", fontsize=style.font_size - 1.0)
            if style.show_title:
                ax.set_title("Hard-Clipping I-V Characteristic", fontsize=style.font_size + 0.5)
            fig.tight_layout()

    else:
        # AC Response
        t_scale = 1e3 if style.time_unit == "ms" else 1.0
        t_lbl = "Time $t$ (ms)" if style.time_unit == "ms" else "Time $t$ (s)"

        if style.plot_layout == "two_panel":
            ax1 = fig.add_subplot(121)
            ax2 = fig.add_subplot(122)

            for idx, ds in enumerate(datasets):
                col = palette[idx % len(palette)]
                if idx == 0:
                    ax1.plot(ds.t_s * t_scale, ds.v_gen_V, color="#555555",
                             lw=style.line_width * 0.9, linestyle="--", label="$V_{\\mathrm{gen}}(t)$")
                lbl_t = f"$V_{{\\mathrm{{clipper}}}}(t)$ ({idx+1})" if len(datasets) > 1 else "$V_{\\mathrm{clipper}}(t)$"
                ax1.plot(ds.t_s * t_scale, ds.ch1_v_clipper_V, color=col, lw=style.line_width, label=lbl_t)

                lbl_xy = ds.label if len(datasets) > 1 else "Dynamic trajectory"
                ax2.plot(ds.ch1_v_clipper_V, ds.i_mA, color=col, lw=style.line_width, label=lbl_xy)

            ax1.axhline(0, color="#888888", lw=0.6)
            ax1.set_xlabel(t_lbl, fontsize=style.font_size)
            ax1.set_ylabel("Voltage (V)", fontsize=style.font_size)
            if xlim:
                ax1.set_xlim(xlim)
            if ylim:
                ax1.set_ylim(ylim)
            apply_grid_and_ticks(ax1)
            if style.show_legend:
                ax1.legend(loc="best", fontsize=style.font_size - 1.0)

            ax2.axhline(0, color="#888888", lw=0.6)
            ax2.axvline(0, color="#888888", lw=0.6)
            ax2.set_xlabel("Clipper voltage $V_{\\mathrm{clipper}}$ (V)", fontsize=style.font_size)
            ax2.set_ylabel("Current $I$ (mA)", fontsize=style.font_size)
            apply_grid_and_ticks(ax2)
            if style.show_legend and len(datasets) > 1:
                ax2.legend(loc="best", fontsize=style.font_size - 1.0)

            if style.show_title:
                fig.suptitle("AC Response: Time Waveforms & Dynamic I-V Loop", fontsize=style.font_size + 1)
            fig.tight_layout()

        elif style.plot_layout == "secondary":
            # Dynamic I-V hysteresis loop in AC
            ax = fig.add_subplot(111)
            for idx, ds in enumerate(datasets):
                col = palette[idx % len(palette)]
                lbl = ds.label if len(datasets) > 1 else f"$f = {ds.acq_params.get('freq', '?')}\\,\\mathrm{{Hz}}$"
                ax.plot(ds.ch1_v_clipper_V, ds.i_mA, color=col, lw=style.line_width, label=lbl)

            ax.axhline(0, color="#888888", lw=0.6)
            ax.axvline(0, color="#888888", lw=0.6)
            ax.set_xlabel("Clipper voltage $V_{\\mathrm{clipper}}$ (V)", fontsize=style.font_size)
            ax.set_ylabel("Current $I$ (mA)", fontsize=style.font_size)
            if xlim:
                ax.set_xlim(xlim)
            if ylim:
                ax.set_ylim(ylim)
            apply_grid_and_ticks(ax)
            if style.show_legend:
                ax.legend(loc="best", fontsize=style.font_size - 1.0)
            if style.show_title:
                ax.set_title("Dynamic AC I-V Trajectory", fontsize=style.font_size + 0.5)
            fig.tight_layout()

        else:
            # Primary: Time-domain V_gen(t) & V_clipper(t)
            ax = fig.add_subplot(111)
            for idx, ds in enumerate(datasets):
                col = palette[idx % len(palette)]
                if idx == 0:
                    ax.plot(ds.t_s * t_scale, ds.v_gen_V, color="#555555",
                            lw=style.line_width * 0.9, linestyle="--", label="$V_{\\mathrm{gen}}(t)$")
                lbl = f"$V_{{\\mathrm{{clipper}}}}(t)$ — {ds.label}" if len(datasets) > 1 else "$V_{\\mathrm{clipper}}(t)$"
                ax.plot(ds.t_s * t_scale, ds.ch1_v_clipper_V, color=col, lw=style.line_width, label=lbl)

            ax.axhline(0, color="#888888", lw=0.6)
            ax.set_xlabel(t_lbl, fontsize=style.font_size)
            ax.set_ylabel("Voltage (V)", fontsize=style.font_size)
            if xlim:
                ax.set_xlim(xlim)
            if ylim:
                ax.set_ylim(ylim)
            apply_grid_and_ticks(ax)
            if style.show_legend:
                ax.legend(loc="best", fontsize=style.font_size - 1.0)
            if style.show_title:
                ax.set_title("Hard-Clipping Time-Domain Response", fontsize=style.font_size + 0.5)
            fig.tight_layout()


def save_publication_figure(
    datasets: list[H5Measurement],
    style: PublicationStyle,
    filepath: str | Path,
) -> Path:
    """
    Renders a standalone Matplotlib Figure at exact journal dimensions and saves
    it in vector (PDF, SVG, EPS) or high-DPI raster (PNG, TIFF) format.
    """
    if not datasets:
        raise ValueError("No dataset loaded to export.")

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    rc = get_publication_rcparams(style)

    with matplotlib.rc_context(rc):
        pub_fig = Figure(figsize=(style.width_in, style.height_in), dpi=style.dpi)
        render_publication_figure(pub_fig, datasets, style)
        pub_fig.savefig(path, dpi=style.dpi, bbox_inches="tight", pad_inches=0.04)

    return path


class H5PublicationViewer(tk.Tk):
    """Tkinter GUI for inspecting HDF5 files, styling publication plots, and CSV export."""

    def __init__(self, initial_file: str | Path | None = None) -> None:
        super().__init__()
        self.title("HDF5 Viewer & Publication Plotter — Sysam-SP5 Hard Clipping")
        self.geometry("1320x820")
        self.minsize(1060, 680)

        self.datasets: list[H5Measurement] = []
        self.status_var = tk.StringVar(value="Ready — Open an HDF5 (.h5) file to begin.")

        self._build_toolbar()
        self._build_main_panes()
        self._build_statusbar()

        if initial_file is not None:
            self.after(50, lambda: self.open_h5_file(initial_file, append=False))

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self, padding=(10, 6))
        bar.pack(fill=tk.X)

        ttk.Button(
            bar, text="📂 Open HDF5 (.h5)...", command=lambda: self._browse_open(append=False)
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            bar, text="➕ Overlay HDF5...", command=lambda: self._browse_open(append=True)
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            bar, text="✖ Clear Overlays", command=self._clear_overlays
        ).pack(side=tk.LEFT, padx=(0, 16))

        self.btn_export_csv = ttk.Button(
            bar,
            text="📄 Export Raw CSV...",
            command=self._on_export_csv,
            state=tk.DISABLED,
        )
        self.btn_export_csv.pack(side=tk.RIGHT, padx=(6, 0))

        self.btn_export_fig = ttk.Button(
            bar,
            text="🖼 Export Publication Figure...",
            command=self._on_export_figure,
            state=tk.DISABLED,
        )
        self.btn_export_fig.pack(side=tk.RIGHT)

    def _build_main_panes(self) -> None:
        pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        left = ttk.Frame(pane, padding=(4, 4, 8, 4))
        right = ttk.Frame(pane, padding=(4, 4, 4, 4))
        pane.add(left, weight=0)
        pane.add(right, weight=1)

        # --- Left Top: Publication Figure Controls ---
        grp_pub = ttk.LabelFrame(left, text="Publication Figure Settings", padding=8)
        grp_pub.pack(fill=tk.X, pady=(0, 8))

        self.layout_var = tk.StringVar(value="primary")
        self.width_var = tk.StringVar(value="3.5")
        self.height_var = tk.StringVar(value="2.6")
        self.font_family_var = tk.StringVar(value="serif")
        self.font_size_var = tk.StringVar(value="9.0")
        self.lw_var = tk.StringVar(value="1.2")
        self.dpi_var = tk.StringVar(value="300")
        self.time_unit_var = tk.StringVar(value="ms")
        self.grid_var = tk.BooleanVar(value=True)
        self.title_var = tk.BooleanVar(value=False)
        self.legend_var = tk.BooleanVar(value=True)
        self.xlim_var = tk.StringVar(value="")
        self.ylim_var = tk.StringVar(value="")
        self.custom_label_var = tk.StringVar(value="")

        ttk.Label(grp_pub, text="Plot view:").grid(row=0, column=0, sticky=tk.W, pady=2)
        cb_layout = ttk.Combobox(
            grp_pub,
            textvariable=self.layout_var,
            values=["primary", "two_panel", "secondary"],
            state="readonly",
            width=14,
        )
        cb_layout.grid(row=0, column=1, sticky=tk.E, pady=2)
        cb_layout.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())

        self._add_entry(grp_pub, 1, "Width (inches):", self.width_var)
        self._add_entry(grp_pub, 2, "Height (inches):", self.height_var)

        ttk.Label(grp_pub, text="Font family:").grid(row=3, column=0, sticky=tk.W, pady=2)
        cb_font = ttk.Combobox(
            grp_pub,
            textvariable=self.font_family_var,
            values=["serif", "sans-serif"],
            state="readonly",
            width=14,
        )
        cb_font.grid(row=3, column=1, sticky=tk.E, pady=2)
        cb_font.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())

        self._add_entry(grp_pub, 4, "Font size (pt):", self.font_size_var)
        self._add_entry(grp_pub, 5, "Line width (pt):", self.lw_var)
        self._add_entry(grp_pub, 6, "Raster DPI:", self.dpi_var)

        ttk.Label(grp_pub, text="AC time unit:").grid(row=7, column=0, sticky=tk.W, pady=2)
        cb_tu = ttk.Combobox(
            grp_pub,
            textvariable=self.time_unit_var,
            values=["ms", "s"],
            state="readonly",
            width=14,
        )
        cb_tu.grid(row=7, column=1, sticky=tk.E, pady=2)
        cb_tu.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())

        self._add_entry(grp_pub, 8, "X limits (min, max):", self.xlim_var)
        self._add_entry(grp_pub, 9, "Y limits (min, max):", self.ylim_var)
        self._add_entry(grp_pub, 10, "Primary legend label:", self.custom_label_var)

        chk_row = ttk.Frame(grp_pub)
        chk_row.grid(row=11, column=0, columnspan=2, sticky=tk.W, pady=(4, 2))
        ttk.Checkbutton(chk_row, text="Grid", variable=self.grid_var, command=self._refresh_plot).pack(side=tk.LEFT)
        ttk.Checkbutton(chk_row, text="Legend", variable=self.legend_var, command=self._refresh_plot).pack(side=tk.LEFT, padx=8)
        ttk.Checkbutton(chk_row, text="Title", variable=self.title_var, command=self._refresh_plot).pack(side=tk.LEFT)

        ttk.Button(
            grp_pub, text="↻ Update Preview", command=self._refresh_plot
        ).grid(row=12, column=0, columnspan=2, sticky=tk.EW, pady=(6, 0))

        # --- Left Bottom: HDF5 Metadata Inspector ---
        grp_meta = ttk.LabelFrame(left, text="HDF5 Metadata & Circuit Parameters", padding=6)
        grp_meta.pack(fill=tk.BOTH, expand=True)

        self.meta_tree = ttk.Treeview(
            grp_meta, columns=("value",), show="tree headings", height=12
        )
        self.meta_tree.heading("#0", text="Parameter")
        self.meta_tree.heading("value", text="Value")
        self.meta_tree.column("#0", width=165, anchor=tk.W)
        self.meta_tree.column("value", width=155, anchor=tk.W)

        scroll = ttk.Scrollbar(grp_meta, orient=tk.VERTICAL, command=self.meta_tree.yview)
        self.meta_tree.configure(yscrollcommand=scroll.set)
        self.meta_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Right: Live Matplotlib Canvas ---
        self.fig = Figure(figsize=(7.5, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.draw()
        toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._refresh_plot()

    def _build_statusbar(self) -> None:
        bar = ttk.Frame(self, relief=tk.SUNKEN, padding=(8, 3))
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(bar, textvariable=self.status_var).pack(side=tk.LEFT)

    def _add_entry(self, parent: ttk.Widget, row: int, label: str, var: tk.StringVar) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=2)
        ent = ttk.Entry(parent, textvariable=var, width=16)
        ent.grid(row=row, column=1, sticky=tk.E, padx=(8, 0), pady=2)
        ent.bind("<Return>", lambda _e: self._refresh_plot())
        return ent

    def _parse_style(self) -> PublicationStyle:
        w = float(self.width_var.get())
        h = float(self.height_var.get())
        fsize = float(self.font_size_var.get())
        lw = float(self.lw_var.get())
        dpi = int(self.dpi_var.get())
        if w <= 0 or h <= 0 or fsize <= 0 or lw <= 0 or dpi <= 0:
            raise ValueError("Width, height, font size, line width, and DPI must be > 0.")
        return PublicationStyle(
            plot_layout=self.layout_var.get(),
            width_in=w,
            height_in=h,
            font_family=self.font_family_var.get(),
            font_size=fsize,
            line_width=lw,
            dpi=dpi,
            show_grid=bool(self.grid_var.get()),
            show_title=bool(self.title_var.get()),
            show_legend=bool(self.legend_var.get()),
            time_unit=self.time_unit_var.get(),
            xlim_str=self.xlim_var.get(),
            ylim_str=self.ylim_var.get(),
        )

    def _browse_open(self, append: bool = False) -> None:
        paths = filedialog.askopenfilenames(
            title="Select HDF5 Measurement File(s)",
            filetypes=[("HDF5 files", "*.h5 *.hdf5"), ("All files", "*.*")],
        )
        if not paths:
            return
        for idx, p in enumerate(paths):
            self.open_h5_file(p, append=(append or idx > 0))

    def open_h5_file(self, filepath: str | Path, append: bool = False) -> None:
        try:
            meas = load_hdf5_measurement(filepath)
        except Exception as exc:
            messagebox.showerror("HDF5 Read Error", str(exc))
            return

        if append and self.datasets:
            if meas.measurement_type != self.datasets[0].measurement_type:
                messagebox.showwarning(
                    "Incompatible Overlay",
                    f"Cannot overlay '{meas.measurement_type}' onto '{self.datasets[0].measurement_type}'.",
                )
                return
            self.datasets.append(meas)
        else:
            self.datasets = [meas]
            self.custom_label_var.set(meas.label)

        self.btn_export_csv.configure(state=tk.NORMAL)
        self.btn_export_fig.configure(state=tk.NORMAL)
        self._populate_metadata_tree(self.datasets[0])
        self._refresh_plot()
        self.status_var.set(
            f"Loaded {len(self.datasets)} file(s) — Primary: {self.datasets[0].filepath.name} "
            f"({len(self.datasets[0].t_s)} samples)"
        )

    def _clear_overlays(self) -> None:
        if len(self.datasets) <= 1:
            return
        self.datasets = [self.datasets[0]]
        self._refresh_plot()
        self.status_var.set(f"Cleared overlays — Showing {self.datasets[0].filepath.name}")

    def _populate_metadata_tree(self, meas: H5Measurement) -> None:
        for item in self.meta_tree.get_children():
            self.meta_tree.delete(item)

        root_node = self.meta_tree.insert("", tk.END, text="General", open=True)
        self.meta_tree.insert(root_node, tk.END, text="File", values=(meas.filepath.name,))
        self.meta_tree.insert(root_node, tk.END, text="Type", values=(meas.measurement_type,))
        self.meta_tree.insert(root_node, tk.END, text="Timestamp", values=(meas.timestamp,))
        self.meta_tree.insert(root_node, tk.END, text="Samples / ch", values=(len(meas.t_s),))
        self.meta_tree.insert(root_node, tk.END, text="Simulated", values=(meas.simulated,))

        circ_node = self.meta_tree.insert("", tk.END, text="Clipper Circuit", open=True)
        for k, v in meas.circuit_params.items():
            self.meta_tree.insert(circ_node, tk.END, text=k, values=(v,))

        acq_node = self.meta_tree.insert("", tk.END, text="Acquisition", open=True)
        for k, v in meas.acq_params.items():
            self.meta_tree.insert(acq_node, tk.END, text=k, values=(v,))

    def _refresh_plot(self) -> None:
        try:
            style = self._parse_style()
            if self.datasets and self.custom_label_var.get().strip():
                self.datasets[0].label = self.custom_label_var.get().strip()
            rc = get_publication_rcparams(style)
            with matplotlib.rc_context(rc):
                render_publication_figure(self.fig, self.datasets, style)
            self.canvas.draw()
        except Exception as exc:
            messagebox.showerror("Plot Formatting Error", str(exc))

    def _on_export_figure(self) -> None:
        if not self.datasets:
            return
        try:
            style = self._parse_style()
            if self.custom_label_var.get().strip():
                self.datasets[0].label = self.custom_label_var.get().strip()
        except Exception as exc:
            messagebox.showerror("Invalid Figure Settings", str(exc))
            return

        default_name = f"{self.datasets[0].filepath.stem}_pub.pdf"
        filepath = filedialog.asksaveasfilename(
            title="Export Publication Figure",
            defaultextension=".pdf",
            initialfile=default_name,
            filetypes=[
                ("PDF Vector (LaTeX/Publication)", "*.pdf"),
                ("PNG High-DPI Raster", "*.png"),
                ("SVG Vector", "*.svg"),
                ("EPS Vector", "*.eps"),
                ("TIFF High-DPI Raster", "*.tiff *.tif"),
            ],
        )
        if not filepath:
            return
        try:
            saved = save_publication_figure(self.datasets, style, filepath)
            self.status_var.set(f"Publication figure exported: {saved}")
        except Exception as exc:
            messagebox.showerror("Figure Export Error", str(exc))

    def _on_export_csv(self) -> None:
        if not self.datasets:
            return
        primary = self.datasets[0]
        default_name = f"{primary.filepath.stem}_raw.csv"
        filepath = filedialog.asksaveasfilename(
            title="Export Raw Data to CSV",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not filepath:
            return
        try:
            saved = export_raw_csv(primary, filepath, include_derived=True)
            self.status_var.set(f"Raw data exported to CSV: {saved}")
        except Exception as exc:
            messagebox.showerror("CSV Export Error", str(exc))


def main(argv: list[str] | None = None) -> None:
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    args = sys.argv[1:] if argv is None else argv
    initial = args[0] if args else None
    app = H5PublicationViewer(initial_file=initial)
    app.mainloop()


if __name__ == "__main__":
    main()
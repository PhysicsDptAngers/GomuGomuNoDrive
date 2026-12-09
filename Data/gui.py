"""
gui.py — Tkinter graphical user interface for the Sysam-SP5 hard-clipping
characterization bench (series resistor R_S + configurable diode network).

All hardware control, signal generation, filename formatting, and HDF5 (.h5)
export logic is delegated to `core.py`.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import core


RANGE_STRINGS = [str(r) for r in core.SP5_VALID_RANGES]


class ClipperApp(tk.Tk):
    """Main application window housing shared circuit parameters and two experiment tabs."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Sysam-SP5 Test Bench — Hard Clipping Characterization (HDF5)")
        self.geometry("1280x840")
        self.minsize(1060, 720)

        self.iv_result: core.RampResult | None = None
        self.ac_result: core.ACResult | None = None
        self._busy = False

        # Default to real hardware if pycanum is installed, otherwise simulation
        self.simulate_var = tk.BooleanVar(value=not core.PYCANUM_AVAILABLE)
        self.status_var = tk.StringVar(
            value="Ready — Wiring: SA1 -> R_S | EA0-EA4: R_S | EA1-EA5: Clipper -> GND"
        )

        self._build_header()
        self._build_circuit_panel()
        self._build_notebook()
        self._build_statusbar()

    def _build_header(self) -> None:
        top = ttk.Frame(self, padding=(10, 6))
        top.pack(fill=tk.X)

        ttk.Label(
            top,
            text="Sysam-SP5 Measurement Bench: Hard Clipping Cell",
            font=("TkDefaultFont", 11, "bold"),
        ).pack(side=tk.LEFT)

        sim_chk = ttk.Checkbutton(
            top,
            text="Simulation mode (without SP5 hardware)",
            variable=self.simulate_var,
        )
        sim_chk.pack(side=tk.RIGHT)

        if not core.PYCANUM_AVAILABLE:
            ttk.Label(
                top,
                text="[pycanum missing: simulation forced]",
                foreground="#b04000",
            ).pack(side=tk.RIGHT, padx=(0, 12))

    # ------------------------------------------------------------------
    # Shared Clipper Circuit Parameters (for Filename & HDF5 Metadata)
    # ------------------------------------------------------------------
    def _build_circuit_panel(self) -> None:
        grp = ttk.LabelFrame(
            self,
            text="Clipper Network Parameters (Embedded in Filename & HDF5 Metadata)",
            padding=(10, 6),
        )
        grp.pack(fill=tk.X, padx=8, pady=(0, 4))

        self.rp1_var = tk.StringVar(value="10.0")
        self.rp2_var = tk.StringVar(value="10.0")
        self.rk1_var = tk.StringVar(value="1.0")
        self.rk2_var = tk.StringVar(value="1.0")
        self.ralpha1_var = tk.StringVar(value="5.0")
        self.ralpha2_var = tk.StringVar(value="5.0")
        self.cgamma1_var = tk.StringVar(value="10.0")
        self.cgamma2_var = tk.StringVar(value="10.0")
        self.d1_mode_var = tk.StringVar(value="mode1")
        self.d2_mode_var = tk.StringVar(value="mode1")
        self.tag_preview_var = tk.StringVar(value="")

        # Row 0: Branch 1 parameters (R_p1, R_k1, R_alpha1, C_gamma1, Diode 1 switch)
        self._add_compact_entry(grp, 0, 0, "R_p1 (kΩ):", self.rp1_var)
        self._add_compact_entry(grp, 0, 2, "R_k1 (kΩ):", self.rk1_var)
        self._add_compact_entry(grp, 0, 4, "R_alpha1 (kΩ):", self.ralpha1_var)
        self._add_compact_entry(grp, 0, 6, "C_gamma1 (nF):", self.cgamma1_var)
        self._add_mode_switch(grp, 0, 8, "Diode 1:", self.d1_mode_var)

        # Row 1: Branch 2 parameters (R_p2, R_k2, R_alpha2, C_gamma2, Diode 2 switch)
        self._add_compact_entry(grp, 1, 0, "R_p2 (kΩ):", self.rp2_var)
        self._add_compact_entry(grp, 1, 2, "R_k2 (kΩ):", self.rk2_var)
        self._add_compact_entry(grp, 1, 4, "R_alpha2 (kΩ):", self.ralpha2_var)
        self._add_compact_entry(grp, 1, 6, "C_gamma2 (nF):", self.cgamma2_var)
        self._add_mode_switch(grp, 1, 8, "Diode 2:", self.d2_mode_var)

        # Row 2: Live filename tag preview
        preview_frame = ttk.Frame(grp)
        preview_frame.grid(row=2, column=0, columnspan=11, sticky=tk.EW, pady=(4, 0))
        ttk.Label(
            preview_frame,
            text="Filename tag:",
            font=("TkDefaultFont", 8, "bold"),
            foreground="#444444",
        ).pack(side=tk.LEFT)
        ttk.Label(
            preview_frame,
            textvariable=self.tag_preview_var,
            font=("Consolas", 8),
            foreground="#1f4e78",
        ).pack(side=tk.LEFT, padx=(6, 0))

        for var in (
            self.rp1_var, self.rp2_var,
            self.rk1_var, self.rk2_var,
            self.ralpha1_var, self.ralpha2_var,
            self.cgamma1_var, self.cgamma2_var,
            self.d1_mode_var, self.d2_mode_var,
        ):
            var.trace_add("write", lambda *_: self._update_circuit_preview())
        self._update_circuit_preview()

    @staticmethod
    def _add_compact_entry(parent: ttk.Widget, row: int, col: int, label: str,
                           var: tk.StringVar) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky=tk.W, padx=(4, 2), pady=2)
        ent = ttk.Entry(parent, textvariable=var, width=8)
        ent.grid(row=row, column=col + 1, sticky=tk.W, padx=(0, 10), pady=2)
        return ent

    @staticmethod
    def _add_mode_switch(parent: ttk.Widget, row: int, col: int, label: str,
                         var: tk.StringVar) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky=tk.W, padx=(6, 4), pady=2)
        sw_frame = ttk.Frame(parent)
        sw_frame.grid(row=row, column=col + 1, columnspan=2, sticky=tk.W, pady=2)
        ttk.Radiobutton(sw_frame, text="mode1", variable=var, value="mode1").pack(side=tk.LEFT)
        ttk.Radiobutton(sw_frame, text="mode2", variable=var, value="mode2").pack(
            side=tk.LEFT, padx=(6, 0)
        )

    def _parse_circuit_params(self) -> core.ClipperCircuitParams:
        params = core.ClipperCircuitParams(
            r_p1_kohm=float(self.rp1_var.get()),
            r_p2_kohm=float(self.rp2_var.get()),
            r_k1_kohm=float(self.rk1_var.get()),
            r_k2_kohm=float(self.rk2_var.get()),
            r_alpha1_kohm=float(self.ralpha1_var.get()),
            r_alpha2_kohm=float(self.ralpha2_var.get()),
            c_gamma1_nf=float(self.cgamma1_var.get()),
            c_gamma2_nf=float(self.cgamma2_var.get()),
            diode1_mode=self.d1_mode_var.get(),
            diode2_mode=self.d2_mode_var.get(),
        )
        params.validate()
        return params

    def _update_circuit_preview(self) -> None:
        try:
            params = self._parse_circuit_params()
            self.tag_preview_var.set(core.format_circuit_tag(params))
        except Exception:
            self.tag_preview_var.set("[Incomplete or invalid circuit parameter]")

    def _build_notebook(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        self.tab_iv = ttk.Frame(self.notebook, padding=8)
        self.tab_ac = ttk.Frame(self.notebook, padding=8)

        self.notebook.add(self.tab_iv, text="  1. I-V Characteristic (LF Ramp)  ")
        self.notebook.add(self.tab_ac, text="  2. AC Response (Sine Wave)  ")

        self._build_iv_tab()
        self._build_ac_tab()

    def _build_statusbar(self) -> None:
        bar = ttk.Frame(self, relief=tk.SUNKEN, padding=(8, 3))
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(bar, textvariable=self.status_var).pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Tab 1: I-V Characteristic
    # ------------------------------------------------------------------
    def _build_iv_tab(self) -> None:
        pane = ttk.PanedWindow(self.tab_iv, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(pane, padding=(4, 4, 10, 4))
        right = ttk.Frame(pane, padding=(4, 4, 4, 4))
        pane.add(left, weight=0)
        pane.add(right, weight=1)

        # I-V control variables
        self.iv_vpos_var = tk.StringVar(value="5.0")
        self.iv_vneg_var = tk.StringVar(value="5.0")
        self.iv_freq_var = tk.StringVar(value="1.0")
        self.iv_rs_var = tk.StringVar(value="10000")
        self.iv_fs_var = tk.StringVar(value="10000")
        self.iv_npts_var = tk.StringVar(value="10000")
        self.iv_rng_rs_var = tk.StringVar(value="10.0")
        self.iv_rng_clip_var = tk.StringVar(value="2.0")
        self.iv_diff_clip_var = tk.BooleanVar(value=True)
        self.iv_info_var = tk.StringVar(value="")

        # Ramp Generator group
        grp_gen = ttk.LabelFrame(left, text="Ramp Generator (SA1)", padding=8)
        grp_gen.pack(fill=tk.X, pady=(0, 8))

        self._add_labeled_entry(grp_gen, 0, "Positive amplitude V+ (V):", self.iv_vpos_var)
        self._add_labeled_entry(grp_gen, 1, "Negative amplitude V- (V):", self.iv_vneg_var)
        self._add_labeled_entry(grp_gen, 2, "Ramp frequency f (Hz):", self.iv_freq_var)

        # Sense Resistor group
        grp_circ = ttk.LabelFrame(left, text="Current Sense Resistor", padding=8)
        grp_circ.pack(fill=tk.X, pady=(0, 8))

        ent_rs = self._add_labeled_entry(grp_circ, 0, "Series resistance R_S (Ω):", self.iv_rs_var)
        ent_rs.bind("<Return>", lambda _e: self._on_recompute_rs())
        ttk.Button(
            grp_circ, text="Recalculate I (mA)", command=self._on_recompute_rs
        ).grid(row=1, column=0, columnspan=2, sticky=tk.EW, pady=(4, 0))

        # ADC Acquisition group (Latis-Pro style)
        grp_adc = ttk.LabelFrame(left, text="ADC Acquisition (SP5)", padding=8)
        grp_adc.pack(fill=tk.X, pady=(0, 8))

        self._add_labeled_entry(grp_adc, 0, "Sampling rate fs (Hz):", self.iv_fs_var)
        self._add_labeled_entry(grp_adc, 1, "Number of ADC points:", self.iv_npts_var)
        self._add_labeled_combo(grp_adc, 2, "R_S channel range (V):", self.iv_rng_rs_var, RANGE_STRINGS)
        self._add_labeled_combo(grp_adc, 3, "Clipper channel range (V):", self.iv_rng_clip_var, RANGE_STRINGS)
        ttk.Checkbutton(
            grp_adc,
            text="Differential clipper channel (EA1-EA5)",
            variable=self.iv_diff_clip_var,
        ).grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))

        ttk.Label(grp_adc, textvariable=self.iv_info_var, foreground="#333333").grid(
            row=5, column=0, columnspan=2, sticky=tk.W, pady=(6, 0)
        )

        for var in (self.iv_fs_var, self.iv_npts_var, self.iv_freq_var):
            var.trace_add("write", lambda *_: self._update_iv_summary())
        self._update_iv_summary()

        # Run button
        self.btn_run_iv = ttk.Button(
            left, text="▶ Run I-V Measurement", command=self._on_run_iv
        )
        self.btn_run_iv.pack(fill=tk.X, pady=(4, 4), ipady=5)

        # Right plot pane + Save HDF5 button next to plot header
        plot_header = ttk.Frame(right)
        plot_header.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(
            plot_header,
            text="Current-Voltage Characteristic: I (mA) = f(V_clipper)",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side=tk.LEFT)

        self.btn_save_iv = ttk.Button(
            plot_header,
            text="💾 Save HDF5 (I-V Curve)",
            command=self._on_save_iv,
            state=tk.DISABLED,
        )
        self.btn_save_iv.pack(side=tk.RIGHT)

        self.fig_iv = Figure(figsize=(7.5, 5.5), dpi=100)
        self.ax_iv = self.fig_iv.add_subplot(211)
        self.ax_iv_time = self.fig_iv.add_subplot(212)
        self.fig_iv.subplots_adjust(hspace=0.36, left=0.10, right=0.97, top=0.94, bottom=0.10)
        self._init_iv_axes()

        self.canvas_iv = FigureCanvasTkAgg(self.fig_iv, master=right)
        self.canvas_iv.draw()
        toolbar_iv = NavigationToolbar2Tk(self.canvas_iv, right, pack_toolbar=False)
        toolbar_iv.update()
        toolbar_iv.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_iv.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _init_iv_axes(self) -> None:
        self.ax_iv.clear()
        self.ax_iv.set_title("Static / Quasi-Static I-V Characteristic")
        self.ax_iv.set_xlabel("Clipper dipole voltage V_clipper (V)")
        self.ax_iv.set_ylabel("Current I (mA)")
        self.ax_iv.axhline(0, color="#888888", lw=0.8)
        self.ax_iv.axvline(0, color="#888888", lw=0.8)
        self.ax_iv.grid(True, linestyle="--", alpha=0.5)

        self.ax_iv_time.clear()
        self.ax_iv_time.set_title("Time-Domain Waveforms")
        self.ax_iv_time.set_xlabel("Time t (s)")
        self.ax_iv_time.set_ylabel("Voltage (V)")
        self.ax_iv_time.grid(True, linestyle="--", alpha=0.5)

    def _update_iv_summary(self) -> None:
        try:
            fs = float(self.iv_fs_var.get())
            npts = int(self.iv_npts_var.get())
            freq = float(self.iv_freq_var.get())
            if fs > 0 and npts > 0:
                tacq = npts / fs
                n_per = tacq * freq
                self.iv_info_var.set(
                    f"Duration: {tacq:.3f} s ({n_per:.2f} period(s)) | Ts = {1e6/fs:.1f} µs"
                )
        except ValueError:
            self.iv_info_var.set("Incomplete numeric parameters")

    # ------------------------------------------------------------------
    # Tab 2: AC Response (Sine Wave)
    # ------------------------------------------------------------------
    def _build_ac_tab(self) -> None:
        pane = ttk.PanedWindow(self.tab_ac, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(pane, padding=(4, 4, 10, 4))
        right = ttk.Frame(pane, padding=(4, 4, 4, 4))
        pane.add(left, weight=0)
        pane.add(right, weight=1)

        # AC control variables
        self.ac_mode_var = tk.StringVar(value="steady")
        self.ac_amp_var = tk.StringVar(value="5.0")
        self.ac_freq_var = tk.StringVar(value="500.0")
        self.ac_delay_ms_var = tk.StringVar(value="2.0")
        self.ac_trig_var = tk.BooleanVar(value=False)
        self.ac_trig_lvl_var = tk.StringVar(value="0.1")
        self.ac_pretrig_var = tk.StringVar(value="250")
        self.ac_fs_var = tk.StringVar(value="50000")
        self.ac_npts_var = tk.StringVar(value="5000")
        self.ac_rng_gen_var = tk.StringVar(value="10.0")
        self.ac_rng_clip_var = tk.StringVar(value="2.0")
        self.ac_diff_clip_var = tk.BooleanVar(value=True)
        self.ac_info_var = tk.StringVar(value="")

        # Sine Wave Generator group
        grp_sig = ttk.LabelFrame(left, text="Sine Wave Generator (SA1)", padding=8)
        grp_sig.pack(fill=tk.X, pady=(0, 8))

        ttk.Radiobutton(
            grp_sig,
            text="Steady state (continuous sine wave)",
            variable=self.ac_mode_var,
            value="steady",
            command=self._on_ac_mode_change,
        ).grid(row=0, column=0, columnspan=2, sticky=tk.W)

        ttk.Radiobutton(
            grp_sig,
            text="Transient regime (delayed start)",
            variable=self.ac_mode_var,
            value="transient",
            command=self._on_ac_mode_change,
        ).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0, 6))

        self._add_labeled_entry(grp_sig, 2, "Peak amplitude A (V):", self.ac_amp_var)
        self._add_labeled_entry(grp_sig, 3, "Frequency f (Hz):", self.ac_freq_var)
        self.ent_ac_delay = self._add_labeled_entry(
            grp_sig, 4, "Start delay (ms):", self.ac_delay_ms_var
        )

        # Trigger group
        grp_trig = ttk.LabelFrame(left, text="Trigger Settings", padding=8)
        grp_trig.pack(fill=tk.X, pady=(0, 8))

        ttk.Checkbutton(
            grp_trig,
            text="Hardware trigger on Ch 0 (rising edge)",
            variable=self.ac_trig_var,
            command=self._on_ac_mode_change,
        ).grid(row=0, column=0, columnspan=2, sticky=tk.W)

        self.ent_trig_lvl = self._add_labeled_entry(
            grp_trig, 1, "Trigger level (V):", self.ac_trig_lvl_var
        )
        self.ent_pretrig = self._add_labeled_entry(
            grp_trig, 2, "Pre-trigger (samples):", self.ac_pretrig_var
        )

        # ADC Acquisition group
        grp_adc = ttk.LabelFrame(left, text="ADC Acquisition (SP5)", padding=8)
        grp_adc.pack(fill=tk.X, pady=(0, 8))

        self._add_labeled_entry(grp_adc, 0, "Sampling rate fs (Hz):", self.ac_fs_var)
        self._add_labeled_entry(grp_adc, 1, "Number of ADC points:", self.ac_npts_var)
        self._add_labeled_combo(grp_adc, 2, "R_S channel range (V):", self.ac_rng_gen_var, RANGE_STRINGS)
        self._add_labeled_combo(grp_adc, 3, "Clipper channel range (V):", self.ac_rng_clip_var, RANGE_STRINGS)
        ttk.Checkbutton(
            grp_adc,
            text="Differential clipper channel (EA1-EA5)",
            variable=self.ac_diff_clip_var,
        ).grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))

        ttk.Label(grp_adc, textvariable=self.ac_info_var, foreground="#333333").grid(
            row=5, column=0, columnspan=2, sticky=tk.W, pady=(6, 0)
        )

        for var in (self.ac_fs_var, self.ac_npts_var, self.ac_freq_var):
            var.trace_add("write", lambda *_: self._update_ac_summary())
        self._update_ac_summary()
        self._on_ac_mode_change()

        # Run button
        self.btn_run_ac = ttk.Button(
            left, text="▶ Run AC Measurement", command=self._on_run_ac
        )
        self.btn_run_ac.pack(fill=tk.X, pady=(4, 4), ipady=5)

        # Right plot pane + Save HDF5 button next to plot header
        plot_header = ttk.Frame(right)
        plot_header.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(
            plot_header,
            text="Time-Domain Response: V_generator(t) and V_clipper(t)",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side=tk.LEFT)

        self.btn_save_ac = ttk.Button(
            plot_header,
            text="💾 Save HDF5 (AC Response)",
            command=self._on_save_ac,
            state=tk.DISABLED,
        )
        self.btn_save_ac.pack(side=tk.RIGHT)

        self.fig_ac = Figure(figsize=(7.5, 5.5), dpi=100)
        self.ax_ac = self.fig_ac.add_subplot(111)
        self.fig_ac.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.11)
        self._init_ac_axes()

        self.canvas_ac = FigureCanvasTkAgg(self.fig_ac, master=right)
        self.canvas_ac.draw()
        toolbar_ac = NavigationToolbar2Tk(self.canvas_ac, right, pack_toolbar=False)
        toolbar_ac.update()
        toolbar_ac.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_ac.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _init_ac_axes(self) -> None:
        self.ax_ac.clear()
        self.ax_ac.set_title("Voltages Across Generator and Clipper Dipole")
        self.ax_ac.set_xlabel("Time t (ms)")
        self.ax_ac.set_ylabel("Voltage (V)")
        self.ax_ac.axhline(0, color="#888888", lw=0.8)
        self.ax_ac.grid(True, linestyle="--", alpha=0.5)

    def _on_ac_mode_change(self) -> None:
        is_trans = (self.ac_mode_var.get() == "transient")
        self.ent_ac_delay.configure(state=tk.NORMAL if is_trans else tk.DISABLED)
        trig_state = tk.NORMAL if self.ac_trig_var.get() else tk.DISABLED
        self.ent_trig_lvl.configure(state=trig_state)
        self.ent_pretrig.configure(state=trig_state)

    def _update_ac_summary(self) -> None:
        try:
            fs = float(self.ac_fs_var.get())
            npts = int(self.ac_npts_var.get())
            freq = float(self.ac_freq_var.get())
            if fs > 0 and npts > 0 and freq > 0:
                tacq_ms = (npts / fs) * 1e3
                pts_per_period = fs / freq
                self.ac_info_var.set(
                    f"Window: {tacq_ms:.2f} ms | {pts_per_period:.1f} pts/period"
                )
        except ValueError:
            self.ac_info_var.set("Incomplete numeric parameters")

    # ------------------------------------------------------------------
    # Widget helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _add_labeled_entry(parent: ttk.Widget, row: int, label: str,
                           var: tk.StringVar) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=2)
        entry = ttk.Entry(parent, textvariable=var, width=13)
        entry.grid(row=row, column=1, sticky=tk.E, padx=(8, 0), pady=2)
        return entry

    @staticmethod
    def _add_labeled_combo(parent: ttk.Widget, row: int, label: str,
                           var: tk.StringVar, values: list[str]) -> ttk.Combobox:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=2)
        combo = ttk.Combobox(
            parent, textvariable=var, values=values, state="readonly", width=10
        )
        combo.grid(row=row, column=1, sticky=tk.E, padx=(8, 0), pady=2)
        return combo

    def _set_busy(self, busy: bool, msg: str) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_run_iv.configure(state=state)
        self.btn_run_ac.configure(state=state)
        self.status_var.set(msg)

    # ------------------------------------------------------------------
    # I-V Characteristic actions
    # ------------------------------------------------------------------
    def _parse_iv_config(self) -> core.RampConfig:
        circuit = self._parse_circuit_params()
        return core.RampConfig(
            v_pos=float(self.iv_vpos_var.get()),
            v_neg=float(self.iv_vneg_var.get()),
            freq=float(self.iv_freq_var.get()),
            fs=float(self.iv_fs_var.get()),
            nb_points=int(self.iv_npts_var.get()),
            r_s=float(self.iv_rs_var.get()),
            range_rs=float(self.iv_rng_rs_var.get()),
            range_clipper=float(self.iv_rng_clip_var.get()),
            diff_clipper=bool(self.iv_diff_clip_var.get()),
            circuit=circuit,
        )

    def _on_run_iv(self) -> None:
        if self._busy:
            return
        try:
            cfg = self._parse_iv_config()
            core.validate_common_adc(cfg.fs, cfg.nb_points, n_channels=2, sync_dac=True)
            if cfg.r_s <= 0:
                raise ValueError("R_S must be > 0 Ω.")
        except Exception as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        sim = self.simulate_var.get()
        self._set_busy(True, "Running I-V characteristic acquisition...")

        def worker() -> None:
            try:
                with core.SP5ClipperBench(simulate=sim) as bench:
                    res = bench.measure_iv_ramp(cfg)
                self.after(0, lambda: self._on_iv_done(res))
            except Exception as exc:
                self.after(0, lambda err=exc: self._on_acq_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_iv_done(self, res: core.RampResult) -> None:
        self.iv_result = res
        self.btn_save_iv.configure(state=tk.NORMAL)
        self._plot_iv_result()
        tag = " [SIMULATION]" if res.simulated else ""
        self._set_busy(
            False,
            f"I-V measurement complete{tag}: {len(res.t)} pts, "
            f"I in [{res.i_ma.min():.3f}, {res.i_ma.max():.3f}] mA.",
        )

    def _on_recompute_rs(self) -> None:
        if self.iv_result is None:
            return
        try:
            r_s = float(self.iv_rs_var.get())
            self.iv_result.recompute_current(r_s)
            self._plot_iv_result()
            self.status_var.set(f"Current recalculated with R_S = {r_s:g} Ω.")
        except Exception as exc:
            messagebox.showerror("R_S Error", str(exc))

    def _plot_iv_result(self) -> None:
        if self.iv_result is None:
            return
        res = self.iv_result
        self._init_iv_axes()

        self.ax_iv.plot(
            res.v_clipper,
            res.i_ma,
            color="#1f77b4",
            linewidth=1.1,
            label=f"I(V) with R_S = {res.config.r_s:g} Ω",
        )
        self.ax_iv.set_title(
            f"I-V Characteristic — {res.config.freq:g} Hz Ramp "
            f"([-{res.config.v_neg:g} V, +{res.config.v_pos:g} V])"
        )
        self.ax_iv.legend(loc="upper left")

        self.ax_iv_time.plot(res.t, res.v_gen, color="#7f7f7f", lw=1.0, label="V_generator (V)")
        self.ax_iv_time.plot(res.t, res.v_clipper, color="#d62728", lw=1.2, label="V_clipper (V)")
        self.ax_iv_time.legend(loc="upper right")

        self.canvas_iv.draw()

    def _on_save_iv(self) -> None:
        if self.iv_result is None:
            return
        try:
            # Refresh circuit parameters from current UI fields before generating filename
            self.iv_result.config.circuit = self._parse_circuit_params()
            self.iv_result.recompute_current(float(self.iv_rs_var.get()))
        except Exception as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        default_name = core.build_measurement_filename(
            self.iv_result, ext=".h5", include_timestamp=True
        )
        filepath = filedialog.asksaveasfilename(
            title="Save I-V Characteristic HDF5",
            defaultextension=".h5",
            initialfile=default_name,
            filetypes=[("HDF5 files", "*.h5 *.hdf5"), ("All files", "*.*")],
        )
        if not filepath:
            return
        try:
            saved = core.save_result_hdf5(self.iv_result, filepath)
            self.status_var.set(f"I-V characteristic saved to HDF5: {saved.name}")
        except Exception as exc:
            messagebox.showerror("HDF5 Save Error", str(exc))

    # ------------------------------------------------------------------
    # AC Response actions
    # ------------------------------------------------------------------
    def _parse_ac_config(self) -> core.ACConfig:
        circuit = self._parse_circuit_params()
        r_s = float(self.iv_rs_var.get())
        if r_s <= 0:
            raise ValueError("R_S must be > 0 Ω.")
        return core.ACConfig(
            mode=self.ac_mode_var.get(),
            amplitude=float(self.ac_amp_var.get()),
            freq=float(self.ac_freq_var.get()),
            fs=float(self.ac_fs_var.get()),
            nb_points=int(self.ac_npts_var.get()),
            r_s=r_s,
            delay=float(self.ac_delay_ms_var.get()) * 1e-3,
            use_trigger=bool(self.ac_trig_var.get()),
            trig_level=float(self.ac_trig_lvl_var.get()),
            trig_pretrigger=int(self.ac_pretrig_var.get()),
            range_gen=float(self.ac_rng_gen_var.get()),
            range_clipper=float(self.ac_rng_clip_var.get()),
            diff_clipper=bool(self.ac_diff_clip_var.get()),
            circuit=circuit,
        )

    def _on_run_ac(self) -> None:
        if self._busy:
            return
        try:
            cfg = self._parse_ac_config()
            core.validate_common_adc(
                cfg.fs, cfg.nb_points, n_channels=2, sync_dac=(cfg.mode == "transient")
            )
        except Exception as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        sim = self.simulate_var.get()
        self._set_busy(True, f"Running AC ({cfg.mode}) acquisition...")

        def worker() -> None:
            try:
                with core.SP5ClipperBench(simulate=sim) as bench:
                    res = bench.measure_ac(cfg)
                self.after(0, lambda: self._on_ac_done(res))
            except Exception as exc:
                self.after(0, lambda err=exc: self._on_acq_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_ac_done(self, res: core.ACResult) -> None:
        self.ac_result = res
        self.btn_save_ac.configure(state=tk.NORMAL)
        self._plot_ac_result()
        tag = " [SIMULATION]" if res.simulated else ""
        self._set_busy(
            False,
            f"AC measurement ({res.config.mode}) complete{tag}: "
            f"V_clipper in [{res.v_clipper.min():.3f}, {res.v_clipper.max():.3f}] V.",
        )

    def _plot_ac_result(self) -> None:
        if self.ac_result is None:
            return
        res = self.ac_result
        self._init_ac_axes()

        t_ms = res.t * 1e3
        self.ax_ac.plot(
            t_ms, res.v_gen, color="#1f77b4", lw=1.2, label="V_generator(t) (V)"
        )
        self.ax_ac.plot(
            t_ms, res.v_clipper, color="#d62728", lw=1.5, label="V_clipper(t) (V)"
        )
        if res.config.mode == "transient":
            self.ax_ac.axvline(
                res.config.delay * 1e3,
                color="#2ca02c",
                linestyle=":",
                lw=1.2,
                label=f"Signal start ({res.config.delay*1e3:.2f} ms)",
            )
        self.ax_ac.set_title(
            f"AC Response ({res.config.mode}) — f = {res.config.freq:g} Hz, A = {res.config.amplitude:g} V"
        )
        self.ax_ac.legend(loc="upper right")
        self.canvas_ac.draw()

    def _on_save_ac(self) -> None:
        if self.ac_result is None:
            return
        try:
            # Refresh circuit parameters and R_S from current UI fields before generating filename
            self.ac_result.config.circuit = self._parse_circuit_params()
            r_s = float(self.iv_rs_var.get())
            if r_s <= 0:
                raise ValueError("R_S must be > 0 Ω.")
            self.ac_result.config.r_s = r_s
            self.ac_result.i_ma = (self.ac_result.v_rs / r_s) * 1e3
        except Exception as exc:
            messagebox.showerror("Invalid Parameters", str(exc))
            return

        default_name = core.build_measurement_filename(
            self.ac_result, ext=".h5", include_timestamp=True
        )
        filepath = filedialog.asksaveasfilename(
            title="Save AC Response HDF5",
            defaultextension=".h5",
            initialfile=default_name,
            filetypes=[("HDF5 files", "*.h5 *.hdf5"), ("All files", "*.*")],
        )
        if not filepath:
            return
        try:
            saved = core.save_result_hdf5(self.ac_result, filepath)
            self.status_var.set(f"AC response saved to HDF5: {saved.name}")
        except Exception as exc:
            messagebox.showerror("HDF5 Save Error", str(exc))

    def _on_acq_error(self, exc: Exception) -> None:
        self._set_busy(False, f"Error: {exc}")
        messagebox.showerror("SP5 Acquisition Error", str(exc))


def main() -> None:
    app = ClipperApp()
    app.mainloop()


if __name__ == "__main__":
    main()
#!/usr/bin/env python
"""Line preview for OB stars: small velocity-space panels around key lines.

Wavelengths are in air (HERMES spectra are air wavelengths) and the spectra are
shown in the barycentric frame (the pipeline has already applied BVCOR); no stellar radial-velocity correction.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np

C_KMS = 299792.458

# group, label, air wavelength (A), default half-width (km/s)
LINES = [
    ("Balmer", "Hα 6563", 6562.80, 3000), ("Balmer", "Hβ 4861", 4861.33, 2500),
    ("Balmer", "Hγ 4340", 4340.47, 2000), ("Balmer", "Hδ 4102", 4101.74, 2000),
    ("He I", "He I 4026", 4026.19, 1200), ("He I", "He I 4388", 4387.93, 1200),
    ("He I", "He I 4471", 4471.48, 1200), ("He I", "He I 4713", 4713.15, 1200),
    ("He I", "He I 4922", 4921.93, 1200), ("He I", "He I 5876", 5875.62, 1500),
    ("He I", "He I 6678", 6678.15, 1200),
    ("He II", "He II 4200", 4199.83, 1200), ("He II", "He II 4541", 4541.59, 1200),
    ("He II", "He II 4686", 4685.68, 1800), ("He II", "He II 5412", 5411.52, 1200),
    ("C", "C II 4267", 4267.26, 1000), ("C", "C II 6578", 6578.05, 1000),
    ("C", "C III 5696", 5695.92, 1200),
    ("N", "N II 3995", 3995.00, 1000), ("N", "N III 4097", 4097.31, 1000),
    ("N", "N III 4634", 4634.14, 1500), ("N", "N II 5680", 5679.56, 1000),
    ("O", "O II 4349", 4349.43, 1000), ("O", "O II 4415", 4414.90, 1000),
    ("O", "O II 4662", 4661.63, 1000), ("O", "O III 5592", 5592.25, 1000),
    ("Mg", "Mg II 4384", 4384.64, 1000), ("Mg", "Mg II 4481", 4481.13, 1200),
    ("Si (extra)", "Si III 4553", 4552.62, 1000), ("Si (extra)", "Si III 4568", 4567.84, 1000),
    ("Si (extra)", "Si IV 4089", 4088.86, 1200), ("Si (extra)", "Si IV 4116", 4116.10, 1200),
]
GROUPS = list(dict.fromkeys(g for g, *_ in LINES))
DEFAULT_ON = [g for g in GROUPS if "extra" not in g]


def local_normalise(w, f, lo, hi, edge=0.12):
    """Divide by a straight line through the high-ish flux at both edges of [lo, hi].

    Used only for spectra that have not been normalised with the normalisation tool.
    """
    sel = (w >= lo) & (w <= hi) & np.isfinite(f)
    if sel.sum() < 20:
        return None
    x, y = w[sel], f[sel]
    n = max(5, int(edge * x.size))
    xl, yl = x[:n].mean(), np.percentile(y[:n], 70)
    xr, yr = x[-n:].mean(), np.percentile(y[-n:], 70)
    cont = yl + (yr - yl) * (x - xl) / (xr - xl or 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x, np.where(cont > 0, y / cont, np.nan)


def line_panel_data(w, f, lam, half_kms, prenormalised=False):
    """(velocity km/s, normalised flux) around a line, or None if not covered."""
    dl = lam * half_kms / C_KMS
    lo, hi = lam - dl, lam + dl
    if w.min() > lo or w.max() < hi:
        return None
    if prenormalised:
        sel = (w >= lo) & (w <= hi)
        x, y = w[sel], f[sel]
    else:
        r = local_normalise(w, f, lo, hi)
        if r is None:
            return None
        x, y = r
    return (x / lam - 1.0) * C_KMS, y


class LinePreviewWindow(tk.Toplevel):
    """Grid of line panels for the spectra currently in the plot window."""

    def __init__(self, plotwin):
        super().__init__(plotwin)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        self.plotwin = plotwin
        self.title("HERMES line preview")
        self.geometry("1250x850")

        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        self.groups = {g: tk.BooleanVar(value=g in DEFAULT_ON) for g in GROUPS}
        for g, v in self.groups.items():
            ttk.Checkbutton(bar, text=g, variable=v, command=self.redraw).pack(side="left", padx=3)
        bar2 = ttk.Frame(self, padding=(4, 0))
        bar2.pack(fill="x")
        self.ncols = tk.StringVar(value="4")
        self.scale = tk.StringVar(value="1.0")
        self.offset = tk.StringVar(value="0")
        for lab, var in (("columns", self.ncols), ("width ×", self.scale), ("offset", self.offset)):
            ttk.Label(bar2, text=lab).pack(side="left", padx=(6, 2))
            e = ttk.Entry(bar2, textvariable=var, width=5)
            e.pack(side="left")
            e.bind("<Return>", lambda _e: self.redraw())
        ttk.Button(bar2, text="Redraw", command=self.redraw).pack(side="left", padx=8)
        ttk.Button(bar2, text="Refresh spectra", command=self.redraw).pack(side="left")
        ttk.Button(bar2, text="Save figure…", command=self.save_figure).pack(side="left", padx=6)
        ttk.Label(self, text="Air wavelengths, barycentric frame (no stellar RV correction). Spectra not normalised "
                             "with the normalisation tool are flattened locally around each line.",
                  padding=(10, 0, 0, 2)).pack(fill="x")

        self.fig = Figure(figsize=(12, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, self).update()
        self.redraw()

    @staticmethod
    def _num(var, default):
        try:
            return float(var.get())
        except ValueError:
            return default

    def save_figure(self):
        from tkinter import filedialog
        f = filedialog.asksaveasfilename(defaultextension=".png", parent=self, initialfile="line_preview",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if f:
            self.fig.savefig(f, dpi=200)

    def redraw(self):
        spectra = self.plotwin.spectra
        lines = [l for l in LINES if self.groups[l[0]].get()]
        self.fig.clear()
        if not spectra or not lines:
            self.fig.text(0.5, 0.5, "No spectra in the plot window" if not spectra
                          else "Select at least one line group", ha="center", color="0.4")
            self.canvas.draw()
            return
        ncols = int(max(1, min(8, self._num(self.ncols, 4))))
        scale = max(0.05, self._num(self.scale, 1.0))
        off = self._num(self.offset, 0.0)
        nrows = -(-len(lines) // ncols)
        axes = self.fig.subplots(nrows, ncols, squeeze=False)
        colors = [f"C{k % 10}" for k in range(len(spectra))]
        for ax in axes.ravel():
            ax.set_visible(False)
        handles = None
        for ax, (grp, label, lam, half) in zip(axes.ravel(), lines):
            ax.set_visible(True)
            ys = []
            for k, sp in enumerate(spectra):
                d = line_panel_data(sp["w"], sp["f"], lam, half * scale, sp.get("norm", False))
                if d is None:
                    continue
                v, y = d
                ln, = ax.plot(v, y + k * off, lw=0.8, color=colors[k], label=sp["label"])
                ys.append(y[np.isfinite(y)] + k * off)
            ax.axvline(0, color="0.6", lw=0.6, ls=":")
            ax.axhline(1, color="0.8", lw=0.6)
            ax.set_title(label, fontsize=9, pad=3)
            ax.tick_params(labelsize=7, length=2)
            ax.grid(alpha=0.15)
            ax.set_xlim(-half * scale, half * scale)
            if ys:
                y = np.concatenate(ys)
                if y.size:
                    y0, y1 = np.percentile(y, [0.5, 99.5])
                    pad = 0.08 * (y1 - y0 or 0.1)
                    ax.set_ylim(min(y0, 1.0) - pad, max(y1, 1.0) + pad)
            else:
                ax.text(0.5, 0.5, "not covered", transform=ax.transAxes, ha="center", color="0.6",
                        fontsize=8)
            if handles is None and ys:
                handles = ax.get_legend_handles_labels()
        for r in range(nrows):
            axes[r][0].set_ylabel("flux", fontsize=7)
        for c in range(ncols):
            for r in range(nrows):
                if axes[r][c].get_visible() and (r == nrows - 1 or not axes[r + 1][c].get_visible()):
                    axes[r][c].set_xlabel("v (km/s)", fontsize=7)
        if handles and len(spectra) <= 12:
            self.fig.legend(*handles, loc="lower right", fontsize=7, ncol=min(3, len(spectra)),
                            frameon=False)
        self.fig.tight_layout(rect=(0, 0.03, 1, 1))
        self.canvas.draw()

#!/usr/bin/env python
"""Line preview for OB stars: small velocity-space panels around key lines.

Wavelengths are in air (HERMES spectra are air wavelengths) and the spectra are
shown in the barycentric frame (the pipeline has already applied BVCOR); no stellar radial-velocity correction.
"""
from __future__ import annotations

import json
import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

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
# Every panel is +-DEFAULT_HALF_KMS wide unless the user changes it (Widths… in the window).
DEFAULT_HALF_KMS = 500.0
LINES = [(g, n, l, DEFAULT_HALF_KMS) for g, n, l, _ in LINES]
CONFIG_FILE = Path(os.environ.get("HERMES_CONFIG", Path.home() / ".config" / "hermes_xplorer")) / "line_widths.json"


def load_widths(path=None) -> dict:
    """Half-width (km/s) of each line's panel: saved choices over the +-500 default."""
    w = {l[1]: DEFAULT_HALF_KMS for l in LINES}
    try:
        saved = json.loads(Path(path or CONFIG_FILE).read_text()).get("half_width_kms", {})
        for k, v in saved.items():
            if k in w and 20.0 <= float(v) <= 50000.0:
                w[k] = float(v)
    except (OSError, ValueError, AttributeError):
        pass
    return w


def save_widths(widths: dict, path=None) -> None:
    """Remember only the widths that differ from the default."""
    f = Path(path or CONFIG_FILE)
    custom = {k: v for k, v in widths.items() if abs(v - DEFAULT_HALF_KMS) > 1e-9}
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"half_width_kms": custom}, indent=1))
    except OSError:
        pass


# Other strong lines, only used to label neighbours inside a panel (name, air wavelength)
EXTRA_MARKERS = [
    ("H8 3889", 3889.05), ("Ca II K", 3933.66), ("Ca II H", 3968.47), ("Hε 3970", 3970.07),
    ("He I 4009", 4009.26), ("He I 4121", 4120.82), ("He I 4144", 4143.76), ("He I 4169", 4168.97),
    ("He I 4438", 4437.55), ("Si II 4128", 4128.05), ("Si III 4813", 4813.33),
    ("N II 5001", 5001.47), ("N II 5005", 5005.15), ("He II 5875?", 5875.66),
    ("Na I D2", 5889.95), ("Na I D1", 5895.92), ("Si II 6347", 6347.11), ("Si II 6371", 6371.37),
    ("He I 7065", 7065.19),
]
GROUPS = list(dict.fromkeys(g for g, *_ in LINES))
MARKERS = sorted({round(l, 2): n for n, l in
                  [(l[1], l[2]) for l in LINES] + EXTRA_MARKERS}.items())   # (wavelength, name)


def neighbours(lam, half_kms, min_sep_kms=30.0):
    """Known lines other than `lam` inside +-half_kms: [(name, velocity km/s)], by velocity."""
    out = []
    for l, name in MARKERS:
        v = (l / lam - 1.0) * C_KMS
        if min_sep_kms < abs(v) <= half_kms:
            out.append((name, v))
    return sorted(out, key=lambda t: t[1])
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
        self.geometry("1450x820")

        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        self.groups = {g: tk.BooleanVar(value=g in DEFAULT_ON) for g in GROUPS}
        for g, v in self.groups.items():
            ttk.Checkbutton(bar, text=g, variable=v, command=self.redraw).pack(side="left", padx=3)
        bar2 = ttk.Frame(self, padding=(4, 0))
        bar2.pack(fill="x")
        self.mark = tk.BooleanVar(value=True)
        self.widths = load_widths()
        self.ncols = tk.StringVar(value="5")
        self.nrows = tk.StringVar(value="")            # blank = as many rows as needed
        self.page = 0
        self.n_pages = 1
        self.scale = tk.StringVar(value="1.0")
        self.offset = tk.StringVar(value="0")
        for lab, var in (("columns", self.ncols), ("rows", self.nrows), ("width ×", self.scale),
                         ("offset", self.offset)):
            ttk.Label(bar2, text=lab).pack(side="left", padx=(6, 2))
            e = ttk.Entry(bar2, textvariable=var, width=5)
            e.pack(side="left")
            e.bind("<Return>", lambda _e: self.redraw())
        ttk.Checkbutton(bar2, text="Mark neighbouring lines", variable=self.mark,
                        command=self.redraw).pack(side="left", padx=(12, 4))
        ttk.Button(bar2, text="Widths…", command=lambda: LineWidthsDialog(self)).pack(side="left", padx=(12, 0))
        ttk.Button(bar2, text="Redraw", command=self.redraw).pack(side="left", padx=8)
        ttk.Button(bar2, text="Refresh spectra", command=self.redraw).pack(side="left")
        ttk.Button(bar2, text="Save figure…", command=self.save_figure).pack(side="left", padx=6)
        ttk.Button(bar2, text="Save all pages (PDF)…", command=self.save_all_pages).pack(side="left")
        self.page_text = tk.StringVar()
        self.b_prev = ttk.Button(bar2, text="◀", width=3, command=lambda: self.turn_page(-1))
        self.b_next = ttk.Button(bar2, text="▶", width=3, command=lambda: self.turn_page(1))
        self.b_prev.pack(side="left", padx=(14, 0))
        ttk.Label(bar2, textvariable=self.page_text, width=12, anchor="center").pack(side="left")
        self.b_next.pack(side="left")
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

    def set_widths(self, widths: dict):
        """Apply and remember new half-widths (km/s, by line label)."""
        self.widths.update({k: float(v) for k, v in widths.items() if k in self.widths})
        save_widths(self.widths)
        self.redraw()

    def turn_page(self, step):
        self.page = min(max(0, self.page + step), self.n_pages - 1)
        self.redraw()

    def save_all_pages(self):
        """One PDF with every page of the current rows × columns layout."""
        from tkinter import filedialog
        f = filedialog.asksaveasfilename(defaultextension=".pdf", parent=self, initialfile="line_preview.pdf",
                                         filetypes=[("PDF", "*.pdf")])
        if not f:
            return
        from matplotlib.backends.backend_pdf import PdfPages
        keep = self.page
        with PdfPages(f) as pdf:
            for pg in range(self.n_pages):
                self.page = pg
                self.redraw()
                pdf.savefig(self.fig)
        self.page = keep
        self.redraw()

    def save_figure(self):
        from tkinter import filedialog
        f = filedialog.asksaveasfilename(defaultextension=".png", parent=self, initialfile="line_preview",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if f:
            self.fig.savefig(f, dpi=200)

    def redraw(self):
        spectra = self.plotwin.visible_spectra() if hasattr(self.plotwin, "visible_spectra") \
            else self.plotwin.spectra
        all_lines = [l for l in LINES if self.groups[l[0]].get()]
        self.fig.clear()
        if not spectra or not all_lines:
            self.n_pages, self.page = 1, 0
            self.page_text.set("")
            self.b_prev.state(["disabled"])
            self.b_next.state(["disabled"])
            self.fig.text(0.5, 0.5, "No spectra selected (use “Select spectra…” in the plot window)"
                          if not spectra else "Select at least one line group", ha="center", color="0.4")
            self.canvas.draw()
            return
        ncols = int(max(1, min(10, self._num(self.ncols, 5))))
        rows_given = self._num(self.nrows, 0)
        nrows = int(max(1, min(10, rows_given))) if rows_given >= 1 else -(-len(all_lines) // ncols)
        per_page = nrows * ncols
        self.n_pages = -(-len(all_lines) // per_page)
        self.page = min(max(0, self.page), self.n_pages - 1)
        lines = all_lines[self.page * per_page:(self.page + 1) * per_page]
        self.page_text.set(f"page {self.page + 1}/{self.n_pages}")
        self.b_prev.state(["!disabled"] if self.page > 0 else ["disabled"])
        self.b_next.state(["!disabled"] if self.page < self.n_pages - 1 else ["disabled"])
        scale = max(0.05, self._num(self.scale, 1.0))
        off = self._num(self.offset, 0.0)
        axes = self.fig.subplots(nrows, ncols, squeeze=False)
        for ax in axes.ravel():
            ax.set_visible(False)
        handles = None
        for ax, (grp, label, lam, _) in zip(axes.ravel(), lines):
            half = self.widths.get(label, DEFAULT_HALF_KMS)
            ax.set_visible(True)
            ys = []
            for k, sp in enumerate(spectra):
                d = line_panel_data(sp["w"], sp["f"], lam, half * scale, sp.get("norm", False))
                if d is None:
                    continue
                v, y = d
                color = f"C{sp.get('cid', k) % 10}"
                ax.plot(v, y + k * off, lw=0.8, color=color, label=sp["label"])
                ys.append(y[np.isfinite(y)] + k * off)
            ax.axvline(0, color="0.6", lw=0.6, ls=":")
            ax.axhline(1, color="0.8", lw=0.6)
            ax.set_title(label, fontsize=9, pad=3)
            ax.tick_params(labelsize=7, length=2)
            ax.grid(alpha=0.15)
            ax.set_xlim(-half * scale, half * scale)
            if self.mark.get():
                for name, v in neighbours(lam, half * scale):
                    ax.axvline(v, color="0.55", lw=0.5, ls="--", zorder=0)
                    ax.annotate(name, (v, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2),
                                textcoords="offset points", rotation=90, va="top", ha="left",
                                fontsize=6, color="0.3", clip_on=True,
                                bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.4))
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


class LineWidthsDialog(tk.Toplevel):
    """Edit the half-width (km/s) of every line panel; remembered between sessions."""

    def __init__(self, win: LinePreviewWindow):
        super().__init__(win)
        self.win = win
        self.title("Line panel widths")
        self.transient(win)
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.all = tk.StringVar(value=f"{DEFAULT_HALF_KMS:g}")
        ttk.Label(top, text="Set every line to ±").pack(side="left")
        ttk.Entry(top, textvariable=self.all, width=7).pack(side="left", padx=3)
        ttk.Label(top, text="km/s").pack(side="left")
        ttk.Button(top, text="Set all", command=self._set_all).pack(side="left", padx=8)
        ttk.Button(top, text=f"Reset (±{DEFAULT_HALF_KMS:g})",
                   command=lambda: (self.all.set(f"{DEFAULT_HALF_KMS:g}"), self._set_all())).pack(side="left")

        body = ttk.Frame(self, padding=(8, 0))
        body.pack(fill="both")
        self.vars: dict[str, tk.StringVar] = {}
        for gi, g in enumerate(GROUPS):
            box = ttk.LabelFrame(body, text=g + "  (± km/s)", padding=4)
            box.grid(row=gi // 4, column=gi % 4, sticky="nsew", padx=3, pady=3)
            for r, l in enumerate(x for x in LINES if x[0] == g):
                ttk.Label(box, text=l[1]).grid(row=r, column=0, sticky="w")
                v = tk.StringVar(value=f"{win.widths[l[1]]:g}")
                self.vars[l[1]] = v
                ttk.Entry(box, textvariable=v, width=7).grid(row=r, column=1, padx=(6, 0))

        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="Apply", command=self.apply).pack(side="left")
        ttk.Button(bar, text="Apply and close", command=lambda: self.apply() and self.destroy()).pack(
            side="left", padx=6)
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="right")

    def _set_all(self):
        for v in self.vars.values():
            v.set(self.all.get())

    def apply(self) -> bool:
        new = {}
        try:
            for k, v in self.vars.items():
                x = float(v.get())
                if not 20.0 <= x <= 50000.0:
                    raise ValueError(f"{k}: {x:g} km/s is outside 20-50000")
                new[k] = x
        except ValueError as e:
            messagebox.showerror("Line widths", f"Invalid width: {e}", parent=self)
            return False
        self.win.set_widths(new)
        return True

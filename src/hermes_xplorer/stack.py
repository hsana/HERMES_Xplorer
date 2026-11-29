#!/usr/bin/env python
"""Co-add several spectra (optionally aligned in velocity) and show a dynamic spectrum.

Alignment is relative: each spectrum is cross-correlated with the first one in a
chosen wavelength range and shifted so that its lines fall at the same wavelengths.
For a binary this removes nothing that matters physically, so use it for stars
whose lines do not move, or to compensate a residual offset between epochs.
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .lines import LINES, line_panel_data

C_KMS = 299792.458


# ----------------------------------------------------------------------------
# Algorithms (no GUI)
# ----------------------------------------------------------------------------
def measure_shift(w_ref, f_ref, w, f, lo, hi, max_kms=300.0, step=1.0):
    """Velocity (km/s) of spectrum (w, f) relative to the reference; positive = redshifted.

    Brute-force cross-correlation of the continuum-divided flux in [lo, hi], refined
    with a parabola around the peak.
    """
    sel = (w_ref >= lo) & (w_ref <= hi) & np.isfinite(f_ref)
    x, fr = w_ref[sel], f_ref[sel]
    if x.size < 50:
        return 0.0
    fr = fr / np.nanmedian(fr) - 1.0
    fr = fr - np.nanmean(fr)
    shifts = np.arange(-max_kms, max_kms + step, step)
    corr = np.empty(shifts.size)
    for k, s in enumerate(shifts):
        fi = np.interp(x * (1 + s / C_KMS), w, f)
        fi = fi / np.nanmedian(fi) - 1.0
        fi = fi - np.nanmean(fi)
        d = np.sqrt(np.nansum(fr * fr) * np.nansum(fi * fi))
        corr[k] = np.nansum(fr * fi) / d if d > 0 else -1
    k = int(np.argmax(corr))
    if 0 < k < len(shifts) - 1:
        den = corr[k - 1] - 2 * corr[k] + corr[k + 1]
        if den < 0:
            return float(shifts[k] + 0.5 * (corr[k - 1] - corr[k + 1]) / den * step)
    return float(shifts[k])


def apply_shift(w, f, s_kms, w_out):
    """Spectrum moved to rest relative to the reference, on the grid `w_out`."""
    return np.interp(w_out * (1 + s_kms / C_KMS), w, f, left=np.nan, right=np.nan)


def stack_spectra(spectra, align=False, align_range=(4400.0, 4600.0), weights="equal"):
    """Weighted mean of spectra on the first spectrum's wavelength grid.

    spectra: dicts with w, f, norm (already continuum-normalised?) and optional snr.
    Each spectrum is divided by its median first unless it is normalised.
    Returns dict: w, flux, aligned (list), shifts (km/s), weights, n.
    """
    if len(spectra) < 1:
        raise ValueError("no spectra to stack")
    ref = spectra[0]
    lo = max(float(np.nanmin(s["w"])) for s in spectra)
    hi = min(float(np.nanmax(s["w"])) for s in spectra)
    grid = ref["w"][(ref["w"] >= lo) & (ref["w"] <= hi)]
    flux = []
    for s in spectra:
        f = np.asarray(s["f"], float)
        flux.append(f if s.get("norm") else f / np.nanmedian(f))
    base = apply_shift(ref["w"], flux[0], 0.0, grid)
    shifts, aligned = [], []
    for s, f in zip(spectra, flux):
        sh = measure_shift(grid, base, s["w"], f, *align_range) if (align and s is not ref) else 0.0
        shifts.append(sh)
        aligned.append(apply_shift(s["w"], f, sh, grid))
    if weights == "snr":
        wt = np.array([float(s.get("snr") or np.nan) ** 2 for s in spectra])
        wt = np.where(np.isfinite(wt) & (wt > 0), wt, np.nanmedian(wt) if np.isfinite(wt).any() else 1.0)
    else:
        wt = np.ones(len(spectra))
    A = np.array(aligned)
    ok = np.isfinite(A)
    num = np.nansum(A * wt[:, None], axis=0)
    den = np.sum(ok * wt[:, None], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(den > 0, num / den, np.nan)
    return {"w": grid, "flux": mean, "aligned": aligned, "shifts": shifts, "weights": wt,
            "n": len(spectra)}


def dynamic_spectrum(grid, aligned, norm_flags, lam, half_kms, nv=400):
    """(v grid, 2-D array [spectrum, velocity]) around a line; NaN where not covered."""
    v = np.linspace(-half_kms, half_kms, nv)
    img = np.full((len(aligned), nv), np.nan)
    for i, (f, pre) in enumerate(zip(aligned, norm_flags)):
        d = line_panel_data(grid, f, lam, half_kms * 1.05, pre)
        if d is not None and d[0].size > 3:
            img[i] = np.interp(v, d[0], d[1], left=np.nan, right=np.nan)
    return v, img


def save_stack(out, wave, flux, header_from=None, info=""):
    """Write the stacked spectrum: FITS (log-wavelength WCS like the archive files) or text."""
    out = Path(out)
    if out.suffix.lower() == ".fits":
        from astropy.io import fits
        hdr = fits.getheader(header_from) if header_from else fits.Header()
        ok = np.isfinite(wave)
        step = float(np.median(np.diff(np.log(wave[ok]))))
        hdr["CTYPE1"], hdr["CRPIX1"] = "log(wavelength)", 1.0
        hdr["CRVAL1"], hdr["CDELT1"] = float(np.log(wave[0])), step
        hdr["HISTORY"] = f"Stacked with hermes_xplorer.stack: {info}"
        fits.PrimaryHDU(np.asarray(flux, dtype="f8"), header=hdr).writeto(out, overwrite=True)
    else:
        np.savetxt(out, np.column_stack([wave, flux]), fmt="%.5f %.6f",
                   header="wavelength_A flux  # " + info)


# ----------------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------------
class StackWindow(tk.Toplevel):
    """Co-added spectrum on top, dynamic spectrum around one line below."""

    def __init__(self, plotwin):
        super().__init__(plotwin)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        self.plotwin = plotwin
        self.spectra = plotwin.visible_spectra()
        self.result = None
        self.title(f"Stack / dynamic spectrum ({len(self.spectra)} spectra)")
        self.geometry("1150x850")

        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        self.align = tk.BooleanVar(value=False)
        self.lo, self.hi = tk.StringVar(value="4400"), tk.StringVar(value="4600")
        self.weights = tk.StringVar(value="equal")
        ttk.Checkbutton(bar, text="Align in velocity on", variable=self.align).pack(side="left")
        for var in (self.lo, self.hi):
            ttk.Entry(bar, textvariable=var, width=6).pack(side="left", padx=2)
        ttk.Label(bar, text="Å    weights").pack(side="left", padx=(2, 4))
        ttk.Combobox(bar, textvariable=self.weights, values=("equal", "snr"), width=6,
                     state="readonly").pack(side="left")
        bar2 = ttk.Frame(self, padding=(4, 0, 4, 4))
        bar2.pack(fill="x")
        self.line = tk.StringVar(value="Hβ 4861")
        self.half = tk.StringVar(value="1500")
        ttk.Label(bar2, text="Dynamic spectrum line").pack(side="left")
        ttk.Combobox(bar2, textvariable=self.line, values=[l[1] for l in LINES], width=14,
                     state="readonly").pack(side="left", padx=4)
        ttk.Label(bar2, text="± km/s").pack(side="left")
        ttk.Entry(bar2, textvariable=self.half, width=6).pack(side="left", padx=4)
        ttk.Button(bar2, text="Update", command=self.redraw).pack(side="left", padx=8)
        ttk.Button(bar2, text="Save stacked spectrum…", command=self.save_stacked).pack(side="left")
        ttk.Button(bar2, text="Save figure…", command=self.save_figure).pack(side="left", padx=6)
        self.status = tk.StringVar()
        ttk.Label(bar2, textvariable=self.status).pack(side="left", padx=10)

        self.fig = Figure(figsize=(11, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, self).update()
        self.redraw()

    def _float(self, var, default):
        try:
            return float(var.get())
        except ValueError:
            return default

    def redraw(self):
        self.spectra = self.plotwin.visible_spectra()       # follows "Select spectra…"
        self.title(f"Stack / dynamic spectrum ({len(self.spectra)} spectra)")
        if len(self.spectra) < 1:
            messagebox.showinfo("Stack", "No spectrum is selected for display.", parent=self)
            return
        try:
            rng = (self._float(self.lo, 4400.0), self._float(self.hi, 4600.0))
            self.status.set("Working…")
            self.update_idletasks()
            res = stack_spectra(self.spectra, self.align.get(), rng, self.weights.get())
        except Exception as e:
            messagebox.showerror("Stack", str(e), parent=self)
            return
        self.result = res
        w, flux = res["w"], res["flux"]
        self.fig.clear()
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 1.5], hspace=0.35,
                                   left=0.24, right=0.93, top=0.95, bottom=0.08)
        a1 = self.fig.add_subplot(gs[0])
        for f in res["aligned"]:
            a1.plot(w, f, lw=0.3, color="0.65", alpha=0.5)
        a1.plot(w, flux, lw=0.6, color="k", label=f"stack of {res['n']}")
        fin = flux[np.isfinite(flux)]
        if fin.size:
            y0, y1 = np.percentile(fin, [0.5, 99.8])
            a1.set_ylim(y0 - 0.05 * (y1 - y0), y1 + 0.08 * (y1 - y0))
        a1.set_xlabel("Wavelength (Å)")
        a1.set_ylabel("Flux")
        sh = res["shifts"]
        a1.set_title("Stacked spectrum" + (f"  (velocity shifts {min(sh):+.1f} … {max(sh):+.1f} km/s)"
                                          if self.align.get() else ""), fontsize=10)
        a1.legend(loc="upper right", fontsize=8)

        a2 = self.fig.add_subplot(gs[1])
        name = self.line.get()
        lam = next(l[2] for l in LINES if l[1] == name)
        half = max(100.0, self._float(self.half, 1500.0))
        order = sorted(range(len(self.spectra)),
                       key=lambda i: (self.spectra[i].get("bjd") is None, self.spectra[i].get("bjd") or i))
        v, img = dynamic_spectrum(w, [res["aligned"][i] for i in order],
                                  [self.spectra[i].get("norm", False) for i in order], lam, half)
        fin = img[np.isfinite(img)]
        if fin.size:
            lo, hi = np.percentile(fin, [1, 99.5])
            im = a2.imshow(img, aspect="auto", origin="upper", cmap="gray", vmin=lo, vmax=hi,
                           extent=[v[0], v[-1], len(order) - 0.5, -0.5], interpolation="nearest")
            self.fig.colorbar(im, ax=a2, fraction=0.025, pad=0.01, label="normalised flux")
        step = max(1, len(order) // 25)
        a2.set_yticks(range(0, len(order), step))
        a2.set_yticklabels([self.spectra[order[i]]["label"][:34] for i in range(0, len(order), step)],
                           fontsize=6)
        a2.axvline(0, color="tab:red", lw=0.6, ls=":")
        a2.set_xlabel(f"v from {name} (km/s)")
        a2.set_title("Dynamic spectrum (ordered by BJD; equal row heights)", fontsize=10)
        self.canvas.draw()
        n_raw = sum(1 for s in self.spectra if not s.get("norm"))
        self.status.set(f"{res['n']} spectra stacked" + (
            f" · {n_raw} not continuum-normalised (only divided by their median): normalise them "
            "first for a clean stack" if n_raw else ""))

    def save_stacked(self):
        if not self.result:
            return
        first = self.spectra[0].get("path")
        f = filedialog.asksaveasfilename(initialfile="stacked.fits", defaultextension=".fits", parent=self,
                                         filetypes=[("FITS", "*.fits"), ("Text", "*.txt *.dat")])
        if f:
            labels = ", ".join(s["label"].split()[0] for s in self.spectra)[:200]
            save_stack(f, self.result["w"], self.result["flux"], first,
                       f"{self.result['n']} spectra ({labels}); align={self.align.get()}; "
                       f"weights={self.weights.get()}")

    def save_figure(self):
        f = filedialog.asksaveasfilename(initialfile="stack_dynamic.png", defaultextension=".png",
                                         parent=self, filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"),
                                                                 ("SVG", "*.svg")])
        if f:
            self.fig.savefig(f, dpi=200)

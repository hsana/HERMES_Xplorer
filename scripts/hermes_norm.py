#!/usr/bin/env python
"""Continuum normalisation of HERMES spectra: algorithms and an interactive window.

The continuum is a smooth curve through "anchor" points. Anchors can be found
automatically (iterative, clipping absorption lines) and then edited by hand:
left click adds an anchor, right click removes the nearest one.
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

KINDS = ("pchip", "spline", "linear")


# ----------------------------------------------------------------------------
# Algorithms (no GUI)
# ----------------------------------------------------------------------------
def continuum_from_anchors(wave, anchors, kind="pchip"):
    """Continuum evaluated on `wave` from a list of (wavelength, flux) anchors.

    Outside the first/last anchor the continuum is held constant, so a cubic
    cannot run away at the edges.
    """
    wave = np.asarray(wave, float)
    if len(anchors) == 0:
        return np.full(wave.shape, np.nan)
    x, y = (np.array(v, float) for v in zip(*sorted(anchors)))
    if len(x) == 1:
        return np.full(wave.shape, y[0])
    inside = (wave >= x[0]) & (wave <= x[-1])
    c = np.where(wave < x[0], y[0], y[-1])
    if kind == "linear" or len(x) == 2:
        c[inside] = np.interp(wave[inside], x, y)
    elif kind == "spline":
        from scipy.interpolate import CubicSpline
        c[inside] = CubicSpline(x, y, bc_type="natural")(wave[inside])
    else:
        from scipy.interpolate import PchipInterpolator
        c[inside] = PchipInterpolator(x, y)(wave[inside])
    return c


def _adaptive_edges(w, fs, window, min_window=10.0, max_change=0.25):
    """Window edges of width `window`, split in halves where the flux changes fast
    (steep blue end of the spectrum), down to `min_window` Angstrom."""
    def level(a, b):
        sel = (w >= a) & (w < b)
        return np.percentile(fs[sel], 85) if sel.sum() > 10 else None

    out = []

    def split(a, b):
        la, lb = level(a, (a + b) / 2), level((a + b) / 2, b)
        if b - a > 2 * min_window and la and lb and abs(la - lb) / max(la, lb) > max_change:
            split(a, (a + b) / 2)
            split((a + b) / 2, b)
        else:
            out.append(a)

    for a in np.arange(w.min(), w.max(), window):
        split(a, a + window)
    out.append(w.max() + 1e-6)
    return np.array(out)


def auto_anchors(wave, flux, window=80.0, percentile=85.0, niter=6,
                 lo_sigma=1.5, hi_sigma=3.0, kind="pchip", smooth=31):
    """Anchors from an iterative upper-envelope fit.

    The spectrum is cut in windows of `window` Angstrom. Each window starts with
    a high percentile of the smoothed flux. Then, `niter` times: build the
    continuum, reject pixels that lie more than `lo_sigma` below it
    (absorption lines) or `hi_sigma` above it (cosmics, emission), and
    re-estimate each anchor as the median of the surviving pixels.
    """
    from scipy.ndimage import median_filter
    wave = np.asarray(wave, float)
    flux = np.asarray(flux, float)
    ok = np.isfinite(wave) & np.isfinite(flux)
    w, f = wave[ok], flux[ok]
    if w.size < 100:
        return []
    fs = median_filter(f, size=smooth, mode="nearest")
    edges = _adaptive_edges(w, fs, window)
    idx = np.digitize(w, edges) - 1
    groups = [np.where(idx == k)[0] for k in range(len(edges))]
    groups = [g for g in groups if g.size >= 20]
    keep = np.ones(w.size, bool)

    prev: dict[int, tuple[float, float]] = {}

    def make(first):
        """One anchor per window; a window whose pixels were all rejected keeps its old anchor."""
        for gi, g in enumerate(groups):
            sel = g[keep[g]]
            if sel.size < 10:
                continue
            y = np.percentile(fs[sel], percentile) if first else np.median(fs[sel])
            prev[gi] = (float(np.median(w[sel])), float(y))
        return [prev[k] for k in sorted(prev)]

    anchors = make(True)
    for _ in range(niter):
        if len(anchors) < 2:
            break
        c = continuum_from_anchors(w, anchors, kind)
        r = fs / c - 1.0
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) or 1e-3
        keep = (r > -lo_sigma * s) & (r < hi_sigma * s)
        anchors = make(False)
    return anchors


def normalise(wave, flux, anchors, kind="pchip"):
    """flux / continuum (NaN where the continuum is not positive)."""
    c = continuum_from_anchors(wave, anchors, kind)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, flux / c, np.nan), c


# ----------------------------------------------------------------------------
# Interactive window
# ----------------------------------------------------------------------------
class NormalizeWindow(tk.Toplevel):
    """Edit the continuum of one spectrum.

    apply_cb(norm_flux, label, path) is called by "Apply to plot". In batch mode
    (`batch` = progress text such as "3/40") the window offers Accept / Skip /
    Blind-for-the-rest / Stop instead, and leaves its choice in `self.result`.
    """

    def __init__(self, master, label, w, f, path=None, apply_cb=None, batch=None, params=None,
                 on_finish=None):
        super().__init__(master)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        self.apply_cb, self.batch, self.result, self.on_finish = apply_cb, batch, None, on_finish
        self.label, self.w, self.f, self.path = label, w, f, path
        self.title(f"Normalise: {label}" + (f"   [{batch}]" if batch else ""))
        self.geometry("1100x760")
        self.anchors: list[tuple[float, float]] = []
        self.history: list[list] = []
        params = params or {}
        self.norm = None

        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        self.window = tk.StringVar(value=str(params.get("window", 80)))
        self.pct = tk.StringVar(value=str(params.get("percentile", 85)))
        self.kind = tk.StringVar(value=params.get("kind", "pchip"))
        for lab, var in (("window (Å)", self.window), ("percentile", self.pct)):
            ttk.Label(bar, text=lab).pack(side="left", padx=(6, 2))
            ttk.Entry(bar, textvariable=var, width=6).pack(side="left")
        ttk.Label(bar, text="curve").pack(side="left", padx=(8, 2))
        cb = ttk.Combobox(bar, textvariable=self.kind, values=KINDS, width=8, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._update())
        ttk.Button(bar, text="Auto anchors", command=self.auto).pack(side="left", padx=8)
        ttk.Button(bar, text="Undo", command=self.undo).pack(side="left")
        ttk.Button(bar, text="Clear anchors", command=self.clear).pack(side="left", padx=4)

        bar2 = ttk.Frame(self, padding=(4, 0))
        bar2.pack(fill="x")
        if self.batch:
            for text, res in (("Accept && save", "accept"), ("Skip", "skip"),
                              ("Accept && go blind for the rest", "blind"), ("Stop batch", "stop")):
                ttk.Button(bar2, text=text.replace("&&", "&"),
                           command=lambda r=res: self._finish(r)).pack(side="left", padx=3)
            self.protocol("WM_DELETE_WINDOW", lambda: self._finish("stop"))
        else:
            ttk.Button(bar2, text="Apply to plot", command=self.apply).pack(side="left", padx=4)
            ttk.Button(bar2, text="Save normalised…", command=self.save).pack(side="left")
        ttk.Button(bar2, text="Save diagnostic plot…", command=self.save_diagnostic).pack(side="left", padx=4)
        ttk.Label(bar2, text="Left click: add anchor · Right click: remove nearest · "
                             "(deactivate the zoom/pan tool first)").pack(side="left", padx=12)

        self.fig = Figure(figsize=(10, 6.5))
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212, sharex=self.ax1)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self)
        self.toolbar.update()

        self.ax1.plot(self.w, self.f, lw=0.5, color="0.25")
        (self.cont_line,) = self.ax1.plot([], [], color="tab:red", lw=1.2)
        (self.anchor_pts,) = self.ax1.plot([], [], "o", color="tab:red", mfc="none", ms=7)
        (self.norm_line,) = self.ax2.plot([], [], lw=0.5, color="tab:blue")
        self.ax2.axhline(1.0, color="tab:red", lw=0.8, ls="--")
        self.ax1.set_ylabel("Flux")
        self.ax2.set_ylabel("Normalised")
        self.ax2.set_xlabel("Wavelength (Å)")
        fin = self.f[np.isfinite(self.f)]
        y0, y1 = np.percentile(fin, [0.5, 99.8])
        self.ax1.set_ylim(y0 - 0.05 * (y1 - y0), y1 + 0.05 * (y1 - y0))
        self.ax1.set_xlim(np.nanmin(self.w), np.nanmax(self.w))
        self.ax2.set_ylim(0, 1.3)
        self.fig.tight_layout()
        self.canvas.mpl_connect("button_press_event", self._click)
        self.auto()

    # -- editing ------------------------------------------------------------
    def _push(self):
        self.history.append(list(self.anchors))

    def undo(self):
        if self.history:
            self.anchors = self.history.pop()
            self._update()

    def clear(self):
        self._push()
        self.anchors = []
        self._update()

    def auto(self):
        try:
            win, pct = float(self.window.get()), float(self.pct.get())
        except ValueError:
            messagebox.showerror("Normalise", "Window and percentile must be numbers.")
            return
        self._push()
        self.anchors = auto_anchors(self.w, self.f, window=win, percentile=pct, kind=self.kind.get())
        self._update()

    def _click(self, ev):
        if ev.inaxes not in (self.ax1, self.ax2) or self.toolbar.mode != "" or ev.xdata is None:
            return
        self._push()
        if ev.button == 1:
            y = ev.ydata
            if ev.inaxes is self.ax2:                    # clicked on the normalised panel
                y = float(np.interp(ev.xdata, *self._cont_xy())) * ev.ydata if self.anchors else ev.ydata
            self.anchors.append((float(ev.xdata), float(y)))
        elif ev.button == 3 and self.anchors:
            span = np.ptp(self.w) or 1.0
            k = int(np.argmin([abs(a[0] - ev.xdata) / span for a in self.anchors]))
            del self.anchors[k]
        self._update()

    def _cont_xy(self):
        c = continuum_from_anchors(self.w, self.anchors, self.kind.get())
        return self.w, c

    def _update(self):
        if len(self.anchors) >= 2:
            nf, c = normalise(self.w, self.f, self.anchors, self.kind.get())
            self.cont_line.set_data(self.w, c)
            self.norm_line.set_data(self.w, nf)
            self.norm = nf
        else:
            self.cont_line.set_data([], [])
            self.norm_line.set_data([], [])
            self.norm = None
        a = sorted(self.anchors)
        self.anchor_pts.set_data([p[0] for p in a], [p[1] for p in a])
        self.canvas.draw_idle()

    # -- output ---------------------------------------------------------------
    def apply(self):
        if self.norm is None:
            messagebox.showinfo("Normalise", "Place at least two anchors first.", parent=self)
            return
        if self.apply_cb:
            self.apply_cb(self.norm, f"{self.label} (norm)", self.path)

    def _finish(self, result):
        if result in ("accept", "blind") and self.norm is None:
            messagebox.showinfo("Normalise", "Place at least two anchors first.", parent=self)
            return
        self.result = result
        self.destroy()
        if self.on_finish:
            self.on_finish(self)

    def save_diagnostic(self):
        initial = (Path(self.path).stem + "_norm_diagnostic") if self.path else "norm_diagnostic"
        f = filedialog.asksaveasfilename(initialfile=initial, defaultextension=".png", parent=self,
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if f:
            self.fig.savefig(f, dpi=200)

    def save(self):
        if self.norm is None:
            messagebox.showinfo("Normalise", "Place at least two anchors first.")
            return
        initial = (Path(self.path).stem + "_norm") if self.path else "spectrum_norm"
        f = filedialog.asksaveasfilename(initialfile=initial, defaultextension=".fits",
                                         filetypes=[("FITS", "*.fits"), ("Text", "*.txt *.dat")])
        if not f:
            return
        save_normalised(f, self.w, self.norm, self.path, self.anchors, self.kind.get())


def quality_metrics(wave, nflux, window=(5400.0, 5600.0)):
    """Median and robust scatter of the normalised flux in a line-poor region."""
    sel = (wave >= window[0]) & (wave <= window[1]) & np.isfinite(nflux)
    if sel.sum() < 50:
        sel = np.isfinite(nflux)
    y = nflux[sel]
    med = float(np.median(y))
    return {"median_cont": med, "rms_cont": float(1.4826 * np.median(np.abs(y - med)))}


def diagnostic_figure(wave, flux, nflux, cont, anchors, title=""):
    """Static figure: flux + continuum + anchors above, normalised spectrum below."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 6.5))
    FigureCanvasAgg(fig)
    a1 = fig.add_subplot(211)
    a2 = fig.add_subplot(212, sharex=a1)
    a1.plot(wave, flux, lw=0.4, color="0.25")
    a1.plot(wave, cont, color="tab:red", lw=1.1)
    if len(anchors):
        a = sorted(anchors)
        a1.plot([p[0] for p in a], [p[1] for p in a], "o", color="tab:red", mfc="none", ms=5)
    fin = flux[np.isfinite(flux)]
    y0, y1 = np.percentile(fin, [0.5, 99.8])
    a1.set_ylim(y0 - 0.05 * (y1 - y0), y1 + 0.05 * (y1 - y0))
    a2.plot(wave, nflux, lw=0.4, color="tab:blue")
    a2.axhline(1.0, color="tab:red", lw=0.8, ls="--")
    a2.set_ylim(0, 1.3)
    a2.set_xlim(np.nanmin(wave), np.nanmax(wave))
    a1.set_ylabel("Flux")
    a2.set_ylabel("Normalised")
    a2.set_xlabel("Wavelength (Å)")
    q = quality_metrics(wave, nflux)
    a1.set_title(f"{title}   continuum median {q['median_cont']:.3f}, rms {q['rms_cont']:.3f}", fontsize=10)
    fig.tight_layout()
    return fig


def save_normalised(out, wave, nflux, src_path=None, anchors=(), kind="pchip"):
    """.fits keeps the header (and WCS) of the source file; anything else is 2-column text."""
    out = Path(out)
    if out.suffix.lower() == ".fits" and src_path:
        from astropy.io import fits
        with fits.open(src_path) as h:
            hdr = h[0].header.copy()
        hdr["HISTORY"] = f"Continuum-normalised with hermes_norm ({kind}, {len(anchors)} anchors)"
        fits.PrimaryHDU(np.asarray(nflux, dtype="f8"), header=hdr).writeto(out, overwrite=True)
    else:
        np.savetxt(out.with_suffix(".txt") if out.suffix.lower() == ".fits" else out,
                   np.column_stack([wave, nflux]), fmt="%.5f %.6f",
                   header="wavelength_A normalised_flux")


# ----------------------------------------------------------------------------
# Batch normalisation
# ----------------------------------------------------------------------------
def batch_paths(row, outdir):
    """(normalised FITS, diagnostic PNG) paths for an observation row."""
    import hermes_archive as ha
    lp = ha._local_path(row)
    stem = lp.stem if lp is not None else ha.product_paths(row, "merged")[0].stem
    d = Path(outdir).expanduser() / row["query"] / "normalised"
    return d / f"{stem}_norm.fits", d / "diagnostics" / f"{stem}_norm.png"


def normalise_and_save(row, path, w, f, anchors, kind, outdir, save_diag=True):
    """Write the normalised FITS (+ diagnostic PNG); returns a summary dict."""
    nf, c = normalise(w, f, anchors, kind)
    fits_out, png_out = batch_paths(row, outdir)
    fits_out.parent.mkdir(parents=True, exist_ok=True)
    save_normalised(fits_out, w, nf, path, anchors, kind)
    if save_diag:
        png_out.parent.mkdir(parents=True, exist_ok=True)
        fig = diagnostic_figure(w, f, nf, c, anchors, f"{row['unseq']} {row['object']} {str(row['date-avg'])[:10]}")
        fig.savefig(png_out, dpi=110)
    q = quality_metrics(w, nf)
    return {"query": row["query"], "unseq": int(row["unseq"]), "object": row["object"],
            "n_anchors": len(anchors), "kind": kind, **q,
            "flag": "check" if abs(q["median_cont"] - 1) > 0.02 else "", "file": fits_out.name}


class BatchNormalizeDialog(tk.Toplevel):
    """Normalise many spectra one after the other.

    Blind: automatic anchors, everything saved without looking (diagnostic plots
    are saved so the result can be checked afterwards).
    Visual: each spectrum opens in the normalisation window for review: accept,
    edit the anchors first, skip, go blind for the rest, or stop.
    """

    def __init__(self, master, rows: list, outdir, local_dir=None):
        super().__init__(master)
        import queue
        self.title("Batch normalisation")
        self.geometry("720x560")
        self.rows, self.outdir, self.local_dir = rows, str(outdir), local_dir
        self.q: queue.Queue = queue.Queue()
        self.summary: list[dict] = []
        self.running = False
        self.cancel = False

        f = ttk.Frame(self, padding=10)
        f.pack(fill="x")
        ttk.Label(f, text=f"{len(rows)} observation(s) → {self.outdir}/<query>/normalised/").grid(
            row=0, column=0, columnspan=6, sticky="w", pady=(0, 6))
        self.mode = tk.StringVar(value="visual")
        ttk.Radiobutton(f, text="Visual confirmation (review each spectrum)", variable=self.mode,
                        value="visual").grid(row=1, column=0, columnspan=6, sticky="w")
        ttk.Radiobutton(f, text="Blind (automatic, save everything)", variable=self.mode,
                        value="blind").grid(row=2, column=0, columnspan=6, sticky="w")
        self.window = tk.StringVar(value="80")
        self.pct = tk.StringVar(value="85")
        self.kind = tk.StringVar(value="pchip")
        ttk.Label(f, text="window (Å)").grid(row=3, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(f, textvariable=self.window, width=6).grid(row=3, column=1, pady=(8, 0))
        ttk.Label(f, text="percentile").grid(row=3, column=2, sticky="e", pady=(8, 0))
        ttk.Entry(f, textvariable=self.pct, width=6).grid(row=3, column=3, pady=(8, 0))
        ttk.Label(f, text="curve").grid(row=3, column=4, sticky="e", pady=(8, 0))
        ttk.Combobox(f, textvariable=self.kind, values=KINDS, width=8, state="readonly").grid(
            row=3, column=5, pady=(8, 0))
        self.diag = tk.BooleanVar(value=True)
        self.skip_existing = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Save diagnostic plots (PNG)", variable=self.diag).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Checkbutton(f, text="Skip files already normalised", variable=self.skip_existing).grid(
            row=4, column=3, columnspan=3, sticky="w", pady=(8, 0))

        bar = ttk.Frame(self, padding=(10, 0))
        bar.pack(fill="x")
        self.b_start = ttk.Button(bar, text="Start", command=self.start)
        self.b_start.pack(side="left")
        self.b_cancel = ttk.Button(bar, text="Cancel run", command=self._cancel, state="disabled")
        self.b_cancel.pack(side="left", padx=6)
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="right")
        self.prog = ttk.Progressbar(self, maximum=max(1, len(rows)))
        self.prog.pack(fill="x", padx=10, pady=8)
        self.log = tk.Text(self, height=14, state="disabled", bg="#f4f4f4")
        self.log.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.after(150, self._poll)

    # -- helpers --------------------------------------------------------------
    def _say(self, s):
        self.log.configure(state="normal")
        self.log.insert("end", s + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _params(self):
        return {"window": float(self.window.get()), "percentile": float(self.pct.get()),
                "kind": self.kind.get()}

    def _cancel(self):
        self.cancel = True
        self._say("Cancelling after the current spectrum…")

    def _load(self, row):
        """(path, w, f, skip_reason)"""
        import hermes_archive as ha
        fits_out, _ = batch_paths(row, self.outdir)
        if self.do_skip and fits_out.is_file():
            return None, None, None, "already normalised"
        path = ha.find_spectrum(row, self.local_dir)
        if path is None:
            return None, None, None, "no reduced spectrum"
        w, f, _ = ha.read_spectrum(path)
        return path, w, f, None

    def _record(self, row, rec):
        self.summary.append(rec)
        self._say(f"{row['unseq']} {row['object']}: {rec['n_anchors']} anchors, continuum "
                  f"{rec['median_cont']:.3f}, rms {rec['rms_cont']:.3f}" +
                  ("  <-- check" if rec["flag"] else ""))

    # -- run ------------------------------------------------------------------
    def start(self):
        try:
            self.p = self._params()
        except ValueError:
            messagebox.showerror("Batch", "Window and percentile must be numbers.", parent=self)
            return
        self.do_diag, self.do_skip = self.diag.get(), self.skip_existing.get()  # worker threads must not touch Tk
        self.running, self.cancel = True, False
        self.b_start.configure(state="disabled")
        self.b_cancel.configure(state="normal")
        self.prog.configure(value=0)
        self.summary.clear()
        if self.mode.get() == "blind":
            self._start_blind(0)
        else:
            self._visual()

    def _start_blind(self, first):
        import threading
        threading.Thread(target=self._blind_work, args=(first,), daemon=True).start()

    def _blind_work(self, first):
        for i in range(first, len(self.rows)):
            if self.cancel:
                break
            row = self.rows[i]
            try:
                path, w, f, why = self._load(row)
                if why:
                    self.q.put(("say", f"{row['unseq']} {row['object']}: skipped ({why})"))
                else:
                    anchors = auto_anchors(w, f, window=self.p["window"],
                                           percentile=self.p["percentile"], kind=self.p["kind"])
                    if len(anchors) < 2:
                        raise ValueError("could not place anchors")
                    rec = normalise_and_save(row, path, w, f, anchors, self.p["kind"],
                                             self.outdir, self.do_diag)
                    self.q.put(("rec", (row, rec)))
            except Exception as e:
                self.q.put(("say", f"{row['unseq']} {row['object']}: ERROR {e}"))
            self.q.put(("prog", i + 1))
        self.q.put(("done", None))

    def _visual(self):
        """Review the spectra one at a time. Event-driven (no nested event loop): each
        window calls back when it is closed and the next one is opened from there."""
        self._open_next(0)

    def _open_next(self, i):
        try:
            while i < len(self.rows) and not self.cancel:
                row = self.rows[i]
                self.prog.configure(value=i)
                try:
                    path, w, f, why = self._load(row)
                except Exception as e:
                    self._say(f"{row['unseq']}: ERROR {e}")
                    i += 1
                    continue
                if why:
                    self._say(f"{row['unseq']} {row['object']}: skipped ({why})")
                    i += 1
                    continue
                label = f"{row['unseq']} {row['object']} {str(row['date-avg'])[:10]}"
                self._current = (i, row, path, w, f)
                win = NormalizeWindow(self, label, w, f, path,
                                      batch=f"{i + 1}/{len(self.rows)}", params=self.p,
                                      on_finish=self._window_closed)
                win.lift()
                win.focus_force()
                return
            self._done()
        except Exception:
            import traceback
            self._say("ERROR while opening the next spectrum:\n" + traceback.format_exc())
            self._done()

    def _window_closed(self, win):
        i, row, path, w, f = self._current
        res = win.result or "stop"
        try:
            if res in ("accept", "blind"):
                rec = normalise_and_save(row, path, w, f, win.anchors, win.kind.get(),
                                         self.outdir, self.do_diag)
                self._record(row, rec)
            elif res == "skip":
                self._say(f"{row['unseq']} {row['object']}: skipped by you")
        except Exception as e:
            self._say(f"{row['unseq']}: ERROR {e}")
        if res == "blind":
            self._say("Going blind for the remaining spectra…")
            self.prog.configure(value=i + 1)
            self._start_blind(i + 1)
        elif res == "stop":
            self._say("Stopped.")
            self._done()
        else:
            self.after(50, lambda: self._open_next(i + 1))

    def _poll(self):
        import queue
        try:
            while True:
                kind, p = self.q.get_nowait()
                if kind == "say":
                    self._say(p)
                elif kind == "rec":
                    self._record(*p)
                elif kind == "prog":
                    self.prog.configure(value=p)
                elif kind == "done":
                    self._done()
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(150, self._poll)

    def _done(self):
        import pandas as pd
        self.running = False
        self.b_start.configure(state="normal")
        self.b_cancel.configure(state="disabled")
        self.prog.configure(value=len(self.rows))
        for query in {r["query"] for r in self.summary}:
            d = Path(self.outdir).expanduser() / query / "normalised"
            new = pd.DataFrame([r for r in self.summary if r["query"] == query])
            f = d / "normalisation_summary.csv"
            if f.is_file():
                old = pd.read_csv(f)
                new = pd.concat([old[~old["unseq"].isin(new["unseq"])], new])
            new.sort_values("unseq").to_csv(f, index=False)
        n = len(self.summary)
        flagged = sum(1 for r in self.summary if r["flag"])
        self._say(f"Done: {n} normalised, {flagged} flagged 'check' (continuum median off by >2%). "
                  "Summary: <query>/normalised/normalisation_summary.csv")

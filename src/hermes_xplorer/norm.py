#!/usr/bin/env python
"""Continuum normalisation of HERMES spectra: algorithms and an interactive window.

The continuum is a smooth curve through "anchor" points. Anchors can be found
automatically (iterative, clipping absorption lines, skipping masked regions such
as telluric bands and Balmer lines) and then edited by hand: left click adds an
anchor, right click removes the nearest one, and ranges can be masked by dragging.
A continuum can be saved as a small JSON "template" and reused on other spectra.
"""
from __future__ import annotations

import datetime as dt
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from . import __version__

KINDS = ("pchip", "spline", "linear")

# Regions the continuum fit should not follow (air wavelengths, Angstrom)
TELLURIC_BANDS = [(6270.0, 6330.0), (6860.0, 6945.0), (7160.0, 7350.0),
                  (7590.0, 7700.0), (8100.0, 8370.0), (8900.0, 9010.0)]
BALMER_CENTRES = [(6562.80, 60.0), (4861.33, 45.0), (4340.47, 40.0), (4101.74, 35.0),
                  (3970.07, 30.0)]                       # (centre, half-width)
BALMER_MASKS = [(c - h, c + h) for c, h in BALMER_CENTRES]

DEFAULT_PARAMS = {"window": 80.0, "percentile": 85.0, "kind": "pchip", "blue_window": 25.0,
                  "telluric": True, "balmer": True, "user_masks": [], "template_x": None}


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


def mask_ranges(params) -> list[tuple[float, float]]:
    """All (lo, hi) ranges to avoid, from the telluric/Balmer switches and user masks."""
    out = []
    if params.get("telluric"):
        out += TELLURIC_BANDS
    if params.get("balmer"):
        out += BALMER_MASKS
    out += [tuple(m) for m in params.get("user_masks", [])]
    return out


def pixel_mask(wave, ranges) -> np.ndarray:
    """True where `wave` falls inside any (lo, hi) range."""
    m = np.zeros(np.shape(wave), bool)
    for lo, hi in ranges or []:
        m |= (wave >= lo) & (wave <= hi)
    return m


def _adaptive_edges(w, fs, window, min_window=10.0, max_change=0.25,
                    blue_window=None, blue_cut=4300.0):
    """Window edges of width `window` (`blue_window` below `blue_cut`), split in halves
    where the flux changes fast (steep blue end), down to `min_window` Angstrom."""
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

    a = w.min()
    while a < w.max():
        step = blue_window if (blue_window and a < blue_cut) else window
        split(a, a + step)
        a += step
    out.append(w.max() + 1e-6)
    return np.array(out)


def _prep(wave, flux, smooth):
    from scipy.ndimage import median_filter
    wave = np.asarray(wave, float)
    flux = np.asarray(flux, float)
    ok = np.isfinite(wave) & np.isfinite(flux)
    w, f = wave[ok], flux[ok]
    if w.size < 100:
        return None
    return w, f, median_filter(f, size=smooth, mode="nearest")


def auto_anchors(wave, flux, window=80.0, percentile=85.0, niter=6,
                 lo_sigma=1.5, hi_sigma=3.0, kind="pchip", smooth=31,
                 masks=None, blue_window=25.0, blue_cut=4300.0):
    """Anchors from an iterative upper-envelope fit.

    The spectrum is cut in windows of `window` Angstrom (`blue_window` below
    `blue_cut`, where the signal changes fast). Each window starts with a high
    percentile of the smoothed flux. Then, `niter` times: build the continuum,
    reject pixels that lie more than `lo_sigma` below it (absorption lines) or
    `hi_sigma` above it (cosmics, emission), and re-estimate each anchor as the
    median of the surviving pixels. Pixels inside `masks` (list of (lo, hi)) are
    never used, so no anchor sits on a telluric band or a Balmer line.
    """
    pre = _prep(wave, flux, smooth)
    if pre is None:
        return []
    w, f, fs = pre
    masked = pixel_mask(w, masks)
    edges = _adaptive_edges(w, fs, window, blue_window=blue_window, blue_cut=blue_cut)
    idx = np.digitize(w, edges) - 1
    groups = [np.where(idx == k)[0] for k in range(len(edges))]
    groups = [g for g in groups if g.size >= 20]
    keep = ~masked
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
        keep = (r > -lo_sigma * s) & (r < hi_sigma * s) & ~masked
        anchors = make(False)
    return anchors


def anchors_from_positions(wave, flux, xs, masks=None, halfwidth=None, percentile=85.0,
                           niter=4, lo_sigma=1.5, hi_sigma=3.0, kind="pchip", smooth=31):
    """Re-estimate the flux level of anchors placed at known wavelengths `xs`.

    Used to reuse a continuum template on another spectrum of the same kind: the
    positions are kept, the levels are measured again (robustly, away from lines).
    """
    pre = _prep(wave, flux, smooth)
    xs = sorted(float(x) for x in xs)
    if pre is None or len(xs) < 2:
        return []
    w, f, fs = pre
    masked = pixel_mask(w, masks)
    hw = halfwidth or max(5.0, float(np.median(np.diff(xs))) / 2)
    groups = [np.where((np.abs(w - x) <= hw) & ~masked)[0] for x in xs]
    keep = ~masked
    anchors = []
    for x, g in zip(xs, groups):
        if g.size >= 10:
            anchors.append((x, float(np.percentile(fs[g], percentile))))
    for _ in range(niter):
        if len(anchors) < 2:
            break
        c = continuum_from_anchors(w, anchors, kind)
        r = fs / c - 1.0
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) or 1e-3
        keep = (r > -lo_sigma * s) & (r < hi_sigma * s) & ~masked
        anchors = []
        for x, g in zip(xs, groups):
            sel = g[keep[g]]
            if sel.size >= 10:
                anchors.append((x, float(np.median(fs[sel]))))
    return anchors


def compute_anchors(wave, flux, params):
    """Anchors for one spectrum from a params dict (see DEFAULT_PARAMS)."""
    p = {**DEFAULT_PARAMS, **params}
    masks = mask_ranges(p)
    if p.get("template_x"):
        return anchors_from_positions(wave, flux, p["template_x"], masks=masks,
                                      percentile=float(p["percentile"]), kind=p["kind"])
    return auto_anchors(wave, flux, window=float(p["window"]), percentile=float(p["percentile"]),
                        kind=p["kind"], masks=masks, blue_window=float(p["blue_window"]))


def normalise(wave, flux, anchors, kind="pchip"):
    """flux / continuum (NaN where the continuum is not positive)."""
    c = continuum_from_anchors(wave, anchors, kind)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, flux / c, np.nan), c


# ----------------------------------------------------------------------------
# Continuum templates / provenance (JSON next to each normalised file)
# ----------------------------------------------------------------------------
def sidecar_path(fits_path) -> Path:
    return Path(fits_path).with_suffix(".json")


def save_sidecar(path, anchors, params, source=None, quality=None):
    """Write the continuum (anchors, curve type, masks, parameters) as JSON."""
    p = {k: v for k, v in {**DEFAULT_PARAMS, **params}.items() if k != "template_x"}
    p["user_masks"] = [list(m) for m in p["user_masks"]]
    rec = {"tool": "hermes-xplorer", "version": __version__,
           "created": dt.datetime.now().isoformat(timespec="seconds"),
           "source": str(source) if source else None, "kind": p["kind"], "params": p,
           "anchors": [[float(x), float(y)] for x, y in sorted(anchors)], "quality": quality}
    Path(path).write_text(json.dumps(rec, indent=1))


def load_template(path) -> dict:
    """Params for compute_anchors from a saved continuum JSON: its anchor positions,
    curve type, percentile and masks (levels are re-measured on the new spectrum)."""
    rec = json.loads(Path(path).read_text())
    p = {**DEFAULT_PARAMS, **rec.get("params", {})}
    p["kind"] = rec.get("kind", p["kind"])
    p["template_x"] = [a[0] for a in rec["anchors"]]
    return p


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
        self.geometry("1320x780")
        self.anchors: list[tuple[float, float]] = []
        self.history: list[list] = []
        params = {**DEFAULT_PARAMS, **(params or {})}
        self.norm = None
        self.template_x = params.get("template_x")     # anchor positions of a loaded template
        self.user_masks: list[tuple[float, float]] = [tuple(m) for m in params.get("user_masks", [])]
        self._mask_artists: list = []

        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        self.window = tk.StringVar(value=str(params["window"]))
        self.pct = tk.StringVar(value=str(params["percentile"]))
        self.kind = tk.StringVar(value=params["kind"])
        self.blue = tk.StringVar(value=str(params["blue_window"]))
        self.telluric = tk.BooleanVar(value=bool(params["telluric"]))
        self.balmer = tk.BooleanVar(value=bool(params["balmer"]))
        self.mask_mode = tk.BooleanVar(value=False)
        for lab, var in (("window (Å)", self.window), ("blue window", self.blue),
                         ("percentile", self.pct)):
            ttk.Label(bar, text=lab).pack(side="left", padx=(6, 2))
            ttk.Entry(bar, textvariable=var, width=6).pack(side="left")
        ttk.Label(bar, text="curve").pack(side="left", padx=(8, 2))
        cb = ttk.Combobox(bar, textvariable=self.kind, values=KINDS, width=8, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._update())
        ttk.Button(bar, text="Auto anchors", command=self._auto_button).pack(side="left", padx=8)
        ttk.Button(bar, text="Undo", command=self.undo).pack(side="left")
        ttk.Button(bar, text="Clear anchors", command=self.clear).pack(side="left", padx=4)

        bar3 = ttk.Frame(self, padding=(4, 0))
        bar3.pack(fill="x")
        ttk.Checkbutton(bar3, text="Skip telluric bands", variable=self.telluric,
                        command=self._draw_masks).pack(side="left", padx=4)
        ttk.Checkbutton(bar3, text="Skip Balmer lines", variable=self.balmer,
                        command=self._draw_masks).pack(side="left", padx=4)
        ttk.Checkbutton(bar3, text="Mask a range (drag on the spectrum)", variable=self.mask_mode,
                        command=self._toggle_mask_mode).pack(side="left", padx=8)
        ttk.Button(bar3, text="Clear my masks", command=self._clear_masks).pack(side="left")
        ttk.Button(bar3, text="Save template…", command=self.save_template).pack(side="left", padx=(16, 4))
        ttk.Button(bar3, text="Load template…", command=self.load_template_dialog).pack(side="left")
        ttk.Label(bar3, text="(press Auto anchors after changing masks)").pack(side="left", padx=10)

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
        from matplotlib.widgets import SpanSelector
        try:
            self.span = SpanSelector(self.ax1, self._on_span, "horizontal",
                                     props=dict(alpha=0.2, facecolor="tab:red"))
        except TypeError:                                   # older matplotlib
            self.span = SpanSelector(self.ax1, self._on_span, "horizontal",
                                     rectprops=dict(alpha=0.2, facecolor="tab:red"))
        self.span.set_active(False)
        self._draw_masks()
        self.auto()

    # -- masks, templates ----------------------------------------------------
    def current_params(self) -> dict:
        """Parameters now in force (for the sidecar file and for reuse)."""
        try:
            window, pct, blue = float(self.window.get()), float(self.pct.get()), float(self.blue.get())
        except ValueError:
            window, pct, blue = (DEFAULT_PARAMS[k] for k in ("window", "percentile", "blue_window"))
        return {"window": window, "percentile": pct, "blue_window": blue, "kind": self.kind.get(),
                "telluric": self.telluric.get(), "balmer": self.balmer.get(),
                "user_masks": [list(m) for m in self.user_masks], "template_x": self.template_x}

    def all_masks(self):
        return mask_ranges(self.current_params())

    def _toggle_mask_mode(self):
        self.span.set_active(self.mask_mode.get())

    def _on_span(self, lo, hi):
        if hi - lo > 0.5:
            self.user_masks.append((float(lo), float(hi)))
            self._draw_masks()

    def _clear_masks(self):
        self.user_masks.clear()
        self._draw_masks()

    def _draw_masks(self):
        for a in self._mask_artists:
            try:
                a.remove()
            except Exception:
                pass
        self._mask_artists = []
        groups = ((TELLURIC_BANDS if self.telluric.get() else [], "tab:orange", 0.15),
                  (BALMER_MASKS if self.balmer.get() else [], "tab:blue", 0.12),
                  (self.user_masks, "tab:red", 0.18))
        for ranges, color, alpha in groups:
            for lo, hi in ranges:
                for ax in (self.ax1, self.ax2):
                    self._mask_artists.append(ax.axvspan(lo, hi, color=color, alpha=alpha, lw=0, zorder=0))
        self.canvas.draw_idle()

    def save_template(self):
        if len(self.anchors) < 2:
            messagebox.showinfo("Normalise", "Place at least two anchors first.", parent=self)
            return
        f = filedialog.asksaveasfilename(initialfile="continuum_template.json", parent=self,
                                         defaultextension=".json", filetypes=[("JSON", "*.json")])
        if f:
            save_sidecar(f, self.anchors, self.current_params(), self.path)

    def load_template_dialog(self):
        f = filedialog.askopenfilename(parent=self, filetypes=[("JSON", "*.json")],
                                       title="Continuum template")
        if not f:
            return
        try:
            p = load_template(f)
        except Exception as e:
            messagebox.showerror("Normalise", f"Not a continuum template: {e}", parent=self)
            return
        self.window.set(str(p["window"]))
        self.pct.set(str(p["percentile"]))
        self.blue.set(str(p["blue_window"]))
        self.kind.set(p["kind"])
        self.telluric.set(bool(p["telluric"]))
        self.balmer.set(bool(p["balmer"]))
        self.user_masks = [tuple(m) for m in p["user_masks"]]
        self.template_x = p["template_x"]
        self._draw_masks()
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

    def auto(self, from_button=True):
        """Place anchors automatically (at the template positions if one is loaded)."""
        try:
            float(self.window.get()), float(self.pct.get()), float(self.blue.get())
        except ValueError:
            messagebox.showerror("Normalise", "Window, blue window and percentile must be numbers.", parent=self)
            return
        self._push()
        self.anchors = compute_anchors(self.w, self.f, self.current_params())
        self._update()

    def _auto_button(self):
        self.template_x = None          # the button means "automatic": drop any loaded template
        self.auto()

    def _click(self, ev):
        if (ev.inaxes not in (self.ax1, self.ax2) or self.toolbar.mode != "" or ev.xdata is None
                or self.mask_mode.get()):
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
        save_sidecar(sidecar_path(f), self.anchors, self.current_params(), self.path,
                     quality_metrics(self.w, self.norm))


def quality_metrics(wave, nflux, window=(5400.0, 5600.0)):
    """Median and robust scatter of the normalised flux in a line-poor region."""
    sel = (wave >= window[0]) & (wave <= window[1]) & np.isfinite(nflux)
    if sel.sum() < 50:
        sel = np.isfinite(nflux)
    y = nflux[sel]
    med = float(np.median(y))
    return {"median_cont": med, "rms_cont": float(1.4826 * np.median(np.abs(y - med)))}


def diagnostic_figure(wave, flux, nflux, cont, anchors, title="", masks=None):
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
    for lo, hi in masks or []:
        a1.axvspan(lo, hi, color="0.5", alpha=0.12, lw=0)
        a2.axvspan(lo, hi, color="0.5", alpha=0.12, lw=0)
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
        hdr["HISTORY"] = f"Continuum-normalised with hermes_xplorer.norm ({kind}, {len(anchors)} anchors)"
        if "CRVAL1" not in hdr:            # no wavelength WCS (ESO Phase 3 table): keep a WAVE/FLUX table
            n = len(wave)
            cols = [fits.Column(name="WAVE", format=f"{n}D", unit="angstrom",
                                array=np.asarray(wave, dtype="f8")[None, :]),
                    fits.Column(name="FLUX", format=f"{n}D", array=np.asarray(nflux, dtype="f8")[None, :])]
            fits.HDUList([fits.PrimaryHDU(header=hdr),
                          fits.BinTableHDU.from_columns(cols, name="SPECTRUM")]).writeto(out, overwrite=True)
        else:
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
    from . import archive as ha
    lp = ha._local_path(row)
    stem = lp.stem if lp is not None else ha.product_paths(row, "merged")[0].stem
    d = Path(outdir).expanduser() / row["query"] / "normalised"
    return d / f"{stem}_norm.fits", d / "diagnostics" / f"{stem}_norm.png"


def normalise_and_save(row, path, w, f, anchors, kind, outdir, save_diag=True, params=None):
    """Write the normalised FITS, its continuum JSON (+ diagnostic PNG); returns a summary dict."""
    nf, c = normalise(w, f, anchors, kind)
    fits_out, png_out = batch_paths(row, outdir)
    fits_out.parent.mkdir(parents=True, exist_ok=True)
    save_normalised(fits_out, w, nf, path, anchors, kind)
    if save_diag:
        png_out.parent.mkdir(parents=True, exist_ok=True)
        fig = diagnostic_figure(w, f, nf, c, anchors,
                                f"{row['unseq']} {row['object']} {str(row['date-avg'])[:10]}",
                                masks=mask_ranges(params or {}))
        fig.savefig(png_out, dpi=110)
    q = quality_metrics(w, nf)
    save_sidecar(sidecar_path(fits_out), anchors, {**(params or {}), "kind": kind}, path, q)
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
        self.blue = tk.StringVar(value=str(DEFAULT_PARAMS["blue_window"]))
        self.telluric = tk.BooleanVar(value=True)
        self.balmer = tk.BooleanVar(value=True)
        ttk.Label(f, text="blue window (Å)").grid(row=4, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(f, textvariable=self.blue, width=6).grid(row=4, column=1, pady=(6, 0))
        ttk.Checkbutton(f, text="Skip telluric bands", variable=self.telluric).grid(
            row=4, column=2, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(f, text="Skip Balmer lines", variable=self.balmer).grid(
            row=4, column=4, columnspan=2, sticky="w", pady=(6, 0))
        self.template = None
        self.template_text = tk.StringVar(value="Continuum: automatic")
        ttk.Button(f, text="Use a continuum template…", command=self._pick_template).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Button(f, text="Automatic", command=self._clear_template).grid(
            row=5, column=2, sticky="w", pady=(6, 0))
        ttk.Label(f, textvariable=self.template_text).grid(row=5, column=3, columnspan=3,
                                                           sticky="w", pady=(6, 0))
        self.diag = tk.BooleanVar(value=True)
        self.skip_existing = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Save diagnostic plots (PNG)", variable=self.diag).grid(
            row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Checkbutton(f, text="Skip files already normalised", variable=self.skip_existing).grid(
            row=6, column=3, columnspan=3, sticky="w", pady=(8, 0))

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
        p = {"window": float(self.window.get()), "percentile": float(self.pct.get()),
             "blue_window": float(self.blue.get()), "kind": self.kind.get(),
             "telluric": self.telluric.get(), "balmer": self.balmer.get(), "user_masks": [],
             "template_x": None}
        if self.template:                       # a template brings its own positions, curve and masks
            p.update({k: self.template[k] for k in ("kind", "telluric", "balmer", "user_masks",
                                                    "template_x", "percentile")})
        return p

    def _pick_template(self):
        f = filedialog.askopenfilename(parent=self, filetypes=[("JSON", "*.json")],
                                       title="Continuum template (saved from the normalisation tool)")
        if not f:
            return
        try:
            self.template = load_template(f)
            self.template_path = f
            self.template_text.set(f"Continuum: template {Path(f).name} "
                                   f"({len(self.template['template_x'])} anchors)")
        except Exception as e:
            messagebox.showerror("Batch", f"Not a continuum template: {e}", parent=self)

    def _clear_template(self):
        self.template, self.template_path = None, None
        self.template_text.set("Continuum: automatic")

    def _cancel(self):
        self.cancel = True
        self._say("Cancelling after the current spectrum…")

    def _load(self, row):
        """(path, w, f, skip_reason)"""
        from . import archive as ha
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
            messagebox.showerror("Batch", "Window, blue window and percentile must be numbers.", parent=self)
            return
        self.do_diag, self.do_skip = self.diag.get(), self.skip_existing.get()  # worker threads must not touch Tk
        self.running, self.cancel, self._started = True, False, True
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
                    anchors = compute_anchors(w, f, self.p)
                    if len(anchors) < 2:
                        raise ValueError("could not place anchors")
                    rec = normalise_and_save(row, path, w, f, anchors, self.p["kind"],
                                             self.outdir, self.do_diag, self.p)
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
                                         self.outdir, self.do_diag, win.current_params())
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
        if getattr(self, "_started", False):
            from .archive import write_provenance
            for query in {r["query"] for r in self.summary}:
                write_provenance(Path(self.outdir).expanduser() / query / "normalised", {
                    "action": "normalise", "mode": self.mode.get(), "params": self.p,
                    "template": getattr(self, "template_path", None),
                    "n_normalised": sum(1 for r in self.summary if r["query"] == query)})
            self._started = False
        n = len(self.summary)
        flagged = sum(1 for r in self.summary if r["flag"])
        self._say(f"Done: {n} normalised, {flagged} flagged 'check' (continuum median off by >2%). "
                  "Summary: <query>/normalised/normalisation_summary.csv")

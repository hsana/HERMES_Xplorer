#!/usr/bin/env python
"""Tkinter GUI for the HERMES archive (see archive.py for the logic)."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from . import archive as ha
from . import update as hupdate

HINT = """# One query per line:
#   BD+39 4926            # target name (resolved with Sesame)
#   341.5468 40.1073      # RA Dec in degrees
#   22:46:11.2 +40:06:26  # RA Dec sexagesimal
#   prog:10               # program ID
#   night:20250822        # every frame of one night (YYYYMMDD)
#   20250822..20250901    # a range of nights
"""
TABLE_COLS = ["query", "unseq", "date-avg", "object", "ra", "dec", "prog_id", "obsmode",
              "exptime", "airmass", "snr", "sep_arcsec", "match"]


def fmt_coord(v) -> str:
    """RA or Dec in degrees with 5 decimals; anything else (a sexagesimal string) as it is."""
    try:
        return f"{float(v):.5f}"
    except (TypeError, ValueError):
        return str(v)


def sort_key(text):
    """Key for sorting table cells: numbers by value (a leading '~' is ignored), text
    alphabetically; empty cells are sorted apart so they can be put last."""
    t = str(text).strip()
    if not t:
        return (2, 0.0, "")
    try:
        return (0, float(t.lstrip("~")), "")
    except ValueError:
        return (1, 0.0, t.lower())


def sort_tree(tree, cols, col, descending):
    """Reorder a Treeview on one column (numbers by value, empty cells last) and mark the heading."""
    items = [(sort_key(tree.set(i, col)), i) for i in tree.get_children("")]
    filled = sorted((x for x in items if x[0][0] < 2), key=lambda x: x[0], reverse=descending)
    empty = [x for x in items if x[0][0] == 2]
    for pos, (_, iid) in enumerate(filled + empty):
        tree.move(iid, "", pos)
    for c in cols:
        tree.heading(c, text=c + (("  ▼" if descending else "  ▲") if c == col else ""))


class PlotWindow(tk.Toplevel):
    """Matplotlib window with the spectra of the clicked observations."""

    def __init__(self, master):
        super().__init__(master)
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        self.title("HERMES spectra")
        self.geometry("1000x600")
        # each: {"label", "w", "f", "path", "norm" (True once continuum-normalised),
        #        "snr", "bjd", "show" (displayed?), "cid" (stable colour number)}
        self.spectra: list[dict] = []
        self._next_cid = 0
        self.selector = None            # the "Select spectra" dialog, when open
        self.lines_win = None           # the line preview window, when open
        self.fig = Figure(figsize=(9, 5), tight_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)

        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        self.norm = tk.BooleanVar(value=False)
        self.legend = tk.BooleanVar(value=True)
        self.offset = tk.StringVar(value="0")
        self.wmin, self.wmax = tk.StringVar(), tk.StringVar()
        ttk.Checkbutton(bar, text="Normalise (median)", variable=self.norm,
                        command=self.redraw).pack(side="left")
        ttk.Checkbutton(bar, text="Legend", variable=self.legend, command=self.redraw).pack(side="left", padx=6)
        for lab, var in (("offset", self.offset), ("λ min", self.wmin), ("λ max (Å)", self.wmax)):
            ttk.Label(bar, text=lab).pack(side="left", padx=(8, 2))
            e = ttk.Entry(bar, textvariable=var, width=8)
            e.pack(side="left")
            e.bind("<Return>", lambda _e: self.redraw())
        ttk.Button(bar, text="Apply", command=self.redraw).pack(side="left", padx=6)
        ttk.Button(bar, text="Autoscale", command=self.autoscale).pack(side="left")
        ttk.Button(bar, text="Clear", command=self.clear).pack(side="left", padx=(6, 0))
        tools = ttk.Frame(self, padding=(4, 0, 4, 4))
        self.tools = tools
        ttk.Button(tools, text="Select spectra…", command=self.open_selector).pack(side="left")
        self.count_text = tk.StringVar()
        ttk.Label(tools, textvariable=self.count_text, width=16).pack(side="left", padx=(4, 10))
        ttk.Button(tools, text="Normalise…", command=self.open_normalise).pack(side="left")
        ttk.Button(tools, text="Line preview…", command=self.open_lines).pack(side="left", padx=6)
        ttk.Button(tools, text="Stack / dynamic…", command=self.open_stack).pack(side="left")
        ttk.Button(tools, text="Save figure…", command=self.save_figure).pack(side="left")
        self.message = ""

        self.tools.pack(fill="x", after=bar)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self)
        self.toolbar.update()
        self.redraw()

    def add(self, label, wave, flux, path=None, norm=False, snr=None, bjd=None):
        self.spectra.append({"label": label, "w": wave, "f": flux, "path": path, "norm": norm,
                             "snr": snr, "bjd": bjd, "show": True, "cid": self._next_cid})
        self._next_cid += 1
        if self.selector is not None and self.selector.winfo_exists():
            self.selector.rebuild()
        self.redraw()

    def visible_spectra(self) -> list[dict]:
        """The spectra currently selected for display (used by every tool window)."""
        return [sp for sp in self.spectra if sp.get("show", True)]

    def selection_changed(self):
        """Called when the selection of displayed spectra changes."""
        self.redraw()
        if self.lines_win is not None and self.lines_win.winfo_exists():
            self.lines_win.redraw()

    def open_selector(self):
        if self.selector is not None and self.selector.winfo_exists():
            self.selector.lift()
            return
        self.selector = SpectrumSelector(self)

    def clear(self):
        self.spectra.clear()
        self.message = ""
        if self.selector is not None and self.selector.winfo_exists():
            self.selector.rebuild()
        self.redraw()

    def replace_spectrum(self, index, flux, label, path=None):
        """Swap in a continuum-normalised version of spectrum `index`."""
        sp = self.spectra[index]
        sp.update(f=flux, label=label, norm=True, path=path)
        self.redraw()

    def open_normalise(self):
        vis = self.visible_spectra()
        if not vis:
            messagebox.showinfo("HERMES", "No spectrum is selected for display.", parent=self)
            return
        chosen = vis[0]
        if len(vis) > 1:
            chosen = self._choose_spectrum(vis)
            if chosen is None:
                return
        index = next(i for i, sp in enumerate(self.spectra) if sp is chosen)
        from .norm import NormalizeWindow
        sp = self.spectra[index]
        NormalizeWindow(self, sp["label"], sp["w"], sp["f"], sp.get("path"),
                        apply_cb=lambda nf, label, path: self.replace_spectrum(index, nf, label, path))

    def _choose_spectrum(self, vis):
        """Ask which of the displayed spectra to normalise; returns that spectrum dict."""
        win = tk.Toplevel(self)
        win.title("Which spectrum?")
        win.transient(self)
        var = tk.StringVar(value=vis[0]["label"])
        ttk.Label(win, text="Spectrum to normalise").pack(padx=12, pady=(12, 4))
        ttk.Combobox(win, textvariable=var, values=[s["label"] for s in vis],
                     state="readonly", width=48).pack(padx=12)
        out = {"sp": None}

        def ok():
            out["sp"] = vis[[s["label"] for s in vis].index(var.get())]
            win.destroy()
        ttk.Button(win, text="OK", command=ok).pack(pady=12)
        win.grab_set()
        self.wait_window(win)
        return out["sp"]

    def save_figure(self):
        f = filedialog.asksaveasfilename(defaultextension=".png", parent=self, initialfile="spectra",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if f:
            self.fig.savefig(f, dpi=200)

    def open_stack(self):
        if len(self.visible_spectra()) < 2:
            messagebox.showinfo("HERMES", "Select at least two spectra for display first.", parent=self)
            return
        from .stack import StackWindow
        StackWindow(self)

    def open_lines(self):
        from .lines import LinePreviewWindow
        self.lines_win = LinePreviewWindow(self)

    def note(self, text):
        """Text shown in the empty axes (e.g. why nothing could be plotted)."""
        self.message = text
        self.redraw()

    def autoscale(self):
        """Forget the wavelength limits and zoom, and fit all the data in view."""
        self.wmin.set("")
        self.wmax.set("")
        self.redraw()

    @staticmethod
    def _num(var):
        try:
            return float(var.get())
        except ValueError:
            return None

    def redraw(self):
        """Redraw everything and autoscale to the data (unless a λ range is typed in)."""
        ax = self.ax
        ax.clear()
        off = self._num(self.offset) or 0.0
        lo, hi = self._num(self.wmin), self._num(self.wmax)
        ys = []
        vis = self.visible_spectra()
        self.count_text.set(f"{len(vis)} of {len(self.spectra)} shown")
        for k, sp in enumerate(vis):
            label, w, f = sp["label"], sp["w"], sp["f"]
            y = f / np.nanmedian(f) if (self.norm.get() and not sp["norm"]) else f
            y = y + k * off
            ax.plot(w, y, lw=0.6, label=label, color=f"C{sp['cid'] % 10}")
            sel = np.ones(w.size, bool)
            if lo is not None:
                sel &= w >= lo
            if hi is not None:
                sel &= w <= hi
            ys.append(y[sel & np.isfinite(y)])
        ax.set_xlabel("Wavelength (Å)")
        ax.set_ylabel("Normalised flux" if self.norm.get() else "Flux")
        if vis:
            ax.relim()
            ax.autoscale(enable=True, axis="both", tight=False)
            if lo is not None or hi is not None:
                ax.set_xlim(lo, hi)
            y = np.concatenate(ys) if ys else np.array([])
            if y.size:
                # percentiles, so cosmic-ray spikes and NaN edges don't squash the view
                y0, y1 = np.percentile(y, [0.5, 99.8])
                pad = 0.05 * (y1 - y0 or 1.0)
                ax.set_ylim(y0 - pad, y1 + pad)
            if self.legend.get() and len(vis) <= 25:
                ax.legend(fontsize=7, loc="upper right")
        else:
            empty = ("No spectrum selected: use “Select spectra…”" if self.spectra
                     else "Select rows in the table and press “Plot selected”")
            ax.text(0.5, 0.5, self.message or empty,
                    transform=ax.transAxes, ha="center", va="center", wrap=True, color="0.4")
        self.canvas.draw()
        try:
            self.toolbar.update()          # reset the zoom history ...
            self.toolbar.push_current()    # ... so Home returns to this autoscaled view
        except Exception:
            pass


class SpectrumSelector(tk.Toplevel):
    """Check list of the spectra in the plot window: choose which ones are displayed.

    The choice applies to the plot, the line preview and the stack window.
    """

    def __init__(self, plotwin):
        super().__init__(plotwin)
        self.plotwin = plotwin
        self.title("Select spectra")
        self.geometry("620x520")
        self.vars: list[tuple[dict, tk.BooleanVar]] = []

        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        for text, cmd in (("All", lambda: self._set(lambda sp: True)),
                          ("None", lambda: self._set(lambda sp: False)),
                          ("Invert", lambda: self._set(lambda sp: not sp["show"])),
                          ("Normalised only", lambda: self._set(lambda sp: bool(sp["norm"])))):
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=2)
        bar = ttk.Frame(self, padding=(6, 0, 6, 6))
        bar.pack(fill="x")
        self.filter = tk.StringVar()
        ttk.Label(bar, text="Label contains").pack(side="left")
        e = ttk.Entry(bar, textvariable=self.filter, width=18)
        e.pack(side="left", padx=4)
        e.bind("<Return>", lambda _e: self._only_matching())
        ttk.Button(bar, text="Show only matching", command=self._only_matching).pack(side="left")
        ttk.Button(bar, text="Add matching", command=lambda: self._set(
            lambda sp: sp["show"] or self._match(sp))).pack(side="left", padx=4)
        self.count = tk.StringVar()
        ttk.Label(bar, textvariable=self.count).pack(side="right")

        box = ttk.Frame(self)
        box.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.canvas = tk.Canvas(box, highlightthickness=0)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.inner = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.rebuild()

    @staticmethod
    def _describe(sp):
        bits = [sp["label"]]
        if sp.get("snr"):
            bits.append(f"S/N {sp['snr']:.0f}")
        if sp.get("norm"):
            bits.append("normalised")
        return "   ·   ".join(bits)

    def _match(self, sp):
        t = self.filter.get().strip().lower()
        return bool(t) and t in sp["label"].lower()

    def rebuild(self):
        """(Re)create the check boxes from the plot window's spectra."""
        for w in self.inner.winfo_children():
            w.destroy()
        self.vars = []
        for i, sp in enumerate(self.plotwin.spectra):
            v = tk.BooleanVar(value=sp.get("show", True))
            color = f"C{sp['cid'] % 10}"
            import matplotlib.colors as mcolors
            tk.Label(self.inner, text="■", fg=mcolors.to_hex(color)).grid(row=i, column=0)
            ttk.Checkbutton(self.inner, text=self._describe(sp), variable=v,
                            command=self._changed).grid(row=i, column=1, sticky="w")
            self.vars.append((sp, v))
        self._count()

    def _count(self):
        n = sum(1 for sp, _ in self.vars if sp.get("show", True))
        self.count.set(f"{n} of {len(self.vars)} shown")

    def _changed(self):
        for sp, v in self.vars:
            sp["show"] = bool(v.get())
        self._count()
        self.plotwin.selection_changed()

    def _set(self, rule):
        for sp, v in self.vars:
            v.set(bool(rule(sp)))
        self._changed()

    def _only_matching(self):
        if self.filter.get().strip():
            self._set(self._match)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("HERMES archive")
        self.geometry("1280x740")
        self.df: pd.DataFrame | None = None
        self.obs = pd.DataFrame()
        self.search_info: dict = {}
        self.sort_state = None                      # (column, descending) of the table
        self.q: queue.Queue = queue.Queue()
        self._build()
        self._build_menu()
        self._busy("Loading overview table…")
        threading.Thread(target=self._load, daemon=True).start()
        self.after(100, self._poll)

    # -- layout -----------------------------------------------------------
    def _build(self):
        info = ttk.Frame(self, padding=(8, 6, 8, 0))
        info.pack(fill="x")
        self.overview_text = tk.StringVar(value="Overview table: loading…")
        self.overview_label = tk.Label(info, textvariable=self.overview_text, anchor="w",
                                       justify="left", fg="#333333", wraplength=950)
        self.overview_label.pack(side="left", fill="x", expand=True)
        self.b_refresh = ttk.Button(info, text="Refresh overview", command=self._refresh)
        self.b_refresh.pack(side="right")
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        left = ttk.LabelFrame(top, text="Queries", padding=6)
        left.pack(side="left", fill="both", expand=True)
        self.text = tk.Text(left, height=7, width=60)
        self.text.pack(fill="both", expand=True)
        self.text.insert("1.0", HINT)
        bar = ttk.Frame(left)
        bar.pack(fill="x", pady=(4, 0))
        ttk.Button(bar, text="Load query file…", command=self._load_file).pack(side="left")
        ttk.Button(bar, text="Clear", command=lambda: self.text.delete("1.0", "end")).pack(side="left", padx=4)
        self.b_dir = ttk.Button(bar, text="Open spectra from a directory…", command=self._open_dir)
        self.b_dir.pack(side="left", padx=12)
        ttk.Button(bar, text="Other archives (ESO, CFHT, MAST)…", command=self._other_archives).pack(side="left")

        right = ttk.LabelFrame(top, text="Options", padding=6)
        right.pack(side="left", fill="y", padx=(8, 0))
        self.radius = tk.StringVar(value=str(ha.DEFAULT_RADIUS_ARCSEC))
        self.only_prog = tk.StringVar()
        self.calib = tk.BooleanVar(value=False)
        self.raw = tk.BooleanVar(value=False)
        self.product = tk.StringVar(value="merged")
        self.outdir = tk.StringVar(value=str(Path.home() / "HERMES_data"))
        r = 0
        for lab, var in (("Radius (arcsec)", self.radius), ("Only program ID", self.only_prog)):
            ttk.Label(right, text=lab).grid(row=r, column=0, sticky="w")
            ttk.Entry(right, textvariable=var, width=10).grid(row=r, column=1, sticky="w", pady=2)
            r += 1
        ttk.Checkbutton(right, text="Include calibrations", variable=self.calib).grid(
            row=r, column=0, columnspan=2, sticky="w"); r += 1
        ttk.Checkbutton(right, text="Search raw frames", variable=self.raw,
                        command=self._raw_toggled).grid(row=r, column=0, columnspan=2, sticky="w"); r += 1
        ttk.Label(right, text="Copy").grid(row=r, column=0, sticky="w")
        ttk.Combobox(right, textvariable=self.product, values=list(ha.PRODUCTS), width=12,
                     state="readonly").grid(row=r, column=1, sticky="w", pady=2); r += 1
        ttk.Label(right, text="Output dir").grid(row=r, column=0, sticky="w")
        ttk.Entry(right, textvariable=self.outdir, width=28).grid(row=r, column=1, pady=2); r += 1
        ttk.Button(right, text="Browse…", command=self._browse).grid(row=r, column=1, sticky="e")

        act = ttk.Frame(self, padding=(8, 0))
        act.pack(fill="x")
        self.b_search = ttk.Button(act, text="Search", command=self._search)
        self.b_search.pack(side="left")
        self.b_copy = ttk.Button(act, text="Copy data locally", command=self._copy, state="disabled")
        self.b_copy.pack(side="left", padx=6)
        self.b_save = ttk.Button(act, text="Save list…", command=self._save, state="disabled")
        self.b_save.pack(side="left")
        self.b_plot = ttk.Button(act, text="Plot selected", command=self._plot, state="disabled")
        self.b_plot.pack(side="left", padx=6)
        self.b_snr = ttk.Button(act, text="Compute S/N", command=self._snr, state="disabled")
        self.b_snr.pack(side="left")
        self.b_batch = ttk.Button(act, text="Batch normalise…", command=self._batch_norm, state="disabled")
        self.b_batch.pack(side="left", padx=6)
        self.status = tk.StringVar()
        ttk.Label(act, textvariable=self.status).pack(side="left", padx=12)
        self.prog = ttk.Progressbar(act, length=220)
        self.prog.pack(side="right")

        mid = ttk.Frame(self, padding=8)
        mid.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(mid, columns=TABLE_COLS, show="headings", selectmode="extended")
        for c in TABLE_COLS:
            self.tree.heading(c, text=c, command=lambda c=c: self._sort_by(c))
            self.tree.column(c, width=90 if c not in ("object", "date-avg", "query") else 150,
                             anchor="w")
        self.tree.bind("<Double-1>", self._plot_clicked)
        self.tree.tag_configure("ok", background="#d4f0d4")
        self.tree.tag_configure("bad", background="#f6d3d3")
        sy = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sy.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sy.pack(side="left", fill="y")

        key = ttk.Frame(self, padding=(8, 0))
        key.pack(fill="x")
        tk.Label(key, text=" reduced spectrum available ", bg="#d4f0d4").pack(side="left")
        tk.Label(key, text=" no reduced spectrum (or no access) ", bg="#f6d3d3").pack(side="left", padx=6)
        self.log = tk.Text(self, height=7, state="disabled", bg="#f4f4f4")
        self.log.pack(fill="x", padx=8, pady=(0, 8))

    # -- helpers ----------------------------------------------------------
    def _log(self, s):
        self.log.configure(state="normal")
        self.log.insert("end", s + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _busy(self, msg):
        self.status.set(msg)
        for b in (self.b_search, self.b_copy, self.b_save, self.b_plot, self.b_snr, self.b_batch):
            b.configure(state="disabled")

    def _idle(self, msg=""):
        self.status.set(msg)
        self.b_search.configure(state="normal")
        st = "normal" if len(self.obs) else "disabled"
        self.b_copy.configure(state=st)
        self.b_save.configure(state=st)
        self.b_plot.configure(state=st)
        self.b_snr.configure(state=st)
        self.b_batch.configure(state=st)

    def _sort_by(self, col, descending=None):
        """Sort the table on a column; click again to reverse. Row identity (and so the
        selection, colours and everything that works on the rows) is unaffected."""
        if descending is None:
            descending = (self.sort_state == (col, False))
        sort_tree(self.tree, TABLE_COLS, col, descending)
        self.sort_state = (col, descending)

    def _reset_sort_marks(self):
        self.sort_state = None
        for c in TABLE_COLS:
            self.tree.heading(c, text=c)

    def _other_archives(self):
        ArchivesDialog(self)

    def _build_menu(self):
        bar = tk.Menu(self)
        m = tk.Menu(bar, tearoff=False)
        m.add_command(label="Check whether this version is up to date…", command=self._check_update)
        m.add_command(label="Installed version", command=lambda: messagebox.showinfo(
            "HERMES Xplorer", f"Installed version: {hupdate.__version__}\nRepository: github.com/{hupdate.REPO}"))
        bar.add_cascade(label="For Daniel", menu=m)
        self.configure(menu=bar)

    def _check_update(self):
        self._log("Checking GitHub for a newer version…")
        threading.Thread(target=lambda: self.q.put(("update", hupdate.check())), daemon=True).start()

    def _browse(self):
        d = filedialog.askdirectory(initialdir=self.outdir.get() if Path(self.outdir.get()).exists() else None)
        if d:
            self.outdir.set(d)

    def _open_dir(self):
        """Use spectra already on disk instead of an archive query."""
        d = filedialog.askdirectory(title="Directory with spectra (HERMES, or ESO Phase 3 .fits)", parent=self)
        if not d:
            return
        recursive = messagebox.askyesno("Open directory", "Also search subdirectories?", parent=self)
        self._busy("Reading FITS headers…")

        def work():
            try:
                df = ha.scan_directory(d, recursive)
                if df.empty:
                    self.q.put(("error", f"No 1-D HERMES or ESO Phase 3 spectra found in {d}"))
                else:
                    self.q.put(("log", f"{len(df)} spectra read from {d}"))
                    self.q.put(("found", df))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _load_file(self):
        f = filedialog.askopenfilename(title="Query file")
        if f:
            self.text.delete("1.0", "end")
            self.text.insert("1.0", Path(f).read_text())

    def _queries(self):
        out = []
        for line in self.text.get("1.0", "end").splitlines():
            q = ha.parse_query(line)
            if q:
                out.append(q)
        return out

    # -- background work (results come back through self.q) ----------------
    def _refresh(self):
        """Rebuild the parquet cache from the overview TSV."""
        self._busy("Rebuilding the overview cache…")
        self.b_refresh.configure(state="disabled")
        threading.Thread(target=self._load, args=(True,), daemon=True).start()

    def _load(self, refresh=False):
        try:
            df = ha.load_overview(refresh=refresh)
            self.q.put(("loaded", df))
        except Exception as e:
            self.q.put(("fatal", str(e)))

    def _raw_toggled(self):
        """Raw search: all frames are listed and the raw files are what is checked and copied."""
        if self.raw.get():
            self.product.set("raw")
        elif self.product.get() == "raw":
            self.product.set("merged")

    def _search(self):
        qs = self._queries()
        if not qs:
            messagebox.showinfo("HERMES", "Enter at least one query.")
            return
        try:
            radius = float(self.radius.get())
            prog = int(self.only_prog.get()) if self.only_prog.get().strip() else None
        except ValueError:
            messagebox.showerror("HERMES", "Radius and program ID must be numbers.")
            return
        self._busy("Searching…")
        self.prog.configure(mode="indeterminate"); self.prog.start(15)
        raw, calib = self.raw.get(), self.calib.get()
        self.status_product = "raw" if raw else "merged"

        def work():
            try:
                obs = ha.run_queries(self.df, qs, radius_arcsec=radius, program=prog,
                                     include_calibration=calib, raw=raw,
                                     log=lambda s: self.q.put(("log", s)))
                self.q.put(("found", obs))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _copy(self):
        out = self.outdir.get().strip()
        if not out:
            return
        if "path" in self.obs and self.obs["path"].notna().any():
            messagebox.showinfo("HERMES", "These spectra are already on disk (opened from a directory); "
                                          "there is nothing to copy.")
            return
        sel = self.tree.selection()
        obs = self.obs.iloc[[int(i) for i in sel]] if sel else self.obs
        if not messagebox.askyesno("Copy", f"Copy {len(obs)} observation(s) "
                                           f"({self.product.get()}) to\n{out}?"):
            return
        self._busy("Copying…")
        self.prog.stop(); self.prog.configure(mode="determinate", value=0)
        product = self.product.get()

        def work():
            try:
                ha.save_lists(obs, out, info=self.search_info, product=product)
                st = ha.copy_observations(
                    obs, out, product,
                    progress=lambda i, n, s: self.q.put(("progress", (i, n))))
                self.q.put(("copied", st))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _plot_clicked(self, event):
        """Double-click on a row: plot that observation alone."""
        iid = self.tree.identify_row(event.y)
        if iid:
            self.tree.selection_set(iid)
            self._plot(replace=True)

    def _plot(self, replace=False):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("HERMES", "Click one or more rows first (Ctrl/Shift for several).")
            return
        if len(sel) > 40 and not messagebox.askyesno("Plot", f"Plot {len(sel)} spectra?"):
            return
        if getattr(self, "plotwin", None) is None or not self.plotwin.winfo_exists():
            self.plotwin = PlotWindow(self)
        elif replace:
            self.plotwin.clear()
        self.plotwin.lift()
        rows = [self.obs.iloc[int(i)] for i in sel]
        local = self.outdir.get().strip() or None
        self.status.set(f"Reading {len(rows)} spectra…")

        def work():
            ok = 0
            for row in rows:
                label = f"{row['unseq']} {row['object']} {str(row['date-avg'])[:10]}"
                try:
                    path = ha.find_spectrum(row, local)
                    if path is None:
                        raise FileNotFoundError("no merged spectrum in the archive")
                    w, f, info = ha.read_spectrum(path)
                    snr = row["snr"] if "snr" in row.index and pd.notna(row["snr"]) else None
                    bjd = row["bjd"] if pd.notna(row["bjd"]) else None
                    self.q.put(("spectrum", (label, w, f, path, bool(info.get("NORMALISED")), snr, bjd)))
                    ok += 1
                except Exception as e:
                    self.q.put(("log", f"Cannot plot {label}: {e}"))
            self.q.put(("plotted", ok))
        threading.Thread(target=work, daemon=True).start()

    def _status_work(self, obs, local=None, product="merged"):
        try:
            self.q.put(("reduced", (obs, ha.reduced_status(obs, local, product))))
        except Exception as e:
            self.q.put(("log", f"Could not check reduced files: {e}"))

    @staticmethod
    def _fmt_snr(v, src):
        return "" if pd.isna(v) else (f"{v:.1f}" if src == "header" else f"~{v:.1f}")

    def _batch_norm(self):
        """Normalise the selected rows (or every row that has a reduced spectrum)."""
        sel = self.tree.selection()
        obs = self.obs.iloc[[int(i) for i in sel]] if sel else self.obs
        if not sel and "reduced" in obs:
            obs = obs[obs["reduced"] == "ok"]
        if obs.empty:
            messagebox.showinfo("HERMES", "No observation with a reduced spectrum to normalise.")
            return
        out = self.outdir.get().strip()
        if not out:
            return
        from .norm import BatchNormalizeDialog
        BatchNormalizeDialog(self, [r for _, r in obs.iterrows()], out, out)

    def _snr(self):
        """S/N of the selected rows (all rows if none selected); slow the first time."""
        sel = self.tree.selection() or self.tree.get_children()
        idx = [int(i) for i in sel]
        obs = self.obs.iloc[idx]
        self._busy("Computing S/N…")
        self.prog.stop(); self.prog.configure(mode="determinate", value=0)
        local = self.outdir.get().strip() or None

        def work():
            try:
                def prog(i, n, u, v):
                    self.q.put(("snr_row", (idx[i - 1], v, u)))
                    self.q.put(("progress", (i, n)))
                res = ha.compute_snr(obs, local, progress=prog)
                self.q.put(("snr_done", res))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _save(self):
        f = filedialog.asksaveasfilename(defaultextension=".tsv", initialfile="hermes_observations.tsv")
        if f:
            self.obs.drop(columns=["_norm"], errors="ignore").to_csv(f, sep="\t", index=False)
            self._log(f"Saved {f}")

    def _poll(self):
        try:
            while True:
                kind, p = self.q.get_nowait()
                if kind == "loaded":
                    self.df = p
                    text = ha.overview_summary(p)
                    self.overview_text.set(text)
                    self.overview_label.configure(fg="#b35900" if p.attrs.get("stale") else "#333333")
                    self.b_refresh.configure(state="normal")
                    self._log(text)
                    self._idle("Ready")
                elif kind == "fatal":
                    self._idle("No overview table")
                    self.b_search.configure(state="disabled")
                    messagebox.showerror("HERMES", p)
                elif kind == "spectrum":
                    if self.plotwin.winfo_exists():
                        self.plotwin.add(*p)
                elif kind == "update":
                    self._log(p["message"])
                    show = messagebox.showinfo if p["status"] in ("up_to_date", "ahead") else messagebox.showwarning
                    extra = f"\n\nTo update:\n  {p['how_to_update']}" if p["status"] == "update_available" else ""
                    show("For Daniel: version check", p["message"] + extra)
                elif kind == "snr_row":
                    pass
                elif kind == "snr_done":
                    for ix, r in p.iterrows():
                        self.obs.loc[ix, ["snr", "snr_src"]] = [r["snr"], r["snr_src"]]
                        self.tree.set(str(ix), "snr", self._fmt_snr(r["snr"], r["snr_src"]))
                    n = int(self.obs["snr"].notna().sum())
                    self._log(f"S/N available for {n} of {len(self.obs)} observations "
                              f"({ha.SNR_KEY} from the header; '~' = estimated from the flux)")
                    self._idle(f"{len(self.obs)} observations")
                elif kind == "plotted":
                    self.status.set(f"{len(self.obs)} observations")
                    if p == 0 and self.plotwin.winfo_exists() and not self.plotwin.spectra:
                        self.plotwin.note("No merged spectrum could be read for the selected rows "
                                          "(not in the archive, or no access; see the log below the table).")
                elif kind == "log":
                    self._log(p)
                elif kind == "found":
                    self.search_info = p.attrs.get("search", {})
                    self.prog.stop(); self.prog.configure(mode="determinate", value=0)
                    self.obs = p
                    self.tree.delete(*self.tree.get_children())
                    self._reset_sort_marks()
                    for i, row in p.iterrows():
                        vals = [("" if pd.isna(row[c]) else
                                 f"{row[c]:.2f}" if c == "sep_arcsec" else
                                 fmt_coord(row[c]) if c in ("ra", "dec") else
                                 self._fmt_snr(row[c], row["snr_src"]) if c == "snr" else row[c]) for c in TABLE_COLS]
                        self.tree.insert("", "end", iid=str(i), values=vals)
                    counts = ", ".join(f"{k}: {v}" for k, v in p.groupby("query", sort=False).size().items())
                    self._log(f"{len(p)} observations ({counts or 'none'})")
                    self._idle(f"{len(p)} observations")
                    if len(p):
                        threading.Thread(target=self._status_work, args=(p, self.outdir.get().strip() or None,
                                               getattr(self, "status_product", "merged")),
                                         daemon=True).start()
                elif kind == "reduced":
                    obs_id, st = p
                    if obs_id is self.obs:           # ignore results of an older search
                        self.obs["reduced"] = st
                        for ix, v in st.items():
                            self.tree.item(str(ix), tags=("ok" if v == "ok" else "bad",))
                        self._log("Reduced spectra: " + ", ".join(
                            f"{k} {v}" for k, v in st.value_counts().items()))
                elif kind == "progress":
                    i, n = p
                    self.prog.configure(maximum=n, value=i)
                elif kind == "copied":
                    vc = p["status"].value_counts().to_dict()
                    self._log(f"Copy done to {self.outdir.get()}: {vc}")
                    self._idle("Copy done")
                elif kind == "error":
                    self.prog.stop()
                    self._log("ERROR: " + p)
                    self._idle("Error")
        except queue.Empty:
            pass
        self.after(100, self._poll)


ARCH_COLS = ["archive", "obsmode", "object", "ra", "dec", "date-avg", "exptime", "snr", "wmin", "wmax", "public",
             "filename"]


class ArchivesDialog(tk.Toplevel):
    """Search ESO, CFHT (ESPaDOnS) and MAST for the targets of the main window and retrieve spectra."""

    def __init__(self, app):
        super().__init__(app)
        from . import vo
        self.app, self.vo = app, vo
        self.title("Other archives")
        self.geometry("1100x560")
        self.q: queue.Queue = queue.Queue()
        self.res = pd.DataFrame(columns=vo.RESULT_COLUMNS)
        self.status = None
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Searches the names and coordinates in the query box of the main window "
                            "(radius from its options).").pack(anchor="w")
        self.use = {}
        for key, svc in vo.SERVICES.items():
            self.use[key] = tk.BooleanVar(value=True)
            ttk.Checkbutton(top, text=f"{svc.name}: {svc.description}", variable=self.use[key]).pack(anchor="w")
        bar = ttk.Frame(self, padding=(8, 0))
        bar.pack(fill="x")
        self.b_search = ttk.Button(bar, text="Search", command=self._search)
        self.b_search.pack(side="left")
        self.b_get = ttk.Button(bar, text="Retrieve selected (or all)…", command=self._retrieve, state="disabled")
        self.b_get.pack(side="left", padx=6)
        self.b_open = ttk.Button(bar, text="Open retrieved spectra in the main window", command=self._open,
                                 state="disabled")
        self.b_open.pack(side="left")
        self.msg = tk.StringVar(value="Nothing is downloaded by a search. Spectra still in their proprietary "
                                      "period are listed but cannot be retrieved.")
        ttk.Label(self, textvariable=self.msg, wraplength=1050, padding=(8, 4)).pack(fill="x")
        mid = ttk.Frame(self, padding=8)
        mid.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(mid, columns=ARCH_COLS, show="headings", selectmode="extended")
        self.sort_state = None
        for c in ARCH_COLS:
            self.tree.heading(c, text=c, command=lambda c=c: self._sort(c))
            self.tree.column(c, width=150 if c in ("filename", "date-avg", "object") else 80, anchor="w")
        sy = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sy.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sy.pack(side="left", fill="y")
        self.after(200, self._poll)

    def _sort(self, col):
        desc = self.sort_state == (col, False)
        sort_tree(self.tree, ARCH_COLS, col, desc)
        self.sort_state = (col, desc)

    def _search(self):
        queries = [x for x in self.app._queries() if x.kind in ("name", "coord")]
        if not queries:
            messagebox.showinfo("Other archives", "Type a target name or coordinates in the query box of "
                                                  "the main window first.", parent=self)
            return
        services = [k for k, v in self.use.items() if v.get()]
        try:
            radius = float(self.app.radius.get())
        except ValueError:
            messagebox.showerror("Other archives", "The radius must be a number.", parent=self)
            return
        self.b_search.configure(state="disabled")
        self.msg.set("Searching… (ESO can take a minute)")

        def work():
            try:
                res = self.vo.search_queries(queries, services, radius, log=lambda s: self.q.put(("log", s)))
                self.q.put(("found", res))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _retrieve(self):
        sel = self.tree.selection()
        rows = self.res.iloc[[int(i) for i in sel]] if sel else self.res
        public = rows[rows["public"]]
        out = self.app.outdir.get().strip()
        if public.empty or not out:
            messagebox.showinfo("Other archives", "No public spectrum to retrieve." if public.empty
                                else "Set the output directory in the main window first.", parent=self)
            return
        per = ", ".join(f"{k}: {v}" for k, v in public.groupby("archive").size().items())
        known = public["size"].dropna().sum() / 1e6
        if not messagebox.askyesno("Retrieve spectra", f"Download {len(public)} public spectra ({per}) to\n{out}/<target>/<archive>/ ?\n\n"
                                   + (f"About {known:.0f} MB for the ones whose size is known. " if known else "")
                                   + f"{len(rows) - len(public)} proprietary spectra are skipped.", parent=self):
            return
        self.b_get.configure(state="disabled")
        self.msg.set(f"Downloading {len(public)} spectra…")

        def work():
            try:
                st = self.vo.retrieve(public, out, progress=lambda i, n, s: self.q.put(("progress", (i, n, s))))
                self.q.put(("done", st))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _open(self):
        out = Path(self.app.outdir.get().strip()).expanduser()
        stars = sorted({out / q for q in self.res["query"].unique() if (out / q).is_dir()})
        frames = []
        for d in stars:
            try:
                frames.append(ha.scan_directory(d, recursive=True))
            except Exception as e:
                self.msg.set(f"Cannot read {d}: {e}")
        frames = [f for f in frames if len(f)]
        if not frames:
            self.msg.set("No readable spectrum found in the retrieved folders.")
            return
        df = pd.concat(frames, ignore_index=True)
        self.app.q.put(("log", f"{len(df)} spectra read from the retrieved folders"))
        self.app.q.put(("found", df))
        self.app.lift()

    def _poll(self):
        try:
            while True:
                kind, p = self.q.get_nowait()
                if kind == "log":
                    self.app._log(p)
                    self.msg.set(p)
                elif kind == "found":
                    self.b_search.configure(state="normal")
                    self.res = p.reset_index(drop=True)
                    self.tree.delete(*self.tree.get_children())
                    for i, r in self.res.iterrows():
                        vals = [("" if pd.isna(r[c]) else f"{r[c]:.0f}" if c in ("wmin", "wmax") else
                                 fmt_coord(r[c]) if c in ("ra", "dec") else
                                 f"{r[c]:.1f}" if c in ("exptime", "snr") else
                                 ("yes" if r[c] else "proprietary") if c == "public" else r[c]) for c in ARCH_COLS]
                        self.tree.insert("", "end", iid=str(i), values=vals)
                    self.sort_state = None
                    n_pub = int(self.res["public"].sum()) if len(self.res) else 0
                    self.msg.set(f"{len(self.res)} spectra found, {n_pub} public. Select rows and press Retrieve "
                                 "(none selected = all public ones).")
                    self.b_get.configure(state="normal" if n_pub else "disabled")
                elif kind == "progress":
                    i, n, s = p
                    self.msg.set(f"Downloading {i}/{n}: {s}")
                elif kind == "done":
                    self.status = p
                    vc = p["status"].value_counts().to_dict()
                    self.app._log(f"Retrieved to {self.app.outdir.get()}: {vc}")
                    self.msg.set(f"Done: {vc}")
                    self.b_get.configure(state="normal")
                    self.b_open.configure(state="normal" if self.vo.folders(p) else "disabled")
                elif kind == "error":
                    self.b_search.configure(state="normal")
                    self.b_get.configure(state="normal")
                    self.msg.set("ERROR: " + p)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(200, self._poll)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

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

HINT = """# One query per line:
#   BD+39 4926            # target name (resolved with Sesame)
#   341.5468 40.1073      # RA Dec in degrees
#   22:46:11.2 +40:06:26  # RA Dec sexagesimal
#   prog:10               # program ID
"""
TABLE_COLS = ["query", "unseq", "date-avg", "object", "prog_id", "obsmode",
              "exptime", "airmass", "snr", "sep_arcsec", "match"]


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
        # each: {"label", "w", "f", "path", "norm" (True once continuum-normalised)}
        self.spectra: list[dict] = []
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
        ttk.Button(tools, text="Normalise…", command=self.open_normalise).pack(side="left")
        ttk.Button(tools, text="Line preview…", command=self.open_lines).pack(side="left", padx=6)
        ttk.Button(tools, text="Stack / dynamic…", command=self.open_stack).pack(side="left")
        ttk.Button(tools, text="Save figure…", command=self.save_figure).pack(side="left")
        ttk.Label(tools, text="Tools for the spectra shown below").pack(side="left", padx=8)
        self.message = ""

        self.tools.pack(fill="x", after=bar)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self)
        self.toolbar.update()
        self.redraw()

    def add(self, label, wave, flux, path=None, norm=False, snr=None, bjd=None):
        self.spectra.append({"label": label, "w": wave, "f": flux, "path": path, "norm": norm,
                             "snr": snr, "bjd": bjd})
        self.redraw()

    def clear(self):
        self.spectra.clear()
        self.message = ""
        self.redraw()

    def replace_spectrum(self, index, flux, label, path=None):
        """Swap in a continuum-normalised version of spectrum `index`."""
        sp = self.spectra[index]
        sp.update(f=flux, label=label, norm=True, path=path)
        self.redraw()

    def open_normalise(self):
        if not self.spectra:
            messagebox.showinfo("HERMES", "Plot a spectrum first.", parent=self)
            return
        index = 0
        if len(self.spectra) > 1:
            index = self._choose_spectrum()
            if index is None:
                return
        from .norm import NormalizeWindow
        sp = self.spectra[index]
        NormalizeWindow(self, sp["label"], sp["w"], sp["f"], sp.get("path"),
                        apply_cb=lambda nf, label, path: self.replace_spectrum(index, nf, label, path))

    def _choose_spectrum(self):
        win = tk.Toplevel(self)
        win.title("Which spectrum?")
        win.transient(self)
        var = tk.StringVar(value=self.spectra[0]["label"])
        ttk.Label(win, text="Spectrum to normalise").pack(padx=12, pady=(12, 4))
        ttk.Combobox(win, textvariable=var, values=[s["label"] for s in self.spectra],
                     state="readonly", width=48).pack(padx=12)
        out = {"i": None}

        def ok():
            out["i"] = [s["label"] for s in self.spectra].index(var.get())
            win.destroy()
        ttk.Button(win, text="OK", command=ok).pack(pady=12)
        win.grab_set()
        self.wait_window(win)
        return out["i"]

    def save_figure(self):
        f = filedialog.asksaveasfilename(defaultextension=".png", parent=self, initialfile="spectra",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if f:
            self.fig.savefig(f, dpi=200)

    def open_stack(self):
        if len(self.spectra) < 2:
            messagebox.showinfo("HERMES", "Plot at least two spectra first.", parent=self)
            return
        from .stack import StackWindow
        StackWindow(self)

    def open_lines(self):
        from .lines import LinePreviewWindow
        LinePreviewWindow(self)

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
        for k, sp in enumerate(self.spectra):
            label, w, f = sp["label"], sp["w"], sp["f"]
            y = f / np.nanmedian(f) if (self.norm.get() and not sp["norm"]) else f
            y = y + k * off
            ax.plot(w, y, lw=0.6, label=label)
            sel = np.ones(w.size, bool)
            if lo is not None:
                sel &= w >= lo
            if hi is not None:
                sel &= w <= hi
            ys.append(y[sel & np.isfinite(y)])
        ax.set_xlabel("Wavelength (Å)")
        ax.set_ylabel("Normalised flux" if self.norm.get() else "Flux")
        if self.spectra:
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
            if self.legend.get() and len(self.spectra) <= 25:
                ax.legend(fontsize=7, loc="upper right")
        else:
            ax.text(0.5, 0.5, self.message or "Select rows in the table and press “Plot selected”",
                    transform=ax.transAxes, ha="center", va="center", wrap=True, color="0.4")
        self.canvas.draw()
        try:
            self.toolbar.update()          # reset the zoom history ...
            self.toolbar.push_current()    # ... so Home returns to this autoscaled view
        except Exception:
            pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("HERMES archive")
        self.geometry("1280x740")
        self.df: pd.DataFrame | None = None
        self.obs = pd.DataFrame()
        self.search_info: dict = {}
        self.q: queue.Queue = queue.Queue()
        self._build()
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

        right = ttk.LabelFrame(top, text="Options", padding=6)
        right.pack(side="left", fill="y", padx=(8, 0))
        self.radius = tk.StringVar(value=str(ha.DEFAULT_RADIUS_ARCSEC))
        self.only_prog = tk.StringVar()
        self.calib = tk.BooleanVar(value=False)
        self.product = tk.StringVar(value="merged")
        self.outdir = tk.StringVar(value=str(Path.home() / "HERMES_data"))
        r = 0
        for lab, var in (("Radius (arcsec)", self.radius), ("Only program ID", self.only_prog)):
            ttk.Label(right, text=lab).grid(row=r, column=0, sticky="w")
            ttk.Entry(right, textvariable=var, width=10).grid(row=r, column=1, sticky="w", pady=2)
            r += 1
        ttk.Checkbutton(right, text="Include calibrations", variable=self.calib).grid(
            row=r, column=0, columnspan=2, sticky="w"); r += 1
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
            self.tree.heading(c, text=c)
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

    def _browse(self):
        d = filedialog.askdirectory(initialdir=self.outdir.get() if Path(self.outdir.get()).exists() else None)
        if d:
            self.outdir.set(d)

    def _open_dir(self):
        """Use spectra already on disk instead of an archive query."""
        d = filedialog.askdirectory(title="Directory with HERMES spectra (.fits)", parent=self)
        if not d:
            return
        recursive = messagebox.askyesno("Open directory", "Also search subdirectories?", parent=self)
        self._busy("Reading FITS headers…")

        def work():
            try:
                df = ha.scan_directory(d, recursive)
                if df.empty:
                    self.q.put(("error", f"No 1-D HERMES spectra found in {d}"))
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

        def work():
            try:
                obs = ha.run_queries(self.df, qs, radius_arcsec=radius, program=prog,
                                     include_calibration=self.calib.get(),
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
                    w, f, _ = ha.read_spectrum(path)
                    snr = row["snr"] if "snr" in row.index and pd.notna(row["snr"]) else None
                    bjd = row["bjd"] if pd.notna(row["bjd"]) else None
                    self.q.put(("spectrum", (label, w, f, path, False, snr, bjd)))
                    ok += 1
                except Exception as e:
                    self.q.put(("log", f"Cannot plot {label}: {e}"))
            self.q.put(("plotted", ok))
        threading.Thread(target=work, daemon=True).start()

    def _status_work(self, obs):
        try:
            self.q.put(("reduced", (obs, ha.reduced_status(obs))))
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
                    for i, row in p.iterrows():
                        vals = [("" if pd.isna(row[c]) else
                                 f"{row[c]:.2f}" if c == "sep_arcsec" else
                                 self._fmt_snr(row[c], row["snr_src"]) if c == "snr" else row[c]) for c in TABLE_COLS]
                        self.tree.insert("", "end", iid=str(i), values=vals)
                    counts = ", ".join(f"{k}: {v}" for k, v in p.groupby("query", sort=False).size().items())
                    self._log(f"{len(p)} observations ({counts or 'none'})")
                    self._idle(f"{len(p)} observations")
                    if len(p):
                        threading.Thread(target=self._status_work, args=(p,), daemon=True).start()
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


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

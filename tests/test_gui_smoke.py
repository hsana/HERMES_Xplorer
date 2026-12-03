"""Open every window once with real widgets, so a broken GUI is caught before a user does."""
import gc
import time

import pytest

tk = pytest.importorskip("tkinter")

from hermes_xplorer import archive as ha, gui, lines, norm, stack
from conftest import LAM, synth_flux


@pytest.fixture
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    r.withdraw()
    yield r
    r.destroy()
    gc.collect()      # free Tk images here: a worker thread must never be the one to finalise them


def _plotwin(root, n=3):
    pw = gui.PlotWindow(root)
    for i in range(n):
        pw.add(f"{1000 + i} STAR", LAM, synth_flux(v=10 * i, seed=i), None, False, 50.0 + i, 2459000.0 + i)
    return pw


def test_plot_normalise_lines_stack_windows(root):
    pw = _plotwin(root)
    pw.update()
    assert len(pw.ax.lines) == 3
    nw = norm.NormalizeWindow(root, "x", LAM, synth_flux(), None,
                              apply_cb=lambda nf, label, path: pw.replace_spectrum(0, nf, label, path))
    nw.update()
    assert len(nw.anchors) > 20 and nw.norm is not None
    nw.apply()
    assert pw.spectra[0]["norm"] is True
    nw.user_masks.append((4800.0, 4900.0))
    nw._draw_masks()
    nw.telluric.set(False)
    nw.auto()
    assert not any(4800 <= x <= 4900 for x, _ in nw.anchors)
    nw.destroy()
    lw = lines.LinePreviewWindow(pw)
    lw.update()
    n_marked = sum(len(a.texts) for a in lw.fig.axes)
    assert n_marked > 0                        # neighbouring lines are labelled by default
    lw.mark.set(False)
    lw.redraw()
    lw.update()
    assert sum(len(a.texts) for a in lw.fig.axes) < n_marked
    lw.destroy()
    sw = stack.StackWindow(pw)
    sw.update()
    assert sw.result["n"] == 3
    sw.align.set(True)
    sw.redraw()
    assert sw.result["shifts"][2] == pytest.approx(20, abs=4)
    sw.destroy()


def test_batch_blind_and_visual(root, fake_archive, tmp_path):
    df = ha.load_overview()
    obs = ha.run_query(df, ha.Query("prog", 10))
    rows = [r for _, r in obs.iterrows() if r["unseq"] in (1001, 1002)]
    out = tmp_path / "out"
    d = norm.BatchNormalizeDialog(root, rows, out, None)
    d.mode.set("blind")
    d.telluric.set(False)
    gc.collect()
    d.start()
    t0 = time.time()
    while d.running and time.time() - t0 < 60:
        root.update()
        time.sleep(0.05)
    for _ in range(10):
        root.update()
    summary = out / "prog_10" / "normalised" / "normalisation_summary.csv"
    assert summary.is_file() and (out / "prog_10" / "normalised" / "provenance.json").is_file(), \
        d.log.get("1.0", "end")
    d.destroy()

    out2 = tmp_path / "out2"
    d2 = norm.BatchNormalizeDialog(root, rows, out2, None)
    d2.mode.set("visual")
    seen = []

    def drive():
        for w in d2.winfo_children():
            if isinstance(w, norm.NormalizeWindow):
                seen.append(w.batch)
                w._finish("accept" if len(seen) == 1 else "skip")
                break
        d2.after(300, drive)
    d2.after(500, drive)
    d2.start()
    t0 = time.time()
    while (len(seen) < 2 or d2.running) and time.time() - t0 < 60:
        root.update()
        time.sleep(0.05)
    assert seen == ["1/2", "2/2"]
    assert len(list((out2 / "prog_10" / "normalised").glob("*_norm.fits"))) == 1
    d2.destroy()


def test_main_window_overview_label_and_refresh(root, fake_archive):
    app = gui.App()
    try:
        t0 = time.time()
        while app.df is None and time.time() - t0 < 30:
            app.update()
            time.sleep(0.05)
        assert app.df is not None and "cache created" in app.overview_text.get()
        first = app.overview_text.get()
        app._refresh()
        t0 = time.time()
        while app.b_refresh.instate(["disabled"]) and time.time() - t0 < 30:
            app.update()
            time.sleep(0.05)
        assert app.df.attrs["from_cache"] is False and "cache created" in app.overview_text.get()
        assert first.startswith("Overview:")
    finally:
        app.destroy()


def test_line_preview_layout_and_widths(root):
    pw = _plotwin(root, n=2)
    lw = lines.LinePreviewWindow(pw)
    lw.update()
    panels = [a for a in lw.fig.axes if a.get_visible() and a.get_title()]
    assert lw.ncols.get() == "5"
    rows = {round(a.get_position().y0, 3) for a in panels}
    assert len(panels) == 28 and len(rows) == 6                  # 28 lines: 6 rows of up to 5
    assert all(abs(a.get_xlim()[1] - 500) < 1 for a in panels)   # +-500 km/s everywhere
    lw.set_widths({"Hα 6563": 1500.0})
    lw.update()
    ha_panel = next(a for a in lw.fig.axes if a.get_title() == "Hα 6563")
    assert ha_panel.get_xlim()[1] == pytest.approx(1500)
    assert lines.load_widths()["Hα 6563"] == 1500.0              # remembered
    dlg = lines.LineWidthsDialog(lw)
    dlg.update()
    dlg.all.set("300")
    dlg._set_all()
    assert dlg.apply() is True
    assert all(abs(a.get_xlim()[1] - 300) < 1 for a in lw.fig.axes if a.get_visible() and a.get_title())
    dlg.vars["Hβ 4861"].set("5")                                  # invalid: refused, nothing changes
    import tkinter.messagebox as mb
    mb.showerror = lambda *a, **k: None
    assert dlg.apply() is False
    dlg.destroy()
    lw.destroy()


def test_select_spectra_drives_plot_lines_and_stack(root):
    pw = _plotwin(root, n=4)
    lw = lines.LinePreviewWindow(pw)
    pw.lines_win = lw
    lw.update()
    assert len(pw.ax.lines) == 4 and pw.count_text.get() == "4 of 4 shown"
    pw.open_selector()
    sel = pw.selector
    pw.open_selector()                          # a second click re-uses the open dialog
    assert pw.selector is sel
    sel.update()
    assert len(sel.vars) == 4 and sel.count.get() == "4 of 4 shown"
    colour_of = {sp["label"]: sp["cid"] for sp in pw.spectra}
    sel._set(lambda sp: sp["label"].startswith(("1000", "1002")))          # keep two
    pw.update()
    assert [sp["label"][:4] for sp in pw.visible_spectra()] == ["1000", "1002"]
    assert len(pw.ax.lines) == 2 and pw.count_text.get() == "2 of 4 shown"
    assert [ln.get_color() for ln in pw.ax.lines] == ["C0", "C2"]           # colours stay with their spectrum
    lw.update()
    first = next(a for a in lw.fig.axes if a.get_visible() and a.get_title())
    assert len(first.lines) >= 2 and {ln.get_color() for ln in first.lines if ln.get_label()[:4] in ("1000", "1002")} == {"C0", "C2"}
    sel.filter.set("1001")
    sel._only_matching()
    assert [sp["label"][:4] for sp in pw.visible_spectra()] == ["1001"]
    sel._set(lambda sp: sp["show"] or sp["label"].startswith("1003"))      # "add matching"-style rule
    assert len(pw.visible_spectra()) == 2
    sel._set(lambda sp: not sp["show"])                                     # invert
    assert len(pw.visible_spectra()) == 2
    sel._set(lambda sp: False)
    assert pw.visible_spectra() == [] and "No spectrum selected" in "".join(t.get_text() for t in pw.ax.texts)
    lw.update()
    assert not any(a.get_visible() and a.get_title() for a in lw.fig.axes)
    sel._set(lambda sp: True)
    pw.add("1004 NEW", LAM, synth_flux(seed=9), None, False, 60.0, 2459005.0)   # new spectra appear in the dialog
    assert len(sel.vars) == 5 and len(pw.visible_spectra()) == 5
    sw = stack.StackWindow(pw)
    sw.update()
    assert sw.result["n"] == 5
    sel._set(lambda sp: sp["label"].startswith(("1000", "1001")))
    sw.redraw()
    assert sw.result["n"] == 2                                              # "Update" follows the selection
    sw.destroy()
    sel.destroy()
    lw.destroy()


def test_line_preview_rows_columns_and_pages(root, tmp_path):
    pw = _plotwin(root, n=2)
    lw = lines.LinePreviewWindow(pw)
    lw.update()
    assert lw.n_pages == 1 and lw.page_text.get() == "page 1/1"
    lw.ncols.set("6")
    lw.nrows.set("2")                                   # 12 panels per page -> 28 lines need 3 pages
    lw.redraw()
    lw.update()
    titles = lambda: [a.get_title() for a in lw.fig.axes if a.get_visible() and a.get_title()]
    assert lw.n_pages == 3 and len(titles()) == 12
    assert len({round(a.get_position().y0, 3) for a in lw.fig.axes if a.get_visible()}) == 2
    page1 = titles()
    lw.turn_page(1)
    lw.update()
    assert lw.page == 1 and titles() != page1 and lw.page_text.get() == "page 2/3"
    lw.turn_page(5)                                      # clamped to the last page
    assert lw.page == 2 and len(titles()) == 28 - 24
    lw.turn_page(-9)
    assert lw.page == 0
    out = tmp_path / "all.pdf"
    from tkinter import filedialog
    filedialog.asksaveasfilename = lambda **k: str(out)
    lw.save_all_pages()
    assert out.is_file() and out.read_bytes().count(b"/Type /Page\n") + out.read_bytes().count(b"/Type /Page ") + out.read_bytes().count(b"/Type /Page/") >= 3
    assert lw.page == 0                                  # the page shown before saving is restored
    lw.nrows.set("")                                     # blank = automatic again
    lw.ncols.set("5")
    lw.redraw()
    assert lw.n_pages == 1 and len(titles()) == 28
    lw.destroy()


def test_for_daniel_menu_and_raw_option(root, fake_archive, monkeypatch):
    from hermes_xplorer import update
    shown = []
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda t, m, **k: shown.append(("info", m)))
    monkeypatch.setattr(gui.messagebox, "showwarning", lambda t, m, **k: shown.append(("warn", m)))
    monkeypatch.setattr(update, "check", lambda: {
        "status": "update_available", "installed": "0.2.0", "latest": "0.3.0",
        "message": "A newer version is available: 0.3.0 (installed 0.2.0).", "how_to_update": "git pull"})
    app = gui.App()
    try:
        menu = app.nametowidget(app["menu"])
        assert menu.entrycget(0, "label") == "For Daniel"
        sub = app.nametowidget(menu.entrycget(0, "menu"))
        assert "up to date" in sub.entrycget(0, "label")
        t0 = time.time()
        while app.df is None and time.time() - t0 < 30:
            app.update(); time.sleep(0.05)
        sub.invoke(0)
        t0 = time.time()
        while not shown and time.time() - t0 < 10:
            app.update(); time.sleep(0.05)
        assert shown and shown[0][0] == "warn" and "git pull" in shown[0][1]
        # raw search: night query lists the calibration frame too, and Copy switches to raw
        app.raw.set(True); app._raw_toggled()
        assert app.product.get() == "raw"
        app.text.delete("1.0", "end"); app.text.insert("1.0", "night:20200101\n")
        app._search()
        t0 = time.time()
        while "reduced" not in app.obs and time.time() - t0 < 20:
            app.update(); time.sleep(0.05)
        assert sorted(app.obs["unseq"]) == [1001, 3001]
        t0 = time.time()
        while app.obs["reduced"].isna().any() if "reduced" in app.obs else True:
            app.update(); time.sleep(0.05)
            if time.time() - t0 > 20: break
        assert set(app.obs["reduced"]) <= {"missing", "ok"}
    finally:
        app.destroy()


def test_table_sorts_on_columns(root, fake_archive):
    app = gui.App()
    try:
        t0 = time.time()
        while app.df is None and time.time() - t0 < 30:
            app.update(); time.sleep(0.05)
        obs = ha.run_queries(app.df, [ha.Query("prog", 10)])
        app.q.put(("found", obs))
        t0 = time.time()
        while len(app.tree.get_children()) < 3 and time.time() - t0 < 10:
            app.update(); time.sleep(0.05)
        col = lambda c: [app.tree.set(i, c) for i in app.tree.get_children()]
        app._sort_by("unseq")
        assert col("unseq") == ["1001", "1002", "1003"]
        app._sort_by("unseq")                                   # second click reverses
        assert col("unseq") == ["1003", "1002", "1001"]
        assert "▼" in app.tree.heading("unseq", "text")
        app._sort_by("snr")                                     # empty S/N cells stay last
        assert col("snr")[-1] == ""
        app._sort_by("snr", descending=True)
        assert col("snr")[-1] == ""
        # row identity is preserved: the iid still indexes self.obs
        first = app.tree.get_children()[0]
        assert str(app.obs.iloc[int(first)]["unseq"]) == app.tree.set(first, "unseq")
        app._sort_by("object")
        assert app.tree.heading("unseq", "text") == "unseq"
    finally:
        app.destroy()


def test_sort_key_orders_numbers_and_text():
    keys = ["10", "9", "~55.0", "", "abc", "Abd", "2.5"]
    assert sorted(keys, key=gui.sort_key) == ["2.5", "9", "10", "~55.0", "abc", "Abd", ""]


def test_other_archives_dialog_search_retrieve_open(root, fake_archive, monkeypatch, tmp_path):
    from hermes_xplorer import vo
    from test_vo import FakeNet, _Ctx
    from conftest import write_eso_spectrum
    spec = tmp_path / "one.fits"
    write_eso_spectrum(spec, synth_flux(seed=2), unit="angstrom", instrume="UVES")
    blob = spec.read_bytes()

    class Net(FakeNet):
        def __call__(self, req, timeout):
            url = req.full_url
            if "dataportal.eso.org" in url:
                return _Ctx(blob)
            return super().__call__(req, timeout)

    monkeypatch.setattr(vo, "_open", Net())
    monkeypatch.setattr(vo.time, "sleep", lambda s: None)
    asked = []
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda t, m, **k: asked.append(m) or True)
    app = gui.App()
    try:
        t0 = time.time()
        while app.df is None and time.time() - t0 < 30:
            app.update(); time.sleep(0.05)
        app.outdir.set(str(tmp_path / "out"))
        app.text.delete("1.0", "end"); app.text.insert("1.0", "161.1875 -59.5651\n")
        dlg = gui.ArchivesDialog(app)
        for k in ("cadc", "mast"):
            dlg.use[k].set(False)
        dlg._search()
        t0 = time.time()
        while not len(dlg.tree.get_children()) and time.time() - t0 < 20:
            app.update(); time.sleep(0.05)
        assert len(dlg.tree.get_children()) == 2
        pub = {dlg.tree.set(i, "obsmode"): dlg.tree.set(i, "public") for i in dlg.tree.get_children()}
        assert pub == {"UVES": "yes", "FEROS": "proprietary"}
        dlg._sort("obsmode")
        assert [dlg.tree.set(i, "obsmode") for i in dlg.tree.get_children()] == ["FEROS", "UVES"]
        dlg._retrieve()                                      # nothing selected = every public spectrum
        t0 = time.time()
        while dlg.status is None and time.time() - t0 < 20:
            app.update(); time.sleep(0.05)
        assert "1 public spectra" in asked[0] and "1 proprietary" in asked[0]
        assert dlg.status["status"].tolist() == ["copied"]
        assert (tmp_path / "out" / "coord_161.18750_-59.56510" / "ESO" / "ADP.2012-A.fits").is_file()
        dlg._open()                                          # the retrieved file is read like any other
        t0 = time.time()
        while "reduced" not in app.obs and time.time() - t0 < 20:
            app.update(); time.sleep(0.05)
        assert app.obs["obsmode"].tolist() == ["UVES"] and app.obs["night"].tolist() == ["ESO"]
        dlg.destroy()
    finally:
        app.destroy()


def test_tables_show_ra_dec_columns(root, fake_archive):
    assert "ra" in gui.TABLE_COLS and "dec" in gui.TABLE_COLS and "ra" in gui.ARCH_COLS and "dec" in gui.ARCH_COLS
    assert gui.fmt_coord(341.5) == "341.50000" and gui.fmt_coord("22:46:11") == "22:46:11"
    app = gui.App()
    try:
        t0 = time.time()
        while app.df is None and time.time() - t0 < 30:
            app.update(); time.sleep(0.05)
        obs = ha.run_queries(app.df, [ha.Query("prog", 10)])
        app.q.put(("found", obs))
        t0 = time.time()
        while len(app.tree.get_children()) < 3 and time.time() - t0 < 10:
            app.update(); time.sleep(0.05)
        first = app.tree.get_children()[0]
        assert app.tree.set(first, "ra") == "341.50000" and app.tree.set(first, "dec") == "40.10000"
        app._sort_by("ra", descending=True)                        # numeric sort works on the new columns
        assert [app.tree.set(i, "ra") for i in app.tree.get_children()] == ["341.50020", "341.50010", "341.50000"]
    finally:
        app.destroy()

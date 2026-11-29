"""Open every window once with real widgets, so a broken GUI is caught before a user does."""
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
    d.start()
    t0 = time.time()
    while d.running and time.time() - t0 < 60:
        root.update()
        time.sleep(0.05)
    for _ in range(10):
        root.update()
    summary = out / "prog_10" / "normalised" / "normalisation_summary.csv"
    assert summary.is_file() and (out / "prog_10" / "normalised" / "provenance.json").is_file()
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

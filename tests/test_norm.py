import json

import numpy as np
import pytest
from astropy.io import fits

from hermes_xplorer import archive as ha
from hermes_xplorer import norm
from conftest import LAM, synth_flux, write_spectrum

MID = (LAM > 5100) & (LAM < 5400)


def test_continuum_kinds_and_edges():
    anchors = [(4000.0, 1.0), (5000.0, 2.0), (6000.0, 1.0)]
    w = np.array([3900.0, 4500.0, 5000.0, 6100.0])
    for kind in norm.KINDS:
        c = norm.continuum_from_anchors(w, anchors, kind)
        assert c[0] == 1.0 and c[-1] == 1.0 and c[2] == pytest.approx(2.0)   # constant outside
    assert np.isnan(norm.continuum_from_anchors(w, [])).all()
    assert norm.continuum_from_anchors(w, [(5000.0, 3.0)]).tolist() == [3.0] * 4


def test_auto_anchors_normalise_synthetic():
    f = synth_flux()
    an = norm.compute_anchors(LAM, f, {"telluric": False, "balmer": False})
    nf, c = norm.normalise(LAM, f, an)
    assert abs(np.nanmedian(nf[MID]) - 1.0) < 0.01 and len(an) > 20
    m = norm.quality_metrics(LAM, nf, (5100.0, 5400.0))
    assert abs(m["median_cont"] - 1) < 0.01 and m["rms_cont"] < 0.03


def test_masks_keep_anchors_out():
    f = synth_flux()
    params = {"telluric": False, "balmer": False, "user_masks": [(4800.0, 4950.0)]}
    an = norm.compute_anchors(LAM, f, params)
    assert not any(4800 <= x <= 4950 for x, _ in an)
    nf, _ = norm.normalise(LAM, f, an)
    assert abs(np.nanmedian(nf[MID]) - 1.0) < 0.01          # the continuum still bridges the gap
    assert norm.pixel_mask(np.array([4850.0, 5000.0]), [(4800.0, 4950.0)]).tolist() == [True, False]
    rng = norm.mask_ranges({"telluric": True, "balmer": True, "user_masks": [(1.0, 2.0)]})
    assert (1.0, 2.0) in rng and norm.TELLURIC_BANDS[0] in rng and norm.BALMER_MASKS[0] in rng


def test_template_reuse_on_another_spectrum(tmp_path):
    a = synth_flux(seed=1)
    an = norm.compute_anchors(LAM, a, {"telluric": False})
    side = tmp_path / "t.json"
    norm.save_sidecar(side, an, {"telluric": False, "user_masks": [(4800.0, 4900.0)]})
    p = norm.load_template(side)
    assert p["template_x"] == [x for x, _ in sorted(an)] and p["user_masks"] == [[4800.0, 4900.0]]
    b = 3.0 * synth_flux(seed=2)                           # same shape, different flux level
    an2 = norm.compute_anchors(LAM, b, p)
    nf, _ = norm.normalise(LAM, b, an2)
    assert abs(np.nanmedian(nf[MID]) - 1.0) < 0.02
    assert len(an2) >= 0.8 * len(p["template_x"])      # most template positions are usable


def test_save_normalised_keeps_header(tmp_path):
    src = tmp_path / "in.fits"
    write_spectrum(src, synth_flux(), obj="STARX")
    an = norm.compute_anchors(LAM, synth_flux(), {"telluric": False})
    nf, _ = norm.normalise(LAM, synth_flux(), an)
    out = tmp_path / "out_norm.fits"
    norm.save_normalised(out, LAM, nf, src, an, "pchip")
    h = fits.open(out)
    assert h[0].header["OBJECT"] == "STARX" and h[0].header["CRVAL1"] == pytest.approx(np.log(LAM[0]))
    assert "Continuum-normalised" in str(h[0].header["HISTORY"])
    assert np.allclose(h[0].data, nf, equal_nan=True)
    txt = tmp_path / "o.txt"
    norm.save_normalised(txt, LAM, nf)
    assert txt.read_text().startswith("# wavelength_A")


def test_normalise_and_save_writes_everything(fake_archive, tmp_path):
    df = ha.load_overview()
    row = ha.run_query(df, ha.Query("prog", 10)).iloc[0]
    path = ha.find_spectrum(row)
    w, f, _ = ha.read_spectrum(path)
    params = {**norm.DEFAULT_PARAMS, "telluric": False}
    an = norm.compute_anchors(w, f, params)
    rec = norm.normalise_and_save(row, path, w, f, an, "pchip", tmp_path / "out", True, params)
    fits_out, png = norm.batch_paths(row, tmp_path / "out")
    assert fits_out.is_file() and png.is_file() and norm.sidecar_path(fits_out).is_file()
    side = json.loads(norm.sidecar_path(fits_out).read_text())
    assert side["kind"] == "pchip" and len(side["anchors"]) == len(an) and side["quality"]["median_cont"] > 0
    assert rec["unseq"] == 1001 and rec["flag"] == "" and rec["n_anchors"] == len(an)

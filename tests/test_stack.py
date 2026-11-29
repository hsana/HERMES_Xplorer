import numpy as np
import pytest
from astropy.io import fits

from hermes_xplorer import stack
from conftest import LAM, synth_flux


def spectra(vs):
    return [{"label": f"s{i}", "w": LAM, "f": synth_flux(v=v, seed=i), "norm": False, "snr": 100.0,
             "bjd": 2450000.0 + i} for i, v in enumerate(vs)]


def test_measure_shift_sign_and_size():
    ref = synth_flux(0, seed=1)
    for v in (-60.0, -10.0, 0.0, 25.0, 80.0):
        got = stack.measure_shift(LAM, ref, LAM, synth_flux(v, seed=2), 4400.0, 4600.0)
        assert got == pytest.approx(v, abs=3.0)


def test_stack_aligns_lines():
    sp = spectra((0, 40, -60, 80))
    aligned = stack.stack_spectra(sp, align=True, align_range=(4400.0, 4600.0))
    plain = stack.stack_spectra(sp, align=False)
    assert aligned["shifts"][0] == 0.0 and aligned["shifts"][3] == pytest.approx(80, abs=3)
    g = aligned["w"]
    narrow = (g > 4468) & (g < 4475)                   # the 0.6 A line smears when unaligned
    cont = (g > 4900) & (g < 5000)

    def depth(res):
        return 1 - np.nanmin(res["flux"][narrow]) / np.nanmedian(res["flux"][cont])
    assert depth(aligned) > depth(plain) + 0.05
    assert aligned["n"] == 4 and np.isfinite(aligned["flux"]).mean() > 0.99


def test_stack_weights_and_validation():
    sp = spectra((0, 0))
    sp[1]["snr"] = 10.0
    r = stack.stack_spectra(sp, weights="snr")
    assert r["weights"][0] > r["weights"][1]
    with pytest.raises(ValueError):
        stack.stack_spectra([])


def test_dynamic_spectrum_shape():
    sp = spectra((0, 30, -30))
    res = stack.stack_spectra(sp)
    v, img = stack.dynamic_spectrum(res["w"], res["aligned"], [False] * 3, 4861.33, 1500.0, nv=120)
    assert img.shape == (3, 120) and np.isfinite(img).mean() > 0.9
    # a line beyond the synthetic wavelength range (4000-7000 A) is not covered
    _, img2 = stack.dynamic_spectrum(res["w"], res["aligned"], [False] * 3, 7065.19, 1200.0, nv=50)
    assert np.isfinite(img2).sum() == 0


def test_save_stack_fits_roundtrip(tmp_path):
    res = stack.stack_spectra(spectra((0, 10)))
    out = tmp_path / "s.fits"
    stack.save_stack(out, res["w"], res["flux"], info="2 spectra")
    h = fits.open(out)
    assert h[0].header["CTYPE1"] == "log(wavelength)" and "Stacked" in str(h[0].header["HISTORY"])
    w = np.exp(h[0].header["CRVAL1"] + np.arange(h[0].data.size) * h[0].header["CDELT1"])
    assert np.allclose(w, res["w"], rtol=1e-6)

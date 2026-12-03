"""Shared fixtures: synthetic HERMES-like spectra and a fake archive (no /STER needed)."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from hermes_xplorer import archive as ha

C = 299792.458
LAM = np.exp(np.arange(np.log(4000.0), np.log(7000.0), 5.2e-6))   # log grid like the real data


def synth_flux(v=0.0, seed=0, snr=100.0, lines=((4471.48, 0.4, 0.6), (4861.33, 0.5, 2.0), (4500.0, 0.3, 0.5))):
    """Sloped continuum with a few Gaussian absorption lines shifted by v km/s, plus noise."""
    rng = np.random.default_rng(seed)
    f = 1000.0 * (LAM / 5000.0) ** -1.5
    for l0, depth, width in lines:
        f = f * (1 - depth * np.exp(-0.5 * ((LAM - l0 * (1 + v / C)) / width) ** 2))
    return f * (1 + rng.normal(0, 1 / snr, LAM.size))


def write_spectrum(path, flux, obj="STAR", bjd=2450000.0, date="2020-01-01T00:00:00", snr65=None,
                   prog=10, obsmode="HRF_OBJ"):
    hdr = fits.Header()
    hdr.update({"CTYPE1": "log(wavelength)", "CRPIX1": 1.0, "CRVAL1": float(np.log(LAM[0])),
                "CDELT1": float(np.log(LAM[1] / LAM[0])), "OBJECT": obj, "DATE-AVG": date,
                "BJD": bjd, "BVCOR": -9.3, "EXPTIME": 900.0, "PROG_ID": prog, "OBSMODE": obsmode,
                "RA": 341.5, "DEC": 40.1})
    if snr65 is not None:
        hdr["SNR65"] = snr65
    fits.PrimaryHDU(np.asarray(flux, dtype="f8"), header=hdr).writeto(path, overwrite=True)


def write_eso_spectrum(path, flux, unit="nm", obj="HD93250", instrume="UVES", snr=120.0, column="FLUX",
                       specsys="TOPOCENT", mjd=55982.5):
    """ESO Phase 3 layout: empty primary HDU + one-row binary table with WAVE and a flux column."""
    scale = {"nm": 0.1, "angstrom": 1.0}[unit]
    n = len(flux)
    wave = (LAM * scale)[:n]
    hdr = fits.Header()
    hdr.update({"OBJECT": obj, "INSTRUME": instrume, "DATE-OBS": "2012-02-25T08:06:06.174",
                "MJD-OBS": mjd, "EXPTIME": 180.0, "SNR": snr, "SPECSYS": specsys,
                "PROG_ID": "088.D-0424(D)", "RA": 161.19, "DEC": -59.57, "PRODCATG": "SCIENCE.SPECTRUM"})
    cols = [fits.Column(name="WAVE", format=f"{n}D", unit=unit, array=wave[None, :]),
            fits.Column(name=column, format=f"{n}D", array=np.asarray(flux, dtype="f8")[None, :])]
    fits.HDUList([fits.PrimaryHDU(header=hdr),
                  fits.BinTableHDU.from_columns(cols, name="SPECTRUM")]).writeto(path, overwrite=True)


def write_espadons(path, obj="HD 148937"):
    """ESPaDOnS 'i' product: 12 rows = 4 blocks of (wavelength nm, intensity, error); the first block
    is the continuum-normalised intensity. Three orders, the middle one overlapping its neighbours."""
    orders = [np.linspace(400.0, 410.0, 200), np.linspace(409.0, 420.0, 220), np.linspace(419.0, 430.0, 220)]
    wave = np.concatenate(orders)
    norm_i = 1.0 - 0.3 * np.exp(-0.5 * ((wave - 410.0) / 0.1) ** 2)
    unnorm = norm_i * (2.0 + 0.01 * (wave - 400.0))
    err = np.full_like(wave, 0.01)
    block_n = [wave, norm_i, err]
    block_u = [wave * (1 + 3e-6), unnorm, err]
    data = np.vstack(block_n + block_u + block_n + block_u).astype("f4")
    hdr = fits.Header()
    hdr.update({"OBJECT": obj, "INSTRUME": "ESPaDOnS", "DATE-OBS": "2009-05-03", "MJD-OBS": 54954.5256,
                "EXPTIME": 680.0})
    fits.PrimaryHDU(data, header=hdr).writeto(path, overwrite=True)


OVERVIEW_HEADER = ("#unseq prog_id obsmode bvcor observer object ra dec bjd exptime pmtotal date-avg airmass filename\n"
                   "#i i a20 >f8 a50 a50 >f8 >f8 >f8 >f8 >f8 a30 >f8 a200\n")


@pytest.fixture
def fake_archive(tmp_path, monkeypatch):
    """A tiny archive: 3 exposures of STAR (prog 10), 1 of OTHER (prog 5), 1 calibration.

    Reduced spectra exist for unseq 1001 and 1002 only. Caches go to tmp_path.
    """
    root = tmp_path / "STER" / "mercator" / "hermes"
    rows = [  # unseq prog obsmode object ra dec bjd night
        (1001, 10, "HRF_OBJ", "HD  36861", 341.5000, 40.1000, 2459000.1, "20200101"),
        (1002, 10, "HRF_OBJ", "HD36861", 341.5001, 40.1001, 2459001.1, "20200102"),
        (1003, 10, "HRF_OBJ", "HD 36861", 341.5002, 40.1002, 2459002.1, "20200103"),
        (2001, 5, "HRF_OBJ", "OTHER", 10.0, -20.0, 2459003.1, "20200104"),
        (3001, -1, "BIAS", "CALIBRATION", float("nan"), float("nan"), float("nan"), "20200101"),
    ]
    lines = []
    for u, prog, mode, obj, ra, dec, bjd, night in rows:
        (root / night / "raw").mkdir(parents=True, exist_ok=True)
        lines.append(f"{u}\t{prog}\t{mode}\t1.0\tobs\t{obj}\t{ra}\t{dec}\t{bjd}\t900.0\t1.0\t"
                     f"2020-01-0{night[-1]}T00:00:00\t1.1\t/STER/mercator/hermes/{night}/raw/{u}_{mode}.fits")
    (root / "HermesFullDataOverview.tsv").write_text(OVERVIEW_HEADER + "\n".join(lines) + "\n")
    for u, night, snr65 in ((1001, "20200101", 55.0), (1002, "20200102", None)):
        (root / night / "reduced").mkdir(parents=True, exist_ok=True)
        write_spectrum(root / night / "reduced" / f"{u:08d}_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits",
                       synth_flux(seed=u), obj="HD36861", bjd=2459000.1 + (u - 1001), snr65=snr65)
    monkeypatch.setattr(ha, "ARCHIVE", root)
    monkeypatch.setattr(ha, "LOCAL_OVERVIEW", tmp_path / "no_local_overview.tsv")
    monkeypatch.setattr(ha, "CACHE_DIR", tmp_path / "cache")
    return root


@pytest.fixture(autouse=True)
def isolated_line_config(tmp_path, monkeypatch):
    """Never read or write the user's saved line-panel widths during tests."""
    from hermes_xplorer import lines
    monkeypatch.setattr(lines, "CONFIG_FILE", tmp_path / "config" / "line_widths.json")

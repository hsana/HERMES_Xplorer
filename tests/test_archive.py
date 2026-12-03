import datetime as dt
import json
import os
import urllib.error

import numpy as np
import pandas as pd
import pytest

from hermes_xplorer import archive as ha
from conftest import write_eso_spectrum, LAM, synth_flux, write_spectrum

SESAME_TEXT = """# HD 36861\t#Q1
#=Sca=Simbad (CfA, via client/server):    1   160ms
%@ @1553191
%C.0 O8III
%J 341.50010000 +40.10010000 = 22 46 00.0  +40 06 00.4
%I.0 HD  36861
%I   BD+09  1029
%I   V* lam Ori A
#====Done====
"""


# ---- parsing -----------------------------------------------------------------
@pytest.mark.parametrize("text,kind,value", [
    ("BD+39 4926", "name", "BD+39 4926"),
    ("BD+39 4926   # target name", "name", "BD+39 4926"),
    ("341.5468 40.1073", "coord", (341.5468, 40.1073)),
    ("341.5468 40.1073   # RA Dec in degrees", "coord", (341.5468, 40.1073)),
    ("prog:10", "prog", 10),
    ("p23", "prog", 23),
    ("7", "prog", 7),
    ("HD 36861", "name", "HD 36861"),          # must not be mistaken for coordinates
    ("M 31", "name", "M 31"),
])
def test_parse_query(text, kind, value):
    q = ha.parse_query(text)
    assert (q.kind, q.value) == (kind, value)


def test_parse_query_sexagesimal_and_blank():
    q = ha.parse_query("22:46:11.2 +40:06:26   # RA Dec sexagesimal")
    assert q.kind == "coord"
    assert q.value == pytest.approx((341.5467, 40.1072), abs=1e-3)
    assert ha.parse_query("   # only a comment") is None
    assert ha.parse_query("") is None


def test_normalize_name_and_labels():
    assert ha.normalize_name("BD+39 4926") == ha.normalize_name("bd+39.4926") == "BD394926"
    assert ha.Query("prog", 10).label == "prog_10"
    assert ha.Query("name", "BD+39 4926").label == "BD+39_4926"


def test_angular_separation():
    assert ha.angular_separation_deg(10.0, 20.0, 10.0, 20.0) == pytest.approx(0, abs=1e-12)
    assert ha.angular_separation_deg(10.0, 0.0, 10.0, 1.0) == pytest.approx(1.0)
    # RA offsets shrink with cos(dec)
    assert ha.angular_separation_deg(10.0, 60.0, 11.0, 60.0) == pytest.approx(0.5, rel=1e-2)


# ---- overview and its cache -----------------------------------------------------
def test_overview_cache_lifecycle(fake_archive):
    d1 = ha.load_overview()
    assert d1.attrs["from_cache"] is False and d1.attrs["cache_created"]
    assert len(d1) == 5 and d1["science"].sum() == 4
    assert d1.attrs["cache_error"] == ""
    d2 = ha.load_overview()
    assert d2.attrs["from_cache"] is True and not d2.attrs["stale"]
    assert d2.attrs["cache_created"] == d1.attrs["cache_created"]
    # the archive table changes -> flagged stale, but not silently rebuilt
    tsv = fake_archive / "HermesFullDataOverview.tsv"
    later = tsv.stat().st_mtime + 3600
    os.utime(tsv, (later, later))
    d3 = ha.load_overview()
    assert d3.attrs["from_cache"] is True and d3.attrs["stale"] is True
    assert "NEWER" in ha.overview_summary(d3)
    d4 = ha.load_overview(refresh=True)
    assert d4.attrs["from_cache"] is False and not d4.attrs["stale"]
    assert "cache created" in ha.overview_summary(d4)


def test_overview_cache_outside_repo(fake_archive, tmp_path):
    ha.load_overview()
    assert (tmp_path / "cache" / "overview.parquet").is_file()
    repo = ha.REPO_ROOT
    assert not list(repo.rglob("*.parquet"))


# ---- queries --------------------------------------------------------------------
def test_run_query_program_and_coordinates(fake_archive):
    df = ha.load_overview()
    prog = ha.run_query(df, ha.Query("prog", 10))
    assert sorted(prog["unseq"]) == [1001, 1002, 1003] and set(prog["match"]) == {"program"}
    cone = ha.run_query(df, ha.Query("coord", (341.5, 40.1)), radius_arcsec=5)
    assert sorted(cone["unseq"]) == [1001, 1002, 1003]
    assert cone["sep_arcsec"].max() < 5
    tight = ha.run_query(df, ha.Query("coord", (341.5, 40.1)), radius_arcsec=0.1)
    assert list(tight["unseq"]) == [1001]
    assert ha.run_query(df, ha.Query("prog", 10), include_calibration=True)["unseq"].tolist() == [1001, 1002, 1003]


def test_run_query_name_uses_aliases(fake_archive, monkeypatch):
    # the cone is made too small to help: only identifiers can match
    monkeypatch.setattr(ha, "resolve_target",
                        lambda name, **k: ha.Resolved(200.0, 0.0, ["HD  36861", "BD+09 1029"], "test"))
    df = ha.load_overview()
    res = ha.run_query(df, ha.Query("name", "lam Ori"), radius_arcsec=1)
    assert sorted(res["unseq"]) == [1001, 1002, 1003] and set(res["match"]) == {"name"}


def test_run_query_survives_offline(fake_archive, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("offline")
    monkeypatch.setattr(ha, "resolve_target", boom)
    msgs = []
    res = ha.run_query(ha.load_overview(), ha.Query("name", "HD 36861"), log=msgs.append)
    assert sorted(res["unseq"]) == [1001, 1002, 1003] and any("OBJECT name only" in m for m in msgs)


def test_run_queries_records_search_info(fake_archive):
    df = ha.load_overview()
    out = ha.run_queries(df, [ha.Query("prog", 10), ha.Query("coord", (10.0, -20.0))], radius_arcsec=3)
    info = out.attrs["search"]
    assert [q["label"] for q in info["queries"]] == ["prog_10", "coord_10.00000_-20.00000"]
    assert info["radius_arcsec"] == 3 and info["overview"]["source"].endswith(".tsv")
    assert set(out["query"]) == {"prog_10", "coord_10.00000_-20.00000"}


# ---- name resolution ---------------------------------------------------------------
def test_parse_sesame():
    r = ha.parse_sesame(SESAME_TEXT)
    assert (r.ra, r.dec) == pytest.approx((341.5001, 40.1001))
    assert "V* lam Ori A" in r.aliases and "HD  36861" in r.aliases
    assert ha.parse_sesame("#! *** Nothing found ***") is None


class _Resp:
    def __init__(self, text):
        self.text = text

    def read(self):
        return self.text.encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_resolve_target_fallback_and_cache(fake_archive, monkeypatch):
    calls = []

    def fake_urlopen(url, timeout=0):
        calls.append(url)
        if "harvard" in url:
            raise urllib.error.URLError("down")
        return _Resp(SESAME_TEXT)
    monkeypatch.setattr(ha.urllib.request, "urlopen", fake_urlopen)
    r = ha.resolve_target("HD 36861")
    assert r.source == "cds.unistra.fr" and len(calls) == 2
    r2 = ha.resolve_target("hd36861")           # same normalised name: served from the local cache
    assert r2.source == "cache" and len(calls) == 2 and r2.aliases == r.aliases


def test_resolve_target_errors(fake_archive, monkeypatch):
    monkeypatch.setattr(ha.urllib.request, "urlopen",
                        lambda url, timeout=0: (_ for _ in ()).throw(urllib.error.URLError("down")))
    with pytest.raises(ConnectionError):
        ha.resolve_target("Nothing Real 1")
    monkeypatch.setattr(ha.urllib.request, "urlopen", lambda url, timeout=0: _Resp("#! nothing found"))
    with pytest.raises(LookupError):
        ha.resolve_target("Nothing Real 2")


# ---- local directory, S/N, copies -------------------------------------------------------
def test_scan_directory(tmp_path):
    d = tmp_path / "spectra"
    d.mkdir()
    write_spectrum(d / "00001234_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits", synth_flux(), snr65=42.0,
                   bjd=2459000.5)
    write_spectrum(d / "00001235_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits", synth_flux(seed=1),
                   bjd=2459000.4)
    from astropy.io import fits
    fits.PrimaryHDU(np.zeros((3, 3))).writeto(d / "raw_2d.fits")
    (d / "notes.txt").write_text("not a spectrum")
    df = ha.scan_directory(d)
    assert df["unseq"].tolist() == [1235, 1234]                       # ordered by BJD
    assert df["snr_src"].tolist() == ["", "header"] and df["snr"].iloc[1] == 42.0
    assert set(df["reduced"]) == {"ok"} and set(df["query"]) == {"spectra"}
    assert df["normalised"].tolist() == [False, False]
    # a file written by the normalisation tool is recognised as continuum-normalised
    from hermes_xplorer import norm
    src = d / "00001234_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits"
    an = norm.compute_anchors(LAM, synth_flux(), {"telluric": False})
    nf, _ = norm.normalise(LAM, synth_flux(), an)
    norm.save_normalised(d / "00001234_norm.fits", LAM, nf, src, an, "pchip")
    df2 = ha.scan_directory(d)
    assert df2.set_index("filename")["normalised"].to_dict() == {
        str(d / "00001234_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits"): False,
        str(d / "00001235_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits"): False,
        str(d / "00001234_norm.fits"): True}
    assert ha.read_spectrum(d / "00001234_norm.fits")[2]["NORMALISED"] is True
    assert ha.read_spectrum(src)[2]["NORMALISED"] is False
    with pytest.raises(NotADirectoryError):
        ha.scan_directory(tmp_path / "missing")


def test_estimate_snr_close_to_truth():
    wave = LAM
    for snr in (30.0, 100.0):
        rng = np.random.default_rng(3)
        flux = 1000.0 * (1 + rng.normal(0, 1 / snr, wave.size))
        est = ha.estimate_snr(wave, flux, (5450.0, 5550.0))
        assert 0.7 * snr < est < 1.4 * snr
    assert np.isnan(ha.estimate_snr(wave, np.ones(wave.size), (100.0, 200.0)))


def test_compute_snr_header_vs_estimate(fake_archive):
    df = ha.load_overview()
    obs = ha.run_query(df, ha.Query("prog", 10))
    out = ha.compute_snr(obs)
    by = out.set_index("unseq")
    assert by.loc[1001, "snr"] == 55.0 and by.loc[1001, "snr_src"] == "header"
    assert by.loc[1002, "snr_src"] == "estimate" and by.loc[1002, "snr"] > 10
    assert np.isnan(by.loc[1003, "snr"])
    again = ha.run_query(df, ha.Query("prog", 10)).set_index("unseq")   # now served from the cache
    assert again.loc[1001, "snr"] == 55.0


def test_reduced_status_and_copy(fake_archive, tmp_path):
    df = ha.load_overview()
    obs = ha.run_queries(df, [ha.Query("prog", 10)])
    assert ha.reduced_status(obs).tolist() == ["ok", "ok", "missing"]
    out = tmp_path / "out"
    lists = ha.save_lists(obs, out, product="merged")
    st = ha.copy_observations(obs, out, "merged")
    assert st["status"].value_counts().to_dict() == {"copied": 2, "missing": 1}
    assert len(list((out / "prog_10").glob("*.fits"))) == 2 and lists[0].is_file()
    prov = json.loads((out / "prog_10" / "provenance.json").read_text())
    assert prov[0]["product"] == "merged" and prov[0]["n_observations"] == 3
    assert prov[0]["query"]["value"] == 10 and prov[0]["tool"] == "hermes-xplorer"
    assert ha.copy_observations(obs, out, "merged")["status"].value_counts().to_dict() == {"exists": 2, "missing": 1}
    dry = ha.copy_observations(obs, tmp_path / "other", "merged", dry_run=True)
    assert "would copy" in set(dry["status"]) and not (tmp_path / "other").exists()


def test_reduced_status_sees_local_copies(fake_archive, tmp_path, monkeypatch):
    """Rows whose spectrum exists only as a local copy are available too (not red)."""
    df = ha.load_overview()
    obs = ha.run_queries(df, [ha.Query("prog", 10)])
    out = tmp_path / "out"
    ha.copy_observations(obs, out, "merged")
    monkeypatch.setattr(ha, "ARCHIVE", tmp_path / "gone")   # archive no longer reachable
    assert ha.reduced_status(obs).tolist() == ["missing"] * 3
    assert ha.reduced_status(obs, out).tolist() == ["ok", "ok", "missing"]


# ---- nights and raw frames -----------------------------------------------------
@pytest.mark.parametrize("text,value", [
    ("night:20200101", ("20200101", "20200101")),
    ("20200101", ("20200101", "20200101")),
    ("n 2020-01-02", ("20200102", "20200102")),
    ("20200101..20200103", ("20200101", "20200103")),
    ("night:20200103-20200101", ("20200101", "20200103")),     # reversed range is sorted
    ("20200101 20200102   # two nights", ("20200101", "20200102")),
])
def test_parse_night_queries(text, value):
    q = ha.parse_query(text)
    assert q.kind == "night" and q.value == value


def test_night_labels_and_program_ids_unchanged():
    assert ha.Query("night", ("20200101", "20200101")).label == "night_20200101"
    assert ha.Query("night", ("20200101", "20200103")).label == "night_20200101_20200103"
    assert ha.parse_query("1234").kind == "prog"        # short integers are still program IDs
    assert ha.parse_query("night:2020013x") is None or ha.parse_query("night:2020013x").kind == "name"


def test_night_query_and_raw_search(fake_archive):
    df = ha.load_overview()
    one = ha.run_query(df, ha.parse_query("night:20200101"))
    assert one["unseq"].tolist() == [1001] and set(one["match"]) == {"night"}   # calibration hidden
    rng = ha.run_query(df, ha.parse_query("20200101..20200103"))
    assert rng["unseq"].tolist() == [1001, 1002, 1003]
    only = ha.run_query(df, ha.parse_query("20200101..20200104"), program=5)
    assert only["unseq"].tolist() == [2001]
    raw = ha.run_query(df, ha.parse_query("night:20200101"), raw=True)           # + the BIAS frame
    assert sorted(raw["unseq"]) == [1001, 3001]
    # raw availability: only the files that exist, and local copies count
    (fake_archive / "20200101" / "raw" / "1001_HRF_OBJ.fits").write_bytes(b"x")
    assert dict(zip(raw["unseq"], ha.reduced_status(raw, product="raw"))) == {1001: "ok", 3001: "missing"}
    out = ha.copy_observations(raw, fake_archive.parent / "copies", "raw")
    assert out["status"].value_counts().to_dict() == {"copied": 1, "missing": 1}
    assert (fake_archive.parent / "copies" / "night_20200101" / "1001_HRF_OBJ.fits").is_file()


def test_cli_night_and_raw(fake_archive, capsys):
    assert ha.main(["-n", "20200101..20200102", "--raw"]) == 0
    assert "1001" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        ha.main(["-n", "not-a-night"])


# ---- ESO Phase 3 spectra (other observatories) -----------------------------------
def _eso_tree(tmp_path):
    star = tmp_path / "ESO_spectra" / "HD_93250_123"
    for inst, unit, col in (("UVES", "angstrom", "FLUX"), ("GIRAFFE", "nm", "FLUX_REDUCED")):
        (star / inst).mkdir(parents=True)
        fl = synth_flux(seed=3)
        fl[:5] = 0.0                                   # padding, as in real UVES files
        write_eso_spectrum(star / inst / f"ADP.2020-06-09T13:44:19.{inst[:3]}.fits", fl, unit=unit,
                           instrume=inst, column=col, specsys="HELIOCEN" if inst == "GIRAFFE" else "TOPOCENT")
    (star / "readme.txt").write_text("not fits")
    return star


def test_scan_directory_reads_eso_spectra_recursively(tmp_path):
    star = _eso_tree(tmp_path)
    assert ha.scan_directory(star).empty                    # instrument folders: needs recursion
    df = ha.scan_directory(star, recursive=True)
    assert sorted(df["obsmode"]) == ["GIRAFFE", "UVES"]     # the instrument shows in `obsmode`
    assert set(df["query"]) == {"HD_93250_123"} and set(df["night"]) == {"UVES", "GIRAFFE"}
    assert (df["snr"] == 120.0).all() and set(df["snr_src"]) == {"header"}
    assert df["unseq"].is_unique and (df["unseq"] < 0).all()
    assert df["bjd"].iloc[0] == pytest.approx(2400000.5 + 55982.5)
    assert df["prog_id"].iloc[0] == "088.D-0424(D)" and bool(df["reduced"].eq("ok").all())


def test_read_eso_spectrum_units_columns_and_padding(tmp_path):
    star = _eso_tree(tmp_path)
    for inst, col in (("UVES", "FLUX"), ("GIRAFFE", "FLUX_REDUCED")):
        w, f, info = ha.read_spectrum(next((star / inst).glob("*.fits")))
        assert w[0] == pytest.approx(LAM[0]) and np.all(np.diff(w) > 0)    # nm converted to Angstrom
        assert info["FLUX_COLUMN"] == col and info["INSTRUME"] == inst
        assert np.isnan(f[:5]).all() and np.isfinite(f[5:]).all()          # zero padding -> NaN
    assert ha.read_spectrum(next((star / "GIRAFFE").glob("*.fits")))[2]["SPECSYS"] == "HELIOCEN"


def test_eso_spectrum_normalises_and_round_trips(tmp_path):
    from hermes_xplorer import norm
    star = _eso_tree(tmp_path)
    src = next((star / "UVES").glob("*.fits"))
    w, f, _ = ha.read_spectrum(src)
    anchors = norm.compute_anchors(w, f, dict(norm.DEFAULT_PARAMS))
    nf, _ = norm.normalise(w, f, anchors, "pchip")
    out = tmp_path / "norm.fits"
    norm.save_normalised(out, w, nf, src, anchors, "pchip")
    w2, f2, info = ha.read_spectrum(out)                       # written as a WAVE/FLUX table, reloads
    assert info["NORMALISED"] is True and np.allclose(w2, w)
    assert np.allclose(f2[np.isfinite(f2)], nf[np.isfinite(nf)])
    assert np.nanmedian(f2) == pytest.approx(1.0, abs=0.05)


# ---- ESPaDOnS, HST/IUE/FUSE tables, order merging ---------------------------------
def test_merge_orders_removes_overlaps_and_sorts():
    a = (np.linspace(10, 20, 11), np.full(11, 1.0))
    b = (np.linspace(18, 30, 13), np.full(13, 2.0))             # overlaps a on 18-20
    c = (np.linspace(0, 8, 9), np.full(9, 0.0))                 # given out of order
    w, f = ha.merge_orders([a, b, c])
    assert np.all(np.diff(w) > 0) and w[0] == 0 and w[-1] == 30
    assert set(f[w < 19]) <= {0.0, 1.0} and set(f[w > 19]) == {2.0}   # each keeps its side of the overlap
    assert ha.merge_orders([])[0].size == 0


def test_espadons_reader_and_scan(tmp_path):
    from conftest import write_espadons
    d = tmp_path / "HD_148937" / "CFHT"
    d.mkdir(parents=True)
    write_espadons(d / "1075687i.fits")
    w, f, info = ha.read_spectrum(d / "1075687i.fits")
    assert w[0] == pytest.approx(4000.0) and w[-1] == pytest.approx(4300.0, abs=1e-3)   # nm -> Angstrom
    assert np.all(np.diff(w) > 0)                                  # overlapping orders joined, no duplicates
    assert np.nanmin(f) < 0.8 and np.nanmax(f) <= 1.0 + 1e-6      # the normalised block, not the raw one
    assert info["NORMALISED"] is True and info["INSTRUME"] == "ESPaDOnS" and info["SPECSYS"] == "HELIOCEN"
    df = ha.scan_directory(tmp_path / "HD_148937", recursive=True)
    assert df["obsmode"].tolist() == ["ESPaDOnS"] and df["normalised"].tolist() == [True]
    assert df["night"].tolist() == ["CFHT"] and df["date-avg"].tolist() == ["2009-05-03"]
    assert df["bjd"].iloc[0] == pytest.approx(54954.5256 + 2400000.5)


def test_table_meta_reads_ivoa_spectrum_headers_and_hst_echelle(tmp_path):
    from astropy.io import fits
    # IUE / FUSE style: the metadata sits in the table header, with TSTART as the MJD
    ext = fits.Header({"OBJECT": "HD 93250", "DATE-OBS": "1978-05-25T18:51:00", "EXPOSURE": 26.494,
                       "TSTART": 43654.285, "RA": 161.18, "DEC": -59.56, "DER_SNR": 28.2, "INSTRUME": "SWP",
                       "SPECSYS": "TOPOCENT"})
    m = ha.table_meta(fits.Header({"TELESCOP": "IUE"}), ext)
    assert (m["object"], m["exptime"], m["snr"], m["instrument"]) == ("HD 93250", 26.494, 28.2, "SWP")
    assert m["mjd"] == 43654.285 and m["date"].startswith("1978-05-25") and m["specsys"] == "TOPOCENT"
    # HST: TARGNAME, MJD-BEG and XPOSURE in the table header, grating in the primary header
    m = ha.table_meta(fits.Header({"TARGNAME": "HD 93250", "INSTRUME": "STIS", "GRATING": "E140H", "PROPOSID": 16285}),
                      fits.Header({"DATE-BEG": "2021-02-27T02:43:04", "MJD-BEG": 59272.11, "XPOSURE": 506.0}))
    assert (m["object"], m["instrument"], m["exptime"], m["prog"]) == ("HD 93250", "STIS/E140H", 506.0, 16285)
    # a multi-row table (echelle orders, listed red to blue, overlapping) comes out as one monotonic spectrum
    from conftest import LAM
    n = 100
    rows = [np.linspace(1700 - 20 * k, 1720 - 20 * k + 2, n) for k in range(3)]            # 2 A overlaps
    cols = [fits.Column(name="WAVELENGTH", format=f"{n}D", unit="Angstroms", array=np.array(rows)),
            fits.Column(name="FLUX", format=f"{n}E", array=np.ones((3, n)))]
    out = tmp_path / "x1d.fits"
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({"TARGNAME": "S", "INSTRUME": "STIS", "OPT_ELEM": "E140M"})),
                  fits.BinTableHDU.from_columns(cols, name="SCI")]).writeto(out)
    w, f, info = ha.read_spectrum(out)
    assert np.all(np.diff(w) > 0) and w[0] == pytest.approx(1660) and info["INSTRUME"] == "STIS/E140M"

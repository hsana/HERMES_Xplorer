"""Archive search and retrieval (ESO, CADC, MAST) against a fake network: no internet needed."""
import io
import urllib.error

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from hermes_xplorer import archive as ha, vo


def votable(rows: list[dict]) -> bytes:
    t = Table(rows=rows) if rows else Table()
    buf = io.BytesIO()
    t.write(buf, format="votable")
    return buf.getvalue()


ESO_ROWS = [
    dict(dp_id="ADP.2012-A", instrument_name="UVES", target_name="HD93250", s_ra=161.1876, s_dec=-59.5651,
         t_min=55982.337, t_exptime=180.0, em_min=3.73e-7, em_max=5.0e-7, em_res_power=40970.0, snr=310.0,
         calib_level=3, obs_collection="ADP", access_estsize=2433, obs_release_date="2013-01-01T00:00:00"),
    dict(dp_id="ADP.2030-B", instrument_name="FEROS", target_name="HD93250", s_ra=161.1880, s_dec=-59.5650,
         t_min=57000.5, t_exptime=500.0, em_min=3.5e-7, em_max=9.2e-7, em_res_power=48000.0, snr=200.0,
         calib_level=3, obs_collection="ADP", access_estsize=3075, obs_release_date="2999-01-01T00:00:00"),
]
CADC_ROWS = [
    dict(obs_publisher_did=f"ivo://cadc.nrc.ca/CFHT?{n}/{n}{k}", instrument_name="ESPaDOnS", target_name="HD 148937",
         s_ra=248.467, s_dec=-48.1105, t_min=55078.2 + n * 1e-3, t_exptime=600.0, em_min=3.7e-7, em_max=1.05e-6,
         em_res_power=65000.0, calib_level=2, obs_collection="CFHT", obs_release_date="2011-02-28T00:00:00")
    for n in (1115111, 1206206) for k in ("i", "p")
]
MAST_ROWS = [dict(obs_id=f"id{i}", obs_collection=c, instrument_name=inst, target_name="HD 93250", s_ra=161.19,
                  s_dec=-59.565, t_min=43000.9 + i, t_exptime=100.0, em_min=1.15e-7, em_max=1.98e-7,
                  calib_level=2, access_url=url, access_estsize=999999)
             for i, (c, inst, url) in enumerate([
                 ("IUE", "SWP", "http://archive.stsci.edu/missions/iue/data/swp/01000/swp01618.mxhi.gz"),
                 ("IUE", "SWP", "http://archive.stsci.edu/missions/iue/data/swp/01000/swp01618.gif"),
                 ("IUE", "SWP", "http://archive.stsci.edu/pub/iue/data/swp/01000/swp01618.sihi.gz"),
                 ("IUE", "SWP", "http://archive.stsci.edu/pub/vospectra/iue2/swp01635mxlo_vo.fits"),
                 ("HST", "STIS", "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/oem8a5010_x1d.fits"),
                 ("HST", "STIS/CCD", "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/ocy525f2q_flt.fits"),
                 ("GALEX", "FUV", "http://galex/x.fits")])]


class FakeNet:
    """Stands in for urlopen: answers TAP, datalink and download requests."""
    def __init__(self, fail_first=0):
        self.calls, self.fail_first, self.sync = [], fail_first, 0

    def __call__(self, req, timeout):
        url = req.full_url
        self.calls.append(url)
        if url.endswith("/sync"):
            self.sync += 1
            if self.sync <= self.fail_first:
                raise urllib.error.HTTPError(url, 504, "Gateway Time-out", {}, None)
            if "archive.eso.org" in url:
                body = votable(ESO_ROWS)
            elif "cadc" in url:
                body = votable(CADC_ROWS)
            elif "mast" in url and "vo-tap" in url:
                body = votable(MAST_ROWS)
            else:
                raise urllib.error.URLError("unknown")
        elif "datalink" in url:
            body = votable([dict(ID="x", access_url="https://files.example/raven/files/cadc:CFHT/1115111i.fits",
                                 semantics="#this", content_length=12), dict(ID="x", access_url="https://x/p.png",
                                 semantics="#preview", content_length=3)])
        else:
            body = b"DATA" * 3                      # 12 bytes, as announced by the fake datalink
        return _Ctx(body)


class _Ctx:
    def __init__(self, body):
        self.b = io.BytesIO(body)

    def read(self, n=-1):
        return self.b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def net(monkeypatch):
    n = FakeNet()
    monkeypatch.setattr(vo, "_open", n)
    monkeypatch.setattr(vo.time, "sleep", lambda s: None)
    return n


def test_cone_adql():
    q = vo.cone_adql(vo.SERVICES["eso"], 161.1875, -59.5651, 10.0, top=50)
    assert q.startswith("SELECT TOP 50 * FROM ivoa.ObsCore WHERE dataproduct_type='spectrum' AND")
    assert "CIRCLE('ICRS',161.1875000,-59.5651000,0.0027778)" in q


def test_search_eso_columns_units_and_proprietary(net):
    res = vo.search(161.1875, -59.5651, ["eso"], 10.0, "HD_93250")
    assert list(res.columns) == vo.RESULT_COLUMNS and len(res) == 2
    uves = res[res.obsmode == "UVES"].iloc[0]
    assert uves["wmin"] == pytest.approx(3730.0) and uves["wmax"] == pytest.approx(5000.0)   # metres -> Angstrom
    assert uves["bjd"] == pytest.approx(55982.337 + 2400000.5) and uves["date-avg"].startswith("2012-02-25T08:")
    assert uves["snr"] == 310 and uves["snr_src"] == "header" and uves["size"] == 2433 * 1000
    assert uves["url"] == "https://dataportal.eso.org/dataPortal/file/ADP.2012-A" and uves["filename"] == "ADP.2012-A.fits"
    assert uves["archive"] == "ESO" and uves["reduced"] == "remote" and uves["sep_arcsec"] < 3
    assert res.set_index("obsmode")["public"].to_dict() == {"UVES": True, "FEROS": False}   # release date in the future
    assert res["unseq"].is_unique and (res["unseq"] < 0).all()


def test_search_mast_keeps_only_spectra_and_collections(net):
    res = vo.search(161.19, -59.565, ["mast"], 10.0, "HD_93250")
    assert sorted(res["filename"]) == sorted(["swp01635mxlo_vo.fits", "oem8a5010_x1d.fits"])   # mxhi, images and GALEX dropped
    assert set(res["archive"]) == {"MAST"} and res["size"].isna().all()       # sizes are not trusted


def test_search_cadc_keeps_intensity_products(net):
    res = vo.search(248.467, -48.1105, ["cadc"], 10.0, "HD_148937")
    assert sorted(res["filename"]) == ["1115111i.fits", "1206206i.fits"]
    assert res["product_id"].iloc[0].startswith("ivo://cadc.nrc.ca/CFHT?") and set(res["obsmode"]) == {"ESPaDOnS"}


def test_search_survives_a_failing_archive_and_retries(monkeypatch):
    n = FakeNet(fail_first=2)                         # two 504s, then fine: the retry hides them
    monkeypatch.setattr(vo, "_open", n)
    monkeypatch.setattr(vo.time, "sleep", lambda s: None)
    logs = []
    res = vo.search(161.1875, -59.5651, ["eso"], 10.0, "x", log=logs.append)
    assert len(res) == 2 and n.sync == 3
    n2 = FakeNet(fail_first=99)                       # never answers: logged, others still run
    monkeypatch.setattr(vo, "_open", n2)
    logs.clear()
    res = vo.search(161.19, -59.565, ["eso", "mast"], 10.0, "x", log=logs.append)
    assert res.empty and any("ESO: search failed" in l for l in logs) and any("MAST: search failed" in l for l in logs)
    assert n2.sync == 6                               # RETRIES attempts per archive


def test_search_queries_resolves_names_and_skips_others(net, monkeypatch):
    monkeypatch.setattr(ha, "resolve_target", lambda name, **kw: ha.Resolved(161.1875, -59.5651, "fake", ["HD 93250"])
                        if hasattr(ha, "Resolved") else None)
    logs = []
    qs = [ha.Query("name", "HD 93250"), ha.Query("prog", 10), ha.Query("night", ("20200101", "20200101")),
          ha.Query("coord", (161.1875, -59.5651))]
    res = vo.search_queries(qs, ["eso"], 10.0, log=logs.append)
    assert set(res["query"]) == {"HD_93250", "coord_161.18750_-59.56510"}
    assert sum("only exist for HERMES" in l for l in logs) == 2


def test_retrieve_downloads_skips_and_reports(net, tmp_path):
    eso = vo.search(161.1875, -59.5651, ["eso"], 10.0, "HD_93250")
    cadc = vo.search(248.467, -48.1105, ["cadc"], 10.0, "HD_148937").iloc[:1]
    obs = pd.concat([eso, cadc], ignore_index=True)
    seen = []
    st = vo.retrieve(obs, tmp_path, progress=lambda i, n, s: seen.append((i, n)))
    assert st["status"].tolist() == ["copied", "proprietary", "copied"] and seen[-1] == (3, 3)
    assert (tmp_path / "HD_93250" / "ESO" / "ADP.2012-A.fits").read_bytes() == b"DATA" * 3
    assert (tmp_path / "HD_148937" / "CFHT" / "1115111i.fits").is_file()      # name from the datalink '#this' link
    assert not list(tmp_path.rglob("*.part"))                                  # no half-written files left
    assert vo.retrieve(obs, tmp_path)["status"].tolist() == ["exists", "proprietary", "exists"]
    assert sorted(p.name for p in vo.folders(st)) == ["CFHT", "ESO"]
    dry = vo.retrieve(obs, tmp_path / "other", dry_run=True)
    assert dry["status"].tolist() == ["would copy", "proprietary", "would copy"] and not (tmp_path / "other").exists()


def test_retrieve_detects_incomplete_download(monkeypatch, tmp_path, net):
    cadc = vo.search(248.467, -48.1105, ["cadc"], 10.0, "HD_148937").iloc[:1]
    monkeypatch.setattr(vo, "_open", lambda req, timeout: _Ctx(votable([dict(ID="x", access_url="https://f/1115111i.fits", semantics="#this", content_length=99)]))
                        if "datalink" in req.full_url else _Ctx(b"short"))
    st = vo.retrieve(cadc, tmp_path)
    assert st["status"].iloc[0].startswith("error: incomplete download") and not list(tmp_path.rglob("*1115111i*"))

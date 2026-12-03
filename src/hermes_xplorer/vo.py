"""Search other observatories' archives and retrieve their spectra.

ESO (Phase 3 reduced spectra: FEROS, UVES, GIRAFFE, X-shooter, HARPS, ...), CADC (the CFHT
ESPaDOnS archive) and MAST (HST, IUE, FUSE) all publish their spectra through the IVOA
TAP / ObsCore protocol, so one cone-search implementation serves them all. Only how a row
turns into a downloadable file differs from archive to archive.

    from hermes_xplorer import vo
    obs = vo.search(161.1875, -59.5651, services=["eso", "mast"], label="HD_93250")
    vo.retrieve(obs, "~/HERMES_data")          # public data only; files go to <outdir>/<label>/<ARCHIVE>/

Nothing is downloaded by a search. Data still inside its proprietary period are listed but
never retrieved (that needs an archive account, which this tool does not handle).
"""
from __future__ import annotations

import datetime as dt
import io
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import __version__

USER_AGENT = f"hermes-xplorer/{__version__}"
DEFAULT_RADIUS_ARCSEC = 10.0
MAX_ROWS = 2000
CADC_DATALINK = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink?ID={id}"
ESO_FILE = "https://dataportal.eso.org/dataPortal/file/{dp_id}"


@dataclass
class Service:
    key: str
    name: str                     # short archive name, used in the output folder and the `archive` column
    tap_url: str                  # TAP service (the /sync endpoint is appended)
    where: str                    # extra ADQL conditions that select the spectra of interest
    description: str
    timeout: float = 180.0        # ESO answers in 20-70 s, the others in seconds
    collections: tuple = ()       # keep only these obs_collection values (applied after the query)
    file_pattern: str = ""        # keep only products whose file name matches (MAST lists every product)


SERVICES: dict[str, Service] = {s.key: s for s in [
    Service("eso", "ESO", "https://archive.eso.org/tap_obs",
            "dataproduct_type='spectrum'",
            "ESO Phase 3 reduced spectra (FEROS, UVES, GIRAFFE, X-shooter, HARPS, ...)"),
    Service("cadc", "CFHT", "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus",
            "dataproduct_type='spectrum' AND obs_collection='CFHT' AND instrument_name LIKE 'ESPaDOnS%' "
            "AND calib_level=2",
            "CFHT ESPaDOnS spectra from the CADC archive (processed intensity spectra)",
            file_pattern=r"\di\.fits$"),     # the 'i' (intensity) products; 'p' are the polarimetric ones
    Service("mast", "MAST", "https://mast.stsci.edu/vo-tap/api/v0.1/caom",
            "dataproduct_type='spectrum'",             # MAST's ADQL translator rejects IN (...) and OR
            "MAST ultraviolet spectra (HST, IUE, FUSE)", collections=("HST", "IUE", "FUSE"),
            # spectra only: HST extracted (x1d) and coadded (cspec, aspec) spectra and the VO-format
            # tables of IUE (low dispersion) and FUSE; not images, previews, logs or raw data. IUE
            # high-dispersion (mxhi) files store per-order calibration factors and are not supported.
            file_pattern=r"(?:_x1d|_x1dsum\d*|_cspec|_aspec)\.fits$|vo\.fits(?:\.gz)?$"),
]}

# Columns of a search result; the first ones are those of the HERMES tables so that the main
# window, the plot and the normalisation tools work on them unchanged.
RESULT_COLUMNS = ["query", "unseq", "prog_id", "obsmode", "bvcor", "observer", "object", "ra", "dec",
                  "bjd", "exptime", "pmtotal", "date-avg", "airmass", "filename", "night", "science",
                  "_norm", "sep_arcsec", "match", "snr", "snr_src", "reduced",
                  "archive", "product_id", "wmin", "wmax", "resolving_power", "calib_level",
                  "release", "public", "url", "size"]


# ----------------------------------------------------------------------------
# Network (one place, so tests can replace it)
# ----------------------------------------------------------------------------
def _open(req: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(req, timeout=timeout)


def _read(url: str, data: dict | None = None, timeout: float = 60.0) -> bytes:
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
    with _open(req, timeout) as r:
        return r.read()


def _votable(payload: bytes) -> pd.DataFrame:
    """VOTable bytes -> DataFrame (masked values become NaN / <NA>)."""
    from astropy.io.votable import parse_single_table
    return parse_single_table(io.BytesIO(payload)).to_table().to_pandas()


RETRIES = 3                      # the archives answer 502/504 or time out now and then
RETRY_WAIT = 4.0


def _transient(e: Exception) -> bool:
    code = getattr(e, "code", None)
    if code is not None:
        return code in (429, 500, 502, 503, 504)
    return isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError))


def tap_query(service: Service, adql: str) -> pd.DataFrame:
    """Run an ADQL query on a TAP service and return the result as a DataFrame.

    Temporary failures (gateway errors, time-outs) are retried a few times.
    """
    for attempt in range(1, RETRIES + 1):
        try:
            payload = _read(service.tap_url.rstrip("/") + "/sync",
                            {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": adql},
                            timeout=service.timeout)
            break
        except Exception as e:
            if attempt == RETRIES or not _transient(e):
                raise
            time.sleep(RETRY_WAIT * attempt)
    df = _votable(payload)
    if service.collections and "obs_collection" in df.columns:
        df = df[df["obs_collection"].astype(str).isin(service.collections)].reset_index(drop=True)
    return df


def cone_adql(service: Service, ra: float, dec: float, radius_arcsec: float, top: int = MAX_ROWS) -> str:
    return (f"SELECT TOP {int(top)} * FROM ivoa.ObsCore WHERE {service.where} AND "
            f"1=CONTAINS(POINT('ICRS',s_ra,s_dec),CIRCLE('ICRS',{ra:.7f},{dec:.7f},"
            f"{radius_arcsec / 3600.0:.7f}))")


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------
def _col(df: pd.DataFrame, *names):
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series([np.nan] * len(df), index=df.index)


def _mjd_to_iso(mjd) -> str:
    if mjd is None or not np.isfinite(mjd):
        return ""
    return (dt.datetime(1858, 11, 17) + dt.timedelta(days=float(mjd))).isoformat(timespec="seconds")


def _release_ok(value, now: dt.datetime) -> tuple[str, bool]:
    """(release date text, is public) from an obs_release_date value; unknown dates count as public."""
    try:
        t = pd.Timestamp(value)
        if pd.isna(t):
            return "", True
        return t.isoformat(timespec="seconds"), bool(t.to_pydatetime().replace(tzinfo=None) <= now)
    except (ValueError, TypeError):
        return "", True


def _eso_name(row) -> str:
    return f"{row['product_id']}.fits"


def _mast_name(url: str) -> str:
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    uri = q.get("uri", [url])[0]
    return Path(urllib.parse.unquote(uri)).name


def normalise_obscore(raw: pd.DataFrame, service: Service, label: str, ra0: float, dec0: float,
                      now: dt.datetime | None = None) -> pd.DataFrame:
    """ObsCore rows of one service -> the result table (see RESULT_COLUMNS)."""
    from .archive import angular_separation_deg, normalize_name
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    if raw.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    pid = _col(raw, "dp_id", "obs_publisher_did", "ivoaPublisherID", "obs_id").astype(str)
    obj = _col(raw, "target_name").astype(str)
    ra, dec = _col(raw, "s_ra").astype(float), _col(raw, "s_dec").astype(float)
    tmin = _col(raw, "t_min").astype(float)
    snr = _col(raw, "snr").astype(float)
    rel = [_release_ok(v, now) for v in _col(raw, "obs_release_date")]
    url, fname = [], []
    for k, row in raw.iterrows():
        i = pid[k]
        acc = str(row["access_url"]) if "access_url" in raw.columns and pd.notna(row["access_url"]) else ""
        if service.key == "eso":
            url.append(ESO_FILE.format(dp_id=i)); fname.append(f"{i}.fits")
        elif service.key == "mast":
            url.append(acc); fname.append(_mast_name(acc))
        else:                                    # CADC: the file URL comes from the datalink service
            url.append(acc or i); fname.append(re.sub(r"[^A-Za-z0-9._-]", "_", i.split("/")[-1]) + ".fits")
    out = pd.DataFrame({
        "query": label, "unseq": -np.arange(1, len(raw) + 1), "prog_id": _col(raw, "proposal_id", "obs_collection").fillna("").astype(str).values,
        "obsmode": _col(raw, "instrument_name").astype(str).values, "bvcor": np.nan, "observer": "",
        "object": obj.values, "ra": ra.values, "dec": dec.values, "bjd": (tmin + 2400000.5).values,
        "exptime": _col(raw, "t_exptime").astype(float).values, "pmtotal": np.nan,
        "date-avg": [_mjd_to_iso(t) for t in tmin], "airmass": np.nan,
        "filename": fname, "night": service.name, "science": True,
        "_norm": [normalize_name(o) for o in obj], "match": "archive",
        "snr": snr.values, "snr_src": ["header" if np.isfinite(x) else "" for x in snr], "reduced": "remote",
        "archive": service.name, "product_id": pid.values,
        "wmin": (_col(raw, "em_min").astype(float) * 1e10).values,      # ObsCore wavelengths are in metres
        "wmax": (_col(raw, "em_max").astype(float) * 1e10).values,
        "resolving_power": _col(raw, "em_res_power").astype(float).values,
        "calib_level": _col(raw, "calib_level").astype(float).values,
        "release": [r[0] for r in rel], "public": [r[1] for r in rel], "url": url,
        "size": _col(raw, "access_estsize").astype(float).values * 1000.0,   # ObsCore: kB (an estimate)
    })
    if service.key == "mast":
        out["size"] = np.nan                     # MAST's size estimates are not reliable (up to 500x off)
    if service.file_pattern:
        out = out[out["filename"].str.lower().str.contains(service.file_pattern, regex=True)]
        out = out.reset_index(drop=True)
        if out.empty:
            return pd.DataFrame(columns=RESULT_COLUMNS)
    out["unseq"] = -np.arange(1, len(out) + 1)
    ok = np.isfinite(out["ra"].to_numpy()) & np.isfinite(out["dec"].to_numpy())
    sep = np.full(len(out), np.nan)
    sep[ok] = angular_separation_deg(out["ra"].to_numpy()[ok], out["dec"].to_numpy()[ok], ra0, dec0) * 3600
    out["sep_arcsec"] = sep
    return out.sort_values(["bjd", "obsmode"], kind="stable").reset_index(drop=True)[RESULT_COLUMNS]


def search(ra: float, dec: float, services=("eso", "cadc", "mast"), radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
           label: str = "", log: Callable[[str], None] = lambda s: None) -> pd.DataFrame:
    """Spectra around a position in the chosen archives. A failing archive is logged and skipped."""
    label = label or "coord_%.5f_%+.5f" % (ra, dec)
    parts = []
    for key in services:
        svc = SERVICES[key]
        log(f"{svc.name}: searching {radius_arcsec:g}\" around {ra:.5f} {dec:+.5f} …")
        try:
            raw = tap_query(svc, cone_adql(svc, ra, dec, radius_arcsec))
        except Exception as e:                    # network, timeout, service error: others still run
            log(f"{svc.name}: search failed ({getattr(e, 'reason', e)})")
            continue
        res = normalise_obscore(raw, svc, label, ra, dec)
        log(f"{svc.name}: {len(res)} spectra" + (f", {int((~res['public']).sum())} still proprietary"
                                                if len(res) and not res["public"].all() else ""))
        parts.append(res)
    parts = [p for p in parts if len(p)]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RESULT_COLUMNS)
    out["unseq"] = -np.arange(1, len(out) + 1)
    return out


def search_queries(queries, services=("eso", "cadc", "mast"), radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
                   log: Callable[[str], None] = lambda s: None) -> pd.DataFrame:
    """Search for each name or coordinate Query (program and night queries only exist for HERMES)."""
    from .archive import resolve_target
    parts = []
    for q in queries:
        if q.kind == "coord":
            ra, dec = q.value
        elif q.kind == "name":
            try:
                r = resolve_target(str(q.value))
                ra, dec = r.ra, r.dec
                log(f"{q.value}: RA={ra:.5f} Dec={dec:+.5f} ({r.source})")
            except (LookupError, ConnectionError) as e:
                log(f"{q.value}: cannot resolve ({e}); skipped")
                continue
        else:
            log(f"{q.label}: program and night queries only exist for HERMES; skipped")
            continue
        parts.append(search(ra, dec, services, radius_arcsec, q.label, log))
    parts = [p for p in parts if len(p)]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RESULT_COLUMNS)
    out["unseq"] = -np.arange(1, len(out) + 1)
    return out


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
def resolve_download(row) -> tuple[str, str, float]:
    """(url, file name, exact size in bytes or NaN) of a result row; CADC needs a datalink request."""
    url, name, size = str(row["url"]), str(row["filename"]), np.nan   # ObsCore sizes are estimates
    if str(row["archive"]) == SERVICES["cadc"].name:
        links = _votable(_read(CADC_DATALINK.format(id=urllib.parse.quote(str(row["product_id"]), safe="")),
                               timeout=60))
        this = links[links["semantics"].astype(str).str.endswith("#this")]
        if this.empty:
            raise LookupError("CADC offers no download link for this product")
        r = this.iloc[0]
        url = str(r["access_url"])
        name = Path(urllib.parse.urlparse(url).path).name or name
        size = float(r["content_length"]) if pd.notna(r.get("content_length")) else np.nan
    return url, name, size


def _download(url: str, dest: Path, size: float, chunk: int = 1 << 20,
              progress: Callable[[int], None] = lambda n: None) -> None:
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    got = 0
    with _open(req, 300) as r, open(tmp, "wb") as fh:
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            fh.write(buf)
            got += len(buf)
            progress(got)
    if np.isfinite(size) and size > 0 and got != int(size):
        tmp.unlink(missing_ok=True)
        raise OSError(f"incomplete download: {got} of {int(size)} bytes")
    tmp.replace(dest)


def retrieve(obs: pd.DataFrame, outdir: str | Path, dry_run: bool = False,
             progress: Callable[[int, int, str], None] = lambda i, n, s: None) -> pd.DataFrame:
    """Download the public spectra of a search result to <outdir>/<query>/<ARCHIVE>/<file>.

    Existing files of the right size are kept. Returns one status row per spectrum:
    copied, exists, would copy, proprietary or error: …
    """
    outdir = Path(outdir).expanduser()
    status = []
    for i, (_, row) in enumerate(obs.iterrows(), 1):
        dest, state = None, ""
        try:
            if not bool(row.get("public", True)):
                state = "proprietary"
                name = str(row["filename"])
            else:
                url, name, size = resolve_download(row)
                dest = outdir / str(row["query"]) / str(row["archive"]) / name
                if dest.is_file() and (not np.isfinite(size) or dest.stat().st_size == int(size)):
                    state = "exists"
                elif dry_run:
                    state = "would copy"
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    _download(url, dest, size)
                    state = "copied"
        except Exception as e:
            name = str(row["filename"])
            state = f"error: {getattr(e, 'reason', e)}"
        status.append({"query": row["query"], "archive": row["archive"], "product_id": row["product_id"],
                       "dest": dest, "status": state})
        progress(i, len(obs), name)
    return pd.DataFrame(status)


def folders(status: pd.DataFrame) -> list[Path]:
    """Directories that hold the retrieved files (to open them with scan_directory)."""
    got = status[status["status"].isin(["copied", "exists"])]
    return sorted({Path(d).parent for d in got["dest"] if d is not None})

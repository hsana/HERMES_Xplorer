#!/usr/bin/env python
"""Query the Mercator/HERMES archive and make local copies of the spectra.

The archive lives at /STER/mercator/hermes and is indexed by
HermesFullDataOverview.tsv. Four kinds of query are supported, alone or mixed:

  * a target name   -> coordinates resolved with Sesame (Harvard/CfA mirror of
                       SIMBAD/VizieR), then cone search in the overview + exact
                       match on the OBJECT name written by the observer
  * a RA/DEC pair   -> cone search (degrees, or sexagesimal "hh:mm:ss dd:mm:ss")
  * a program ID    -> every observation of that program
  * a night / range -> every frame of YYYYMMDD, or YYYYMMDD..YYYYMMDD (-n on the command line)

`--raw` (raw=True) searches the raw frames: calibration frames included, raw files checked/copied.

Command line examples
---------------------
  hermes-archive -t "BD+39 4926" -t HD148937
  hermes-archive -c "341.5468 40.1073" -r 20
  hermes-archive -p 10 -p 23 --copy -o ~/HERMES_data
  hermes-archive -l queries.txt --copy --product merged
  hermes-archive -t "HD 93250" --archives eso mast --retrieve -o ~/HERMES_data   # other observatories

Query file: one query per line; "#" starts a comment.
  BD+39 4926            -> target name
  341.5468 40.1073      -> coordinates (deg)
  22:46:11.2 +40:06:26  -> coordinates (sexagesimal)
  prog:10  (or p10)     -> program ID
  night:20250822        -> one night;  20250822..20250901 -> a range of nights

Run without arguments (or with --gui) to open the GUI (hermes-xplorer).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from . import __version__

ARCHIVE = Path("/STER/mercator/hermes")
OVERVIEW_NAME = "HermesFullDataOverview.tsv"
REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_OVERVIEW = REPO_ROOT / "data" / OVERVIEW_NAME

COLUMNS = ["unseq", "prog_id", "obsmode", "bvcor", "observer", "object", "ra",
           "dec", "bjd", "exptime", "pmtotal", "date-avg", "airmass", "filename"]
SHOW_COLUMNS = ["unseq", "date-avg", "object", "prog_id", "obsmode", "exptime",
                "airmass", "snr", "snr_src", "reduced", "bjd", "bvcor", "observer", "night"]
SNR_KEY = "SNR65"                      # header keyword written by the pipeline (order 65, ~5450 A)
SNR_WINDOW = (5450.0, 5550.0)          # Angstrom, region of the fallback estimate when it is absent
# Caches live outside the repository (never committed): the parsed overview table,
# S/N values and resolved target names.
CACHE_DIR = Path(os.environ.get("HERMES_CACHE", Path.home() / ".cache" / "hermes"))
SESAME_URLS = ["https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oI/SNV?{name}",   # Harvard/CfA mirror
               "https://cds.unistra.fr/cgi-bin/nph-sesame/-oI/SNV?{name}"]            # CDS fallback

# Overview entries that are not science exposures
CALIBRATION_NAMES = {"CALIBRATION", "NONE", "BIAS", "FLAT", "FF", "TH", "TECH",
                     "WAVELENGTHCAL", "THAR", "THARNE", ""}
DEFAULT_RADIUS_ARCSEC = 10.0

# Products that can be copied for each observation
PRODUCTS = {
    "merged": "Reduced, merged, normalised spectrum (…_log_merged_cf.fits)",
    "merged_var": "Merged spectrum with variance (…_log_mergedVar_cf.fits)",
    "raw": "Raw frame from raw/",
    "all_reduced": "Every file in reduced/ for the exposure",
}
_SUFFIX = {"merged": "_ext_CosmicsRemoved_log_merged_cf.fits",
           "merged_var": "_ext_CosmicsRemoved_log_mergedVar_cf.fits"}


# ----------------------------------------------------------------------------
# Overview table
# ----------------------------------------------------------------------------
def find_overview(path: str | Path | None = None) -> Path:
    """Overview file: explicit path, else the archive's copy, else data/."""
    candidates = [Path(path)] if path else [ARCHIVE / OVERVIEW_NAME, LOCAL_OVERVIEW]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("HermesFullDataOverview.tsv not found; tried: "
                            + ", ".join(map(str, candidates)))


def _parse_overview(f: Path) -> pd.DataFrame:
    """Read the TSV and add the `night`, `_norm` and `science` columns."""
    df = pd.read_csv(f, sep="\t", comment="#", header=None, names=COLUMNS,
                     dtype={"object": str, "observer": str, "obsmode": str,
                            "date-avg": str, "filename": str},
                     na_values=["nan"], keep_default_na=False)
    df["object"] = df["object"].fillna("").astype(str)
    df["obsmode"] = df["obsmode"].fillna("").astype(str)
    df["night"] = df["filename"].str.extract(r"/hermes/([^/]+)/", expand=False)
    norm = df["object"].map(normalize_name)
    df["_norm"] = norm
    df["science"] = (df["unseq"] > 0) & ~norm.isin(CALIBRATION_NAMES) \
        & df["obsmode"].str.contains("OBJ", na=False)
    return df


def _overview_cache_files() -> tuple[Path, Path]:
    return CACHE_DIR / "overview.parquet", CACHE_DIR / "overview_meta.json"


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t).isoformat(timespec="seconds")


def load_overview(path: str | Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """The overview table, from a parquet cache when possible.

    The cache (~/.cache/hermes/overview.parquet, outside the repository) is used
    whenever it was built from the same source file; `refresh=True` rebuilds it.
    `df.attrs` describes what was loaded: source, from_cache, cache_created,
    source_modified, cache_source_modified, stale (the source changed after the
    cache was made) and cache_error.
    """
    f = find_overview(path)
    mtime = f.stat().st_mtime
    pq, meta_f = _overview_cache_files()
    meta = {}
    try:
        meta = json.loads(meta_f.read_text())
    except (OSError, ValueError):
        pass
    attrs = {"source": str(f), "source_modified": _iso(mtime), "cache_error": ""}
    df = None
    if not refresh and pq.is_file() and meta.get("source") == str(f):
        try:
            df = pd.read_parquet(pq)
            attrs.update(from_cache=True, cache_created=meta.get("created", _iso(pq.stat().st_mtime)),
                         cache_source_modified=meta.get("source_modified", ""),
                         stale=mtime > dt.datetime.fromisoformat(
                             meta.get("source_modified", "1970-01-01T00:00:00")).timestamp() + 1)
        except Exception as e:                       # corrupt cache or pyarrow missing: rebuild
            attrs["cache_error"] = f"cache not readable ({e}); rebuilt"
            df = None
    if df is None:
        df = _parse_overview(f)
        created = _iso(dt.datetime.now().timestamp())
        attrs.update(from_cache=False, cache_created="", cache_source_modified=_iso(mtime), stale=False)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = pq.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(pq)
            meta_f.write_text(json.dumps({"source": str(f), "source_modified": _iso(mtime),
                                          "created": created, "rows": len(df)}))
            attrs["cache_created"] = created
        except Exception as e:                       # e.g. no pyarrow: work without a cache
            attrs["cache_error"] = f"no cache written ({e})"
    df.attrs.update(attrs)
    return df


def overview_summary(df: pd.DataFrame) -> str:
    """One line describing the loaded overview and its cache (for the GUI and CLI)."""
    a = df.attrs
    s = f"Overview: {a.get('source')} · {len(df):,} rows · table modified {a.get('source_modified', '?')[:16].replace('T', ' ')}"
    if a.get("cache_created"):
        s += f" · cache created {a['cache_created'][:16].replace('T', ' ')}"
    if a.get("stale"):
        s += " · the table is NEWER than the cache: refresh"
    if a.get("cache_error"):
        s += f" · {a['cache_error']}"
    return s


def normalize_name(name: str) -> str:
    """Upper-case, drop everything but letters and digits ('BD+39 4926' -> 'BD394926')."""
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


# ----------------------------------------------------------------------------
# Queries
# ----------------------------------------------------------------------------
@dataclass
class Query:
    """One search: a target name, a coordinate pair, a program ID or a night (range)."""
    kind: str                       # "name" | "coord" | "prog" | "night"
    value: str | int | tuple
    label: str = ""                 # directory / file name

    def __post_init__(self):
        if not self.label:
            if self.kind == "prog":
                self.label = f"prog_{self.value}"
            elif self.kind == "coord":
                self.label = "coord_%.5f_%+.5f" % self.value
            elif self.kind == "night":
                lo, hi = self.value
                self.label = f"night_{lo}" if lo == hi else f"night_{lo}_{hi}"
            else:
                self.label = str(self.value)
        self.label = re.sub(r"[^A-Za-z0-9+._-]+", "_", self.label).strip("_")


def parse_coordinates(text: str) -> tuple[float, float]:
    """'341.5 40.1' (deg) or '22:46:11.2 +40:06:26' / '22h46m11s +40d06m26s' -> (ra, dec) deg."""
    t = text.replace(",", " ").split()
    if len(t) == 2 and all(re.fullmatch(r"[+-]?\d+(\.\d*)?", x) for x in t):
        return float(t[0]), float(t[1])
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    s = text.replace(",", " ")
    c = SkyCoord(s, unit=(u.hourangle, u.deg))
    return float(c.ra.deg), float(c.dec.deg)


def _night_key(text: str) -> str | None:
    """'20250822' or '2025-08-22' (also with / or .) -> '20250822'; else None."""
    m = re.fullmatch(r"(\d{4})[-/.]?(\d{2})[-/.]?(\d{2})", text.strip())
    if not m:
        return None
    y, mo, d = m.groups()
    return y + mo + d if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31 else None


def parse_night(text: str) -> tuple[str, str] | None:
    """One night or a range -> (first, last) as 'YYYYMMDD'; None if it is not a night.

    Accepts '20250822', '2025-08-22', '20250822..20250901', '20250822 20250901',
    '20250822-20250901', each optionally preceded by 'night:' or 'n:'.
    """
    s = re.sub(r"^(?:nights?|n)[ _:=]*", "", text.strip(), flags=re.I)
    parts = [x for x in re.split(r"\s*(?:\.\.|\s|,|:|to|--|(?<=\d{8})-(?=\d{8}))\s*", s) if x]
    keys = [_night_key(x) for x in parts]
    if not keys or len(keys) > 2 or any(k is None for k in keys):
        return None
    lo, hi = keys[0], keys[-1]
    return (lo, hi) if lo <= hi else (hi, lo)


def parse_query(text: str) -> Query | None:
    """Turn one free-text line into a Query (None for blank / comment lines)."""
    s = text.split("#", 1)[0].strip()
    if not s:
        return None
    if re.match(r"(?:nights?|n)[ _:=]*\d", s, re.I) or re.match(r"\d{4}-?\d{2}-?\d{2}\b", s):
        nt = parse_night(s)
        if nt:
            return Query("night", nt)
    m = re.fullmatch(r"(?:prog(?:ram)?[ _:=-]*|p[ _:=-]*)(\d+)", s, re.I)
    if m:
        return Query("prog", int(m.group(1)))
    if re.fullmatch(r"\d+", s):                      # bare integer = program ID
        return Query("prog", int(s))
    if re.match(r"[+-]?\d", s) and re.fullmatch(r"[\d\s.:+\-hmsdHMSD°'\",]+", s) \
            and re.search(r"[\s,]", s):
        try:
            return Query("coord", parse_coordinates(s))
        except Exception:
            pass
    return Query("name", s)


def read_query_file(path: str | Path) -> list[Query]:
    out = []
    for line in Path(path).read_text().splitlines():
        q = parse_query(line)
        if q:
            out.append(q)
    return out


@dataclass
class Resolved:
    """A resolved target: ICRS position (deg), known identifiers, and where it came from."""
    ra: float
    dec: float
    aliases: list
    source: str = ""


def _name_cache_file() -> Path:
    return CACHE_DIR / "names.json"


def _load_names() -> dict:
    try:
        return json.loads(_name_cache_file().read_text())
    except (OSError, ValueError):
        return {}


def parse_sesame(text: str) -> Resolved | None:
    """Parse the plain-text Sesame answer (-oI): position (%J) and identifiers (%I)."""
    m = re.search(r"^%J\s+([-+\d.]+)\s+([-+\d.]+)", text, re.M)
    if not m:
        return None
    aliases = [a.strip() for a in re.findall(r"^%I(?:\.\d+)?\s+(.+)$", text, re.M)][:300]
    return Resolved(float(m.group(1)), float(m.group(2)), aliases)


def resolve_target(name: str, timeout: float = 15.0, use_cache: bool = True) -> Resolved:
    """Position and aliases of a target.

    Order: local cache (~/.cache/hermes/names.json) -> Sesame at Harvard/CfA ->
    Sesame at CDS. Raises LookupError if the name is unknown, ConnectionError if
    no server could be reached and the name is not cached.
    """
    key = normalize_name(name)
    names = _load_names()
    if use_cache and key in names:
        d = names[key]
        return Resolved(d["ra"], d["dec"], d.get("aliases", []), "cache")
    errors, unknown = [], False
    for tmpl in SESAME_URLS:
        url = tmpl.format(name=urllib.parse.quote(name))
        host = urllib.parse.urlparse(url).netloc
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                text = r.read().decode("utf-8", "replace")
        except (urllib.error.URLError, OSError) as e:
            errors.append(f"{host}: {e}")
            continue
        res = parse_sesame(text)
        if res:
            res.source = host
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                names[key] = {"ra": res.ra, "dec": res.dec, "aliases": res.aliases, "source": host,
                              "time": _iso(dt.datetime.now().timestamp())}
                _name_cache_file().write_text(json.dumps(names))
            except OSError:
                pass
            return res
        unknown = True
    if unknown:
        raise LookupError(f"{name!r} not resolved by Sesame")
    raise ConnectionError(f"Sesame lookup failed for {name!r}: " + "; ".join(errors))


def resolve_name(name: str, timeout: float = 15.0) -> tuple[float, float]:
    """(ra, dec) in degrees; kept for scripts. See resolve_target for aliases."""
    r = resolve_target(name, timeout)
    return r.ra, r.dec


def angular_separation_deg(ra, dec, ra0, dec0):
    """Great-circle separation (deg), haversine; vectorised over ra/dec."""
    r = np.radians
    a = np.sin((r(dec) - r(dec0)) / 2) ** 2 + \
        np.cos(r(dec)) * np.cos(r(dec0)) * np.sin((r(ra) - r(ra0)) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def run_query(df: pd.DataFrame, q: Query, radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
              include_calibration: bool = False, program: int | None = None,
              log: Callable[[str], None] = lambda s: None,
              resolutions: dict | None = None, raw: bool = False) -> pd.DataFrame:
    """Observations matching one query. Adds `sep_arcsec` and `match` columns.

    `raw=True` searches the raw frames: every entry of the overview is kept
    (calibration and technical frames too), since raw/ holds them all.

    A target name matches by position (cone) or by OBJECT name, also through any
    identifier Sesame knows for the star (HD, BD, V*, ...).
    """
    sel = df if (include_calibration or raw) else df[df["science"]]
    if q.kind == "night":
        lo, hi = q.value
        res = sel[(sel["night"] >= lo) & (sel["night"] <= hi)].copy()
        res["sep_arcsec"] = np.nan
        res["match"] = "night"
        if program is not None:
            res = res[res["prog_id"] == program]
    elif q.kind == "prog":
        res = sel[sel["prog_id"] == q.value].copy()
        res["sep_arcsec"] = np.nan
        res["match"] = "program"
    else:
        ra0 = dec0 = None
        names = {normalize_name(q.value)} if q.kind == "name" else set()
        if q.kind == "coord":
            ra0, dec0 = q.value
        else:
            try:
                r = resolve_target(str(q.value))
                ra0, dec0 = r.ra, r.dec
                names |= {n for n in map(normalize_name, r.aliases) if len(n) >= 3}
                log(f"{q.value}: RA={ra0:.5f} Dec={dec0:+.5f} ({r.source}, {len(r.aliases)} aliases)")
                if resolutions is not None:
                    resolutions[q.label] = {"ra": ra0, "dec": dec0, "source": r.source,
                                            "n_aliases": len(r.aliases)}
            except (LookupError, ConnectionError) as e:
                log(f"{e}; using the OBJECT name only")
        mask = np.zeros(len(sel), bool)
        sep = np.full(len(sel), np.nan)
        if ra0 is not None:
            ok = sel["ra"].notna() & sel["dec"].notna()
            s = angular_separation_deg(sel["ra"].to_numpy(float), sel["dec"].to_numpy(float),
                                       ra0, dec0) * 3600
            sep = np.where(ok, s, np.nan)
            mask |= np.nan_to_num(sep, nan=np.inf) <= radius_arcsec
        by_pos = mask.copy()
        if q.kind == "name":
            mask |= sel["_norm"].isin(names).to_numpy()
        res = sel[mask].copy()
        res["sep_arcsec"] = sep[mask]
        res["match"] = np.where(by_pos[mask], "position", "name")
        if program is not None:
            res = res[res["prog_id"] == program]
    res = res.sort_values("bjd" if res["bjd"].notna().any() else "unseq")
    res.insert(0, "query", q.label)
    return add_cached_snr(res).reset_index(drop=True)


def run_queries(df: pd.DataFrame, queries: Iterable[Query], **kw) -> pd.DataFrame:
    """Run several queries; rows from all of them, tagged by the `query` column."""
    queries = list(queries)
    resolutions: dict = {}
    parts = [run_query(df, q, resolutions=resolutions, **kw) for q in queries]
    out = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()
    out.attrs["search"] = {
        "tool_version": __version__,
        "time": _iso(dt.datetime.now().timestamp()),
        "queries": [{"kind": q.kind, "value": q.value if q.kind != "coord" else list(q.value),
                     "label": q.label} for q in queries],
        "radius_arcsec": kw.get("radius_arcsec", DEFAULT_RADIUS_ARCSEC),
        "only_program": kw.get("program"),
        "include_calibration": kw.get("include_calibration", False),
        "resolved": resolutions,
        "overview": {k: df.attrs.get(k) for k in
                     ("source", "source_modified", "from_cache", "cache_created")},
    }
    return out


# ----------------------------------------------------------------------------
# Local copies
# ----------------------------------------------------------------------------
def _raw_path(row) -> Path:
    """Raw frame of an overview row, under ARCHIVE (which may be mounted elsewhere than /STER)."""
    name = Path(str(row["filename"])).name
    return ARCHIVE / str(row["night"]) / "raw" / name if str(row["night"]) not in ("", "nan", "None") \
        else Path(row["filename"])


def product_paths(row: pd.Series, product: str = "merged") -> list[Path]:
    """Archive paths of the file(s) for one observation (may not exist)."""
    night_dir = ARCHIVE / str(row["night"])
    stem = f"{int(row['unseq']):08d}"
    if product == "raw":
        return [_raw_path(row)]
    if product == "all_reduced":
        try:
            return sorted((night_dir / "reduced").glob(f"{stem}_*"))
        except PermissionError:
            return [night_dir / "reduced" / f"{stem}_(no access)"]
    mode = row["obsmode"] or "HRF_OBJ"
    return [night_dir / "reduced" / f"{stem}_{mode}{_SUFFIX[product]}"]


def _is_file(p: Path) -> bool | None:
    """True/False, or None when the archive denies access."""
    try:
        return p.is_file()
    except PermissionError:
        return None


def copy_observations(obs: pd.DataFrame, outdir: str | Path, product: str = "merged",
                      dry_run: bool = False,
                      progress: Callable[[int, int, str], None] = lambda i, n, s: None,
                      ) -> pd.DataFrame:
    """Copy files to outdir/<query label>/. Returns one status row per file."""
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {list(PRODUCTS)}")
    outdir = Path(outdir).expanduser()
    jobs = []
    for _, row in obs.iterrows():
        paths = product_paths(row, product)
        if not paths:
            jobs.append((row, None))
        jobs += [(row, p) for p in paths]
    status = []
    for i, (row, src) in enumerate(jobs, 1):
        dest_dir = outdir / row["query"]
        if src is None:
            state, dest = "missing", None
        else:
            dest = dest_dir / src.name
            exists = _is_file(src)
            if exists is None:
                state = "no access"
            elif not exists:
                state = "missing"
            elif dest.is_file() and dest.stat().st_size == src.stat().st_size:
                state = "exists"
            elif dry_run:
                state = "would copy"
            else:
                try:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    state = "copied"
                except OSError as e:
                    state = f"error: {e}"
        status.append({"query": row["query"], "unseq": row["unseq"], "source": src,
                       "dest": dest, "status": state})
        progress(i, len(jobs), state if src is None else src.name)
    return pd.DataFrame(status)


def is_normalised_header(hd) -> bool:
    """True for files written by the normalisation tool (it adds a HISTORY line)."""
    try:
        return "Continuum-normalised" in str(hd.get("HISTORY", ""))
    except Exception:
        return False


# Spectra stored as a binary table with array columns: ESO Phase 3 (ADP.*.fits: one row, columns
# WAVE and FLUX), HST x1d (columns WAVELENGTH and FLUX, one row per echelle order or segment).
_WAVE_TO_ANGSTROM = {"angstrom": 1.0, "angstroms": 1.0, "a": 1.0, "nm": 10.0, "um": 1e4, "micron": 1e4}
_WAVE_COLUMNS = ("WAVE", "WAVELENGTH")


def _eso_columns(names) -> bool:
    names = {str(n).upper() for n in names}
    return bool(names & set(_WAVE_COLUMNS)) and any(n.startswith("FLUX") for n in names)


def _table_hdu(hdul):
    """First binary-table HDU that holds a wavelength and a flux column (None if there is none)."""
    for h in hdul[1:]:
        if getattr(h, "columns", None) is not None and _eso_columns(h.columns.names):
            return h
    return None


def _first(keys, *headers, valid=None):
    """First value found under any of `keys` in the headers (None when absent or not valid)."""
    for k in keys:
        for hd in headers:
            v = hd.get(k)
            if v is not None and v != "" and (valid is None or valid(v)):
                return v
    return None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and np.isfinite(v)


def table_meta(hd0, hd1) -> dict:
    """Object, date, MJD, exposure, coordinates, S/N, instrument and programme of a table
    spectrum, whatever the archive calls them (ESO, HST, and the IVOA 'Spectrum' tables of
    IUE and FUSE keep theirs in the table header)."""
    hs = (hd0, hd1)
    mjd = _first(("MJD-OBS", "MJD-BEG", "EXPSTART", "TSTART"), *hs, valid=lambda v: _num(v) and 0 < v < 100000)
    date = _first(("DATE-OBS", "DATE-BEG"), *hs)
    if date is None:
        d = _first(("TDATEOBS", "DATEOBS"), *hs)
        t = _first(("TTIMEOBS", "TIMEOBS"), *hs)
        date = f"{d} {t}" if d and t else d
    if date is None and mjd is not None:
        date = (dt.datetime(1858, 11, 17) + dt.timedelta(days=float(mjd))).isoformat(timespec="seconds")
    inst = _first(("INSTRUME",), *hs)
    mode = _first(("OPT_ELEM", "GRATING"), *hs)
    return {
        "object": _first(("OBJECT", "TARGNAME"), *hs),
        "date": str(date) if date is not None else "", "mjd": float(mjd) if mjd is not None else np.nan,
        "exptime": _first(("EXPTIME", "TEXPTIME", "EXPOSURE", "XPOSURE"), *hs, valid=_num),
        "ra": _first(("RA", "RA_TARG", "TARG_RA"), *hs, valid=_num),
        "dec": _first(("DEC", "DEC_TARG", "TARG_DEC"), *hs, valid=_num),
        "snr": _first(("SNR", "DER_SNR"), *hs, valid=lambda v: _num(v) and v > 0),
        "instrument": f"{inst}/{mode}" if inst and mode else inst,
        "prog": _first(("PROG_ID", "PROPOSID"), *hs), "specsys": _first(("SPECSYS",), *hs),
    }


def merge_orders(segments) -> tuple[np.ndarray, np.ndarray]:
    """Join (wavelength, flux) segments, e.g. echelle orders, into one spectrum sorted by wavelength.

    Segments are ordered by their first wavelength; where two neighbours overlap, each
    keeps its side of the middle of the overlap, so no wavelength appears twice.
    """
    segs = [(np.asarray(w, float), np.asarray(f, float)) for w, f in segments if len(w)]
    segs.sort(key=lambda t: t[0][0])
    out = []
    for w, f in segs:
        if out and w[0] < out[-1][0][-1]:
            mid = 0.5 * (w[0] + out[-1][0][-1])
            pw, pf = out[-1]
            keep = pw <= mid
            out[-1] = (pw[keep], pf[keep])
            take = w > mid
            w, f = w[take], f[take]
        if len(w):
            out.append((w, f))
    if not out:
        return np.array([]), np.array([])
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def read_eso_spectrum(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Wavelength (Angstrom), flux and header values of a table spectrum (ESO Phase 3, HST x1d).

    The wavelength unit is taken from the table (nm for GIRAFFE and X-shooter, Angstrom
    for FEROS, UVES and HST). `FLUX` is used when it holds data, otherwise `FLUX_REDUCED`
    (ADU). Tables with several rows (echelle orders) are concatenated and sorted by
    wavelength; overlapping orders are not merged. Pixels with exactly zero flux are
    padding and become NaN. Wavelengths are used as given: the files do not all say whether
    they are air or vacuum, and `SPECSYS` (BARYCENT, HELIOCEN or TOPOCENT) is the velocity frame.
    """
    from astropy.io import fits
    with fits.open(path) as hdul:
        hd = hdul[0].header
        tab = _table_hdu(hdul)
        if tab is None:
            raise ValueError("no wavelength/flux table in the file")
        names = list(tab.columns.names)
        wname = next(n for n in names if n.upper() in _WAVE_COLUMNS)
        unit = str(tab.columns[wname].unit or "angstrom").strip().lower()
        w2 = np.atleast_2d(np.asarray(tab.data[wname], dtype=float)) * _WAVE_TO_ANGSTROM.get(unit, 1.0)
        col, f2 = None, None
        for cand in ("FLUX", "FLUX_REDUCED"):
            if cand in names:
                v = np.atleast_2d(np.asarray(tab.data[cand], dtype=float))
                if np.any(np.isfinite(v) & (v != 0)):
                    col, f2 = cand, v
                    break
        if col is None:
            raise ValueError("no flux column with data")
        meta = table_meta(hd, tab.header)
    segs = []
    for w, f in zip(w2, f2):                     # one segment per row (echelle order)
        ok = np.isfinite(w)
        w, f = w[ok], np.where(f[ok] == 0, np.nan, f[ok])
        o = np.argsort(w, kind="stable")
        segs.append((w[o], f[o]))
    wave, flux = merge_orders(segs)
    info = {"OBJECT": meta["object"], "DATE-OBS": meta["date"], "MJD-OBS": meta["mjd"],
            "EXPTIME": meta["exptime"], "SNR": meta["snr"], "INSTRUME": meta["instrument"],
            "SPECSYS": meta["specsys"], "PROG_ID": meta["prog"]}
    info["DATE-AVG"] = meta["date"]
    info["FLUX_COLUMN"] = col
    info["NORMALISED"] = is_normalised_header(hd)
    return wave, flux, info


def _is_espadons(hd, data) -> bool:
    """CFHT ESPaDOnS 'i' product from CADC: 2-D image of 12 rows (blocks of wavelength, intensity, error)."""
    return (str(hd.get("INSTRUME", "")).upper().startswith("ESPADONS") and data is not None
            and np.ndim(data) == 2 and np.shape(data)[0] in (6, 12))


def read_espadons_spectrum(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Wavelength (Angstrom) and intensity of an ESPaDOnS 'i' file (Upena / Libre-ESpRIT).

    Rows 0-2 hold the wavelength (nm), the continuum-normalised intensity and its error; the
    normalised intensity is returned (the file's next rows hold the unnormalised intensity
    with its own wavelengths). Orders are joined at the middle of their overlaps. The
    wavelengths are corrected for the Earth's motion (heliocentric) by the pipeline.
    """
    from astropy.io import fits
    with fits.open(path) as hdul:
        hd = hdul[0].header
        a = np.asarray(hdul[0].data, dtype=float)
    w, f = a[0] * 10.0, a[1]                     # nm -> Angstrom
    ok = np.isfinite(w) & np.isfinite(f)
    w, f = w[ok], f[ok]
    cuts = np.flatnonzero(np.diff(w) < 0) + 1    # a wavelength that goes back marks the next order
    wave, flux = merge_orders(zip(np.split(w, cuts), np.split(f, cuts)))
    info = {"OBJECT": hd.get("OBJECT"), "DATE-OBS": hd.get("DATE-OBS"), "MJD-OBS": hd.get("MJD-OBS"),
            "EXPTIME": hd.get("EXPTIME"), "SNR": None, "INSTRUME": hd.get("INSTRUME"),
            "SPECSYS": "HELIOCEN", "PROG_ID": hd.get("RUNID", hd.get("PROP_ID"))}
    info["DATE-AVG"] = hd.get("DATE-OBS")
    info["FLUX_COLUMN"] = "normalised intensity (Upena)"
    info["NORMALISED"] = True
    return wave, flux, info


def read_spectrum(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Wavelength (Angstrom), flux and a few header values of a 1-D FITS spectrum.

    HERMES merged products are sampled in log(wavelength); CTYPE1 decides. ESO Phase 3
    spectra (a binary table with WAVE and FLUX columns) are read by read_eso_spectrum.
    """
    from astropy.io import fits
    with fits.open(path) as hdul:
        hd = hdul[0].header
        if hdul[0].data is None and len(hdul) > 1 and _table_hdu(hdul) is not None:
            kind = "table"
        elif _is_espadons(hd, hdul[0].data):
            kind = "espadons"
        else:
            kind = "hermes"
            flux = np.asarray(hdul[0].data, dtype=float).ravel()
    if kind == "table":
        return read_eso_spectrum(path)
    if kind == "espadons":
        return read_espadons_spectrum(path)
    i = np.arange(flux.size)
    x = hd["CRVAL1"] + (i + 1 - hd.get("CRPIX1", 1.0)) * hd["CDELT1"]
    wave = np.exp(x) if "log" in str(hd.get("CTYPE1", "")).lower() else x
    info = {k: hd.get(k) for k in ("OBJECT", "DATE-AVG", "BJD", "BVCOR", "EXPTIME",
                                   "SNR50", "SNR65", "SNR81")}
    info["NORMALISED"] = is_normalised_header(hd)
    return wave, flux, info


def estimate_snr(wave: np.ndarray, flux: np.ndarray,
                 window: tuple[float, float] = SNR_WINDOW) -> float:
    """Per-pixel S/N of a spectrum from the flux alone (DER_SNR, Stoehr et al. 2008).

    S/N = median(f) / noise, noise = 1.4826/sqrt(6) * median(|2 f_i - f_{i-2} - f_{i+2}|), in `window`.
    No error spectrum or continuum is needed. HERMES pixels are oversampled, so the
    noise is correlated between neighbours and this can read somewhat high: treat
    it as approximate and prefer the header value (SNR65) when there is one.
    """
    f = flux[(wave >= window[0]) & (wave <= window[1])]
    f = f[np.isfinite(f)]
    if f.size < 50:
        return float("nan")
    med_dev = np.median(np.abs(2 * f[2:-2] - f[:-4] - f[4:]))
    noise = 1.482602 / np.sqrt(6) * med_dev
    return float(np.median(f) / noise) if noise > 0 else float("nan")


def _snr_cache_file(window) -> Path:
    return CACHE_DIR / f"snr3_{SNR_KEY}_{window[0]:.0f}_{window[1]:.0f}.csv"


def load_snr_cache(window=SNR_WINDOW) -> dict[int, tuple[float, str]]:
    """unseq -> (S/N, source) with source 'header' or 'estimate'."""
    try:
        d = pd.read_csv(_snr_cache_file(window))
        return {int(u): (float(v), str(src)) for u, v, src in zip(d["unseq"], d["snr"], d["src"])}
    except (OSError, ValueError, KeyError):
        return {}


def save_snr_cache(cache: dict[int, tuple[float, str]], window=SNR_WINDOW) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"unseq": list(cache), "snr": [v[0] for v in cache.values()],
                      "src": [v[1] for v in cache.values()]}).to_csv(_snr_cache_file(window), index=False)
    except OSError:
        pass


def add_cached_snr(res: pd.DataFrame) -> pd.DataFrame:
    """Add snr / snr_src columns from the cache (NaN where not computed yet)."""
    c = load_snr_cache()
    res["snr"] = res["unseq"].map(lambda u: c.get(int(u), (np.nan, ""))[0]).astype(float)
    res["snr_src"] = res["unseq"].map(lambda u: c.get(int(u), (np.nan, ""))[1])
    return res


def compute_snr(obs: pd.DataFrame, local_dir: str | Path | None = None,
                window=SNR_WINDOW, progress: Callable[[int, int, int, float], None]
                = lambda i, n, unseq, snr: None) -> pd.DataFrame:
    """Fill obs['snr'] and obs['snr_src'].

    The S/N is read from the FITS header (SNR65) when the pipeline wrote it;
    older spectra get an estimate from the flux (DER_SNR in `window`).
    Results are cached per exposure in ~/.cache/hermes; NaN if no spectrum.
    """
    cache = load_snr_cache(window)          # archive exposures only, keyed by unseq
    out = obs.copy()
    vals, srcs = [], []
    for i, (_, row) in enumerate(out.iterrows(), 1):
        u = int(row["unseq"])
        local = _local_path(row) is not None  # local files: unseq is not a reliable key
        hit = None if local else cache.get(u)
        if hit is None:
            snr, src = float("nan"), ""
            path = find_spectrum(row, local_dir)
            if path is not None:
                try:
                    w, f, info = read_spectrum(path)
                    h = info.get(SNR_KEY)
                    if isinstance(h, (int, float)) and np.isfinite(h) and h > 0:
                        snr, src = float(h), "header"
                    else:
                        snr, src = estimate_snr(w, f, window), "estimate"
                except Exception:
                    pass
            hit = (snr, src)
            if np.isfinite(snr) and not local:   # failures are not cached (file may appear later)
                cache[u] = hit
        vals.append(hit[0])
        srcs.append(hit[1])
        progress(i, len(out), u, hit[0])
    out["snr"], out["snr_src"] = vals, srcs
    save_snr_cache(cache, window)
    return out


def _eso_row(f: Path, hd0, label: str, i: int) -> dict | None:
    """Table row for a table spectrum, ESO Phase 3 or HST x1d (None when the file is not one)."""
    from astropy.io import fits
    if hd0.get("NAXIS") == 2 and _is_espadons(hd0, np.empty((hd0.get("NAXIS2", 0), 1))):
        mjd = hd0.get("MJD-OBS")
        return {
            "query": label, "unseq": -(i + 1), "prog_id": str(hd0.get("RUNID", "")),
            "obsmode": str(hd0.get("INSTRUME", "")), "bvcor": np.nan, "observer": "",
            "object": str(hd0.get("OBJECT", f.stem)), "ra": hd0.get("RA_DEG", np.nan),
            "dec": hd0.get("DEC_DEG", np.nan),
            "bjd": float(mjd) + 2400000.5 if isinstance(mjd, (int, float)) else np.nan,
            "exptime": hd0.get("EXPTIME", np.nan), "pmtotal": np.nan,
            "date-avg": str(hd0.get("DATE-OBS", "")), "airmass": np.nan,
            "filename": str(f), "night": f.parent.name, "science": True,
            "_norm": normalize_name(hd0.get("OBJECT", "")), "sep_arcsec": np.nan,
            "match": "local", "snr": np.nan, "snr_src": "", "reduced": "ok", "path": str(f),
            "normalised": True}
    if hd0.get("NAXIS") != 0:
        return None
    hd1 = None
    try:
        with fits.open(f) as hdul:
            tab = _table_hdu(hdul)
            if tab is not None:
                hd1 = tab.header
    except Exception:
        return None
    if hd1 is None:
        return None
    m = table_meta(hd0, hd1)
    obj = m["object"] or f.stem
    return {
        "query": label, "unseq": -(i + 1), "prog_id": str(m["prog"] or ""),
        "obsmode": str(m["instrument"] or ""), "bvcor": np.nan, "observer": "",
        "object": str(obj), "ra": m["ra"] if m["ra"] is not None else np.nan,
        "dec": m["dec"] if m["dec"] is not None else np.nan,
        "bjd": m["mjd"] + 2400000.5 if np.isfinite(m["mjd"]) else np.nan,
        "exptime": m["exptime"] if m["exptime"] is not None else np.nan, "pmtotal": np.nan,
        "date-avg": m["date"], "airmass": hd0.get("AIRMASS", np.nan),
        "filename": str(f), "night": f.parent.name, "science": True,
        "_norm": normalize_name(obj), "sep_arcsec": np.nan,
        "match": "local", "snr": float(m["snr"]) if m["snr"] is not None else np.nan,
        "snr_src": "header" if m["snr"] is not None else "", "reduced": "ok", "path": str(f),
        "normalised": is_normalised_header(hd0)}


def scan_directory(directory: str | Path, recursive: bool = False,
                   pattern: str = "*.fits") -> pd.DataFrame:
    """Observation table for 1-D spectra found in a local directory.

    HERMES merged spectra, ESO Phase 3 spectra (FEROS, UVES, GIRAFFE, X-shooter, ...,
    the ADP.*.fits files) and HST x1d tables are recognised; for the latter `obsmode`
    holds the instrument.
    Same columns as an archive query (`query` is the directory name), plus `path`.
    Only the FITS headers are read. Other files are skipped.
    """
    from astropy.io import fits
    d = Path(directory).expanduser()
    if not d.is_dir():
        raise NotADirectoryError(str(d))
    pats = [pattern] if pattern != "*.fits" else ["*.fits", "*.fit", "*.fits.gz", "*.fit.gz"]
    files = sorted({f for pt in pats for f in (d.rglob(pt) if recursive else d.glob(pt))})
    label = Query("name", d.name or "local").label
    rows = []
    for i, f in enumerate(files):
        if f.name.startswith("."):
            continue
        try:
            hd = fits.getheader(f)
            if hd.get("NAXIS") != 1 or "CRVAL1" not in hd or "CDELT1" not in hd:
                eso = _eso_row(f, hd, label, i)
                if eso is not None:
                    rows.append(eso)
                continue
        except Exception:
            continue
        m = re.match(r"0*(\d+)_", f.name)
        h = hd.get(SNR_KEY)
        has_snr = isinstance(h, (int, float)) and np.isfinite(h) and h > 0
        rows.append({
            "query": label, "unseq": int(m.group(1)) if m else -(i + 1),
            "prog_id": hd.get("PROG_ID", -1), "obsmode": hd.get("OBSMODE", ""),
            "bvcor": hd.get("BVCOR", np.nan), "observer": hd.get("OBSERVER", ""),
            "object": str(hd.get("OBJECT", f.stem)), "ra": hd.get("RA", np.nan),
            "dec": hd.get("DEC", np.nan), "bjd": hd.get("BJD", np.nan),
            "exptime": hd.get("EXPTIME", np.nan), "pmtotal": np.nan,
            "date-avg": str(hd.get("DATE-AVG", "")), "airmass": np.nan,
            "filename": str(f), "night": f.parent.name, "science": True,
            "_norm": normalize_name(hd.get("OBJECT", "")), "sep_arcsec": np.nan,
            "match": "local", "snr": float(h) if has_snr else np.nan,
            "snr_src": "header" if has_snr else "", "reduced": "ok", "path": str(f),
            "normalised": is_normalised_header(hd)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["bjd", "unseq"]).reset_index(drop=True)
    return df


def _local_path(row) -> Path | None:
    p = row.get("path") if hasattr(row, "get") else None
    return Path(p) if isinstance(p, str) and p else None


def reduced_status(obs: pd.DataFrame, local_dir: str | Path | None = None,
                   product: str = "merged") -> pd.Series:
    """'ok' / 'missing' / 'noaccess' for the merged reduced spectrum of each row.

    With ``product="raw"`` it is the raw frame (``filename`` in the overview) that is checked.

    A spectrum counts as available when it is in the archive or, like in
    :func:`find_spectrum`, as a local copy in ``local_dir/<query>/``.
    One directory listing per night, so it is fast even for large queries.
    """
    import os
    listing: dict[str, set | None] = {}
    out = []
    if product == "raw":
        for _, row in obs.iterrows():
            lp = _local_path(row)
            if lp is not None:
                out.append("ok" if lp.is_file() else "missing")
                continue
            src = _raw_path(row)
            loc = (Path(local_dir).expanduser() / str(row["query"]) / src.name
                   if local_dir and "query" in row.index else None)
            if loc is not None and loc.is_file():
                out.append("ok")
                continue
            try:
                out.append("ok" if src.is_file() else "missing")
            except PermissionError:
                out.append("noaccess")
        return pd.Series(out, index=obs.index, name="reduced")
    for _, row in obs.iterrows():
        lp = _local_path(row)
        if lp is not None:
            out.append("ok" if lp.is_file() else "missing")
            continue
        if local_dir and "query" in row.index:
            loc = Path(local_dir).expanduser() / str(row["query"]) / product_paths(row, "merged")[0].name
            if loc.is_file():
                out.append("ok")
                continue
        night = str(row["night"])
        if night not in listing:
            try:
                listing[night] = set(os.listdir(ARCHIVE / night / "reduced"))
            except PermissionError:
                listing[night] = None
            except OSError:
                listing[night] = set()
        names = listing[night]
        if names is None:
            out.append("noaccess")
        else:
            out.append("ok" if product_paths(row, "merged")[0].name in names else "missing")
    return pd.Series(out, index=obs.index, name="reduced")


def find_spectrum(row: pd.Series, local_dir: str | Path | None = None) -> Path | None:
    """Merged spectrum for an observation: a local copy if present, else the archive."""
    lp = _local_path(row)
    if lp is not None:
        return lp if lp.is_file() else None
    src = product_paths(row, "merged")[0]
    if local_dir:
        loc = Path(local_dir).expanduser() / row["query"] / src.name
        if loc.is_file():
            return loc
    return src if _is_file(src) else None


def write_provenance(directory: str | Path, info: dict) -> Path:
    """Append a record to <directory>/provenance.json (a list of runs)."""
    d = Path(directory).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    f = d / "provenance.json"
    try:
        runs = json.loads(f.read_text())
    except (OSError, ValueError):
        runs = []
    runs.append({"tool": "hermes-xplorer", "version": __version__,
                 "written": _iso(dt.datetime.now().timestamp()), **info})
    f.write_text(json.dumps(runs, indent=1, default=str))
    return f


def save_lists(obs: pd.DataFrame, outdir: str | Path, info: dict | None = None,
               product: str | None = None) -> list[Path]:
    """Write outdir/<label>/<label>.list (tab separated) and provenance.json per query."""
    info = info if info is not None else obs.attrs.get("search", {})
    written = []
    for label, sub in obs.groupby("query", sort=False):
        d = Path(outdir).expanduser() / label
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{label}.list"
        sub[["query"] + [c for c in SHOW_COLUMNS if c in sub] +
            ["ra", "dec", "sep_arcsec", "match", "filename"]].to_csv(f, sep="\t", index=False)
        q = [x for x in info.get("queries", []) if x.get("label") == label]
        write_provenance(d, {"action": "list", "query": q[0] if q else {"label": label},
                             "n_observations": int(len(sub)), "product": product,
                             "unseq": [int(u) for u in sub["unseq"]],
                             **{k: v for k, v in info.items() if k != "queries"}})
        written.append(f)
    return written


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 2)[-1])
    ap.add_argument("-t", "--target", action="append", default=[], metavar="NAME",
                    help="target name resolved with Sesame (repeatable)")
    ap.add_argument("-c", "--coord", action="append", default=[], metavar='"RA DEC"',
                    help="coordinates, degrees or sexagesimal (repeatable)")
    ap.add_argument("-p", "--program", action="append", default=[], type=int, metavar="ID",
                    help="program ID (repeatable)")
    ap.add_argument("-n", "--night", action="append", default=[], metavar="NIGHT",
                    help="night YYYYMMDD, or a range YYYYMMDD..YYYYMMDD (repeatable)")
    ap.add_argument("--raw", action="store_true",
                    help="search the raw frames: calibration frames included, raw files checked "
                         "and copied (--product raw unless given)")
    ap.add_argument("-l", "--list", metavar="FILE", help="file with one query per line")
    ap.add_argument("--only-program", type=int, metavar="ID",
                    help="restrict target/coordinate results to this program ID")
    ap.add_argument("-r", "--radius", type=float, default=DEFAULT_RADIUS_ARCSEC,
                    help="cone radius in arcsec (default %(default)s)")
    ap.add_argument("--all-modes", action="store_true",
                    help="include calibration and technical frames")
    ap.add_argument("--snr", action="store_true",
                    help="get the S/N of each merged spectrum: SNR65 from the FITS header, else estimated; slow, cached")
    ap.add_argument("--overview", help="path to HermesFullDataOverview.tsv")
    ap.add_argument("--refresh", action="store_true",
                    help="rebuild the parquet cache of the overview table")
    ap.add_argument("--copy", action="store_true", help="copy the data locally")
    ap.add_argument("--product", default=None, choices=list(PRODUCTS),
                    help="what to copy (default merged, or raw with --raw)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be copied")
    ap.add_argument("-o", "--outdir", default=".", help="output directory (default .)")
    ap.add_argument("-d", "--directory", metavar="DIR",
                    help="list the HERMES or ESO Phase 3 spectra in a local directory instead of querying the archive")
    ap.add_argument("--recursive", action="store_true", help="with --directory: include subdirectories")
    ap.add_argument("--archives", nargs="+", choices=["eso", "cadc", "mast"], metavar="ARCH",
                    help="search these other archives (eso, cadc = CFHT ESPaDOnS, mast = HST/IUE/FUSE) for the "
                         "-t/-c targets instead of HERMES; add --retrieve to download the public spectra")
    ap.add_argument("--retrieve", action="store_true", help="with --archives: download the spectra to --outdir")
    ap.add_argument("--gui", action="store_true", help="open the GUI")
    a = ap.parse_args(argv)

    if a.directory:
        obs = scan_directory(a.directory, a.recursive)
        if obs.empty:
            print("No 1-D HERMES spectra found.")
            return 1
        if a.snr:
            obs = compute_snr(obs)
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(obs[["unseq", "date-avg", "object", "prog_id", "exptime", "snr", "snr_src"]]
                  .to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        return 0

    if a.gui or not (a.target or a.coord or a.program or a.night or a.list):
        from .gui import main as gui_main
        gui_main()
        return 0

    queries = [Query("name", t) for t in a.target]
    queries += [Query("coord", parse_coordinates(c)) for c in a.coord]
    if a.archives:
        from . import vo
        qs = queries + [q for q in read_query_file(a.list) if q.kind in ("name", "coord")] if a.list else queries
        res = vo.search_queries(qs, a.archives, a.radius, log=lambda s: print(s, file=sys.stderr))
        if res.empty:
            print("No spectra found.")
            return 1
        with pd.option_context("display.width", 220, "display.max_rows", 500):
            print(res[["query", "archive", "obsmode", "object", "ra", "dec", "date-avg", "exptime", "snr", "wmin", "wmax",
                       "public", "filename"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        if a.retrieve or a.dry_run:
            st = vo.retrieve(res, a.outdir, dry_run=a.dry_run,
                             progress=lambda i, n, s: print(f"\r{i}/{n} {s}", end="", file=sys.stderr))
            print("\n" + st["status"].value_counts().to_string())
        return 0
    queries += [Query("prog", p) for p in a.program]
    for n in a.night:
        nt = parse_night(n)
        if nt is None:
            ap.error(f"not a night or night range: {n!r}")
        queries.append(Query("night", nt))
    if a.list:
        queries += read_query_file(a.list)

    df = load_overview(a.overview, refresh=a.refresh)
    print(overview_summary(df), file=sys.stderr)
    obs = run_queries(df, queries, radius_arcsec=a.radius, include_calibration=a.all_modes,
                      program=a.only_program, raw=a.raw,
                      log=lambda s: print(s, file=sys.stderr))
    if obs.empty:
        print("No observations found.")
        return 1
    if a.snr:
        obs = compute_snr(obs, a.outdir if a.copy else None,
                          progress=lambda i, n, u, v: print(f"\rS/N {i}/{n}", end="", file=sys.stderr))
        print(file=sys.stderr)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(obs[["query"] + SHOW_COLUMNS[:3] + ["ra", "dec"] + SHOW_COLUMNS[3:6] + ["snr", "sep_arcsec", "match"]]
              .to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\n" + obs.groupby("query", sort=False).size().to_string(), file=sys.stderr)

    if a.copy or a.dry_run:
        a.product = a.product or ("raw" if a.raw else "merged")
        lists = save_lists(obs, a.outdir, product=a.product) if not a.dry_run else []
        st = copy_observations(obs, a.outdir, a.product, dry_run=a.dry_run)
        print("\n" + st["status"].value_counts().to_string())
        for f in lists:
            print("list:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())

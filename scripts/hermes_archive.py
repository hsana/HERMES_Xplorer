#!/usr/bin/env python
"""Query the Mercator/HERMES archive and make local copies of the spectra.

The archive lives at /STER/mercator/hermes and is indexed by
HermesFullDataOverview.tsv. Three kinds of query are supported, alone or mixed:

  * a target name   -> coordinates resolved with Sesame (Harvard/CfA mirror of
                       SIMBAD/VizieR), then cone search in the overview + exact
                       match on the OBJECT name written by the observer
  * a RA/DEC pair   -> cone search (degrees, or sexagesimal "hh:mm:ss dd:mm:ss")
  * a program ID    -> every observation of that program

Command line examples
---------------------
  python hermes_archive.py -t "BD+39 4926" -t HD148937
  python hermes_archive.py -c "341.5468 40.1073" -r 20
  python hermes_archive.py -p 10 -p 23 --copy -o ~/HERMES_data
  python hermes_archive.py -l queries.txt --copy --product merged

Query file: one query per line; "#" starts a comment.
  BD+39 4926            -> target name
  341.5468 40.1073      -> coordinates (deg)
  22:46:11.2 +40:06:26  -> coordinates (sexagesimal)
  prog:10  (or p10)     -> program ID

Run without arguments (or with --gui) to open the GUI (hermes_gui.py).
"""
from __future__ import annotations

import argparse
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

ARCHIVE = Path("/STER/mercator/hermes")
OVERVIEW_NAME = "HermesFullDataOverview.tsv"
LOCAL_OVERVIEW = Path(__file__).resolve().parent.parent / "data" / OVERVIEW_NAME
SESAME_URL = "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oI/SNV?{name}"

COLUMNS = ["unseq", "prog_id", "obsmode", "bvcor", "observer", "object", "ra",
           "dec", "bjd", "exptime", "pmtotal", "date-avg", "airmass", "filename"]
SHOW_COLUMNS = ["unseq", "date-avg", "object", "prog_id", "obsmode", "exptime",
                "airmass", "snr", "snr_src", "reduced", "bjd", "bvcor", "observer", "night"]
SNR_KEY = "SNR65"                      # header keyword written by the pipeline (order 65, ~5450 A)
SNR_WINDOW = (5450.0, 5550.0)          # Angstrom, region of the fallback estimate when it is absent
SNR_CACHE_DIR = Path.home() / ".cache" / "hermes"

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


def load_overview(path: str | Path | None = None) -> pd.DataFrame:
    """Read the overview and add the `night` and `science` columns."""
    f = find_overview(path)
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
    df.attrs["source"] = str(f)
    return df


def normalize_name(name: str) -> str:
    """Upper-case, drop everything but letters and digits ('BD+39 4926' -> 'BD394926')."""
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


# ----------------------------------------------------------------------------
# Queries
# ----------------------------------------------------------------------------
@dataclass
class Query:
    """One search: a target name, a coordinate pair, or a program ID."""
    kind: str                       # "name" | "coord" | "prog"
    value: str | int | tuple
    label: str = ""                 # directory / file name

    def __post_init__(self):
        if not self.label:
            if self.kind == "prog":
                self.label = f"prog_{self.value}"
            elif self.kind == "coord":
                self.label = "coord_%.5f_%+.5f" % self.value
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


def parse_query(text: str) -> Query | None:
    """Turn one free-text line into a Query (None for blank / comment lines)."""
    s = text.split("#", 1)[0].strip()
    if not s:
        return None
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


def resolve_name(name: str, timeout: float = 20.0) -> tuple[float, float]:
    """Coordinates (deg, ICRS) from Sesame on the Harvard/CfA mirror (SIMBAD first)."""
    url = SESAME_URL.format(name=urllib.parse.quote(name))
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as e:
        raise ConnectionError(f"Sesame lookup failed for {name!r}: {e}") from e
    m = re.search(r"^%J\s+([-+\d.]+)\s+([-+\d.]+)", text, re.M)
    if not m:
        raise LookupError(f"{name!r} not resolved by Sesame")
    return float(m.group(1)), float(m.group(2))


def angular_separation_deg(ra, dec, ra0, dec0):
    """Great-circle separation (deg), haversine; vectorised over ra/dec."""
    r = np.radians
    a = np.sin((r(dec) - r(dec0)) / 2) ** 2 + \
        np.cos(r(dec)) * np.cos(r(dec0)) * np.sin((r(ra) - r(ra0)) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def run_query(df: pd.DataFrame, q: Query, radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
              include_calibration: bool = False, program: int | None = None,
              log: Callable[[str], None] = lambda s: None) -> pd.DataFrame:
    """Observations matching one query. Adds `sep_arcsec` and `match` columns."""
    sel = df if include_calibration else df[df["science"]]
    if q.kind == "prog":
        res = sel[sel["prog_id"] == q.value].copy()
        res["sep_arcsec"] = np.nan
        res["match"] = "program"
    else:
        ra0 = dec0 = None
        if q.kind == "coord":
            ra0, dec0 = q.value
        else:
            try:
                ra0, dec0 = resolve_name(str(q.value))
                log(f"{q.value}: resolved to RA={ra0:.5f} Dec={dec0:+.5f}")
            except LookupError as e:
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
            mask |= (sel["_norm"] == normalize_name(q.value)).to_numpy()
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
    parts = [run_query(df, q, **kw) for q in queries]
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]


# ----------------------------------------------------------------------------
# Local copies
# ----------------------------------------------------------------------------
def product_paths(row: pd.Series, product: str = "merged") -> list[Path]:
    """Archive paths of the file(s) for one observation (may not exist)."""
    night_dir = ARCHIVE / str(row["night"])
    stem = f"{int(row['unseq']):08d}"
    if product == "raw":
        return [Path(row["filename"])]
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


def read_spectrum(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Wavelength (Angstrom), flux and a few header values of a 1-D HERMES FITS spectrum.

    The merged products are sampled in log(wavelength); CTYPE1 decides.
    """
    from astropy.io import fits
    with fits.open(path) as hdul:
        hd = hdul[0].header
        flux = np.asarray(hdul[0].data, dtype=float).ravel()
    i = np.arange(flux.size)
    x = hd["CRVAL1"] + (i + 1 - hd.get("CRPIX1", 1.0)) * hd["CDELT1"]
    wave = np.exp(x) if "log" in str(hd.get("CTYPE1", "")).lower() else x
    info = {k: hd.get(k) for k in ("OBJECT", "DATE-AVG", "BJD", "BVCOR", "EXPTIME",
                                   "SNR50", "SNR65", "SNR81")}
    return wave, flux, info


def estimate_snr(wave: np.ndarray, flux: np.ndarray,
                 window: tuple[float, float] = SNR_WINDOW) -> float:
    """Per-pixel S/N of a spectrum from the flux alone (DER_SNR, Stoehr et al. 2008).

    S/N = 1.4826/sqrt(6) * median(f) / median(|2 f_i - f_{i-2} - f_{i+2}|) in `window`.
    No error spectrum or continuum is needed, but the pixels are oversampled, so
    the value is approximate (it tends to be somewhat optimistic).
    """
    f = flux[(wave >= window[0]) & (wave <= window[1])]
    f = f[np.isfinite(f)]
    if f.size < 50:
        return float("nan")
    noise = np.median(np.abs(2 * f[2:-2] - f[:-4] - f[4:]))
    return float(1.482602 / np.sqrt(6) * np.median(f) / noise) if noise > 0 else float("nan")


def _snr_cache_file(window) -> Path:
    return SNR_CACHE_DIR / f"snr2_{SNR_KEY}_{window[0]:.0f}_{window[1]:.0f}.csv"


def load_snr_cache(window=SNR_WINDOW) -> dict[int, tuple[float, str]]:
    """unseq -> (S/N, source) with source 'header' or 'estimate'."""
    try:
        d = pd.read_csv(_snr_cache_file(window))
        return {int(u): (float(v), str(src)) for u, v, src in zip(d["unseq"], d["snr"], d["src"])}
    except (OSError, ValueError, KeyError):
        return {}


def save_snr_cache(cache: dict[int, tuple[float, str]], window=SNR_WINDOW) -> None:
    try:
        SNR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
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


def scan_directory(directory: str | Path, recursive: bool = False,
                   pattern: str = "*.fits") -> pd.DataFrame:
    """Observation table for 1-D HERMES spectra found in a local directory.

    Same columns as an archive query (`query` is the directory name), plus `path`.
    Only the FITS headers are read. Files that are not 1-D log/linear spectra are skipped.
    """
    from astropy.io import fits
    d = Path(directory).expanduser()
    if not d.is_dir():
        raise NotADirectoryError(str(d))
    files = sorted(d.rglob(pattern) if recursive else d.glob(pattern))
    label = Query("name", d.name or "local").label
    rows = []
    for i, f in enumerate(files):
        if f.name.startswith("."):
            continue
        try:
            hd = fits.getheader(f)
            if hd.get("NAXIS") != 1 or "CRVAL1" not in hd or "CDELT1" not in hd:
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
            "snr_src": "header" if has_snr else "", "reduced": "ok", "path": str(f)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["bjd", "unseq"]).reset_index(drop=True)
    return df


def _local_path(row) -> Path | None:
    p = row.get("path") if hasattr(row, "get") else None
    return Path(p) if isinstance(p, str) and p else None


def reduced_status(obs: pd.DataFrame) -> pd.Series:
    """'ok' / 'missing' / 'noaccess' for the merged reduced spectrum of each row.

    One directory listing per night, so it is fast even for large queries.
    """
    import os
    listing: dict[str, set | None] = {}
    out = []
    for _, row in obs.iterrows():
        lp = _local_path(row)
        if lp is not None:
            out.append("ok" if lp.is_file() else "missing")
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


def save_lists(obs: pd.DataFrame, outdir: str | Path) -> list[Path]:
    """Write outdir/<label>/<label>.list (tab separated) for every query."""
    written = []
    for label, sub in obs.groupby("query", sort=False):
        d = Path(outdir).expanduser() / label
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{label}.list"
        sub[["query"] + [c for c in SHOW_COLUMNS if c in sub] +
            ["ra", "dec", "sep_arcsec", "match", "filename"]].to_csv(f, sep="\t", index=False)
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
    ap.add_argument("--copy", action="store_true", help="copy the data locally")
    ap.add_argument("--product", default="merged", choices=list(PRODUCTS),
                    help="what to copy (default %(default)s)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be copied")
    ap.add_argument("-o", "--outdir", default=".", help="output directory (default .)")
    ap.add_argument("-d", "--directory", metavar="DIR",
                    help="list the HERMES spectra in a local directory instead of querying the archive")
    ap.add_argument("--recursive", action="store_true", help="with --directory: include subdirectories")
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

    if a.gui or not (a.target or a.coord or a.program or a.list):
        from hermes_gui import main as gui_main
        gui_main()
        return 0

    queries = [Query("name", t) for t in a.target]
    queries += [Query("coord", parse_coordinates(c)) for c in a.coord]
    queries += [Query("prog", p) for p in a.program]
    if a.list:
        queries += read_query_file(a.list)

    df = load_overview(a.overview)
    print(f"Overview: {df.attrs['source']} ({len(df)} rows)", file=sys.stderr)
    obs = run_queries(df, queries, radius_arcsec=a.radius, include_calibration=a.all_modes,
                      program=a.only_program, log=lambda s: print(s, file=sys.stderr))
    if obs.empty:
        print("No observations found.")
        return 1
    if a.snr:
        obs = compute_snr(obs, a.outdir if a.copy else None,
                          progress=lambda i, n, u, v: print(f"\rS/N {i}/{n}", end="", file=sys.stderr))
        print(file=sys.stderr)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(obs[["query"] + SHOW_COLUMNS[:6] + ["snr", "sep_arcsec", "match"]]
              .to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\n" + obs.groupby("query", sort=False).size().to_string(), file=sys.stderr)

    if a.copy or a.dry_run:
        lists = save_lists(obs, a.outdir) if not a.dry_run else []
        st = copy_observations(obs, a.outdir, a.product, dry_run=a.dry_run)
        print("\n" + st["status"].value_counts().to_string())
        for f in lists:
            print("list:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())

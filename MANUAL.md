# HERMES Xplorer – short user manual

Find Mercator/HERMES observations, plot, normalise and compare the spectra, and make local copies.

## 1. Install and start

```bash
micromamba create -n hermes --override-channels -c conda-forge python=3.12 pip
micromamba activate hermes
pip install -e ".[dev]"        # from the repository folder; installs numpy, pandas, pyarrow, scipy, astropy, matplotlib
hermes-xplorer                 # the GUI   (also: python -m hermes_xplorer)
hermes-archive -h              # the command line
pytest                         # the test suite (needs no archive and no network)
```

Needs the archive mounted at `/STER/mercator/hermes` (the overview table is read from there; a copy in `data/` is the fallback). Name look-up needs internet (Sesame, Harvard/CfA mirror, CDS as fallback); names already resolved are remembered and work offline.

## 2. The overview table and its cache

The overview table (about 590 000 rows) is parsed once and kept as a parquet file in `~/.cache/hermes/` (outside the repository, never uploaded to GitHub). The top line of the main window states the table used, its size, **when the cache was created** and when the archive table was last modified. If the archive table is newer than the cache, the line turns orange: press **Refresh overview** to rebuild the cache. On the command line, `--refresh` does the same.

## 3. Finding observations (main window)

Type one query per line in the **Queries** box, then **Search**:

| You type | Meaning |
|---|---|
| `BD+39 4926` | target name: resolved to coordinates, then cone search + match on the OBJECT name **or any identifier SIMBAD knows** (HD, BD, V*, …) |
| `341.5468 40.1073` or `22:46:11.2 +40:06:26` | coordinates (degrees or sexagesimal) |
| `prog:10` | every observation of program 10 |
| `night:20250822` or `20250822` | every frame of one night (YYYYMMDD) |
| `20250822..20250901` | every frame of a range of nights (`night:…` prefix optional) |

Text after a `#` is ignored, so the example lines in the box work as they are once you remove the leading `#`. Options: **Radius** (arcsec, default 10), **Only program ID**, **Include calibrations**, **Search raw frames**. **Load query file…** reads a text file with the same syntax.

**Search raw frames** lists every entry of the overview for the query, calibration and technical frames included (raw/ holds them all; a night query is the natural way to see a whole night). The green/red colour then tells whether the **raw file** exists, and *Copy* switches to `raw`. On the command line: `-n 20250822..20250901` and `--raw`.

The table shows the observations. It includes the target coordinates (**ra**, **dec**, in degrees, also in the Other archives dialog). **Click a column heading to sort on it** (numbers by value, text alphabetically; click again to reverse, ▲/▼ shows the order; empty cells stay last). Sorting does not change the selection or the colours, and *Batch normalise* then follows the displayed order. A new search resets the order. **Green** rows have a reduced spectrum in the archive (or in the output directory); **red** rows do not (or you have no read access).

**S/N column:** press **Compute S/N** (selected rows, or all). It is `SNR65` from the FITS header when present, otherwise an estimate from the flux, shown with `~` (approximate, can read high; prefer the header value). Values are cached in `~/.cache/hermes/`.

**For Daniel** menu (top of the window): *Check whether this version is up to date…* compares the installed version, and for a git checkout also the current commit, with the GitHub repository (needs an internet connection) and tells you how to update. *Installed version* shows the version number.

**Other archives (ESO, CFHT, MAST).** The **Other archives (ESO, CFHT, MAST)…** button searches, for the target names and coordinates in the query box (radius from the options), three archives through the standard TAP/ObsCore service:
- **ESO**: Phase 3 reduced spectra (FEROS, UVES, GIRAFFE, X-shooter, HARPS, …). The service can take a minute.
- **CFHT** (via CADC): ESPaDOnS intensity spectra (the `…i.fits` products; the polarimetric `p` products are left out). The file's continuum-normalised intensity (as normalised by the Upena/Libre-ESpRIT pipeline, wavelengths already corrected for the Earth's motion) is what is read, orders joined in the middle of their overlaps, and the spectrum is flagged as normalised.
- **MAST**: HST (extracted `x1d` and coadded `cspec`/`aspec` spectra), IUE low dispersion and FUSE (their VO tables, `…_vo.fits`). Images, previews, logs and raw data are left out. IUE high-dispersion spectra are not offered: their files hold per-order calibration factors, which are not supported yet. The normalisation tool is tuned for optical spectra and does little on these ultraviolet ones.

A search downloads nothing. Select rows (none = all) and press **Retrieve**: after a confirmation, the public spectra go to `<Output dir>/<target>/<archive>/`, and **Open retrieved spectra in the main window** reads them like any directory. Spectra still in their proprietary period are listed but never retrieved (that needs an archive account). Sizes shown are the archives' estimates (MAST's are not shown). An archive that does not answer is skipped and logged; temporary errors are retried. Command line: `hermes-archive -t "HD 93250" --archives eso mast --retrieve -o ~/HERMES_data` (`--dry-run` lists what would be fetched). Program and night queries exist for HERMES only.

## 4. Working from a directory instead of the archive

**Open spectra from a directory…** reads every 1-D HERMES FITS file in a folder (optionally including subfolders), using the FITS headers. Plot, S/N, normalise, line preview, stack and batch then work on those files. *Copy data locally* is not needed in this mode.

**Spectra from other observatories.** ESO Phase 3 spectra (the `ADP.*.fits` files of FEROS, UVES, GIRAFFE, X-shooter, …), HST (STIS x1d and coadds), IUE low-dispersion and FUSE VO tables, and CFHT ESPaDOnS `…i.fits` files are recognised too (each tested on real files) and used exactly like HERMES spectra (plot, normalise, line preview, stack). Point the directory loader at them, for instance `/STER/GaiaBH/archive/spectra/ESO_spectra/HD_93250_5350383460949215232` with *Also search subdirectories* ticked so the instrument folders are read, or at the folders filled by the archive search above. The table's `obsmode` column then holds the instrument and `prog_id` the programme. Things to know:
- Wavelengths are converted to Å from the table's unit. They are used as given: ESO files do not all say whether they are air or vacuum (HERMES wavelengths are air), so compare lines across instruments with care.
- The velocity frame differs between files (header `SPECSYS`: BARYCENT for FEROS, HELIOCEN for GIRAFFE, TOPOCENT for UVES and X-shooter). Do not align or stack spectra from different frames without correcting them first.
- The `FLUX` column is used, or `FLUX_REDUCED` (ADU) when `FLUX` is empty. Pixels with exactly zero flux are padding and shown as gaps. Tables with several rows (echelle orders, as in HST x1d files) are joined at the middle of the order overlaps.
- S/N is the header `SNR`; times come from `MJD-OBS` (start of exposure, UTC). Normalised ESO spectra are saved as a WAVE/FLUX table and can be reloaded.

## 5. Copying data

Set **Copy** (what to copy) and **Output dir**, select rows (or none for all), press **Copy data locally**. Files go to `<Output dir>/<star or prog_N>/` with a `.list` file and a `provenance.json` recording the query, radius, resolved coordinates, overview table, product and tool version. Products: `merged` (default), `merged_var`, `raw`, `all_reduced`. Existing files are skipped.

## 6. Plotting

Select rows (Ctrl/Shift for several) and press **Plot selected**, or double-click a row. **Select spectra…** opens a check list of the spectra in the plot window (with All / None / Invert / Normalised only and a text filter): only the ticked ones are displayed, and the line preview, the normalisation chooser and the stack window all follow that choice. Each spectrum keeps its colour when others are hidden. The plot window offers median normalisation, vertical offset, wavelength range, **Autoscale** and **Save figure…**, plus the tools below.

## 7. Normalising

**Normalise…** opens the continuum tool for one spectrum:
- **Auto anchors** places the continuum. Adjustable: window, *blue window* (narrower windows below 4300 Å, where the signal changes fast), percentile and curve type.
- **Skip telluric bands** and **Skip Balmer lines** (on by default) keep anchors off those regions; they are shaded orange and blue. **Mask a range** lets you drag on the spectrum to exclude more (shaded red); **Clear my masks** removes them. Press *Auto anchors* again after changing masks.
- Left click adds an anchor, right click removes the nearest one (switch the zoom/pan tool off first). **Undo**, **Clear anchors**.
- **Save template…** stores the continuum (anchor positions, curve, masks, parameters) as JSON; **Load template…** applies it to another spectrum: the positions are kept and the levels re-measured there.
- **Apply to plot**, **Save normalised…** (FITS with the original header, or text; a `.json` continuum file is written beside it) and **Save diagnostic plot…**.

**Batch normalise…** (main window) processes the selected rows, or all rows with a reduced spectrum:
- *Visual confirmation*: each spectrum opens for review – **Accept & save**, **Skip**, **Accept & go blind for the rest**, **Stop batch** – and you can edit anchors and masks first.
- *Blind*: automatic, everything saved.
- Options: window, blue window, percentile, curve, telluric/Balmer skipping, or **Use a continuum template…** for all spectra.

Output in `<Output dir>/<query>/normalised/`: `*_norm.fits`, `*_norm.json` (the continuum used), `diagnostics/*.png`, `normalisation_summary.csv` (a `check` flag marks spectra whose continuum median at 5400–5600 Å is off by more than 2%) and `provenance.json`.

## 8. Line preview

**Line preview…** shows velocity-space panels around key OB-star lines for the plotted spectra: Balmer, He I, He II, C, N, O, Mg (Si optional). Each panel is ±500 km/s wide by default and the panels are laid out in 5 columns (rows as needed). Choose groups, **columns**, **rows** (blank = automatic), a width multiplier and an offset; if rows × columns is smaller than the number of lines, the preview is split into pages (**◀ ▶**), and **Save all pages (PDF)…** writes every page to one PDF; **Widths…** opens a panel to set the half-width of every line (or all at once), remembered between sessions in `~/.config/hermes_xplorer/line_widths.json`; **Mark neighbouring lines** labels other known lines inside a panel; **Save figure…** exports it. Air wavelengths, barycentric frame (the pipeline has already applied the barycentric correction; `BVCOR` in the header is for reference); no stellar radial-velocity correction. Spectra not normalised with the tool are flattened locally around each line.

## 9. Stack and dynamic spectrum

Plot two or more spectra, then **Stack / dynamic…**:
- The top panel is the co-added spectrum (equal or S/N² weights), with the individual spectra in grey. Tick **Align in velocity** to cross-correlate each spectrum with the first one in a wavelength range (default 4400–4600 Å) and shift it before adding – meant for stars whose lines do not move, or to remove a small offset between epochs; do not use it on a binary if you care about the orbital motion.
- The bottom panel is a dynamic spectrum around a line of your choice (ordered by BJD).
- **Save stacked spectrum…** writes FITS (log-wavelength WCS like the archive files) or text; **Save figure…** exports the plot.
- Normalise the spectra first if you can; otherwise each is divided by its median.

## 10. Command line

```bash
hermes-archive -t "BD+39 4926" -t HD148937          # names
hermes-archive -c "341.5468 40.1073" -r 20          # coordinates
hermes-archive -p 10 -p 23 --copy -o ~/HERMES_data  # programs + copy
hermes-archive -l queries.txt --copy --snr
hermes-archive -d ~/my_spectra --snr                # a local directory
hermes-archive -n 20250822..20250901              # every frame of a range of nights
hermes-archive -n 20250822 --raw --copy -o ~/raw     # raw frames of a night, copied
hermes-archive -p 10 --refresh                      # rebuild the overview cache first
```

## 11. Troubleshooting

- **No overview table**: mount `/STER` or put `HermesFullDataOverview.tsv` in `data/`. If `/STER` is not mounted the copy in `data/` is used and the top line says so.
- **Name not resolved / offline**: only the OBJECT-name match is used; try coordinates. Names resolved once are cached in `~/.cache/hermes/names.json`.
- **"no access" / red rows**: some nights are not readable with your account, or `/STER` is not mounted (then only local copies in the output directory count as available).
- **Early 2009 data** have no reduced files in the archive; copy `raw` instead.
- **Odd behaviour in a window**: the batch dialog and the main window show errors in their log boxes.

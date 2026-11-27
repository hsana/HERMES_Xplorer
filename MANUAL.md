# HERMES Xplorer – short user manual

Find Mercator/HERMES observations, plot and normalise the spectra, and make local copies.

## 1. Install and start

```bash
micromamba create -n hermes --override-channels -c conda-forge python=3.12 numpy pandas scipy astropy matplotlib
micromamba activate hermes
python scripts/hermes_gui.py          # the GUI
python scripts/hermes_archive.py -h   # the command line
```

Needs the archive mounted at `/STER/mercator/hermes` (the overview table is read from there; a copy in `data/` is the fallback). Name look-up needs internet (Sesame, Harvard/CfA mirror).

## 2. Finding observations (main window)

Type one query per line in the **Queries** box, then **Search**:

| You type | Meaning |
|---|---|
| `BD+39 4926` | target name, resolved to coordinates, then cone search + OBJECT-name match |
| `341.5468 40.1073` or `22:46:11.2 +40:06:26` | coordinates (degrees or sexagesimal) |
| `prog:10` | every observation of program 10 |

Options: **Radius** (arcsec, default 10), **Only program ID**, **Include calibrations**. Text after a `#` is ignored, so the example lines in the box work as they are once you remove the leading `#`. **Load query file…** reads a text file with the same syntax.

The table shows the observations. **Green** rows have a reduced spectrum in the archive; **red** rows do not (or you have no read access).

**S/N column:** press **Compute S/N** (selected rows, or all). It is `SNR65` from the FITS header when present, otherwise an estimate from the flux, shown with `~`. Values are cached in `~/.cache/hermes/`.

## 3. Working from a directory instead of the archive

**Open spectra from a directory…** reads every 1-D HERMES FITS file in a folder (optionally including subfolders), using the FITS headers. Everything below (plot, S/N, normalise, line preview, batch) then works on those files. *Copy data locally* is not needed in this mode.

## 4. Copying data

Set **Copy** (what to copy) and **Output dir**, select rows (or none for all), press **Copy data locally**.
Files go to `<Output dir>/<star or prog_N>/` together with a `.list` file. Products: `merged` (default), `merged_var`, `raw`, `all_reduced`. Existing files are skipped.

## 5. Plotting

Select rows (Ctrl/Shift for several) and press **Plot selected**, or double-click a row. In the plot window: zoom/pan toolbar, median normalisation, vertical offset, wavelength range, **Autoscale**, **Save figure…**.

## 6. Normalising

**Normalise…** (plot window) opens the continuum tool for one spectrum:
- **Auto anchors** places the continuum automatically (window, percentile and curve type are adjustable).
- Left click adds an anchor, right click removes the nearest one (switch the zoom/pan tool off first). **Undo**, **Clear anchors**.
- **Apply to plot** puts the normalised spectrum in the plot window; **Save normalised…** writes a FITS file (original header kept) or a text file; **Save diagnostic plot…** saves the figure.

The blue end (below ~4200 Å) has little signal; check it and add anchors by hand if needed.

**Batch normalise…** (main window) processes the selected rows, or all rows with a reduced spectrum:
- *Visual confirmation*: each spectrum opens for review – **Accept & save**, **Skip**, **Accept & go blind for the rest**, **Stop batch**. You can edit anchors before accepting.
- *Blind*: automatic, everything saved.

Output in `<Output dir>/<query>/normalised/`: `*_norm.fits`, `diagnostics/*.png`, and `normalisation_summary.csv` (a `check` flag marks spectra whose continuum median at 5400–5600 Å is off by more than 2%).

## 7. Line preview

**Line preview…** (plot window) shows velocity-space panels around key OB-star lines for the plotted spectra: Balmer, He I, He II, C, N, O, Mg (Si optional). Choose groups, number of columns, width and offset; **Save figure…** exports it. Air wavelengths, observer frame (no radial-velocity or barycentric correction). Spectra not normalised with the tool are flattened locally around each line.

## 8. Command line

```bash
python scripts/hermes_archive.py -t "BD+39 4926" -t HD148937          # names
python scripts/hermes_archive.py -c "341.5468 40.1073" -r 20          # coordinates
python scripts/hermes_archive.py -p 10 -p 23 --copy -o ~/HERMES_data  # programs + copy
python scripts/hermes_archive.py -l queries.txt --copy --snr
python scripts/hermes_archive.py -d ~/my_spectra --snr                # a local directory
```

## 9. Troubleshooting

- **No overview table**: mount `/STER` or put `HermesFullDataOverview.tsv` in `data/`.
- **Name not resolved**: only the OBJECT-name match is used; try coordinates.
- **"no access" / red rows**: some nights are not readable with your account.
- **Early 2009 data** have no reduced files in the archive; copy `raw` instead.

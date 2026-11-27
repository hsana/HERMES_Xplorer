# HERMES Xplorer

See [MANUAL.md](MANUAL.md) for the user manual.

Analysis of Mercator/HERMES spectroscopic observations.

## Layout
- `data/` — raw and catalogue data (not tracked), e.g. `HermesFullDataOverview.tsv`
- `scripts/` — target-list builders and readers
- `notebooks/` — exploratory analysis
- `results/` — outputs (not tracked)
- `docs/` — notes

## Environment
    micromamba create -f environment.yml
    micromamba activate hermes

Note: scripts import `ivs` / `IvSPythonRepository` (KU Leuven IvS repository), which must be installed separately.

## Retrieving data from the archive
`scripts/hermes_archive.py` (CLI) and `scripts/hermes_gui.py` (GUI, `python scripts/hermes_gui.py`):

    python scripts/hermes_archive.py -t "BD+39 4926" -t HD148937      # names (resolved with Sesame, Harvard mirror)
    python scripts/hermes_archive.py -c "341.5468 40.1073" -r 20      # coordinates, radius in arcsec
    python scripts/hermes_archive.py -p 10 -p 23 --copy -o ~/HERMES_data
    python scripts/hermes_archive.py -l queries.txt --copy --product merged

The GUI can also open spectra from a directory (*Open spectra from a directory…*). In the GUI, click rows in the table (Ctrl/Shift for several) and press **Plot selected**, or double-click a row to plot just that spectrum. The plot window has zoom/pan, median normalisation, vertical offsets and a wavelength range. It needs `matplotlib` (already in `environment.yml`).

**Row colours:** green = a reduced merged spectrum exists in the archive, red = none (or no read access).

**Plot window tools:** *Normalise…* opens an interactive continuum tool (auto anchors, left click adds an anchor, right click removes one, *Apply to plot* / *Save normalised…*; needs `scipy`). *Line preview…* shows velocity-space panels for Balmer, He I, He II, C, N, O, Mg (and optionally Si) lines, using air wavelengths in the observer frame.

**Saving diagnostics:** the plot window, the line preview and the normalisation window each have a *Save figure…* / *Save diagnostic plot…* button (PNG, PDF or SVG).

**Batch normalisation:** *Batch normalise…* in the main window processes the selected rows (or every row with a reduced spectrum), one after the other. *Visual confirmation* opens each spectrum in the normalisation window (accept, edit the anchors then accept, skip, accept and go blind for the rest, or stop). *Blind* normalises everything automatically. Output goes to `<outdir>/<query>/normalised/` (`*_norm.fits` with the original header, `diagnostics/*.png`, and `normalisation_summary.csv` with a `check` flag when the continuum median in 5400–5600 Å is off by more than 2%).

**S/N column:** click **Compute S/N** (selected rows, or all) in the GUI, or use `--snr` on the command line. It is `SNR65` from the FITS header (about 5450 Å) when the pipeline wrote it, otherwise an estimate from the flux (marked `~`). Values are cached in `~/.cache/hermes/`.

Copies go to `<outdir>/<star or prog_N>/` together with a `.list` file. Products: `merged` (default), `merged_var`, `raw`, `all_reduced`.
The overview table is read from `/STER/mercator/hermes/` (falls back to `data/`).

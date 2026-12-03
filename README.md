# HERMES Xplorer

See [MANUAL.md](MANUAL.md) for the user manual.

Analysis of Mercator/HERMES spectroscopic observations.

## Layout
- `src/hermes_xplorer/` – the package: `archive.py` (queries, overview cache, copies, S/N), `gui.py`, `norm.py` (continuum tool, batch), `lines.py` (line preview), `stack.py` (co-adding, dynamic spectrum), `update.py` (version check against GitHub), `vo.py` (search and retrieval at ESO, CFHT/CADC and MAST)
- `tests/` – pytest suite (synthetic data, no archive needed)
- `data/` – local overview table fallback (not tracked), `results/` – outputs (not tracked)
- `docs/`, `notebooks/` – notes and exploration

## Install and run
    micromamba create -n hermes --override-channels -c conda-forge python=3.12 pip
    micromamba activate hermes
    pip install -e ".[dev]"
    hermes-xplorer          # GUI
    hermes-archive -h       # command line
    pytest

See [MANUAL.md](MANUAL.md) for everything the GUI and the command line can do.
The parsed overview table is cached in `~/.cache/hermes/` (never in the repository).

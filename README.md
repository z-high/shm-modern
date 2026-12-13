# SeismicHandler Modern (`SHM` & `SHC`) — v3.1

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-green.svg)](https://www.riverbankcomputing.com/software/pyqt/)

A ground-up modernization of Dr. Klaus Stammler's BGR **SeismicHandler Motif (`SHM`)** and **Command Interpreter (`SHC`)**, written in **Python 3.10+ (3.12 recommended), PyQt6, NumPy, SciPy, ObsPy, NonLinLoc, USGS SKHASH, Pyrocko, and Matplotlib**.

`shm-modern` combines a QGIS-inspired interactive multi-trace desktop GUI (`shm`) and a scriptable command-line interpreter (`shc`) with modern data acquisition, live earthquake monitoring, interactive global mapping, and inversion fit diagnostics.

---

## Screenshots

### Main Waveform Workspace & Magnifier
![Main Waveform Workspace](docs/screenshots/main_workspace.png)
*Multi-trace GRF array section (`GRF_031102_0225.GSE`, `Z`/`N`/`E` component colors) with `BP 0.5–2.5 Hz` filter, synchronized Magnifier zoom window, Phase Picking dock, and Event Parameters.*

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Fit Diagnostics — Travel-Time Residuals &amp; 95% Error Ellipse</strong><br/>
      <img src="docs/screenshots/fit_diagnostics_location.png" alt="Fit Diagnostics Location" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>Focal Mechanism &amp; Moment Tensor (USGS SKHASH + Pyrocko)</strong><br/>
      <img src="docs/screenshots/fit_diagnostics_focal.png" alt="Focal Mechanism Beachball" width="100%"/>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Wideband Array FK Analysis &amp; Slowness Calibration</strong><br/>
      <img src="docs/screenshots/fk_analysis.png" alt="Wideband FK Analysis" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>Interactive World Map — Stations, Events &amp; Ray Paths</strong><br/>
      <img src="docs/screenshots/world_map.png" alt="Interactive World Map" width="100%"/>
    </td>
  </tr>
</table>

---

## Key Features

### Waveform Display, Reporting & Guided Workflow
- **QGIS-Inspired Multi-Trace Canvas**: Smooth multi-trace display with component-colored traces (`Z`/`N`/`E`), optional dockable zoomed magnifier view via 2-layer `QPixmap` offscreen buffering and vectorized min/max envelope decimation, horizontal time-zoom, trace row-height controls, and per-trace overlay filter rendering (`ADDFIL` / `COLOUR_ADDFIL`).
- **Interactive World Map**: Global station database (`GRF`, `GRSN`, `GERES`, and workspace traces) over a bundled vector country basemap (`shm_app/assets/world_countries.json.gz`), German quarry sites, concentric distance rings, curved great-circle ray paths, active/live event overlays, station/event search, parameter adoption, and direct handoff to waveform downloaders.
- **Publication-Grade Vector Bulletins (`REPORT`)**: Headless generation of multi-page vector **PDF** and self-contained **SVG** observatory bulletins combining waveform sections, travel-time residuals, station map, and focal mechanism beachball plots (`shm_app/gui/reporting.py`).
- **Session Autosave & Crash Recovery**: Atomic workspace persistence (`.shm_session.json` by default) with unclean-shutdown recovery prompts, configurable via `SHM_SESSION_PATH` and `SHM_NO_SESSION_PROMPT=1` (`shm_app/core/session.py`).
- **Tutorial Mode & Parameter Docks**: Toggleable guided tooltips across menus, toolbars, docks, sliders, and dialogs alongside dockable Phase Picking and Event Parameters panels.

### Data Formats & Real-Time Acquisition
- **Waveform & Station Formats**: Mini-SEED (`Steim-1`, `Steim-2`, `Float32`, and SFD index lists), GSE1/GSE2 (`CM6`, `INT`, `FLT`), SH Q-Files (`.QHD`/`.QBN`), ASCII, and FDSN **StationXML** (`READSXML`).
- **Catalog & Event Exchange**: Legacy `.evt` event bulletins, **QuakeML 1.2** import/export (`READQML` / `WRITEQML`), and **GeoJSON** feature export (`WRITEGEOJSON` with station geometry, 95% error ellipse, and focal mechanisms).
- **SeedLink v3.1 Streaming**: Native pure-Python TCP SeedLink streaming client and thread-safe waveform ring buffer (`shm_app/io/seedlink.py`), integrated into the GUI (`Tools -> SeedLink Stream...`) via `LiveEventCoordinator`.
- **BGR / EIDA FDSN Downloader**: Built-in dialog with `GRF` / `GRSN` / `GERES` / `Workspace` presets, UTC window synchronization, channel/component filters, progress tracking, and automatic loading/SFD generation.
- **Opt-In Live Event Mode**: Real-time monitoring of EMSC WebSocket, GFZ, and USGS feeds with tiered distance/magnitude relevance filtering, automatic observatory or epicenter-near station planning, background Mini-SEED prefetching, and configurable auto-load policies.

### Signal & Array Processing
- **Filtering, Simulation & Autocutting (`SciPy` & `ObsPy`)**: Butterworth (`LP`, `HP`, `BP`, `BR`) via `scipy.signal.butter`/`sosfiltfilt`, recursive IIR LPC filters, StationXML `remove_response` & Wood-Anderson `simulate` via `ObsPy`, legacy instrument simulation/restitution (`WWSSN`, `Wood-Anderson`, `Kirnos`, `SRO`, `LRSM`), **overlay filters** (`ADDFIL` / `COLOUR_ADDFIL`), **filter-transient autocutting** (`AUTOCUT` command and `/AUTOCUT` qualifier), demean, detrend, despike, integration, differentiation, Hilbert transform (`scipy.signal.hilbert`), and analytic envelopes.
- **Spectra & 3C Polarization**: FFT / Welch PSD (`scipy.signal.welch`) / MEM spectra, spectrograms, polarization filtering, and 3-component `LQT` rotation (`obspy.signal.rotate`).
- **Array Processing & Calibration**: Plane-wave beamforming, phase-weighted stacking (`PWS`), **slowness/azimuth calibration** (`CALIB` with `/ARRAY` or external calibration tables), plus non-blocking background `QThread` workers for wideband **FK analysis** (Bartlett BF & Capon MVDR via `obspy.signal.array_analysis.array_processing`) and **Vespagrams**.

### Earthquake Location, Focal Mechanisms, Magnitudes & Fit Diagnostics
- **Location & Phase Identification (`NonLinLoc` & `ObsPy TauP`)**: 3D probabilistic OctTree hypocenter inversion via **NonLinLoc** (`Vel2Grid`, `Grid2Time`, `NLLoc`), iterative Geiger/LocSAT network location using **ObsPy TauP** (IASP91 + custom `.TTT` compatibility) and WGS84 geodesy (`obspy.geodetics`), plane-wave array fit, `S - P` differential inversion, multi-station depth-phase fitting (`pP - P`, `sP - P`), closed-loop residual/theoretical-pick feedback, and automated **phase identification** (`IDENTIFY`).
- **Focal Mechanism & Moment Tensor (`USGS SKHASH` & `Pyrocko`)**: First-motion polarity + S/P amplitude-ratio inversion via **USGS SKHASH** (`FIT /FOCAL`), full Moment Tensor decomposition and beachball rendering via **Pyrocko** (`shm_app/seismology/skhash_solver.py`, `shm_app/seismology/focal_mechanism.py`).
- **Magnitudes**: Per-station WGS84 great-circle distance calculation with automated peak-to-peak amplitude/period measurement for `ML`, `mb`, `MS` (including dedicated surface-wave `SURFMAG`), and `mB`.
- **Dockable Fit Diagnostic Window**: Interactive KPI cards (`RMSE`, reduced chi-squared, outlier count, condition number), Geiger/NonLinLoc residual & 95% error-ellipse plots, array slowness residuals, Brune/Boatwright source-parameter fits, 3C hodograms, SKHASH/Pyrocko focal mechanism & moment tensor beachballs, interactive station re-weighting/re-fit loop, and CSV/PNG export.

---

## Quick Start

### One-Command Fresh-System Setup
Clone the repository and run the setup script (creates `.venv` using `uv` or `python3 -m venv`, installs all Python dependencies including `PyQt6`, `scipy`, `obspy`, `pyrocko`, and `SKHASH`, and compiles **NonLinLoc** `Vel2Grid`, `Grid2Time`, and `NLLoc` into `.venv/bin`):
```bash
git clone <repo-url> && cd shm-modern
bash scripts/setup.sh
```
> **Prerequisites:** Python 3.10+ (3.12 recommended). Compiling NonLinLoc requires `git`, `gcc`, and `make` (`sudo apt install git build-essential` on Debian/Ubuntu); pass `--no-nonlinloc` to skip the C build and use the built-in ObsPy TauP/Geiger solver instead. On minimal Linux desktops, ensure Qt XCB/Wayland libraries (`libxcb-cursor0`, `libegl1`, etc.) are installed.

### Manual Installation
```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/pip install --no-deps -e .
bash scripts/install_nonlinloc.sh   # optional: builds NonLinLoc into .venv/bin
```
*(The `./shm` and `./shc` launcher scripts automatically re-exec into `.venv/bin/python` whenever system Python lacks the required packages.)*

### Bundled Reference & Example Data (`sh/`)
All required SeismicHandler reference files and sample datasets—`sh/inputs/` (`STATINF.DAT`, `STATLOC.DAT`, `sensitivities.txt`, `filter_lookup.txt`, `calib_grf.dat`, `german_quarries.dat`, `FERNAME.DAT`, `.TTT` tables), `sh/source/earthloc.c` (Flinn-Engdahl region lookup), `sh/globals/` (`.STX` station groups), `sh/filter/` (`.FLF`/`.FLR`/`.FLT` filter bank), and `sh/data-examples/` (`gse/`, `mseed/`, `quakeml/`)—are **bundled directly inside `sh/`**.

`shm_app` resolves `SHM_DEFAULT_ROOT` in this order:
1. `SHM_ROOT` environment variable (or `--shm-root` CLI option)
2. Bundled `./sh` inside the repository (default)
3. Legacy fallbacks (`../SHM/sh`, `../sh`, `/usr/local/sh`)

To override with an external directory:
```bash
export SHM_ROOT=/path/to/custom/sh
```

### Launch the Desktop GUI (`shm`)
```bash
# Empty workspace
./shm

# Auto-load bundled GRF array example waveforms (sh/data-examples/gse/GRF_031102_0225.GSE)
./shm --example

# Open with specific Mini-SEED, GSE, Q-file, StationXML, or .evt/.qml files
./shm /path/to/waveforms.GSE

# Specify a custom SHM reference directory
./shm --shm-root /path/to/custom/sh --example
```

**Session Environment Variables:**
- `SHM_SESSION_PATH`: Override the default `.shm_session.json` autosave/recovery file location.
- `SHM_NO_SESSION_PROMPT=1`: Suppress the startup recovery dialog when an unclean `.shm_session.json` is present.

### Launch the Command-Line Interpreter (`shc`)
```bash
# Interactive REPL
./shc

# One-liner pipeline (exits automatically after the pipeline completes; QUIT is optional)
./shc -c "READGSE sh/data-examples/gse/GRF_031102_0225.GSE; PICK ALL; LOCATE P; MAG P"

# Execute an .SHC script with optional positional arguments (#1, #2, ...)
./shc script.SHC arg1 arg2
```
> **Note on `shc` exit codes:** Passing a nonexistent script path to `shc <script.SHC>` prints an error to `stderr` and exits with code `1`. In `-c` one-liners and `.SHC` scripts, individual command failures print `SH Error ...` diagnostics to `stderr` without aborting subsequent commands, and `shc` exits with code `1` if any `SH Error` occurred (or `0` when all commands succeed).

### Run the Automated Test Suite
```bash
QT_QPA_PLATFORM=offscreen ./.venv/bin/pytest -q tests
```

---

## Project Layout

```text
shm-modern/
├── pyproject.toml             # PEP 621 / PEP 639 package metadata (shm_app)
├── requirements.txt           # Core runtime dependencies (PyQt6, numpy, scipy, obspy, matplotlib, pyrocko, SKHASH)
├── LICENSE                    # GNU General Public License v3.0
├── NOTICE                     # Third-party attributions & original SH/SHM notices
├── README.md
├── shm                        # Desktop GUI launcher (PyQt6, auto-reexecs .venv)
├── shc                        # Command interpreter CLI / REPL launcher (auto-reexecs .venv)
├── scripts/
│   ├── setup.sh               # One-command fresh-system setup (.venv, deps, NonLinLoc)
│   └── install_nonlinloc.sh   # Build NonLinLoc (Vel2Grid, Grid2Time, NLLoc) into .venv/bin
├── docs/
│   └── screenshots/           # Showcase UI screenshots for README.md
├── sh/                        # Bundled SHM reference tables, filters & sample waveforms
│   ├── inputs/                # STATINF.DAT, STATLOC.DAT, sensitivities, calibration, .TTT tables, F-E data
│   ├── source/earthloc.c      # Flinn-Engdahl 1995 region table source
│   ├── globals/               # Station group definitions (.STX)
│   ├── filter/                # Legacy filter bank (.FLF, .FLR, .FLT, classic/, iaspei/)
│   └── data-examples/         # Sample GSE, Mini-SEED, and QuakeML datasets
├── shm_app/
│   ├── __init__.py            # SHM_ROOT resolution & MPLCONFIGDIR setup
│   ├── __version__.py         # Package version & license metadata
│   ├── assets/                # Bundled data assets (world_countries.json.gz)
│   ├── core/                  # Models, SHM config, station/F-E lookup, time utils, session & fit models
│   ├── io/                    # Mini-SEED/SFD, GSE1/GSE2, Q-file, ASCII, .evt, QuakeML, StationXML, GeoJSON, SeedLink, ObsPy bridge
│   ├── processing/            # SciPy/ObsPy filters, trace ops, 3C polarization, FFT/PSD/MEM spectra
│   ├── seismology/            # TauP travel times, NonLinLoc, SKHASH/Pyrocko focal mechanisms, FK, vespagram, location, diagnostics
│   ├── interpreter/           # SHC command parser & execution engine
│   ├── plugins/               # BGR/FDSN fetcher and Live Event Monitor planner, service & UI
│   └── gui/                   # Main window, canvases, panels, dialogs, World Map, reporting & SVG icons/
│       └── icons/             # Bundled UI SVG icons
└── tests/                     # Headless unit, GUI, usability, and adversarial test suites
```

---

## License & Attribution

This program is free software: you can redistribute it and/or modify it under the terms of the **GNU General Public License (Version 3 or later)** as published by the Free Software Foundation. See [`LICENSE`](LICENSE) for the full text.

This software is provided "as is", without warranty of any kind, as specified in Sections 15 and 16 of the GPL-3.0.

### Original Work & Attribution
Based on the concepts, algorithms, and file formats of **SeismicHandler (`SH` / `SHM`)**:
- **Original Author:** Dr. Klaus Stammler
- **Original Organization:** Federal Institute for Geosciences and Natural Resources (BGR), Hannover, Germany
- **Original License:** GNU General Public License (`GPL-2.0-or-later`)
- See [`NOTICE`](NOTICE) for third-party dependencies and acknowledgments.

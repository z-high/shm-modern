"""Probabilistic non-linear earthquake hypocenter location backed by NonLinLoc
(``Vel2Grid``, ``Grid2Time``, ``NLLoc``) and ObsPy (``obspy.io.nlloc``, ``obspy.taup``).
"""

from __future__ import annotations

import hashlib
import locale
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from obspy import Catalog, UTCDateTime
from obspy.core.event import Event, Origin, Pick, WaveformStreamID
from obspy.io.nlloc.core import read_nlloc_hyp, write_nlloc_obs
from obspy.taup import TauPyModel

from shm_app.core.config_station import SHMConfig, get_config
from shm_app.core.fit_models import (
    ConfidenceEllipse,
    FitDiagnosticResult,
    FitType,
    ParameterUncertainty,
    ResidualEntry,
)
from shm_app.core.models import AnalysisParamSet, PhasePick, Trace
from shm_app.core.time_utils import format_sh_time, parse_sh_time
from shm_app.seismology.diagnostics import (
    compute_confidence_ellipse_2d,
    compute_mad,
    compute_normality_stats,
    compute_reduced_chi2,
    compute_rmse,
    compute_robust_sigma,
    compute_wrmse,
)
from shm_app.seismology.geodesy import sphere_diff
from shm_app.seismology.location import is_traveltime_phase
from shm_app.seismology.traveltime import TravelTimeManager, get_ttt_manager

logger = logging.getLogger(__name__)

DEG_TO_KM = 111.1949266
_NLLOC_CACHE_ROOT = os.path.join(tempfile.gettempdir(), "shm_nlloc_cache")

# Standard 1D layered velocity models in NonLinLoc LAYER syntax:
# LAYER depth_km Vp_top Vp_grad Vs_top Vs_grad rho_top rho_grad
NLLOC_VELOCITY_MODELS: Dict[str, List[str]] = {
    "IASP91": [
        "LAYER   0.0  5.800 0.000  3.360 0.000  2.72 0.0",
        "LAYER  20.0  6.500 0.000  3.750 0.000  2.92 0.0",
        "LAYER  35.0  8.040 0.000  4.470 0.000  3.32 0.0",
        "LAYER  71.0  8.045 0.000  4.480 0.000  3.34 0.0",
        "LAYER 120.0  8.050 0.000  4.500 0.000  3.37 0.0",
        "LAYER 210.0  8.300 0.000  4.520 0.000  3.43 0.0",
        "LAYER 410.0  9.360 0.000  5.070 0.000  3.72 0.0",
        "LAYER 660.0 10.790 0.000  5.960 0.000  4.38 0.0",
    ],
    "AK135": [
        "LAYER   0.0  5.800 0.000  3.460 0.000  2.72 0.0",
        "LAYER  20.0  6.500 0.000  3.850 0.000  2.92 0.0",
        "LAYER  35.0  8.040 0.000  4.480 0.000  3.32 0.0",
        "LAYER  77.5  8.045 0.000  4.490 0.000  3.34 0.0",
        "LAYER 120.0  8.050 0.000  4.500 0.000  3.37 0.0",
        "LAYER 210.0  8.300 0.000  4.520 0.000  3.43 0.0",
        "LAYER 410.0  9.370 0.000  5.080 0.000  3.72 0.0",
        "LAYER 660.0 10.790 0.000  5.960 0.000  4.38 0.0",
    ],
    "LOCAL_CRUST": [
        "LAYER   0.0  5.800 0.000  3.360 0.000  2.72 0.0",
        "LAYER  20.0  6.500 0.000  3.750 0.000  2.92 0.0",
        "LAYER  30.0  8.050 0.000  4.500 0.000  3.32 0.0",
    ],
}


def find_nlloc_binaries() -> Dict[str, Optional[str]]:
    """Locate ``NLLoc``, ``Vel2Grid``, and ``Grid2Time`` executables."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    search_dirs: List[str] = []
    env_bin = os.environ.get("SHM_NLLOC_BIN", "").strip()
    if env_bin:
        search_dirs.append(env_bin)
    search_dirs.extend([
        os.path.dirname(sys.executable),
        os.path.join(repo_root, ".venv", "bin"),
        os.path.join(repo_root, "bin"),
        "/usr/local/bin",
        "/usr/bin",
    ])
    found: Dict[str, Optional[str]] = {}
    for tool in ("NLLoc", "Vel2Grid", "Grid2Time"):
        path: Optional[str] = None
        for d in search_dirs:
            cand = os.path.join(d, tool)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                path = cand
                break
        if path is None:
            path = shutil.which(tool)
        found[tool] = path
    return found


def is_nonlinloc_available() -> bool:
    """Return True if ``NLLoc``, ``Vel2Grid``, and ``Grid2Time`` are installed and executable."""
    bins = find_nlloc_binaries()
    return all(bins.get(k) is not None for k in ("NLLoc", "Vel2Grid", "Grid2Time"))


def _resolve_velocity_layers(velocity_model: str) -> Tuple[str, List[str]]:
    key = (velocity_model or "IASP91").strip()
    up = key.upper()
    if up in NLLOC_VELOCITY_MODELS:
        return up, list(NLLOC_VELOCITY_MODELS[up])
    if os.path.isfile(key):
        layers: List[str] = []
        with open(key, "r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                s = ln.strip()
                if not s or s.startswith("#") or s.startswith("!"):
                    continue
                if s.upper().startswith("LAYER "):
                    layers.append(s)
                else:
                    parts = s.split()
                    if len(parts) >= 3:
                        try:
                            z, vp, vs = float(parts[0]), float(parts[1]), float(parts[2])
                            layers.append(f"LAYER {z:6.2f} {vp:6.3f} 0.000 {vs:6.3f} 0.000 2.80 0.0")
                        except ValueError:
                            pass
        if layers:
            return os.path.basename(key), layers
    return "IASP91", list(NLLOC_VELOCITY_MODELS["IASP91"])


def _pick_sigma_sec(p: PhasePick, weight_override: Optional[float] = None) -> float:
    if weight_override is not None:
        if weight_override <= 0.0:
            return 9999.0
        return max(0.03, 0.25 / max(0.05, float(weight_override)))
    if p.weight <= 0:
        return 9999.0
    if p.weight >= 9:
        return 0.10
    sigma_t = p.sigma_t()
    return max(0.05, min(5.0, float(sigma_t)))


def _canonical_nll_phase(phase_name: str) -> str:
    ph = (phase_name or "P").strip()
    up = ph.upper()
    if up in ("PG", "PN", "PB", "P", "PKP", "PKPDF", "PKPAB", "PKPBC", "PDIFF", "PCP", "PP", "PPP", "PKIKP"):
        return ph
    if up in ("SG", "SN", "SB", "S", "SKS", "SKSDF", "SKSAC", "SDIFF", "SCS", "SS", "SSS", "LG", "RG"):
        return ph
    return "S" if up.startswith("S") else "P"


def _is_teleseismic_phase(phase_name: str) -> bool:
    up = (phase_name or "").strip().upper()
    return up in ("PKP", "PKPDF", "PKPAB", "PKPBC", "PKIKP", "SKS", "SKSDF", "SKSAC", "PDIFF", "SDIFF", "PCP", "SCS", "PP", "SS", "PPP", "SSS")


def _build_local_time_grids(
    bins: Dict[str, str],
    layers: List[str],
    model_tag: str,
    lat0: float,
    lon0: float,
    stations: Dict[str, Tuple[float, float, float]],
    max_dist_km: float,
    max_depth_km: float,
    phases: Sequence[str],
) -> str:
    """Build or reuse cached 2D cylindrical Vel2Grid + Grid2Time travel-time grids."""
    d_km = 2.0 if max_dist_km > 250.0 else 1.0
    n_y = max(80, int(math.ceil((max_dist_km + 150.0) / d_km)) + 1)
    n_z = max(35, int(math.ceil((max_depth_km + 30.0) / d_km)) + 1)

    sig_str = f"{model_tag}|{'|'.join(layers)}|{lat0:.3f}|{lon0:.3f}|{n_y}|{n_z}|{d_km:.2f}"
    cache_key = hashlib.sha1(sig_str.encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(_NLLOC_CACHE_ROOT, f"local_{cache_key}")
    mod_dir = os.path.join(cache_dir, "model")
    time_dir = os.path.join(cache_dir, "time")
    os.makedirs(mod_dir, exist_ok=True)
    os.makedirs(time_dir, exist_ok=True)

    mod_root = os.path.join(mod_dir, "vel")
    time_root = os.path.join(time_dir, "tt")
    trans_line = f"TRANS SIMPLE {lat0:.6f} {lon0:.6f} 0.0"

    # 1. Vel2Grid (once per model/grid geometry)
    need_vel = any(
        not os.path.isfile(f"{mod_root}.{ph}.mod.hdr") or not os.path.isfile(f"{mod_root}.{ph}.mod.buf")
        for ph in phases
    )
    if need_vel:
        vel_ctrl = os.path.join(cache_dir, "vel2grid.in")
        with open(vel_ctrl, "w", encoding="utf-8") as fh:
            fh.write("CONTROL 0 54321\n")
            fh.write(trans_line + "\n")
            fh.write(f"VGOUT {mod_root}\n")
            for ph in phases:
                fh.write(f"VGTYPE {ph}\n")
            fh.write(f"VGGRID 2 {n_y} {n_z} 0.0 0.0 -2.0 {d_km:.4f} {d_km:.4f} {d_km:.4f} SLOW_LEN\n")
            for ly in layers:
                fh.write(ly + "\n")
        res = subprocess.run([bins["Vel2Grid"], vel_ctrl], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Vel2Grid failed (rc={res.returncode}): {res.stderr or res.stdout}")

    # 2. Grid2Time (per missing station/phase)
    for ph in phases:
        missing_sta = [
            (sta, coords)
            for sta, coords in sorted(stations.items())
            if not (
                os.path.isfile(f"{time_root}.{ph}.{sta}.time.hdr")
                and os.path.isfile(f"{time_root}.{ph}.{sta}.time.buf")
            )
        ]
        if not missing_sta:
            continue
        g2t_ctrl = os.path.join(cache_dir, f"grid2time_{ph}.in")
        with open(g2t_ctrl, "w", encoding="utf-8") as fh:
            fh.write("CONTROL 0 54321\n")
            fh.write(trans_line + "\n")
            fh.write(f"GTFILES {mod_root} {time_root} {ph}\n")
            fh.write("GTMODE GRID2D ANGLES_NO\n")
            for sta, (slat, slon, selev_km) in missing_sta:
                fh.write(f"GTSRCE {sta} LATLON {slat:.6f} {slon:.6f} 0.0 {selev_km:.4f}\n")
            fh.write("GT_PLFD 1.0e-3 0\n")
        res = subprocess.run([bins["Grid2Time"], g2t_ctrl], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Grid2Time ({ph}) failed (rc={res.returncode}): {res.stderr or res.stdout}")

    return time_root


def _build_global_time_grids(model_name: str, phases: Sequence[str] = ("P", "S")) -> str:
    """Build or reuse cached spherical ``TIME2D`` grids from ObsPy ``TauPyModel``."""
    taup_name = "ak135" if "AK135" in model_name.upper() else "iasp91"
    cache_dir = os.path.join(_NLLOC_CACHE_ROOT, f"global_{taup_name}")
    time_dir = os.path.join(cache_dir, "time")
    os.makedirs(time_dir, exist_ok=True)
    time_root = os.path.join(time_dir, "tt")

    d_step = 2.0  # deg
    z_step = 25.0  # km
    dists = np.arange(0.0, 180.0 + 0.5 * d_step, d_step)
    depths = np.arange(0.0, 700.0 + 0.5 * z_step, z_step)

    need = [
        ph
        for ph in phases
        if not (
            os.path.isfile(f"{time_root}.{ph}.DEFAULT.time.hdr")
            and os.path.isfile(f"{time_root}.{ph}.DEFAULT.time.buf")
        )
    ]
    if need:
        tm = TauPyModel(model=taup_name)
        for ph in need:
            ph_list = ["p", "P", "Pdiff"] if ph == "P" else ["s", "S", "Sdiff"]
            grid = np.zeros((dists.size, depths.size), dtype=np.float32)
            for j, dd in enumerate(dists):
                for k, zz in enumerate(depths):
                    arrs = tm.get_travel_times(float(zz), float(dd), phase_list=ph_list)
                    if arrs:
                        grid[j, k] = float(min(a.time for a in arrs))
                    elif j > 0:
                        grid[j, k] = grid[j - 1, k]
            hdr_path = f"{time_root}.{ph}.DEFAULT.time.hdr"
            buf_path = f"{time_root}.{ph}.DEFAULT.time.buf"
            with open(hdr_path, "w", encoding="utf-8") as fh:
                fh.write(
                    f"1 {dists.size} {depths.size}  0.000000 0.000000 0.000000  "
                    f"1.000000 {d_step:.6f} {z_step:.6f} TIME2D FLOAT\n"
                )
                fh.write("DEFAULT 0.000000 0.000000 0.000000\n")
                fh.write("TRANSFORM  GLOBAL\n\n")
            grid.astype("<f4").tofile(buf_path)

    return time_root


def _parse_hyp_extras(hyp_path: str) -> Dict[str, Any]:
    """Extract NLLoc STATISTICS covariance/ellipsoid, PHASE residuals, and SCATTER samples from .hyp."""
    extras: Dict[str, Any] = {
        "cov": None,
        "ellipsoid": None,
        "phase_resids": {},
        "scatter_lon": [],
        "scatter_lat": [],
        "scatter_depth": [],
    }
    if not os.path.isfile(hyp_path):
        return extras

    in_phase = False
    in_scatter = False
    with open(hyp_path, "r", encoding="utf-8", errors="ignore") as fh:
        for raw_ln in fh:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("STATISTICS"):
                m_cov = re.search(
                    r"CovXX\s+([-\d.eE+]+)\s+CovXY\s+([-\d.eE+]+)\s+CovXZ\s+([-\d.eE+]+)\s+"
                    r"CovYY\s+([-\d.eE+]+)\s+CovYZ\s+([-\d.eE+]+)\s+CovZZ\s+([-\d.eE+]+)",
                    ln,
                )
                if m_cov:
                    cxx, cxy, cxz, cyy, cyz, czz = [float(v) for v in m_cov.groups()]
                    extras["cov"] = (cxx, cxy, cxz, cyy, cyz, czz)
                m_ell = re.search(
                    r"Ellipsoid\s+Az1\s+([-\d.eE+]+)\s+Dip1\s+([-\d.eE+]+)\s+Len1\s+([-\d.eE+]+)\s+"
                    r"Az2\s+([-\d.eE+]+)\s+Dip2\s+([-\d.eE+]+)\s+Len2\s+([-\d.eE+]+)\s+Len3\s+([-\d.eE+]+)",
                    ln,
                )
                if m_ell:
                    extras["ellipsoid"] = [float(v) for v in m_ell.groups()]
                continue
            if ln.startswith("PHASE "):
                in_phase = True
                in_scatter = False
                continue
            if ln.startswith("END_PHASE"):
                in_phase = False
                continue
            if ln.startswith("SCATTER "):
                in_scatter = True
                in_phase = False
                continue
            if ln.startswith("END_SCATTER"):
                in_scatter = False
                continue

            if in_phase:
                # Format: STA INS CMP ON PH ... Res <res> ...
                toks = ln.split()
                if len(toks) >= 17:
                    sta_u = toks[0].upper()
                    ph_tok = toks[4]
                    try:
                        # In NLLOC_OBS/HYP phase line, TTpred is idx 15, Res is idx 16
                        res_val = float(toks[16])
                        extras["phase_resids"][(sta_u, ph_tok)] = res_val
                    except (ValueError, IndexError):
                        pass
            elif in_scatter:
                toks = ln.split()
                if len(toks) >= 3:
                    try:
                        # X(lon/km), Y(lat/km), Z(depth_km), P
                        extras["scatter_lon"].append(float(toks[0]))
                        extras["scatter_lat"].append(float(toks[1]))
                        extras["scatter_depth"].append(float(toks[2]))
                    except ValueError:
                        pass
    return extras


def locate_network_nonlinloc(
    picks: List[PhasePick],
    depth_km: float = 33.0,
    free_depth: bool = False,
    initial_lat: Optional[float] = None,
    initial_lon: Optional[float] = None,
    config: Optional[SHMConfig] = None,
    ttt: Optional[TravelTimeManager] = None,
    return_residuals: bool = False,
    excluded_stations: Optional[Sequence[str]] = None,
    weight_overrides: Optional[Dict[str, float]] = None,
    return_diagnostics: bool = False,
    traces: Optional[Sequence[Trace]] = None,
    robust: bool = True,
    velocity_model: str = "IASP91",
    mode: str = "AUTO",
    method: Optional[str] = None,
    search_type: str = "OCT",
) -> Union[
    AnalysisParamSet,
    Tuple[AnalysisParamSet, Dict[str, float]],
    Tuple[AnalysisParamSet, Dict[str, float], FitDiagnosticResult],
]:
    """Locate an earthquake probabilistically using NonLinLoc (``Vel2Grid``/``Grid2Time``/``NLLoc``)
    with Oct-tree importance sampling and Equal Differential Time (EDT) likelihood.
    """
    cfg = config or get_config()
    tm = ttt or get_ttt_manager(cfg.inputs_dir)
    bins = find_nlloc_binaries()
    if not all(bins.get(k) for k in ("NLLoc", "Vel2Grid", "Grid2Time")):
        raise RuntimeError(
            "NonLinLoc binaries (NLLoc, Vel2Grid, Grid2Time) not found. "
            "Run scripts/install_nonlinloc.sh or set SHM_NLLOC_BIN."
        )

    valid_picks = [p for p in picks if p.onset and p.station and is_traveltime_phase(p.name)]
    if not valid_picks:
        raise ValueError("No valid phase picks provided for NonLinLoc location")

    trace_coords: Dict[str, Tuple[float, float, float]] = {}
    if traces:
        for tr in traces:
            st_u = (tr.station or "").strip().upper()
            if not st_u or st_u in trace_coords:
                continue
            lat_v = tr.extra_headers.get("station_lat", tr.lat)
            lon_v = tr.extra_headers.get("station_lon", tr.lon)
            elev_v = tr.extra_headers.get("station_elev", 0.0)
            try:
                lat_f, lon_f, elev_f = float(lat_v), float(lon_v), float(elev_v)
                if math.isfinite(lat_f) and math.isfinite(lon_f) and (lat_f != 0.0 or lon_f != 0.0):
                    trace_coords[st_u] = (lat_f, lon_f, elev_f / 1000.0 if abs(elev_f) > 20.0 else elev_f)
            except (TypeError, ValueError):
                pass

    def _resolve_station(st_code: str, pk_obj: Optional[PhasePick] = None) -> Optional[Tuple[float, float, float]]:
        st_u = (st_code or "").strip().upper()
        st = cfg.get_station(st_code)
        if st.lat != 0.0 or st.lon != 0.0:
            elev_km = float(st.elevation) / 1000.0 if abs(float(st.elevation)) > 20.0 else float(st.elevation)
            return float(st.lat), float(st.lon), elev_km
        if st_u in trace_coords:
            return trace_coords[st_u]
        if pk_obj is not None and pk_obj.station:
            st2 = cfg.get_station(pk_obj.station)
            if st2.lat != 0.0 or st2.lon != 0.0:
                elev_km = float(st2.elevation) / 1000.0 if abs(float(st2.elevation)) > 20.0 else float(st2.elevation)
                return float(st2.lat), float(st2.lon), elev_km
        return None

    excl_upper = {s.strip().upper().split(".")[0] for s in (excluded_stations or []) if s and s.strip()}
    weight_map = {k.strip().upper(): float(v) for k, v in (weight_overrides or {}).items()}

    def _override_weight(p: PhasePick) -> Optional[float]:
        st = p.station.strip().upper()
        key_full = f"{st}.{p.comp or 'Z'}.{p.name}"
        key_sp = f"{st}:{p.name}"
        for k in (key_full, key_sp, st):
            if k in weight_map:
                return weight_map[k]
        return None

    active_picks: List[PhasePick] = []
    stations_map: Dict[str, Tuple[float, float, float]] = {}
    for p in valid_picks:
        coords = _resolve_station(p.station, p)
        if coords is None:
            continue
        st_u = p.station.strip().upper()
        stations_map[st_u] = coords
        ov = _override_weight(p)
        if st_u in excl_upper or (ov is not None and ov <= 0.0) or (ov is None and float(p.weight) <= 0.0):
            continue
        active_picks.append(p)

    def _error_return(msg: str) -> Union[AnalysisParamSet, Tuple[AnalysisParamSet, Dict[str, float]], Tuple[AnalysisParamSet, Dict[str, float], FitDiagnosticResult]]:
        diag_err = FitDiagnosticResult(
            fit_type=FitType.HYPOCENTER_GEIGER,
            title=f"NonLinLoc Inversion — {msg}",
            converged=False,
            iterations=0,
            dof=0,
            rmse=0.0,
            wrmse=0.0,
            context_data={"solver": "NONLINLOC", "error": msg, "velocity_model": velocity_model},
        )
        param_err = AnalysisParamSet(lat=0.0, lon=0.0, depth=depth_km, source="NONLINLOC", comment=f"Error: {msg}")
        if return_diagnostics:
            return param_err, {}, diag_err
        if return_residuals:
            return param_err, {}
        return param_err

    if len(active_picks) < 3 or len(stations_map) < 2:
        return _error_return("Need at least 3 active phase picks across >= 2 resolved stations for NonLinLoc.")

    lats = [c[0] for c in stations_map.values()]
    lons = [c[1] for c in stations_map.values()]
    lat0 = float(initial_lat) if initial_lat is not None else float(np.mean(lats))
    lon0 = float(initial_lon) if initial_lon is not None else float(np.mean(lons))

    max_ap_deg = 0.0
    for c1 in stations_map.values():
        d_km_deg, _, _ = sphere_diff(lat0, lon0, c1[0], c1[1])
        max_ap_deg = max(max_ap_deg, d_km_deg)

    # Determine LOCAL (TRANS SIMPLE + Vel2Grid/Grid2Time) vs GLOBAL (TRANS GLOBAL + TauP TIME2D)
    mode_up = (mode or "AUTO").strip().upper()
    has_tele_phase = any(_is_teleseismic_phase(p.name) for p in active_picks)
    has_crustal_phase = any(p.name.strip().upper() in ("PG", "SG") for p in active_picks)
    has_s_phase = any(p.name.strip().upper().startswith("S") for p in active_picks)
    is_tele_wavefront = False
    if not has_crustal_phase and not has_s_phase and max_ap_deg < 8.0:
        p_only = sorted(float(p.onset_epoch) for p in active_picks if p.name.strip().upper() == "P")
        if len(p_only) >= 3:
            # Trimmed time span ignores single timing outliers
            t_span = max(0.2, float(np.percentile(p_only, 85) - np.percentile(p_only, 15)))
            sta_pts = list(stations_map.values())
            max_pair_km = max(
                sphere_diff(a[0], a[1], b[0], b[1])[0] * DEG_TO_KM
                for i, a in enumerate(sta_pts)
                for b in sta_pts[i + 1 :]
            )
            if max_pair_km > 30.0 and (max_pair_km / t_span) > 10.5:
                is_tele_wavefront = True
    if mode_up in ("LOCAL", "GLOBAL"):
        use_global = mode_up == "GLOBAL"
    else:
        use_global = max_ap_deg >= 8.0 or has_tele_phase or is_tele_wavefront

    model_tag, layers = _resolve_velocity_layers(velocity_model)
    nll_method = method or ("EDT_OT_WT_ML" if robust else "GAU_ANALYTIC")

    # Build ObsPy Catalog of Picks for write_nlloc_obs
    obs_picks: List[Pick] = []
    for p in active_picks:
        ov = _override_weight(p)
        sig = _pick_sigma_sec(p, ov)
        ph_nll = _canonical_nll_phase(p.name)
        pol = "positive" if p.sign > 0 else ("negative" if p.sign < 0 else "undecidable")
        onset_t = "impulsive" if p.spec == "i" else "emergent"
        pk = Pick(
            time=UTCDateTime(float(p.onset_epoch)),
            waveform_id=WaveformStreamID(
                network_code="XX",
                station_code=p.station.strip().upper()[:6],
                location_code="",
                channel_code=f"BH{(p.comp or 'Z').strip().upper()[:1]}",
            ),
            phase_hint=ph_nll,
            onset=onset_t,
            polarity=pol,
        )
        pk.time_errors.uncertainty = sig
        obs_picks.append(pk)

    cat_in = Catalog(events=[Event(picks=obs_picks)])

    with tempfile.TemporaryDirectory(prefix="shm_nlloc_") as workdir:
        obs_file = os.path.join(workdir, "obs.nll")
        out_root = os.path.join(workdir, "loc", "event")
        os.makedirs(os.path.dirname(out_root), exist_ok=True)
        write_nlloc_obs(cat_in, obs_file)

        z_fixed = max(0.0, float(depth_km))
        if use_global:
            time_root = _build_global_time_grids(model_tag, phases=("P", "S"))
            trans_line = "TRANS GLOBAL"
            if free_depth:
                locgrid_line = "LOCGRID 361 181 141 -180.0 -90.0 0.0 1.0 1.0 5.0 PROB_DENSITY SAVE"
                locsearch_line = "LOCSEARCH OCT 72 36 14 0.05 50000 5000 4 0"
            else:
                locgrid_line = f"LOCGRID 361 181 2 -180.0 -90.0 {z_fixed:.3f} 1.0 1.0 0.5 PROB_DENSITY SAVE"
                locsearch_line = "LOCSEARCH OCT 72 36 1 0.05 50000 5000 4 0"
        else:
            half_span_km = max(120.0, max_ap_deg * DEG_TO_KM + 80.0)
            max_dist_km = math.hypot(half_span_km, half_span_km) + max_ap_deg * DEG_TO_KM + 50.0
            max_z_km = max(60.0, z_fixed + 25.0)
            time_root = _build_local_time_grids(
                bins, layers, model_tag, lat0, lon0, stations_map, max_dist_km, max_z_km, phases=("P", "S")
            )
            trans_line = f"TRANS SIMPLE {lat0:.6f} {lon0:.6f} 0.0"
            dx_km = max(2.0, (2.0 * half_span_km) / 100.0)
            nx = int(math.ceil((2.0 * half_span_km) / dx_km)) + 1
            if free_depth:
                nz = int(math.ceil(max_z_km / 2.0)) + 1
                locgrid_line = (
                    f"LOCGRID {nx} {nx} {nz} {-half_span_km:.2f} {-half_span_km:.2f} 0.0 "
                    f"{dx_km:.3f} {dx_km:.3f} 2.0 PROB_DENSITY SAVE"
                )
                locsearch_line = "LOCSEARCH OCT 24 24 12 0.05 40000 4000 4 0"
            else:
                locgrid_line = (
                    f"LOCGRID {nx} {nx} 2 {-half_span_km:.2f} {-half_span_km:.2f} {z_fixed:.3f} "
                    f"{dx_km:.3f} {dx_km:.3f} 0.25 PROB_DENSITY SAVE"
                )
                locsearch_line = "LOCSEARCH OCT 24 24 1 0.05 30000 4000 4 0"

        if search_type.upper() == "GRID":
            locsearch_line = "LOCSEARCH GRID 100"

        ctrl_file = os.path.join(workdir, "nlloc.in")
        with open(ctrl_file, "w", encoding="utf-8") as fh:
            fh.write("CONTROL 0 54321\n")
            fh.write(trans_line + "\n")
            fh.write("LOCSIG SHM-Modern\n")
            fh.write(f"LOCCOM NonLinLoc {model_tag}\n")
            fh.write(f"LOCFILES {obs_file} NLLOC_OBS {time_root} {out_root}\n")
            fh.write("LOCHYPOUT SAVE_NLLOC_ALL\n")
            fh.write(locsearch_line + "\n")
            fh.write(locgrid_line + "\n")
            fh.write(f"LOCMETH {nll_method} 1.0e6 3 -1 -1.0 -1.7 6 -1.0 1\n")
            fh.write("LOCGAU 0.15 0.0\n")
            fh.write("LOCGAU2 0.02 0.05 2.0\n")
            fh.write("LOCPHASEID P Pg Pn Pb p pP sP PP PKP PKPdf PKPab PKPbc PKIKP\n")
            fh.write("LOCPHASEID S Sg Sn Sb s sS SS SKS SKSdf SKSac\n")
            fh.write("LOCQUAL2ERR 0.05 0.1 0.2 0.5 1.0 2.0 5.0 10.0 9999.0\n")
            if use_global:
                for sta, (slat, slon, selev_km) in sorted(stations_map.items()):
                    fh.write(f"LOCSRCE {sta} LATLON {slat:.6f} {slon:.6f} 0.0 {selev_km:.4f}\n")

        c_env = {**os.environ, "LC_ALL": "C"}
        proc = subprocess.run([bins["NLLoc"], ctrl_file], capture_output=True, text=True, check=False, env=c_env)
        hyp_candidates = [
            f for f in os.listdir(os.path.dirname(out_root))
            if f.endswith(".hyp") and "sum" not in f.lower() and "last" not in f.lower()
        ]
        if proc.returncode != 0 or not hyp_candidates:
            last_hyp = os.path.join(os.path.dirname(out_root), "last.hyp")
            if os.path.isfile(last_hyp):
                hyp_path = last_hyp
            else:
                return _error_return(f"NLLoc did not produce a hypocenter (rc={proc.returncode})")
        else:
            hyp_path = os.path.join(os.path.dirname(out_root), sorted(hyp_candidates)[0])

        old_lc_time = locale.getlocale(locale.LC_TIME)
        try:
            locale.setlocale(locale.LC_TIME, "C")
            cat_out = read_nlloc_hyp(hyp_path)
        except Exception as exc:
            return _error_return(f"Failed to parse NonLinLoc .hyp output: {exc}")
        finally:
            try:
                locale.setlocale(locale.LC_TIME, old_lc_time)
            except Exception:
                pass

        if not cat_out.events or not cat_out.events[0].origins:
            return _error_return("NonLinLoc returned no origins")

        org = cat_out.events[0].origins[0]
        lat = float(org.latitude)
        lon = float(org.longitude)
        z = max(0.0, float(org.depth) / 1000.0) if free_depth else z_fixed
        t0 = float(org.time.timestamp)
        extras = _parse_hyp_extras(hyp_path)

    # Compute residuals across ALL valid picks (including excluded/zero-weight picks for display)
    active_ids = {id(p) for p in active_picks}
    station_residuals: Dict[str, float] = {}
    residual_entries: List[ResidualEntry] = []
    active_resids: List[float] = []
    active_weights: List[float] = []

    for p in valid_picks:
        st_u = p.station.strip().upper()
        coords = stations_map.get(st_u) or _resolve_station(p.station, p)
        if coords is None:
            continue
        dist_deg, _az, baz = sphere_diff(coords[0], coords[1], lat, lon)

        # Prefer NLLoc's own predicted residual for active picks; fall back to TauP for excluded picks
        res_nll = extras["phase_resids"].get((st_u, _canonical_nll_phase(p.name)))
        if res_nll is not None and id(p) in active_ids:
            res = float(res_nll)
            calc_t = float(p.onset_epoch) - res
        else:
            tt = tm.travel_time(p.name, max(0.05, dist_deg), z)
            if tt is None:
                continue
            calc_t = t0 + tt
            res = float(p.onset_epoch - calc_t)

        p.resid = res
        station_residuals[f"{p.station}:{p.name}"] = res
        is_act = id(p) in active_ids
        if is_act:
            active_resids.append(res)
            active_weights.append(1.0 / max(0.05, _pick_sigma_sec(p, _override_weight(p))) ** 2)

    sigma_hat = compute_robust_sigma(active_resids) if active_resids else 0.5
    outlier_thresh = max(0.3, 3.0 * sigma_hat)

    for p in valid_picks:
        st_u = p.station.strip().upper()
        coords = stations_map.get(st_u) or _resolve_station(p.station, p)
        if coords is None:
            continue
        key_res = f"{p.station}:{p.name}"
        if key_res not in station_residuals:
            continue
        dist_deg, _az, baz = sphere_diff(coords[0], coords[1], lat, lon)
        res = station_residuals[key_res]
        calc_t = float(p.onset_epoch) - res
        is_act = id(p) in active_ids
        w_val = float(p.weight) / 4.0 if is_act else 0.0
        residual_entries.append(
            ResidualEntry(
                identifier=f"{p.station}.{p.comp or 'Z'}.{p.name}",
                observed=float(p.onset_epoch),
                calculated=float(calc_t),
                residual=res,
                normalized_residual=float(res / max(0.05, sigma_hat)),
                weight=w_val,
                uncertainty=max(0.05, sigma_hat),
                distance_deg=round(dist_deg, 3),
                azimuth_deg=round(baz, 1),
                station=p.station,
                phase=p.name,
                channel=p.comp or "Z",
                is_outlier=abs(res) > outlier_thresh,
            )
        )

    n_params = 4 if free_depth else 3
    dof = max(1, len(active_resids) - n_params)
    rms = compute_rmse(active_resids) if active_resids else 0.0
    wrms = compute_wrmse(np.asarray(active_resids), np.asarray(active_weights)) if active_resids else rms
    mad_val = compute_mad(active_resids) if active_resids else 0.0
    chi2_red = compute_reduced_chi2(active_resids, dof=dof) if active_resids else 0.0

    # Extract uncertainties & 95% confidence ellipse from ObsPy OriginUncertainty / NLLoc covariance
    cos_lat = max(1e-3, math.cos(math.radians(lat)))
    d_lat = float(org.latitude_errors.uncertainty or 0.0) * DEG_TO_KM
    d_lon = float(org.longitude_errors.uncertainty or 0.0) * DEG_TO_KM * cos_lat
    d_z = (float(org.depth_errors.uncertainty or 0.0) / 1000.0) if free_depth else 0.0
    d_t0 = rms

    cov_m = np.eye(n_params, dtype=np.float64) * max(1e-4, rms * rms)
    if extras["cov"] is not None:
        cxx, cxy, _cxz, cyy, _cyz, czz = extras["cov"]
        d_lon = max(d_lon, math.sqrt(max(0.0, cxx)))
        d_lat = max(d_lat, math.sqrt(max(0.0, cyy)))
        if free_depth:
            d_z = max(d_z, math.sqrt(max(0.0, czz)))
        cov_km_2d = np.array([[cyy, cxy], [cxy, cxx]], dtype=np.float64)
        semi_major, semi_minor, strike_deg = compute_confidence_ellipse_2d(cov_km_2d, dof=dof, deg_to_km=1.0)
        cov_m[1:3, 1:3] = cov_km_2d / (DEG_TO_KM * DEG_TO_KM)
        if free_depth and cov_m.shape[0] >= 4:
            cov_m[3, 3] = max(0.0, czz)
    elif org.origin_uncertainty is not None and org.origin_uncertainty.max_horizontal_uncertainty:
        semi_major = float(org.origin_uncertainty.max_horizontal_uncertainty) / 1000.0
        semi_minor = float(org.origin_uncertainty.min_horizontal_uncertainty or org.origin_uncertainty.max_horizontal_uncertainty) / 1000.0
        strike_deg = float(org.origin_uncertainty.azimuth_max_horizontal_uncertainty or 0.0) % 180.0
    else:
        semi_major, semi_minor, strike_deg = max(0.5, d_lat * 2.45), max(0.5, d_lon * 2.45), 0.0

    conf_ellipse = ConfidenceEllipse(
        semi_major_km=round(semi_major, 3),
        semi_minor_km=round(semi_minor, 3),
        strike_deg=round(strike_deg, 1),
        center_x=round(lon, 4),
        center_y=round(lat, 4),
    )

    lat_se_deg = d_lat / DEG_TO_KM
    lon_se_deg = d_lon / (DEG_TO_KM * cos_lat)
    param_dict = {
        "origin_time": ParameterUncertainty(
            name="origin_time",
            value=t0,
            standard_error=d_t0,
            confidence_interval_95=(t0 - 1.96 * d_t0, t0 + 1.96 * d_t0),
            unit="s",
        ),
        "latitude": ParameterUncertainty(
            name="latitude",
            value=lat,
            standard_error=lat_se_deg,
            confidence_interval_95=(lat - 1.96 * lat_se_deg, lat + 1.96 * lat_se_deg),
            unit="deg",
        ),
        "longitude": ParameterUncertainty(
            name="longitude",
            value=lon,
            standard_error=lon_se_deg,
            confidence_interval_95=(lon - 1.96 * lon_se_deg, lon + 1.96 * lon_se_deg),
            unit="deg",
        ),
    }
    if free_depth:
        param_dict["depth"] = ParameterUncertainty(
            name="depth",
            value=z,
            standard_error=d_z,
            confidence_interval_95=(max(0.0, z - 1.96 * d_z), z + 1.96 * d_z),
            unit="km",
        )

    norm_stats = compute_normality_stats(active_resids) if active_resids else {"p_value": 1.0, "skewness": 0.0, "kurtosis": 0.0}
    diag_result = FitDiagnosticResult(
        fit_type=FitType.HYPOCENTER_GEIGER,
        title=f"NonLinLoc Probabilistic Inversion ({model_tag} / {nll_method})",
        converged=True,
        iterations=1,
        dof=dof,
        rmse=round(rms, 4),
        wrmse=round(wrms, 4),
        mad=round(mad_val, 4),
        chi2_reduced=round(chi2_red, 4),
        condition_number=1.0,
        parameters=param_dict,
        covariance_matrix=cov_m,
        correlation_matrix=np.eye(n_params, dtype=np.float64),
        confidence_ellipse=conf_ellipse,
        residuals=residual_entries,
        outlier_count=sum(1 for e in residual_entries if e.is_outlier),
        normality_p_value=norm_stats.get("p_value", 1.0),
        skewness=norm_stats.get("skewness", 0.0),
        kurtosis=norm_stats.get("kurtosis", 0.0),
        context_data={
            "solver": "NONLINLOC",
            "velocity_model": model_tag,
            "nlloc_mode": "GLOBAL" if use_global else "LOCAL",
            "nlloc_method": nll_method,
            "picks": picks,
            "depth_km": depth_km,
            "free_depth": free_depth,
            "t0": t0,
            "lat": lat,
            "lon": lon,
            "depth": z,
            "status": "converged",
            "scatter_lon": extras["scatter_lon"],
            "scatter_lat": extras["scatter_lat"],
            "scatter_depth": extras["scatter_depth"],
        },
    )

    ref_pick = active_picks[0]
    ref_c = stations_map[ref_pick.station.strip().upper()]
    ref_dist, ref_baz, _ = sphere_diff(ref_c[0], ref_c[1], lat, lon)
    ref_slo = tm.slowness(ref_pick.name, ref_dist, z) or 0.0
    igreg, grname, isreg, srname = cfg.fer.lookup(lat, lon)
    param = AnalysisParamSet(
        distance=ref_dist,
        azimuth=ref_baz,
        slowness=ref_slo,
        depth=z,
        d_depth=round(d_z, 2) if free_depth else 0.0,
        depth_type=3 if free_depth else 1,
        origin=format_sh_time(t0),
        lat=lat,
        d_lat=round(d_lat, 3),
        lon=lon,
        d_lon=round(d_lon, 3),
        phase=ref_pick.name,
        region_id=igreg,
        region_name=grname,
        sregion_id=isreg,
        sregion_name=srname,
        ref_lat=ref_c[0],
        ref_lon=ref_c[1],
        source="NONLINLOC",
        comment=f"NonLinLoc ({model_tag}, {nll_method}) RMS={rms:.2f} s ({len(active_picks)}/{len(valid_picks)} picks)",
        residuals=station_residuals,
        error_ellipse=(semi_major, semi_minor, strike_deg),
        condition_number=1.0,
        chi2_reduced=round(chi2_red, 4),
        rmse=round(rms, 4),
        wrmse=round(wrms, 4),
    )

    if return_diagnostics:
        return param, station_residuals, diag_result
    if return_residuals:
        return param, station_residuals
    return param

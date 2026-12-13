"""Travel-time engine backed by ObsPy TauP (IASP91 / AK135 / custom .tvel/.nd)
with legacy SH .TTT file compatibility for custom tables.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
import tempfile
from typing import Dict, List, Optional, Tuple
import warnings
import numpy as np
from obspy.taup import TauPyModel
from obspy.taup.taup_create import build_taup_model
from scipy.optimize import brentq

from shm_app import SHM_DEFAULT_ROOT
from shm_app.seismology.geodesy import sphere_add, sphere_diff

logger = logging.getLogger(__name__)

_DEFAULT_INPUTS_DIR = os.path.normpath(os.path.join(SHM_DEFAULT_ROOT, "inputs"))
_DEG_TO_KM = 111.1949266
_TAUP_MODEL_CACHE: Dict[str, TauPyModel] = {}
_TAUP_QUERY_CACHE: Dict[Tuple[str, str, float, float], Optional[Tuple[float, float, float]]] = {}

# Mapping from SHM phase names to ObsPy TauP phase lists
_TAUP_PHASE_ALIASES: Dict[str, Tuple[List[str], Optional[List[str]]]] = {
    "P": (["p", "P", "Pdiff"], None),
    "S": (["s", "S", "Sdiff"], None),
    "Pg": (["p", "Pg"], ["p", "P"]),
    "Sg": (["s", "Sg"], ["s", "S"]),
    "PKPdf": (["PKIKP"], None),
    "pPKPdf": (["pPKIKP"], None),
    "sPKPdf": (["sPKIKP"], None),
    "SKSdf": (["SKIKS"], None),
    "SKSac": (["SKS"], None),
}

_KNOWN_TAUP_PHASES = frozenset({
    "P", "S", "pP", "sP", "pS", "sS", "PP", "SS", "PPP", "SSS",
    "PcP", "ScS", "PcS", "ScP", "PKP", "PKPdf", "PKPab", "PKPbc", "PKiKP",
    "pPKPdf", "sPKPdf", "SKS", "SKSac", "SKSdf", "SKKS", "SKKP", "PKKP",
    "Pdiff", "Sdiff", "Pg", "Sg", "Pn", "Sn", "Pb", "Sb",
    "p", "s", "PKIKP", "SKIKS", "pPKIKP", "sPKIKP",
})


@dataclass
class TravelTimeTable:
    """In-memory representation of an SH .TTT phase travel-time table."""

    phase: str
    comment: str
    min_dist: float
    max_dist: float
    depths: np.ndarray  # shape (M,)
    distances: np.ndarray  # shape (N,)
    times: np.ndarray  # shape (N, M), with <= 0 or NaN indicating shadow/unobserved

    def travel_time(self, dist_deg: float, depth_km: float) -> Optional[float]:
        """2D bilinear interpolation of travel time T(dist_deg, depth_km) in seconds."""
        if self.distances.size == 0 or self.depths.size == 0:
            return None
        if dist_deg < self.min_dist - 0.5 or dist_deg > self.max_dist + 0.5:
            return None

        d_clamped = max(float(self.distances[0]), min(float(self.distances[-1]), float(dist_deg)))
        z_clamped = max(float(self.depths[0]), min(float(self.depths[-1]), float(depth_km)))

        i1 = int(np.searchsorted(self.distances, d_clamped, side="right"))
        i0 = max(0, min(self.distances.size - 1, i1 - 1))
        i1 = min(self.distances.size - 1, i1)

        j1 = int(np.searchsorted(self.depths, z_clamped, side="right"))
        j0 = max(0, min(self.depths.size - 1, j1 - 1))
        j1 = min(self.depths.size - 1, j1)

        t00 = self.times[i0, j0]
        t10 = self.times[i1, j0]
        t01 = self.times[i0, j1]
        t11 = self.times[i1, j1]

        valid = [v for v in (t00, t10, t01, t11) if v > 0.0 and not math.isnan(v)]
        if not valid:
            return None

        fallback = valid[0]
        if t00 <= 0 or math.isnan(t00):
            t00 = fallback
        if t10 <= 0 or math.isnan(t10):
            t10 = t00
        if t01 <= 0 or math.isnan(t01):
            t01 = t00
        if t11 <= 0 or math.isnan(t11):
            t11 = t10

        d0, d1 = float(self.distances[i0]), float(self.distances[i1])
        z0, z1 = float(self.depths[j0]), float(self.depths[j1])
        u = (d_clamped - d0) / (d1 - d0) if d1 > d0 else 0.0
        v = (z_clamped - z0) / (z1 - z0) if z1 > z0 else 0.0

        val = (1.0 - u) * (1.0 - v) * t00 + u * (1.0 - v) * t10 + (1.0 - u) * v * t01 + u * v * t11
        return float(val) if val > 0.0 else None

    def slowness(self, dist_deg: float, depth_km: float) -> Optional[float]:
        """Compute horizontal slowness p = dT / dDelta (sec/deg) matching pt_slowness."""
        span = float(self.max_dist) - float(self.min_dist)
        if span <= 0.0:
            return None
        step = min(0.5, 0.25 * span)
        d_lo = max(self.min_dist, dist_deg - step)
        d_hi = min(self.max_dist, dist_deg + step)
        if d_hi <= d_lo:
            return None
        t_lo = self.travel_time(d_lo, depth_km)
        t_hi = self.travel_time(d_hi, depth_km)
        if t_lo is None or t_hi is None:
            return None
        return abs(t_hi - t_lo) / (d_hi - d_lo)


def encode_ttt_filename(phase: str) -> str:
    """Convert phase name into SHM's uppercase .TTT filename convention (lowercase 'c' -> 'VC')."""
    out: List[str] = []
    for ch in phase.strip():
        if ch.islower():
            out.append("V" + ch.upper())
        else:
            out.append(ch)
    return "".join(out) + ".TTT"


def decode_ttt_filename(filename: str) -> str:
    """Decode an SHM .TTT filename back into a case-sensitive phase name."""
    base = os.path.splitext(os.path.basename(filename))[0]
    out: List[str] = []
    i = 0
    while i < len(base):
        if base[i] == "V" and i + 1 < len(base):
            out.append(base[i + 1].lower())
            i += 2
        else:
            out.append(base[i])
            i += 1
    return "".join(out)


def parse_ttt_file(filepath: str, phase_name: Optional[str] = None) -> TravelTimeTable:
    """Parse an SH .TTT travel-time table file."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Travel-time table not found: {filepath}")

    with open(filepath, "r", encoding="latin-1", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    comments = [ln[1:].strip() for ln in lines if ln.startswith("!")]
    data_lines = [ln for ln in lines if not ln.startswith("!")]
    if len(data_lines) < 3 or not data_lines[0].upper().startswith("TTT"):
        raise ValueError(f"Invalid .TTT file header in {filepath}")

    tokens: List[float] = []
    for ln in data_lines[1:]:
        for tok in ln.split():
            try:
                tokens.append(float(tok))
            except ValueError:
                pass

    if len(tokens) < 3:
        raise ValueError(f"Truncated .TTT header metadata in {filepath}")

    min_dist = tokens[0]
    max_dist = tokens[1]
    if not (math.isfinite(min_dist) and math.isfinite(max_dist) and math.isfinite(tokens[2])):
        raise ValueError(f"Non-finite .TTT header values in {filepath}")
    n_depths = int(round(tokens[2]))
    if n_depths <= 0:
        raise ValueError(f"Invalid depth count ({n_depths}) in .TTT file {filepath}")
    if len(tokens) < 3 + n_depths:
        raise ValueError(
            f"Truncated depth header in {filepath}: expected {n_depths} depths, got {len(tokens) - 3}"
        )
    depths = np.array(tokens[3 : 3 + n_depths], dtype=np.float64)

    rem = tokens[3 + n_depths :]
    row_size = 1 + n_depths
    n_rows = len(rem) // row_size
    if n_rows <= 0:
        raise ValueError(f"No travel-time rows found in .TTT file {filepath}")
    arr = np.array(rem[: n_rows * row_size], dtype=np.float64).reshape(n_rows, row_size)
    distances = arr[:, 0]
    times = arr[:, 1:]

    return TravelTimeTable(
        phase=phase_name or decode_ttt_filename(filepath),
        comment=" | ".join(comments),
        min_dist=min_dist,
        max_dist=max_dist,
        depths=depths,
        distances=distances,
        times=times,
    )


class TravelTimeManager:
    """Computes 1D seismic travel times and ray parameters using ObsPy TauP
    (``iasp91``, ``ak135``, or custom ``.tvel``/``.nd`` models), while honoring
    custom ``.TTT`` table directories when explicitly provided.
    """

    STANDARD_PHASES = [
        "P", "S", "pP", "sP", "pS", "sS", "PP", "SS", "PPP", "SSS",
        "PcP", "ScS", "PcS", "ScP", "PKP", "PKPdf", "PKPab", "PKPbc", "PKiKP",
        "pPKPdf", "sPKPdf", "SKS", "SKKS", "SKKP", "PKKP", "Pdiff", "Sdiff",
        "Pg", "Sg", "Pn", "Sn", "Pb", "Sb", "Lg", "Rg",
    ]

    def __init__(self, inputs_dir: Optional[str] = None, model_name: str = "iasp91") -> None:
        self.inputs_dir = inputs_dir or _DEFAULT_INPUTS_DIR
        self._custom_ttt_only = inputs_dir is not None and os.path.normpath(inputs_dir) != _DEFAULT_INPUTS_DIR
        self.model_name = model_name
        self._taup_model: Optional[TauPyModel] = None
        self._taup_cache: Dict[Tuple[str, float, float], Optional[Tuple[float, float]]] = {}
        self._cache: Dict[str, TravelTimeTable] = {}
        self._dir_map: Dict[str, str] = {}
        self._scan_directory()
        if not self._custom_ttt_only:
            self.set_model(model_name)

    def set_model(self, model_name_or_path: str) -> None:
        """Select a TauP velocity model (e.g. ``'iasp91'``, ``'ak135'``, or ``.tvel``/``.nd`` path)."""
        target = model_name_or_path
        if os.path.isfile(model_name_or_path) and model_name_or_path.lower().endswith((".tvel", ".nd")):
            cache_dir = os.path.join(tempfile.gettempdir(), "shm_taup_models")
            os.makedirs(cache_dir, exist_ok=True)
            build_taup_model(model_name_or_path, output_folder=cache_dir, verbose=False)
            stem = os.path.splitext(os.path.basename(model_name_or_path))[0]
            target = os.path.join(cache_dir, f"{stem}.npz")
        self.model_name = model_name_or_path
        self._taup_model_key = target
        if target not in _TAUP_MODEL_CACHE:
            _TAUP_MODEL_CACHE[target] = TauPyModel(model=target)
        self._taup_model = _TAUP_MODEL_CACHE[target]
        self._taup_cache = _TAUP_QUERY_CACHE
        self._custom_ttt_only = False

    def _scan_directory(self) -> None:
        if not os.path.isdir(self.inputs_dir):
            return
        for fn in os.listdir(self.inputs_dir):
            if fn.upper().endswith(".TTT"):
                self._dir_map[fn.upper()] = os.path.join(self.inputs_dir, fn)

    def available_phases(self) -> List[str]:
        if not self._custom_ttt_only:
            ordered = list(self.STANDARD_PHASES)
            for fn in sorted(self._dir_map.keys()):
                p = decode_ttt_filename(fn)
                if p not in ordered:
                    ordered.append(p)
            return ordered
        phases = [decode_ttt_filename(fn) for fn in sorted(self._dir_map.keys())]
        ordered = [p for p in self.STANDARD_PHASES if p in phases or self._resolve_path(p) is not None]
        for p in phases:
            if p not in ordered:
                ordered.append(p)
        return ordered

    def _resolve_path(self, phase: str) -> Optional[str]:
        enc = encode_ttt_filename(phase).upper()
        if enc in self._dir_map:
            return self._dir_map[enc]
        aliases = {
            "P": ["P.TTT", "P+PN+PDIFF.TTT", "P+PDIFF.TTT", "P-PURE.TTT", "P+PVDVI.TTT"],
            "S": ["S.TTT", "S+SDIFF.TTT", "S-PURE.TTT"],
            "PKP": ["PKPVDVF.TTT", "PKPAB.TTT", "PKPBC.TTT"],
            "SKS": ["SKSAC.TTT", "SKSVAVC.TTT", "SKS.TTT"],
        }
        for cand in aliases.get(phase, []):
            if cand.upper() in self._dir_map:
                return self._dir_map[cand.upper()]
        return None

    def get_table(self, phase: str) -> Optional[TravelTimeTable]:
        if phase in self._cache:
            return self._cache[phase]
        fpath = self._resolve_path(phase)
        if fpath and os.path.isfile(fpath):
            try:
                tbl = parse_ttt_file(fpath, phase_name=phase)
                self._cache[phase] = tbl
                return tbl
            except Exception as exc:
                msg = f"Failed to parse travel-time table {fpath} for phase {phase!r}: {exc}"
                logger.warning(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                return None
        return None

    def _taup_query(self, phase: str, dist_deg: float, depth_km: float) -> Optional[Tuple[float, float, float]]:
        """Query ObsPy TauPyModel with caching; returns ``(time_s, ray_param_s_deg, takeoff_angle_deg)``."""
        if self._taup_model is None:
            return None
        ph = phase.strip()
        if not ph or ph not in _KNOWN_TAUP_PHASES:
            return None

        d_val = float(dist_deg)
        z_val = max(0.0, float(depth_km))
        if d_val < 0.0 or d_val > 180.0:
            return None

        key = (self._taup_model_key, ph, round(d_val, 4), round(z_val, 2))
        if key in self._taup_cache:
            return self._taup_cache[key]

        res: Optional[Tuple[float, float, float]] = None
        try:
            if ph in ("PKPab", "PKPbc"):
                arrs = self._taup_model.get_travel_times(
                    source_depth_in_km=z_val, distance_in_degree=d_val, phase_list=["PKP"]
                )
                if arrs:
                    # PKPab has higher ray parameter (>= 3.3 s/deg) / later arrival; PKPbc has lower ray parameter
                    sorted_rp = sorted(arrs, key=lambda a: float(a.ray_param_sec_degree))
                    chosen = sorted_rp[-1] if ph == "PKPab" else sorted_rp[0]
                    res = (
                        float(chosen.time),
                        abs(float(chosen.ray_param_sec_degree)),
                        float(chosen.takeoff_angle),
                    )
            else:
                primary, fallback = _TAUP_PHASE_ALIASES.get(ph, ([ph], None))
                arrs = self._taup_model.get_travel_times(
                    source_depth_in_km=z_val, distance_in_degree=d_val, phase_list=primary
                )
                if not arrs and fallback:
                    arrs = self._taup_model.get_travel_times(
                        source_depth_in_km=z_val, distance_in_degree=d_val, phase_list=fallback
                    )
                if arrs:
                    first = min(arrs, key=lambda a: float(a.time))
                    res = (
                        float(first.time),
                        abs(float(first.ray_param_sec_degree)),
                        float(first.takeoff_angle),
                    )
        except Exception:
            res = None

        if len(self._taup_cache) > 65536:
            self._taup_cache.clear()
        self._taup_cache[key] = res
        return res

    def travel_time(self, phase: str, dist_deg: float, depth_km: float = 33.0) -> Optional[float]:
        ph = phase.strip()
        if self._custom_ttt_only:
            tbl = self.get_table(phase)
            if tbl is not None:
                t = tbl.travel_time(dist_deg, depth_km)
                if t is not None:
                    return t
            if ph == "P" and dist_deg > 98.0:
                pdiff_tbl = self.get_table("Pdiff")
                if pdiff_tbl is not None:
                    return pdiff_tbl.travel_time(dist_deg, depth_km)
                return None
            if ph == "S" and dist_deg > 98.0:
                sdiff_tbl = self.get_table("Sdiff")
                if sdiff_tbl is not None:
                    return sdiff_tbl.travel_time(dist_deg, depth_km)
                return None
            return None

        res = self._taup_query(ph, dist_deg, depth_km)
        if res is not None:
            return res[0]

        # Guided / surface wave fallback (not modeled by 1D body-wave TauP)
        dist_km = max(0.0, float(dist_deg)) * _DEG_TO_KM
        hypo_km = math.hypot(dist_km, max(0.0, float(depth_km)))
        if ph == "Lg" and dist_deg <= 30.0:
            return hypo_km / 3.50
        if ph == "Rg" and dist_deg <= 30.0:
            return dist_km / 3.05

        tbl = self.get_table(phase)
        if tbl is not None:
            return tbl.travel_time(dist_deg, depth_km)
        return None

    def slowness(self, phase: str, dist_deg: float, depth_km: float = 33.0) -> Optional[float]:
        """Return horizontal slowness p (s/deg) for phase at (dist_deg, depth_km)."""
        ph = phase.strip()
        if self._custom_ttt_only:
            tbl = self.get_table(phase)
            if tbl is not None:
                return tbl.slowness(dist_deg, depth_km)
            return None

        res = self._taup_query(ph, dist_deg, depth_km)
        if res is not None:
            return res[1]

        if ph == "Lg" and dist_deg <= 30.0:
            return _DEG_TO_KM / 3.50
        if ph == "Rg" and dist_deg <= 30.0:
            return _DEG_TO_KM / 3.05

        tbl = self.get_table(phase)
        if tbl is not None:
            return tbl.slowness(dist_deg, depth_km)
        return None

    def takeoff_angle(self, phase: str, dist_deg: float, depth_km: float = 33.0) -> Optional[float]:
        """Return ray takeoff angle in degrees (0=down, 90=horizontal, 180=up) via ObsPy TauP."""
        if self._custom_ttt_only:
            return None
        res = self._taup_query(phase.strip(), dist_deg, depth_km)
        if res is not None:
            return res[2]
        return None

    def distance_from_slowness(self, phase: str, slowness_s_deg: float, depth_km: float = 33.0) -> Optional[float]:
        """Invert slowness p(Delta, h) = slowness_s_deg for epicentral distance Delta (deg)."""
        if self._custom_ttt_only:
            tbl = self.get_table(phase) or self.get_table("P")
            if tbl is None:
                return None
            span = float(tbl.max_dist) - float(tbl.min_dist)
            if span <= 0.0:
                return float(tbl.min_dist) if tbl.distances.size > 0 else None
            margin = min(0.5, 0.1 * span)
            d_lo = float(tbl.min_dist) + margin
            d_hi = float(tbl.max_dist) - margin
            if d_hi <= d_lo:
                d_lo, d_hi = float(tbl.min_dist), float(tbl.max_dist)
            dists = np.linspace(d_lo, d_hi, 120)
            slows = [(float(d), s) for d in dists if (s := tbl.slowness(float(d), depth_km)) is not None and s > 0]
        else:
            ph = phase.strip()
            d_lo, d_hi = (1.0, 98.0) if ph in ("P", "S") else (1.0, 175.0)
            dists = np.linspace(d_lo, d_hi, 80)
            slows = [(float(d), s) for d in dists if (s := self.slowness(ph, float(d), depth_km)) is not None and s > 0]

        if not slows:
            return None

        best_d = slows[0][0]
        best_diff = abs(slows[0][1] - slowness_s_deg)
        for i in range(len(slows) - 1):
            d0, s0 = slows[i]
            d1, s1 = slows[i + 1]
            if (s0 - slowness_s_deg) * (s1 - slowness_s_deg) <= 0.0 and s0 != s1:
                if not self._custom_ttt_only:
                    try:
                        def _fn(d_val: float) -> float:
                            sv = self.slowness(phase, d_val, depth_km)
                            return (sv if sv is not None else s0) - slowness_s_deg

                        return float(brentq(_fn, d0, d1, xtol=1e-3, maxiter=24))
                    except Exception:
                        pass
                frac = (slowness_s_deg - s0) / (s1 - s0)
                return d0 + frac * (d1 - d0)
            if abs(s1 - slowness_s_deg) < best_diff:
                best_diff = abs(s1 - slowness_s_deg)
                best_d = d1
        return best_d

    def distance_from_diff_time(
        self,
        phase1: str,
        phase2: str,
        dt_observed: float,
        depth_km: float = 33.0,
    ) -> Optional[float]:
        """Solve T(phase2, Delta, h) - T(phase1, Delta, h) = |dt_observed| for distance Delta (deg)."""
        dt_abs = abs(dt_observed)
        d_grid = np.linspace(0.5, 165.0, 90)
        pairs: List[Tuple[float, float]] = []
        for d in d_grid:
            t1 = self.travel_time(phase1, float(d), depth_km)
            t2 = self.travel_time(phase2, float(d), depth_km)
            if t1 is not None and t2 is not None:
                diff = abs(t2 - t1)
                if diff > 0:
                    pairs.append((float(d), diff))
        if not pairs:
            return None

        for i in range(len(pairs) - 1):
            d0, v0 = pairs[i]
            d1, v1 = pairs[i + 1]
            if (v0 - dt_abs) * (v1 - dt_abs) <= 0.0 and v1 != v0:
                try:
                    def _diff_fn(d_val: float) -> float:
                        t1 = self.travel_time(phase1, d_val, depth_km)
                        t2 = self.travel_time(phase2, d_val, depth_km)
                        return abs(t2 - t1) - dt_abs if (t1 is not None and t2 is not None) else (v0 - dt_abs)

                    return float(brentq(_diff_fn, d0, d1, xtol=1e-3, maxiter=24))
                except Exception:
                    return d0 + (dt_abs - v0) / (v1 - v0) * (d1 - d0)

        best = min(pairs, key=lambda item: abs(item[1] - dt_abs))
        return best[0]

    def depth_from_depth_phase(
        self,
        main_phase: str,
        depth_phase: str,
        dt_observed: float,
        dist_deg: float,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Solve T(depth_phase, dist_deg, h) - T(main_phase, dist_deg, h) = |dt_observed| for depth h (km)."""
        dt_abs = abs(dt_observed)
        if dt_abs <= 0.0 or dist_deg <= 0.0:
            return None, None

        z_grid = np.linspace(0.0, 700.0, 57)
        pairs: List[Tuple[float, float]] = []
        for z in z_grid:
            t_m = self.travel_time(main_phase, dist_deg, float(z))
            t_d = self.travel_time(depth_phase, dist_deg, float(z))
            if t_m is not None and t_d is not None and t_d > t_m:
                pairs.append((float(z), t_d - t_m))

        if not pairs:
            return None, None

        for i in range(len(pairs) - 1):
            z0, v0 = pairs[i]
            z1, v1 = pairs[i + 1]
            if (v0 - dt_abs) * (v1 - dt_abs) <= 0.0 and v1 != v0:
                slope = abs((z1 - z0) / (v1 - v0))
                try:
                    def _z_fn(z_val: float) -> float:
                        tm = self.travel_time(main_phase, dist_deg, z_val)
                        td = self.travel_time(depth_phase, dist_deg, z_val)
                        return (td - tm) - dt_abs if (tm is not None and td is not None) else (v0 - dt_abs)

                    z_fit = float(brentq(_z_fn, z0, z1, xtol=1e-2, maxiter=24))
                except Exception:
                    z_fit = z0 + (dt_abs - v0) / (v1 - v0) * (z1 - z0)
                return z_fit, max(0.1, slope * 0.5)

        best = min(pairs, key=lambda item: abs(item[1] - dt_abs))
        return best[0], 5.0

    def theoretical_arrivals(
        self,
        dist_deg: float,
        depth_km: float,
        origin_epoch: float,
        phases: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Compute theoretical arrival epochs for all valid phases at (dist_deg, depth_km)."""
        ph_list = phases if phases is not None else self.STANDARD_PHASES
        out: Dict[str, float] = {}
        for ph in ph_list:
            tt = self.travel_time(ph, dist_deg, depth_km)
            if tt is not None and tt > 0:
                out[ph] = origin_epoch + tt
        return out


DEFAULT_TTT: Optional[TravelTimeManager] = None


def get_ttt_manager(inputs_dir: Optional[str] = None) -> TravelTimeManager:
    global DEFAULT_TTT
    if DEFAULT_TTT is None or (inputs_dir and DEFAULT_TTT.inputs_dir != inputs_dir):
        DEFAULT_TTT = TravelTimeManager(inputs_dir)
    return DEFAULT_TTT

"""Focal Mechanism & Moment Tensor Solver (USGS SKHASH + Pyrocko + ObsPy TauP).

Implements:
- USGS SKHASH (Python HASH) first-motion polarity (+ optional S/P amplitude ratio)
  inversion with Monte Carlo ray-perturbation uncertainties and HASH quality grading (A-D).
- Pyrocko ``MomentTensor`` algebra: 6-component NED/USE moment tensors, DC/CLVD/ISO
  decomposition, conjugate auxiliary nodal planes, P/T/B principal axes, Kagan angles,
  and scalar moment <-> Mw conversions.
- ObsPy TauP exact 1D ray-traced takeoff angles in ``estimate_takeoff_angle``.
- Equal-area (Schmidt) lower-hemisphere projection and beachball contour/nodal-curve helpers.

NO PyQt6 imports.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings
import numpy as np

try:
    from pyrocko import moment_tensor as _pmt  # type: ignore

    _HAS_PYROCKO = True
except Exception:
    _pmt = None
    _HAS_PYROCKO = False

from shm_app.core.config_station import SHMConfig, get_config
from shm_app.core.models import PhasePick, Trace
from shm_app.seismology.skhash_solver import is_skhash_available, solve_focal_mechanism_skhash
from shm_app.seismology.traveltime import TravelTimeManager, get_ttt_manager, sphere_diff

logger = logging.getLogger(__name__)
EARTH_RADIUS_KM = 6371.0


def is_pyrocko_available() -> bool:
    """Return True if Pyrocko moment_tensor is importable."""
    return bool(_HAS_PYROCKO and _pmt is not None)


def _source_vp_kms(depth_km: float) -> float:
    """Approximate IASP91-like P-wave velocity (km/s) at source depth."""
    z = max(0.0, float(depth_km))
    if z < 20.0:
        return 5.8
    if z < 35.0:
        return 6.5
    if z < 210.0:
        return 8.04
    if z < 410.0:
        return 8.50
    if z < 660.0:
        return 9.80
    return 10.75


def fault_normal_and_slip(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit fault-normal n and slip d vectors in (North, East, Down) coordinates
    following Aki & Richards (1980), Box 4.4 / Eq. 4.88.
    """
    phi = math.radians(float(strike_deg))
    delta = math.radians(float(dip_deg))
    lam = math.radians(float(rake_deg))

    sp, cp = math.sin(phi), math.cos(phi)
    sd, cd = math.sin(delta), math.cos(delta)
    sl, cl = math.sin(lam), math.cos(lam)

    n = np.array([-sd * sp, sd * cp, -cd], dtype=np.float64)
    d = np.array(
        [
            cl * cp + cd * sl * sp,
            cl * sp - cd * sl * cp,
            -sd * sl,
        ],
        dtype=np.float64,
    )
    return n, d


def _fault_normal_and_slip_batch(
    strikes_deg: np.ndarray,
    dips_deg: np.ndarray,
    rakes_deg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized fault normal N (G, 3) and slip D (G, 3) for G focal mechanisms."""
    phi = np.radians(strikes_deg)
    delta = np.radians(dips_deg)
    lam = np.radians(rakes_deg)

    sp, cp = np.sin(phi), np.cos(phi)
    sd, cd = np.sin(delta), np.cos(delta)
    sl, cl = np.sin(lam), np.cos(lam)

    n_mat = np.column_stack([-sd * sp, sd * cp, -cd])
    d_mat = np.column_stack(
        [
            cl * cp + cd * sl * sp,
            cl * sp - cd * sl * cp,
            -sd * sl,
        ]
    )
    return n_mat, d_mat


def p_wave_radiation_pattern(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
    takeoff_deg: Union[float, np.ndarray],
    azimuth_deg: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Compute Aki & Richards (1980) P-wave radiation pattern R_theor for a double-couple source.

    Parameters
    ----------
    strike_deg : float
        Fault strike in [0, 360) deg clockwise from North.
    dip_deg : float
        Fault dip in [0, 90] deg from horizontal.
    rake_deg : float
        Slip rake in [-180, 180] deg.
    takeoff_deg : float or np.ndarray
        Ray takeoff angle i_h in degrees measured from downward vertical (0 = straight down, 90 = horizontal).
    azimuth_deg : float or np.ndarray
        Station azimuth from source in degrees clockwise from North.

    Returns
    -------
    float or np.ndarray
        Dimensionless P-wave radiation amplitude in [-1, 1]: R = 2 (gamma . n)(gamma . d).
    """
    n_vec, d_vec = fault_normal_and_slip(strike_deg, dip_deg, rake_deg)
    ih = np.radians(np.asarray(takeoff_deg, dtype=np.float64))
    az = np.radians(np.asarray(azimuth_deg, dtype=np.float64))

    sih = np.sin(ih)
    gx = sih * np.cos(az)
    gy = sih * np.sin(az)
    gz = np.cos(ih)

    gn = gx * n_vec[0] + gy * n_vec[1] + gz * n_vec[2]
    gd = gx * d_vec[0] + gy * d_vec[1] + gz * d_vec[2]
    rad = 2.0 * gn * gd

    if np.ndim(takeoff_deg) == 0 and np.ndim(azimuth_deg) == 0:
        return float(rad)
    return rad


def _norm_rake(rake_deg: float) -> float:
    """Wrap rake into [-180, 180] degrees."""
    r = ((float(rake_deg) + 180.0) % 360.0) - 180.0
    if r == -180.0 and float(rake_deg) > 0.0:
        return 180.0
    return r


def _plane_from_normal_and_slip(n_vec: np.ndarray, d_vec: np.ndarray) -> Tuple[float, float, float]:
    """Recover (strike, dip, rake) with dip in [0, 90] from normal and slip vectors in NED."""
    n = np.asarray(n_vec, dtype=np.float64)
    d = np.asarray(d_vec, dtype=np.float64)
    n_norm = np.linalg.norm(n)
    d_norm = np.linalg.norm(d)
    if n_norm > 0:
        n = n / n_norm
    if d_norm > 0:
        d = d / d_norm

    # Enforce upward-pointing normal (n_D <= 0) so dip is in [0, 90]
    if n[2] > 0.0:
        n = -n
        d = -d

    dip_rad = math.acos(max(-1.0, min(1.0, -float(n[2]))))
    dip_deg = math.degrees(dip_rad)

    if math.sin(dip_rad) < 1e-8:
        # Horizontal plane: choose strike along slip vector
        strike_deg = math.degrees(math.atan2(float(d[1]), float(d[0]))) % 360.0
        rake_deg = 0.0
    else:
        strike_rad = math.atan2(-float(n[0]), float(n[1]))
        strike_deg = math.degrees(strike_rad) % 360.0
        s_vec = np.array([math.cos(strike_rad), math.sin(strike_rad), 0.0], dtype=np.float64)
        u_vec = np.cross(n, s_vec)  # up-dip vector in plane
        cos_r = float(np.dot(d, s_vec))
        sin_r = float(np.dot(d, u_vec))
        rake_deg = _norm_rake(math.degrees(math.atan2(sin_r, cos_r)))

    return float(strike_deg % 360.0), float(dip_deg), float(rake_deg)


def _ang_diff_deg(a: float, b: float) -> float:
    """Smallest signed-wrapped angular difference in degrees [0, 180]."""
    d = abs((float(a) - float(b)) % 360.0)
    return 360.0 - d if d > 180.0 else d


def auxiliary_nodal_plane(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
) -> Tuple[float, float, float]:
    """Compute the conjugate auxiliary nodal plane (strike2, dip2, rake2) via Pyrocko."""
    if is_pyrocko_available():
        mt = _pmt.MomentTensor(strike=float(strike_deg), dip=float(dip_deg), rake=float(rake_deg))
        planes = mt.both_strike_dip_rake()
        if len(planes) == 2:
            s_in = float(strike_deg) % 360.0
            d_in = float(max(0.0, min(90.0, dip_deg)))
            r_in = _norm_rake(rake_deg)

            def _dist(pl: Tuple[float, float, float]) -> float:
                ps = float(pl[0]) % 360.0
                pd = float(max(0.0, min(90.0, pl[1])))
                pr = _norm_rake(float(pl[2]))
                return _ang_diff_deg(ps, s_in) + abs(pd - d_in) + _ang_diff_deg(pr, r_in)

            p0, p1 = planes[0], planes[1]
            chosen = p1 if _dist(p0) <= _dist(p1) else p0
            return (
                float(chosen[0]) % 360.0,
                float(max(0.0, min(90.0, chosen[1]))),
                _norm_rake(float(chosen[2])),
            )

    n1, d1 = fault_normal_and_slip(strike_deg, dip_deg, rake_deg)
    return _plane_from_normal_and_slip(d1, n1)


def _vec_to_trend_plunge(vec: np.ndarray) -> Tuple[float, float]:
    """Convert a 3D NED unit vector to lower-hemisphere (trend_deg, plunge_deg)."""
    v = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm < 1e-15:
        return 0.0, 0.0
    v = v / norm
    if v[2] < 0.0:
        v = -v
    plunge = math.degrees(math.asin(max(0.0, min(1.0, float(v[2])))))
    horiz = math.hypot(float(v[0]), float(v[1]))
    if horiz < 1e-10:
        trend = 0.0
    else:
        trend = math.degrees(math.atan2(float(v[1]), float(v[0]))) % 360.0
    return float(trend), float(plunge)


def principal_axes(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
) -> Dict[str, Tuple[float, float]]:
    """Compute lower-hemisphere (trend_deg, plunge_deg) for P, T, and B axes via Pyrocko."""
    if is_pyrocko_available():
        mt = _pmt.MomentTensor(strike=float(strike_deg), dip=float(dip_deg), rake=float(rake_deg))
        return {
            "P": _vec_to_trend_plunge(np.asarray(mt.p_axis(), dtype=np.float64)),
            "T": _vec_to_trend_plunge(np.asarray(mt.t_axis(), dtype=np.float64)),
            "B": _vec_to_trend_plunge(np.asarray(mt.null_axis(), dtype=np.float64)),
        }

    n, d = fault_normal_and_slip(strike_deg, dip_deg, rake_deg)
    t_vec = (n + d) / math.sqrt(2.0)
    p_vec = (n - d) / math.sqrt(2.0)
    b_vec = np.cross(n, d)
    return {
        "P": _vec_to_trend_plunge(p_vec),
        "T": _vec_to_trend_plunge(t_vec),
        "B": _vec_to_trend_plunge(b_vec),
    }


def _mt_to_dict(mt_obj: Any) -> Dict[str, Any]:
    """Extract standardized MomentTensor dictionary (NED, USE, decomposition, planes, axes)."""
    m6_ned = [float(v) for v in mt_obj.m6()]
    m6_use = [float(v) for v in mt_obj.m6_up_south_east()]
    decomp = mt_obj.standard_decomposition()
    # decomp entries: [(moment, ratio, matrix), ...] for (ISO, DC, CLVD, deviatoric, total)
    iso_ratio = float(decomp[0][1])
    dc_ratio = float(decomp[1][1])
    clvd_ratio = float(decomp[2][1])

    planes = mt_obj.both_strike_dip_rake()
    np1 = (float(planes[0][0]) % 360.0, float(planes[0][1]), _norm_rake(float(planes[0][2])))
    np2 = (float(planes[1][0]) % 360.0, float(planes[1][1]), _norm_rake(float(planes[1][2])))

    axes = {
        "P": _vec_to_trend_plunge(np.asarray(mt_obj.p_axis(), dtype=np.float64)),
        "T": _vec_to_trend_plunge(np.asarray(mt_obj.t_axis(), dtype=np.float64)),
        "B": _vec_to_trend_plunge(np.asarray(mt_obj.null_axis(), dtype=np.float64)),
    }

    m0 = float(mt_obj.scalar_moment())
    mw_val = float(_pmt.moment_to_magnitude(m0)) if m0 > 0.0 else 0.0

    return {
        "m_ned": {
            "mnn": m6_ned[0],
            "mee": m6_ned[1],
            "mdd": m6_ned[2],
            "mne": m6_ned[3],
            "mnd": m6_ned[4],
            "med": m6_ned[5],
        },
        "m_use": {
            "mrr": m6_use[0],
            "mtt": m6_use[1],
            "mpp": m6_use[2],
            "mrt": m6_use[3],
            "mrp": m6_use[4],
            "mtp": m6_use[5],
        },
        "scalar_moment": m0,
        "mw": mw_val,
        "iso_pct": 100.0 * iso_ratio,
        "dc_pct": 100.0 * dc_ratio,
        "clvd_pct": 100.0 * clvd_ratio,
        "nodal_plane1": np1,
        "nodal_plane2": np2,
        "axes": axes,
    }


def moment_tensor_from_sdr(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
    *,
    scalar_moment: Optional[float] = None,
    mw: Optional[float] = None,
) -> Dict[str, Any]:
    """Construct a full 6-component Moment Tensor from (strike, dip, rake) via Pyrocko."""
    if not is_pyrocko_available():
        raise RuntimeError("Pyrocko moment_tensor is not available")
    m0 = 1.0
    if scalar_moment is not None and float(scalar_moment) > 0.0:
        m0 = float(scalar_moment)
    elif mw is not None and float(mw) > -5.0:
        m0 = float(_pmt.magnitude_to_moment(float(mw)))
    mt = _pmt.MomentTensor(
        strike=float(strike_deg),
        dip=float(dip_deg),
        rake=float(rake_deg),
        scalar_moment=m0,
    )
    return _mt_to_dict(mt)


def decompose_moment_tensor(
    tensor: Union[Dict[str, float], Sequence[float]],
    *,
    convention: str = "ned",
) -> Dict[str, Any]:
    """Decompose a 6-component seismic moment tensor into ISO/DC/CLVD via Pyrocko.

    Parameters
    ----------
    tensor : dict or 6-element sequence
        Either a dict with ``mnn, mee, mdd, mne, mnd, med`` (NED) or ``mrr, mtt, mpp, mrt, mrp, mtp`` (USE),
        or a 6-element sequence matching ``convention``.
    convention : {"ned", "use"}
        Coordinate convention when ``tensor`` is a sequence (or to disambiguate).
    """
    if not is_pyrocko_available():
        raise RuntimeError("Pyrocko moment_tensor is not available")

    if isinstance(tensor, dict):
        if "mrr" in tensor or "m_rr" in tensor:
            mrr = float(tensor.get("mrr", tensor.get("m_rr", 0.0)))
            mtt = float(tensor.get("mtt", tensor.get("m_tt", 0.0)))
            mpp = float(tensor.get("mpp", tensor.get("m_pp", 0.0)))
            mrt = float(tensor.get("mrt", tensor.get("m_rt", 0.0)))
            mrp = float(tensor.get("mrp", tensor.get("m_rp", 0.0)))
            mtp = float(tensor.get("mtp", tensor.get("m_tp", 0.0)))
            mt = _pmt.MomentTensor(m_up_south_east=_pmt.symmat6(mrr, mtt, mpp, mrt, mrp, mtp))
        else:
            mnn = float(tensor.get("mnn", 0.0))
            mee = float(tensor.get("mee", 0.0))
            mdd = float(tensor.get("mdd", 0.0))
            mne = float(tensor.get("mne", 0.0))
            mnd = float(tensor.get("mnd", 0.0))
            med = float(tensor.get("med", 0.0))
            mt = _pmt.MomentTensor(mnn=mnn, mee=mee, mdd=mdd, mne=mne, mnd=mnd, med=med)
    else:
        vals = [float(v) for v in tensor]
        if len(vals) != 6:
            raise ValueError(f"Expected 6 moment tensor components, got {len(vals)}")
        if convention.strip().lower() in ("use", "up_south_east", "gcmt", "rtp"):
            mt = _pmt.MomentTensor(m_up_south_east=_pmt.symmat6(*vals))
        else:
            mt = _pmt.MomentTensor(m=_pmt.symmat6(*vals))
    return _mt_to_dict(mt)


def kagan_angle_deg(
    mech1: Union[Tuple[float, float, float], Dict[str, Any]],
    mech2: Union[Tuple[float, float, float], Dict[str, Any]],
) -> float:
    """Compute the Kagan (1991) 3D rotation angle in degrees between two focal mechanisms."""
    if not is_pyrocko_available():
        raise RuntimeError("Pyrocko moment_tensor is not available")

    def _to_mt(m: Union[Tuple[float, float, float], Dict[str, Any]]) -> Any:
        if isinstance(m, dict):
            if "m_ned" in m and isinstance(m["m_ned"], dict):
                d = m["m_ned"]
                return _pmt.MomentTensor(
                    mnn=float(d["mnn"]),
                    mee=float(d["mee"]),
                    mdd=float(d["mdd"]),
                    mne=float(d["mne"]),
                    mnd=float(d["mnd"]),
                    med=float(d["med"]),
                )
            return _pmt.MomentTensor(strike=float(m["strike"]), dip=float(m["dip"]), rake=float(m["rake"]))
        return _pmt.MomentTensor(strike=float(m[0]), dip=float(m[1]), rake=float(m[2]))

    return float(_pmt.kagan_angle(_to_mt(mech1), _to_mt(mech2)))


def project_schmidt(trend_deg: float, plunge_deg: float) -> Tuple[float, float]:
    """Equal-area (Schmidt) lower-hemisphere projection onto unit circle (x=East, y=North).

    Parameters
    ----------
    trend_deg : float
        Azimuth clockwise from North in degrees.
    plunge_deg : float
        Plunge downward from horizontal in degrees [0, 90]. Negative values are projected
        via their lower-hemisphere antipode so x^2 + y^2 <= 1 always holds.
    """
    tr = float(trend_deg)
    pl = float(plunge_deg)
    if pl < 0.0:
        pl = -pl
        tr = tr + 180.0
    pl = max(0.0, min(90.0, pl))
    ih_half = math.radians(0.5 * (90.0 - pl))
    r = math.sqrt(2.0) * math.sin(ih_half)
    r = min(1.0, max(0.0, r))
    az = math.radians(tr % 360.0)
    x = r * math.sin(az)
    y = r * math.cos(az)
    return float(x), float(y)


def _nodal_plane_curve_xy(
    strike_deg: float,
    dip_deg: float,
    n_pts: int = 181,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample lower-hemisphere Schmidt projection curve of a nodal plane (strike, dip)."""
    phi = math.radians(float(strike_deg))
    delta = math.radians(float(dip_deg))

    s_vec = np.array([math.cos(phi), math.sin(phi), 0.0], dtype=np.float64)
    u_down = np.array(
        [-math.cos(delta) * math.sin(phi), math.cos(delta) * math.cos(phi), math.sin(delta)],
        dtype=np.float64,
    )

    alphas = np.linspace(0.0, math.pi, max(11, int(n_pts)))
    xs = np.empty(alphas.size, dtype=np.float64)
    ys = np.empty(alphas.size, dtype=np.float64)
    for idx, a in enumerate(alphas):
        vec = math.cos(a) * s_vec + math.sin(a) * u_down
        tr, pl = _vec_to_trend_plunge(vec)
        xs[idx], ys[idx] = project_schmidt(tr, pl)
    return xs, ys


def compute_beachball_contours(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
    n_grid: int = 121,
) -> Dict[str, Any]:
    """Compute Schmidt lower-hemisphere beachball sign grid and nodal plane curves for Matplotlib.

    Returns
    -------
    dict with keys:
        x_grid, y_grid : 1D coordinate arrays in [-1, 1]
        rad_grid : (n_grid, n_grid) P-wave radiation amplitude (NaN outside unit disk)
        sign_grid : (n_grid, n_grid) +1 (compressional) / -1 (dilatational) (NaN outside unit disk)
        mask : boolean (n_grid, n_grid) inside unit disk (x^2 + y^2 <= 1)
        plane1_x, plane1_y : 1D nodal curve arrays for primary plane
        plane2_x, plane2_y : 1D nodal curve arrays for auxiliary plane
        plane1 : (strike, dip, rake)
        plane2 : (strike2, dip2, rake2)
        axes : {'P': (trend, plunge), 'T': (trend, plunge), 'B': (trend, plunge)}
        p_xy, t_xy, b_xy : projected (x, y) coordinates of P, T, B axes
    """
    n_pts = max(21, int(n_grid))
    axis_vals = np.linspace(-1.0, 1.0, n_pts, dtype=np.float64)
    xx, yy = np.meshgrid(axis_vals, axis_vals)
    r2 = xx ** 2 + yy ** 2
    inside = r2 <= 1.0 + 1e-12
    r2_safe = np.where(inside, np.minimum(1.0, r2), 0.0)

    # Exact inverse Schmidt projection to lower-hemisphere unit ray gamma (N, E, D)
    factor = np.sqrt(np.maximum(0.0, 2.0 - r2_safe))
    gn_arr = yy * factor  # North
    ge_arr = xx * factor  # East
    gd_arr = 1.0 - r2_safe  # Down

    n_vec, d_vec = fault_normal_and_slip(strike_deg, dip_deg, rake_deg)
    dot_n = gn_arr * n_vec[0] + ge_arr * n_vec[1] + gd_arr * n_vec[2]
    dot_d = gn_arr * d_vec[0] + ge_arr * d_vec[1] + gd_arr * d_vec[2]
    rad_raw = 2.0 * dot_n * dot_d

    rad_grid = np.where(inside, rad_raw, np.nan)
    sign_raw = np.where(rad_raw >= 0.0, 1.0, -1.0)
    sign_grid = np.where(inside, sign_raw, np.nan)

    s2, d2, r2_ang = auxiliary_nodal_plane(strike_deg, dip_deg, rake_deg)
    p1x, p1y = _nodal_plane_curve_xy(strike_deg, dip_deg)
    p2x, p2y = _nodal_plane_curve_xy(s2, d2)

    axes = principal_axes(strike_deg, dip_deg, rake_deg)
    p_xy = project_schmidt(*axes["P"])
    t_xy = project_schmidt(*axes["T"])
    b_xy = project_schmidt(*axes["B"])

    return {
        "x_grid": axis_vals,
        "y_grid": axis_vals,
        "rad_grid": rad_grid,
        "sign_grid": sign_grid,
        "mask": inside,
        "plane1_x": p1x,
        "plane1_y": p1y,
        "plane2_x": p2x,
        "plane2_y": p2y,
        "plane1": (float(strike_deg % 360.0), float(dip_deg), _norm_rake(rake_deg)),
        "plane2": (s2, d2, r2_ang),
        "axes": axes,
        "p_xy": p_xy,
        "t_xy": t_xy,
        "b_xy": b_xy,
    }


def estimate_takeoff_angle(
    dist_deg: float,
    depth_km: float = 10.0,
    phase: str = "P",
    ttt: Optional[TravelTimeManager] = None,
) -> float:
    """Estimate P-wave takeoff angle i_h in degrees (0 = straight down, 90 = horizontal, >90 upgoing)."""
    dist = max(0.0, float(dist_deg))
    z = max(0.0, float(depth_km))
    p_up = (phase or "P").strip().upper()
    if dist < 1e-6:
        return 180.0 if (z > 0.0 and p_up in ("PG", "SG")) else 0.0

    tm = ttt if ttt is not None else get_ttt_manager()
    taup_ih = tm.takeoff_angle(phase, dist, z)
    if taup_ih is not None and math.isfinite(taup_ih):
        return float(taup_ih)

    # Direct crustal Pg/Sg fallback when custom .TTT table is active
    if p_up in ("PG", "SG") and dist < 3.0:
        if z > 0.0:
            dist_km = dist * 111.1949266
            return float(90.0 + math.degrees(math.atan2(z, max(1e-3, dist_km))))
        return 90.0

    slo = tm.slowness(phase, dist, z)
    if slo is None and phase != "P":
        slo = tm.slowness("P", dist, z)

    vp_src = _source_vp_kms(z)
    if p_up.startswith("S"):
        vp_src = vp_src / 1.7320508
    r_src = max(100.0, EARTH_RADIUS_KM - z)

    if slo is not None and slo > 0.0:
        # sin(i_h) = p_{s/deg} * (180/pi) * v_p(z) / (R_E - z)
        sin_ih = (float(slo) * (180.0 / math.pi) * vp_src) / r_src
        if sin_ih <= 1.0:
            ih_deg = math.degrees(math.asin(max(0.0, sin_ih)))
            return float(ih_deg)
        # Super-critical / local direct crustal ray: upgoing ray if short distance
        if dist < 1.5 and z > 0.0:
            dist_km = dist * 111.1949266
            return float(90.0 + math.degrees(math.atan2(z, max(1e-3, dist_km))))
        return 90.0

    # Geometric fallback if travel-time table is outside bounds
    dist_km = dist * 111.1949266
    if dist < 1.5 and z > 0.0:
        return float(90.0 + math.degrees(math.atan2(z, max(1e-3, dist_km))))
    return float(max(5.0, min(85.0, 90.0 - dist * 0.8)))


def _select_polarity_pick(tr: Trace) -> Optional[PhasePick]:
    """Return the first P-phase (or non-zero polarity) PhasePick on trace."""
    preferred_names = ("P", "Pg", "Pn", "Pb", "Pdiff", "PKP", "PKPdf")
    for pname in preferred_names:
        for pk in tr.picks:
            if pk.name == pname and int(pk.sign) != 0:
                return pk
    for pk in tr.picks:
        if int(pk.sign) != 0 and pk.name.upper().startswith("P"):
            return pk
    for pk in tr.picks:
        if int(pk.sign) != 0:
            return pk
    return None


def extract_polarities_from_traces(
    traces: Sequence[Trace],
    event_lat: float,
    event_lon: float,
    depth_km: float = 10.0,
    config: Optional[SHMConfig] = None,
    ttt: Optional[TravelTimeManager] = None,
) -> List[Dict[str, Any]]:
    """Extract first-motion polarities and ray takeoff/azimuth angles from Traces.

    Uses PhasePick.sign (+1 compressional, -1 dilatational), station coordinates from
    SHMConfig (or trace extra_headers 'station_lat'/'station_lon'), and travel-time slowness
    for takeoff angle estimation.
    """
    cfg = config if config is not None else get_config()
    tm = ttt if ttt is not None else get_ttt_manager()

    observations: List[Dict[str, Any]] = []
    for tr in traces:
        pk = _select_polarity_pick(tr)
        if pk is None or int(pk.sign) == 0:
            continue

        st_inf = cfg.get_station(tr.station)
        st_lat = float(st_inf.lat)
        st_lon = float(st_inf.lon)
        if st_lat == 0.0 and st_lon == 0.0:
            if "station_lat" in tr.extra_headers and "station_lon" in tr.extra_headers:
                st_lat = float(tr.extra_headers["station_lat"])
                st_lon = float(tr.extra_headers["station_lon"])
            elif tr.lat != 0.0 or tr.lon != 0.0:
                st_lat = float(tr.lat)
                st_lon = float(tr.lon)

        if not (math.isfinite(st_lat) and math.isfinite(st_lon)) or (abs(st_lat) < 1e-9 and abs(st_lon) < 1e-9):
            sta_lbl = tr.station or pk.station or "<unknown>"
            msg = f"Skipping station {sta_lbl!r}: unresolved (0, 0) or non-finite coordinates"
            logger.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            continue

        dist_deg, az_ev_to_sta, _ = sphere_diff(float(event_lat), float(event_lon), st_lat, st_lon)
        takeoff_deg = estimate_takeoff_angle(dist_deg, depth_km=depth_km, phase=pk.name, ttt=tm)
        pol = 1 if int(pk.sign) > 0 else -1
        w = float(pk.weight) if pk.weight > 0 else 1.0

        observations.append(
            {
                "station": tr.station or pk.station,
                "phase": pk.name,
                "azimuth": float(az_ev_to_sta),
                "takeoff": float(takeoff_deg),
                "polarity": pol,
                "weight": w,
                "distance_deg": float(dist_deg),
            }
        )
    return observations


def _parse_polarity_observations(
    polarities: Union[Sequence[Tuple[Any, ...]], Sequence[Dict[str, Any]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Normalize polarity observations into (az_deg, takeoff_deg, pol, weights, labels)."""
    az_list: List[float] = []
    ih_list: List[float] = []
    pol_list: List[float] = []
    w_list: List[float] = []
    labels: List[str] = []

    for idx, item in enumerate(polarities):
        if isinstance(item, dict):
            az_val = item.get("azimuth", item.get("azimuth_deg", item.get("az")))
            ih_val = item.get("takeoff", item.get("takeoff_angle_deg", item.get("takeoff_deg", item.get("ih"))))
            raw_pol = item.get("polarity", item.get("pol", item.get("sign", 0)))
            w_val = float(item.get("weight", 1.0))
            lbl = str(item.get("station", f"STA{idx + 1}"))
        elif isinstance(item, (tuple, list)):
            if len(item) < 3:
                raise ValueError(f"Polarity tuple must have at least 3 elements (az, takeoff, pol), got {item}")
            az_val, ih_val, raw_pol = item[0], item[1], item[2]
            w_val = float(item[3]) if len(item) >= 4 else 1.0
            lbl = str(item[4]) if len(item) >= 5 else f"STA{idx + 1}"
        else:
            raise TypeError(f"Unsupported polarity observation type: {type(item)}")

        if az_val is None or ih_val is None:
            raise ValueError(f"Missing azimuth or takeoff angle in observation {item}")

        if isinstance(raw_pol, str):
            pol_int = PhasePick.sign_from_char(raw_pol)
        else:
            pol_int = 1 if float(raw_pol) > 0 else (-1 if float(raw_pol) < 0 else 0)

        if pol_int == 0 or w_val <= 0.0:
            continue

        az_list.append(float(az_val) % 360.0)
        ih_list.append(float(ih_val))
        pol_list.append(float(pol_int))
        w_list.append(w_val)
        labels.append(lbl)

    if not pol_list:
        raise ValueError("At least one valid non-zero polarity observation is required")

    return (
        np.asarray(az_list, dtype=np.float64),
        np.asarray(ih_list, dtype=np.float64),
        np.asarray(pol_list, dtype=np.float64),
        np.asarray(w_list, dtype=np.float64),
        labels,
    )


def _evaluate_grid_batch(
    strikes: np.ndarray,
    dips: np.ndarray,
    rakes: np.ndarray,
    gamma: np.ndarray,
    pol: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate weighted polarity misfit and nodal margin over (G,) candidate mechanisms."""
    n_mat, d_mat = _fault_normal_and_slip_batch(strikes, dips, rakes)
    gn = n_mat @ gamma.T  # (G, N)
    gd = d_mat @ gamma.T  # (G, N)
    rad = 2.0 * gn * gd  # (G, N)

    sgn_rad = np.where(np.abs(rad) < 1e-9, 0.0, np.sign(rad))
    err = np.where(sgn_rad == 0.0, 0.5, np.maximum(0.0, -pol[None, :] * sgn_rad))

    sum_w = float(np.sum(weights))
    weighted_misfit = err @ weights  # (G,)
    # Margin away from nodal planes: positive when predictions agree with polarities
    signed_margin = (rad @ (weights * pol)) / sum_w
    abs_margin = np.abs(signed_margin)
    # Tie-breaker favors positive signed margin first, then largest |sum y_i R_i|
    score = weighted_misfit - 1e-6 * signed_margin - 1e-9 * abs_margin
    return weighted_misfit, signed_margin, score


def _solve_focal_grid_fallback(
    az_deg: np.ndarray,
    ih_deg: np.ndarray,
    pol: np.ndarray,
    weights: np.ndarray,
    grid_step_deg: float = 10.0,
    refine: bool = True,
) -> Dict[str, Any]:
    """Pure NumPy 3D grid search fallback when SKHASH is not selected or unavailable."""
    az_rad = np.radians(az_deg)
    ih_rad = np.radians(ih_deg)
    sih = np.sin(ih_rad)
    gamma = np.column_stack([sih * np.cos(az_rad), sih * np.sin(az_rad), np.cos(ih_rad)])

    step = max(2.0, min(45.0, float(grid_step_deg)))
    s_vals = np.arange(0.0, 360.0, step, dtype=np.float64)
    n_dip = max(2, int(round(90.0 / step)) + 1)
    d_vals = np.linspace(0.0, 90.0, n_dip, dtype=np.float64)
    r_vals = np.arange(-180.0, 180.0, step, dtype=np.float64)

    sg, dg, rg = np.meshgrid(s_vals, d_vals, r_vals, indexing="ij")
    s_flat = sg.ravel()
    d_flat = dg.ravel()
    r_flat = rg.ravel()

    w_misfit, _, score = _evaluate_grid_batch(s_flat, d_flat, r_flat, gamma, pol, weights)
    best_idx = int(np.argmin(score))
    best_s = float(s_flat[best_idx])
    best_d = float(d_flat[best_idx])
    best_r = float(r_flat[best_idx])
    best_score = float(score[best_idx])

    if refine:
        order = np.argsort(score)
        seeds: List[Tuple[float, float, float]] = []
        min_w_misfit = float(w_misfit[order[0]])
        for idx in order:
            if len(seeds) >= 8:
                break
            if float(w_misfit[idx]) > min_w_misfit + 0.5 * float(np.min(weights)) and len(seeds) >= 3:
                break
            cand = (float(s_flat[idx]), float(d_flat[idx]), float(r_flat[idx]))
            too_close = any(
                min(abs(cand[0] - sc[0]), 360.0 - abs(cand[0] - sc[0])) < step * 0.9
                and abs(cand[1] - sc[1]) < step * 0.9
                and min(abs(cand[2] - sc[2]), 360.0 - abs(cand[2] - sc[2])) < step * 0.9
                for sc in seeds
            )
            if not too_close:
                seeds.append(cand)

        stage_steps = [max(0.5, step / 4.0), max(0.2, step / 12.0), 0.1]
        for s0, d0, r0 in seeds:
            cs, cd, cr = s0, d0, r0
            for st_local in stage_steps:
                half = 3.0 * st_local
                ds_arr = np.linspace(cs - half, cs + half, 7, dtype=np.float64) % 360.0
                dd_arr = np.clip(np.linspace(cd - half, cd + half, 7, dtype=np.float64), 0.0, 90.0)
                dr_arr = ((np.linspace(cr - half, cr + half, 7, dtype=np.float64) + 180.0) % 360.0) - 180.0

                lsg, ldg, lrg = np.meshgrid(ds_arr, dd_arr, dr_arr, indexing="ij")
                lsf, ldf, lrf = lsg.ravel(), ldg.ravel(), lrg.ravel()
                _, _, l_score = _evaluate_grid_batch(lsf, ldf, lrf, gamma, pol, weights)
                li = int(np.argmin(l_score))
                cs, cd, cr = float(lsf[li]), float(ldf[li]), float(lrf[li])
                if float(l_score[li]) < best_score:
                    best_score = float(l_score[li])
                    best_s, best_d, best_r = cs, cd, cr

    return {
        "strike": float(best_s % 360.0),
        "dip": float(max(0.0, min(90.0, best_d))),
        "rake": _norm_rake(best_r),
        "quality": "D" if pol.size < 8 else "C",
        "fault_plane_uncertainty": float(step),
        "aux_plane_uncertainty": float(step),
        "prob_mech": 1.0,
        "stdr": 0.0,
        "n_acceptable": 1,
        "acceptable_planes": [],
        "solver": "Grid + Pyrocko" if is_pyrocko_available() else "Grid",
    }


def solve_focal_mechanism(
    polarities: Union[Sequence[Tuple[Any, ...]], Sequence[Dict[str, Any]]],
    grid_step_deg: float = 10.0,
    refine: bool = True,
    *,
    solver: str = "skhash",
    sp_ratios: Optional[Sequence[Dict[str, Any]]] = None,
    n_mc: int = 30,
    takeoff_unc_deg: float = 5.0,
    az_unc_deg: float = 5.0,
    mw: Optional[float] = None,
    scalar_moment: Optional[float] = None,
) -> Dict[str, Any]:
    """Invert P-wave first-motion polarities (+ optional S/P ratios) for focal mechanism & moment tensor.

    Uses USGS **SKHASH** (Python HASH) by default for focal mechanism inversion and
    **Pyrocko** ``MomentTensor`` for full 6-component moment tensor representation,
    nodal planes, and P/T/B principal axes.

    Parameters
    ----------
    polarities : sequence of (azimuth_deg, takeoff_angle_deg, polarity) tuples or dicts
        First-motion polarity observations (+1 compressional, -1 dilatational).
    grid_step_deg : float
        Grid search step in degrees (default 10.0; SKHASH uses <=5 deg when refine=True).
    refine : bool
        If True, use fine grid spacing (<=5 deg in SKHASH or multi-stage local refinement in Grid).
    solver : {"skhash", "grid"}
        Backend solver (default ``"skhash"`` when SKHASH is installed).
    sp_ratios : optional sequence of dicts
        Optional S/P amplitude ratios (``sp_ratio`` or ``log10_sp``) aligned with ``polarities``.
    n_mc : int
        Number of Monte Carlo ray-angle perturbation trials for HASH uncertainty (default 30).
    takeoff_unc_deg, az_unc_deg : float
        1-sigma takeoff and azimuth uncertainties in degrees for SKHASH Monte Carlo trials.
    mw, scalar_moment : float, optional
        Optional moment magnitude or scalar moment (N*m) to scale the Pyrocko MomentTensor.
    """
    az_deg, ih_deg, pol, weights, labels = _parse_polarity_observations(polarities)
    n_obs = int(pol.size)
    sum_w = float(np.sum(weights))

    use_skhash = str(solver or "skhash").strip().lower() != "grid" and is_skhash_available()
    if use_skhash:
        raw_sol = solve_focal_mechanism_skhash(
            az_deg,
            ih_deg,
            pol,
            weights,
            grid_step_deg=grid_step_deg,
            n_mc=n_mc,
            takeoff_unc_deg=takeoff_unc_deg,
            az_unc_deg=az_unc_deg,
            sp_ratios=sp_ratios,
            refine=refine,
        )
    else:
        raw_sol = _solve_focal_grid_fallback(
            az_deg,
            ih_deg,
            pol,
            weights,
            grid_step_deg=grid_step_deg,
            refine=refine,
        )

    best_s = float(raw_sol["strike"]) % 360.0
    best_d = float(max(0.0, min(90.0, raw_sol["dip"])))
    best_r = _norm_rake(float(raw_sol["rake"]))

    rad_pred = np.asarray(
        p_wave_radiation_pattern(best_s, best_d, best_r, ih_deg, az_deg),
        dtype=np.float64,
    )
    sgn_pred = np.where(np.abs(rad_pred) < 1e-9, 0, np.where(rad_pred > 0.0, 1, -1))
    err_arr = np.where(
        sgn_pred == 0,
        0.5,
        np.maximum(0.0, -pol * sgn_pred),
    )
    weighted_misfit = float(np.sum(weights * err_arr))
    misfit_ratio = float(weighted_misfit / sum_w) if sum_w > 0.0 else 0.0
    n_misfit = int(np.sum(sgn_pred != pol.astype(int)))
    abs_margin = float(abs(np.sum(weights * pol * rad_pred)) / sum_w) if sum_w > 0.0 else 0.0

    s2, d2, r2 = auxiliary_nodal_plane(best_s, best_d, best_r)
    axes = principal_axes(best_s, best_d, best_r)

    mt_dict: Optional[Dict[str, Any]] = None
    if is_pyrocko_available():
        mt_dict = moment_tensor_from_sdr(
            best_s,
            best_d,
            best_r,
            scalar_moment=scalar_moment,
            mw=mw,
        )

    station_matches: List[Dict[str, Any]] = []
    for idx in range(n_obs):
        obs_p = int(pol[idx])
        pred_r = float(rad_pred[idx])
        pred_p = int(sgn_pred[idx])
        station_matches.append(
            {
                "station": labels[idx],
                "azimuth": float(az_deg[idx]),
                "takeoff": float(ih_deg[idx]),
                "observed": obs_p,
                "predicted_rad": pred_r,
                "predicted_sign": pred_p,
                "weight": float(weights[idx]),
                "matched": bool(pred_p == obs_p),
            }
        )

    out: Dict[str, Any] = {
        "strike": best_s,
        "dip": best_d,
        "rake": best_r,
        "strike2": s2,
        "dip2": d2,
        "rake2": r2,
        "nodal_plane1": {"strike": best_s, "dip": best_d, "rake": best_r},
        "nodal_plane2": {"strike": s2, "dip": d2, "rake": r2},
        "auxiliary_plane": (s2, d2, r2),
        "axes": axes,
        "misfit_ratio": misfit_ratio,
        "weighted_misfit": weighted_misfit,
        "n_misfit": n_misfit,
        "n_obs": n_obs,
        "margin": abs_margin,
        "converged": bool(n_obs > 0),
        "station_matches": station_matches,
        "solver": raw_sol.get("solver", "SKHASH + Pyrocko"),
        "quality": raw_sol.get("quality", "D"),
        "fault_plane_uncertainty": float(raw_sol.get("fault_plane_uncertainty", 0.0)),
        "aux_plane_uncertainty": float(raw_sol.get("aux_plane_uncertainty", 0.0)),
        "prob_mech": float(raw_sol.get("prob_mech", 1.0)),
        "stdr": float(raw_sol.get("stdr", 0.0)),
        "n_acceptable": int(raw_sol.get("n_acceptable", 1)),
        "acceptable_planes": list(raw_sol.get("acceptable_planes", [])),
    }
    if mt_dict is not None:
        out["moment_tensor"] = mt_dict
        out["dc_pct"] = float(mt_dict["dc_pct"])
        out["clvd_pct"] = float(mt_dict["clvd_pct"])
        out["iso_pct"] = float(mt_dict["iso_pct"])
    return out

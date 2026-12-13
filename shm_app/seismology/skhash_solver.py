"""USGS SKHASH (Python HASH) focal mechanism solver wrapper.

Calls SKHASH's vectorized grid search, Monte Carlo ray-perturbation uncertainty
analysis, mechanism probability averaging, and HASH quality grading (A-D) in-memory
without requiring Fortran compilation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

try:
    from SKHASH.functions import fun as _skhash_fun  # type: ignore

    _HAS_SKHASH = True
except Exception:
    _skhash_fun = None
    _HAS_SKHASH = False


# Official SKHASH default quality criteria (Skoumal et al. / Hardebeck & Shearer 2002)
_DEFAULT_QUAL_CRITERIA: Dict[str, Any] = {
    "qual_letter": np.asarray(["A", "B", "C", "D"]),
    "probs": np.asarray([0.8, 0.6, 0.5, 0.0]),
    "var_avg": np.asarray([25.0, 35.0, 45.0, np.inf]),
    "mfrac": np.asarray([0.15, 0.20, 0.30, np.inf]),
    "stdr": np.asarray([0.5, 0.4, 0.3, 0.0]),
    "azimuthal_gap": 90.0,
    "takeoff_gap": 60.0,
    "num_p_pol": 8,
}

_DIR_COS_CACHE: Dict[Tuple[float, bool], Dict[str, Any]] = {}


def is_skhash_available() -> bool:
    """Return True if USGS SKHASH is importable."""
    return bool(_HAS_SKHASH and _skhash_fun is not None)


def _get_dir_cos_dict(dang: float, with_amp: bool) -> Dict[str, Any]:
    """Return cached SKHASH direction-cosine lookup tables for grid spacing ``dang``."""
    key = (round(float(dang), 3), bool(with_amp))
    if key in _DIR_COS_CACHE:
        return _DIR_COS_CACHE[key]
    p_dict = {
        "dang": float(dang),
        "ampfile": "sp_ratios" if with_amp else "",
        "min_amp": 0.0,
    }
    dc = _skhash_fun.dir_cos_setup(p_dict)
    _DIR_COS_CACHE[key] = dc
    return dc


def _eval_nominal_misfit(
    strikes: np.ndarray,
    dips: np.ndarray,
    rakes: np.ndarray,
    az_deg: np.ndarray,
    ih_down_deg: np.ndarray,
    pol: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate nominal weighted polarity misfit and radiation margin for candidate (s, d, r)."""
    sr = np.deg2rad(strikes)
    dr = np.deg2rad(dips)
    rr = np.deg2rad(rakes)

    n_x = -np.sin(dr) * np.sin(sr)
    n_y = np.sin(dr) * np.cos(sr)
    n_z = -np.cos(dr)
    d_x = np.cos(rr) * np.cos(sr) + np.cos(dr) * np.sin(rr) * np.sin(sr)
    d_y = np.cos(rr) * np.sin(sr) - np.cos(dr) * np.sin(rr) * np.cos(sr)
    d_z = -np.sin(rr) * np.sin(dr)

    az_r = np.deg2rad(az_deg)
    ih_r = np.deg2rad(ih_down_deg)
    gx = np.sin(ih_r) * np.cos(az_r)
    gy = np.sin(ih_r) * np.sin(az_r)
    gz = np.cos(ih_r)

    gn = n_x[:, None] * gx[None, :] + n_y[:, None] * gy[None, :] + n_z[:, None] * gz[None, :]
    gd = d_x[:, None] * gx[None, :] + d_y[:, None] * gy[None, :] + d_z[:, None] * gz[None, :]
    rad = 2.0 * gn * gd

    sgn_rad = np.where(np.abs(rad) < 1e-9, 0.0, np.sign(rad))
    err = np.where(sgn_rad == 0.0, 0.5, np.maximum(0.0, -pol[None, :] * sgn_rad))
    w_misfit = err @ weights
    margin = (rad @ (weights * pol)) / max(1e-12, float(np.sum(weights)))
    return w_misfit, margin


def solve_focal_mechanism_skhash(
    az_deg: np.ndarray,
    ih_deg: np.ndarray,
    pol: np.ndarray,
    weights: np.ndarray,
    *,
    grid_step_deg: float = 5.0,
    n_mc: int = 30,
    takeoff_unc_deg: float = 5.0,
    az_unc_deg: float = 5.0,
    sp_ratios: Optional[Sequence[Dict[str, Any]]] = None,
    cangle: float = 45.0,
    prob_max: float = 0.1,
    maxout: int = 500,
    refine: bool = True,
) -> Dict[str, Any]:
    """Run USGS SKHASH focal mechanism inversion on polarity (+ optional S/P) observations.

    Parameters
    ----------
    az_deg : np.ndarray
        Event-to-station azimuths in degrees clockwise from North.
    ih_deg : np.ndarray
        Takeoff angles in SHM/TauP convention (0=straight down, 90=horizontal, 180=straight up).
    pol : np.ndarray
        Polarity signs (+1.0 compressional, -1.0 dilatational).
    weights : np.ndarray
        Positive observation weights.
    """
    if not is_skhash_available():
        raise RuntimeError("SKHASH package is not installed")

    n_obs = int(pol.size)
    if n_obs == 0:
        raise ValueError("At least one polarity observation is required")

    # SKHASH uses takeoff angle from straight UP (0=up, 90=horizontal, 180=down),
    # whereas SHM/TauP uses angle from straight DOWN (0=down, 90=horizontal, 180=up).
    takeoff_sk_nom = 180.0 - np.clip(ih_deg.astype(np.float64), 0.0, 180.0)
    az_nom = np.mod(az_deg.astype(np.float64), 360.0)

    n_trials = max(1, int(n_mc))
    rng = np.random.default_rng(42)
    sr_azimuth = np.repeat(az_nom[:, None], n_trials, axis=1)
    takeoff_mc = np.repeat(takeoff_sk_nom[:, None], n_trials, axis=1)
    if n_trials > 1:
        if az_unc_deg > 0.0:
            sr_azimuth[:, 1:] = np.mod(
                sr_azimuth[:, 1:] + rng.normal(0.0, float(az_unc_deg), size=(n_obs, n_trials - 1)),
                360.0,
            )
        if takeoff_unc_deg > 0.0:
            takeoff_mc[:, 1:] = np.clip(
                takeoff_mc[:, 1:] + rng.normal(0.0, float(takeoff_unc_deg), size=(n_obs, n_trials - 1)),
                1e-6,
                180.0,
            )

    w_pos = np.where(weights > 0.0, weights, 1.0).astype(np.float64)
    p_pol = pol.astype(np.float64) * w_pos
    sum_w = float(np.sum(w_pos))
    min_w = float(np.min(w_pos))

    # Optional S/P amplitude ratios (log10(S/P)) aligned by index/station
    sp_amp = np.full(n_obs, np.nan, dtype=np.float64)
    has_sp = False
    if sp_ratios:
        for idx, item in enumerate(sp_ratios):
            if idx >= n_obs:
                break
            if "log10_sp" in item and item["log10_sp"] is not None:
                sp_amp[idx] = float(item["log10_sp"])
                has_sp = True
            elif "sp_ratio" in item and item["sp_ratio"] is not None and float(item["sp_ratio"]) > 0.0:
                sp_amp[idx] = float(np.log10(float(item["sp_ratio"])))
                has_sp = True

    if refine:
        dang = max(2.0, min(5.0, float(grid_step_deg)))
    else:
        dang = max(2.0, min(15.0, float(grid_step_deg)))

    dir_cos_dict = _get_dir_cos_dict(dang, has_sp)
    nspr = int(np.sum(np.isfinite(sp_amp)))
    qextra = max(nspr * 0.10, 0.15) if has_sp else 0.0
    qtotal = max(nspr * 0.20, 0.30) if has_sp else 0.0

    # Guard SKHASH's S/P ratio branch against plen==0 (ray vector collinear with grid b3)
    if has_sp:
        sr_azimuth_gs = np.mod(sr_azimuth + 0.00053, 360.0)
        takeoff_gs = np.clip(takeoff_mc + 0.00037, 1e-4, 179.999)
    else:
        sr_azimuth_gs = sr_azimuth
        takeoff_gs = takeoff_mc

    # Try standard HASH misfit tolerance first; widen if noisy/outlier data yields no solutions
    faultnorms_all = np.empty((3, 0), dtype=np.float64)
    faultslips_all = np.empty((3, 0), dtype=np.float64)
    for badfrac in (0.05, 0.15, 0.30, 0.55, 1.0):
        nextra = max(0.5 * min_w, sum_w * badfrac * 0.5)
        ntotal = max(min_w, sum_w * badfrac)
        fn_all, fs_all = _skhash_fun.focal_gridsearch(
            sr_azimuth_gs,
            takeoff_gs,
            p_pol,
            sp_amp,
            dir_cos_dict,
            nextra,
            ntotal,
            qextra,
            qtotal,
            int(maxout),
            int(dir_cos_dict["ncoor"]),
        )
        if fn_all.shape[1] > 0:
            faultnorms_all = fn_all
            faultslips_all = fs_all
            break

    if faultnorms_all.shape[1] == 0:
        raise RuntimeError("SKHASH grid search returned no acceptable focal mechanisms")

    mech_df = _skhash_fun.mech_probability(
        faultnorms_all,
        faultslips_all,
        float(cangle),
        float(prob_max),
        iterative_avg=False,
    )
    if isinstance(mech_df, int) or len(mech_df) == 0:
        # Fallback: retry with wider cangle=90 if solutions are bimodal/scattered
        mech_df = _skhash_fun.mech_probability(
            faultnorms_all,
            faultslips_all,
            90.0,
            0.0,
            iterative_avg=False,
        )

    mech_df, _, _ = _skhash_fun.mech_misfit(mech_df, az_nom, takeoff_sk_nom, p_pol, sp_amp)

    if n_obs >= 2:
        max_agap, max_pgap = _skhash_fun.determine_max_gap(az_nom, takeoff_sk_nom)
        max_agap_f = float(max_agap)
        max_pgap_f = float(max_pgap)
    else:
        max_agap_f, max_pgap_f = 360.0, 90.0

    mech_df["num_p_pol"] = int(np.sum(p_pol != 0))
    mech_df["num_sp_ratios"] = nspr
    mech_df["azimuthal_gap"] = max_agap_f
    mech_df["takeoff_gap"] = max_pgap_f
    mech_df = _skhash_fun.mech_quality(mech_df, _DEFAULT_QUAL_CRITERIA)

    top = mech_df.iloc[0]
    best_s = float(top["str_avg"]) % 360.0
    best_d = float(max(0.0, min(90.0, top["dip_avg"])))
    best_r = float(((top["rak_avg"] + 180.0) % 360.0) - 180.0)

    s_all, d_all, r_all = _skhash_fun.sdr_from_vector(faultnorms_all, faultslips_all)

    # Ensure nominal misfit of the reported preferred plane is never worse than
    # the best acceptable plane on the unperturbed ray geometry.
    avg_misfit, _ = _eval_nominal_misfit(
        np.array([best_s]),
        np.array([best_d]),
        np.array([best_r]),
        az_nom,
        ih_deg.astype(np.float64),
        pol.astype(np.float64),
        w_pos,
    )
    cand_misfit, cand_margin = _eval_nominal_misfit(
        s_all,
        d_all,
        r_all,
        az_nom,
        ih_deg.astype(np.float64),
        pol.astype(np.float64),
        w_pos,
    )
    min_cand_misfit = float(np.min(cand_misfit))
    if float(avg_misfit[0]) > min_cand_misfit + 1e-6:
        best_mask = cand_misfit <= (min_cand_misfit + 1e-6)
        sub_idx = np.where(best_mask)[0]
        # Among minimum-misfit planes, pick the one with highest nominal margin
        pick = int(sub_idx[int(np.argmax(cand_margin[sub_idx]))])
        best_s = float(s_all[pick]) % 360.0
        best_d = float(max(0.0, min(90.0, d_all[pick])))
        best_r = float(((r_all[pick] + 180.0) % 360.0) - 180.0)

    # Sample up to 35 acceptable planes for beachball uncertainty cloud display
    n_acc = int(len(s_all))
    if n_acc > 35:
        sample_idx = np.linspace(0, n_acc - 1, 35, dtype=int)
    else:
        sample_idx = np.arange(n_acc, dtype=int)
    acceptable_planes: List[Tuple[float, float, float]] = [
        (float(s_all[i] % 360.0), float(d_all[i]), float(((r_all[i] + 180.0) % 360.0) - 180.0))
        for i in sample_idx
    ]

    return {
        "strike": best_s,
        "dip": best_d,
        "rake": best_r,
        "quality": str(top["qual"]),
        "fault_plane_uncertainty": float(top["rms_diff"]),
        "aux_plane_uncertainty": float(top["rms_diff_aux"]),
        "prob_mech": float(top["prob"]),
        "stdr": float(top["stdr"]),
        "azimuthal_gap": max_agap_f,
        "takeoff_gap": max_pgap_f,
        "n_acceptable": n_acc,
        "acceptable_planes": acceptable_planes,
        "solver": "SKHASH + Pyrocko",
    }

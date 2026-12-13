"""Geodesic forward and inverse functions backed by ObsPy WGS84 geodetics."""

from __future__ import annotations

import math
from typing import Tuple
import warnings

from obspy.geodetics import degrees2kilometers, gps2dist_azimuth, kilometer2degrees

# WGS84 ellipsoid parameters matching ObsPy's gps2dist_azimuth
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_B = _WGS84_A * (1.0 - _WGS84_F)


def _normalize_lon(lon_deg: float) -> float:
    lon = ((float(lon_deg) + 180.0) % 360.0) - 180.0
    if lon <= -180.0:
        lon += 360.0
    return lon


def sphere_add(lat_deg: float, lon_deg: float, dist_deg: float, azim_deg: float) -> Tuple[float, float]:
    """Compute target ``(elat, elon)`` from starting ``(lat_deg, lon_deg)``,
    angular distance ``dist_deg``, and azimuth ``azim_deg`` on the WGS84 ellipsoid
    (Vincenty's direct formula, inverse of :func:`sphere_diff`).
    """
    lat1 = float(lat_deg)
    lon1 = float(lon_deg)
    d_deg = float(dist_deg)
    if abs(d_deg) < 1e-12:
        return max(-90.0, min(90.0, lat1)), _normalize_lon(lon1)

    s = float(degrees2kilometers(d_deg)) * 1000.0
    alpha1 = math.radians(float(azim_deg) % 360.0)
    phi1 = math.radians(lat1)

    sin_alpha1 = math.sin(alpha1)
    cos_alpha1 = math.cos(alpha1)

    tan_u1 = (1.0 - _WGS84_F) * math.tan(phi1)
    cos_u1 = 1.0 / math.sqrt(1.0 + tan_u1 * tan_u1)
    sin_u1 = tan_u1 * cos_u1

    sigma1 = math.atan2(tan_u1, cos_alpha1)
    sin_alpha = cos_u1 * sin_alpha1
    cos_sq_alpha = 1.0 - sin_alpha * sin_alpha
    u_sq = cos_sq_alpha * (_WGS84_A * _WGS84_A - _WGS84_B * _WGS84_B) / (_WGS84_B * _WGS84_B)

    big_a = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)))
    big_b = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)))

    sigma = s / (_WGS84_B * big_a)
    cos_2sigma_m = 0.0
    sin_sigma = 0.0
    cos_sigma = 0.0
    for _ in range(200):
        cos_2sigma_m = math.cos(2.0 * sigma1 + sigma)
        sin_sigma = math.sin(sigma)
        cos_sigma = math.cos(sigma)
        delta_sigma = big_b * sin_sigma * (
            cos_2sigma_m
            + (big_b / 4.0)
            * (
                cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                - (big_b / 6.0)
                * cos_2sigma_m
                * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)
            )
        )
        sigma_prev = sigma
        sigma = s / (_WGS84_B * big_a) + delta_sigma
        if abs(sigma - sigma_prev) <= 1e-12:
            break

    tmp = sin_u1 * sin_sigma - cos_u1 * cos_sigma * cos_alpha1
    phi2 = math.atan2(
        sin_u1 * cos_sigma + cos_u1 * sin_sigma * cos_alpha1,
        (1.0 - _WGS84_F) * math.sqrt(sin_alpha * sin_alpha + tmp * tmp),
    )
    lam = math.atan2(
        sin_sigma * sin_alpha1,
        cos_u1 * cos_sigma - sin_u1 * sin_sigma * cos_alpha1,
    )
    c_val = (_WGS84_F / 16.0) * cos_sq_alpha * (4.0 + _WGS84_F * (4.0 - 3.0 * cos_sq_alpha))
    l_diff = lam - (1.0 - c_val) * _WGS84_F * sin_alpha * (
        sigma + c_val * sin_sigma * (cos_2sigma_m + c_val * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m))
    )
    elat = max(-90.0, min(90.0, math.degrees(phi2)))
    elon = _normalize_lon(lon1 + math.degrees(l_diff))
    return elat, elon


def sphere_diff(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> Tuple[float, float, float]:
    """Compute ``(distance_deg, azim_1_to_2_deg, backazim_2_to_1_deg)`` on the WGS84 ellipsoid
    using :func:`obspy.geodetics.gps2dist_azimuth` and :func:`obspy.geodetics.kilometer2degrees`.
    """
    lat1 = float(lat1_deg)
    lon1 = float(lon1_deg)
    lat2 = float(lat2_deg)
    lon2 = float(lon2_deg)

    if abs(lat1 + lat2) < 1e-6 and abs(((lon1 - lon2) % 360.0) - 180.0) < 1e-6:
        return 180.0, 0.0, 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dist_m, az_12, az_21 = gps2dist_azimuth(lat1, lon1, lat2, lon2)

    if dist_m < 1e-3:
        return 0.0, 0.0, 0.0

    dist_deg = min(180.0, float(kilometer2degrees(dist_m / 1000.0)))
    if abs(lat1) >= 90.0 - 1e-9:
        az_12 = 180.0 if lat1 >= 0.0 else 0.0
    if abs(lat2) >= 90.0 - 1e-9:
        az_21 = 180.0 if lat2 >= 0.0 else 0.0

    return dist_deg, float(az_12) % 360.0, float(az_21) % 360.0

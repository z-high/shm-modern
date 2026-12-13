"""QuakeML 1.2 schema-compliant XML exporter and parser backed by ObsPy ``Catalog``."""

from __future__ import annotations

import io
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

from obspy import UTCDateTime, read_events
from obspy.core.event import (
    Arrival,
    Axis,
    Catalog,
    Comment,
    ConfidenceEllipsoid,
    CreationInfo,
    Event,
    EventDescription,
    FocalMechanism,
    Magnitude,
    MomentTensor,
    NodalPlane,
    NodalPlanes,
    Origin,
    OriginQuality,
    OriginUncertainty,
    Pick,
    PrincipalAxes,
    QuantityError,
    ResourceIdentifier,
    Tensor,
    WaveformStreamID,
)

from shm_app.core.models import AnalysisParamSet, PhasePick, Trace
from shm_app.core.time_utils import format_sh_time, parse_sh_time

QML_NS = "http://quakeml.org/xmlns/quakeml/1.2"
BED_NS = "http://quakeml.org/xmlns/bed/1.2"

_QUALITY_SIGMA_TABLE = [0.02, 0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 4.0, 8.0, 15.0]

_SHM_TO_QML_EVENT_TYPE = {
    "t": "earthquake",
    "r": "earthquake",
    "l": "earthquake",
    "n": "nuclear explosion",
    "b": "quarry blast",
    "m": "induced or triggered event",
}

_QML_TO_SHM_EVENT_TYPE = {
    "earthquake": "t",
    "nuclear explosion": "n",
    "quarry blast": "b",
    "explosion": "b",
    "induced or triggered event": "m",
    "mining explosion": "m",
    "rock burst": "m",
}


def _compute_az_gap(azimuths: Sequence[float]) -> Optional[float]:
    vals = sorted({float(a) % 360.0 for a in azimuths if a is not None and math.isfinite(a)})
    if len(vals) < 2:
        return 360.0 if len(vals) == 1 else None
    gaps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    gaps.append(360.0 - vals[-1] + vals[0])
    return float(max(gaps))


def _quality_to_sigma(quality: int) -> float:
    q = max(0, min(9, int(quality)))
    return _QUALITY_SIGMA_TABLE[q]


def _sigma_to_quality(sigma: Optional[float]) -> int:
    if sigma is None or sigma <= 0.0:
        return 2
    best_q = 2
    best_diff = float("inf")
    for q, val in enumerate(_QUALITY_SIGMA_TABLE):
        diff = abs(val - sigma)
        if diff < best_diff:
            best_diff = diff
            best_q = q
    return best_q


def export_quakeml(
    traces: Sequence[Trace],
    params: AnalysisParamSet,
    public_id_prefix: str = "smi:shm-modern",
    focal_mechanism: Optional[Dict[str, Any]] = None,
) -> str:
    """Export event, origin, uncertainty, picks, arrivals, magnitudes, and focal mechanism
    to a QuakeML 1.2 XML string via ``obspy.core.event.Catalog``.
    """
    ev_id_tag = str(params.event_id if params.event_id else 1)
    prefix = public_id_prefix.rstrip("/")

    origin_epoch: Optional[float] = None
    if params.origin:
        try:
            origin_epoch = parse_sh_time(params.origin)
        except ValueError:
            origin_epoch = None
    if origin_epoch is None:
        origin_epoch = UTCDateTime().timestamp

    depth_m = float(params.depth) * 1000.0
    d_depth_m = float(params.d_depth) * 1000.0 if params.d_depth > 0 else None
    cos_lat = max(0.05, abs(math.cos(math.radians(params.lat))))
    lat_err = float(params.d_lat) / 111.1949266 if params.d_lat > 0 else None
    lon_err = float(params.d_lon) / (111.1949266 * cos_lat) if params.d_lon > 0 else None

    az_list = [tr.azimuth for tr in traces if tr.picks and math.isfinite(tr.azimuth)]
    az_gap = _compute_az_gap(az_list)
    used_stations = {tr.station.upper() for tr in traces if tr.picks}
    n_picks = sum(len(tr.picks) for tr in traces)
    min_dist = min((tr.distance for tr in traces if tr.picks and tr.distance > 0), default=None)
    max_dist = max((tr.distance for tr in traces if tr.picks and tr.distance > 0), default=None)

    org_qual = OriginQuality(
        associated_phase_count=n_picks if n_picks > 0 else None,
        used_phase_count=n_picks if n_picks > 0 else None,
        associated_station_count=len(used_stations) if used_stations else None,
        used_station_count=len(used_stations) if used_stations else None,
        standard_error=float(params.rmse) if params.rmse > 0 else None,
        azimuthal_gap=az_gap,
        minimum_distance=float(min_dist) if min_dist is not None else None,
        maximum_distance=float(max_dist) if max_dist is not None else None,
    )

    org_unc: Optional[OriginUncertainty] = None
    if params.error_ellipse is not None:
        a_km, b_km, strike = params.error_ellipse
        org_unc = OriginUncertainty(
            preferred_description="confidence ellipsoid",
            max_horizontal_uncertainty=float(a_km) * 1000.0,
            min_horizontal_uncertainty=float(b_km) * 1000.0,
            azimuth_max_horizontal_uncertainty=float(strike) % 360.0,
            confidence_ellipsoid=ConfidenceEllipsoid(
                semi_major_axis_length=float(a_km) * 1000.0,
                semi_minor_axis_length=float(b_km) * 1000.0,
                semi_intermediate_axis_length=float(b_km) * 1000.0,
                major_axis_azimuth=float(strike) % 360.0,
                major_axis_plunge=0.0,
                major_axis_rotation=0.0,
            ),
        )
    elif params.d_lat > 0 or params.d_lon > 0:
        h_max_m = max(float(params.d_lat), float(params.d_lon)) * 1000.0
        h_min_m = min(float(params.d_lat), float(params.d_lon)) * 1000.0
        org_unc = OriginUncertainty(
            preferred_description="horizontal uncertainty",
            horizontal_uncertainty=h_max_m,
            max_horizontal_uncertainty=h_max_m,
            min_horizontal_uncertainty=h_min_m,
        )

    origin = Origin(
        resource_id=ResourceIdentifier(f"{prefix}/origin/{ev_id_tag}"),
        time=UTCDateTime(float(origin_epoch)),
        latitude=float(params.lat),
        latitude_errors=QuantityError(uncertainty=lat_err) if lat_err is not None else QuantityError(),
        longitude=float(params.lon),
        longitude_errors=QuantityError(uncertainty=lon_err) if lon_err is not None else QuantityError(),
        depth=depth_m,
        depth_errors=QuantityError(uncertainty=d_depth_m) if d_depth_m is not None else QuantityError(),
        depth_type="from location" if params.depth_type == 3 else "operator assigned",
        evaluation_mode="manual",
        quality=org_qual,
        origin_uncertainty=org_unc,
        creation_info=CreationInfo(author=params.source or "SHM"),
    )

    obs_picks: List[Pick] = []
    pick_counter = 0
    for tr in traces:
        net = (tr.network or "XX").strip() or "XX"
        sta = (tr.station or "STAT").strip() or "STAT"
        loc = (tr.locid or "").strip()
        cha = tr.channel3
        for pk in tr.picks:
            pick_counter += 1
            pk_id = ResourceIdentifier(f"{prefix}/pick/{ev_id_tag}/{pick_counter}")
            try:
                pk_ep = parse_sh_time(pk.onset)
            except ValueError:
                pk_ep = origin_epoch
            pol = "positive" if pk.sign > 0 else ("negative" if pk.sign < 0 else "undecidable")
            onset_type = "impulsive" if pk.spec == "i" else "emergent"
            eval_mode = "automatic" if pk.source == "a" else "manual"
            sigma = _quality_to_sigma(pk.quality)
            obs_picks.append(
                Pick(
                    resource_id=pk_id,
                    time=UTCDateTime(float(pk_ep)),
                    time_errors=QuantityError(uncertainty=sigma),
                    waveform_id=WaveformStreamID(network_code=net, station_code=sta, location_code=loc, channel_code=cha),
                    phase_hint=pk.name,
                    polarity=pol,
                    onset=onset_type,
                    evaluation_mode=eval_mode,
                )
            )
            res_val = pk.resid
            if res_val == 0.0 and params.residuals and sta.upper() in params.residuals:
                res_val = float(params.residuals[sta.upper()])
            origin.arrivals.append(
                Arrival(
                    resource_id=ResourceIdentifier(f"{prefix}/arrival/{ev_id_tag}/{pick_counter}"),
                    pick_id=pk_id,
                    phase=pk.name,
                    azimuth=float(tr.azimuth) % 360.0 if math.isfinite(tr.azimuth) else None,
                    distance=float(tr.distance) if tr.distance > 0 else None,
                    time_residual=float(res_val),
                    time_weight=min(1.0, max(0.0, float(pk.weight) / 4.0)),
                )
            )

    mags: List[Magnitude] = []
    pref_mag_id: Optional[ResourceIdentifier] = None
    mag_specs = [
        ("Mw", params.mag_mw, 0.0),
        ("mb", params.mag_mb, params.d_mb),
        ("MS", params.mag_ms, params.d_ms),
        ("ML", params.mag_ml, params.d_ml),
        ("mB", params.mag_mbb, params.d_mbb),
    ]
    for m_type, m_val, m_err in mag_specs:
        if m_val is None or m_val == 0.0 or not math.isfinite(m_val):
            continue
        mid = ResourceIdentifier(f"{prefix}/magnitude/{ev_id_tag}/{m_type}")
        if pref_mag_id is None:
            pref_mag_id = mid
        mags.append(
            Magnitude(
                resource_id=mid,
                mag=float(m_val),
                mag_errors=QuantityError(uncertainty=float(m_err)) if m_err > 0 else QuantityError(),
                magnitude_type=m_type,
                origin_id=origin.resource_id,
                station_count=int(params.mags_count) if params.mags_count > 0 else None,
            )
        )

    fms: List[FocalMechanism] = []
    pref_fm_id: Optional[ResourceIdentifier] = None
    if focal_mechanism:
        np1_dict = focal_mechanism.get("nodal_plane1") or {
            "strike": focal_mechanism.get("strike", focal_mechanism.get("strike1", 0.0)),
            "dip": focal_mechanism.get("dip", focal_mechanism.get("dip1", 45.0)),
            "rake": focal_mechanism.get("rake", focal_mechanism.get("rake1", 0.0)),
        }
        np2_dict = focal_mechanism.get("nodal_plane2")
        if np2_dict is None and "strike2" in focal_mechanism:
            np2_dict = {
                "strike": focal_mechanism["strike2"],
                "dip": focal_mechanism["dip2"],
                "rake": focal_mechanism["rake2"],
            }
        np1 = NodalPlane(
            strike=float(np1_dict["strike"]) % 360.0,
            dip=float(np1_dict["dip"]),
            rake=float(np1_dict["rake"]),
        )
        np2 = (
            NodalPlane(
                strike=float(np2_dict["strike"]) % 360.0,
                dip=float(np2_dict["dip"]),
                rake=float(np2_dict["rake"]),
            )
            if np2_dict is not None
            else None
        )
        fm_id = ResourceIdentifier(f"{prefix}/focalMechanism/{ev_id_tag}")
        pref_fm_id = fm_id
        obspy_pa: Optional[PrincipalAxes] = None
        axes_d = focal_mechanism.get("axes")
        if isinstance(axes_d, dict) and all(k in axes_d for k in ("T", "P", "B")):
            obspy_pa = PrincipalAxes(
                t_axis=Axis(azimuth=float(axes_d["T"][0]) % 360.0, plunge=float(axes_d["T"][1]), length=1.0),
                p_axis=Axis(azimuth=float(axes_d["P"][0]) % 360.0, plunge=float(axes_d["P"][1]), length=1.0),
                n_axis=Axis(azimuth=float(axes_d["B"][0]) % 360.0, plunge=float(axes_d["B"][1]), length=1.0),
            )
        obspy_mt: Optional[MomentTensor] = None
        mt_d = focal_mechanism.get("moment_tensor") or focal_mechanism.get("momentTensor")
        if isinstance(mt_d, dict):
            mu = mt_d.get("m_use") if isinstance(mt_d.get("m_use"), dict) else mt_d
            if all(k in mu for k in ("mrr", "mtt", "mpp", "mrt", "mrp", "mtp")):
                obspy_mt = MomentTensor(
                    derived_origin_id=origin.resource_id,
                    scalar_moment=float(mt_d["scalar_moment"]) if mt_d.get("scalar_moment") else None,
                    double_couple=float(mt_d["dc_pct"]) / 100.0 if "dc_pct" in mt_d else None,
                    clvd=float(mt_d["clvd_pct"]) / 100.0 if "clvd_pct" in mt_d else None,
                    iso=float(mt_d["iso_pct"]) / 100.0 if "iso_pct" in mt_d else None,
                    tensor=Tensor(
                        m_rr=float(mu["mrr"]),
                        m_tt=float(mu["mtt"]),
                        m_pp=float(mu["mpp"]),
                        m_rt=float(mu["mrt"]),
                        m_rp=float(mu["mrp"]),
                        m_tp=float(mu["mtp"]),
                    ),
                )
        fms.append(
            FocalMechanism(
                resource_id=fm_id,
                triggering_origin_id=origin.resource_id,
                nodal_planes=NodalPlanes(nodal_plane_1=np1, nodal_plane_2=np2),
                principal_axes=obspy_pa,
                moment_tensor=obspy_mt,
            )
        )

    ev = Event(
        resource_id=ResourceIdentifier(f"{prefix}/event/{ev_id_tag}"),
        event_type=_SHM_TO_QML_EVENT_TYPE.get((params.event_type or "t").lower(), "earthquake"),
        origins=[origin],
        magnitudes=mags,
        picks=obs_picks,
        focal_mechanisms=fms,
        preferred_origin_id=origin.resource_id,
        preferred_magnitude_id=pref_mag_id,
        preferred_focal_mechanism_id=pref_fm_id,
    )
    if params.region_name:
        ev.event_descriptions.append(EventDescription(text=params.region_name, type="region name"))
    if params.comment:
        ev.comments.append(Comment(text=params.comment))

    cat = Catalog(
        events=[ev],
        resource_id=ResourceIdentifier(f"{prefix}/catalog/{ev_id_tag}"),
        creation_info=CreationInfo(author=params.source or "SHM-Modern"),
    )
    buf = io.BytesIO()
    cat.write(buf, format="QUAKEML")
    return buf.getvalue().decode("utf-8")


def write_quakeml(
    filepath: str,
    traces: Sequence[Trace],
    params: AnalysisParamSet,
    public_id_prefix: str = "smi:shm-modern",
    focal_mechanism: Optional[Dict[str, Any]] = None,
) -> None:
    """Write QuakeML 1.2 XML file to filepath."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    xml_str = export_quakeml(traces, params, public_id_prefix=public_id_prefix, focal_mechanism=focal_mechanism)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(xml_str)


def parse_quakeml(xml_text_or_path: str) -> Dict[str, Any]:
    """Parse a QuakeML 1.0/1.2 XML string or file path via ``obspy.read_events``."""
    stripped = xml_text_or_path.lstrip()
    if stripped.startswith("<"):
        raw_bytes = xml_text_or_path.encode("utf-8")
    else:
        if not os.path.isfile(xml_text_or_path):
            raise FileNotFoundError(f"QuakeML file not found: {xml_text_or_path}")
        with open(xml_text_or_path, "rb") as fh:
            raw_bytes = fh.read()

    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid QuakeML XML: {exc}") from exc

    header_txt = raw_bytes[:600].decode("utf-8", errors="ignore")
    schema_version = "1.0" if ("quakeml/1.0" in header_txt or "bed/1.0" in header_txt or "1.0" in root.tag) else "1.2"
    if not any(ch.tag.endswith("eventParameters") for ch in root):
        raise ValueError("Missing eventParameters element in QuakeML document")

    try:
        cat = read_events(io.BytesIO(raw_bytes), format="QUAKEML")
    except Exception as exc:
        raise ValueError(f"Invalid QuakeML XML: {exc}") from exc

    events_out: List[Dict[str, Any]] = []
    first_origin: Dict[str, Any] = {}
    first_mags: List[Dict[str, Any]] = []
    first_picks: List[Dict[str, Any]] = []
    first_arrivals: List[Dict[str, Any]] = []
    first_fms: List[Dict[str, Any]] = []
    params = AnalysisParamSet()
    phase_picks: List[PhasePick] = []

    for ev_idx, ev in enumerate(cat.events):
        ev_dict: Dict[str, Any] = {
            "publicID": str(ev.resource_id.id) if ev.resource_id else "",
            "type": ev.event_type or "earthquake",
            "origins": [],
            "magnitudes": [],
            "picks": [],
            "focal_mechanisms": [],
        }

        pref_org_id = str(ev.preferred_origin_id.id) if ev.preferred_origin_id else ""
        chosen_org = None
        for org in ev.origins:
            lat = float(org.latitude) if org.latitude is not None else 0.0
            lon = float(org.longitude) if org.longitude is not None else 0.0
            depth_raw = float(org.depth) if org.depth is not None else 0.0
            depth_km = depth_raw if schema_version == "1.0" and depth_raw < 1000.0 else depth_raw / 1000.0

            d_depth_raw = float(org.depth_errors.uncertainty) if org.depth_errors and org.depth_errors.uncertainty is not None else 0.0
            d_depth_km = d_depth_raw if schema_version == "1.0" and d_depth_raw < 1000.0 else d_depth_raw / 1000.0

            lat_err_deg = float(org.latitude_errors.uncertainty) if org.latitude_errors and org.latitude_errors.uncertainty is not None else 0.0
            lon_err_deg = float(org.longitude_errors.uncertainty) if org.longitude_errors and org.longitude_errors.uncertainty is not None else 0.0
            d_lat_km = lat_err_deg * 111.1949266
            d_lon_km = lon_err_deg * 111.1949266 * max(0.05, abs(math.cos(math.radians(lat))))

            qual_dict: Dict[str, Any] = {}
            if org.quality is not None:
                if org.quality.standard_error is not None:
                    qual_dict["standardError"] = float(org.quality.standard_error)
                if org.quality.azimuthal_gap is not None:
                    qual_dict["azimuthalGap"] = float(org.quality.azimuthal_gap)

            ell: Optional[Tuple[float, float, float]] = None
            if org.origin_uncertainty is not None:
                ou = org.origin_uncertainty
                max_h = ou.max_horizontal_uncertainty
                min_h = ou.min_horizontal_uncertainty
                az_h = ou.azimuth_max_horizontal_uncertainty
                if max_h is not None and min_h is not None:
                    ell = (float(max_h) / 1000.0, float(min_h) / 1000.0, float(az_h or 0.0))
                elif ou.confidence_ellipsoid is not None:
                    ce = ou.confidence_ellipsoid
                    if ce.semi_major_axis_length is not None and ce.semi_minor_axis_length is not None:
                        ell = (
                            float(ce.semi_major_axis_length) / 1000.0,
                            float(ce.semi_minor_axis_length) / 1000.0,
                            float(ce.major_axis_azimuth or 0.0),
                        )

            arrs_out: List[Dict[str, Any]] = []
            for arr in org.arrivals:
                arrs_out.append(
                    {
                        "pick_id": str(arr.pick_id.id) if arr.pick_id else "",
                        "phase": arr.phase or "P",
                        "azimuth": float(arr.azimuth) if arr.azimuth is not None else 0.0,
                        "distance": float(arr.distance) if arr.distance is not None else 0.0,
                        "time_residual": float(arr.time_residual) if arr.time_residual is not None else 0.0,
                        "time_weight": float(arr.time_weight) if arr.time_weight is not None else 1.0,
                    }
                )

            org_dict = {
                "publicID": str(org.resource_id.id) if org.resource_id else "",
                "time": org.time.isoformat() if org.time is not None else "",
                "time_epoch": float(org.time.timestamp) if org.time is not None else None,
                "latitude": lat,
                "longitude": lon,
                "depth_km": depth_km,
                "d_depth_km": d_depth_km,
                "d_lat_km": d_lat_km,
                "d_lon_km": d_lon_km,
                "error_ellipse": ell,
                "quality": qual_dict,
                "arrivals": arrs_out,
            }
            ev_dict["origins"].append(org_dict)
            if chosen_org is None or (pref_org_id and org_dict["publicID"] == pref_org_id):
                chosen_org = org_dict

        for mag in ev.magnitudes:
            ev_dict["magnitudes"].append(
                {
                    "type": mag.magnitude_type or "",
                    "mag": float(mag.mag) if mag.mag is not None else 0.0,
                    "uncertainty": float(mag.mag_errors.uncertainty) if mag.mag_errors and mag.mag_errors.uncertainty is not None else 0.0,
                }
            )

        pick_by_id: Dict[str, Dict[str, Any]] = {}
        for pk in ev.picks:
            wf = pk.waveform_id
            pk_dict = {
                "publicID": str(pk.resource_id.id) if pk.resource_id else "",
                "time": pk.time.isoformat() if pk.time is not None else "",
                "time_epoch": float(pk.time.timestamp) if pk.time is not None else None,
                "sigma_t": float(pk.time_errors.uncertainty) if pk.time_errors and pk.time_errors.uncertainty is not None else None,
                "network": (wf.network_code or "") if wf else "",
                "station": (wf.station_code or "") if wf else "",
                "location": (wf.location_code or "") if wf else "",
                "channel": (wf.channel_code or "") if wf else "",
                "phase": pk.phase_hint or "P",
                "polarity": pk.polarity or "undecidable",
                "onset": pk.onset or "emergent",
                "evaluation_mode": pk.evaluation_mode or "manual",
            }
            ev_dict["picks"].append(pk_dict)
            if pk_dict["publicID"]:
                pick_by_id[pk_dict["publicID"]] = pk_dict

        for fm in ev.focal_mechanisms:
            fm_entry: Dict[str, Any] = {}
            if fm.nodal_planes is not None:
                if fm.nodal_planes.nodal_plane_1 is not None:
                    np1 = fm.nodal_planes.nodal_plane_1
                    fm_entry["nodalPlane1"] = {
                        "strike": float(np1.strike or 0.0),
                        "dip": float(np1.dip or 0.0),
                        "rake": float(np1.rake or 0.0),
                    }
                if fm.nodal_planes.nodal_plane_2 is not None:
                    np2 = fm.nodal_planes.nodal_plane_2
                    fm_entry["nodalPlane2"] = {
                        "strike": float(np2.strike or 0.0),
                        "dip": float(np2.dip or 0.0),
                        "rake": float(np2.rake or 0.0),
                    }
            if fm.moment_tensor is not None:
                mt_obj = fm.moment_tensor
                mt_entry: Dict[str, Any] = {}
                if mt_obj.scalar_moment is not None:
                    mt_entry["scalar_moment"] = float(mt_obj.scalar_moment)
                if mt_obj.double_couple is not None:
                    mt_entry["dc_pct"] = float(mt_obj.double_couple) * 100.0
                if mt_obj.clvd is not None:
                    mt_entry["clvd_pct"] = float(mt_obj.clvd) * 100.0
                if mt_obj.iso is not None:
                    mt_entry["iso_pct"] = float(mt_obj.iso) * 100.0
                if mt_obj.tensor is not None:
                    t_obj = mt_obj.tensor
                    mt_entry["m_use"] = {
                        "mrr": float(t_obj.m_rr or 0.0),
                        "mtt": float(t_obj.m_tt or 0.0),
                        "mpp": float(t_obj.m_pp or 0.0),
                        "mrt": float(t_obj.m_rt or 0.0),
                        "mrp": float(t_obj.m_rp or 0.0),
                        "mtp": float(t_obj.m_tp or 0.0),
                    }
                fm_entry["momentTensor"] = mt_entry
            ev_dict["focal_mechanisms"].append(fm_entry)

        events_out.append(ev_dict)

        if ev_idx == 0:
            first_origin = chosen_org or {}
            first_mags = ev_dict["magnitudes"]
            first_picks = ev_dict["picks"]
            first_arrivals = first_origin.get("arrivals", []) if first_origin else []
            first_fms = ev_dict["focal_mechanisms"]

            params.lat = float(first_origin.get("latitude", 0.0))
            params.lon = float(first_origin.get("longitude", 0.0))
            params.depth = float(first_origin.get("depth_km", 33.0))
            params.d_depth = float(first_origin.get("d_depth_km", 0.0))
            params.d_lat = float(first_origin.get("d_lat_km", 0.0))
            params.d_lon = float(first_origin.get("d_lon_km", 0.0))
            params.error_ellipse = first_origin.get("error_ellipse")
            params.event_type = _QML_TO_SHM_EVENT_TYPE.get(ev_dict["type"].lower(), "t")
            if first_origin.get("time_epoch") is not None:
                params.origin = format_sh_time(first_origin["time_epoch"])
            if ev.event_descriptions:
                params.region_name = ev.event_descriptions[0].text or ""
            qual_d = first_origin.get("quality", {})
            if "standardError" in qual_d:
                params.rmse = float(qual_d["standardError"])

            for m_d in first_mags:
                mt = m_d["type"].upper()
                if mt == "MW":
                    params.mag_mw = m_d["mag"]
                elif mt == "MB":
                    params.mag_mb = m_d["mag"]
                    params.d_mb = m_d["uncertainty"]
                elif mt == "MS":
                    params.mag_ms = m_d["mag"]
                    params.d_ms = m_d["uncertainty"]
                elif mt == "ML":
                    params.mag_ml = m_d["mag"]
                    params.d_ml = m_d["uncertainty"]

            arr_by_pid = {a["pick_id"]: a for a in first_arrivals if a.get("pick_id")}
            for pk_d in first_picks:
                arr_d = arr_by_pid.get(pk_d["publicID"], {})
                sign = 1 if pk_d["polarity"] == "positive" else (-1 if pk_d["polarity"] == "negative" else 0)
                spec = "i" if pk_d["onset"] == "impulsive" else "e"
                src = "a" if pk_d["evaluation_mode"] == "automatic" else "m"
                q = _sigma_to_quality(pk_d["sigma_t"])
                onset_str = format_sh_time(pk_d["time_epoch"]) if pk_d["time_epoch"] is not None else ""
                phase_picks.append(
                    PhasePick(
                        name=arr_d.get("phase") or pk_d["phase"],
                        onset=onset_str,
                        spec=spec,
                        sign=sign,
                        source=src,
                        quality=q,
                        weight=max(0, min(4, int(round(arr_d.get("time_weight", 0.5) * 4.0)))),
                        resid=float(arr_d.get("time_residual", 0.0)),
                        station=pk_d["station"],
                        comp=pk_d["channel"][-1:] if pk_d["channel"] else "Z",
                    )
                )

    return {
        "schema_version": schema_version,
        "events": events_out,
        "origin": first_origin,
        "magnitudes": first_mags,
        "picks": first_picks,
        "arrivals": first_arrivals,
        "focal_mechanisms": first_fms,
        "params": params,
        "phase_picks": phase_picks,
    }

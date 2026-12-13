"""Geographic circular-domain FDSN Mass Download discovery, filtering, and orchestration."""

from __future__ import annotations

import fnmatch
import re
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import urllib.parse

from shm_app.core.config_station import SHMConfig, get_config
from shm_app.core.models import StationInfo
from shm_app.io.stationxml import (
    StationXMLChannel,
    StationXMLSensitivity,
    parse_iso_epoch,
)
from shm_app.plugins.fdsn_models import (
    BGR_FDSN_DATASELECT_URL,
    DEFAULT_CHANNEL_PRIORITIES,
    DEFAULT_DOWNLOAD_DIR,
    DEFAULT_TIMEOUT_S,
    DEG_TO_KM,
    EIDA_ROUTING_URL,
    FDSN_PROVIDERS,
    BGRFetchSummary,
    DiscoveredStation,
    HttpOpener,
    MassDiscoveryResult,
    MassDownloadSpec,
    StationDownloadResult,
    StationFetchTarget,
    _safe_float,
    build_station_query_url,
    dataselect_to_station_url,
    format_fdsn_time,
    parse_time_input,
    station_to_dataselect_url,
)
from shm_app.seismology.geodesy import sphere_diff


def _resolve_http_opener(opener: Optional[HttpOpener]) -> HttpOpener:
    if opener is not None:
        return opener
    from shm_app.plugins import bgr_fetch

    return bgr_fetch._default_http_open


def parse_fdsn_station_text(text: str) -> List[DiscoveredStation]:
    """Parse FDSNWS station/1/query format=text lines into unique sorted DiscoveredStation entries."""
    by_code: Dict[str, DiscoveredStation] = {}
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("|")
        if len(parts) < 2:
            continue
        net = parts[0].strip().upper()
        sta = parts[1].strip().upper()
        if not sta:
            continue
        lat = _safe_float(parts[2], 0.0) if len(parts) > 2 else 0.0
        lon = _safe_float(parts[3], 0.0) if len(parts) > 3 else 0.0
        elev = _safe_float(parts[4], 0.0) if len(parts) > 4 else 0.0
        site_name = parts[5].strip() if len(parts) > 5 else ""
        if sta not in by_code:
            by_code[sta] = DiscoveredStation(
                network=net,
                station=sta,
                lat=lat,
                lon=lon,
                elevation=elev,
                site_name=site_name,
            )
    return [by_code[k] for k in sorted(by_code.keys())]


def parse_fdsn_channel_text(
    text: str,
    *,
    dataselect_url: str = "",
    station_url: str = "",
    provider: str = "",
    center_lat: Optional[float] = None,
    center_lon: Optional[float] = None,
    config: Optional[SHMConfig] = None,
) -> Tuple[List[DiscoveredStation], List[StationXMLChannel]]:
    """Parse FDSNWS station/1/query text (level=channel or level=station) into stations & channel metadata."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return [], []

    header_line = next((ln for ln in lines if ln.startswith("#")), "")
    is_channel_level = "channel" in header_line.lower() and "scale" in header_line.lower()
    if not header_line:
        first_data = next((ln for ln in lines if not ln.startswith("#")), "")
        is_channel_level = len(first_data.split("|")) >= 11

    if not is_channel_level:
        base_items = parse_fdsn_station_text(text)
        out_sta: List[DiscoveredStation] = []
        for it in base_items:
            d_deg, d_km, az_deg = 0.0, 0.0, 0.0
            if center_lat is not None and center_lon is not None and (abs(it.lat) > 1e-9 or abs(it.lon) > 1e-9):
                d_deg, _baz, az_deg = sphere_diff(it.lat, it.lon, center_lat, center_lon)
                d_km = d_deg * DEG_TO_KM
            site = it.site_name
            if not site and config is not None and it.station in config.stations:
                site = config.stations[it.station].name
            out_sta.append(
                DiscoveredStation(
                    network=it.network,
                    station=it.station,
                    lat=it.lat,
                    lon=it.lon,
                    elevation=it.elevation,
                    site_name=site,
                    location="*",
                    channels=(),
                    dataselect_url=dataselect_url,
                    station_url=station_url or dataselect_to_station_url(dataselect_url),
                    provider=provider,
                    distance_deg=d_deg,
                    distance_km=d_km,
                    azimuth_deg=az_deg,
                )
            )
        return out_sta, []

    grouped: Dict[Tuple[str, str], Dict[str, object]] = {}
    sxml_channels: List[StationXMLChannel] = []
    seen_ch_keys: Set[Tuple[str, str, str, str, str, str]] = set()

    for ln in lines:
        if ln.startswith("#"):
            continue
        parts = ln.split("|")
        if len(parts) < 6:
            continue
        net = parts[0].strip().upper()
        sta = parts[1].strip().upper()
        loc = parts[2].strip()
        cha = parts[3].strip().upper()
        if not net or not sta or not cha:
            continue
        lat = _safe_float(parts[4], 0.0) if len(parts) > 4 else 0.0
        lon = _safe_float(parts[5], 0.0) if len(parts) > 5 else 0.0
        elev = _safe_float(parts[6], 0.0) if len(parts) > 6 else 0.0
        depth = _safe_float(parts[7], 0.0) if len(parts) > 7 else 0.0
        azimuth = _safe_float(parts[8], 0.0) if len(parts) > 8 else 0.0
        dip = _safe_float(parts[9], 0.0) if len(parts) > 9 else 0.0
        sensor_desc = parts[10].strip() if len(parts) > 10 else ""
        scale = _safe_float(parts[11], 0.0) if len(parts) > 11 else 0.0
        scale_freq = _safe_float(parts[12], 1.0) if len(parts) > 12 else 1.0
        scale_units = parts[13].strip() if len(parts) > 13 else ""
        sample_rate = _safe_float(parts[14], 0.0) if len(parts) > 14 else 0.0
        start_date = parts[15].strip() if len(parts) > 15 else ""
        end_date = parts[16].strip() if len(parts) > 16 else ""

        sens_obj: Optional[StationXMLSensitivity] = None
        if scale > 0.0:
            sens_obj = StationXMLSensitivity(
                value=scale,
                frequency=scale_freq if scale_freq > 0.0 else 1.0,
                input_units=scale_units or "M/S",
                output_units="COUNTS",
            )

        ch_key = (net, sta, loc, cha, start_date, end_date)
        if ch_key not in seen_ch_keys:
            seen_ch_keys.add(ch_key)
            sxml_channels.append(
                StationXMLChannel(
                    network=net,
                    station=sta,
                    location=loc,
                    code=cha,
                    latitude=lat,
                    longitude=lon,
                    elevation=elev,
                    depth=depth,
                    azimuth=azimuth,
                    dip=dip,
                    sample_rate=sample_rate if sample_rate > 0.0 else 20.0,
                    start_date=start_date,
                    end_date=end_date,
                    start_epoch=parse_iso_epoch(start_date),
                    end_epoch=parse_iso_epoch(end_date),
                    sensor_description=sensor_desc,
                    instrument_sensitivity=sens_obj,
                )
            )

        key = (net, sta)
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "lat": lat,
                "lon": lon,
                "elev": elev,
                "sensor": sensor_desc,
                "sample_rate": sample_rate,
                "has_sens": scale > 0.0,
                "loc_chans": {},
            }
            grouped[key] = entry
        else:
            if not entry["sensor"] and sensor_desc:
                entry["sensor"] = sensor_desc
            if sample_rate > float(entry["sample_rate"]):
                entry["sample_rate"] = sample_rate
            if scale > 0.0:
                entry["has_sens"] = True
        loc_map: Dict[str, Set[str]] = entry["loc_chans"]  # type: ignore[assignment]
        loc_map.setdefault(loc, set()).add(cha)

    out_stations: List[DiscoveredStation] = []
    for (net, sta), entry in sorted(grouped.items()):
        lat = float(entry["lat"])  # type: ignore[arg-type]
        lon = float(entry["lon"])  # type: ignore[arg-type]
        elev = float(entry["elev"])  # type: ignore[arg-type]
        d_deg, d_km, az_deg = 0.0, 0.0, 0.0
        if center_lat is not None and center_lon is not None and (abs(lat) > 1e-9 or abs(lon) > 1e-9):
            d_deg, _baz, az_deg = sphere_diff(lat, lon, center_lat, center_lon)
            d_km = d_deg * DEG_TO_KM
        loc_map = entry["loc_chans"]  # type: ignore[assignment]
        all_chans = sorted({c for chs in loc_map.values() for c in chs})
        locs = sorted(loc_map.keys())
        loc_val = locs[0] if len(locs) == 1 else "*"
        if loc_val == "":
            loc_val = "--"
        site_name = ""
        if config is not None and sta in config.stations:
            st_info = config.stations[sta]
            if st_info.name and st_info.name.upper() != sta:
                site_name = st_info.name
        out_stations.append(
            DiscoveredStation(
                network=net,
                station=sta,
                lat=lat,
                lon=lon,
                elevation=elev,
                site_name=site_name,
                location=loc_val,
                channels=tuple(all_chans),
                dataselect_url=dataselect_url,
                station_url=station_url or dataselect_to_station_url(dataselect_url),
                provider=provider,
                distance_deg=d_deg,
                distance_km=d_km,
                azimuth_deg=az_deg,
                sample_rate=float(entry["sample_rate"]),  # type: ignore[arg-type]
                sensor_description=str(entry["sensor"]),
                has_sensitivity=bool(entry["has_sens"]),
            )
        )
    return out_stations, sxml_channels


def register_discovered_metadata(
    config: Optional[SHMConfig],
    stations: Sequence[DiscoveredStation],
    channels: Sequence[StationXMLChannel] = (),
) -> None:
    """Register discovered station coordinates and channel sensitivities into SHMConfig in-memory."""
    if config is None:
        return
    for item in stations:
        if abs(item.lat) <= 1e-9 and abs(item.lon) <= 1e-9:
            continue
        existing = config.stations.get(item.station)
        if existing is None:
            config.stations[item.station] = StationInfo(
                code=item.station,
                lat=item.lat,
                lon=item.lon,
                elevation=item.elevation,
                name=item.site_name or item.station,
                instrument=item.sensor_description or "STS-2",
            )
        else:
            if abs(existing.lat) <= 1e-9 and abs(existing.lon) <= 1e-9:
                existing.lat = item.lat
                existing.lon = item.lon
                existing.elevation = item.elevation
            if item.site_name and (not existing.name or existing.name.upper() == item.station):
                existing.name = item.site_name
            if item.sensor_description and existing.instrument == "STS-2":
                existing.instrument = item.sensor_description

    new_sens: List[Tuple[str, float, float, float]] = []
    for ch in channels:
        key = (
            ch.network.upper(),
            ch.station.upper(),
            ch.location.strip().upper(),
            ch.code.upper(),
            ch.start_date,
            ch.end_date,
        )
        matched_idx: Optional[int] = None
        for idx, cur in enumerate(config.stationxml_channels):
            cur_key = (
                cur.network.upper(),
                cur.station.upper(),
                cur.location.strip().upper(),
                cur.code.upper(),
                cur.start_date,
                cur.end_date,
            )
            if cur_key == key:
                matched_idx = idx
                break
        if matched_idx is not None:
            cur = config.stationxml_channels[matched_idx]
            if not cur.stages and cur.poles_zeros is None and cur.instrument_sensitivity is None and ch.instrument_sensitivity is not None:
                config.stationxml_channels[matched_idx] = ch
        else:
            config.stationxml_channels.append(ch)

        calib = config._stationxml_calib_nm_per_count(ch)
        if calib is not None and calib > 0.0:
            pat = ch.stream_name
            t_from = ch.start_epoch if ch.start_epoch is not None else 0.0
            t_to = ch.end_epoch if ch.end_epoch is not None else 4102444800.0
            already = any(
                e[0] == pat and abs(e[1] - t_from) < 1e-6 and abs(e[2] - t_to) < 1e-6
                for e in config.sensitivities
            )
            if not already:
                new_sens.append((pat, t_from, t_to, calib))

    if new_sens:
        new_sens.sort(key=lambda item: (item[2], item[1]), reverse=True)
        config.sensitivities = new_sens + config.sensitivities


def _parse_network_filter(network_spec: str) -> Tuple[List[str], Set[str]]:
    """Split network spec like 'GR,TH,-SY' into (include_patterns, exclude_codes)."""
    includes: List[str] = []
    excludes: Set[str] = set()
    for tok in re.split(r"[\s,;]+", (network_spec or "*").strip()):
        t = tok.strip().upper()
        if not t:
            continue
        if t.startswith("-") and len(t) > 1:
            excludes.add(t[1:])
        else:
            includes.append(t)
    if not includes:
        includes = ["*"]
    return includes, excludes


def _network_allowed(net: str, includes: Sequence[str], excludes: Set[str]) -> bool:
    nu = (net or "").strip().upper()
    if not nu:
        return False
    if any(fnmatch.fnmatch(nu, ex) for ex in excludes):
        return False
    return any(fnmatch.fnmatch(nu, inc) for inc in includes)


def _select_preferred_channels_for_station(
    available_channels: Sequence[str],
    requested_patterns: Sequence[str],
    *,
    prefer_best_band: bool = True,
    channel_priorities: Sequence[str] = DEFAULT_CHANNEL_PRIORITIES,
    sxml_channels: Optional[Sequence[StationXMLChannel]] = None,
    requested_location: str = "*",
) -> Tuple[Tuple[str, ...], str]:
    """Filter station channels against requested patterns, optionally selecting the highest-priority band."""
    req = [p.strip().upper() for p in requested_patterns if p.strip()]
    if not available_channels:
        return tuple(req), requested_location or "*"

    matched = sorted({ch.upper() for ch in available_channels if not req or any(fnmatch.fnmatch(ch.upper(), pat) for pat in req)})
    if not matched:
        return (), requested_location or "*"

    if not prefer_best_band:
        return tuple(matched), requested_location or "*"

    by_band: Dict[str, List[str]] = {}
    for ch in matched:
        band = ch[:2] if len(ch) >= 2 else ch
        by_band.setdefault(band, []).append(ch)

    prio_index = {b.upper(): i for i, b in enumerate(channel_priorities)}
    best_band = min(
        by_band.keys(),
        key=lambda b: (
            prio_index.get(b, 999),
            -len(by_band[b]),
            b,
        ),
    )
    chosen_chans = tuple(sorted(by_band[best_band]))

    chosen_loc = requested_location or "*"
    if chosen_loc == "*" and sxml_channels:
        locs_for_band: Dict[str, Set[str]] = {}
        for sc in sxml_channels:
            if sc.code.upper() in chosen_chans:
                norm_loc = "" if sc.location.strip() in ("", "--") else sc.location.strip().upper()
                locs_for_band.setdefault(norm_loc, set()).add(sc.code.upper())
        if len(locs_for_band) > 1:
            loc_prio = {"": 0, "00": 1, "01": 2, "02": 3}
            best_loc = min(
                locs_for_band.keys(),
                key=lambda lv: (-len(locs_for_band[lv]), loc_prio.get(lv, 50), lv),
            )
            chosen_loc = "--" if best_loc == "" else best_loc
        elif len(locs_for_band) == 1:
            only_loc = next(iter(locs_for_band.keys()))
            chosen_loc = "--" if only_loc == "" else only_loc

    return chosen_chans, chosen_loc


def _provider_label_for_url(url: str) -> Tuple[str, int]:
    """Return (short_label, dedup_priority) for a provider station or dataselect URL."""
    low = (url or "").strip().lower()
    for prov in FDSN_PROVIDERS.values():
        if urllib.parse.urlparse(prov.dataselect_url).netloc == urllib.parse.urlparse(low).netloc:
            return prov.key, prov.priority
    host = urllib.parse.urlparse(url).netloc
    if not host:
        return "CUSTOM", 30
    parts = host.split(".")
    tag = parts[1].upper() if (host.startswith("eida.") and len(parts) >= 2) else parts[0].upper()
    return f"EIDA:{tag}", 16


def query_eida_routing_endpoints(
    center_lat: float,
    center_lon: float,
    max_radius_deg: float,
    start_epoch: float,
    end_epoch: float,
    *,
    min_radius_deg: float = 0.0,
    network: str = "*",
    timeout: float = 12.0,
    opener: Optional[HttpOpener] = None,
) -> List[Tuple[str, str, str]]:
    """Query EIDA Routing for regional station/dataselect URLs covering a circular domain."""
    http_get = _resolve_http_opener(opener)
    includes, _excludes = _parse_network_filter(network)
    net_param = ",".join(includes) if includes and includes != ["*"] else "*"
    params: List[Tuple[str, str]] = [
        ("service", "station"),
        ("format", "post"),
        ("latitude", f"{float(center_lat):.5f}"),
        ("longitude", f"{float(center_lon):.5f}"),
        ("maxradius", f"{float(max_radius_deg):.5f}"),
        ("starttime", format_fdsn_time(start_epoch)),
        ("endtime", format_fdsn_time(end_epoch)),
    ]
    if float(min_radius_deg) > 0.0:
        params.append(("minradius", f"{float(min_radius_deg):.5f}"))
    if net_param != "*":
        params.append(("network", net_param))

    url = f"{EIDA_ROUTING_URL}?{urllib.parse.urlencode(params)}"
    status, raw = http_get(url, timeout)
    if status in (204, 404) or not raw:
        return []

    text = raw.decode("utf-8", errors="ignore")
    out: List[Tuple[str, str, str]] = []
    seen_hosts: Set[str] = set()
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith(("http://", "https://")) and "/station/" in s:
            host = urllib.parse.urlparse(s).netloc.lower()
            if host and host not in seen_hosts:
                seen_hosts.add(host)
                ds_url = station_to_dataselect_url(s)
                tag, _prio = _provider_label_for_url(s)
                out.append((s, ds_url, tag))
    return out


def order_stations_azimuthally(
    stations: Sequence[DiscoveredStation],
    max_stations: int = 0,
) -> List[DiscoveredStation]:
    """Order stations for balanced azimuthal coverage around center (closest per sector first)."""
    if not stations:
        return []
    ordered = sorted(stations, key=lambda c: (c.distance_deg, c.network, c.station))
    limit = int(max_stations) if int(max_stations) > 0 else len(ordered)
    n_sectors = max(1, min(limit, 8))
    sector_width = 360.0 / n_sectors

    chosen: List[DiscoveredStation] = []
    chosen_keys: Set[Tuple[str, str]] = set()
    remaining = list(ordered)

    while remaining and len(chosen) < limit:
        used_sectors: Set[int] = set()
        next_remaining: List[DiscoveredStation] = []
        picked_this_round = False
        for cand in remaining:
            key = (cand.network, cand.station)
            if key in chosen_keys:
                continue
            sector = int((cand.azimuth_deg % 360.0) // sector_width)
            if sector not in used_sectors and len(chosen) < limit:
                used_sectors.add(sector)
                chosen.append(cand)
                chosen_keys.add(key)
                picked_this_round = True
            else:
                next_remaining.append(cand)
        if not picked_this_round:
            break
        remaining = next_remaining

    for cand in remaining:
        if len(chosen) >= limit:
            break
        key = (cand.network, cand.station)
        if key not in chosen_keys:
            chosen.append(cand)
            chosen_keys.add(key)
    return chosen


def filter_min_interstation_distance(
    stations: Sequence[DiscoveredStation],
    min_distance_km: float,
) -> List[DiscoveredStation]:
    """Keep stations whose great-circle spacing to all earlier kept stations is >= min_distance_km."""
    min_km = float(min_distance_km)
    if min_km <= 0.0:
        return list(stations)
    kept: List[DiscoveredStation] = []
    for cand in stations:
        too_close = False
        for prev in kept:
            if abs(cand.lat) <= 1e-9 and abs(cand.lon) <= 1e-9:
                continue
            if abs(prev.lat) <= 1e-9 and abs(prev.lon) <= 1e-9:
                continue
            d_deg, _, _ = sphere_diff(cand.lat, cand.lon, prev.lat, prev.lon)
            if d_deg * DEG_TO_KM < min_km:
                too_close = True
                break
        if not too_close:
            kept.append(cand)
    return kept


def _resolve_provider_endpoints(
    providers: Sequence[str],
) -> List[Tuple[str, str, str, int]]:
    """Resolve provider keys or raw URLs to unique (station_url, dataselect_url, label, priority)."""
    resolved: List[Tuple[str, str, str, int]] = []
    seen_hosts: Set[str] = set()
    for item in providers:
        tok = (item or "").strip()
        if not tok:
            continue
        up = tok.upper()
        if up in FDSN_PROVIDERS:
            p = FDSN_PROVIDERS[up]
            host = urllib.parse.urlparse(p.station_url).netloc.lower()
            if host not in seen_hosts:
                seen_hosts.add(host)
                resolved.append((p.station_url, p.dataselect_url, p.key, p.priority))
        elif tok.startswith(("http://", "https://")):
            if "/station/" in tok:
                st_url = tok
                ds_url = station_to_dataselect_url(tok)
            else:
                ds_url = tok
                st_url = dataselect_to_station_url(tok)
            host = urllib.parse.urlparse(st_url).netloc.lower()
            if host and host not in seen_hosts:
                seen_hosts.add(host)
                lbl, prio = _provider_label_for_url(st_url)
                resolved.append((st_url, ds_url, lbl, prio))
    return resolved


def discover_mass_download_stations(
    spec: MassDownloadSpec,
    *,
    timeout: float = 20.0,
    config: Optional[SHMConfig] = None,
    opener: Optional[HttpOpener] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> MassDiscoveryResult:
    """Discover all available FDSN stations within a circular geographic domain across providers."""
    spec.validate()
    http_get = _resolve_http_opener(opener)
    start_ep = float(spec.start_epoch)
    end_ep = start_ep + float(spec.duration)
    includes, excludes = _parse_network_filter(spec.network)
    query_net = ",".join(includes) if includes and includes != ["*"] else "*"

    endpoints = _resolve_provider_endpoints(spec.providers)
    seen_hosts = {urllib.parse.urlparse(st_u).netloc.lower() for st_u, _, _, _ in endpoints}
    warnings_list: List[str] = []

    if spec.use_eida_routing and not (cancel_check and cancel_check()):
        if progress_cb is not None:
            progress_cb("Querying EIDA Routing for regional archives...")
        try:
            routed = query_eida_routing_endpoints(
                center_lat=spec.center_lat,
                center_lon=spec.center_lon,
                max_radius_deg=spec.max_radius_deg,
                min_radius_deg=spec.min_radius_deg,
                start_epoch=start_ep,
                end_epoch=end_ep,
                network=spec.network,
                timeout=min(timeout, 12.0),
                opener=http_get,
            )
            for st_u, ds_u, tag in routed:
                host = urllib.parse.urlparse(st_u).netloc.lower()
                if host and host not in seen_hosts:
                    seen_hosts.add(host)
                    _, prio = _provider_label_for_url(st_u)
                    endpoints.append((st_u, ds_u, tag, prio))
        except Exception as exc:
            warnings_list.append(f"EIDA Routing skipped: {exc}")

    if not endpoints:
        raise ValueError("No valid FDSN providers selected for Mass Download")

    best_by_key: Dict[Tuple[str, str], Tuple[Tuple[int, int, int], DiscoveredStation]] = {}
    sxml_by_key: Dict[Tuple[str, str], List[StationXMLChannel]] = {}
    all_sxml_channels: List[StationXMLChannel] = []
    provider_counts: Dict[str, int] = {}
    total_raw = 0
    cancelled = False

    for st_url, ds_url, prov_label, prov_prio in endpoints:
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        if progress_cb is not None:
            progress_cb(f"Querying {prov_label} stations within {spec.max_radius_deg * DEG_TO_KM:.0f} km...")

        url_ch = build_station_query_url(
            station_url=st_url,
            network=query_net,
            channels=list(spec.channels),
            start_epoch=start_ep,
            end_epoch=end_ep,
            location=spec.location,
            level="channel",
            fmt="text",
            latitude=spec.center_lat,
            longitude=spec.center_lon,
            minradius=spec.min_radius_deg if spec.min_radius_deg > 0.0 else None,
            maxradius=spec.max_radius_deg,
        )
        found_items: List[DiscoveredStation] = []
        found_sxml: List[StationXMLChannel] = []
        try:
            code, raw = http_get(url_ch, timeout)
            if code == 200 and raw:
                found_items, found_sxml = parse_fdsn_channel_text(
                    raw.decode("utf-8", errors="ignore"),
                    dataselect_url=ds_url,
                    station_url=st_url,
                    provider=prov_label,
                    center_lat=spec.center_lat,
                    center_lon=spec.center_lon,
                    config=config,
                )
        except Exception as exc:
            url_st = build_station_query_url(
                station_url=st_url,
                network=query_net,
                channels=list(spec.channels),
                start_epoch=start_ep,
                end_epoch=end_ep,
                location=spec.location,
                level="station",
                fmt="text",
                latitude=spec.center_lat,
                longitude=spec.center_lon,
                minradius=spec.min_radius_deg if spec.min_radius_deg > 0.0 else None,
                maxradius=spec.max_radius_deg,
            )
            try:
                code2, raw2 = http_get(url_st, timeout)
                if code2 == 200 and raw2:
                    found_items, found_sxml = parse_fdsn_channel_text(
                        raw2.decode("utf-8", errors="ignore"),
                        dataselect_url=ds_url,
                        station_url=st_url,
                        provider=prov_label,
                        center_lat=spec.center_lat,
                        center_lon=spec.center_lon,
                        config=config,
                    )
            except Exception:
                warnings_list.append(f"{prov_label}: {exc}")
                continue

        provider_counts[prov_label] = len(found_items)
        total_raw += len(found_items)

        for sc in found_sxml:
            sxml_by_key.setdefault((sc.network, sc.station), []).append(sc)
        all_sxml_channels.extend(found_sxml)

        for item in found_items:
            if not _network_allowed(item.network, includes, excludes):
                continue
            if item.distance_deg < spec.min_radius_deg - 1e-4 or item.distance_deg > spec.max_radius_deg + 1e-4:
                continue
            chans, loc_eff = _select_preferred_channels_for_station(
                item.channels,
                spec.channels,
                prefer_best_band=spec.prefer_best_channel,
                channel_priorities=spec.channel_priorities,
                sxml_channels=sxml_by_key.get((item.network, item.station)),
                requested_location=spec.location,
            )
            if item.channels and not chans:
                continue
            refined = DiscoveredStation(
                network=item.network,
                station=item.station,
                lat=item.lat,
                lon=item.lon,
                elevation=item.elevation,
                site_name=item.site_name,
                location=loc_eff,
                channels=chans if chans else tuple(spec.channels),
                dataselect_url=item.dataselect_url or ds_url,
                station_url=item.station_url or st_url,
                provider=item.provider or prov_label,
                distance_deg=item.distance_deg,
                distance_km=item.distance_km,
                azimuth_deg=item.azimuth_deg,
                sample_rate=item.sample_rate,
                sensor_description=item.sensor_description,
                has_sensitivity=item.has_sensitivity,
            )
            rank = (
                0 if refined.has_sensitivity else 1,
                prov_prio,
                -len(refined.channels),
            )
            key = (refined.network, refined.station)
            prev = best_by_key.get(key)
            if prev is None or rank < prev[0]:
                best_by_key[key] = (rank, refined)

    deduped = [v[1] for v in best_by_key.values()]
    if spec.azimuthal_balance:
        deduped = order_stations_azimuthally(deduped, max_stations=0)
    else:
        deduped.sort(key=lambda s: (s.distance_deg, s.network, s.station))

    if spec.min_interstation_km > 0.0:
        deduped = filter_min_interstation_distance(deduped, spec.min_interstation_km)

    if spec.max_stations > 0 and len(deduped) > spec.max_stations:
        deduped = deduped[: spec.max_stations]

    deduped.sort(key=lambda s: (s.distance_deg, s.network, s.station))

    if config is not None and deduped:
        kept_keys = {(s.network, s.station) for s in deduped}
        kept_sxml = [sc for sc in all_sxml_channels if (sc.network, sc.station) in kept_keys]
        register_discovered_metadata(config, deduped, kept_sxml)

    return MassDiscoveryResult(
        stations=deduped,
        provider_counts=provider_counts,
        warnings=warnings_list,
        total_raw_candidates=total_raw,
        cancelled=cancelled,
    )


def discovered_to_fetch_targets(
    stations: Sequence[DiscoveredStation],
    fallback_channels: Sequence[str] = ("HHZ", "HHN", "HHE", "BHZ", "BHN", "BHE"),
    fallback_location: str = "*",
) -> List[StationFetchTarget]:
    """Convert DiscoveredStation records into concrete StationFetchTarget entries."""
    targets: List[StationFetchTarget] = []
    for st in stations:
        chans = st.channels if st.channels else tuple(fallback_channels)
        loc = st.location or fallback_location or "*"
        ds_url = st.dataselect_url or BGR_FDSN_DATASELECT_URL
        st_url = st.station_url or dataselect_to_station_url(ds_url)
        targets.append(
            StationFetchTarget(
                station=st.station,
                network=st.network,
                location=loc,
                channels=tuple(chans),
                base_url=ds_url,
                distance_deg=st.distance_deg,
                azimuth_deg=st.azimuth_deg,
                station_url=st_url,
                provider=st.provider,
                distance_km=st.distance_km,
            )
        )
    return targets


def query_available_stations(
    network: str,
    start_time: Union[float, int, str],
    duration: float,
    channels: Union[str, Sequence[str]] = ("BHZ", "BHN", "BHE"),
    location: str = "*",
    dataselect_url: str = BGR_FDSN_DATASELECT_URL,
    timeout: float = 20.0,
    config: Optional[SHMConfig] = None,
    opener: Optional[HttpOpener] = None,
) -> List[DiscoveredStation]:
    """Query FDSNWS station service for stations available in the requested window & channels."""
    start_ep = parse_time_input(start_time)
    dur_s = float(duration)
    if dur_s <= 0.0:
        raise ValueError("Duration must be greater than 0 seconds")
    station_url = dataselect_to_station_url(dataselect_url)
    url = build_station_query_url(
        station_url=station_url,
        network=network,
        channels=channels,
        start_epoch=start_ep,
        end_epoch=start_ep + dur_s,
        location=location,
    )
    http_get = _resolve_http_opener(opener)
    status_code, raw = http_get(url, timeout)
    if status_code in (204, 404) or not raw:
        return []
    text = raw.decode("utf-8", errors="ignore")
    discovered = parse_fdsn_station_text(text)

    if config is not None:
        register_discovered_metadata(config, discovered)
    return discovered


def mass_download_waveforms(
    spec: MassDownloadSpec,
    output_dir: str = DEFAULT_DOWNLOAD_DIR,
    *,
    targets: Optional[Sequence[StationFetchTarget]] = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_sfd: bool = True,
    config: Optional[SHMConfig] = None,
    opener: Optional[HttpOpener] = None,
    discovery_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[int, int, StationDownloadResult], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Optional[MassDiscoveryResult], BGRFetchSummary]:
    """Run geographic circular-domain Mass Download (optional discovery + multi-provider fetch)."""
    from shm_app.plugins import bgr_fetch

    cfg = config or get_config()
    discovery_res: Optional[MassDiscoveryResult] = None
    fetch_targets = list(targets) if targets is not None else []
    if not fetch_targets:
        discovery_res = discover_mass_download_stations(
            spec,
            timeout=min(timeout, 25.0),
            config=cfg,
            opener=opener,
            progress_cb=discovery_cb,
            cancel_check=cancel_check,
        )
        if discovery_res.cancelled or not discovery_res.stations:
            empty_summary = BGRFetchSummary(
                output_dir=output_dir,
                sfd_path=None,
                results=[],
                traces=[],
                cancelled=discovery_res.cancelled,
            )
            return discovery_res, empty_summary
        fetch_targets = discovered_to_fetch_targets(
            discovery_res.stations,
            fallback_channels=spec.channels,
            fallback_location=spec.location,
        )

    summary = bgr_fetch.fetch_fdsn_waveforms(
        targets=fetch_targets,
        start_time=spec.start_epoch,
        duration=spec.duration,
        output_dir=output_dir,
        timeout=timeout,
        build_sfd=build_sfd,
        config=cfg,
        opener=opener,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        download_stationxml=spec.download_stationxml,
        max_workers=spec.max_workers,
    )
    return discovery_res, summary

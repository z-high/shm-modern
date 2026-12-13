"""FDSN-WS Mini-SEED & StationXML waveform downloader plugin (with backward-compatible re-exports)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import os
import re
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request

from shm_app.core.config_station import (
    GERESS_STATIONS_DEFAULT,
    GRF_STATIONS,
    GRSN_STATIONS,
    SHMConfig,
    geress_stations,
    get_config,
    parse_station_list,
)
from shm_app.core.models import Trace
from shm_app.io.mseed import (
    generate_sfd_file,
    parse_seed_header,
    read_mseed_bytes,
)
from shm_app.plugins.fdsn_models import (
    BGR_FDSN_DATASELECT_URL,
    DEFAULT_CHANNEL_PRIORITIES,
    DEFAULT_DOWNLOAD_DIR,
    DEFAULT_TIMEOUT_S,
    DEG_TO_KM,
    EIDA_ROUTING_URL,
    ETHZ_FDSN_DATASELECT_URL,
    FDSN_PROVIDERS,
    GERMAN_NETWORK_PRESETS,
    GFZ_FDSN_DATASELECT_URL,
    INGV_FDSN_DATASELECT_URL,
    IRIS_FDSN_DATASELECT_URL,
    KNOWN_FDSN_DATASELECT_URLS,
    LMU_FDSN_DATASELECT_URL,
    ORFEUS_FDSN_DATASELECT_URL,
    PROVIDER_PRESETS,
    RESIF_FDSN_DATASELECT_URL,
    BGRFetchSummary,
    DiscoveredStation,
    FDSNProvider,
    HttpOpener,
    MassDiscoveryResult,
    MassDownloadSpec,
    NetworkPreset,
    StationDownloadResult,
    StationFetchTarget,
    build_dataselect_url,
    build_station_query_url,
    dataselect_to_station_url,
    expand_channels,
    format_fdsn_time,
    parse_time_input,
    station_to_dataselect_url,
)
from shm_app.plugins.mass_download import (
    discover_mass_download_stations,
    discovered_to_fetch_targets,
    filter_min_interstation_distance,
    mass_download_waveforms,
    order_stations_azimuthally,
    parse_fdsn_channel_text,
    parse_fdsn_station_text,
    query_available_stations,
    query_eida_routing_endpoints,
    register_discovered_metadata,
)


def _default_http_open(url: str, timeout: float = DEFAULT_TIMEOUT_S) -> Tuple[int, bytes]:
    """Perform HTTP GET request for Mini-SEED / StationXML bytes, mapping 204/404 to empty payload."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SHM-Modern/1.0 FDSN-Client",
            "Accept": "application/vnd.fdsn.mseed, application/octet-stream, */*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            return status, resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (204, 404):
            return int(exc.code), b""
        detail = ""
        try:
            detail = exc.read(256).decode("utf-8", errors="ignore").strip()
        except Exception:
            pass
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"HTTP {exc.code} ({exc.reason}){suffix}") from exc


def _safe_filename_part(val: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", val.strip())
    return cleaned or "UNK"


def _is_plausible_mseed(raw: bytes) -> bool:
    if len(raw) < 64:
        return False
    try:
        hdr = parse_seed_header(raw[: min(512, len(raw))])
        return hdr.indicator in ("D", "R", "Q", "M", " ") and hdr.reclth >= 64
    except Exception:
        return False


def fetch_station_stationxml(
    station: str,
    start_epoch: float,
    duration: float,
    output_dir: str,
    network: str = "GR",
    channels: Union[str, Sequence[str]] = ("BHZ", "BHN", "BHE"),
    location: str = "*",
    station_url: str = "",
    base_url: str = BGR_FDSN_DATASELECT_URL,
    timeout: float = 20.0,
    config: Optional[SHMConfig] = None,
    opener: Optional[HttpOpener] = None,
    config_lock: Optional[threading.Lock] = None,
) -> Optional[str]:
    """Download FDSN StationXML (level=response) for one station, save under stations/, and load into SHMConfig."""
    net = (network or "GR").strip().upper()
    sta = station.strip().upper()
    st_url = (station_url or dataselect_to_station_url(base_url)).strip()
    url = build_station_query_url(
        station_url=st_url,
        network=net,
        station=sta,
        channels=channels,
        start_epoch=start_epoch,
        end_epoch=start_epoch + duration,
        location=location,
        level="response",
        fmt="xml",
    )
    http_get = opener or _default_http_open
    try:
        status_code, raw = http_get(url, timeout)
    except Exception:
        return None
    if status_code in (204, 404) or not raw:
        return None
    head = raw[:512].lstrip()
    if not head.startswith(b"<") or b"FDSNStationXML" not in raw[:2048]:
        return None

    stations_dir = os.path.join(output_dir, "stations")
    os.makedirs(stations_dir, exist_ok=True)
    xml_path = os.path.join(stations_dir, f"{_safe_filename_part(net)}.{_safe_filename_part(sta)}.xml")
    with open(xml_path, "wb") as f:
        f.write(raw)

    if config is not None:
        try:
            if config_lock is not None:
                with config_lock:
                    config.load_stationxml(xml_path)
            else:
                config.load_stationxml(xml_path)
        except Exception:
            pass
    return xml_path


def fetch_station_mseed(
    station: str,
    start_epoch: float,
    duration: float,
    output_dir: str,
    network: str = "GR",
    channels: Union[str, Sequence[str]] = ("BHZ", "BHN", "BHE"),
    location: str = "*",
    base_url: str = BGR_FDSN_DATASELECT_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
    config: Optional[SHMConfig] = None,
    opener: Optional[HttpOpener] = None,
    *,
    station_url: str = "",
    provider: str = "",
    download_stationxml: bool = False,
    config_lock: Optional[threading.Lock] = None,
) -> StationDownloadResult:
    """Download one station's Mini-SEED stream (and optional StationXML) and decode its Traces."""
    cfg = config or get_config()
    net = (network or "GR").strip().upper()
    sta = station.strip().upper()
    url = build_dataselect_url(
        base_url=base_url,
        network=net,
        station=sta,
        channels=channels,
        start_epoch=start_epoch,
        end_epoch=start_epoch + duration,
        location=location,
    )
    http_get = opener or _default_http_open
    try:
        status_code, raw = http_get(url, timeout)
    except Exception as exc:
        return StationDownloadResult(
            station=sta,
            network=net,
            status="error",
            url=url,
            message=str(exc),
            provider=provider,
        )

    if status_code in (204, 404) or not raw:
        return StationDownloadResult(
            station=sta,
            network=net,
            status="nodata",
            url=url,
            message="No data available on server",
            provider=provider,
        )

    if not _is_plausible_mseed(raw):
        snippet = raw[:160].decode("utf-8", errors="ignore").strip().replace("\n", " ")
        return StationDownloadResult(
            station=sta,
            network=net,
            status="error",
            url=url,
            n_bytes=len(raw),
            message=f"Unexpected non-MiniSEED response: {snippet or 'invalid header'}",
            provider=provider,
        )

    sxml_path: Optional[str] = None
    if download_stationxml:
        sxml_path = fetch_station_stationxml(
            station=sta,
            start_epoch=start_epoch,
            duration=duration,
            output_dir=output_dir,
            network=net,
            channels=channels,
            location=location,
            station_url=station_url,
            base_url=base_url,
            timeout=min(timeout, 25.0),
            config=cfg,
            opener=http_get,
            config_lock=config_lock,
        )

    os.makedirs(output_dir, exist_ok=True)
    dt_tag = datetime.datetime.fromtimestamp(start_epoch, tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    fname = f"{_safe_filename_part(net)}.{_safe_filename_part(sta)}.{dt_tag}.mseed"
    out_path = os.path.join(output_dir, fname)

    with open(out_path, "wb") as f:
        f.write(raw)

    if config_lock is not None:
        with config_lock:
            traces = read_mseed_bytes(
                raw,
                t_start=start_epoch,
                duration=duration,
                config=cfg,
                source_path=out_path,
            )
    else:
        traces = read_mseed_bytes(
            raw,
            t_start=start_epoch,
            duration=duration,
            config=cfg,
            source_path=out_path,
        )
    if not traces:
        return StationDownloadResult(
            station=sta,
            network=net,
            status="nodata",
            filepath=out_path,
            url=url,
            n_bytes=len(raw),
            message="Saved Mini-SEED had 0 samples in requested window",
            provider=provider,
            stationxml_path=sxml_path,
        )

    xml_note = " + StationXML" if sxml_path else ""
    return StationDownloadResult(
        station=sta,
        network=net,
        status="ok",
        filepath=out_path,
        url=url,
        n_bytes=len(raw),
        n_traces=len(traces),
        message=f"{len(traces)} trace(s), {len(raw) / 1024.0:.1f} KiB{xml_note}",
        traces=traces,
        provider=provider,
        stationxml_path=sxml_path,
    )


def fetch_fdsn_waveforms(
    targets: Sequence[StationFetchTarget],
    start_time: Union[float, int, str],
    duration: float,
    output_dir: str = DEFAULT_DOWNLOAD_DIR,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_sfd: bool = True,
    config: Optional[SHMConfig] = None,
    opener: Optional[HttpOpener] = None,
    progress_cb: Optional[Callable[[int, int, StationDownloadResult], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    *,
    download_stationxml: bool = False,
    max_workers: int = 1,
) -> BGRFetchSummary:
    """Download Mini-SEED waveforms (and optional StationXML) across heterogeneous FDSNWS endpoints."""
    cfg = config or get_config()
    target_list = list(targets)
    if not target_list:
        raise ValueError("No stations selected for FDSN download")
    start_ep = parse_time_input(start_time)
    dur_s = float(duration)
    if dur_s <= 0.0:
        raise ValueError("Duration must be greater than 0 seconds")

    os.makedirs(output_dir, exist_ok=True)
    results: List[StationDownloadResult] = []
    all_traces: List[Trace] = []
    sxml_paths: List[str] = []
    cancelled = False
    total = len(target_list)
    workers = max(1, min(int(max_workers), total, 6))

    if workers <= 1:
        for idx, tgt in enumerate(target_list, start=1):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            res = fetch_station_mseed(
                station=tgt.station,
                start_epoch=start_ep,
                duration=dur_s,
                output_dir=output_dir,
                network=tgt.network,
                channels=list(tgt.channels),
                location=tgt.location,
                base_url=tgt.base_url,
                timeout=timeout,
                config=cfg,
                opener=opener,
                station_url=tgt.station_url,
                provider=tgt.provider,
                download_stationxml=download_stationxml,
            )
            results.append(res)
            if res.traces:
                all_traces.extend(res.traces)
            if res.stationxml_path:
                sxml_paths.append(res.stationxml_path)
            if progress_cb is not None:
                progress_cb(idx, total, res)
    else:
        cfg_lock = threading.Lock()
        ordered_results: Dict[int, StationDownloadResult] = {}
        completed_count = 0

        def _fetch_one(order_idx: int, tgt: StationFetchTarget) -> Tuple[int, Optional[StationDownloadResult]]:
            if cancel_check is not None and cancel_check():
                return order_idx, None
            res = fetch_station_mseed(
                station=tgt.station,
                start_epoch=start_ep,
                duration=dur_s,
                output_dir=output_dir,
                network=tgt.network,
                channels=list(tgt.channels),
                location=tgt.location,
                base_url=tgt.base_url,
                timeout=timeout,
                config=cfg,
                opener=opener,
                station_url=tgt.station_url,
                provider=tgt.provider,
                download_stationxml=download_stationxml,
                config_lock=cfg_lock,
            )
            return order_idx, res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for order_idx, tgt in enumerate(target_list):
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break
                futures.append(pool.submit(_fetch_one, order_idx, tgt))

            for fut in as_completed(futures):
                order_idx, res = fut.result()
                if res is None:
                    cancelled = True
                    continue
                ordered_results[order_idx] = res
                completed_count += 1
                if progress_cb is not None:
                    progress_cb(completed_count, total, res)
                if cancel_check is not None and cancel_check():
                    cancelled = True

        for order_idx in sorted(ordered_results.keys()):
            res = ordered_results[order_idx]
            results.append(res)
            if res.traces:
                all_traces.extend(res.traces)
            if res.stationxml_path:
                sxml_paths.append(res.stationxml_path)

    sfd_path: Optional[str] = None
    if build_sfd and any(r.filepath for r in results):
        sfd_cand = os.path.join(output_dir, "sfdlist.sfd")
        generate_sfd_file(output_dir, output_sfd=sfd_cand, config=cfg)
        if os.path.isfile(sfd_cand):
            sfd_path = sfd_cand

    return BGRFetchSummary(
        output_dir=output_dir,
        sfd_path=sfd_path,
        results=results,
        traces=all_traces,
        cancelled=cancelled,
        stationxml_paths=sxml_paths,
    )


def fetch_bgr_waveforms(
    stations: Union[str, Sequence[str]],
    start_time: Union[float, int, str],
    duration: float,
    output_dir: str = DEFAULT_DOWNLOAD_DIR,
    network: str = "GR",
    channels: Union[str, Sequence[str]] = ("BHZ", "BHN", "BHE"),
    location: str = "*",
    base_url: str = BGR_FDSN_DATASELECT_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_sfd: bool = True,
    config: Optional[SHMConfig] = None,
    opener: Optional[HttpOpener] = None,
    progress_cb: Optional[Callable[[int, int, StationDownloadResult], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    *,
    download_stationxml: bool = False,
    max_workers: int = 1,
) -> BGRFetchSummary:
    """Download Mini-SEED waveforms from BGR EIDA for multiple stations and a time window."""
    sta_list = parse_station_list(stations)
    if not sta_list:
        raise ValueError("No stations selected for BGR download")
    chan_list = expand_channels(channels) if isinstance(channels, str) else list(channels)
    if not chan_list:
        raise ValueError("No channels specified for BGR download")
    chan_tuple = tuple(chan_list)
    targets = [
        StationFetchTarget(
            station=sta,
            network=network,
            location=location,
            channels=chan_tuple,
            base_url=base_url,
            station_url=dataselect_to_station_url(base_url),
        )
        for sta in sta_list
    ]
    return fetch_fdsn_waveforms(
        targets=targets,
        start_time=start_time,
        duration=duration,
        output_dir=output_dir,
        timeout=timeout,
        build_sfd=build_sfd,
        config=config,
        opener=opener,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        download_stationxml=download_stationxml,
        max_workers=max_workers,
    )

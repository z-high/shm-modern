"""Shared FDSNWS / EIDA models, provider catalogs, presets, and URL builders."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
import math
import os
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import urllib.parse

from shm_app.core.config_station import GRF_STATIONS, GRSN_STATIONS
from shm_app.core.models import Trace
from shm_app.core.time_utils import parse_sh_time

DEG_TO_KM = 111.1949266

BGR_FDSN_DATASELECT_URL = "https://eida.bgr.de/fdsnws/dataselect/1/query"
GFZ_FDSN_DATASELECT_URL = "https://geofon.gfz.de/fdsnws/dataselect/1/query"
LMU_FDSN_DATASELECT_URL = "https://erde.geophysik.uni-muenchen.de/fdsnws/dataselect/1/query"
ORFEUS_FDSN_DATASELECT_URL = "https://www.orfeus-eu.org/fdsnws/dataselect/1/query"
ETHZ_FDSN_DATASELECT_URL = "https://eida.ethz.ch/fdsnws/dataselect/1/query"
INGV_FDSN_DATASELECT_URL = "https://webservices.ingv.it/fdsnws/dataselect/1/query"
RESIF_FDSN_DATASELECT_URL = "https://ws.resif.fr/fdsnws/dataselect/1/query"
IRIS_FDSN_DATASELECT_URL = "https://service.iris.edu/fdsnws/dataselect/1/query"
EIDA_ROUTING_URL = "https://www.orfeus-eu.org/eidaws/routing/1/query"

KNOWN_FDSN_DATASELECT_URLS: Tuple[str, ...] = (
    BGR_FDSN_DATASELECT_URL,
    GFZ_FDSN_DATASELECT_URL,
    LMU_FDSN_DATASELECT_URL,
    ORFEUS_FDSN_DATASELECT_URL,
    ETHZ_FDSN_DATASELECT_URL,
    INGV_FDSN_DATASELECT_URL,
    RESIF_FDSN_DATASELECT_URL,
    IRIS_FDSN_DATASELECT_URL,
)
DEFAULT_TIMEOUT_S = 45.0
DEFAULT_DOWNLOAD_DIR = os.path.join(os.path.expanduser("~"), "shm_bgr_downloads")
DEFAULT_CHANNEL_PRIORITIES: Tuple[str, ...] = ("HH", "BH", "EH", "SH", "HN", "LH")

HttpOpener = Callable[[str, float], Tuple[int, bytes]]


@dataclass(frozen=True)
class FDSNProvider:
    """Catalog entry for a standard FDSNWS waveform/station data center."""

    key: str
    label: str
    dataselect_url: str
    station_url: str
    region: str = "Europe"
    priority: int = 20


FDSN_PROVIDERS: Dict[str, FDSNProvider] = {
    "BGR": FDSNProvider(
        key="BGR",
        label="BGR EIDA (Germany)",
        dataselect_url=BGR_FDSN_DATASELECT_URL,
        station_url="https://eida.bgr.de/fdsnws/station/1/query",
        region="Germany",
        priority=10,
    ),
    "GFZ": FDSNProvider(
        key="GFZ",
        label="GFZ GEOFON",
        dataselect_url=GFZ_FDSN_DATASELECT_URL,
        station_url="https://geofon.gfz.de/fdsnws/station/1/query",
        region="Europe / Global",
        priority=15,
    ),
    "LMU": FDSNProvider(
        key="LMU",
        label="LMU BayernNetz",
        dataselect_url=LMU_FDSN_DATASELECT_URL,
        station_url="https://erde.geophysik.uni-muenchen.de/fdsnws/station/1/query",
        region="Bavaria / Alps",
        priority=12,
    ),
    "ORFEUS": FDSNProvider(
        key="ORFEUS",
        label="ORFEUS / EIDA",
        dataselect_url=ORFEUS_FDSN_DATASELECT_URL,
        station_url="https://www.orfeus-eu.org/fdsnws/station/1/query",
        region="Europe",
        priority=25,
    ),
    "ETHZ": FDSNProvider(
        key="ETHZ",
        label="ETH Zürich",
        dataselect_url=ETHZ_FDSN_DATASELECT_URL,
        station_url="https://eida.ethz.ch/fdsnws/station/1/query",
        region="Switzerland / Alps",
        priority=18,
    ),
    "INGV": FDSNProvider(
        key="INGV",
        label="INGV (Italy)",
        dataselect_url=INGV_FDSN_DATASELECT_URL,
        station_url="https://webservices.ingv.it/fdsnws/station/1/query",
        region="Italy / Med",
        priority=20,
    ),
    "RESIF": FDSNProvider(
        key="RESIF",
        label="RESIF / EPOS-FR",
        dataselect_url=RESIF_FDSN_DATASELECT_URL,
        station_url="https://ws.resif.fr/fdsnws/station/1/query",
        region="France",
        priority=20,
    ),
    "IRIS": FDSNProvider(
        key="IRIS",
        label="EarthScope / IRIS",
        dataselect_url=IRIS_FDSN_DATASELECT_URL,
        station_url="https://service.iris.edu/fdsnws/station/1/query",
        region="Global",
        priority=40,
    ),
}

PROVIDER_PRESETS: Dict[str, Tuple[str, Tuple[str, ...], bool]] = {
    "central_europe": ("Central Europe (EIDA)", ("BGR", "GFZ", "LMU", "ORFEUS"), True),
    "germany": ("Germany (BGR + GFZ + LMU)", ("BGR", "GFZ", "LMU"), False),
    "europe_eida": ("All Europe (EIDA)", ("BGR", "GFZ", "LMU", "ORFEUS", "ETHZ", "INGV", "RESIF"), True),
    "global": ("Global (EIDA + IRIS)", ("BGR", "GFZ", "ORFEUS", "IRIS"), True),
}


@dataclass(frozen=True)
class NetworkPreset:
    """Built-in FDSN network preset with default endpoint and suggested station codes."""

    code: str
    label: str
    dataselect_url: str
    stations: Tuple[str, ...]


@dataclass(frozen=True)
class DiscoveredStation:
    """Station metadata returned by an FDSNWS station/1/query text request."""

    network: str
    station: str
    lat: float = 0.0
    lon: float = 0.0
    elevation: float = 0.0
    site_name: str = ""
    location: str = "*"
    channels: Tuple[str, ...] = ()
    dataselect_url: str = ""
    station_url: str = ""
    provider: str = ""
    distance_deg: float = 0.0
    distance_km: float = 0.0
    azimuth_deg: float = 0.0
    sample_rate: float = 0.0
    sensor_description: str = ""
    has_sensitivity: bool = False


@dataclass(frozen=True)
class MassDownloadSpec:
    """Parameters defining a geographic circular-domain FDSN Mass Download query."""

    center_lat: float
    center_lon: float
    max_radius_deg: float
    start_epoch: float
    duration: float
    min_radius_deg: float = 0.0
    channels: Tuple[str, ...] = ("HHZ", "HHN", "HHE", "BHZ", "BHN", "BHE")
    location: str = "*"
    network: str = "*"
    providers: Tuple[str, ...] = ("BGR", "GFZ", "LMU", "ORFEUS")
    use_eida_routing: bool = True
    prefer_best_channel: bool = True
    channel_priorities: Tuple[str, ...] = DEFAULT_CHANNEL_PRIORITIES
    min_interstation_km: float = 0.0
    max_stations: int = 0
    azimuthal_balance: bool = False
    download_stationxml: bool = True
    max_workers: int = 3

    def validate(self) -> None:
        if not (-90.0 <= float(self.center_lat) <= 90.0):
            raise ValueError(f"Center latitude must be between -90 and +90 deg (got {self.center_lat})")
        if not (-180.0 <= float(self.center_lon) <= 180.0):
            raise ValueError(f"Center longitude must be between -180 and +180 deg (got {self.center_lon})")
        if float(self.min_radius_deg) < 0.0:
            raise ValueError("Minimum radius must be >= 0")
        if float(self.max_radius_deg) <= float(self.min_radius_deg):
            raise ValueError("Maximum radius must be greater than minimum radius")
        if float(self.max_radius_deg) > 180.0:
            raise ValueError("Maximum radius must be <= 180 degrees")
        if float(self.duration) <= 0.0:
            raise ValueError("Duration must be greater than 0 seconds")
        if not self.channels:
            raise ValueError("At least one channel must be specified")


@dataclass
class MassDiscoveryResult:
    """Result of multi-provider geographic station discovery for Mass Download."""

    stations: List[DiscoveredStation]
    provider_counts: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    total_raw_candidates: int = 0
    cancelled: bool = False


GERMAN_NETWORK_PRESETS: Dict[str, NetworkPreset] = {
    "GR": NetworkPreset(
        code="GR",
        label="GRSN / GRF (BGR)",
        dataselect_url=BGR_FDSN_DATASELECT_URL,
        stations=tuple(GRF_STATIONS + [s for s in GRSN_STATIONS if s not in GRF_STATIONS]),
    ),
    "TH": NetworkPreset(
        code="TH",
        label="Thüringer Seismologisches Netz (TSN)",
        dataselect_url=BGR_FDSN_DATASELECT_URL,
        stations=(
            "ABG21", "BBWF", "BORN", "CHRS", "CRUX", "GEIDO", "GREZ", "GRZ1",
            "LEIB1", "LGAA", "MEIN", "NEUST", "POSS", "RANIS", "RUH", "SCHD",
            "SONN", "VITZ", "ZEITZ", "ZEU",
        ),
    ),
    "SX": NetworkPreset(
        code="SX",
        label="SXNET Sachsen (Uni Leipzig)",
        dataselect_url=BGR_FDSN_DATASELECT_URL,
        stations=(
            "ANKA", "BADE", "BADO", "BARK", "BOBE", "BRG", "CLL", "GUNZ",
            "HART", "KLIN", "MARK", "NEUK", "POHL", "ROHR", "SCHF", "TANN",
            "WERD", "WERN",
        ),
    ),
    "BW": NetworkPreset(
        code="BW",
        label="BayernNetz (LMU München)",
        dataselect_url=LMU_FDSN_DATASELECT_URL,
        stations=(
            "ALFT", "BGLD", "DAVA", "FUR", "MANZ", "PART", "RJOB", "ROTZ",
            "RTBE", "UH1", "UH2", "UH3", "VIEL", "WET", "ZUGS",
        ),
    ),
    "GE": NetworkPreset(
        code="GE",
        label="GEOFON (GFZ Potsdam)",
        dataselect_url=GFZ_FDSN_DATASELECT_URL,
        stations=(
            "RUE", "STU", "IBBN", "GTTG", "ROSI", "WLF", "MORC", "APE",
            "EIL", "SANT",
        ),
    ),
    "LE": NetworkPreset(
        code="LE",
        label="LGRB Baden-Württemberg",
        dataselect_url=BGR_FDSN_DATASELECT_URL,
        stations=("BFO", "FELD", "KBG", "MSS", "RHEI", "ROTT", "STU"),
    ),
    "HS": NetworkPreset(
        code="HS",
        label="HLNUG Hessen",
        dataselect_url=BGR_FDSN_DATASELECT_URL,
        stations=("DARM", "FELD", "GIES", "KASS", "TNS"),
    ),
    "RN": NetworkPreset(
        code="RN",
        label="RNS / Bensberg (Uni Köln)",
        dataselect_url=BGR_FDSN_DATASELECT_URL,
        stations=("BNS", "BUG", "DREG", "KALL", "KLEI", "LIND", "MENS", "NIDE", "PLIN", "SIND"),
    ),
}


@dataclass
class StationDownloadResult:
    """Download outcome for a single requested station."""

    station: str
    network: str
    status: str  # "ok", "nodata", "error", "cancelled"
    filepath: Optional[str] = None
    url: str = ""
    n_bytes: int = 0
    n_traces: int = 0
    message: str = ""
    traces: List[Trace] = field(default_factory=list)
    provider: str = ""
    stationxml_path: Optional[str] = None


@dataclass(frozen=True)
class StationFetchTarget:
    """Single station target for multi-network / multi-endpoint FDSNWS fetches."""

    station: str
    network: str = "GR"
    location: str = "*"
    channels: Tuple[str, ...] = ("BHZ", "BHN", "BHE")
    base_url: str = BGR_FDSN_DATASELECT_URL
    distance_deg: float = 0.0
    azimuth_deg: float = 0.0
    station_url: str = ""
    provider: str = ""
    distance_km: float = 0.0


@dataclass
class BGRFetchSummary:
    """Aggregated outcome across all requested FDSN stations."""

    output_dir: str
    sfd_path: Optional[str]
    results: List[StationDownloadResult]
    traces: List[Trace]
    cancelled: bool = False
    stationxml_paths: List[str] = field(default_factory=list)


def format_fdsn_time(epoch: float) -> str:
    """Format a UTC POSIX epoch float into FDSN ISO-8601 timestamp."""
    rounded = round(float(epoch) * 1000.0) / 1000.0
    dt = datetime.datetime.fromtimestamp(rounded, tz=datetime.timezone.utc)
    ms = dt.microsecond // 1000
    base = dt.strftime("%Y-%m-%dT%H:%M:%S")
    return f"{base}.{ms:03d}" if ms else base


def parse_time_input(value: Union[float, int, str]) -> float:
    """Convert numeric epoch or SH/ISO timestamp string to UTC epoch seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    return parse_sh_time(str(value).strip())


def expand_channels(
    chan_spec: Union[str, Sequence[str]],
    components: Sequence[str] = ("Z", "N", "E"),
) -> List[str]:
    """Expand a channel band/pattern spec and component letters into FDSN channel patterns."""
    raw_items = [chan_spec] if isinstance(chan_spec, str) else list(chan_spec)
    comps = [c.strip().upper() for c in components if c.strip()]
    out: List[str] = []
    seen = set()

    for item in raw_items:
        for tok in re.split(r"[\s,;]+", str(item).strip()):
            pat = tok.strip().upper()
            if not pat:
                continue
            if len(pat) >= 3 or "*" in pat or "?" in pat:
                cands = [pat]
            elif len(pat) == 2 and comps:
                cands = [f"{pat}{c}" for c in comps]
            elif len(pat) == 2:
                cands = [f"{pat}?"]
            else:
                cands = [f"{pat}*"]
            for c in cands:
                if c not in seen:
                    seen.add(c)
                    out.append(c)
    return out


def build_dataselect_url(
    base_url: str,
    network: str,
    station: str,
    channels: Union[str, Sequence[str]],
    start_epoch: float,
    end_epoch: float,
    location: str = "*",
    nodata: int = 404,
) -> str:
    """Construct a standard FDSNWS dataselect/1/query GET URL."""
    if end_epoch <= start_epoch:
        raise ValueError("End time must be after start time")
    sta = station.strip().upper()
    if not sta:
        raise ValueError("Station code must not be empty")
    chan_list = expand_channels(channels, components=()) if isinstance(channels, str) else list(channels)
    chan_str = ",".join(c.strip().upper() for c in chan_list if c.strip())
    if not chan_str:
        raise ValueError("At least one channel must be specified")

    net = (network or "GR").strip().upper()
    loc = (location or "*").strip()
    params = [
        ("network", net),
        ("station", sta),
    ]
    if loc and loc != "*":
        params.append(("location", loc))
    params.extend([
        ("channel", chan_str),
        ("starttime", format_fdsn_time(start_epoch)),
        ("endtime", format_fdsn_time(end_epoch)),
        ("nodata", str(int(nodata))),
    ])
    clean_base = (base_url or BGR_FDSN_DATASELECT_URL).strip().rstrip("?")
    return f"{clean_base}?{urllib.parse.urlencode(params)}"


def dataselect_to_station_url(dataselect_url: str) -> str:
    """Derive an FDSNWS station/1/query URL from a dataselect/1/query URL."""
    raw = (dataselect_url or BGR_FDSN_DATASELECT_URL).strip().rstrip("?")
    if "/fdsnws/dataselect/" in raw:
        return raw.replace("/fdsnws/dataselect/", "/fdsnws/station/", 1)
    if "/dataselect/" in raw:
        return raw.replace("/dataselect/", "/station/", 1)
    return "https://eida.bgr.de/fdsnws/station/1/query"


def station_to_dataselect_url(station_url: str) -> str:
    """Derive an FDSNWS dataselect/1/query URL from a station/1/query URL."""
    raw = (station_url or "").strip().rstrip("?")
    if "/fdsnws/station/" in raw:
        return raw.replace("/fdsnws/station/", "/fdsnws/dataselect/", 1)
    if "/station/" in raw:
        return raw.replace("/station/", "/dataselect/", 1)
    return BGR_FDSN_DATASELECT_URL


def build_station_query_url(
    station_url: str,
    network: str,
    channels: Union[str, Sequence[str]],
    start_epoch: float,
    end_epoch: float,
    location: str = "*",
    nodata: int = 404,
    *,
    station: str = "*",
    level: str = "station",
    fmt: str = "text",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    minradius: Optional[float] = None,
    maxradius: Optional[float] = None,
) -> str:
    """Construct an FDSNWS station/1/query URL for metadata or geographic radius discovery."""
    if end_epoch <= start_epoch:
        raise ValueError("End time must be after start time")
    net = (network or "GR").strip().upper() or "*"
    sta = (station or "*").strip().upper()
    loc = (location or "*").strip()
    chan_list = expand_channels(channels, components=()) if isinstance(channels, str) else list(channels)
    chan_str = ",".join(c.strip().upper() for c in chan_list if c.strip())

    params: List[Tuple[str, str]] = [
        ("format", fmt),
        ("level", level),
        ("network", net),
    ]
    if sta and sta != "*":
        params.append(("station", sta))
    if loc and loc != "*":
        params.append(("location", loc))
    if chan_str:
        params.append(("channel", chan_str))
    if latitude is not None and longitude is not None:
        params.append(("latitude", f"{float(latitude):.5f}"))
        params.append(("longitude", f"{float(longitude):.5f}"))
        if minradius is not None and float(minradius) > 0.0:
            params.append(("minradius", f"{float(minradius):.5f}"))
        if maxradius is not None and float(maxradius) > 0.0:
            params.append(("maxradius", f"{float(maxradius):.5f}"))
    params.extend([
        ("starttime", format_fdsn_time(start_epoch)),
        ("endtime", format_fdsn_time(end_epoch)),
        ("nodata", str(int(nodata))),
    ])
    clean_base = (station_url or dataselect_to_station_url(BGR_FDSN_DATASELECT_URL)).strip().rstrip("?")
    return f"{clean_base}?{urllib.parse.urlencode(params)}"


def _safe_float(val: str, default: float = 0.0) -> float:
    s = (val or "").strip()
    if not s:
        return default
    try:
        v = float(s)
        return v if math.isfinite(v) else default
    except ValueError:
        return default

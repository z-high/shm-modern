"""FDSN StationXML 1.x parser and complex frequency response evaluator (pure Python stdlib + NumPy)."""

from __future__ import annotations

import datetime
import io
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

import numpy as np
from obspy import read_inventory
from obspy.core.inventory.response import (
    CoefficientsTypeResponseStage,
    FIRResponseStage,
    PolesZerosResponseStage,
)
from scipy import signal


def _local_tag(tag: str) -> str:
    """Strip XML namespace URI from an ElementTree tag."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _find_child(elem: ET.Element, name: str) -> Optional[ET.Element]:
    """Return first direct child matching local tag name (case-sensitive, with case-insensitive fallback)."""
    for child in elem:
        if _local_tag(child.tag) == name:
            return child
    low = name.lower()
    for child in elem:
        if _local_tag(child.tag).lower() == low:
            return child
    return None


def _child_text(elem: ET.Element, name: str, default: str = "") -> str:
    """Return stripped text of first matching direct child, or default."""
    child = _find_child(elem, name)
    if child is not None and child.text is not None:
        return child.text.strip()
    return default


def parse_iso_epoch(timestr: Optional[str]) -> Optional[float]:
    """Parse an ISO-8601 StationXML/QuakeML timestamp into a UTC POSIX epoch float."""
    if not timestr:
        return None
    s = str(timestr).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Truncate sub-microsecond precision if present (Python fromisoformat accepts up to 6 fractional digits)
    m = re.match(r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(\.(\d+))?(.*)$", s)
    if m:
        base, _dot, frac, tz = m.groups()
        if frac:
            frac = frac[:6].ljust(6, "0")
            s = f"{base}.{frac}{tz or ''}"
        else:
            s = f"{base}{tz or ''}"
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        # Fallback for date-only strings like YYYY-MM-DD
        try:
            d = datetime.date.fromisoformat(s[:10])
            dt = datetime.datetime(d.year, d.month, d.day, tzinfo=datetime.timezone.utc)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


@dataclass
class StationXMLPolesZeros:
    """StationXML PolesZeros response element (Stage 1 or analog/digital stage)."""

    pz_transfer_function_type: str = "LAPLACE (RADIANS/SECOND)"
    normalization_factor: float = 1.0
    normalization_frequency: float = 1.0
    zeros: List[complex] = field(default_factory=list)
    poles: List[complex] = field(default_factory=list)
    input_units: str = ""
    output_units: str = ""
    resource_id: str = ""


@dataclass
class StationXMLCoefficients:
    """StationXML Coefficients response element (FIR / rational IIR stage)."""

    cf_transfer_function_type: str = "DIGITAL"
    numerator: List[float] = field(default_factory=list)
    denominator: List[float] = field(default_factory=list)
    input_units: str = ""
    output_units: str = ""


@dataclass
class StationXMLStageGain:
    """StationXML StageGain element."""

    value: float = 1.0
    frequency: float = 1.0


@dataclass
class StationXMLResponseStage:
    """Single StationXML Response Stage."""

    number: int = 1
    poles_zeros: Optional[StationXMLPolesZeros] = None
    coefficients: Optional[StationXMLCoefficients] = None
    stage_gain: Optional[StationXMLStageGain] = None
    decimation_input_sample_rate: Optional[float] = None
    decimation_factor: int = 1
    decimation_offset: int = 0
    decimation_delay: float = 0.0
    decimation_correction: float = 0.0
    input_units: str = ""
    output_units: str = ""


@dataclass
class StationXMLSensitivity:
    """Overall InstrumentSensitivity block."""

    value: float = 1.0
    frequency: float = 1.0
    input_units: str = ""
    output_units: str = ""
    input_units_description: str = ""
    output_units_description: str = ""


@dataclass
class StationXMLChannel:
    """Parsed FDSN StationXML Channel record including orientation and instrument response."""

    network: str
    station: str
    location: str
    code: str
    latitude: float = 0.0
    longitude: float = 0.0
    elevation: float = 0.0
    depth: float = 0.0
    azimuth: float = 0.0
    dip: float = 0.0
    sample_rate: float = 20.0
    start_date: str = ""
    end_date: str = ""
    start_epoch: Optional[float] = None
    end_epoch: Optional[float] = None
    sensor_description: str = ""
    instrument_sensitivity: Optional[StationXMLSensitivity] = None
    poles_zeros: Optional[StationXMLPolesZeros] = None
    stages: List[StationXMLResponseStage] = field(default_factory=list)
    obspy_response: Optional[Any] = field(default=None, repr=False, compare=False)

    @property
    def stream_name(self) -> str:
        """Return SHM stream identifier '<stat>-<chan1><chan2>-<comp>' in lowercase."""
        ch = (self.code or "BHZ").strip().lower()
        c12 = ch[:2] if len(ch) >= 2 else (ch + "h")[:2]
        cp = ch[2:3] if len(ch) >= 3 else "z"
        return f"{self.station.strip().lower()}-{c12}-{cp}"

    @property
    def seed_id(self) -> str:
        """Return SEED NSLC identifier 'NET.STA.LOC.CHA'."""
        return f"{self.network}.{self.station}.{self.location}.{self.code}"

    def matches_epoch(self, epoch: Optional[float]) -> bool:
        """Return True if epoch falls within [start_epoch, end_epoch] (open bounds allowed)."""
        if epoch is None:
            return True
        if self.start_epoch is not None and epoch < self.start_epoch:
            return False
        if self.end_epoch is not None and epoch > self.end_epoch:
            return False
        return True


@dataclass
class StationXMLStation:
    """Parsed FDSN StationXML Station record."""

    network: str
    code: str
    name: str = ""
    latitude: float = 0.0
    longitude: float = 0.0
    elevation: float = 0.0
    start_date: str = ""
    end_date: str = ""
    start_epoch: Optional[float] = None
    end_epoch: Optional[float] = None
    channels: List[StationXMLChannel] = field(default_factory=list)


@dataclass
class StationXMLInventory:
    """Top-level parsed FDSN StationXML Inventory."""

    source: str = ""
    sender: str = ""
    created: str = ""
    stations: List[StationXMLStation] = field(default_factory=list)
    channels: List[StationXMLChannel] = field(default_factory=list)
    obspy_inventory: Optional[Any] = field(default=None, repr=False, compare=False)

    def get_channel(
        self,
        net: str,
        sta: str,
        loc: str = "",
        cha: str = "",
        epoch: Optional[float] = None,
    ) -> Optional[StationXMLChannel]:
        """Find best-matching channel by NSLC and optional epoch."""
        net_u = (net or "").strip().upper()
        sta_u = (sta or "").strip().upper()
        loc_u = _norm_loc(loc)
        cha_u = (cha or "").strip().upper()

        candidates: List[StationXMLChannel] = []
        for ch in self.channels:
            if net_u and net_u != "*" and ch.network.upper() != net_u:
                continue
            if sta_u and sta_u != "*" and ch.station.upper() != sta_u:
                continue
            if loc_u != "*" and _norm_loc(ch.location) != loc_u:
                continue
            if cha_u and cha_u != "*" and ch.code.upper() != cha_u:
                continue
            if ch.matches_epoch(epoch):
                candidates.append(ch)

        if not candidates and loc_u == "":
            # Fallback if query omitted location code while inventory has a populated one
            for ch in self.channels:
                if net_u and net_u != "*" and ch.network.upper() != net_u:
                    continue
                if sta_u and sta_u != "*" and ch.station.upper() != sta_u:
                    continue
                if cha_u and cha_u != "*" and ch.code.upper() != cha_u:
                    continue
                if ch.matches_epoch(epoch):
                    candidates.append(ch)

        if not candidates:
            return None

        if epoch is None:
            # Prefer currently open epoch (end_epoch is None), otherwise latest start_epoch
            candidates.sort(
                key=lambda c: (
                    1 if c.end_epoch is None else 0,
                    c.start_epoch if c.start_epoch is not None else float("-inf"),
                ),
                reverse=True,
            )
        else:
            candidates.sort(
                key=lambda c: c.start_epoch if c.start_epoch is not None else float("-inf"),
                reverse=True,
            )
        return candidates[0]


def _norm_loc(loc: str) -> str:
    s = (loc or "").strip()
    if s in ("--", ""):
        return ""
    return s.upper()


def _normalize_stationxml_for_obspy(xml_text: str) -> bytes:
    """Validate root element and inject default FDSNStationXML 1.1 namespace if omitted."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid StationXML content: {exc}") from exc
    if _local_tag(root.tag) != "FDSNStationXML":
        raise ValueError(f"Expected root element FDSNStationXML, got {_local_tag(root.tag)!r}")

    # ObsPy read_inventory drops <Channel> elements missing Latitude/Longitude/Elevation/Depth.
    # Fill any omitted coordinates from the parent <Station> (or 0.0) on an XML copy before ObsPy parses it.
    ns_uri = root.tag[1:].split("}", 1)[0] if root.tag.startswith("{") else ""
    def _q(tag: str) -> str:
        return f"{{{ns_uri}}}{tag}" if ns_uri else tag

    modified = False
    for req_tag, req_val in (("Source", "SHM"), ("Created", "2020-01-01T00:00:00Z")):
        if _find_child(root, req_tag) is None:
            el = ET.Element(_q(req_tag))
            el.text = req_val
            root.insert(0, el)
            modified = True

    for net_el in root:
        if _local_tag(net_el.tag) != "Network":
            continue
        for sta_el in net_el:
            if _local_tag(sta_el.tag) != "Station":
                continue
            for tag_name, default_val in (
                ("Latitude", "0.0"),
                ("Longitude", "0.0"),
                ("Elevation", "0.0"),
            ):
                if _find_child(sta_el, tag_name) is None:
                    el = ET.Element(_q(tag_name))
                    el.text = default_val
                    sta_el.insert(0, el)
                    modified = True
            if _find_child(sta_el, "Site") is None:
                site_el = ET.Element(_q("Site"))
                name_el = ET.Element(_q("Name"))
                name_el.text = sta_el.attrib.get("code", "STAT")
                site_el.append(name_el)
                sta_el.insert(0, site_el)
                modified = True
            sta_lat = _child_text(sta_el, "Latitude", "0.0")
            sta_lon = _child_text(sta_el, "Longitude", "0.0")
            sta_elv = _child_text(sta_el, "Elevation", "0.0")
            for cha_el in sta_el:
                if _local_tag(cha_el.tag) != "Channel":
                    continue
                for tag_name, default_val in (
                    ("Latitude", sta_lat),
                    ("Longitude", sta_lon),
                    ("Elevation", sta_elv),
                    ("Depth", "0.0"),
                ):
                    if _find_child(cha_el, tag_name) is None:
                        el = ET.Element(_q(tag_name))
                        el.text = default_val
                        cha_el.insert(0, el)
                        modified = True

    text = ET.tostring(root, encoding="unicode") if modified else xml_text
    if "http://www.fdsn.org/xml/station/1.1" in text[:500]:
        text = text.replace("http://www.fdsn.org/xml/station/1.1", "http://www.fdsn.org/xml/station/1")
    elif "xmlns=" not in text[:500]:
        text = re.sub(
            r"<FDSNStationXML\b",
            '<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1"',
            text,
            count=1,
        )
    return text.encode("utf-8")


def parse_stationxml(xml_or_path: str) -> StationXMLInventory:
    """Parse an FDSN StationXML 1.x document (string or filepath) via ``obspy.read_inventory``."""
    if not xml_or_path or not isinstance(xml_or_path, str):
        raise ValueError("StationXML input must be a non-empty XML string or file path")

    stripped = xml_or_path.lstrip()
    if stripped.startswith("<"):
        xml_bytes = _normalize_stationxml_for_obspy(xml_or_path)
    else:
        if not os.path.isfile(xml_or_path):
            raise FileNotFoundError(f"StationXML file not found: {xml_or_path}")
        with open(xml_or_path, "r", encoding="utf-8", errors="ignore") as fh:
            xml_bytes = _normalize_stationxml_for_obspy(fh.read())

    try:
        obs_inv = read_inventory(io.BytesIO(xml_bytes), format="STATIONXML")
    except Exception as exc:
        raise ValueError(f"Invalid StationXML content: {exc}") from exc

    inv = StationXMLInventory(
        source=str(obs_inv.source or ""),
        sender=str(obs_inv.sender or ""),
        created=obs_inv.created.isoformat() if obs_inv.created is not None else "",
        obspy_inventory=obs_inv,
    )

    for net in obs_inv.networks:
        net_code = (net.code or "").strip().upper()
        for sta in net.stations:
            sta_code = (sta.code or "").strip().upper()
            sta_name = (sta.site.name if sta.site and sta.site.name else sta_code)
            sta_lat = float(sta.latitude) if sta.latitude is not None else 0.0
            sta_lon = float(sta.longitude) if sta.longitude is not None else 0.0
            sta_elev = float(sta.elevation) if sta.elevation is not None else 0.0
            sta_sdate = sta.start_date.isoformat() if sta.start_date is not None else ""
            sta_edate = sta.end_date.isoformat() if sta.end_date is not None else ""

            sta_obj = StationXMLStation(
                network=net_code,
                code=sta_code,
                name=sta_name,
                latitude=sta_lat,
                longitude=sta_lon,
                elevation=sta_elev,
                start_date=sta_sdate,
                end_date=sta_edate,
                start_epoch=float(sta.start_date.timestamp) if sta.start_date is not None else None,
                end_epoch=float(sta.end_date.timestamp) if sta.end_date is not None else None,
            )

            for cha in sta.channels:
                cha_code = (cha.code or "").strip().upper()
                loc_code = (cha.location_code or "").strip()
                cha_sdate = cha.start_date.isoformat() if cha.start_date is not None else sta_sdate
                cha_edate = cha.end_date.isoformat() if cha.end_date is not None else sta_edate
                cha_sep = float(cha.start_date.timestamp) if cha.start_date is not None else sta_obj.start_epoch
                cha_eep = float(cha.end_date.timestamp) if cha.end_date is not None else sta_obj.end_epoch

                sensor_desc = ""
                if cha.sensor is not None:
                    sensor_desc = (cha.sensor.type or cha.sensor.model or cha.sensor.description or "").strip()

                sens_obj: Optional[StationXMLSensitivity] = None
                stages: List[StationXMLResponseStage] = []
                first_pz: Optional[StationXMLPolesZeros] = None

                if cha.response is not None:
                    ins_s = cha.response.instrument_sensitivity
                    if ins_s is not None and ins_s.value is not None:
                        sens_obj = StationXMLSensitivity(
                            value=float(ins_s.value),
                            frequency=float(ins_s.frequency or 1.0),
                            input_units=str(ins_s.input_units or ""),
                            output_units=str(ins_s.output_units or ""),
                            input_units_description=str(ins_s.input_units_description or ""),
                            output_units_description=str(ins_s.output_units_description or ""),
                        )
                    for stg in cha.response.response_stages:
                        pz_obj: Optional[StationXMLPolesZeros] = None
                        cf_obj: Optional[StationXMLCoefficients] = None
                        if isinstance(stg, PolesZerosResponseStage):
                            pz_obj = StationXMLPolesZeros(
                                pz_transfer_function_type=str(stg.pz_transfer_function_type or "LAPLACE (RADIANS/SECOND)"),
                                normalization_factor=float(stg.normalization_factor or 1.0),
                                normalization_frequency=float(stg.normalization_frequency or 1.0),
                                zeros=[complex(z) for z in (stg.zeros or [])],
                                poles=[complex(p) for p in (stg.poles or [])],
                                input_units=str(stg.input_units or ""),
                                output_units=str(stg.output_units or ""),
                                resource_id=str(getattr(stg, "resource_id", "") or ""),
                            )
                            if first_pz is None:
                                first_pz = pz_obj
                        elif isinstance(stg, CoefficientsTypeResponseStage):
                            cf_obj = StationXMLCoefficients(
                                cf_transfer_function_type=str(stg.cf_transfer_function_type or "DIGITAL"),
                                numerator=[float(v) for v in (stg.numerator or [])],
                                denominator=[float(v) for v in (stg.denominator or [])],
                                input_units=str(stg.input_units or ""),
                                output_units=str(stg.output_units or ""),
                            )
                        elif isinstance(stg, FIRResponseStage):
                            cf_obj = StationXMLCoefficients(
                                cf_transfer_function_type="DIGITAL",
                                numerator=[float(v) for v in (stg.coefficients or [])],
                                denominator=[],
                                input_units=str(stg.input_units or ""),
                                output_units=str(stg.output_units or ""),
                            )
                        gain_obj = (
                            StationXMLStageGain(
                                value=float(stg.stage_gain),
                                frequency=float(stg.stage_gain_frequency or 1.0),
                            )
                            if stg.stage_gain is not None
                            else None
                        )
                        stages.append(
                            StationXMLResponseStage(
                                number=int(stg.stage_sequence_number),
                                poles_zeros=pz_obj,
                                coefficients=cf_obj,
                                stage_gain=gain_obj,
                                decimation_input_sample_rate=float(stg.decimation_input_sample_rate) if stg.decimation_input_sample_rate else None,
                                decimation_factor=int(stg.decimation_factor or 1),
                                decimation_offset=int(stg.decimation_offset or 0),
                                decimation_delay=float(stg.decimation_delay or 0.0),
                                decimation_correction=float(stg.decimation_correction or 0.0),
                                input_units=str(stg.input_units or ""),
                                output_units=str(stg.output_units or ""),
                            )
                        )
                    stages.sort(key=lambda s: s.number)

                cha_obj = StationXMLChannel(
                    network=net_code,
                    station=sta_code,
                    location=loc_code,
                    code=cha_code,
                    latitude=float(cha.latitude) if cha.latitude is not None else sta_lat,
                    longitude=float(cha.longitude) if cha.longitude is not None else sta_lon,
                    elevation=float(cha.elevation) if cha.elevation is not None else sta_elev,
                    depth=float(cha.depth) if cha.depth is not None else 0.0,
                    azimuth=float(cha.azimuth) if cha.azimuth is not None else 0.0,
                    dip=float(cha.dip) if cha.dip is not None else 0.0,
                    sample_rate=float(cha.sample_rate) if cha.sample_rate is not None else 20.0,
                    start_date=cha_sdate,
                    end_date=cha_edate,
                    start_epoch=cha_sep,
                    end_epoch=cha_eep,
                    sensor_description=sensor_desc,
                    instrument_sensitivity=sens_obj,
                    poles_zeros=first_pz,
                    stages=stages,
                    obspy_response=cha.response,
                )
                sta_obj.channels.append(cha_obj)
                inv.channels.append(cha_obj)

            inv.stations.append(sta_obj)

    return inv


def _eval_poles_zeros(
    pz: StationXMLPolesZeros,
    freqs: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    """Evaluate a StationXML PolesZeros transfer function via ``scipy.signal``."""
    pz_type = (pz.pz_transfer_function_type or "").strip().upper()
    if "DIGITAL" in pz_type or "Z-TRANSFORM" in pz_type:
        sr = sample_rate if sample_rate > 0 else 20.0
        dt = 1.0 / sr
        wor_n = np.atleast_1d(2.0 * math.pi * freqs * dt).ravel()
        b_z, a_z = signal.zpk2tf(pz.zeros, pz.poles, pz.normalization_factor)
        with np.errstate(divide="ignore", invalid="ignore"):
            _, h = signal.freqz(b_z, a_z, worN=wor_n)
        return np.where(np.isfinite(h), h, 0.0 + 0.0j).astype(np.complex128).reshape(freqs.shape)

    w_eval = (2.0 * math.pi * freqs) if "HERTZ" not in pz_type else freqs
    w_1d = np.atleast_1d(w_eval).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        _, h = signal.freqs_zpk(pz.zeros, pz.poles, pz.normalization_factor, worN=w_1d)
    return np.where(np.isfinite(h), h, 0.0 + 0.0j).astype(np.complex128).reshape(freqs.shape)


def _eval_horner(coeffs: Sequence[float], x: np.ndarray) -> np.ndarray:
    """Evaluate sum_{k=0}^{N-1} coeffs[k] * x^k using Horner's method."""
    acc = np.zeros(x.shape, dtype=np.complex128)
    for c in reversed(coeffs):
        acc = acc * x + float(c)
    return acc


def eval_stationxml_response(
    channel: StationXMLChannel,
    freqs_hz: Union[np.ndarray, Sequence[float], float],
    include_sensitivity: bool = True,
) -> np.ndarray:
    """Evaluate complex instrument frequency response H(f) in NumPy at freqs_hz.

    Supports multi-stage StationXML responses containing:
    - PolesZeros (`LAPLACE (RADIANS/SECOND)`, `LAPLACE (HERTZ)`, `DIGITAL (Z-TRANSFORM)`)
    - Coefficients (FIR / IIR rational digital filter in z^-1)
    - StageGain and overall InstrumentSensitivity scaling.
    """
    f_arr = np.asarray(freqs_hz, dtype=np.float64)
    scalar_input = f_arr.ndim == 0
    freqs = np.atleast_1d(f_arr).astype(np.float64)

    if (
        include_sensitivity
        and getattr(channel, "obspy_response", None) is not None
        and getattr(channel.obspy_response, "response_stages", None)
    ):
        try:
            resp_obs = channel.obspy_response.get_evalresp_response_for_frequencies(
                freqs, output="DEF"
            )
            resp_arr = np.asarray(resp_obs, dtype=np.complex128)
            if resp_arr.shape == freqs.shape and np.all(np.isfinite(resp_arr)):
                return resp_arr[0] if scalar_input else resp_arr
        except Exception:
            pass

    resp = np.ones(freqs.shape, dtype=np.complex128)
    has_stage_gain = False

    if channel.stages:
        for stg in channel.stages:
            stg_resp = np.ones(freqs.shape, dtype=np.complex128)
            sr = (
                stg.decimation_input_sample_rate
                if stg.decimation_input_sample_rate and stg.decimation_input_sample_rate > 0
                else (channel.sample_rate if channel.sample_rate > 0 else 20.0)
            )

            if stg.poles_zeros is not None:
                stg_resp = stg_resp * _eval_poles_zeros(stg.poles_zeros, freqs, sr)

            elif stg.coefficients is not None:
                cf = stg.coefficients
                dt = 1.0 / sr
                z_inv = np.exp(-1j * 2.0 * math.pi * freqs * dt)

                if cf.numerator:
                    num = _eval_horner(cf.numerator, z_inv)
                else:
                    num = np.ones(freqs.shape, dtype=np.complex128)

                if cf.denominator:
                    den = _eval_horner(cf.denominator, z_inv)
                else:
                    den = np.ones(freqs.shape, dtype=np.complex128)

                cf_val = np.zeros(freqs.shape, dtype=np.complex128)
                mask = np.abs(den) > 1e-30
                cf_val[mask] = num[mask] / den[mask]
                stg_resp = stg_resp * cf_val

            if stg.stage_gain is not None:
                has_stage_gain = True
                if include_sensitivity:
                    stg_resp = stg_resp * float(stg.stage_gain.value)

            resp = resp * stg_resp
    elif channel.poles_zeros is not None:
        sr = channel.sample_rate if channel.sample_rate > 0 else 20.0
        resp = resp * _eval_poles_zeros(channel.poles_zeros, freqs, sr)

    if include_sensitivity and not has_stage_gain and channel.instrument_sensitivity is not None:
        resp = resp * float(channel.instrument_sensitivity.value)

    if scalar_input:
        return resp[0]
    return resp

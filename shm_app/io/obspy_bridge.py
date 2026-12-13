"""Bidirectional conversion helpers between SHM ``Trace`` and ObsPy ``Trace``/``Stream``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence
import numpy as np
from obspy import Stream as ObsPyStream
from obspy import Trace as ObsPyTrace
from obspy import UTCDateTime

from shm_app.core.models import Trace

if TYPE_CHECKING:
    from shm_app.core.config_station import SHMConfig


def shm_trace_to_obspy(tr: Trace, *, raw_counts: bool = False) -> ObsPyTrace:
    """Convert an SHM :class:`Trace` into an :class:`obspy.Trace`.

    When ``raw_counts=True`` and ``tr.calib > 0``, divides ``tr.data`` by ``tr.calib``
    so ObsPy ``remove_response()`` can operate on raw digital counts.
    """
    data = np.asarray(tr.data, dtype=np.float64)
    if raw_counts and tr.calib > 0.0:
        data = data / float(tr.calib)

    obs_tr = ObsPyTrace(data=data.copy())
    obs_tr.stats.network = (tr.network or "")[:2].upper()
    obs_tr.stats.station = (tr.station or "STAT")[:5].upper()
    obs_tr.stats.location = "" if (tr.locid or "").strip() in ("", "--") else tr.locid.strip()[:2].upper()
    obs_tr.stats.channel = tr.channel3
    obs_tr.stats.delta = float(tr.delta) if tr.delta > 0.0 else 0.05
    obs_tr.stats.starttime = UTCDateTime(float(tr.start_epoch))
    obs_tr.stats.calib = float(tr.calib) if tr.calib > 0.0 else 1.0
    if getattr(tr, "obspy_response", None) is not None:
        obs_tr.stats.response = tr.obspy_response
    return obs_tr


def obspy_trace_to_shm(
    obs_tr: ObsPyTrace,
    *,
    calib: Optional[float] = None,
    config: Optional["SHMConfig"] = None,
    source_path: str = "",
) -> Trace:
    """Convert an :class:`obspy.Trace` into an SHM :class:`Trace` (scaled to nm/s)."""
    st = obs_tr.stats
    cha = (st.channel or "BHZ").strip().upper()
    chan1 = cha[0:1] or "B"
    chan2 = cha[1:2] or "H"
    comp = cha[2:3] or "Z"
    net = (st.network or "").strip().upper()
    sta = (st.station or "STAT").strip().upper()
    loc = (st.location or "").strip().upper()
    if loc == "--":
        loc = ""

    start_ep = float(st.starttime.timestamp)
    dt = float(st.delta)
    eff_calib = float(calib) if calib is not None else float(getattr(st, "calib", 1.0) or 1.0)
    if eff_calib <= 0.0:
        eff_calib = 1.0

    data = np.asarray(obs_tr.data, dtype=np.float64) * eff_calib
    tr = Trace(
        data=data,
        delta=dt,
        station=sta,
        comp=comp,
        chan1=chan1,
        chan2=chan2,
        network=net,
        locid=loc,
        start_epoch=start_ep,
        calib=eff_calib,
        source_path=source_path,
        obspy_response=getattr(st, "response", None),
    )
    if config is not None:
        ch_meta = config.get_channel_metadata(net, sta, loc, cha, epoch=start_ep)
        if ch_meta is not None:
            tr.lat = ch_meta.latitude
            tr.lon = ch_meta.longitude
            tr.extra_headers["azimuth"] = ch_meta.azimuth
            tr.extra_headers["dip"] = ch_meta.dip
            tr.extra_headers["station_lat"] = ch_meta.latitude
            tr.extra_headers["station_lon"] = ch_meta.longitude
            tr.extra_headers["station_elev"] = ch_meta.elevation
            tr.extra_headers["channel_depth_m"] = ch_meta.depth
            if tr.obspy_response is None:
                tr.obspy_response = getattr(ch_meta, "obspy_response", None)
        if tr.lat == 0.0 and tr.lon == 0.0:
            st_info = config.get_station(sta)
            tr.lat = st_info.lat
            tr.lon = st_info.lon
    return tr


def shm_traces_to_stream(traces: Sequence[Trace], *, raw_counts: bool = False) -> ObsPyStream:
    """Convert a sequence of SHM :class:`Trace` objects to an :class:`obspy.Stream`."""
    return ObsPyStream([shm_trace_to_obspy(tr, raw_counts=raw_counts) for tr in traces])

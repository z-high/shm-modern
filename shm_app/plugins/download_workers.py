"""Background QThread workers and table helpers for FDSN / BGR waveform download."""

from __future__ import annotations

import threading
from typing import Optional, Sequence

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QTableWidgetItem

from shm_app.core.config_station import SHMConfig
from shm_app.plugins.bgr_fetch import (
    BGR_FDSN_DATASELECT_URL,
    DEFAULT_CHANNEL_PRIORITIES,
    DEFAULT_DOWNLOAD_DIR,
    DiscoveredStation,
    MassDownloadSpec,
    StationDownloadResult,
    StationFetchTarget,
    discover_mass_download_stations,
    discovered_to_fetch_targets,
    fetch_bgr_waveforms,
    fetch_fdsn_waveforms,
    mass_download_waveforms,
    query_available_stations,
)


class _NumericTableItem(QTableWidgetItem):
    """QTableWidgetItem that sorts numerically by UserRole when available."""

    def __init__(self, text: str, sort_value: float) -> None:
        super().__init__(text)
        self.setData(Qt.ItemDataRole.UserRole, float(sort_value))

    def __lt__(self, other: QTableWidgetItem) -> bool:
        a = self.data(Qt.ItemDataRole.UserRole)
        b = other.data(Qt.ItemDataRole.UserRole)
        if a is not None and b is not None:
            try:
                return float(a) < float(b)
            except (TypeError, ValueError):
                pass
        return super().__lt__(other)


class BGRDownloadWorker(QThread):
    """Background worker running fetch_bgr_waveforms / fetch_fdsn_waveforms."""

    progress = pyqtSignal(int, int, str)
    finished_summary = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        *,
        stations: Sequence[str],
        channels: Sequence[str],
        start_time: float,
        end_time: float,
        output_dir: str,
        network: str = "GR",
        location: str = "*",
        base_url: str = BGR_FDSN_DATASELECT_URL,
        write_sfd: bool = True,
        download_stationxml: bool = True,
        station_targets: Optional[Sequence[StationFetchTarget]] = None,
        config: Optional[SHMConfig] = None,
        duration: Optional[float] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._stations = list(stations)
        self._channels = list(channels)
        self._start_time = float(start_time)
        self._end_time = float(end_time)
        self._duration = float(duration) if duration is not None else max(1.0, self._end_time - self._start_time)
        self._output_dir = str(output_dir)
        self._network = str(network)
        self._location = str(location)
        self._base_url = str(base_url)
        self._write_sfd = bool(write_sfd)
        self._download_stationxml = bool(download_stationxml)
        self._station_targets = list(station_targets) if station_targets is not None else None
        self._config = config
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def _emit_progress(self, idx: int, total: int, res: StationDownloadResult) -> None:
        msg = f"[{idx}/{total}] {res.network}.{res.station}: {res.status} ({res.n_traces} traces)"
        self.progress.emit(idx, total, msg)

    def run(self) -> None:
        try:
            if self._station_targets:
                summary = fetch_fdsn_waveforms(
                    targets=self._station_targets,
                    start_time=self._start_time,
                    duration=self._duration,
                    output_dir=self._output_dir,
                    build_sfd=self._write_sfd,
                    config=self._config,
                    progress_cb=self._emit_progress,
                    cancel_check=self._cancel_event.is_set,
                    download_stationxml=self._download_stationxml,
                )
            else:
                summary = fetch_bgr_waveforms(
                    stations=self._stations,
                    start_time=self._start_time,
                    duration=self._duration,
                    output_dir=self._output_dir,
                    network=self._network,
                    channels=self._channels,
                    location=self._location,
                    base_url=self._base_url,
                    build_sfd=self._write_sfd,
                    config=self._config,
                    progress_cb=self._emit_progress,
                    cancel_check=self._cancel_event.is_set,
                    download_stationxml=self._download_stationxml,
                )
            self.finished_summary.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))


class StationDiscoveryWorker(QThread):
    """Background worker querying FDSN Station-WS for available stations and metadata."""

    finished_stations = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(
        self,
        *,
        network: str,
        start_time: float,
        end_time: float,
        base_url: str,
        channels: Sequence[str] = ("BHZ", "BHN", "BHE"),
        location: str = "*",
        config: Optional[SHMConfig] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._network = str(network)
        self._start_time = float(start_time)
        self._end_time = float(end_time)
        self._base_url = str(base_url)
        self._channels = list(channels)
        self._location = str(location)
        self._config = config

    def run(self) -> None:
        try:
            duration = max(1.0, self._end_time - self._start_time)
            stations = query_available_stations(
                network=self._network,
                start_time=self._start_time,
                duration=duration,
                channels=self._channels,
                location=self._location,
                dataselect_url=self._base_url,
                config=self._config,
            )
            self.finished_stations.emit(stations)
        except Exception as exc:
            self.failed.emit(str(exc))


class MassDiscoveryWorker(QThread):
    """Background worker discovering multi-provider stations inside a radius ring."""

    progress = pyqtSignal(int, int, str)
    finished_discovery = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        spec: MassDownloadSpec,
        *,
        config: Optional[SHMConfig] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._spec = spec
        self._config = config
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            result = discover_mass_download_stations(
                self._spec,
                config=self._config,
                progress_cb=lambda msg: self.progress.emit(0, 0, msg),
                cancel_check=self._cancel_event.is_set,
            )
            self.finished_discovery.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class MassDownloadWorker(QThread):
    """Background worker running multi-provider mass_download_waveforms."""

    progress = pyqtSignal(int, int, str)
    finished_summary = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        spec: MassDownloadSpec,
        *,
        output_dir: str = DEFAULT_DOWNLOAD_DIR,
        config: Optional[SHMConfig] = None,
        selected_stations: Optional[Sequence[DiscoveredStation]] = None,
        channel_priorities: Sequence[str] = DEFAULT_CHANNEL_PRIORITIES,
        write_sfd: bool = True,
        download_stationxml: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._spec = spec
        self._output_dir = str(output_dir)
        self._config = config
        self._selected = list(selected_stations) if selected_stations is not None else None
        self._channel_priorities = list(channel_priorities)
        self._write_sfd = bool(write_sfd)
        self._download_stationxml = bool(download_stationxml)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def _emit_progress(self, idx: int, total: int, res: StationDownloadResult) -> None:
        msg = f"[{idx}/{total}] {res.network}.{res.station}: {res.status} ({res.n_traces} traces)"
        self.progress.emit(idx, total, msg)

    def run(self) -> None:
        try:
            targets = None
            if self._selected:
                targets = discovered_to_fetch_targets(
                    self._selected,
                    fallback_channels=self._spec.channels,
                    fallback_location=self._spec.location,
                )
            discovery_res, summary = mass_download_waveforms(
                self._spec,
                output_dir=self._output_dir,
                targets=targets,
                build_sfd=self._write_sfd,
                config=self._config,
                discovery_cb=lambda msg: self.progress.emit(0, 0, msg),
                progress_cb=self._emit_progress,
                cancel_check=self._cancel_event.is_set,
            )
            self.finished_summary.emit(summary, discovery_res)
        except Exception as exc:
            self.failed.emit(str(exc))

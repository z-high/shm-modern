"""Qt dialog for downloading Mini-SEED & StationXML waveforms via FDSN-WS."""

from __future__ import annotations

import datetime
import os
from typing import Dict, List, Optional, Sequence, Tuple

from PyQt6.QtCore import QDate, Qt, QTime, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from shm_app.core.config_station import SHMConfig, get_config, parse_station_list
from shm_app.core.models import parse_sh_time
from shm_app.gui.collapsible import CollapsibleSection
from shm_app.gui.ui_helpers import apply_c_locale, disable_button_autodefault
from shm_app.plugins.bgr_fetch import (
    BGR_FDSN_DATASELECT_URL,
    DEFAULT_DOWNLOAD_DIR,
    GERMAN_NETWORK_PRESETS,
    BGRFetchSummary,
    DiscoveredStation,
    MassDiscoveryResult,
    StationFetchTarget,
    discovered_to_fetch_targets,
    expand_channels,
)
from shm_app.plugins.download_workers import (
    BGRDownloadWorker,
    MassDiscoveryWorker,
    MassDownloadWorker,
    StationDiscoveryWorker,
)
from shm_app.plugins.mass_download_tab import _MassDownloadTabMixin

__all__ = [
    "BGRDownloadWorker",
    "StationDiscoveryWorker",
    "MassDiscoveryWorker",
    "MassDownloadWorker",
    "BGRFetchDialog",
]


class BGRFetchDialog(_MassDownloadTabMixin, QDialog):
    """GUI dialog for downloading waveforms from BGR / EIDA / IRIS FDSN-WS."""

    waveformsDownloaded = pyqtSignal(list, bool, str)  # traces, append_mode, message
    waveformsReady = pyqtSignal(list, bool, object)  # file_paths, append, summary

    def __init__(
        self,
        config: Optional[SHMConfig] = None,
        *,
        view_window: Optional[Tuple[float, float]] = None,
        origin_str: str = "",
        workspace_stations: Optional[Sequence[str]] = None,
        event_coords: Optional[Tuple[float, float]] = None,
        initial_mode: str = "networks",
        engine=None,
        output_dir: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config or get_config()
        self.engine = engine
        self._view_window = view_window
        self._workspace_stations = [str(s).strip().upper() for s in (workspace_stations or []) if str(s).strip()]
        self._default_output_dir = output_dir or DEFAULT_DOWNLOAD_DIR
        self._worker: Optional[BGRDownloadWorker | MassDownloadWorker] = None
        self._discovery_worker: Optional[StationDiscoveryWorker] = None
        self._mass_discovery_worker: Optional[MassDiscoveryWorker] = None
        self._discovered_map: Dict[str, DiscoveredStation] = {}
        self._syncing_time = False
        self._origin_str: str = (origin_str or "").strip()
        self._origin_lat: Optional[float] = float(event_coords[0]) if event_coords else None
        self._origin_lon: Optional[float] = float(event_coords[1]) if event_coords else None

        self.setWindowTitle("Waveform Downloader (FDSN / Mass Download)")
        self.setMinimumSize(780, 560)
        self.resize(900, 640)

        self._build_ui()
        self._apply_network_preset(0)
        self._init_default_times()
        if event_coords is not None:
            self.set_mass_center(float(event_coords[0]), float(event_coords[1]))
        if initial_mode:
            self.set_mode(initial_mode)
        disable_button_autodefault(self)
        apply_c_locale(self)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # --- Header Banner ---
        banner = QFrame()
        banner.setStyleSheet(
            "QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }"
        )
        banner_lay = QHBoxLayout(banner)
        banner_lay.setContentsMargins(10, 6, 10, 6)
        title_lbl = QLabel(
            "<b>FDSN Waveform Download</b> — "
            "Query networks/arrays or discover stations by radius across EIDA &amp; IRIS."
        )
        title_lbl.setStyleSheet("color: #e6edf3; border: none; background: transparent;")
        title_lbl.setWordWrap(True)
        banner_lay.addWidget(title_lbl, 1)
        root.addWidget(banner)

        # --- Shared Time Window & Channels Card ---
        tc_frame = QFrame()
        tc_frame.setStyleSheet(
            "QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }"
        )
        tc_grid = QGridLayout(tc_frame)
        tc_grid.setContentsMargins(10, 8, 10, 8)
        tc_grid.setSpacing(6)

        tc_grid.addWidget(QLabel("Start (UTC):"), 0, 0)
        self.start_date_edit = QDateEdit()
        self.start_date_edit.setCalendarPopup(True)
        self.start_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.start_date_edit.dateChanged.connect(self._on_start_or_dur_changed)
        tc_grid.addWidget(self.start_date_edit, 0, 1)

        self.start_time_edit = QTimeEdit()
        self.start_time_edit.setDisplayFormat("HH:mm:ss")
        self.start_time_edit.timeChanged.connect(self._on_start_or_dur_changed)
        tc_grid.addWidget(self.start_time_edit, 0, 2)

        tc_grid.addWidget(QLabel("Duration (s):"), 0, 3)
        self.dur_spin = QDoubleSpinBox()
        self.dur_spin.setRange(1.0, 86400.0 * 7)
        self.dur_spin.setDecimals(1)
        self.dur_spin.setValue(600.0)
        self.dur_spin.setSingleStep(60.0)
        self.dur_spin.valueChanged.connect(self._on_start_or_dur_changed)
        tc_grid.addWidget(self.dur_spin, 0, 4)

        self.dur_human_lbl = QLabel("(10 min)")
        self.dur_human_lbl.setStyleSheet("color: #8b949e; min-width: 65px;")
        tc_grid.addWidget(self.dur_human_lbl, 0, 5)

        btn_origin = QPushButton("From Origin")
        btn_origin.setToolTip("Fill start time (origin - 60 s) from loaded event")
        btn_origin.clicked.connect(self._fill_from_origin)
        tc_grid.addWidget(btn_origin, 0, 6)

        tc_grid.addWidget(QLabel("End (UTC):"), 1, 0)
        self.end_date_edit = QDateEdit()
        self.end_date_edit.setCalendarPopup(True)
        self.end_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.end_date_edit.dateChanged.connect(self._on_end_changed)
        tc_grid.addWidget(self.end_date_edit, 1, 1)

        self.end_time_edit = QTimeEdit()
        self.end_time_edit.setDisplayFormat("HH:mm:ss")
        self.end_time_edit.timeChanged.connect(self._on_end_changed)
        tc_grid.addWidget(self.end_time_edit, 1, 2)

        tc_grid.addWidget(QLabel("Channels:"), 1, 3)
        self.chan_combo = QComboBox()
        self.chan_combo.setMinimumWidth(170)
        self.chan_combo.view().setMinimumWidth(220)
        for label, code in [
            ("All Broadband (HH+BH)", "HH,BH"),
            ("Broadband High (HH*)", "HH"),
            ("Broadband (BH*)", "BH"),
            ("Short Period (EH*)", "EH"),
            ("Short Period (SH*)", "SH"),
            ("Long Period (LH*)", "LH"),
            ("Wildcard (*)", "*"),
        ]:
            self.chan_combo.addItem(label, code)
        tc_grid.addWidget(self.chan_combo, 1, 4)

        comp_row = QHBoxLayout()
        comp_row.setSpacing(6)
        self.chk_z = QCheckBox("Z")
        self.chk_z.setChecked(True)
        self.chk_n = QCheckBox("N")
        self.chk_n.setChecked(True)
        self.chk_e = QCheckBox("E")
        self.chk_e.setChecked(True)
        comp_row.addWidget(self.chk_z)
        comp_row.addWidget(self.chk_n)
        comp_row.addWidget(self.chk_e)
        tc_grid.addLayout(comp_row, 1, 5)

        self.location_combo = QComboBox()
        self.location_combo.setMinimumWidth(120)
        self.location_combo.addItem("Loc: * (All)", "*")
        self.location_combo.addItem("Loc: 00", "00")
        self.location_combo.addItem("Loc: -- (Empty)", "--")
        self.location_combo.addItem("Loc: 10", "10")
        tc_grid.addWidget(self.location_combo, 1, 6)

        root.addWidget(tc_frame)

        # --- Mode Tabs ---
        self.mode_tabs = QTabWidget()
        self.mode_tabs.addTab(self._build_network_tab(), "Networks && Stations")
        self.mode_tabs.addTab(self._build_mass_tab(), "Mass Download (Radius)")
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        root.addWidget(self.mode_tabs, 1)

        # --- Collapsible Output & Loading Options ---
        self.sec_output = CollapsibleSection("Output && Loading Options", expanded=False)
        out_grid = QGridLayout()
        out_grid.setSpacing(6)

        out_grid.addWidget(QLabel("Output Folder:"), 0, 0)
        self.out_dir_edit = QLineEdit(self._default_output_dir)
        self.out_dir_edit.textChanged.connect(self._update_output_summary)
        out_grid.addWidget(self.out_dir_edit, 0, 1, 1, 3)

        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse_output_dir)
        out_grid.addWidget(btn_browse, 0, 4)

        opts_row = QHBoxLayout()
        self.chk_autoload = QCheckBox("Auto-load into workspace")
        self.chk_autoload.setChecked(True)
        self.chk_autoload.toggled.connect(self._update_output_summary)
        opts_row.addWidget(self.chk_autoload)

        self.chk_append = QCheckBox("Append to existing traces")
        self.chk_append.setChecked(False)
        opts_row.addWidget(self.chk_append)

        self.chk_sfd = QCheckBox("Write sfdfile.sfd")
        self.chk_sfd.setChecked(True)
        opts_row.addWidget(self.chk_sfd)

        self.chk_stationxml = QCheckBox("Download StationXML")
        self.chk_stationxml.setChecked(True)
        self.chk_stationxml.toggled.connect(self._update_output_summary)
        opts_row.addWidget(self.chk_stationxml)
        opts_row.addStretch(1)
        out_grid.addLayout(opts_row, 1, 0, 1, 5)

        self.sec_output.add_layout(out_grid)
        root.addWidget(self.sec_output)
        self._update_output_summary()

        # --- Progress, Status & Log ---
        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        self.log_box.setVisible(False)
        root.addWidget(self.log_box)

        # --- Bottom Action Buttons ---
        btn_row = QHBoxLayout()
        self.btn_toggle_log = QPushButton("Show Log")
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.toggled.connect(self._toggle_log)
        btn_row.addWidget(self.btn_toggle_log)

        btn_row.addStretch(1)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_download)
        btn_row.addWidget(self.btn_cancel)

        self.btn_download = QPushButton("Download Waveforms")
        self.btn_download.setMinimumHeight(32)
        self.btn_download.setProperty("primary", True)
        self.btn_download.clicked.connect(self._start_download)
        btn_row.addWidget(self.btn_download)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_close)

        root.addLayout(btn_row)

    def _build_network_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # --- Network & Preset Toolbar ---
        net_row = QHBoxLayout()
        net_row.addWidget(QLabel("Network:"))
        self.network_combo = QComboBox()
        self.network_combo.setMinimumWidth(130)
        for preset in GERMAN_NETWORK_PRESETS.values():
            idx = self.network_combo.count()
            self.network_combo.addItem(preset.code, preset.code)
            self.network_combo.setItemData(idx, f"{preset.code} — {preset.label}", Qt.ItemDataRole.ToolTipRole)
        self.network_combo.currentIndexChanged.connect(self._apply_network_preset)
        net_row.addWidget(self.network_combo)

        btn_discover = QPushButton("Query Online Stations")
        btn_discover.setToolTip("Query FDSN Station-WS for active stations in selected network")
        btn_discover.clicked.connect(self._start_station_discovery)
        net_row.addWidget(btn_discover)

        btn_all = QPushButton("All")
        btn_all.clicked.connect(lambda: self._set_all_stations_checked(True))
        net_row.addWidget(btn_all)

        btn_none = QPushButton("None")
        btn_none.clicked.connect(lambda: self._set_all_stations_checked(False))
        net_row.addWidget(btn_none)

        btn_grf = QPushButton("GRF")
        btn_grf.clicked.connect(lambda: self._apply_station_preset(GERMAN_NETWORK_PRESETS["GR"].stations[:13]))
        net_row.addWidget(btn_grf)

        btn_geress = QPushButton("GERESS")
        btn_geress.clicked.connect(lambda: self._apply_station_preset(["GEC2", "GEA0", "GEA1", "GEA2", "GEA3"]))
        net_row.addWidget(btn_geress)

        self.btn_workspace = QPushButton(f"Workspace ({len(self._workspace_stations)})")
        self.btn_workspace.setToolTip("Select stations currently loaded in workspace")
        self.btn_workspace.setEnabled(bool(self._workspace_stations))
        self.btn_workspace.clicked.connect(lambda: self._apply_station_preset(self._workspace_stations))
        net_row.addWidget(self.btn_workspace)

        net_row.addStretch(1)
        layout.addLayout(net_row)

        # --- Station Checkbox Grid ---
        self.station_grid_widget = QWidget()
        self.station_grid = QGridLayout(self.station_grid_widget)
        self.station_grid.setContentsMargins(4, 4, 4, 4)
        self.station_grid.setSpacing(4)
        self.station_checks: Dict[str, QCheckBox] = {}
        layout.addWidget(self.station_grid_widget)

        # --- Collapsible Advanced Extra Stations & Endpoint ---
        self.sec_advanced = CollapsibleSection(
            "Advanced: Extra Stations && Custom Endpoint",
            expanded=False,
        )
        adv_grid = QGridLayout()
        adv_grid.setSpacing(6)

        adv_grid.addWidget(QLabel("Extra Stations:"), 0, 0)
        self.extra_stations_edit = QLineEdit()
        self.extra_stations_edit.setPlaceholderText("e.g. WET, FUR, BFO or GR.WET")
        self.extra_stations_edit.textChanged.connect(self._update_advanced_summary)
        adv_grid.addWidget(self.extra_stations_edit, 0, 1)

        adv_grid.addWidget(QLabel("FDSN Endpoint:"), 1, 0)
        self.url_edit = QLineEdit(BGR_FDSN_DATASELECT_URL)
        self.url_edit.setPlaceholderText("https://eida.bgr.de/fdsnws/dataselect/1/query")
        self.url_edit.textChanged.connect(self._update_advanced_summary)
        adv_grid.addWidget(self.url_edit, 1, 1)

        self.sec_advanced.add_layout(adv_grid)
        layout.addWidget(self.sec_advanced)
        layout.addStretch(1)
        return tab

    # ------------------------------------------------------------------
    # Mode & Summary Helpers
    # ------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        m = (mode or "").strip().lower()
        self.mode_tabs.setCurrentIndex(1 if m in ("mass", "radius") else 0)

    def is_mass_mode(self) -> bool:
        return self.mode_tabs.currentIndex() == 1

    def _on_mode_tab_changed(self, idx: int) -> None:
        if idx == 1:
            self.btn_download.setText("Run Mass Download")
        else:
            self.btn_download.setText("Download Waveforms")

    def _update_output_summary(self) -> None:
        folder = os.path.basename(self.out_dir_edit.text().strip().rstrip("/\\")) or self.out_dir_edit.text().strip()
        flags = []
        if self.chk_autoload.isChecked():
            flags.append("auto-load")
        if self.chk_stationxml.isChecked():
            flags.append("StationXML")
        self.sec_output.set_summary(f"{folder} ({', '.join(flags) if flags else 'manual'})")

    def _update_advanced_summary(self) -> None:
        extra = (self.extra_stations_edit.text() or "").strip()
        url = (self.url_edit.text() or "").strip()
        host = url.split("//")[-1].split("/")[0] if url else ""
        parts = [host] if host else []
        if extra:
            parts.append(f"+{extra}")
        self.sec_advanced.set_summary(" • ".join(parts))

    # ------------------------------------------------------------------
    # Station Preset & Discovery (Tab 0)
    # ------------------------------------------------------------------
    def _apply_network_preset(self, index: int) -> None:
        code = self.network_combo.itemData(index)
        preset = GERMAN_NETWORK_PRESETS.get(code)
        if preset is None:
            return
        self.url_edit.setText(preset.dataselect_url)
        default_checked = set(preset.stations[:13]) if preset.code == "GR" else set(preset.stations)
        self._rebuild_station_grid(preset.stations, default_checked=default_checked)
        self._update_advanced_summary()

    def _rebuild_station_grid(
        self,
        stations: Sequence[str],
        *,
        default_checked: Optional[set[str]] = None,
    ) -> None:
        while self.station_grid.count():
            item = self.station_grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.station_checks.clear()

        cols = 7
        for idx, sta in enumerate(stations):
            chk = QCheckBox(sta)
            checked = (sta in default_checked) if default_checked is not None else (idx < 6)
            chk.setChecked(checked)
            self.station_checks[sta] = chk
            self.station_grid.addWidget(chk, idx // cols, idx % cols)

    def _set_all_stations_checked(self, checked: bool) -> None:
        for chk in self.station_checks.values():
            chk.setChecked(checked)

    def _apply_station_preset(self, names: Sequence[str]) -> None:
        wanted = {s.strip().upper() for s in names if s.strip()}
        for code, chk in self.station_checks.items():
            chk.setChecked(code.upper() in wanted)

    def selected_stations(self) -> List[str]:
        chosen = [code for code, chk in self.station_checks.items() if chk.isChecked()]
        extra = parse_station_list(self.extra_stations_edit.text())
        seen = set(chosen)
        for tok in extra:
            if tok not in seen:
                chosen.append(tok)
                seen.add(tok)
        return chosen

    def selected_channels(self) -> List[str]:
        band_raw = self.chan_combo.currentData() or "HH"
        bands = [b.strip() for b in str(band_raw).split(",") if b.strip()]
        comps = []
        if self.chk_z.isChecked():
            comps.append("Z")
        if self.chk_n.isChecked():
            comps.append("N")
        if self.chk_e.isChecked():
            comps.append("E")
        return expand_channels(bands, comps)

    def _start_station_discovery(self) -> None:
        if self._discovery_worker is not None and self._discovery_worker.isRunning():
            return
        net = self.network_combo.currentData() or "GR"
        url = self.url_edit.text().strip() or BGR_FDSN_DATASELECT_URL
        self.status_label.setText(f"Querying online stations for network {net}...")
        worker = StationDiscoveryWorker(
            network=net,
            start_time=self.start_epoch(),
            end_time=self.end_epoch(),
            base_url=url,
            channels=self.selected_channels() or ("BHZ", "BHN", "BHE"),
            location=self.location_combo.currentData() or "*",
            config=self.config,
            parent=self,
        )
        self._discovery_worker = worker
        worker.finished_stations.connect(self._on_station_discovery_finished)
        worker.failed.connect(lambda err: self.status_label.setText(f"Station query failed: {err}"))
        worker.start()

    def _on_station_discovery_finished(self, stations: List[DiscoveredStation]) -> None:
        if not stations:
            self.status_label.setText("No active stations returned for the selected network/time.")
            return
        self._discovered_map = {s.station: s for s in stations}
        codes = [s.station for s in stations]
        prev = set(self.selected_stations())
        self._rebuild_station_grid(codes, default_checked=prev or set(codes[:8]))
        for code, chk in self.station_checks.items():
            st = self._discovered_map.get(code)
            if st is not None:
                tip = f"{st.network}.{st.station}"
                if st.site_name:
                    tip += f" — {st.site_name}"
                if abs(st.lat) > 1e-6 or abs(st.lon) > 1e-6:
                    tip += f" ({st.lat:.3f}, {st.lon:.3f})"
                chk.setToolTip(tip)
        self.status_label.setText(f"Discovered {len(stations)} active station(s).")

    # ------------------------------------------------------------------
    # Time Window Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _format_duration_label(secs: float) -> str:
        total = max(0, int(round(float(secs))))
        if total < 60:
            return f"({total} s)"
        m, s = divmod(total, 60)
        if m < 60:
            return f"({m} min {s} s)" if s else f"({m} min)"
        h, m = divmod(m, 60)
        if m and s:
            return f"({h} h {m} min {s} s)"
        if m:
            return f"({h} h {m} min)"
        return f"({h} h)"

    def _init_default_times(self) -> None:
        if self._view_window is not None:
            try:
                t_start, dur = self._view_window
                self.set_time_window(float(t_start), max(1.0, float(dur)))
                return
            except Exception:
                pass
        if self._origin_str and self._fill_from_origin(quiet=True):
            return
        if self.engine is not None and self._fill_from_origin(quiet=True):
            return
        now = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=2)
        self.set_time_window(now.timestamp(), 600)

    def _parse_origin_epoch(self, raw: str) -> float:
        s = (raw or "").strip()
        if not s:
            raise ValueError("No event origin time available.")
        try:
            return float(parse_sh_time(s))
        except Exception:
            dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            return dt.timestamp()

    def _fill_from_origin(self, quiet: bool = False) -> bool:
        t0 = None
        if self._origin_str:
            try:
                t0 = self._parse_origin_epoch(self._origin_str)
            except Exception as exc:
                self.status_label.setText(f"Invalid origin timestamp: {self._origin_str}")
                if not quiet:
                    QMessageBox.warning(self, "Invalid Origin Time", f"Could not parse origin time '{self._origin_str}': {exc}")
                return False
        elif self.engine is not None:
            cur_p = getattr(self.engine, "current_params", None)
            evt = getattr(self.engine, "current_event", None)
            if cur_p is not None and getattr(cur_p, "origin", ""):
                try:
                    t0 = self._parse_origin_epoch(str(cur_p.origin))
                    self._origin_str = str(cur_p.origin)
                except Exception as exc:
                    if not quiet:
                        QMessageBox.warning(self, "Invalid Origin Time", str(exc))
                    return False
                if getattr(cur_p, "lat", 0.0) or getattr(cur_p, "lon", 0.0):
                    self._origin_lat = float(cur_p.lat)
                    self._origin_lon = float(cur_p.lon)
            elif evt is not None and getattr(evt, "origin_time", None):
                try:
                    t0 = self._parse_origin_epoch(str(evt.origin_time))
                    self._origin_str = str(evt.origin_time)
                except Exception as exc:
                    if not quiet:
                        QMessageBox.warning(self, "Invalid Origin Time", str(exc))
                    return False
                self._origin_lat = getattr(evt, "latitude", None)
                self._origin_lon = getattr(evt, "longitude", None)
            elif getattr(self.engine, "traces", None):
                traces = self.engine.traces
                t0 = min(float(getattr(tr, "start_epoch", 0.0)) for tr in traces)
                t_end = max(
                    float(getattr(tr, "end_epoch", getattr(tr, "start_epoch", 0.0) + getattr(tr, "duration", 0.0)))
                    for tr in traces
                )
                self._origin_str = datetime.datetime.fromtimestamp(
                    t0, tz=datetime.timezone.utc
                ).isoformat()
                self.set_time_window(t0, max(60, int(t_end - t0)))
                return True
        if t0 is None:
            if not quiet:
                QMessageBox.information(self, "No Origin", "No event origin time is currently set.")
            return False
        self.set_time_window(t0 - 60.0, 600)
        return True

    def set_time_window(self, start_epoch: float, duration: Optional[float] = None) -> None:
        self._syncing_time = True
        try:
            dt_start = datetime.datetime.fromtimestamp(float(start_epoch), tz=datetime.timezone.utc)
            self.start_date_edit.setDate(QDate(dt_start.year, dt_start.month, dt_start.day))
            self.start_time_edit.setTime(QTime(dt_start.hour, dt_start.minute, dt_start.second))
            if duration is not None:
                self.dur_spin.setValue(max(1, int(round(duration))))
            dur = self.dur_spin.value()
            dt_end = dt_start + datetime.timedelta(seconds=dur)
            self.end_date_edit.setDate(QDate(dt_end.year, dt_end.month, dt_end.day))
            self.end_time_edit.setTime(QTime(dt_end.hour, dt_end.minute, dt_end.second))
            self.dur_human_lbl.setText(self._format_duration_label(dur))
        finally:
            self._syncing_time = False

    def set_start_time(self, start_time: float | str) -> None:
        if isinstance(start_time, str):
            dt = datetime.datetime.fromisoformat(start_time.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            epoch = dt.timestamp()
        else:
            epoch = float(start_time)
        self.set_time_window(epoch, self.dur_spin.value())

    def start_epoch(self) -> float:
        d = self.start_date_edit.date()
        t = self.start_time_edit.time()
        dt = datetime.datetime(
            d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second(),
            tzinfo=datetime.timezone.utc,
        )
        return dt.timestamp()

    def end_epoch(self) -> float:
        d = self.end_date_edit.date()
        t = self.end_time_edit.time()
        dt = datetime.datetime(
            d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second(),
            tzinfo=datetime.timezone.utc,
        )
        return dt.timestamp()

    def _on_start_or_dur_changed(self) -> None:
        if self._syncing_time:
            return
        self.set_time_window(self.start_epoch(), self.dur_spin.value())

    def _on_end_changed(self) -> None:
        if self._syncing_time:
            return
        start_ep = self.start_epoch()
        end_ep = self.end_epoch()
        if end_ep <= start_ep:
            dur = max(1.0, float(self.dur_spin.value()))
            self.set_time_window(end_ep - dur, dur)
            return
        self._syncing_time = True
        try:
            dur = max(1.0, end_ep - start_ep)
            self.dur_spin.setValue(dur)
            self.dur_human_lbl.setText(self._format_duration_label(dur))
        finally:
            self._syncing_time = False

    # ------------------------------------------------------------------
    # Download Execution & Output
    # ------------------------------------------------------------------
    def _browse_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", self.out_dir_edit.text().strip() or os.getcwd()
        )
        if chosen:
            self.out_dir_edit.setText(chosen)

    def _toggle_log(self, visible: bool) -> None:
        self.log_box.setVisible(bool(visible))
        self.btn_toggle_log.setText("Hide Log" if visible else "Show Log")

    def _append_log(self, msg: str) -> None:
        self.log_box.appendPlainText(msg)

    def _on_progress(self, idx: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(idx)
        self.status_label.setText(msg)
        self._append_log(msg)

    def _cancel_download(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.status_label.setText("Cancelling download...")

    def _start_download(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        out_dir = self.out_dir_edit.text().strip()
        if not out_dir or os.path.isfile(out_dir):
            QMessageBox.warning(self, "Invalid Output Folder", "Please specify a valid output directory.")
            return

        if self.is_mass_mode():
            try:
                spec = self.build_mass_spec()
                spec.validate()
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Mass Download", str(exc))
                return
            selected = self.selected_mass_stations() or None
            worker = MassDownloadWorker(
                spec,
                output_dir=out_dir,
                config=self.config,
                selected_stations=selected,
                write_sfd=self.chk_sfd.isChecked(),
                download_stationxml=self.chk_stationxml.isChecked(),
                parent=self,
            )
            self._set_busy(True)
            self._worker = worker
            worker.progress.connect(self._on_progress)
            worker.finished_summary.connect(self._on_mass_download_finished)
            worker.failed.connect(self._on_download_failed)
            worker.start()
            return

        stations = self.selected_stations()
        channels = self.selected_channels()
        if not stations:
            QMessageBox.warning(self, "No Stations", "Please select at least one station.")
            return
        if not channels:
            QMessageBox.warning(self, "No Channels", "Please select at least one channel/component.")
            return

        net = self.network_combo.currentData() or "GR"
        loc = self.location_combo.currentData() or "*"
        url = self.url_edit.text().strip() or BGR_FDSN_DATASELECT_URL
        if not url.startswith(("http://", "https://")):
            QMessageBox.warning(self, "Invalid FDSN URL", "Endpoint URL must start with http:// or https://.")
            return

        targets: Optional[List[StationFetchTarget]] = None
        if self._discovered_map:
            matched = [self._discovered_map[s] for s in stations if s in self._discovered_map]
            if matched:
                targets = discovered_to_fetch_targets(matched)

        worker = BGRDownloadWorker(
            stations=stations,
            channels=channels,
            start_time=self.start_epoch(),
            end_time=self.end_epoch(),
            output_dir=out_dir,
            network=net,
            location=loc,
            base_url=url,
            write_sfd=self.chk_sfd.isChecked(),
            download_stationxml=self.chk_stationxml.isChecked(),
            station_targets=targets,
            config=self.config,
            parent=self,
        )
        self._set_busy(True)
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.finished_summary.connect(self._on_download_finished)
        worker.failed.connect(self._on_download_failed)
        worker.start()

    def _set_busy(self, busy: bool) -> None:
        self.btn_download.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        if busy:
            self.progress_bar.setRange(0, 0)
            self.status_label.setText("Downloading waveforms...")

    def _on_mass_download_finished(
        self,
        summary: BGRFetchSummary,
        discovery: Optional[MassDiscoveryResult],
    ) -> None:
        if discovery is not None and discovery.stations and not self._mass_discovered_stations:
            self._populate_mass_table(discovery.stations)
        self._on_download_finished(summary)

    def _on_download_finished(self, summary: BGRFetchSummary) -> None:
        self._set_busy(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        files = [r.filepath for r in summary.results if r.filepath]
        requested = len(summary.results)
        succeeded = sum(1 for r in summary.results if r.status == "ok")
        no_data = sum(1 for r in summary.results if r.status == "nodata")
        failed = sum(1 for r in summary.results if r.status == "error")
        total_traces = len(summary.traces)
        msg = (
            f"Done: {succeeded}/{requested} station(s) downloaded, "
            f"{total_traces} trace(s)."
        )
        if no_data:
            msg += f" ({no_data} no-data)"
        if failed:
            msg += f" ({failed} failed)"
        self.status_label.setText(msg)
        self._append_log(msg)
        if files and self.chk_autoload.isChecked():
            self.waveformsReady.emit(files, self.chk_append.isChecked(), summary)
        if getattr(summary, "traces", None) and self.chk_autoload.isChecked():
            self.waveformsDownloaded.emit(list(summary.traces), self.chk_append.isChecked(), msg)

    def _on_download_failed(self, err: str) -> None:
        self._set_busy(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Download error: {err}")
        self._append_log(f"Error: {err}")

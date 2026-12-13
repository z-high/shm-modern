"""Mass Download (circular domain & multi-provider) tab mixin for BGRFetchDialog."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shm_app.gui.collapsible import CollapsibleSection
from shm_app.plugins.bgr_fetch import (
    DEG_TO_KM,
    FDSN_PROVIDERS,
    PROVIDER_PRESETS,
    DiscoveredStation,
    MassDiscoveryResult,
    MassDownloadSpec,
)
from shm_app.plugins.download_workers import MassDiscoveryWorker, _NumericTableItem


class _MassDownloadTabMixin:
    """Mixin providing the Mass Download (Radius & Multi-Provider) tab for BGRFetchDialog."""

    def _build_mass_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # --- Essential Domain & Radius Bar ---
        domain_grid = QGridLayout()
        domain_grid.setSpacing(6)

        domain_grid.addWidget(QLabel("Center Lat (°):"), 0, 0)
        self.mass_lat_spin = QDoubleSpinBox()
        self.mass_lat_spin.setRange(-90.0, 90.0)
        self.mass_lat_spin.setDecimals(4)
        self.mass_lat_spin.setSingleStep(0.1)
        self.mass_lat_spin.setValue(49.70)
        domain_grid.addWidget(self.mass_lat_spin, 0, 1)

        domain_grid.addWidget(QLabel("Center Lon (°):"), 0, 2)
        self.mass_lon_spin = QDoubleSpinBox()
        self.mass_lon_spin.setRange(-180.0, 180.0)
        self.mass_lon_spin.setDecimals(4)
        self.mass_lon_spin.setSingleStep(0.1)
        self.mass_lon_spin.setValue(12.20)
        domain_grid.addWidget(self.mass_lon_spin, 0, 3)

        self.btn_mass_use_origin = QPushButton("Use Event Origin")
        self.btn_mass_use_origin.setToolTip("Copy latitude, longitude, and origin time from current event")
        self.btn_mass_use_origin.clicked.connect(self._use_event_center_for_mass)
        domain_grid.addWidget(self.btn_mass_use_origin, 0, 4, 1, 2)

        domain_grid.addWidget(QLabel("Min Radius:"), 1, 0)
        self.mass_min_rad_spin = QDoubleSpinBox()
        self.mass_min_rad_spin.setRange(0.0, 20000.0)
        self.mass_min_rad_spin.setDecimals(2)
        self.mass_min_rad_spin.setValue(0.0)
        self.mass_min_rad_spin.valueChanged.connect(self._update_mass_radius_equiv)
        domain_grid.addWidget(self.mass_min_rad_spin, 1, 1)

        domain_grid.addWidget(QLabel("Max Radius:"), 1, 2)
        self.mass_max_rad_spin = QDoubleSpinBox()
        self.mass_max_rad_spin.setRange(0.01, 20000.0)
        self.mass_max_rad_spin.setDecimals(2)
        self.mass_max_rad_spin.setValue(150.0)
        self.mass_max_rad_spin.valueChanged.connect(self._update_mass_radius_equiv)
        domain_grid.addWidget(self.mass_max_rad_spin, 1, 3)

        self.mass_rad_unit_combo = QComboBox()
        self.mass_rad_unit_combo.addItem("km", "km")
        self.mass_rad_unit_combo.addItem("deg", "deg")
        self.mass_rad_unit_combo.currentIndexChanged.connect(self._on_mass_rad_unit_changed)
        domain_grid.addWidget(self.mass_rad_unit_combo, 1, 4)

        self.mass_rad_equiv_lbl = QLabel("")
        self.mass_rad_equiv_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        domain_grid.addWidget(self.mass_rad_equiv_lbl, 1, 5)

        layout.addLayout(domain_grid)

        # --- Collapsible Providers & Restrictions ---
        self.sec_mass_options = CollapsibleSection(
            "Providers && Restrictions",
            expanded=False,
        )
        opt_grid = QGridLayout()
        opt_grid.setSpacing(6)

        opt_grid.addWidget(QLabel("Provider Preset:"), 0, 0)
        self.mass_provider_preset_combo = QComboBox()
        for key, (label, _provs, _eida) in PROVIDER_PRESETS.items():
            self.mass_provider_preset_combo.addItem(label, key)
        self.mass_provider_preset_combo.currentIndexChanged.connect(
            self._on_mass_provider_preset_changed
        )
        opt_grid.addWidget(self.mass_provider_preset_combo, 0, 1, 1, 2)

        self.chk_mass_eida_routing = QCheckBox("Auto EIDA Routing")
        self.chk_mass_eida_routing.setChecked(True)
        self.chk_mass_eida_routing.toggled.connect(self._update_mass_options_summary)
        opt_grid.addWidget(self.chk_mass_eida_routing, 0, 3, 1, 2)

        prov_row = QHBoxLayout()
        prov_row.setSpacing(8)
        self.mass_provider_checks: Dict[str, QCheckBox] = {}
        default_provs = set(PROVIDER_PRESETS["central_europe"][1])
        for key, prov in FDSN_PROVIDERS.items():
            chk = QCheckBox(prov.key)
            chk.setToolTip(f"{prov.label} ({prov.region})")
            chk.setChecked(key in default_provs)
            chk.toggled.connect(self._update_mass_options_summary)
            self.mass_provider_checks[key] = chk
            prov_row.addWidget(chk)
        prov_row.addStretch(1)
        opt_grid.addLayout(prov_row, 1, 0, 1, 5)

        opt_grid.addWidget(QLabel("Min Spacing (km):"), 2, 0)
        self.mass_spacing_spin = QDoubleSpinBox()
        self.mass_spacing_spin.setRange(0.0, 2000.0)
        self.mass_spacing_spin.setDecimals(1)
        self.mass_spacing_spin.setValue(0.0)
        self.mass_spacing_spin.valueChanged.connect(self._update_mass_options_summary)
        opt_grid.addWidget(self.mass_spacing_spin, 2, 1)

        opt_grid.addWidget(QLabel("Max Stations:"), 2, 2)
        self.mass_max_sta_spin = QSpinBox()
        self.mass_max_sta_spin.setRange(0, 1000)
        self.mass_max_sta_spin.setSpecialValueText("All")
        self.mass_max_sta_spin.setValue(0)
        self.mass_max_sta_spin.valueChanged.connect(self._update_mass_options_summary)
        opt_grid.addWidget(self.mass_max_sta_spin, 2, 3)

        self.mass_net_edit = QLineEdit("*")
        self.mass_net_edit.setPlaceholderText("Networks (e.g. * or GR,SX,BW)")
        self.mass_net_edit.setToolTip("FDSN network filter (* or comma-separated codes)")
        self.mass_net_edit.textChanged.connect(self._update_mass_options_summary)
        opt_grid.addWidget(self.mass_net_edit, 2, 4)

        flags_row = QHBoxLayout()
        self.chk_mass_best_band = QCheckBox("Prefer best band (HH > BH > EH > SH)")
        self.chk_mass_best_band.setChecked(True)
        flags_row.addWidget(self.chk_mass_best_band)

        self.chk_mass_az_balance = QCheckBox("Azimuthal balance")
        self.chk_mass_az_balance.setChecked(False)
        flags_row.addWidget(self.chk_mass_az_balance)
        flags_row.addStretch(1)
        opt_grid.addLayout(flags_row, 3, 0, 1, 5)

        self.sec_mass_options.add_layout(opt_grid)
        layout.addWidget(self.sec_mass_options)

        # --- Discovery Toolbar ---
        search_bar = QHBoxLayout()
        self.btn_mass_search = QPushButton("Find Stations in Radius")
        self.btn_mass_search.setMinimumHeight(28)
        self.btn_mass_search.clicked.connect(self._start_mass_discovery)
        search_bar.addWidget(self.btn_mass_search)

        self.mass_table_filter = QLineEdit()
        self.mass_table_filter.setPlaceholderText("Filter discovered stations (net, code, provider)...")
        self.mass_table_filter.textChanged.connect(self._filter_mass_table)
        search_bar.addWidget(self.mass_table_filter, 1)

        btn_sel_all = QPushButton("All")
        btn_sel_all.clicked.connect(lambda: self._set_all_mass_table_checked(True))
        search_bar.addWidget(btn_sel_all)

        btn_sel_none = QPushButton("None")
        btn_sel_none.clicked.connect(lambda: self._set_all_mass_table_checked(False))
        search_bar.addWidget(btn_sel_none)

        self.mass_count_lbl = QLabel("0 stations")
        self.mass_count_lbl.setStyleSheet("color: #8b949e;")
        search_bar.addWidget(self.mass_count_lbl)

        layout.addLayout(search_bar)

        # --- Discovered Stations Preview Table ---
        self.mass_table = QTableWidget(0, 9)
        self.mass_table.setHorizontalHeaderLabels(
            ["✓", "Net", "Sta", "Dist (km)", "Az (°)", "Provider", "Band", "Lat", "Lon"]
        )
        self.mass_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.mass_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mass_table.setSortingEnabled(True)
        self.mass_table.verticalHeader().setVisible(False)
        hdr = self.mass_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.mass_table.itemChanged.connect(self._on_mass_table_item_changed)
        layout.addWidget(self.mass_table, 1)

        self._mass_discovered_stations: List[DiscoveredStation] = []
        self._mass_row_stations: Dict[int, DiscoveredStation] = {}
        self._update_mass_radius_equiv()
        self._update_mass_options_summary()
        return tab

    def _use_event_center_for_mass(self) -> None:
        if hasattr(self, "_fill_from_origin"):
            self._fill_from_origin()
        ev_lat = getattr(self, "_origin_lat", None)
        ev_lon = getattr(self, "_origin_lon", None)
        if ev_lat is not None and ev_lon is not None:
            self.mass_lat_spin.setValue(float(ev_lat))
            self.mass_lon_spin.setValue(float(ev_lon))

    def set_mass_center(
        self,
        lat: float,
        lon: float,
        radius_km: Optional[float] = None,
    ) -> None:
        """Programmatically set the geographic search center (and optional max radius in km)."""
        self.mass_lat_spin.setValue(float(lat))
        self.mass_lon_spin.setValue(float(lon))
        if radius_km is not None:
            unit = self.mass_rad_unit_combo.currentData() or "km"
            if unit == "deg":
                self.mass_max_rad_spin.setValue(float(radius_km) / DEG_TO_KM)
            else:
                self.mass_max_rad_spin.setValue(float(radius_km))

    def _on_mass_rad_unit_changed(self) -> None:
        unit = self.mass_rad_unit_combo.currentData() or "km"
        prev_unit = getattr(self, "_mass_prev_unit", "km")
        if unit == prev_unit:
            return
        self._mass_prev_unit = unit
        min_v = self.mass_min_rad_spin.value()
        max_v = self.mass_max_rad_spin.value()
        self.mass_min_rad_spin.blockSignals(True)
        self.mass_max_rad_spin.blockSignals(True)
        if unit == "deg":
            self.mass_min_rad_spin.setRange(0.0, 180.0)
            self.mass_max_rad_spin.setRange(0.01, 180.0)
            self.mass_min_rad_spin.setValue(round(min_v / DEG_TO_KM, 3))
            self.mass_max_rad_spin.setValue(max(0.05, round(max_v / DEG_TO_KM, 3)))
        else:
            self.mass_min_rad_spin.setRange(0.0, 20000.0)
            self.mass_max_rad_spin.setRange(1.0, 20000.0)
            self.mass_min_rad_spin.setValue(round(min_v * DEG_TO_KM, 1))
            self.mass_max_rad_spin.setValue(max(1.0, round(max_v * DEG_TO_KM, 1)))
        self.mass_min_rad_spin.blockSignals(False)
        self.mass_max_rad_spin.blockSignals(False)
        self._update_mass_radius_equiv()

    def _update_mass_radius_equiv(self) -> None:
        unit = self.mass_rad_unit_combo.currentData() or "km"
        max_v = self.mass_max_rad_spin.value()
        if unit == "deg":
            self.mass_rad_equiv_lbl.setText(f"≈ {max_v * DEG_TO_KM:.0f} km")
        else:
            self.mass_rad_equiv_lbl.setText(f"≈ {max_v / DEG_TO_KM:.2f}°")

    def _on_mass_provider_preset_changed(self) -> None:
        key = self.mass_provider_preset_combo.currentData()
        preset = PROVIDER_PRESETS.get(key)
        if preset is None:
            return
        _label, provs, eida = preset
        prov_set = set(provs)
        for pkey, chk in self.mass_provider_checks.items():
            chk.blockSignals(True)
            chk.setChecked(pkey in prov_set)
            chk.blockSignals(False)
        self.chk_mass_eida_routing.blockSignals(True)
        self.chk_mass_eida_routing.setChecked(bool(eida))
        self.chk_mass_eida_routing.blockSignals(False)
        self._update_mass_options_summary()

    def _update_mass_options_summary(self) -> None:
        provs = self.selected_mass_providers()
        eida = "EIDA" if self.chk_mass_eida_routing.isChecked() else "direct"
        net = (self.mass_net_edit.text() or "*").strip() or "*"
        max_n = self.mass_max_sta_spin.value()
        max_txt = f"max {max_n}" if max_n > 0 else "all"
        sp = self.mass_spacing_spin.value()
        sp_txt = f", ≥{sp:.0f} km" if sp > 0 else ""
        self.sec_mass_options.set_summary(
            f"{len(provs)} providers ({eida}), net={net}, {max_txt}{sp_txt}"
        )

    def selected_mass_providers(self) -> List[str]:
        return [key for key, chk in self.mass_provider_checks.items() if chk.isChecked()]

    def build_mass_spec(self) -> MassDownloadSpec:
        unit = self.mass_rad_unit_combo.currentData() or "km"
        min_v = float(self.mass_min_rad_spin.value())
        max_v = float(self.mass_max_rad_spin.value())
        if unit == "km":
            min_deg = min_v / DEG_TO_KM
            max_deg = max_v / DEG_TO_KM
        else:
            min_deg = min_v
            max_deg = max_v

        t_start = self.start_epoch()
        t_end = self.end_epoch()
        duration = max(1.0, t_end - t_start)
        chans = tuple(self.selected_channels()) or ("HHZ", "HHN", "HHE", "BHZ", "BHN", "BHE")
        loc = self.location_combo.currentData() or "*"
        net = (self.mass_net_edit.text() or "*").strip() or "*"
        provs = tuple(self.selected_mass_providers()) or ("BGR",)

        return MassDownloadSpec(
            center_lat=float(self.mass_lat_spin.value()),
            center_lon=float(self.mass_lon_spin.value()),
            min_radius_deg=min_deg,
            max_radius_deg=max_deg,
            start_epoch=t_start,
            duration=duration,
            channels=chans,
            location=loc,
            network=net,
            providers=provs,
            use_eida_routing=self.chk_mass_eida_routing.isChecked(),
            prefer_best_channel=self.chk_mass_best_band.isChecked(),
            min_interstation_km=float(self.mass_spacing_spin.value()),
            max_stations=int(self.mass_max_sta_spin.value()),
            azimuthal_balance=self.chk_mass_az_balance.isChecked(),
            download_stationxml=self.chk_stationxml.isChecked(),
        )

    def _start_mass_discovery(self) -> None:
        if getattr(self, "_mass_discovery_worker", None) is not None and self._mass_discovery_worker.isRunning():
            return
        try:
            spec = self.build_mass_spec()
            spec.validate()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Search Parameters", str(exc))
            return

        self.btn_mass_search.setEnabled(False)
        self.status_label.setText("Discovering stations across FDSN providers...")
        self.progress_bar.setRange(0, 0)

        worker = MassDiscoveryWorker(spec, config=getattr(self, "config", None), parent=self)
        self._mass_discovery_worker = worker
        worker.progress.connect(self._on_progress)
        worker.finished_discovery.connect(self._on_mass_discovery_finished)
        worker.failed.connect(self._on_mass_discovery_failed)
        worker.start()

    def _on_mass_discovery_finished(self, result: MassDiscoveryResult) -> None:
        self.btn_mass_search.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._populate_mass_table(result.stations)
        n_sta = len(result.stations)
        n_prov = len(result.provider_counts)
        n_warn = len(result.warnings)
        msg = f"Found {n_sta} station(s) across {n_prov} provider(s)."
        if n_warn:
            msg += f" ({n_warn} warning(s); see log)"
            for warn in result.warnings:
                self._append_log(f"[Mass Discovery] {warn}")
        self.status_label.setText(msg)

    def _on_mass_discovery_failed(self, err: str) -> None:
        self.btn_mass_search.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Discovery failed: {err}")
        self._append_log(f"Mass discovery error: {err}")

    def _populate_mass_table(self, stations: Sequence[DiscoveredStation]) -> None:
        self._mass_discovered_stations = list(stations)
        self._mass_row_stations = {}
        was_sorting = self.mass_table.isSortingEnabled()
        self.mass_table.setSortingEnabled(False)
        self.mass_table.blockSignals(True)
        self.mass_table.setRowCount(0)

        for idx, sta in enumerate(stations):
            self.mass_table.insertRow(idx)
            chk_item = QTableWidgetItem()
            chk_item.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            chk_item.setCheckState(Qt.CheckState.Checked)
            chk_item.setData(Qt.ItemDataRole.UserRole, sta)
            self.mass_table.setItem(idx, 0, chk_item)

            self.mass_table.setItem(idx, 1, QTableWidgetItem(sta.network))
            self.mass_table.setItem(idx, 2, QTableWidgetItem(sta.station))
            self.mass_table.setItem(idx, 3, _NumericTableItem(f"{sta.distance_km:.1f}", sta.distance_km))
            self.mass_table.setItem(idx, 4, _NumericTableItem(f"{sta.azimuth_deg:.1f}", sta.azimuth_deg))
            self.mass_table.setItem(idx, 5, QTableWidgetItem(sta.provider or ""))
            band = ",".join(sorted({c[:2] for c in sta.channels if len(c) >= 2})) if sta.channels else ""
            self.mass_table.setItem(idx, 6, QTableWidgetItem(band))
            self.mass_table.setItem(idx, 7, _NumericTableItem(f"{sta.lat:.3f}", sta.lat))
            self.mass_table.setItem(idx, 8, _NumericTableItem(f"{sta.lon:.3f}", sta.lon))

        self.mass_table.blockSignals(False)
        self.mass_table.setSortingEnabled(was_sorting)
        self._filter_mass_table()
        self._update_mass_selected_count()

    def _filter_mass_table(self) -> None:
        query = (self.mass_table_filter.text() or "").strip().lower()
        for row in range(self.mass_table.rowCount()):
            if not query:
                self.mass_table.setRowHidden(row, False)
                continue
            net = (self.mass_table.item(row, 1).text() if self.mass_table.item(row, 1) else "").lower()
            sta = (self.mass_table.item(row, 2).text() if self.mass_table.item(row, 2) else "").lower()
            prov = (self.mass_table.item(row, 5).text() if self.mass_table.item(row, 5) else "").lower()
            match = query in net or query in sta or query in prov or query in f"{net}.{sta}"
            self.mass_table.setRowHidden(row, not match)

    def _set_all_mass_table_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.mass_table.blockSignals(True)
        for row in range(self.mass_table.rowCount()):
            if self.mass_table.isRowHidden(row):
                continue
            item = self.mass_table.item(row, 0)
            if item is not None:
                item.setCheckState(state)
        self.mass_table.blockSignals(False)
        self._update_mass_selected_count()

    def _on_mass_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._update_mass_selected_count()

    def _update_mass_selected_count(self) -> None:
        total = self.mass_table.rowCount()
        sel = len(self.selected_mass_stations())
        self.mass_count_lbl.setText(f"{sel}/{total} selected")

    def selected_mass_stations(self) -> List[DiscoveredStation]:
        out: List[DiscoveredStation] = []
        for row in range(self.mass_table.rowCount()):
            item = self.mass_table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                sta = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(sta, DiscoveredStation):
                    out.append(sta)
        return out

    def _select_nearest_mass_stations(self, count: int = 10) -> None:
        """Check only the nearest `count` discovered stations by distance_km."""
        ranked = []
        for row in range(self.mass_table.rowCount()):
            item = self.mass_table.item(row, 0)
            if item is None:
                continue
            sta = item.data(Qt.ItemDataRole.UserRole)
            dist = float(sta.distance_km) if isinstance(sta, DiscoveredStation) else 1e9
            ranked.append((dist, row, item))
        ranked.sort(key=lambda t: (t[0], t[1]))
        keep_rows = {t[1] for t in ranked[: max(0, int(count))]}
        self.mass_table.blockSignals(True)
        for _, row, item in ranked:
            item.setCheckState(Qt.CheckState.Checked if row in keep_rows else Qt.CheckState.Unchecked)
        self.mass_table.blockSignals(False)
        self._update_mass_selected_count()

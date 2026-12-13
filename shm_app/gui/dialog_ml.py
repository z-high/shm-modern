"""Dedicated compact dialog for multi-station Local Magnitude (ml) measurement & review."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shm_app.gui.collapsible import CollapsibleSection
from shm_app.gui.help_texts import register_tutorial_help
from shm_app.gui.ui_helpers import apply_c_locale, disable_button_autodefault, widen_combo
from shm_app.interpreter.sh_engine import SHCommandEngine


class LocalMagnitudeDialog(QDialog):
    """Compact non-modal dialog for Wood-Anderson Amplitude -> ml measurement & multi-station averaging."""

    pickModeToggled = pyqtSignal(bool)
    applyWoodAndersonRequested = pyqtSignal()
    traceSelected = pyqtSignal(int)
    measurementsChanged = pyqtSignal()

    def __init__(self, engine: SHCommandEngine, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.setWindowTitle("Local Magnitude (ml — Wood-Anderson)")
        self.setSizeGripEnabled(False)
        self.resize(650, 440)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(7)

        # 1. Top Summary Card
        card = QFrame()
        card.setStyleSheet(
            "QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; }"
        )
        card_h = QHBoxLayout(card)
        card_h.setContentsMargins(10, 7, 10, 7)
        card_h.setSpacing(8)

        self.lbl_mean_ml = QLabel("No ML measurements yet")
        self.lbl_mean_ml.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #e6edf3; border: none; background: transparent;"
        )
        card_h.addWidget(self.lbl_mean_ml, stretch=1)

        self.lbl_filter_status = QLabel("Filter: NONE")
        self.lbl_filter_status.setStyleSheet(
            "padding: 2px 8px; border-radius: 8px; font-family: monospace; font-size: 11px;"
        )
        card_h.addWidget(self.lbl_filter_status)

        self.btn_apply_wa = QPushButton("Apply WOODAND")
        self.btn_apply_wa.setStyleSheet(
            "QPushButton { background-color: #1c2d42; border-color: #388bfd; color: #e6edf3; padding: 3px 9px; }"
            "QPushButton:hover { background-color: #264060; }"
        )
        self.btn_apply_wa.clicked.connect(self.applyWoodAndersonRequested.emit)
        card_h.addWidget(self.btn_apply_wa)
        root.addWidget(card)

        # 2. Primary Action Strip
        act_h = QHBoxLayout()
        act_h.setSpacing(8)
        self.btn_pick_ml = QPushButton("Pick ml Window (2-Click)")
        self.btn_pick_ml.setCheckable(True)
        self.btn_pick_ml.setStyleSheet(
            "QPushButton { background-color: #21262d; border: 1px solid #30363d; color: #e6edf3; font-weight: bold; padding: 5px 12px; }"
            "QPushButton:checked { background-color: #1b4d2e; border-color: #3fb950; color: #e6ffed; }"
            "QPushButton:hover { border-color: #58a6ff; }"
        )
        self.btn_pick_ml.toggled.connect(self.pickModeToggled.emit)
        act_h.addWidget(self.btn_pick_ml)

        hint = QLabel("Click window start & end on a horizontal trace (Shortcut: M, Re-arm: 1, Esc: cancel)")
        hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        act_h.addWidget(hint, stretch=1)
        root.addLayout(act_h)

        # 3. Collapsible Formula & Measurement Options
        self.sec_options = CollapsibleSection(
            "Formula && Measurement Options",
            expanded=False,
            summary="Richter/Schneider · Zero-to-Peak · Single H-comp",
        )
        opt_form = QFormLayout()
        opt_form.setContentsMargins(0, 0, 0, 0)
        opt_form.setSpacing(5)

        self.formula_combo = QComboBox()
        self.formula_combo.addItem("Richter / Schneider (SHM Table)", "richter")
        self.formula_combo.addItem("IASPEI 2011 (Analytic)", "iaspei")
        widen_combo(self.formula_combo, min_width=220, popup_width=250)
        if getattr(self.engine, "ml_formula", "richter") == "iaspei":
            self.formula_combo.setCurrentIndex(1)
        self.formula_combo.currentIndexChanged.connect(self._on_formula_changed)
        opt_form.addRow("ML Formula:", self.formula_combo)

        self.amp_mode_combo = QComboBox()
        self.amp_mode_combo.addItem("Zero-to-Peak (SHM ml)", "ZERO")
        self.amp_mode_combo.addItem("Peak-to-Peak / 2", "PEAK_TO_PEAK")
        widen_combo(self.amp_mode_combo, min_width=220, popup_width=240)
        self.amp_mode_combo.currentIndexChanged.connect(self._update_options_summary)
        opt_form.addRow("Amplitude:", self.amp_mode_combo)

        self.chk_avg_pair = QCheckBox("Average paired horizontal components (N + E) / 2")
        self.chk_avg_pair.setChecked(False)
        self.chk_avg_pair.toggled.connect(self._update_options_summary)
        opt_form.addRow("", self.chk_avg_pair)

        self.sec_options.add_layout(opt_form)
        root.addWidget(self.sec_options)

        # 4. Measurements Table
        self.table = QTableWidget(0, 7)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setHorizontalHeaderLabels(
            ["Station", "Comp", "Dist (km)", "A_WA (mm)", "A (nm)", "T (s)", "ml (Resid)"]
        )
        hdr = self.table.horizontalHeader()
        for c in range(6):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.itemClicked.connect(self._on_row_clicked)
        root.addWidget(self.table, stretch=1)

        # 5. Bottom Actions
        bot_h = QHBoxLayout()
        bot_h.setSpacing(6)
        self.btn_auto_h = QPushButton("Auto-Measure H-Traces")
        self.btn_auto_h.setToolTip("Measure maximum ml across all visible horizontal (N/E) traces in current time window.")
        self.btn_auto_h.clicked.connect(self._on_auto_measure_horizontal)
        self.btn_del_sel = QPushButton("Delete Selected")
        self.btn_del_sel.clicked.connect(self._on_delete_selected)
        self.btn_clear_all = QPushButton("Clear All")
        self.btn_clear_all.clicked.connect(self._on_clear_all)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        bot_h.addWidget(self.btn_auto_h)
        bot_h.addWidget(self.btn_del_sel)
        bot_h.addWidget(self.btn_clear_all)
        bot_h.addStretch(1)
        bot_h.addWidget(btn_close)
        root.addLayout(bot_h)

        register_tutorial_help(self.btn_pick_ml, "2-Click ml Window Mode", "dlg_ml_controls", "", "Click start and end of maximum horizontal amplitude window")
        register_tutorial_help(self.formula_combo, "Local Magnitude Formula", "dlg_ml_controls", "", "Switch between Richter/Schneider (SHM) and IASPEI 2011")
        register_tutorial_help(self.amp_mode_combo, "Amplitude Measurement Mode", "dlg_ml_controls", "", "Zero-to-Peak (classic SHM ml) or Peak-to-Peak / 2")

        disable_button_autodefault(self)
        apply_c_locale(self)
        self._update_options_summary()
        self.refresh()

    def use_iaspei(self) -> bool:
        return str(self.formula_combo.currentData()) == "iaspei"

    def amp_mode(self) -> str:
        return str(self.amp_mode_combo.currentData() or "ZERO")

    def average_pair(self) -> bool:
        return bool(self.chk_avg_pair.isChecked())

    def set_pick_mode_checked(self, enabled: bool) -> None:
        self.btn_pick_ml.blockSignals(True)
        self.btn_pick_ml.setChecked(bool(enabled))
        self.btn_pick_ml.blockSignals(False)

    def _update_options_summary(self) -> None:
        f_txt = "IASPEI 2011" if self.use_iaspei() else "Richter/Schneider"
        a_txt = "Zero-to-Peak" if self.amp_mode() == "ZERO" else "Peak-to-Peak/2"
        p_txt = "Paired N+E" if self.average_pair() else "Single H-comp"
        self.sec_options.set_summary(f"{f_txt} · {a_txt} · {p_txt}")

    def _on_formula_changed(self) -> None:
        self.engine.ml_formula = "iaspei" if self.use_iaspei() else "richter"
        self._update_options_summary()
        self.engine.recompute_mean_magnitudes(use_iaspei=self.use_iaspei())
        self.refresh()
        self.measurementsChanged.emit()

    def refresh(self) -> None:
        vis = self.engine.visible_traces()
        has_woodand = any("WOODAND" in (tr.filter_name or "").upper() for tr in vis)
        if has_woodand:
            self.lbl_filter_status.setText("Filter: WOODAND ✓")
            self.lbl_filter_status.setStyleSheet(
                "background-color: #1b4d2e; color: #56d364; border: 1px solid #3fb950; "
                "padding: 2px 8px; border-radius: 8px; font-family: monospace; font-size: 11px;"
            )
            self.btn_apply_wa.setEnabled(False)
        else:
            cur_f = vis[0].filter_name if vis else "NONE"
            self.lbl_filter_status.setText(f"Filter: {cur_f} (not WOODAND)")
            self.lbl_filter_status.setStyleSheet(
                "background-color: #3a2a12; color: #d29922; border: 1px solid #9e6a03; "
                "padding: 2px 8px; border-radius: 8px; font-family: monospace; font-size: 11px;"
            )
            self.btn_apply_wa.setEnabled(bool(vis))

        agg = self.engine.recompute_mean_magnitudes(use_iaspei=self.use_iaspei())
        rows = agg["measurements"]
        n_sta = agg["n_stations"]
        if n_sta > 0:
            std_txt = f" ± {agg['d_ml']:.2f}" if agg["d_ml"] > 0 else ""
            self.lbl_mean_ml.setText(f"Mean ml = {agg['mean_ml']:.2f}{std_txt}   ({n_sta} station(s), {len(rows)} trace(s))")
        else:
            self.lbl_mean_ml.setText("No ml measurements yet — pick a window on a horizontal trace")

        self.table.setRowCount(len(rows))
        for r_i, row in enumerate(rows):
            resid = float(row.get("residual", 0.0))
            vals = [
                row["station"],
                row["comp"],
                f"{row['dist_km']:.1f}",
                f"{row['ampl_wa_mm']:.3f}",
                f"{row['ampl_nm']:.1f}",
                f"{row['period']:.2f}",
                f"{row['ml']:.2f} ({resid:+.2f})",
            ]
            for c_i, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setData(Qt.ItemDataRole.UserRole, int(row["trace_idx"]))
                if c_i >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c_i == 6:
                    item.setForeground(QColor("#56d364"))
                self.table.setItem(r_i, c_i, item)

    def _on_row_clicked(self, item: QTableWidgetItem) -> None:
        t_idx = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(t_idx, int):
            self.traceSelected.emit(t_idx)

    def _on_auto_measure_horizontal(self) -> None:
        h_traces = [
            (i, tr)
            for i, tr in enumerate(self.engine.traces)
            if not tr.hidden and tr.length > 1 and (tr.comp or "").upper() in ("N", "E", "1", "2")
        ]
        if not h_traces:
            return
        t_win = self.engine.time_window
        for idx, tr in h_traces:
            if t_win is not None and t_win[1] > t_win[0]:
                lo = max(0.0, t_win[0] - (tr.start_epoch - self.engine.traces[0].start_epoch))
                hi = min(tr.duration, t_win[1] - (tr.start_epoch - self.engine.traces[0].start_epoch))
                if hi - lo <= tr.delta:
                    lo, hi = 0.0, tr.duration
            else:
                lo, hi = 0.0, tr.duration
            self.engine.measure_amplitude_magnitudes(
                idx,
                lo,
                hi,
                ml_only=True,
                mode=self.amp_mode(),
                use_iaspei=self.use_iaspei(),
                average_horizontal_pair=False,
            )
        self.refresh()
        self.measurementsChanged.emit()

    def _on_delete_selected(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        changed = False
        for r in rows:
            it = self.table.item(r, 0)
            if it is not None:
                t_idx = it.data(Qt.ItemDataRole.UserRole)
                if isinstance(t_idx, int) and self.engine.delete_ml_measurement(t_idx):
                    changed = True
        if changed:
            self.refresh()
            self.measurementsChanged.emit()

    def _on_clear_all(self) -> None:
        if self.engine.clear_ml_measurements() > 0:
            self.refresh()
            self.measurementsChanged.emit()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.pickModeToggled.emit(False)
        super().closeEvent(event)

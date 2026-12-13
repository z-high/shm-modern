"""Tests for Local Magnitude (ml) fixes, 2-click canvas picking, LocalMagnitudeDialog, and CollapsibleSection."""

from __future__ import annotations

import math
import os
import unittest
from unittest import mock

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication

from shm_app.core.config_station import get_config
from shm_app.core.models import Trace
from shm_app.gui.collapsible import CollapsibleSection
from shm_app.gui.dialog_ml import LocalMagnitudeDialog
from shm_app.gui.main_window import SHMMainWindow
from shm_app.gui.world_map import WorldMapDialog
from shm_app.interpreter.sh_engine import SHCommandEngine
from shm_app.plugins.bgr_dialog import BGRFetchDialog
from shm_app.plugins.live_dialog import LiveEventDialog
from shm_app.plugins.live_service import LiveEventCoordinator
from shm_app.processing.filters import filter_trace
from shm_app.seismology.magnitudes import (
    DEG_TO_KM,
    ML_SIGMA_TABLE,
    WA_STATIC_GAIN_IASPEI,
    compute_magnitude_ml,
    measure_amplitude_and_period,
    ml_distance_sigma,
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_sine_trace(
    station: str,
    comp: str,
    *,
    amp: float = 100.0,
    freq_hz: float = 2.0,
    dt: float = 0.05,
    n_samples: int = 1200,
    dist_deg: float = 0.9,
    filter_name: str = "",
    ampl_unit: str = "",
) -> Trace:
    t = np.arange(n_samples, dtype=np.float64) * dt
    data = amp * np.sin(2.0 * math.pi * freq_hz * t)
    extra = {}
    if ampl_unit:
        extra["ampl_unit"] = ampl_unit
        extra["wa_static_gain"] = 2080.0
    return Trace(
        station=station,
        comp=comp,
        chan1="H",
        chan2="H",
        network="SX",
        delta=dt,
        start_epoch=1700000000.0,
        data=data,
        distance=dist_deg,
        filter_name=filter_name,
        extra_headers=extra,
    )


class TestLocalMagnitudeCore(unittest.TestCase):
    def test_ml_distance_sigma_table_and_interpolation(self) -> None:
        self.assertEqual(len(ML_SIGMA_TABLE), 75)
        self.assertAlmostEqual(ml_distance_sigma(0.0), 1.40, places=4)
        self.assertAlmostEqual(ml_distance_sigma(10.0), 1.50, places=4)
        self.assertAlmostEqual(ml_distance_sigma(50.0), 2.60, places=4)
        self.assertAlmostEqual(ml_distance_sigma(100.0), 3.00, places=4)
        self.assertAlmostEqual(ml_distance_sigma(200.0), 3.50, places=4)
        self.assertAlmostEqual(ml_distance_sigma(600.0), 4.90, places=4)
        # Midpoint interpolation between 100 km (3.00) and 110 km (3.10) -> 3.05
        self.assertAlmostEqual(ml_distance_sigma(105.0), 3.05, places=4)
        # Clamp above 1000 km
        self.assertAlmostEqual(ml_distance_sigma(1500.0), ML_SIGMA_TABLE[-1], places=4)

    def test_richter_vs_iaspei_formula(self) -> None:
        # 10,000 nm ground displacement at 100 km (~0.8993 deg)
        dist_deg = 100.0 / DEG_TO_KM
        ml_richter = compute_magnitude_ml(10000.0, dist_deg, use_iaspei=False, wa_gain=WA_STATIC_GAIN_IASPEI)
        # A_WA_mm = 10000 nm * 2080 / 1e6 = 20.8 mm; log10(20.8) + 3.00 = 4.31806
        expected_richter = math.log10(10000.0 * 2080.0 / 1e6) + 3.00
        self.assertAlmostEqual(ml_richter, expected_richter, places=4)

        ml_iaspei = compute_magnitude_ml(10000.0, dist_deg, use_iaspei=True)
        expected_iaspei = math.log10(10000.0) + 1.11 * math.log10(100.0) + 0.00189 * 100.0 - 2.09
        self.assertAlmostEqual(ml_iaspei, expected_iaspei, places=4)
        # At 250 km, Richter and IASPEI 2011 diverge clearly
        d250 = 250.0 / DEG_TO_KM
        self.assertNotAlmostEqual(
            compute_magnitude_ml(10000.0, d250, use_iaspei=False),
            compute_magnitude_ml(10000.0, d250, use_iaspei=True),
            places=2,
        )

    def test_woodand_filter_sets_and_clears_wa_mm_metadata(self) -> None:
        tr = _make_sine_trace("NKC", "N", amp=500.0, dt=0.05)
        res_wa = filter_trace(tr, "WOODAND")
        self.assertEqual(res_wa.extra_headers.get("ampl_unit"), "WA_MM")
        self.assertIn("wa_static_gain", res_wa.extra_headers)
        self.assertGreater(float(res_wa.extra_headers["wa_static_gain"]), 1000.0)

        # Filtering with a non-WOODAND filter clears WA_MM metadata
        res_bp = filter_trace(res_wa, "BUTTER_BP_0.5_5.0")
        self.assertNotIn("ampl_unit", res_bp.extra_headers)
        self.assertNotIn("wa_static_gain", res_bp.extra_headers)

    def test_measure_amplitude_wa_mm_vs_nm(self) -> None:
        tr_wa = _make_sine_trace("NKC", "N", amp=10.0, freq_hz=1.0, filter_name="WOODAND", ampl_unit="WA_MM")
        meas_wa = measure_amplitude_and_period(tr_wa, 5.0, 25.0, mode="ZERO_TO_PEAK")
        self.assertAlmostEqual(meas_wa["ampl_wa_mm"], 10.0, delta=0.1)
        # 10 mm WA / 2080 * 1e6 = ~4807.7 nm
        self.assertAlmostEqual(meas_wa["ampl_nm"], 10.0 * 1e6 / 2080.0, delta=50.0)

    def test_multi_station_ml_without_picks_and_averaging(self) -> None:
        cfg = get_config()
        eng = SHCommandEngine(config=cfg)
        tr_n1 = _make_sine_trace("NKC", "N", amp=10.0, dist_deg=0.9, filter_name="WOODAND", ampl_unit="WA_MM")
        tr_e1 = _make_sine_trace("NKC", "E", amp=12.0, dist_deg=0.9, filter_name="WOODAND", ampl_unit="WA_MM")
        tr_n2 = _make_sine_trace("KLIN", "N", amp=20.0, dist_deg=1.1, filter_name="WOODAND", ampl_unit="WA_MM")
        tr_z1 = _make_sine_trace("NKC", "Z", amp=5.0, dist_deg=0.9, filter_name="WOODAND", ampl_unit="WA_MM")
        eng.traces = [tr_n1, tr_e1, tr_n2, tr_z1]
        eng.picks = []  # No pre-existing phase picks!

        for idx in (0, 1, 2):
            eng.measure_amplitude_magnitudes(
                idx,
                5.0,
                25.0,
                ml_only=True,
                mode="ZERO_TO_PEAK",
                use_iaspei=False,
                average_horizontal_pair=True,
            )
        agg = eng.recompute_mean_magnitudes(use_iaspei=False)
        self.assertEqual(agg["n_stations"], 2)
        self.assertEqual(len(eng.collect_ml_measurements()), 3)
        p = eng.current_params
        self.assertIsNotNone(p.mag_ml)
        self.assertIsNotNone(p.d_ml)
        self.assertGreater(p.d_ml, 0.0)

        # Delete one measurement -> updates mean, clear all -> None
        eng.delete_ml_measurement(0)
        self.assertEqual(len(eng.collect_ml_measurements()), 2)
        eng.clear_ml_measurements()
        self.assertEqual(len(eng.collect_ml_measurements()), 0)
        self.assertEqual(eng.current_params.mag_ml, 0.0)


class TestLocalMagnitudeGUIAndCollapsibles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _ensure_qapp()

    def test_collapsible_section_widget_toggle(self) -> None:
        sec = CollapsibleSection("Advanced", expanded=False, summary="default")
        self.assertFalse(sec.is_expanded())
        sec.set_expanded(True)
        self.assertTrue(sec.is_expanded())
        sec.set_summary("updated")
        sec.set_expanded(False)
        self.assertIn("updated", sec.toggle_btn.text())

    def test_local_magnitude_dialog_and_canvas_pick_mode(self) -> None:
        win = SHMMainWindow(autoload_example=True)
        win.show()
        self.app.processEvents()
        try:
            # 1. Open LocalMagnitudeDialog via action
            win.action_open_ml_dialog()
            self.app.processEvents()
            dlg = win._find_open_dialog(LocalMagnitudeDialog)
            self.assertIsNotNone(dlg)
            self.assertTrue(dlg.isVisible())
            self.assertFalse(dlg.sec_options.is_expanded())

            # 2. Toggle 2-click ML pick mode on main canvas & cancel with Esc
            dlg.btn_pick_ml.setChecked(True)
            self.app.processEvents()
            self.assertTrue(win.main_canvas.ml_pick_mode)

            esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
            win.main_canvas.keyPressEvent(esc)
            self.app.processEvents()
            self.assertFalse(win.main_canvas.ml_pick_mode)
            self.assertFalse(dlg.btn_pick_ml.isChecked())

            # 3. Auto-measure horizontal traces from dialog & switch formula
            win.engine.traces = [
                _make_sine_trace("NKC", "N", amp=10.0, dist_deg=0.9, filter_name="WOODAND", ampl_unit="WA_MM"),
                _make_sine_trace("NKC", "E", amp=12.0, dist_deg=0.9, filter_name="WOODAND", ampl_unit="WA_MM"),
            ]
            dlg._on_auto_measure_horizontal()
            self.app.processEvents()
            self.assertGreaterEqual(dlg.table.rowCount(), 1)
            self.assertIn("Mean ml", dlg.lbl_mean_ml.text())

            # Switch to IASPEI 2011 and verify formula updates
            dlg.formula_combo.setCurrentIndex(1)
            self.app.processEvents()
            self.assertTrue(dlg.use_iaspei())

            dlg._on_clear_all()
            self.app.processEvents()
            self.assertEqual(dlg.table.rowCount(), 0)
        finally:
            win.close()
            self.app.processEvents()

    def test_collapsibles_in_bgr_live_and_world_map_dialogs(self) -> None:
        cfg = get_config()
        eng = SHCommandEngine(config=cfg)

        bgr = BGRFetchDialog(config=cfg)
        self.assertFalse(bgr.sec_advanced.is_expanded())
        self.assertFalse(bgr.sec_output.is_expanded())
        self.assertFalse(bgr.sec_mass_options.is_expanded())
        bgr.close()

        live = LiveEventDialog(LiveEventCoordinator(cfg))
        self.assertTrue(live.sec_filter.is_expanded())
        self.assertFalse(live.sec_window.is_expanded())
        self.assertFalse(live.sec_window.is_expanded())
        live.close()

        wmap = WorldMapDialog(eng, config=cfg)
        self.assertFalse(wmap.sec_layers.is_expanded())
        wmap.close()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()

"""Tests for NonLinLoc probabilistic hypocenter inversion (Vel2Grid, Grid2Time, NLLoc)."""

from __future__ import annotations

import ast
import os
import unittest

import numpy as np
from PyQt6.QtWidgets import QApplication

from shm_app.core.config_station import get_config
from shm_app.core.models import PhasePick
from shm_app.core.time_utils import format_sh_time
from shm_app.gui.dialogs_location import NetworkLocationDialog
from shm_app.seismology import nonlinloc as nll_mod
from shm_app.seismology.array_loc import (
    find_nlloc_binaries,
    is_nonlinloc_available,
    locate_network_nonlinloc,
)
from shm_app.seismology.geodesy import sphere_diff
from shm_app.seismology.traveltime import get_ttt_manager


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_local_picks(
    true_lat: float = 50.23,
    true_lon: float = 12.60,
    true_z: float = 10.0,
    t0: float = 1526230528.0,
) -> list[PhasePick]:
    cfg = get_config()
    tm = get_ttt_manager(cfg.inputs_dir)
    picks: list[PhasePick] = []
    for st_code in ("GRA1", "MOX", "CLZ", "FUR", "BFO"):
        st = cfg.get_station(st_code)
        d_deg, _, _ = sphere_diff(st.lat, st.lon, true_lat, true_lon)
        tp = tm.travel_time("P", d_deg, true_z)
        ts = tm.travel_time("S", d_deg, true_z)
        if tp is not None:
            picks.append(PhasePick(name="P", onset=format_sh_time(t0 + tp), station=st_code, comp="Z", weight=9))
        if ts is not None:
            picks.append(PhasePick(name="S", onset=format_sh_time(t0 + ts), station=st_code, comp="N", weight=9))
    return picks


class TestNonLinLoc(unittest.TestCase):
    def test_binaries_available_and_no_pyqt6_imports(self) -> None:
        self.assertTrue(is_nonlinloc_available())
        bins = find_nlloc_binaries()
        for tool in ("NLLoc", "Vel2Grid", "Grid2Time"):
            self.assertIsNotNone(bins.get(tool))
            assert bins[tool] is not None
            self.assertTrue(os.access(bins[tool], os.X_OK))

        path = os.path.abspath(nll_mod.__file__)
        with open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "PyQt6")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "PyQt6")

    def test_local_inversion_fixed_and_free_depth_and_ml_exclusion(self) -> None:
        cfg = get_config()
        picks = _make_local_picks(50.23, 12.60, 10.0)
        # Add ML picks that must be ignored by NonLinLoc
        picks.extend([
            PhasePick(name="ML", onset="13-MAY-2018_16:55:45.000", station="GRA1", comp="N", weight=2, ampl=500.0, period=0.2),
            PhasePick(name="AMPL", onset="13-MAY-2018_16:55:45.000", station="MOX", comp="E", weight=2),
        ])

        p_fix, res_fix, diag_fix = locate_network_nonlinloc(
            picks, depth_km=10.0, free_depth=False, config=cfg, return_diagnostics=True
        )
        self.assertEqual(p_fix.source, "NONLINLOC")
        self.assertAlmostEqual(p_fix.lat, 50.23, delta=0.15)
        self.assertAlmostEqual(p_fix.lon, 12.60, delta=0.15)
        self.assertAlmostEqual(p_fix.depth, 10.0, places=2)
        self.assertIsNotNone(p_fix.error_ellipse)
        self.assertTrue(diag_fix.converged)
        self.assertNotIn("GRA1:ML", res_fix)
        self.assertNotIn("MOX:AMPL", res_fix)

        p_free, _res_free, diag_free = locate_network_nonlinloc(
            picks, depth_km=10.0, free_depth=True, config=cfg, return_diagnostics=True
        )
        self.assertAlmostEqual(p_free.lat, 50.23, delta=0.15)
        self.assertAlmostEqual(p_free.lon, 12.60, delta=0.15)
        self.assertAlmostEqual(p_free.depth, 10.0, delta=6.0)
        self.assertEqual(diag_free.context_data.get("solver"), "NONLINLOC")
        self.assertIsNotNone(diag_free.confidence_ellipse)

    def test_edt_outlier_resistance_and_station_exclusion(self) -> None:
        cfg = get_config()
        picks = _make_local_picks(50.23, 12.60, 10.0)
        # Corrupt BFO P pick by +15 s
        for pk in picks:
            if pk.station == "BFO" and pk.name == "P":
                pk.onset = format_sh_time(pk.onset_epoch + 15.0)

        p_edt, _res, diag_edt = locate_network_nonlinloc(
            picks, depth_km=10.0, free_depth=False, config=cfg, robust=True, return_diagnostics=True
        )
        self.assertAlmostEqual(p_edt.lat, 50.23, delta=0.25)
        self.assertAlmostEqual(p_edt.lon, 12.60, delta=0.25)
        self.assertTrue(any(e.station == "BFO" and e.is_outlier for e in diag_edt.residuals))

        p_ex, _res_ex, diag_ex = locate_network_nonlinloc(
            picks, depth_km=10.0, free_depth=False, config=cfg, excluded_stations=["BFO"], return_diagnostics=True
        )
        self.assertAlmostEqual(p_ex.lat, 50.23, delta=0.15)
        self.assertLess(diag_ex.rmse, 0.5)

    def test_global_mode_teleseismic_inversion(self) -> None:
        cfg = get_config()
        tm = get_ttt_manager(cfg.inputs_dir)
        t0 = 1526230528.0
        tlat, tlon, tz = 38.0, 142.0, 33.0
        picks = []
        for s in ("GRA1", "BFO", "KIEV", "KONO", "MAJO"):
            st = cfg.get_station(s)
            if st.lat == 0.0 and st.lon == 0.0:
                continue
            d_deg, _, _ = sphere_diff(st.lat, st.lon, tlat, tlon)
            tp = tm.travel_time("P", d_deg, tz)
            ts = tm.travel_time("S", d_deg, tz)
            if tp:
                picks.append(PhasePick(name="P", onset=format_sh_time(t0 + tp), station=s, comp="Z", weight=9))
            if ts:
                picks.append(PhasePick(name="S", onset=format_sh_time(t0 + ts), station=s, comp="N", weight=9))

        param, _res, diag = locate_network_nonlinloc(
            picks, depth_km=33.0, free_depth=True, config=cfg, mode="GLOBAL", return_diagnostics=True
        )
        self.assertEqual(diag.context_data.get("nlloc_mode"), "GLOBAL")
        self.assertAlmostEqual(param.lat, tlat, delta=1.5)
        self.assertAlmostEqual(param.lon, tlon, delta=1.5)
        self.assertAlmostEqual(param.depth, tz, delta=15.0)
        self.assertLess(diag.rmse, 1.0)

    def test_network_location_dialog_switches_nonlinloc_and_geiger(self) -> None:
        app = _ensure_qapp()
        cfg = get_config()
        picks = _make_local_picks(50.23, 12.60, 10.0)
        dlg = NetworkLocationDialog(picks, initial_depth=10.0, config=cfg)
        try:
            self.assertEqual(dlg.solver_combo.currentData(), "NONLINLOC")
            self.assertIsNotNone(dlg.result_param)
            assert dlg.result_param is not None
            self.assertEqual(dlg.result_param.source, "NONLINLOC")
            self.assertIn("NonLinLoc", dlg.summary_lbl.text())

            # Switch to Geiger / LocSAT
            idx_geiger = dlg.solver_combo.findData("GEIGER")
            self.assertGreaterEqual(idx_geiger, 0)
            dlg.solver_combo.setCurrentIndex(idx_geiger)
            dlg.run_location()
            app.processEvents()
            assert dlg.result_param is not None
            self.assertEqual(dlg.result_param.source, "LOCSAT/GEIGER")
            self.assertIn("Geiger", dlg.summary_lbl.text())
        finally:
            dlg.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()

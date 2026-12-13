"""Reference tests for USGS SKHASH, Pyrocko MomentTensor, and ObsPy TauP takeoff angles."""

from __future__ import annotations

import math
import os
import unittest
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from shm_app.core.config_station import get_config  # noqa: E402
from shm_app.core.models import AnalysisParamSet, PhasePick, Trace  # noqa: E402
from shm_app.gui.fit_dialog import FitDiagnosticWindow  # noqa: E402
from shm_app.interpreter.sh_engine import SHCommandEngine  # noqa: E402
from shm_app.io.quakeml import export_quakeml, parse_quakeml  # noqa: E402
from shm_app.seismology.focal_mechanism import (  # noqa: E402
    auxiliary_nodal_plane,
    decompose_moment_tensor,
    estimate_takeoff_angle,
    is_pyrocko_available,
    kagan_angle_deg,
    moment_tensor_from_sdr,
    p_wave_radiation_pattern,
    solve_focal_mechanism,
)
from shm_app.seismology.skhash_solver import is_skhash_available  # noqa: E402
from shm_app.seismology.traveltime import get_ttt_manager, sphere_diff  # noqa: E402


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _synthetic_obs(
    strike: float,
    dip: float,
    rake: float,
    min_abs_rad: float = 0.08,
) -> list[tuple[float, float, int]]:
    obs: list[tuple[float, float, int]] = []
    for az in np.arange(0.0, 360.0, 20.0):
        for ih in (15.0, 30.0, 50.0, 70.0, 85.0):
            rad = float(p_wave_radiation_pattern(strike, dip, rake, float(ih), float(az)))
            if abs(rad) >= min_abs_rad:
                obs.append((float(az), float(ih), 1 if rad > 0.0 else -1))
    return obs


class TestFocalMechanismReference(unittest.TestCase):
    def test_reference_libraries_available(self) -> None:
        self.assertTrue(is_pyrocko_available())
        self.assertTrue(is_skhash_available())

    def test_pyrocko_moment_tensor_decomposition_and_kagan_angle(self) -> None:
        mt_dc = moment_tensor_from_sdr(35.0, 58.0, -125.0, mw=4.5)
        self.assertAlmostEqual(mt_dc["dc_pct"], 100.0, places=4)
        self.assertAlmostEqual(mt_dc["clvd_pct"], 0.0, places=4)
        self.assertAlmostEqual(mt_dc["iso_pct"], 0.0, places=4)
        self.assertAlmostEqual(mt_dc["mw"], 4.5, places=3)
        self.assertGreater(mt_dc["scalar_moment"], 1e15)

        # Round-trip decompose in both NED and USE conventions
        dec_ned = decompose_moment_tensor(mt_dc["m_ned"], convention="ned")
        dec_use = decompose_moment_tensor(mt_dc["m_use"], convention="use")
        self.assertAlmostEqual(dec_ned["dc_pct"], 100.0, places=4)
        self.assertAlmostEqual(dec_use["dc_pct"], 100.0, places=4)
        self.assertAlmostEqual(dec_ned["scalar_moment"], dec_use["scalar_moment"], delta=dec_ned["scalar_moment"] * 1e-6)

        # Pure isotropic explosion: Mnn = Mee = Mdd = 1e16
        dec_iso = decompose_moment_tensor([1e16, 1e16, 1e16, 0.0, 0.0, 0.0], convention="ned")
        self.assertAlmostEqual(dec_iso["iso_pct"], 100.0, places=4)
        self.assertAlmostEqual(dec_iso["dc_pct"], 0.0, places=4)

        # Pure CLVD: eigenvalues (2, -1, -1)
        dec_clvd = decompose_moment_tensor([2e15, -1e15, -1e15, 0.0, 0.0, 0.0], convention="ned")
        self.assertAlmostEqual(dec_clvd["clvd_pct"], 100.0, places=3)
        self.assertAlmostEqual(dec_clvd["iso_pct"], 0.0, places=4)

        # Kagan angle between plane and its conjugate auxiliary plane must be 0 deg
        s2, d2, r2 = auxiliary_nodal_plane(35.0, 58.0, -125.0)
        self.assertAlmostEqual(kagan_angle_deg((35.0, 58.0, -125.0), (s2, d2, r2)), 0.0, places=4)
        # Non-zero Kagan angle for rotated strike
        self.assertAlmostEqual(kagan_angle_deg((0.0, 90.0, 0.0), (20.0, 90.0, 0.0)), 20.0, places=3)

    def test_taup_takeoff_angles(self) -> None:
        tm = get_ttt_manager()
        ih_pg = tm.takeoff_angle("Pg", 0.1, 10.0)
        ih_sg = tm.takeoff_angle("Sg", 0.1, 10.0)
        ih_tel = tm.takeoff_angle("P", 45.0, 10.0)
        self.assertIsNotNone(ih_pg)
        self.assertIsNotNone(ih_sg)
        self.assertIsNotNone(ih_tel)
        self.assertGreater(float(ih_pg), 90.0)
        self.assertGreater(float(ih_sg), 90.0)
        self.assertLess(float(ih_tel), 60.0)
        self.assertGreater(estimate_takeoff_angle(0.1, depth_km=10.0, phase="Pg", ttt=tm), 90.0)

    def test_skhash_solver_quality_uncertainty_small_n_and_sp_ratios(self) -> None:
        obs = _synthetic_obs(120.0, 60.0, -35.0)
        sol = solve_focal_mechanism(obs, grid_step_deg=5.0, refine=True, mw=4.2)

        self.assertIn("SKHASH", sol["solver"])
        self.assertIn(sol["quality"], ("A", "B", "C", "D"))
        self.assertGreaterEqual(sol["fault_plane_uncertainty"], 0.0)
        self.assertGreaterEqual(sol["aux_plane_uncertainty"], 0.0)
        self.assertGreaterEqual(sol["stdr"], 0.0)
        self.assertLessEqual(sol["stdr"], 1.0)
        self.assertGreaterEqual(sol["prob_mech"], 0.0)
        self.assertLessEqual(sol["prob_mech"], 1.0)
        self.assertEqual(sol["n_misfit"], 0)
        self.assertIn("moment_tensor", sol)
        self.assertAlmostEqual(sol["dc_pct"], 100.0, places=4)
        self.assertLess(kagan_angle_deg((120.0, 60.0, -35.0), sol), 15.0)

        # Small-N (<8) should still converge cleanly with quality D
        sol_small = solve_focal_mechanism(obs[:5], grid_step_deg=10.0, refine=True)
        self.assertTrue(sol_small["converged"])
        self.assertEqual(sol_small["quality"], "D")

        # S/P amplitude ratios integration
        sp_obs = [{"sp_ratio": 1.5} for _ in obs[:12]]
        sol_sp = solve_focal_mechanism(obs[:12], grid_step_deg=10.0, refine=True, sp_ratios=sp_obs)
        self.assertTrue(sol_sp["converged"])

    def test_quakeml_moment_tensor_roundtrip(self) -> None:
        cfg = get_config()
        tr = Trace(data=np.zeros(40), delta=0.05, station="GRA1", comp="Z")
        tr.add_or_replace_pick(PhasePick(name="P", sign=1, weight=3, station="GRA1"))
        params = AnalysisParamSet(lat=49.5, lon=11.5, depth=12.0, origin="13-MAY-2018_16:55:28.000", mag_mw=4.1)

        obs = _synthetic_obs(45.0, 55.0, 80.0)
        fm_sol = solve_focal_mechanism(obs, grid_step_deg=5.0, refine=True, mw=4.1)

        xml_str = export_quakeml([tr], params, public_id_prefix="smi:test-skhash", focal_mechanism=fm_sol)
        parsed = parse_quakeml(xml_str)
        self.assertEqual(len(parsed["focal_mechanisms"]), 1)
        fm_qml = parsed["focal_mechanisms"][0]
        self.assertIn("nodalPlane1", fm_qml)
        self.assertIn("momentTensor", fm_qml)
        self.assertIn("m_use", fm_qml["momentTensor"])
        self.assertAlmostEqual(
            fm_qml["momentTensor"]["scalar_moment"],
            fm_sol["moment_tensor"]["scalar_moment"],
            delta=fm_sol["moment_tensor"]["scalar_moment"] * 1e-4,
        )

    def test_gui_and_cli_integration(self) -> None:
        _ensure_qapp()
        obs = _synthetic_obs(25.0, 65.0, -140.0)
        fm_sol = solve_focal_mechanism(obs, grid_step_deg=5.0, refine=True, mw=3.8)

        win = FitDiagnosticWindow()
        try:
            win.display_focal_mechanism(fm_sol, switch_tab=True)
            self.assertIn("Q:", win.lbl_fm_summary.text())
            self.assertGreaterEqual(len(win.fig_beachball.axes[0].lines), 2)
        finally:
            win.close()

        # CLI FIT /FOCAL integration
        cfg = get_config()
        ev_lat, ev_lon, ev_depth = 49.5, 11.5, 12.0
        eng = SHCommandEngine(config=cfg)
        eng.current_params.lat = ev_lat
        eng.current_params.lon = ev_lon
        eng.current_params.depth = ev_depth
        for idx in range(14):
            az = idx * (360.0 / 14.0)
            dist = 2.0 + (idx % 3) * 3.0
            slat = ev_lat + dist * math.cos(math.radians(az))
            slon = ev_lon + dist * math.sin(math.radians(az)) / math.cos(math.radians(ev_lat))
            tr = Trace(data=np.zeros(20), delta=0.05, station=f"FM{idx:02d}", comp="Z")
            tr.extra_headers["station_lat"] = slat
            tr.extra_headers["station_lon"] = slon
            d_deg, az_v, _ = sphere_diff(ev_lat, ev_lon, slat, slon)
            ih = estimate_takeoff_angle(d_deg, depth_km=ev_depth, phase="P", ttt=eng.ttt)
            rad = float(p_wave_radiation_pattern(30.0, 60.0, 90.0, ih, az_v))
            if abs(rad) < 0.08:
                continue
            tr.add_or_replace_pick(PhasePick(name="P", sign=(1 if rad > 0 else -1), weight=3))
            eng.traces.append(tr)

        out = eng.execute_line("FIT /FOCAL")
        self.assertIn("SKHASH", out)
        self.assertIsNotNone(eng.last_focal_mechanism)
        self.assertIn("moment_tensor", eng.last_focal_mechanism)
        self.assertIn("quality", eng.last_focal_mechanism)


if __name__ == "__main__":
    unittest.main()

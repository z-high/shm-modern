"""Integration tests verifying the SciPy & ObsPy reference backends across all migrated subsystems."""

from __future__ import annotations

import math
import unittest

import numpy as np
from obspy import read_inventory

from shm_app.core.models import Trace
from shm_app.io.obspy_bridge import obspy_trace_to_shm, shm_trace_to_obspy
from shm_app.processing.filters import butterworth_sos, filter_trace, restitute_trace_obspy, sosfiltfilt
from shm_app.processing.polarization import compute_mdir
from shm_app.processing.spectrum import compute_welch_power_spectrum
from shm_app.processing.trace_ops import detrend_trace, hilbert_transform, resample_trace
from shm_app.seismology.array_processing import compute_array_response_function
from shm_app.seismology.geodesy import sphere_add, sphere_diff
from shm_app.seismology.picking import pick_onset_baer_kradolfer
from shm_app.seismology.traveltime import TravelTimeManager


class TestReferenceBackends(unittest.TestCase):
    def test_obspy_geodetics_wgs84_roundtrip(self) -> None:
        lat2, lon2 = sphere_add(50.2, 12.4, 2.5, 137.0)
        dist, az12, _az21 = sphere_diff(50.2, 12.4, lat2, lon2)
        self.assertAlmostEqual(dist, 2.5, places=4)
        self.assertAlmostEqual(az12, 137.0, places=3)

    def test_obspy_taup_iasp91_ak135_and_pg_sg_depth_derivative(self) -> None:
        tm_iasp = TravelTimeManager(model_name="iasp91")
        t_5 = tm_iasp.travel_time("Pg", 0.5, 5.0)
        t_20 = tm_iasp.travel_time("Pg", 0.5, 20.0)
        self.assertIsNotNone(t_5)
        self.assertIsNotNone(t_20)
        self.assertNotAlmostEqual(t_5, t_20, places=2)  # Real 1D ray-tracing depth sensitivity

        t_pkpdf = tm_iasp.travel_time("PKPdf", 150.0, 10.0)
        t_pkpab = tm_iasp.travel_time("PKPab", 150.0, 10.0)
        self.assertIsNotNone(t_pkpdf)
        self.assertIsNotNone(t_pkpab)
        self.assertLess(t_pkpdf, t_pkpab)

        tm_ak = TravelTimeManager(model_name="ak135")
        self.assertAlmostEqual(tm_ak.travel_time("P", 60.0, 33.0), 603.0, delta=5.0)

    def test_scipy_signal_filters_welch_hilbert_resample(self) -> None:
        dt = 0.05
        t = np.arange(0, 2000) * dt
        sig = np.sin(2.0 * math.pi * 1.5 * t) + 0.01 * t
        tr = Trace(data=sig, delta=dt, station="GRA1", comp="Z")

        tr_det = detrend_trace(tr)
        self.assertLess(abs(float(np.mean(tr_det.data))), 0.1)

        sos = butterworth_sos("BP", order=4, freq_lo=0.5, freq_hi=3.0, dt=dt)
        y = sosfiltfilt(sos, tr_det.data)
        self.assertEqual(y.shape, tr.data.shape)

        h = hilbert_transform(np.sin(2.0 * math.pi * 1.0 * t[:200]))
        self.assertEqual(h.size, 200)

        freqs, psd = compute_welch_power_spectrum(tr_det)
        self.assertGreater(freqs.size, 10)
        self.assertGreater(float(np.max(psd)), 0.0)

        tr_res = resample_trace(tr_det, 0.025)
        self.assertAlmostEqual(tr_res.delta, 0.025, places=6)

    def test_obspy_remove_response_and_wood_anderson_simulation(self) -> None:
        inv = read_inventory()  # ObsPy built-in GR.FUR / BW.RJOB example inventory
        net = inv[0]
        sta = net[0]
        cha = sta[0]
        resp = cha.response

        dt = 1.0 / float(cha.sample_rate or 20.0)
        n = int(round(60.0 / dt))
        t = np.arange(n, dtype=np.float64) * dt
        raw_counts = 5000.0 * np.sin(2.0 * math.pi * 1.5 * t)
        tr = Trace(
            data=raw_counts,
            delta=dt,
            station=sta.code,
            network=net.code,
            locid=cha.location_code or "",
            chan1=cha.code[0],
            chan2=cha.code[1],
            comp=cha.code[2],
            start_epoch=float((cha.start_date or sta.start_date).timestamp) + 100.0,
            calib=1.0,
            obspy_response=resp,
        )
        obs_tr = shm_trace_to_obspy(tr, raw_counts=True)
        rt_tr = obspy_trace_to_shm(obs_tr)
        self.assertEqual(rt_tr.station, tr.station)

        tr_vel = restitute_trace_obspy(tr, output="VEL")
        self.assertEqual(tr_vel.filter_name, "RESTITUTE")
        self.assertTrue(np.all(np.isfinite(tr_vel.data)))

        tr_wa = filter_trace(tr, "WOODAND")
        self.assertEqual(tr_wa.extra_headers.get("ampl_unit"), "WA_MM")
        self.assertAlmostEqual(tr_wa.extra_headers.get("wa_static_gain", 0.0), 2080.0, places=1)
        self.assertTrue(np.all(np.isfinite(tr_wa.data)))

    def test_obspy_signal_arf_polarization_and_picking(self) -> None:
        arf = compute_array_response_function([0.0, 1.0, 0.0, -1.0], [0.0, 0.0, 1.0, -1.0], slowness_max=15.0, n_grid=51, freq_hz=1.0)
        self.assertAlmostEqual(arf["arf_grid"][25, 25], 1.0, places=10)

        dt = 0.05
        t = np.arange(400, dtype=np.float64) * dt
        s = np.sin(2.0 * math.pi * 1.0 * t)
        tr_z = Trace(data=0.8 * s, delta=dt, station="GRA1", comp="Z")
        tr_n = Trace(data=-0.6 * s, delta=dt, station="GRA1", comp="N")
        tr_e = Trace(data=np.zeros_like(s), delta=dt, station="GRA1", comp="E")
        mdir = compute_mdir(tr_z, tr_n, tr_e)
        self.assertGreater(mdir["rectilinearity"], 0.99)

        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 1.0, size=2400)
        noise[1200:] += 25.0 * np.sin(2.0 * math.pi * 2.0 * np.arange(1200) * dt) * np.exp(-np.arange(1200) * dt * 0.2)
        tr_pk = Trace(data=noise, delta=dt, station="GRA1", comp="Z", start_epoch=1700000000.0)
        pk = pick_onset_baer_kradolfer(tr_pk)
        self.assertIsNotNone(pk)
        assert pk is not None
        self.assertAlmostEqual(pk.onset_epoch - tr_pk.start_epoch, 60.0, delta=1.0)

    def test_obspy_fk_bf_capon_and_scipy_surface_waves(self) -> None:
        from shm_app.core.config_station import get_config
        from shm_app.processing.surface_waves import find_surface_wave_amplitude
        from shm_app.seismology.array_processing import DEG_TO_KM, compute_fk_analysis
        from shm_app.seismology.magnitudes import compute_magnitude_ms

        cfg = get_config()
        stations = ["GRA1", "GRA2", "GRA3", "GRB1", "GRC1"]
        coords = cfg.relative_xy_km(stations, ref_station="CENTRE")
        baz_true, slo_true = 42.0, 6.5
        sx_deg = slo_true * math.sin(math.radians(baz_true))
        sy_deg = slo_true * math.cos(math.radians(baz_true))
        dt = 0.05
        t = np.arange(0.0, 30.0, dt)
        traces = []
        for st, coord in zip(stations, coords):
            xk, yk = float(coord[0]), float(coord[1])
            tau = (xk / DEG_TO_KM) * sx_deg + (yk / DEG_TO_KM) * sy_deg
            w = np.sin(2.0 * math.pi * 1.2 * (t + tau)) * np.exp(-0.5 * ((t + tau - 15.0) / 3.0) ** 2)
            traces.append(Trace(data=w, delta=dt, station=st, comp="Z"))

        res_bf = compute_fk_analysis(
            traces, t_lo=10.0, t_hi=22.0, f_lo=0.5, f_hi=2.5, max_slowness=12.0, grid_points=41, config=cfg, method="bf"
        )
        self.assertAlmostEqual(res_bf["azimuth"], baz_true, delta=3.0)
        self.assertAlmostEqual(res_bf["slowness"], slo_true, delta=0.5)

        rng = np.random.default_rng(7)
        noisy_traces = []
        for tr in traces:
            tr_n = tr.copy(copy_picks=False)
            tr_n.data = tr_n.data + rng.normal(0.0, 0.03, size=tr_n.data.size)
            noisy_traces.append(tr_n)
        res_cap = compute_fk_analysis(
            noisy_traces, t_lo=10.0, t_hi=22.0, f_lo=0.5, f_hi=2.5, max_slowness=12.0, grid_points=41, config=cfg, method="capon"
        )
        self.assertAlmostEqual(res_cap["azimuth"], baz_true, delta=3.0)
        self.assertAlmostEqual(res_cap["slowness"], slo_true, delta=1.2)

        dt_sw = 0.5
        t_sw = np.arange(0.0, 480.0, dt_sw)
        true_ampl = 50_000.0
        env = np.exp(-0.5 * ((t_sw - 220.0) / 35.0) ** 2)
        rayleigh = true_ampl * env * np.sin(2.0 * math.pi * t_sw / 20.0)
        clutter = 80_000.0 * np.sin(2.0 * math.pi * 0.25 * t_sw) + 50.0 * t_sw
        tr_sw = Trace(data=rayleigh + clutter, delta=dt_sw, station="GRFO", comp="Z")
        sw = find_surface_wave_amplitude(tr_sw, distance_deg=65.0)
        self.assertAlmostEqual(sw["ampl_nm"], true_ampl, delta=0.05 * true_ampl)
        self.assertAlmostEqual(sw["ms"], compute_magnitude_ms(true_ampl, 20.0, 65.0), delta=0.04)


if __name__ == "__main__":
    unittest.main()

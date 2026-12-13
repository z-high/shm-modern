"""Tests for the BGR EIDA FDSN-WS Mini-SEED downloader plugin, SH command, and GUI dialog."""

from __future__ import annotations

import os
import struct
import tempfile
import unittest
from unittest import mock
import urllib.parse

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QApplication

from shm_app.core.config_station import SHMConfig, get_config
from shm_app.core.models import Trace
from shm_app.core.time_utils import month_day_to_julian, parse_sh_time
from shm_app.gui.main_window import SHMMainWindow
from shm_app.interpreter.sh_engine import SHCommandEngine
from shm_app.io.mseed import compress_steim1_record, read_mseed_bytes, write_mseed_file
from shm_app.plugins.bgr_fetch import (
    BGR_FDSN_DATASELECT_URL,
    DEG_TO_KM,
    GERMAN_NETWORK_PRESETS,
    GFZ_FDSN_DATASELECT_URL,
    GRF_STATIONS,
    GRSN_STATIONS,
    LMU_FDSN_DATASELECT_URL,
    MassDownloadSpec,
    build_dataselect_url,
    build_station_query_url,
    dataselect_to_station_url,
    discover_mass_download_stations,
    expand_channels,
    fetch_bgr_waveforms,
    format_fdsn_time,
    geress_stations,
    mass_download_waveforms,
    parse_fdsn_channel_text,
    parse_fdsn_station_text,
    parse_station_list,
    query_available_stations,
    station_to_dataselect_url,
)


def _make_steim1_mseed_bytes(station: str, channel: str, start_epoch: float, n_samples: int = 1200, dt: float = 0.05) -> bytes:
    """Create valid multi-record Steim-1 Mini-SEED bytes matching BGR output."""
    t = np.arange(n_samples, dtype=np.float64) * dt
    counts = np.round(500.0 * np.sin(2.0 * np.pi * 1.2 * t)).astype(np.int32)
    chunks = []
    idx = 0
    seq = 1
    prev = 0
    while idx < counts.size:
        rec, packed = compress_steim1_record(
            counts[idx:],
            station=station,
            channel=channel,
            network="GR",
            locid="",
            start_epoch=start_epoch + idx * dt,
            dt=dt,
            seqno=seq,
            prev_sample=prev,
            reclth=512,
        )
        chunks.append(rec)
        prev = int(counts[idx + packed - 1])
        idx += packed
        seq += 1
    return b"".join(chunks)


def _make_float32_mseed_bytes(station: str, channel: str, start_epoch: float, values: np.ndarray, dt: float = 0.05) -> bytes:
    """Build a 512-byte Mini-SEED record with IEEE float32 (encoding=4) payload."""
    import datetime

    dt_obj = datetime.datetime.fromtimestamp(start_epoch, tz=datetime.timezone.utc)
    jday = month_day_to_julian(dt_obj.year, dt_obj.month, dt_obj.day)
    rate = int(round(1.0 / dt))
    nsmp = int(values.size)
    hdr = struct.pack(
        ">6scB5s2s3s2sHHBBBBHHhhBBBBiHH",
        b"000001",
        b"D",
        9,
        f"{station[:5]:<5s}".encode("ascii"),
        b"00",
        f"{channel[:3]:<3s}".encode("ascii"),
        b"GR",
        dt_obj.year,
        jday,
        dt_obj.hour,
        dt_obj.minute,
        dt_obj.second,
        0,
        0,
        nsmp,
        rate,
        1,
        0,
        0,
        0,
        1,
        0,
        64,
        48,
    )
    blk1000 = struct.pack(">HHBBBB", 1000, 0, 4, 1, 9, 0) + (b"\x00" * 8)
    payload = values.astype(">f4").tobytes()
    pad = b"\x00" * (512 - 64 - len(payload))
    return hdr + blk1000 + payload + pad


class TestBGRFetchCore(unittest.TestCase):
    def test_url_builder_channels_and_time_formatting(self) -> None:
        t0 = parse_sh_time("2024-05-01T12:00:00")
        t1 = t0 + 300.0
        self.assertEqual(format_fdsn_time(t0), "2024-05-01T12:00:00")
        self.assertEqual(expand_channels("BH", ("Z", "N")), ["BHZ", "BHN"])
        self.assertEqual(expand_channels("HHZ,BH?", ("Z",)), ["HHZ", "BH?"])
        self.assertEqual(parse_station_list("gra1, fur; BFO gra1"), ["GRA1", "FUR", "BFO"])

        url = build_dataselect_url(
            BGR_FDSN_DATASELECT_URL,
            network="GR",
            station="GRA1",
            channels=["BHZ", "BHN", "BHE"],
            start_epoch=t0,
            end_epoch=t1,
            location="*",
        )
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        self.assertEqual(parsed.netloc, "eida.bgr.de")
        self.assertEqual(qs["network"], ["GR"])
        self.assertEqual(qs["station"], ["GRA1"])
        self.assertEqual(qs["channel"], ["BHZ,BHN,BHE"])
        self.assertEqual(qs["starttime"], ["2024-05-01T12:00:00"])
        self.assertEqual(qs["endtime"], ["2024-05-01T12:05:00"])
        self.assertNotIn("location", qs)

        url_loc = build_dataselect_url(
            BGR_FDSN_DATASELECT_URL,
            network="GR",
            station="GRA1",
            channels="BHZ",
            start_epoch=t0,
            end_epoch=t1,
            location="00",
        )
        qs_loc = urllib.parse.parse_qs(urllib.parse.urlparse(url_loc).query)
        self.assertEqual(qs_loc["location"], ["00"])

        with self.assertRaises(ValueError):
            build_dataselect_url(BGR_FDSN_DATASELECT_URL, "GR", "GRA1", "BHZ", t0, t0)

    def test_read_mseed_bytes_supports_float32_and_steim1(self) -> None:
        t0 = parse_sh_time("2024-06-10T08:30:00")
        vals = np.linspace(-10.0, 25.0, 50, dtype=np.float64)
        raw_f32 = _make_float32_mseed_bytes("FUR", "BHZ", t0, vals, dt=0.05)
        trs = read_mseed_bytes(raw_f32, config=get_config())
        self.assertEqual(len(trs), 1)
        self.assertEqual(trs[0].station, "FUR")
        self.assertEqual(trs[0].locid, "00")
        self.assertAlmostEqual(trs[0].data[0] / trs[0].calib, -10.0, places=4)
        self.assertAlmostEqual(trs[0].data[-1] / trs[0].calib, 25.0, places=4)

    def test_fetch_bgr_waveforms_saves_mseed_sfd_and_handles_nodata_error(self) -> None:
        t0 = parse_sh_time("2024-05-01T12:00:00")
        cfg = get_config()
        payload_gra1 = (
            _make_steim1_mseed_bytes("GRA1", "BHZ", t0 - 5.0, n_samples=1600)
            + _make_steim1_mseed_bytes("GRA1", "BHN", t0 - 5.0, n_samples=1600)
        )

        def fake_open(url: str, _timeout: float):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            sta = qs["station"][0]
            if sta == "GRA1":
                return 200, payload_gra1
            if sta == "GRB1":
                return 204, b""
            if sta == "BAD":
                return 200, b"<html>502 Bad Gateway</html>"
            raise TimeoutError("timed out")

        progress_calls = []
        with tempfile.TemporaryDirectory() as tmp:
            summary = fetch_bgr_waveforms(
                stations=["GRA1", "GRB1", "BAD", "FUR"],
                start_time="2024-05-01T12:00:00",
                duration=40.0,
                output_dir=tmp,
                network="GR",
                channels="BHZ,BHN",
                config=cfg,
                opener=fake_open,
                progress_cb=lambda i, n, r: progress_calls.append((i, n, r.station, r.status)),
            )

            self.assertFalse(summary.cancelled)
            self.assertEqual(len(progress_calls), 4)
            by_st = {r.station: r for r in summary.results}
            self.assertEqual(by_st["GRA1"].status, "ok")
            self.assertEqual(by_st["GRA1"].n_traces, 2)
            self.assertTrue(os.path.isfile(by_st["GRA1"].filepath))
            self.assertEqual(by_st["GRB1"].status, "nodata")
            self.assertEqual(by_st["BAD"].status, "error")
            self.assertEqual(by_st["FUR"].status, "error")
            self.assertFalse(any("BAD" in fn for fn in os.listdir(tmp)))
            self.assertIsNotNone(summary.sfd_path)
            self.assertTrue(os.path.isfile(summary.sfd_path))

            # Traces should be trimmed close to requested 40 s duration
            self.assertEqual(len(summary.traces), 2)
            for tr in summary.traces:
                self.assertAlmostEqual(tr.start_epoch, t0, delta=0.06)
                self.assertAlmostEqual(tr.duration, 40.0, delta=0.2)

    def test_fetch_cancel_stops_remaining_stations(self) -> None:
        raw = _make_steim1_mseed_bytes("GRA1", "BHZ", parse_sh_time("2024-05-01T12:00:00"), n_samples=400)
        count = 0

        def fake_open(_url: str, _timeout: float):
            nonlocal count
            count += 1
            return 200, raw

        with tempfile.TemporaryDirectory() as tmp:
            summary = fetch_bgr_waveforms(
                stations=["GRA1", "GRA2", "GRA3"],
                start_time="2024-05-01T12:00:00",
                duration=15.0,
                output_dir=tmp,
                opener=fake_open,
                cancel_check=lambda: count >= 1,
            )
            self.assertTrue(summary.cancelled)
            self.assertEqual(len(summary.results), 1)

    def test_german_network_presets_and_station_discovery(self) -> None:
        self.assertIn("TH", GERMAN_NETWORK_PRESETS)
        self.assertIn("SX", GERMAN_NETWORK_PRESETS)
        self.assertIn("BW", GERMAN_NETWORK_PRESETS)
        self.assertIn("GE", GERMAN_NETWORK_PRESETS)
        self.assertEqual(GERMAN_NETWORK_PRESETS["BW"].dataselect_url, LMU_FDSN_DATASELECT_URL)
        self.assertEqual(GERMAN_NETWORK_PRESETS["GE"].dataselect_url, GFZ_FDSN_DATASELECT_URL)

        st_url = dataselect_to_station_url(BGR_FDSN_DATASELECT_URL)
        self.assertEqual(st_url, "https://eida.bgr.de/fdsnws/station/1/query")

        t0 = parse_sh_time("2020-10-30T11:51:00")
        q_url = build_station_query_url(st_url, "TH", ["BHZ"], t0, t0 + 1800.0)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(q_url).query)
        self.assertEqual(qs["format"], ["text"])
        self.assertEqual(qs["level"], ["station"])
        self.assertEqual(qs["network"], ["TH"])
        self.assertEqual(qs["channel"], ["BHZ"])

        sample_text = (
            "#Network|Station|Latitude|Longitude|Elevation|SiteName|StartTime|EndTime\n"
            "TH|SCHD|50.5351|11.2119|761.0|Schmiedefeld|2015-01-01T00:00:00|\n"
            "TH|NEWTH|50.9000|11.5000|300.0|Jena Test|2019-01-01T00:00:00|\n"
            "TH|SCHD|50.5351|11.2119|761.0|Schmiedefeld|2015-01-01T00:00:00|\n"
        )
        parsed = parse_fdsn_station_text(sample_text)
        self.assertEqual([s.station for s in parsed], ["NEWTH", "SCHD"])
        self.assertEqual(parsed[1].site_name, "Schmiedefeld")

        cfg = get_config()
        cfg.stations.pop("NEWTH", None)
        discovered = query_available_stations(
            network="TH",
            start_time=t0,
            duration=1800.0,
            channels=["BHZ"],
            config=cfg,
            opener=lambda _u, _t: (200, sample_text.encode("utf-8")),
        )
        self.assertEqual([s.station for s in discovered], ["NEWTH", "SCHD"])
        self.assertIn("NEWTH", cfg.stations)
        self.assertAlmostEqual(cfg.stations["NEWTH"].lat, 50.9, places=4)
        cfg.stations.pop("NEWTH", None)


class TestBGRFetchEngineAndGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._sess_dir = tempfile.TemporaryDirectory()
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "SHM_SESSION_PATH": os.path.join(self._sess_dir.name, "session.json"),
                "SHM_NO_SESSION_PROMPT": "1",
            },
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self.app.processEvents()
        self._env_patch.stop()
        self._sess_dir.cleanup()

    def test_sh_engine_fetch_command(self) -> None:
        t0 = parse_sh_time("2024-05-01T12:00:00")
        raw = _make_steim1_mseed_bytes("BFO", "BHZ", t0, n_samples=600)
        eng = SHCommandEngine(config=get_config())

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("shm_app.plugins.bgr_fetch._default_http_open", return_value=(200, raw)):
                out = eng.execute_line(f"FETCH /BGR GR BFO BHZ 2024-05-01T12:00:00 20 /OUT={tmp}")
                self.assertIn("Fetched 1 Mini-SEED trace(s)", out)
                self.assertEqual(len(eng.traces), 1)
                self.assertEqual(eng.traces[0].station, "BFO")

                # /APPEND preserves existing traces
                eng.execute_line(f"FETCH /BGR GR BFO BHZ 2024-05-01T12:00:00 20 /OUT={tmp} /APPEND")
                self.assertEqual(len(eng.traces), 2)

    def test_gui_dialog_download_load_undo_and_close(self) -> None:
        from shm_app.plugins.bgr_dialog import BGRFetchDialog

        win = SHMMainWindow(autoload_example=True)
        n_initial = len(win.engine.traces)
        win.show()
        self.app.processEvents()

        try:
            win.action_open_bgr_fetch_dialog()
            self.app.processEvents()
            dlgs = [d for d in win._open_dialogs if isinstance(d, BGRFetchDialog)]
            self.assertEqual(len(dlgs), 1)
            dlg = dlgs[0]
            self.assertTrue(dlg.isVisible())
            self.assertGreaterEqual(dlg.network_combo.minimumWidth(), 130)
            self.assertGreaterEqual(dlg.location_combo.minimumWidth(), 120)
            self.assertGreaterEqual(dlg.chan_combo.minimumWidth(), 170)
            self.assertGreaterEqual(dlg.chan_combo.view().minimumWidth(), 210)

            # Check no size grip and no auto-default button artifacts
            from PyQt6.QtCore import QDate, QTime
            from PyQt6.QtWidgets import QPushButton
            self.assertFalse(dlg.isSizeGripEnabled())
            for btn in dlg.findChildren(QPushButton):
                self.assertFalse(btn.autoDefault())
                self.assertFalse(btn.isDefault())

            # Calling again raises existing dialog instead of spawning duplicates
            win.action_open_bgr_fetch_dialog()
            self.assertEqual(len([d for d in win._open_dialogs if isinstance(d, BGRFetchDialog)]), 1)

            # Configure preset & custom window
            dlg._apply_station_preset(["GRA1", "BFO"])
            self.assertEqual(dlg.selected_stations(), ["GRA1", "BFO"])
            self.assertTrue(set(geress_stations()).issuperset({"GEA0", "GEC2"}))
            self.assertIn("GRA1", GRF_STATIONS)
            self.assertIn("BFO", GRSN_STATIONS)

            t0 = parse_sh_time("2024-05-01T12:00:00")
            raw_gra1 = _make_steim1_mseed_bytes("GRA1", "BHZ", t0, n_samples=500)
            raw_bfo = _make_steim1_mseed_bytes("BFO", "BHZ", t0, n_samples=500)

            def fake_http(url: str, _timeout: float):
                sta = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["station"][0]
                return 200, (raw_gra1 if sta == "GRA1" else raw_bfo)

            with tempfile.TemporaryDirectory() as tmp:
                dlg.out_dir_edit.setText(tmp)
                dlg.set_start_time("2024-05-01T12:00:00")
                dlg.dur_spin.setValue(600.0)
                self.assertEqual(dlg.start_date_edit.date(), QDate(2024, 5, 1))
                self.assertEqual(dlg.start_time_edit.time(), QTime(12, 0, 0))
                self.assertEqual(dlg.end_time_edit.time(), QTime(12, 10, 0))
                self.assertIn("10 min", dlg.dur_human_lbl.text())

                # Adjusting End time updates Duration cleanly
                dlg.end_time_edit.setTime(QTime(12, 25, 0))
                self.assertAlmostEqual(dlg.dur_spin.value(), 1500.0, places=1)

                # Shifting End earlier than Start shifts Start back while preserving Duration
                dlg.dur_spin.setValue(120.0)
                dlg.end_time_edit.setTime(QTime(11, 30, 0))
                self.assertEqual(dlg.start_time_edit.time(), QTime(11, 28, 0))

                dlg.set_time_window(t0, 20.0)
                dlg.chk_z.setChecked(True)
                dlg.chk_n.setChecked(False)
                dlg.chk_e.setChecked(False)
                dlg.chk_append.setChecked(False)

                with mock.patch("shm_app.plugins.bgr_fetch._default_http_open", side_effect=fake_http):
                    dlg._start_download()
                    worker = dlg._worker
                    self.assertIsNotNone(worker)
                    self.assertTrue(worker.wait(5000))
                    self.app.processEvents()

            self.assertEqual(len(win.engine.traces), 2)
            self.assertEqual({t.station for t in win.engine.traces}, {"GRA1", "BFO"})

            # Undo restores previous workspace traces cleanly
            win.action_undo()
            self.assertEqual(len(win.engine.traces), n_initial)

            # Closing with corner X removes from _open_dialogs
            QApplication.sendEvent(dlg, QCloseEvent())
            self.assertEqual([d for d in win._open_dialogs if isinstance(d, BGRFetchDialog)], [])
        finally:
            for d in list(win._open_dialogs):
                d.close()
            win.close()
            self.app.processEvents()

    def test_gui_network_switch_suggestions_and_query_available(self) -> None:
        from shm_app.plugins.bgr_dialog import BGRFetchDialog

        dlg = BGRFetchDialog(config=get_config())
        try:
            # Switching to TH loads TH station suggestions and keeps BGR URL
            dlg.network_combo.setCurrentText("TH")
            self.app.processEvents()
            self.assertEqual(dlg.url_edit.text(), BGR_FDSN_DATASELECT_URL)
            self.assertIn("SCHD", dlg.station_checks)
            self.assertIn("SONN", dlg.station_checks)
            self.assertIn("SCHD", dlg.selected_stations())

            # Switching to BW automatically switches endpoint to LMU and loads BW suggestions
            dlg.network_combo.setCurrentText("BW")
            self.app.processEvents()
            self.assertEqual(dlg.url_edit.text(), LMU_FDSN_DATASELECT_URL)
            self.assertIn("FUR", dlg.station_checks)

            # Switching to GE automatically switches endpoint to GFZ
            dlg.network_combo.setCurrentText("GE")
            self.app.processEvents()
            self.assertEqual(dlg.url_edit.text(), GFZ_FDSN_DATASELECT_URL)
            self.assertIn("RUE", dlg.station_checks)

            # Query Available filters checkboxes down to server-available stations
            dlg.network_combo.setCurrentText("TH")
            self.app.processEvents()
            sample_text = (
                "#Network|Station|Latitude|Longitude|Elevation|SiteName|StartTime|EndTime\n"
                "TH|POSS|51.3327|10.8668|425.0|Possen|2015-01-01T00:00:00|\n"
                "TH|SCHD|50.5351|11.2119|761.0|Schmiedefeld|2015-01-01T00:00:00|\n"
            ).encode("utf-8")
            with mock.patch("shm_app.plugins.bgr_fetch._default_http_open", return_value=(200, sample_text)):
                dlg._start_station_discovery()
                worker = dlg._discovery_worker
                self.assertIsNotNone(worker)
                self.assertTrue(worker.wait(5000))
                self.app.processEvents()

            self.assertEqual(dlg.selected_stations(), ["POSS", "SCHD"])
            self.assertIn("Schmiedefeld", dlg.station_checks["SCHD"].toolTip())
        finally:
            dlg.close()
            self.app.processEvents()


_SAMPLE_STATIONXML_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.1">
  <Source>TEST</Source>
  <Network code="{net}">
    <Station code="{sta}">
      <Latitude>{lat}</Latitude>
      <Longitude>{lon}</Longitude>
      <Elevation>500.0</Elevation>
      <Site><Name>{site}</Name></Site>
      <Channel code="{cha}" locationCode="" startDate="2010-01-01T00:00:00">
        <Latitude>{lat}</Latitude>
        <Longitude>{lon}</Longitude>
        <Elevation>500.0</Elevation>
        <Depth>0.0</Depth>
        <Azimuth>0.0</Azimuth>
        <Dip>-90.0</Dip>
        <SampleRate>20.0</SampleRate>
        <Sensor><Description>STS-2</Description></Sensor>
        <Response>
          <InstrumentSensitivity>
            <Value>500000000.0</Value>
            <Frequency>1.0</Frequency>
            <InputUnits><Name>m/s</Name></InputUnits>
            <OutputUnits><Name>COUNTS</Name></OutputUnits>
          </InstrumentSensitivity>
        </Response>
      </Channel>
    </Station>
  </Network>
</FDSNStationXML>
"""


class TestMassDownloadCoreAndGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._sess_dir = tempfile.TemporaryDirectory()
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "SHM_SESSION_PATH": os.path.join(self._sess_dir.name, "session.json"),
                "SHM_NO_SESSION_PROMPT": "1",
            },
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self.app.processEvents()
        self._env_patch.stop()
        self._sess_dir.cleanup()

    def test_parse_channel_text_and_mass_discovery_filters(self) -> None:
        self.assertEqual(
            station_to_dataselect_url("https://eida.ig.cas.cz/fdsnws/station/1/query"),
            "https://eida.ig.cas.cz/fdsnws/dataselect/1/query",
        )
        t0 = parse_sh_time("2018-05-13T16:54:00")
        ch_text_bgr = (
            "#Network|Station|Location|Channel|Latitude|Longitude|Elevation|Depth|Azimuth|Dip|SensorDescription|Scale|ScaleFreq|ScaleUnits|SampleRate|StartTime|EndTime\n"
            "SX|KLIN||HHZ|50.365|12.463|680|0|0|-90|STS-2|629145000|1.0|m/s|100|2010-01-01T00:00:00|\n"
            "SX|KLIN||HHN|50.365|12.463|680|0|0|0|STS-2|629145000|1.0|m/s|100|2010-01-01T00:00:00|\n"
            "SX|KLIN||HHE|50.365|12.463|680|0|90|0|STS-2|629145000|1.0|m/s|100|2010-01-01T00:00:00|\n"
            "SX|KLIN||BHZ|50.365|12.463|680|0|0|-90|STS-2|629145000|1.0|m/s|20|2010-01-01T00:00:00|\n"
            "TH|SCHD||BHZ|50.535|11.212|761|0|0|-90|STS-2|629145000|1.0|m/s|20|2010-01-01T00:00:00|\n"
            "SY|FAKE1||BHZ|50.300|12.400|500|0|0|-90|Synthetic|1000|1.0|m/s|20|2010-01-01T00:00:00|\n"
        )
        ch_text_cz = (
            "#Network|Station|Location|Channel|Latitude|Longitude|Elevation|Depth|Azimuth|Dip|SensorDescription|Scale|ScaleFreq|ScaleUnits|SampleRate|StartTime|EndTime\n"
            "WB|NKC||HHZ|50.233|12.448|564|0|0|-90|STS-2|629145000|1.0|m/s|250|2010-01-01T00:00:00|\n"
            "WB|NKC||HHN|50.233|12.448|564|0|0|0|STS-2|629145000|1.0|m/s|250|2010-01-01T00:00:00|\n"
            "WB|NKC||HHE|50.233|12.448|564|0|90|0|STS-2|629145000|1.0|m/s|250|2010-01-01T00:00:00|\n"
        )
        routing_post = (
            "https://eida.ig.cas.cz/fdsnws/station/1/query\n"
            "WB NKC * * 2018-05-13T16:54:00 2018-05-13T16:58:00\n"
        )

        # Direct parse check
        parsed_st, parsed_ch = parse_fdsn_channel_text(
            ch_text_bgr,
            dataselect_url=BGR_FDSN_DATASELECT_URL,
            provider="BGR",
            center_lat=50.265,
            center_lon=12.436,
        )
        self.assertEqual(len(parsed_st), 3)
        self.assertEqual(len(parsed_ch), 6)
        klin = next(s for s in parsed_st if s.station == "KLIN")
        self.assertTrue(klin.has_sensitivity)
        self.assertLess(klin.distance_km, 20.0)

        def fake_open(url: str, _timeout: float):
            if "eidaws/routing" in url:
                return 200, routing_post.encode("utf-8")
            if "eida.bgr.de" in url:
                return 200, ch_text_bgr.encode("utf-8")
            if "eida.ig.cas.cz" in url:
                return 200, ch_text_cz.encode("utf-8")
            if "geofon.gfz.de" in url:
                raise TimeoutError("GFZ temporarily unavailable")
            return 204, b""

        cfg = SHMConfig()
        cfg.stations.pop("NKC", None)
        cfg.stations.pop("KLIN", None)
        try:
            spec = MassDownloadSpec(
                center_lat=50.265,
                center_lon=12.436,
                max_radius_deg=150.0 / DEG_TO_KM,
                start_epoch=t0,
                duration=240.0,
                channels=("HH?", "BH?"),
                network="*,-SY",
                providers=("BGR", "GFZ"),
                use_eida_routing=True,
                prefer_best_channel=True,
                min_interstation_km=0.0,
                max_stations=0,
            )
            res = discover_mass_download_stations(spec, config=cfg, opener=fake_open)
            self.assertFalse(res.cancelled)
            self.assertEqual([f"{s.network}.{s.station}" for s in res.stations], ["WB.NKC", "SX.KLIN", "TH.SCHD"])
            # Best band selection kept only HH* for KLIN instead of duplicating BHZ
            klin_res = next(s for s in res.stations if s.station == "KLIN")
            self.assertEqual(klin_res.channels, ("HHE", "HHN", "HHZ"))
            # GFZ failure recorded as non-fatal warning while BGR + IGCAS succeeded
            self.assertTrue(any("GFZ" in w for w in res.warnings))
            # Coordinates & calibration registered into SHMConfig
            self.assertIn("NKC", cfg.stations)
            self.assertAlmostEqual(cfg.stations["NKC"].lat, 50.233, places=3)
            ch_meta = cfg.get_channel_metadata("WB", "NKC", "", "HHZ", t0)
            self.assertIsNotNone(ch_meta)
            self.assertAlmostEqual(cfg._stationxml_calib_nm_per_count(ch_meta), 1e9 / 629145000.0, places=4)

            # Minimum inter-station spacing drops KLIN (~14.7 km from NKC) when min_interstation_km=25
            spec_spaced = MassDownloadSpec(
                center_lat=50.265,
                center_lon=12.436,
                max_radius_deg=150.0 / DEG_TO_KM,
                start_epoch=t0,
                duration=240.0,
                channels=("HH?", "BH?"),
                network="*,-SY",
                providers=("BGR",),
                use_eida_routing=True,
                min_interstation_km=25.0,
            )
            res_spaced = discover_mass_download_stations(spec_spaced, config=cfg, opener=fake_open)
            self.assertEqual([f"{s.network}.{s.station}" for s in res_spaced.stations], ["WB.NKC", "TH.SCHD"])
        finally:
            cfg.stations.pop("NKC", None)
            cfg.stations.pop("KLIN", None)

    def test_mass_download_waveforms_with_stationxml_and_sh_command(self) -> None:
        t0 = parse_sh_time("2018-05-13T16:54:00")
        raw_nkc = _make_steim1_mseed_bytes("NKC", "HHZ", t0, n_samples=600)
        raw_klin = _make_steim1_mseed_bytes("KLIN", "HHZ", t0, n_samples=600)
        xml_nkc = _SAMPLE_STATIONXML_TEMPLATE.format(net="WB", sta="NKC", lat=50.233, lon=12.448, site="Novy Kostel", cha="HHZ").encode("utf-8")
        xml_klin = _SAMPLE_STATIONXML_TEMPLATE.format(net="SX", sta="KLIN", lat=50.365, lon=12.463, site="Klingenthal", cha="HHZ").encode("utf-8")
        ch_text = (
            "#Network|Station|Location|Channel|Latitude|Longitude|Elevation|Depth|Azimuth|Dip|SensorDescription|Scale|ScaleFreq|ScaleUnits|SampleRate|StartTime|EndTime\n"
            "WB|NKC||HHZ|50.233|12.448|564|0|0|-90|STS-2|500000000|1.0|m/s|20|2010-01-01T00:00:00|\n"
            "SX|KLIN||HHZ|50.365|12.463|680|0|0|-90|STS-2|500000000|1.0|m/s|20|2010-01-01T00:00:00|\n"
        ).encode("utf-8")

        def fake_open(url: str, _timeout: float):
            if "fdsnws/station" in url and "format=text" in url:
                return 200, ch_text
            if "fdsnws/station" in url and "format=xml" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                sta = qs.get("station", [""])[0]
                return 200, (xml_nkc if sta == "NKC" else xml_klin)
            if "fdsnws/dataselect" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                sta = qs.get("station", [""])[0]
                return 200, (raw_nkc if sta == "NKC" else raw_klin)
            return 204, b""

        cfg = SHMConfig()
        with tempfile.TemporaryDirectory() as tmp:
            spec = MassDownloadSpec(
                center_lat=50.265,
                center_lon=12.436,
                max_radius_deg=100.0 / DEG_TO_KM,
                start_epoch=t0,
                duration=25.0,
                channels=("HHZ",),
                providers=("BGR",),
                use_eida_routing=False,
                download_stationxml=True,
                max_workers=2,
            )
            disc, summary = mass_download_waveforms(spec, output_dir=tmp, config=cfg, opener=fake_open)
            self.assertIsNotNone(disc)
            self.assertEqual([t.station for t in summary.traces], ["NKC", "KLIN"])
            self.assertEqual(len(summary.stationxml_paths), 2)
            for xp in summary.stationxml_paths:
                self.assertTrue(os.path.isfile(xp))
            # StationXML sensitivity 5e8 counts/(m/s) -> calib = 2.0 nm/s per count
            for tr in summary.traces:
                self.assertAlmostEqual(tr.calib, 2.0, places=3)
            self.assertIsNotNone(summary.sfd_path)

            # SH console FETCH /MASS command
            eng = SHCommandEngine(config=cfg)
            with mock.patch("shm_app.plugins.bgr_fetch._default_http_open", side_effect=fake_open):
                out = eng.execute_line(
                    f"FETCH /MASS 50.265 12.436 100 HHZ 2018-05-13T16:54:00 25 /PROVIDERS=BGR /NOROUTING /OUT={tmp}"
                )
            self.assertIn("Mass-fetched 2 Mini-SEED trace(s)", out)
            self.assertEqual([t.station for t in eng.traces], ["NKC", "KLIN"])

    def test_gui_mass_download_tab_search_filter_and_download(self) -> None:
        from shm_app.plugins.bgr_dialog import BGRFetchDialog

        t0 = parse_sh_time("2018-05-13T16:54:00")
        ch_text = (
            "#Network|Station|Location|Channel|Latitude|Longitude|Elevation|Depth|Azimuth|Dip|SensorDescription|Scale|ScaleFreq|ScaleUnits|SampleRate|StartTime|EndTime\n"
            "WB|NKC||HHZ|50.233|12.448|564|0|0|-90|STS-2|500000000|1.0|m/s|20|2010-01-01T00:00:00|\n"
            "SX|KLIN||HHZ|50.365|12.463|680|0|0|-90|STS-2|500000000|1.0|m/s|20|2010-01-01T00:00:00|\n"
            "TH|SCHD||BHZ|50.535|11.212|761|0|0|-90|STS-2|500000000|1.0|m/s|20|2010-01-01T00:00:00|\n"
        ).encode("utf-8")
        raw_nkc = _make_steim1_mseed_bytes("NKC", "HHZ", t0, n_samples=500)
        raw_klin = _make_steim1_mseed_bytes("KLIN", "HHZ", t0, n_samples=500)

        def fake_http(url: str, _timeout: float):
            if "fdsnws/station" in url and "format=text" in url and "eida.bgr.de" in url:
                return 200, ch_text
            if "fdsnws/dataselect" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                sta = qs.get("station", [""])[0]
                return 200, (raw_nkc if sta == "NKC" else raw_klin)
            return 204, b""

        win = SHMMainWindow(autoload_example=False)
        win.engine.current_params.lat = 50.265
        win.engine.current_params.lon = 12.436
        win.show()
        self.app.processEvents()
        try:
            win.action_open_mass_download_dialog()
            self.app.processEvents()
            dlg = win._find_open_dialog(BGRFetchDialog)
            self.assertIsNotNone(dlg)
            self.assertTrue(dlg.is_mass_mode())
            self.assertAlmostEqual(dlg.mass_lat_spin.value(), 50.265, places=3)
            self.assertAlmostEqual(dlg.mass_lon_spin.value(), 12.436, places=3)

            # Radius unit conversion km <-> deg
            dlg.mass_max_rad_spin.setValue(111.2)
            dlg.mass_rad_unit_combo.setCurrentText("deg")
            self.app.processEvents()
            self.assertAlmostEqual(dlg.mass_max_rad_spin.value(), 1.0, places=1)
            dlg.mass_rad_unit_combo.setCurrentText("km")
            self.app.processEvents()
            self.assertAlmostEqual(dlg.mass_max_rad_spin.value(), 111.2, delta=1.5)

            # Select only BGR and disable routing for deterministic offline test
            dlg.chk_mass_eida_routing.setChecked(False)
            for k, cb in dlg.mass_provider_checks.items():
                cb.setChecked(k == "BGR")
            dlg.set_time_window(t0, 20.0)
            dlg.chk_stationxml.setChecked(False)

            # Search Stations in Radius -> populates preview table
            with mock.patch("shm_app.plugins.bgr_fetch._default_http_open", side_effect=fake_http):
                dlg._start_mass_discovery()
                w_disc = dlg._mass_discovery_worker
                self.assertIsNotNone(w_disc)
                self.assertTrue(w_disc.wait(5000))
                self.app.processEvents()

            self.assertEqual(dlg.mass_table.rowCount(), 3)
            self.assertEqual([s.station for s in dlg.selected_mass_stations()], ["NKC", "KLIN", "SCHD"])

            # Filter table + Nearest 2 selection
            dlg._select_nearest_mass_stations(2)
            self.assertEqual([s.station for s in dlg.selected_mass_stations()], ["NKC", "KLIN"])

            # Download checked stations -> loads directly into SHMMainWindow
            with tempfile.TemporaryDirectory() as tmp:
                dlg.out_dir_edit.setText(tmp)
                with mock.patch("shm_app.plugins.bgr_fetch._default_http_open", side_effect=fake_http):
                    dlg._start_download()
                    worker = dlg._worker
                    self.assertIsNotNone(worker)
                    self.assertTrue(worker.wait(5000))
                    self.app.processEvents()

            self.assertEqual([t.station for t in win.engine.traces], ["NKC", "KLIN"])
        finally:
            for d in list(win._open_dialogs):
                d.close()
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()

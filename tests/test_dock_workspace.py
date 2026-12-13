"""Tests for QGIS-style dockable tile workspace and optional Magnifier window/selection."""

from __future__ import annotations

import unittest

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication, QDockWidget, QPushButton

from shm_app.gui.dock_layout import QgisDockTitleBar
from shm_app.gui.main_window import SHMMainWindow


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _mouse_event(etype, pos: QPoint, btn, buttons) -> QMouseEvent:
    return QMouseEvent(
        etype,
        pos.toPointF(),
        pos.toPointF(),
        btn,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )


class TestDockWorkspaceAndOptionalMagnifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _ensure_qapp()

    def setUp(self) -> None:
        self.win = SHMMainWindow(autoload_example=True, prompt_session_recovery=False)
        self.win.resize(1380, 860)
        self.win.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.app.processEvents()

    def test_all_five_docks_have_qgis_title_bars_and_features(self) -> None:
        docks = [
            self.win.magnifier_dock,
            self.win.console_dock,
            self.win.phase_dock,
            self.win.param_dock,
            self.win.fit_dock,
        ]
        for dock in docks:
            self.assertIsInstance(dock, QDockWidget)
            self.assertEqual(dock.allowedAreas(), Qt.DockWidgetArea.AllDockWidgetAreas)
            features = dock.features()
            self.assertTrue(features & QDockWidget.DockWidgetFeature.DockWidgetClosable)
            self.assertTrue(features & QDockWidget.DockWidgetFeature.DockWidgetMovable)
            self.assertTrue(features & QDockWidget.DockWidgetFeature.DockWidgetFloatable)
            bar = dock.titleBarWidget()
            self.assertIsInstance(bar, QgisDockTitleBar)

        for btn in self.win.findChildren(QPushButton):
            self.assertFalse(btn.autoDefault())
            self.assertFalse(btn.isDefault())

        self.assertLessEqual(self.win.minimumSizeHint().height(), 750)
        self.assertFalse(self.win.fit_dock.isVisible())
        self.assertTrue(self.win.magnifier_dock.isVisible())
        self.assertTrue(self.win.console_dock.isVisible())

    def test_optional_magnifier_close_reopen_and_one_click_picking(self) -> None:
        cv = self.win.main_canvas
        self.assertTrue(self.win.is_magnifier_enabled())
        self.assertTrue(cv.magnifier_enabled)
        self.assertTrue(self.win.btn_magnifier_toggle.isChecked())
        self.assertIsNotNone(cv._mag_handle_rect())

        # Close via title bar close button
        bar = self.win.magnifier_dock.titleBarWidget()
        self.assertIsInstance(bar, QgisDockTitleBar)
        bar.btn_close.click()
        self.app.processEvents()

        self.assertFalse(self.win.is_magnifier_enabled())
        self.assertFalse(cv.magnifier_enabled)
        self.assertFalse(self.win.magnifier_dock.isVisible())
        self.assertFalse(self.win.btn_magnifier_toggle.isChecked())
        self.assertIsNone(cv._mag_handle_rect())

        # With Magnifier disabled, left-drag does NOT select a magnifier box and 1-click on trace #3 places a pick directly
        cv.mag_trace_idx = 0
        self.win.engine.traces[3].picks.clear()
        vis = cv.visible_indexed_traces()
        slot_h = cv.slot_height(len(vis))
        y3 = int(round(cv.slot_top(3, slot_h) + slot_h * 0.5))
        x_pick = int(round(cv.time_to_x(35.0)))
        x_drag = int(round(cv.time_to_x(45.0)))

        # Right-drag must not change mag_t_lo/mag_t_hi
        lo_before, hi_before = cv.mag_t_lo, cv.mag_t_hi
        cv.mousePressEvent(_mouse_event(QMouseEvent.Type.MouseButtonPress, QPoint(x_pick, y3), Qt.MouseButton.RightButton, Qt.MouseButton.RightButton))
        cv.mouseMoveEvent(_mouse_event(QMouseEvent.Type.MouseMove, QPoint(x_drag, y3), Qt.MouseButton.NoButton, Qt.MouseButton.RightButton))
        cv.mouseReleaseEvent(_mouse_event(QMouseEvent.Type.MouseButtonRelease, QPoint(x_drag, y3), Qt.MouseButton.RightButton, Qt.MouseButton.NoButton))
        self.assertEqual((cv.mag_t_lo, cv.mag_t_hi), (lo_before, hi_before))

        # Single left-click on trace #3 places a pick immediately (no focus-switch click needed)
        cv.mousePressEvent(_mouse_event(QMouseEvent.Type.MouseButtonPress, QPoint(x_pick, y3), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton))
        cv.mouseReleaseEvent(_mouse_event(QMouseEvent.Type.MouseButtonRelease, QPoint(x_pick, y3), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
        self.app.processEvents()
        self.assertEqual(len(self.win.engine.traces[3].picks), 1)

        # Re-enable via button
        self.win.btn_magnifier_toggle.click()
        self.app.processEvents()
        self.assertTrue(self.win.is_magnifier_enabled())
        self.assertTrue(cv.magnifier_enabled)
        self.assertTrue(self.win.magnifier_dock.isVisible())
        self.assertIsNotNone(cv._mag_handle_rect())

    def test_tabifying_magnifier_keeps_it_enabled(self) -> None:
        self.win.tabifyDockWidget(self.win.console_dock, self.win.magnifier_dock)
        self.win.console_dock.raise_()
        self.app.processEvents()
        self.assertTrue(self.win.magnifier_dock.toggleViewAction().isChecked())
        self.assertTrue(self.win.is_magnifier_enabled())
        self.assertTrue(self.win.main_canvas.magnifier_enabled)

    def test_lock_unlock_save_restore_reset_and_popup_menu(self) -> None:
        # Lock panels
        self.win.act_lock_panels.setChecked(True)
        self.app.processEvents()
        self.assertEqual(
            self.win.magnifier_dock.features(),
            QDockWidget.DockWidgetFeature.NoDockWidgetFeatures,
        )
        bar = self.win.magnifier_dock.titleBarWidget()
        self.assertFalse(bar.btn_close.isEnabled())
        self.assertFalse(bar.btn_float.isEnabled())

        # Unlock panels
        self.win.act_lock_panels.setChecked(False)
        self.app.processEvents()
        self.assertTrue(bar.btn_close.isEnabled())
        self.assertTrue(bar.btn_float.isEnabled())

        # Save, mutate, restore, reset
        saved = self.win.save_panel_layout()
        self.win.set_magnifier_enabled(False)
        self.win.console_dock.close()
        self.app.processEvents()
        self.assertFalse(self.win.console_dock.isVisible())

        self.assertTrue(self.win.restore_panel_layout(saved))
        self.app.processEvents()
        self.assertTrue(self.win.console_dock.isVisible())

        self.win.set_magnifier_enabled(False)
        self.win.action_reset_panel_layout()
        self.app.processEvents()
        self.assertTrue(self.win.is_magnifier_enabled())
        self.assertTrue(self.win.magnifier_dock.isVisible())
        self.assertTrue(self.win.console_dock.isVisible())
        self.assertFalse(self.win.fit_dock.isVisible())

        # Popup menu
        popup = self.win.createPopupMenu()
        self.assertIsNotNone(popup)
        texts = [a.text() for a in popup.actions()]
        self.assertIn("Reset Panel Layout", texts)
        self.assertIn("Lock Panel Layout", texts)


if __name__ == "__main__":
    unittest.main()

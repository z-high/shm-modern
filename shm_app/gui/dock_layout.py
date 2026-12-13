"""QGIS-style dockable panel title bars, tile arrangement, and layout persistence."""

from __future__ import annotations

import os
from typing import List, Optional

from PyQt6.QtCore import QByteArray, QSettings, Qt
from PyQt6.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QTabWidget,
    QToolButton,
    QWidget,
)

_DOCK_FEATURES_UNLOCKED = (
    QDockWidget.DockWidgetFeature.DockWidgetClosable
    | QDockWidget.DockWidgetFeature.DockWidgetMovable
    | QDockWidget.DockWidgetFeature.DockWidgetFloatable
)


class QgisDockTitleBar(QWidget):
    """Compact QGIS-inspired dock title bar with drag grip, float toggle, and close button."""

    def __init__(self, dock: QDockWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent or dock)
        self._dock = dock
        self._locked = False
        self.setFixedHeight(26)
        self.setObjectName("qgis_dock_titlebar")
        self.setStyleSheet(
            "QWidget#qgis_dock_titlebar { background-color: #161b22; border-bottom: 1px solid #30363d; }"
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(7, 2, 4, 2)
        lay.setSpacing(4)

        self.grip_lbl = QLabel("⋮⋮")
        self.grip_lbl.setStyleSheet(
            "color: #6e7681; font-size: 11px; font-weight: bold; background: transparent; border: none;"
        )
        self.grip_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self.grip_lbl)

        self.title_lbl = QLabel(dock.windowTitle())
        self.title_lbl.setStyleSheet(
            "color: #e6edf3; font-size: 11px; font-weight: bold; background: transparent; border: none;"
        )
        self.title_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self.title_lbl, stretch=1)

        btn_style = (
            "QToolButton { background: transparent; color: #8b949e; border: 1px solid transparent; "
            "border-radius: 3px; font-size: 11px; padding: 1px 4px; }"
            "QToolButton:hover { background-color: #21262d; color: #e6edf3; border-color: #30363d; }"
            "QToolButton:pressed { background-color: #30363d; }"
        )

        self.btn_float = QToolButton(self)
        self.btn_float.setText("⧉")
        self.btn_float.setToolTip("Undock / Dock panel")
        self.btn_float.setAutoRaise(True)
        self.btn_float.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_float.setFixedSize(20, 20)
        self.btn_float.setStyleSheet(btn_style)
        self.btn_float.clicked.connect(self._toggle_floating)
        lay.addWidget(self.btn_float)

        self.btn_close = QToolButton(self)
        self.btn_close.setText("✕")
        self.btn_close.setToolTip("Close panel (View → Panels to reopen)")
        self.btn_close.setAutoRaise(True)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.setFixedSize(20, 20)
        self.btn_close.setStyleSheet(
            "QToolButton { background: transparent; color: #8b949e; border: 1px solid transparent; "
            "border-radius: 3px; font-size: 11px; padding: 1px 4px; }"
            "QToolButton:hover { background-color: #491d22; color: #ff7b72; border-color: #f85149; }"
            "QToolButton:pressed { background-color: #6e2329; }"
        )
        self.btn_close.clicked.connect(dock.close)
        lay.addWidget(self.btn_close)

        dock.windowTitleChanged.connect(self.title_lbl.setText)
        dock.topLevelChanged.connect(self._sync_float_tooltip)
        self._sync_float_tooltip(dock.isFloating())

    def _toggle_floating(self) -> None:
        self._dock.setFloating(not self._dock.isFloating())

    def _sync_float_tooltip(self, floating: bool) -> None:
        self.btn_float.setToolTip("Dock panel into main window" if floating else "Undock panel (float)")

    def set_locked(self, locked: bool) -> None:
        self._locked = bool(locked)
        self.btn_float.setVisible(not self._locked)
        self.btn_float.setEnabled(not self._locked)
        self.btn_close.setVisible(not self._locked)
        self.btn_close.setEnabled(not self._locked)
        self.grip_lbl.setStyleSheet(
            f"color: {'#30363d' if self._locked else '#6e7681'}; "
            "font-size: 11px; font-weight: bold; background: transparent; border: none;"
        )


def install_qgis_title_bar(dock: QDockWidget, object_name: str) -> QgisDockTitleBar:
    """Apply QGIS-style objectName, dock features, areas, and compact title bar."""
    dock.setObjectName(object_name)
    dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
    dock.setFeatures(_DOCK_FEATURES_UNLOCKED)
    bar = QgisDockTitleBar(dock)
    dock.setTitleBarWidget(bar)
    return bar


def make_qgis_dock(
    title: str,
    object_name: str,
    widget: QWidget,
    parent: QMainWindow,
    *,
    min_width: int = 160,
    min_height: int = 80,
) -> QDockWidget:
    """Create a QDockWidget configured with QGIS-style title bar and flexible sizing."""
    dock = QDockWidget(title, parent)
    dock.setWidget(widget)
    dock.setMinimumSize(min_width, min_height)
    install_qgis_title_bar(dock, object_name)
    return dock


def configure_qgis_dock_workspace(win: QMainWindow) -> None:
    """Configure QGIS-like nested/tabbed dock options and default tile arrangement."""
    win.setDockOptions(
        QMainWindow.DockOption.AnimatedDocks
        | QMainWindow.DockOption.AllowNestedDocks
        | QMainWindow.DockOption.AllowTabbedDocks
        | QMainWindow.DockOption.GroupedDragging
    )
    win.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas, QTabWidget.TabPosition.North)
    win.setCorner(Qt.Corner.TopLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
    win.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
    win.setCorner(Qt.Corner.TopRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
    win.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)

    # Right side: Phase Picking Box above Analysis Parameter Box
    win.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, win.phase_dock)
    win.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, win.param_dock)
    win.splitDockWidget(win.phase_dock, win.param_dock, Qt.Orientation.Vertical)
    win.resizeDocks([win.phase_dock, win.param_dock], [275, 275], Qt.Orientation.Horizontal)

    # Bottom side: Magnifier (left) + Command Console (right)
    win.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, win.magnifier_dock)
    win.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, win.console_dock)
    win.splitDockWidget(win.magnifier_dock, win.console_dock, Qt.Orientation.Horizontal)
    win.resizeDocks([win.magnifier_dock, win.console_dock], [175, 175], Qt.Orientation.Vertical)
    win.resizeDocks([win.magnifier_dock, win.console_dock], [660, 380], Qt.Orientation.Horizontal)

    # Fit Diagnostics on bottom (hidden by default)
    win.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, win.fit_dock)
    win.fit_dock.hide()

    win._managed_docks = [
        win.magnifier_dock,
        win.console_dock,
        win.phase_dock,
        win.param_dock,
        win.fit_dock,
    ]
    win._docks_locked = False
    win._default_dock_state = bytes(win.saveState())


def set_docks_locked(win: QMainWindow, locked: bool) -> None:
    """Lock or unlock all managed dock widgets against moving, floating, and closing."""
    is_locked = bool(locked)
    win._docks_locked = is_locked
    features = QDockWidget.DockWidgetFeature.NoDockWidgetFeatures if is_locked else _DOCK_FEATURES_UNLOCKED
    docks: List[QDockWidget] = list(getattr(win, "_managed_docks", []))
    for dock in docks:
        dock.setFeatures(features)
        bar = dock.titleBarWidget()
        if isinstance(bar, QgisDockTitleBar):
            bar.set_locked(is_locked)


def reset_qgis_dock_layout(win: QMainWindow) -> None:
    """Restore the default QGIS-style tile arrangement and re-enable the Magnifier."""
    if getattr(win, "_docks_locked", False):
        set_docks_locked(win, False)
        act_lock = getattr(win, "act_lock_panels", None)
        if act_lock is not None:
            act_lock.blockSignals(True)
            act_lock.setChecked(False)
            act_lock.blockSignals(False)

    docks: List[QDockWidget] = list(getattr(win, "_managed_docks", []))
    for dock in docks:
        dock.setFloating(False)

    default_state = getattr(win, "_default_dock_state", None)
    if default_state:
        win.restoreState(QByteArray(default_state))
    else:
        win.magnifier_dock.show()
        win.console_dock.show()
        win.phase_dock.show()
        win.param_dock.show()
        win.fit_dock.hide()

    if hasattr(win, "set_magnifier_enabled"):
        win.set_magnifier_enabled(True)


def _should_persist_layout() -> bool:
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return False
    if os.environ.get("SHM_NO_LAYOUT_PERSIST") == "1":
        return False
    return True


def save_dock_state_to_settings(win: QMainWindow) -> None:
    """Persist dock arrangement and magnifier toggle state via QSettings (non-offscreen)."""
    if not _should_persist_layout():
        return
    settings = QSettings("SHM-Modern", "SHMMainWindow")
    settings.setValue("dock_state", win.saveState())
    settings.setValue("magnifier_enabled", bool(win.is_magnifier_enabled()))
    settings.setValue("docks_locked", bool(getattr(win, "_docks_locked", False)))


def restore_dock_state_from_settings(win: QMainWindow) -> None:
    """Restore dock arrangement and magnifier toggle state from QSettings (non-offscreen)."""
    if not _should_persist_layout():
        return
    settings = QSettings("SHM-Modern", "SHMMainWindow")
    raw_state = settings.value("dock_state")
    if isinstance(raw_state, QByteArray) and not raw_state.isEmpty():
        win.restoreState(raw_state)
    elif isinstance(raw_state, (bytes, bytearray)) and raw_state:
        win.restoreState(QByteArray(raw_state))

    mag_val = settings.value("magnifier_enabled")
    if mag_val is not None and hasattr(win, "set_magnifier_enabled"):
        enabled = mag_val if isinstance(mag_val, bool) else str(mag_val).strip().lower() in ("1", "true", "yes")
        win.set_magnifier_enabled(enabled)

    locked_val = settings.value("docks_locked")
    if locked_val is not None:
        locked = locked_val if isinstance(locked_val, bool) else str(locked_val).strip().lower() in ("1", "true", "yes")
        if locked:
            set_docks_locked(win, True)
            act_lock = getattr(win, "act_lock_panels", None)
            if act_lock is not None:
                act_lock.blockSignals(True)
                act_lock.setChecked(True)
                act_lock.blockSignals(False)

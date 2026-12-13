"""Reusable collapsible section widget for keeping dense dialogs clean and scannable."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class CollapsibleSection(QWidget):
    """Compact dark-themed collapsible container with chevron header and optional summary text."""

    toggled = pyqtSignal(bool)

    def __init__(
        self,
        title: str,
        *,
        expanded: bool = False,
        summary: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._title = str(title)
        self._summary = str(summary)
        self._expanded = bool(expanded)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(self._expanded)
        self.toggle_btn.setAutoDefault(False)
        self.toggle_btn.setDefault(False)
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.setStyleSheet(
            "QPushButton { background-color: #161b22; color: #79c0ff; border: 1px solid #30363d; "
            "border-radius: 4px; padding: 5px 10px; text-align: left; font-weight: bold; }"
            "QPushButton:hover { background-color: #1c2432; border-color: #58a6ff; }"
            "QPushButton:checked { border-bottom-left-radius: 0px; border-bottom-right-radius: 0px; }"
        )
        self.toggle_btn.toggled.connect(self.set_expanded)
        root.addWidget(self.toggle_btn)

        self.content_area = QWidget()
        self.content_area.setObjectName("collapsible_content")
        self.content_area.setStyleSheet(
            "QWidget#collapsible_content { background-color: #10141d; border: 1px solid #30363d; "
            "border-top: none; border-bottom-left-radius: 4px; border-bottom-right-radius: 4px; }"
        )
        self.content_layout = QVBoxLayout(self.content_area)
        self.content_layout.setContentsMargins(10, 8, 10, 8)
        self.content_layout.setSpacing(6)
        self.content_area.setVisible(self._expanded)
        root.addWidget(self.content_area)

        self._sync_header_text()
        self._sync_size_policy()

    def _sync_header_text(self) -> None:
        chevron = "▾" if self._expanded else "▸"
        if not self._expanded and self._summary:
            self.toggle_btn.setText(f"{chevron}  {self._title}   —   {self._summary}")
        else:
            self.toggle_btn.setText(f"{chevron}  {self._title}")

    def _sync_size_policy(self) -> None:
        v_pol = QSizePolicy.Policy.Preferred if self._expanded else QSizePolicy.Policy.Maximum
        self.setSizePolicy(QSizePolicy.Policy.Expanding, v_pol)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        val = bool(expanded)
        if self.toggle_btn.isChecked() != val:
            self.toggle_btn.blockSignals(True)
            self.toggle_btn.setChecked(val)
            self.toggle_btn.blockSignals(False)
        changed = (val != self._expanded)
        self._expanded = val
        self.content_area.setVisible(val)
        self._sync_header_text()
        self._sync_size_policy()
        self.updateGeometry()
        if changed:
            self.toggled.emit(val)

    def set_title(self, title: str) -> None:
        self._title = str(title)
        self._sync_header_text()

    def set_summary(self, summary: str) -> None:
        self._summary = str(summary).strip()
        self._sync_header_text()

    def content_widget(self) -> QWidget:
        return self.content_area

    def add_widget(self, widget: QWidget, stretch: int = 0) -> None:
        self.content_layout.addWidget(widget, stretch)

    def add_layout(self, layout: QLayout) -> None:
        self.content_layout.addLayout(layout)

"""PyQt5 GUI for FWXVI Strategy Testing Suite.

Date: 2026-04-01
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

import ctypes
from dataclasses import replace
import re
import sys
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QComboBox,
    QCheckBox,
    QPushButton,
    QToolButton,
    QDoubleSpinBox,
    QAbstractSpinBox,
    QSlider,
    QScrollArea,
    QFrame,
    QTextEdit,
    QTabWidget,
    QSplitter,
    QMessageBox,
    QShortcut,
)
from PyQt5.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QIcon, QKeySequence, QPainter, QPixmap

import matplotlib

matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

if __package__:
    from .config import SimConfig
    from .route import load_asc_2026_route, seconds_to_time
    from .scenarios import (
        run_constant_speed_scenario,
        run_raceday_scenario,
        run_test_scenario,
    )
    from .secrets import SecretStoreError, save_solcast_api_key
else:  # pragma: no cover - supports running from simulation/
    from config import SimConfig
    from route import load_asc_2026_route, seconds_to_time
    from scenarios import (
        run_constant_speed_scenario,
        run_raceday_scenario,
        run_test_scenario,
    )
    from secrets import SecretStoreError, save_solcast_api_key

# Theme definitions
_DARK_PLOT = {
    "fig_bg": "#0f1722",
    "ax_bg": "#111c29",
    "text": "#dce6f2",
    "muted": "#8fa0b5",
    "grid": "#314052",
    "speed_line": "#54b9e8",
    "soc_line": "#6fd39a",
    "threshold": "#ff7b72",
    "iter_label": "color: #9fb0c4; font-size: 11px;",
}
_LIGHT_PLOT = {
    "fig_bg": "#ffffff",
    "ax_bg": "#fbfcfe",
    "text": "#263346",
    "muted": "#6b7b8f",
    "grid": "#dbe2ea",
    "speed_line": "#147ca8",
    "soc_line": "#2f855a",
    "threshold": "#c94a4a",
    "iter_label": "color: #68788c; font-size: 11px;",
}

_VEHICLE_SETTING_FIELDS = (
    "vehicle_mass_kg",
    "battery_capacity_wh",
    "drag_coefficient",
    "frontal_area_m2",
    "rolling_resistance_coefficient",
    "drivetrain_efficiency",
    "regenerative_efficiency",
    "auxiliary_power_w",
    "air_density_kg_m3",
    "solar_array_area_m2",
    "panel_efficiency",
)
_VEHICLE_SETTINGS_GROUP = "vehicle-parameters-v1"


def _application_settings() -> QSettings:
    """Return stable per-user storage shared by installed and portable builds."""
    return QSettings(
        QSettings.NativeFormat,
        QSettings.UserScope,
        "Midnight Sun Solar Car Team",
        "FWXVI Strategy",
    )


def _load_vehicle_settings(config: SimConfig, settings: QSettings) -> SimConfig:
    """Load one validated vehicle snapshot, ignoring incomplete/corrupt values."""
    candidate = replace(config)
    settings.beginGroup(_VEHICLE_SETTINGS_GROUP)
    try:
        for field_name in _VEHICLE_SETTING_FIELDS:
            if settings.contains(field_name):
                setattr(candidate, field_name, float(settings.value(field_name)))
    except (TypeError, ValueError):
        return config
    finally:
        settings.endGroup()
    try:
        candidate.validate()
    except ValueError:
        return config
    return candidate


def _save_vehicle_settings(config: SimConfig, settings: QSettings) -> bool:
    """Persist every configurable vehicle/array physics parameter."""
    settings.beginGroup(_VEHICLE_SETTINGS_GROUP)
    try:
        for field_name in _VEHICLE_SETTING_FIELDS:
            settings.setValue(field_name, float(getattr(config, field_name)))
    finally:
        settings.endGroup()
    settings.sync()
    return settings.status() == QSettings.NoError


def _redact_error_message(message: str, active_key: str | None = None) -> str:
    """Defense-in-depth sanitization for text crossing into the GUI log."""
    sanitized = str(message)
    if active_key:
        sanitized = sanitized.replace(active_key, "<redacted>")
    sanitized = re.sub(
        r"(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s,;]+",
        r"\1<redacted>",
        sanitized,
    )
    sanitized = re.sub(
        r"(?i)(api_key=)[^&\s]+",
        r"\1<redacted>",
        sanitized,
    )
    return sanitized


_LIGHT_QSS = """
* {
    font-family: "Segoe UI";
    font-size: 10pt;
}
QMainWindow, QWidget#appRoot, QWidget#mainBody {
    background-color: #f3f6fa;
    color: #263346;
}
QFrame#appHeader {
    background-color: #101c2b;
    border: none;
}
QFrame#solarLine {
    background-color: #f4b942;
    border: none;
}
QLabel#brandMark {
    color: #f4b942;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-size: 9pt;
    font-weight: 700;
}
QLabel#headerTitle {
    color: #ffffff;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-size: 18pt;
    font-weight: 600;
}
QLabel#headerSubtitle, QLabel#routeBadge {
    color: #adbac9;
}
QLabel#routeBadge {
    background-color: #1d2b3c;
    border: 1px solid #34465a;
    border-radius: 12px;
    padding: 5px 11px;
    font-size: 9pt;
    font-weight: 600;
}
QToolButton#themeButton {
    color: #eef4fb;
    background-color: #1d2b3c;
    border: 1px solid #34465a;
    border-radius: 8px;
}
QToolButton#themeButton:hover {
    background-color: #283a50;
    border-color: #56708c;
}
QScrollArea, QScrollArea > QWidget > QWidget, QWidget#sidebarContent {
    background-color: transparent;
    border: none;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #dbe3ec;
    border-radius: 10px;
    margin-top: 14px;
    padding: 18px 14px 14px 14px;
    color: #172234;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 5px;
    color: #172234;
}
QLabel {
    background-color: transparent;
    color: #334258;
}
QLabel#pageHint {
    color: #718096;
    font-size: 9pt;
    padding-bottom: 4px;
}
QLabel#runStatus {
    color: #68788c;
    font-size: 9pt;
}
QLineEdit, QDoubleSpinBox, QComboBox {
    min-height: 30px;
    background-color: #fbfcfe;
    border: 1px solid #cdd7e3;
    border-radius: 6px;
    padding: 2px 8px;
    color: #172234;
    selection-background-color: #bedff0;
}
QWidget#parameterControl {
    background-color: transparent;
}
QDoubleSpinBox#parameterSpin {
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}
QToolButton#stepDownButton, QToolButton#stepUpButton {
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
    margin: 0;
    padding: 0;
    color: #263346;
    background-color: #f6f8fb;
    border: 1px solid #c5d0dc;
    font-family: "Segoe UI";
    font-size: 14pt;
    font-weight: 600;
}
QToolButton#stepDownButton {
    border-left: none;
    border-radius: 0;
}
QToolButton#stepUpButton {
    border-left: none;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}
QToolButton#stepDownButton:hover, QToolButton#stepUpButton:hover {
    background-color: #e8f3f8;
    color: #147ca8;
}
QLineEdit:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: #99aabd;
}
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {
    background-color: #ffffff;
    border: 2px solid #147ca8;
    padding: 1px 7px;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    border: 1px solid #bfcbd8;
    color: #172234;
    selection-background-color: #d9edf6;
    selection-color: #172234;
}
QPushButton {
    min-height: 30px;
    background-color: #ffffff;
    border: 1px solid #c5d0dc;
    border-radius: 7px;
    padding: 4px 13px;
    color: #263346;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #f3f7fa;
    border-color: #8fa2b6;
}
QPushButton:pressed {
    background-color: #e7edf3;
}
QPushButton:disabled {
    color: #9ca8b5;
    background-color: #edf1f5;
    border-color: #dce3ea;
}
QPushButton#runPrimary {
    min-height: 38px;
    background-color: #f4b942;
    border: 1px solid #d89c24;
    color: #172234;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-weight: 700;
}
QPushButton#runPrimary:hover {
    background-color: #ffc955;
    border-color: #bf8413;
}
QPushButton#runPrimary:pressed {
    background-color: #dfa32b;
}
QPushButton#stopButton:enabled {
    color: #a73737;
    border-color: #dcaaaa;
    background-color: #fff7f7;
}
QTabWidget::pane {
    top: -1px;
    background-color: #ffffff;
    border: 1px solid #dbe3ec;
    border-radius: 7px;
}
QTabBar::tab {
    min-height: 26px;
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 5px 16px;
    color: #718096;
}
QTabBar::tab:first {
    margin-left: 5px;
}
QTabBar::tab:hover {
    color: #263346;
    background-color: #f4f7fa;
}
QTabBar::tab:selected {
    color: #147ca8;
    border-bottom-color: #147ca8;
}
QTabWidget#scenarioTabs QTabBar::tab {
    padding-left: 10px;
    padding-right: 10px;
}
QTextEdit {
    background-color: #fbfcfe;
    border: 1px solid #dbe3ec;
    border-radius: 6px;
    color: #263346;
    padding: 8px;
    selection-background-color: #bedff0;
}
QCheckBox {
    spacing: 8px;
    color: #334258;
    background-color: transparent;
}
QCheckBox::indicator {
    width: 19px;
    height: 19px;
}
QCheckBox#optionCheck {
    min-height: 26px;
    padding: 8px 10px;
    background-color: #f8fafc;
    border: 1px solid #d4dde7;
    border-radius: 7px;
    font-weight: 600;
}
QCheckBox#optionCheck:hover {
    background-color: #f1f6f9;
    border-color: #9fb0c2;
}
QCheckBox#optionCheck:checked {
    color: #0f678e;
    background-color: #e8f5fb;
    border: 2px solid #3f9ac2;
    padding: 7px 9px;
}
QFrame#socReadout {
    background-color: #101c2b;
    border: 1px solid #31445a;
    border-radius: 9px;
}
QLabel#readoutEyebrow {
    color: #aebccb;
    font-family: "Cascadia Mono", "Consolas";
    font-size: 8pt;
    font-weight: 600;
}
QLabel#readoutValue {
    color: #f4b942;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-size: 22pt;
    font-weight: 700;
}
QLabel#readoutDetail {
    color: #d9e2ec;
    font-size: 9pt;
}
QSlider::groove:horizontal {
    height: 6px;
    background-color: #dce4ec;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background-color: #f4b942;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 20px;
    margin: -7px 0;
    background-color: #ffffff;
    border: 3px solid #147ca8;
    border-radius: 10px;
}
QSlider::handle:horizontal:hover {
    border-color: #0f678e;
}
QSplitter::handle {
    background-color: transparent;
}
QSplitter::handle:horizontal {
    width: 10px;
}
QSplitter::handle:vertical {
    height: 10px;
}
QToolBar {
    background-color: #ffffff;
    border: none;
    border-bottom: 1px solid #e3e9f0;
    spacing: 3px;
    padding: 3px;
}
QScrollBar:vertical {
    background-color: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background-color: #c5d0dc;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QMenu {
    background-color: #ffffff;
    border: 1px solid #cdd7e3;
    color: #263346;
}
QMenu::item:selected {
    background-color: #d9edf6;
}
"""

_DARK_QSS = """
* {
    font-family: "Segoe UI";
    font-size: 10pt;
}
QMainWindow, QWidget#appRoot, QWidget#mainBody {
    background-color: #0b111a;
    color: #dce6f2;
}
QFrame#appHeader {
    background-color: #0d1723;
    border: none;
}
QFrame#solarLine {
    background-color: #f4b942;
    border: none;
}
QLabel#brandMark {
    color: #f4b942;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-size: 9pt;
    font-weight: 700;
}
QLabel#headerTitle {
    color: #f3f7fb;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-size: 18pt;
    font-weight: 600;
}
QLabel#headerSubtitle, QLabel#routeBadge {
    color: #9fb0c4;
}
QLabel#routeBadge {
    background-color: #172536;
    border: 1px solid #31445a;
    border-radius: 12px;
    padding: 5px 11px;
    font-size: 9pt;
    font-weight: 600;
}
QToolButton#themeButton {
    color: #eef4fb;
    background-color: #172536;
    border: 1px solid #31445a;
    border-radius: 8px;
}
QToolButton#themeButton:hover {
    background-color: #21344a;
    border-color: #526b86;
}
QScrollArea, QScrollArea > QWidget > QWidget, QWidget#sidebarContent {
    background-color: transparent;
    border: none;
}
QGroupBox {
    background-color: #111c29;
    border: 1px solid #263648;
    border-radius: 10px;
    margin-top: 14px;
    padding: 18px 14px 14px 14px;
    color: #eef4fb;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 5px;
    color: #eef4fb;
}
QLabel {
    background-color: transparent;
    color: #cfdae7;
}
QLabel#pageHint {
    color: #8fa0b5;
    font-size: 9pt;
    padding-bottom: 4px;
}
QLabel#runStatus {
    color: #8fa0b5;
    font-size: 9pt;
}
QLineEdit, QDoubleSpinBox, QComboBox {
    min-height: 30px;
    background-color: #0d1723;
    border: 1px solid #34465a;
    border-radius: 6px;
    padding: 2px 8px;
    color: #edf3fa;
    selection-background-color: #285a73;
}
QWidget#parameterControl {
    background-color: transparent;
}
QDoubleSpinBox#parameterSpin {
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}
QToolButton#stepDownButton, QToolButton#stepUpButton {
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
    margin: 0;
    padding: 0;
    color: #dce6f2;
    background-color: #172536;
    border: 1px solid #41556c;
    font-family: "Segoe UI";
    font-size: 14pt;
    font-weight: 600;
}
QToolButton#stepDownButton {
    border-left: none;
    border-radius: 0;
}
QToolButton#stepUpButton {
    border-left: none;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}
QToolButton#stepDownButton:hover, QToolButton#stepUpButton:hover {
    background-color: #213b51;
    color: #69c5ec;
}
QLineEdit:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: #597088;
}
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {
    background-color: #101c29;
    border: 2px solid #54b9e8;
    padding: 1px 7px;
}
QComboBox QAbstractItemView {
    background-color: #111c29;
    border: 1px solid #41556c;
    color: #edf3fa;
    selection-background-color: #285a73;
    selection-color: #ffffff;
}
QPushButton {
    min-height: 30px;
    background-color: #172536;
    border: 1px solid #34465a;
    border-radius: 7px;
    padding: 4px 13px;
    color: #dce6f2;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #21344a;
    border-color: #597088;
}
QPushButton:pressed {
    background-color: #0d1723;
}
QPushButton:disabled {
    color: #647589;
    background-color: #121c28;
    border-color: #263648;
}
QPushButton#runPrimary {
    min-height: 38px;
    background-color: #f4b942;
    border: 1px solid #ffd068;
    color: #172234;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-weight: 700;
}
QPushButton#runPrimary:hover {
    background-color: #ffc955;
    border-color: #ffe097;
}
QPushButton#runPrimary:pressed {
    background-color: #d99f2d;
}
QPushButton#stopButton:enabled {
    color: #ff9a92;
    border-color: #774440;
    background-color: #2b1c20;
}
QTabWidget::pane {
    top: -1px;
    background-color: #111c29;
    border: 1px solid #263648;
    border-radius: 7px;
}
QTabBar::tab {
    min-height: 26px;
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 5px 16px;
    color: #8fa0b5;
}
QTabBar::tab:first {
    margin-left: 5px;
}
QTabBar::tab:hover {
    color: #e5edf6;
    background-color: #172536;
}
QTabBar::tab:selected {
    color: #54b9e8;
    border-bottom-color: #54b9e8;
}
QTabWidget#scenarioTabs QTabBar::tab {
    padding-left: 10px;
    padding-right: 10px;
}
QTextEdit {
    background-color: #0d1723;
    border: 1px solid #263648;
    border-radius: 6px;
    color: #dce6f2;
    padding: 8px;
    selection-background-color: #285a73;
}
QCheckBox {
    spacing: 8px;
    color: #cfdae7;
    background-color: transparent;
}
QCheckBox::indicator {
    width: 19px;
    height: 19px;
}
QCheckBox#optionCheck {
    min-height: 26px;
    padding: 8px 10px;
    background-color: #0d1723;
    border: 1px solid #31445a;
    border-radius: 7px;
    font-weight: 600;
}
QCheckBox#optionCheck:hover {
    background-color: #172536;
    border-color: #526b86;
}
QCheckBox#optionCheck:checked {
    color: #8ed8f5;
    background-color: #142d3c;
    border: 2px solid #54b9e8;
    padding: 7px 9px;
}
QFrame#socReadout {
    background-color: #09111b;
    border: 1px solid #34465a;
    border-radius: 9px;
}
QLabel#readoutEyebrow {
    color: #91a4b8;
    font-family: "Cascadia Mono", "Consolas";
    font-size: 8pt;
    font-weight: 600;
}
QLabel#readoutValue {
    color: #f4b942;
    font-family: "Bahnschrift SemiBold", "Segoe UI";
    font-size: 22pt;
    font-weight: 700;
}
QLabel#readoutDetail {
    color: #c7d3df;
    font-size: 9pt;
}
QSlider::groove:horizontal {
    height: 6px;
    background-color: #2a3a4d;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background-color: #f4b942;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 20px;
    margin: -7px 0;
    background-color: #111c29;
    border: 3px solid #54b9e8;
    border-radius: 10px;
}
QSlider::handle:horizontal:hover {
    border-color: #8ed8f5;
}
QSplitter::handle {
    background-color: transparent;
}
QSplitter::handle:horizontal {
    width: 10px;
}
QSplitter::handle:vertical {
    height: 10px;
}
QToolBar {
    background-color: #111c29;
    border: none;
    border-bottom: 1px solid #263648;
    spacing: 3px;
    padding: 3px;
}
QScrollBar:vertical {
    background-color: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background-color: #34465a;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QMenu {
    background-color: #111c29;
    border: 1px solid #34465a;
    color: #dce6f2;
}
QMenu::item:selected {
    background-color: #285a73;
}
"""


class _NoWheelDoubleSpinBox(QDoubleSpinBox):
    """Avoid accidental parameter changes while scrolling the settings pane."""

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class RunStopped(Exception):
    """Raised in the worker thread to end a run the user stopped."""


class SimulationWorker(QThread):
    """Runs a simulation scenario in a background thread."""

    log_signal = pyqtSignal(str)
    iter_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(object)
    error_signal = pyqtSignal(str)
    stopped_signal = pyqtSignal()

    def __init__(
        self,
        scenario,
        config,
        method,
        test_path=None,
        constant_drive=None,
    ):
        super().__init__()
        self.scenario = scenario
        self.config = config
        self.method = method
        self.test_path = test_path
        self.constant_drive = constant_drive

    def _raise_if_stopped(self):
        if self.isInterruptionRequested():
            raise RunStopped

    def _log(self, message):
        self._raise_if_stopped()
        self.log_signal.emit(message)

    def _iter_log(self, message):
        self._raise_if_stopped()
        self.iter_signal.emit(message)

    def run(self):
        try:
            if self.scenario == "test":
                res = run_test_scenario(
                    self.test_path,
                    self.config,
                    method=self.method,
                    log_fn=self._log,
                    iter_log_fn=self._iter_log,
                )
            elif self.scenario == "raceday":
                res = run_raceday_scenario(
                    self.config,
                    method=self.method,
                    log_fn=self._log,
                    iter_log_fn=self._iter_log,
                )
            else:
                res = run_constant_speed_scenario(
                    self.config,
                    log_fn=self._log,
                    **self.constant_drive,
                )
            self._raise_if_stopped()
            self.finished_signal.emit(res)
        except RunStopped:
            self.stopped_signal.emit()
        except Exception as e:
            self.error_signal.emit(
                _redact_error_message(str(e), self.config.solcast_api_key)
            )


# Main window
class MainWindow(QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.setWindowTitle("MSXVI Race Strategy")
        self.setMinimumSize(1120, 760)

        self._settings = settings if settings is not None else _application_settings()
        self.config = _load_vehicle_settings(SimConfig(), self._settings)
        self.worker = None
        self.last_result = None
        self.route = None
        self._dark_mode = False
        self._load_route_metadata()

        self._build_ui()
        self._connect_vehicle_parameter_persistence()
        self._apply_theme(dark=False)

    # UI construction
    def _build_ui(self):
        self.menuBar().hide()

        central = QWidget()
        central.setObjectName("appRoot")
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_header())

        main_body = QWidget()
        main_body.setObjectName("mainBody")
        body_layout = QHBoxLayout(main_body)
        body_layout.setContentsMargins(18, 16, 18, 18)
        body_layout.setSpacing(0)

        sidebar = QWidget()
        sidebar.setObjectName("sidebarPanel")
        sidebar.setMinimumWidth(520)
        sidebar.setMaximumWidth(680)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(10)

        sidebar_content = QWidget()
        sidebar_content.setObjectName("sidebarContent")
        content_layout = QVBoxLayout(sidebar_content)
        content_layout.setContentsMargins(0, 0, 6, 10)
        content_layout.setSpacing(10)
        content_layout.addWidget(self._build_config_group())
        content_layout.addStretch()

        self.settings_scroll = QScrollArea()
        self.settings_scroll.setObjectName("settingsScroll")
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.settings_scroll.setFrameShape(QFrame.NoFrame)
        self.settings_scroll.setWidget(sidebar_content)
        sidebar_layout.addWidget(self.settings_scroll, 1)
        sidebar_layout.addWidget(self._build_run_group())

        right = QSplitter(Qt.Vertical)
        right.setObjectName("outputSplitter")
        right.addWidget(self._build_plot_area())
        right.addWidget(self._build_log_area())
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        right.setSizes([570, 210])

        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.addWidget(sidebar)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([560, 840])
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)

        body_layout.addWidget(splitter)
        root_layout.addWidget(main_body, 1)

    def _build_header(self) -> QWidget:
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("appHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(24, 13, 24, 13)
        header_layout.setSpacing(16)

        title_stack = QVBoxLayout()
        title_stack.setSpacing(1)
        brand = QLabel("MIDNIGHT SUN · MSXVI")
        brand.setObjectName("brandMark")
        title = QLabel("Race strategy console")
        title.setObjectName("headerTitle")
        subtitle = QLabel(
            "Configure the model, choose a route, and calculate a race plan."
        )
        subtitle.setObjectName("headerSubtitle")
        title_stack.addWidget(brand)
        title_stack.addWidget(title)
        title_stack.addWidget(subtitle)
        header_layout.addLayout(title_stack)
        header_layout.addStretch()

        route_text = (
            "●  ASC 2026 route ready"
            if self.route is not None
            else "●  Route unavailable"
        )
        self.route_badge = QLabel(route_text)
        self.route_badge.setObjectName("routeBadge")
        if self.route is None:
            self.route_badge.setToolTip(
                getattr(self, "_route_load_error", "Route data could not be loaded")
            )
        header_layout.addWidget(self.route_badge, 0, Qt.AlignVCenter)

        self.theme_btn = QToolButton()
        self.theme_btn.setObjectName("themeButton")
        self.theme_btn.setText("Dark")
        self.theme_btn.setToolTip("Switch to dark mode")
        self.theme_btn.setFixedSize(58, 38)
        self.theme_btn.clicked.connect(self._toggle_theme)
        header_layout.addWidget(self.theme_btn, 0, Qt.AlignVCenter)

        solar_line = QFrame()
        solar_line.setObjectName("solarLine")
        solar_line.setFixedHeight(3)

        container_layout.addWidget(header)
        container_layout.addWidget(solar_line)
        return container

    # Config panel
    def _build_config_group(self) -> QGroupBox:
        grp = QGroupBox("Strategy setup")
        layout = QVBoxLayout(grp)
        layout.setContentsMargins(12, 12, 12, 12)
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setObjectName("settingsTabs")
        self.settings_tabs.addTab(self._build_run_settings_page(), "Run")
        self.settings_tabs.addTab(self._build_car_settings_page(), "Vehicle")
        self.settings_tabs.addTab(self._build_solar_settings_page(), "Solar")
        self.settings_tabs.addTab(self._build_scenario_page(), "Scenario")
        layout.addWidget(self.settings_tabs)
        return grp

    @staticmethod
    def _configure_form(form: QFormLayout):
        form.setContentsMargins(14, 12, 14, 14)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignTop)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)

    @staticmethod
    def _page_hint(text: str) -> QLabel:
        hint = QLabel(text)
        hint.setObjectName("pageHint")
        hint.setWordWrap(True)
        return hint

    @staticmethod
    def _parameter_spin(
        value: float,
        *,
        minimum: float,
        maximum: float,
        decimals: int,
        step: float,
        suffix: str = "",
        tooltip: str = "",
    ) -> _NoWheelDoubleSpinBox:
        spin = _NoWheelDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        spin.setObjectName("parameterSpin")
        if suffix:
            spin.setSuffix(suffix)
        if tooltip:
            spin.setToolTip(tooltip)
        return spin

    @staticmethod
    def _parameter_control(spin: _NoWheelDoubleSpinBox) -> QWidget:
        """Pair a numeric field with explicit, generous decrement/increment buttons."""
        control = QWidget()
        control.setObjectName("parameterControl")
        layout = QHBoxLayout(control)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        decrement = QToolButton()
        decrement.setObjectName("stepDownButton")
        decrement.setText("−")
        decrement.setToolTip(f"Decrease by {spin.singleStep():g}")
        decrement.setAccessibleName("Decrease value")
        decrement.clicked.connect(spin.stepDown)

        increment = QToolButton()
        increment.setObjectName("stepUpButton")
        increment.setText("+")
        increment.setToolTip(f"Increase by {spin.singleStep():g}")
        increment.setAccessibleName("Increase value")
        increment.clicked.connect(spin.stepUp)

        layout.addWidget(spin, 1)
        layout.addWidget(decrement)
        layout.addWidget(increment)
        return control

    def _build_run_settings_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("runSettingsPage")
        form = QFormLayout(page)
        self._configure_form(form)
        form.addRow(
            self._page_hint(
                "Set the operating window and the limits the optimizer must respect."
            )
        )

        self.dt_edit = QLineEdit(str(self.config.dt))
        self.integration_dt_edit = QLineEdit(str(self.config.integration_dt))
        self.dt_edit.setToolTip("Seconds represented by each strategy decision")
        self.integration_dt_edit.setToolTip(
            "Physics integration step in seconds; smaller values increase precision"
        )
        form.addRow("Planning interval (s)", self.dt_edit)
        form.addRow("Physics step (s)", self.integration_dt_edit)

        time_row = QHBoxLayout()
        self.start_time_combo = QComboBox()
        self.end_time_combo = QComboBox()
        self._populate_time_combo(self.start_time_combo, self.config.driving_start_time)
        self._populate_time_combo(self.end_time_combo, self.config.driving_end_time)
        time_row.addWidget(QLabel("Start"))
        time_row.addWidget(self.start_time_combo)
        time_row.addSpacing(8)
        time_row.addWidget(QLabel("End"))
        time_row.addWidget(self.end_time_combo)
        form.addRow("Driving hours", time_row)

        # Vmin / Vmax on one row
        v_row = QHBoxLayout()
        self.vmin_edit = QLineEdit(f"{self.config.vmin * 3.6:g}")
        self.vmax_edit = QLineEdit(f"{self.config.vmax * 3.6:g}")
        self.vmin_edit.setToolTip("Minimum optimizer speed in kilometres per hour")
        self.vmax_edit.setToolTip("Maximum optimizer speed in kilometres per hour")
        v_row.addWidget(QLabel("Min"))
        v_row.addWidget(self.vmin_edit)
        v_row.addSpacing(8)
        v_row.addWidget(QLabel("Max"))
        v_row.addWidget(self.vmax_edit)
        form.addRow("Speed limits (km/h)", v_row)

        # Starting / reserve SOC on one row
        soc_row = QHBoxLayout()
        self.initial_soc_edit = QLineEdit(str(self.config.initial_soc))
        self.min_soc_edit = QLineEdit(str(self.config.min_soc))
        soc_row.addWidget(QLabel("Start"))
        soc_row.addWidget(self.initial_soc_edit)
        soc_row.addSpacing(8)
        soc_row.addWidget(QLabel("Reserve"))
        soc_row.addWidget(self.min_soc_edit)
        form.addRow("Battery SOC (0–1)", soc_row)

        opt_row = QHBoxLayout()
        self.max_iter_edit = QLineEdit(str(self.config.max_iter))
        opt_row.addWidget(self.max_iter_edit)
        form.addRow("Iteration limit", opt_row)

        self.loop_check = QCheckBox("Include optional loops")
        self.loop_check.setObjectName("optionCheck")
        self.loop_check.setChecked(self.config.enable_optional_loops)
        self.loop_check.setToolTip(
            "Allow the strategy to add optional race loops when energy permits"
        )
        form.addRow(self.loop_check)

        self.stationary_charging_check = QCheckBox("Charge during eligible stops")
        self.stationary_charging_check.setObjectName("optionCheck")
        self.stationary_charging_check.setChecked(
            self.config.enable_stationary_charging
        )
        self.stationary_charging_check.setToolTip(
            "Apply solar charging during mandatory holds and official control waits"
        )
        form.addRow(self.stationary_charging_check)

        return page

    def _build_car_settings_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("carSettingsPage")
        form = QFormLayout(page)
        self._configure_form(form)
        form.addRow(
            self._page_hint(
                "Tune the race-ready vehicle model. Values include their working units."
            )
        )

        self.vehicle_mass_spin = self._parameter_spin(
            self.config.vehicle_mass_kg,
            minimum=1.0,
            maximum=5000.0,
            decimals=1,
            step=1.0,
            suffix=" kg",
            tooltip="Total race-ready vehicle mass, including driver",
        )
        form.addRow("Race-ready mass", self._parameter_control(self.vehicle_mass_spin))

        self.battery_capacity_spin = self._parameter_spin(
            self.config.battery_capacity_wh / 1000.0,
            minimum=0.001,
            maximum=100.0,
            decimals=4,
            step=0.1,
            suffix=" kWh",
            tooltip="Usable aggregate pack energy; converted internally to joules",
        )
        form.addRow(
            "Usable battery", self._parameter_control(self.battery_capacity_spin)
        )

        self.drag_coefficient_spin = self._parameter_spin(
            self.config.drag_coefficient,
            minimum=0.0,
            maximum=2.0,
            decimals=4,
            step=0.01,
            tooltip="Dimensionless aerodynamic drag coefficient (Cd)",
        )
        form.addRow(
            "Drag coefficient", self._parameter_control(self.drag_coefficient_spin)
        )

        self.frontal_area_spin = self._parameter_spin(
            self.config.frontal_area_m2,
            minimum=0.0,
            maximum=20.0,
            decimals=3,
            step=0.01,
            suffix=" m²",
            tooltip="Vehicle frontal area used by aerodynamic drag",
        )
        form.addRow("Frontal area", self._parameter_control(self.frontal_area_spin))

        self.rolling_resistance_spin = self._parameter_spin(
            self.config.rolling_resistance_coefficient,
            minimum=0.0,
            maximum=0.1,
            decimals=5,
            step=0.0001,
            tooltip="Dimensionless tire rolling-resistance coefficient (Crr)",
        )
        form.addRow(
            "Rolling resistance",
            self._parameter_control(self.rolling_resistance_spin),
        )

        self.drivetrain_efficiency_spin = self._parameter_spin(
            self.config.drivetrain_efficiency * 100.0,
            minimum=0.01,
            maximum=100.0,
            decimals=2,
            step=0.5,
            suffix=" %",
            tooltip="Battery-to-wheel efficiency while driving",
        )
        form.addRow(
            "Drive efficiency",
            self._parameter_control(self.drivetrain_efficiency_spin),
        )

        self.regenerative_efficiency_spin = self._parameter_spin(
            self.config.regenerative_efficiency * 100.0,
            minimum=0.0,
            maximum=100.0,
            decimals=2,
            step=0.5,
            suffix=" %",
            tooltip="Wheel-to-battery recovery efficiency on descents",
        )
        form.addRow(
            "Regen efficiency",
            self._parameter_control(self.regenerative_efficiency_spin),
        )

        self.auxiliary_power_spin = self._parameter_spin(
            self.config.auxiliary_power_w,
            minimum=0.0,
            maximum=10_000.0,
            decimals=1,
            step=10.0,
            suffix=" W",
            tooltip="Constant electrical load from telemetry, controls, and accessories",
        )
        form.addRow(
            "Auxiliary load", self._parameter_control(self.auxiliary_power_spin)
        )

        self.air_density_spin = self._parameter_spin(
            self.config.air_density_kg_m3,
            minimum=0.0,
            maximum=5.0,
            decimals=3,
            step=0.01,
            suffix=" kg/m³",
            tooltip="Air density used by aerodynamic drag; an advanced environment input",
        )
        form.addRow("Air density", self._parameter_control(self.air_density_spin))

        return page

    def _build_solar_settings_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("solarSettingsPage")
        form = QFormLayout(page)
        self._configure_form(form)
        form.addRow(
            self._page_hint(
                "Configure solar generation and, when needed, a frozen live forecast."
            )
        )

        self.solar_array_area_spin = self._parameter_spin(
            self.config.solar_array_area_m2,
            minimum=0.0,
            maximum=20.0,
            decimals=3,
            step=0.1,
            suffix=" m²",
            tooltip="Active solar-cell area receiving the configured irradiance",
        )
        form.addRow(
            "Active array area", self._parameter_control(self.solar_array_area_spin)
        )

        self.panel_efficiency_spin = self._parameter_spin(
            self.config.panel_efficiency * 100.0,
            minimum=0.0,
            maximum=100.0,
            decimals=2,
            step=0.1,
            suffix=" %",
            tooltip="Array conversion efficiency from GHI to electrical power",
        )
        form.addRow(
            "Panel efficiency", self._parameter_control(self.panel_efficiency_spin)
        )

        self.solcast_check = QCheckBox("Use live Solcast forecast")
        self.solcast_check.setObjectName("optionCheck")
        self.solcast_check.setChecked(self.config.use_solcast)
        self.solcast_check.setToolTip(
            "Fetch one frozen live forecast snapshot before optimization"
        )
        form.addRow(self.solcast_check)

        self.race_date_edit = QLineEdit(self.config.race_start_date)
        self.race_date_edit.setPlaceholderText("YYYY-MM-DD")
        self.race_timezone_edit = QLineEdit(self.config.race_timezone)
        self.race_timezone_edit.setPlaceholderText("America/Chicago")
        form.addRow("Race date", self.race_date_edit)
        form.addRow("Timezone", self.race_timezone_edit)

        self.solcast_period_combo = QComboBox()
        for minutes in (5, 10, 15, 20, 30, 60):
            self.solcast_period_combo.addItem(f"{minutes} min", minutes)
        period_idx = self.solcast_period_combo.findData(
            self.config.solcast_period_minutes
        )
        self.solcast_period_combo.setCurrentIndex(max(0, period_idx))
        self.solcast_spacing_edit = QLineEdit(
            f"{self.config.solcast_route_spacing_m / 1000.0:g}"
        )
        self.solcast_spacing_edit.setToolTip(
            "Approximate route distance between forecast sites in kilometres"
        )
        self.solcast_request_limit_edit = QLineEdit(
            str(self.config.solcast_max_requests)
        )
        self.solcast_request_limit_edit.setToolTip(
            "Hard cap on live plus forecast requests for one run"
        )
        spacing_row = QHBoxLayout()
        spacing_row.addWidget(self.solcast_spacing_edit)
        spacing_row.addWidget(QLabel("km between sites"))
        form.addRow("Forecast interval", self.solcast_period_combo)
        form.addRow("Route spacing", spacing_row)
        form.addRow("Request limit", self.solcast_request_limit_edit)

        self.solcast_key_edit = QLineEdit()
        self.solcast_key_edit.setEchoMode(QLineEdit.Password)
        self.solcast_key_edit.setClearButtonEnabled(True)
        self.solcast_key_edit.setPlaceholderText(
            "Configured — enter to replace"
            if self.config.solcast_api_key
            else "Enter API key"
        )
        self.save_key_btn = QPushButton("Save securely")
        self.save_key_btn.setToolTip(
            "Save in Windows Credential Manager or the desktop credential store"
        )
        self.save_key_btn.clicked.connect(self._save_api_key)
        form.addRow("Solcast API key", self.solcast_key_edit)
        form.addRow("", self.save_key_btn)

        return page

    # Scenario panel
    def _build_scenario_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("scenarioSettingsPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)
        layout.addWidget(
            self._page_hint(
                "Choose the source data and optimizer used for this strategy run."
            )
        )

        self.scenario_tabs = QTabWidget()
        self.scenario_tabs.setObjectName("scenarioTabs")

        test_tab = QWidget()
        test_layout = QVBoxLayout(test_tab)
        test_layout.setContentsMargins(14, 12, 14, 14)
        test_layout.setSpacing(8)
        test_layout.addWidget(
            self._page_hint("Run a repeatable model check from a local scenario file.")
        )
        self.test_file_combo = QComboBox()
        self._populate_test_files()
        test_layout.addWidget(QLabel("Scenario file"))
        test_layout.addWidget(self.test_file_combo)
        test_layout.addStretch()
        self.scenario_tabs.addTab(test_tab, "Test file")

        race_tab = QWidget()
        race_layout = QVBoxLayout(race_tab)
        race_layout.setContentsMargins(14, 12, 14, 14)
        race_layout.setSpacing(8)
        race_layout.addWidget(
            self._page_hint(
                "Optimize a section of the official ASC route by control stop or GPS."
            )
        )
        self.route_mode_combo = QComboBox()
        self.route_mode_combo.addItem("Control stop to control stop", "stops")
        self.route_mode_combo.addItem("GPS point to GPS point", "coordinates")
        self.route_mode_combo.currentIndexChanged.connect(
            self._on_route_selection_changed
        )
        route_mode_index = self.route_mode_combo.findData(
            self.config.route_selection_mode
        )
        if route_mode_index >= 0:
            self.route_mode_combo.setCurrentIndex(route_mode_index)

        self.no_endpoint_check = QCheckBox(
            "No endpoint — estimate maximum route progress"
        )
        self.no_endpoint_check.setObjectName("optionCheck")
        self.no_endpoint_check.setChecked(self.config.open_ended_route)
        self.no_endpoint_check.setToolTip(
            "Plan forward from the selected start without choosing a destination. "
            "The next ASC Stage Point or finish is the legal boundary, and the "
            "strategy may stop earlier because of time or battery reserve."
        )
        self.no_endpoint_check.stateChanged.connect(self._on_route_selection_changed)
        self.open_ended_hint = self._page_hint(
            "Range mode · Continue toward the next Stage Point and report the "
            "furthest legal stopping location. Mandatory checkpoint holds count "
            "against the driving window."
        )

        self.start_stop_combo = QComboBox()
        self.end_stop_combo = QComboBox()
        self._populate_route_stops()
        self.start_stop_combo.currentIndexChanged.connect(
            self._on_route_selection_changed
        )
        self.end_stop_combo.currentIndexChanged.connect(
            self._on_route_selection_changed
        )

        self.stop_fields_widget = QWidget()
        stop_fields = QFormLayout(self.stop_fields_widget)
        stop_fields.setContentsMargins(0, 0, 0, 0)
        stop_fields.addRow("Start control:", self.start_stop_combo)
        stop_fields.addRow("End control:", self.end_stop_combo)
        self.end_stop_label = stop_fields.labelForField(self.end_stop_combo)

        self.start_latitude_edit = QLineEdit(str(self.config.selected_start_latitude))
        self.start_longitude_edit = QLineEdit(str(self.config.selected_start_longitude))
        self.end_latitude_edit = QLineEdit(str(self.config.selected_end_latitude))
        self.end_longitude_edit = QLineEdit(str(self.config.selected_end_longitude))
        for edit in (
            self.start_latitude_edit,
            self.start_longitude_edit,
            self.end_latitude_edit,
            self.end_longitude_edit,
        ):
            edit.editingFinished.connect(self._on_route_selection_changed)

        self.coordinate_fields_widget = QWidget()
        coordinate_fields = QFormLayout(self.coordinate_fields_widget)
        coordinate_fields.setContentsMargins(0, 0, 0, 0)
        coordinate_fields.addRow("Start latitude:", self.start_latitude_edit)
        coordinate_fields.addRow("Start longitude:", self.start_longitude_edit)
        coordinate_fields.addRow("End latitude:", self.end_latitude_edit)
        coordinate_fields.addRow("End longitude:", self.end_longitude_edit)
        self.end_latitude_label = coordinate_fields.labelForField(
            self.end_latitude_edit
        )
        self.end_longitude_label = coordinate_fields.labelForField(
            self.end_longitude_edit
        )
        self.coordinate_fields_widget.setToolTip(
            "Coordinates are snapped to the nearest point on the official ASC "
            "base route. The end point must be farther along the route."
        )

        race_layout.addWidget(QLabel("Select route by"))
        race_layout.addWidget(self.route_mode_combo)
        race_layout.addWidget(self.no_endpoint_check)
        race_layout.addWidget(self.open_ended_hint)
        race_layout.addWidget(self.stop_fields_widget)
        race_layout.addWidget(self.coordinate_fields_widget)
        race_layout.addStretch()
        self.scenario_tabs.addTab(race_tab, "ASC route")

        self.constant_drive_tab_index = self.scenario_tabs.addTab(
            self._build_constant_drive_tab(), "Speed check"
        )
        layout.addWidget(self.scenario_tabs)

        self.method_row_widget = QWidget()
        method_row = QHBoxLayout(self.method_row_widget)
        method_row.setContentsMargins(0, 0, 0, 0)
        method_row.setSpacing(10)
        method_row.addWidget(QLabel("Optimizer"))
        self.method_combo = QComboBox()
        for label, method in (
            ("Feasible Completion", "feasible_completion"),
            ("SLSQP", "SLSQP"),
            ("COBYLA", "COBYLA"),
            ("Differential Evolution", "differential_evolution"),
            ("Exhaustive Grid (Benchmark)", "exhaustive"),
        ):
            self.method_combo.addItem(label, method)
        self._optimizer_tooltip = (
            "Feasible Completion uses the deterministic route baseline. "
            "Test scenarios treat it as SLSQP. Exhaustive Grid is limited "
            "to small benchmark problems."
        )
        self.method_combo.setToolTip(self._optimizer_tooltip)
        self.scenario_tabs.currentChanged.connect(self._on_scenario_changed)
        self._update_method_availability()
        self._update_route_field_visibility()
        method_row.addWidget(self.method_combo)
        layout.addWidget(self.method_row_widget)

        return page

    def _build_constant_drive_tab(self) -> QWidget:
        """Build the instrument-like constant-speed model validation workflow."""
        tab = QWidget()
        tab.setObjectName("constantDriveTab")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(7)
        layout.addWidget(
            self._page_hint(
                "Hold one speed over a flat distance or an ASC GPS section and "
                "measure the resulting SOC change with a controlled constant "
                "irradiance or a Solcast route forecast."
            )
        )

        layout.addWidget(QLabel("Drive type"))
        self.constant_drive_mode_combo = QComboBox()
        self.constant_drive_mode_combo.addItem("Flat track · enter distance", "flat")
        self.constant_drive_mode_combo.addItem("ASC track · enter GPS points", "gps")
        layout.addWidget(self.constant_drive_mode_combo)

        layout.addWidget(QLabel("Irradiance source"))
        self.constant_irradiance_source_combo = QComboBox()
        self.constant_irradiance_source_combo.addItem(
            "Constant irradiance · enter GHI", "constant"
        )
        self.constant_irradiance_source_combo.addItem(
            "Solcast forecast · GPS track", "solcast"
        )
        solcast_item = self.constant_irradiance_source_combo.model().item(
            self.constant_irradiance_source_combo.findData("solcast")
        )
        if solcast_item is not None:
            solcast_item.setToolTip(
                "Available for GPS track sections with a configured Solcast API key"
            )
        layout.addWidget(self.constant_irradiance_source_combo)

        self.constant_irradiance_fields_widget = QWidget()
        irradiance_form = QFormLayout(self.constant_irradiance_fields_widget)
        irradiance_form.setContentsMargins(0, 2, 0, 0)
        irradiance_form.setHorizontalSpacing(12)
        self.constant_irradiance_spin = self._parameter_spin(
            800.0,
            minimum=0.0,
            maximum=1_500.0,
            decimals=0,
            step=50.0,
            suffix=" W/m²",
            tooltip="Global horizontal irradiance applied for the complete drive",
        )
        irradiance_form.addRow(
            "Constant GHI",
            self._parameter_control(self.constant_irradiance_spin),
        )
        layout.addWidget(self.constant_irradiance_fields_widget)

        self.constant_solcast_hint = self._page_hint(
            "Uses the API key, race date, start time, timezone, and sampling "
            "settings from the Solar tab."
        )
        layout.addWidget(self.constant_solcast_hint)

        speed_header = QHBoxLayout()
        speed_header.addWidget(QLabel("Constant speed"))
        speed_header.addStretch()
        self.constant_speed_value_label = QLabel()
        self.constant_speed_value_label.setObjectName("brandMark")
        speed_header.addWidget(self.constant_speed_value_label)
        layout.addLayout(speed_header)

        self.constant_speed_slider = QSlider(Qt.Horizontal)
        self.constant_speed_slider.setRange(20, 130)
        default_speed_kmh = int(
            round((self.config.vmin + self.config.vmax) * 0.5 * 3.6)
        )
        self.constant_speed_slider.setValue(default_speed_kmh)
        self.constant_speed_slider.setTickInterval(10)
        self.constant_speed_slider.setTickPosition(QSlider.TicksBelow)
        self.constant_speed_slider.setToolTip(
            "Constant road speed for the complete model-check drive"
        )
        self.constant_speed_slider.setAccessibleName("Constant speed in km/h")
        layout.addWidget(self.constant_speed_slider)

        slider_bounds = QHBoxLayout()
        low_speed = QLabel("20 km/h")
        high_speed = QLabel("130 km/h")
        low_speed.setObjectName("pageHint")
        high_speed.setObjectName("pageHint")
        slider_bounds.addWidget(low_speed)
        slider_bounds.addStretch()
        slider_bounds.addWidget(high_speed)
        layout.addLayout(slider_bounds)

        self.constant_flat_fields_widget = QWidget()
        flat_form = QFormLayout(self.constant_flat_fields_widget)
        flat_form.setContentsMargins(0, 2, 0, 0)
        flat_form.setHorizontalSpacing(12)
        self.constant_distance_spin = self._parameter_spin(
            10.0,
            minimum=0.1,
            maximum=2_000.0,
            decimals=1,
            step=1.0,
            suffix=" km",
            tooltip="Length of the zero-grade model-check track",
        )
        flat_form.addRow(
            "Track distance", self._parameter_control(self.constant_distance_spin)
        )
        layout.addWidget(self.constant_flat_fields_widget)

        self.constant_gps_fields_widget = QWidget()
        gps_form = QFormLayout(self.constant_gps_fields_widget)
        gps_form.setContentsMargins(0, 2, 0, 0)
        gps_form.setHorizontalSpacing(12)
        self.constant_start_latitude_edit = QLineEdit(
            str(self.config.selected_start_latitude)
        )
        self.constant_start_longitude_edit = QLineEdit(
            str(self.config.selected_start_longitude)
        )
        self.constant_end_latitude_edit = QLineEdit(
            str(self.config.selected_end_latitude)
        )
        self.constant_end_longitude_edit = QLineEdit(
            str(self.config.selected_end_longitude)
        )
        gps_form.addRow("Start latitude", self.constant_start_latitude_edit)
        gps_form.addRow("Start longitude", self.constant_start_longitude_edit)
        gps_form.addRow("End latitude", self.constant_end_latitude_edit)
        gps_form.addRow("End longitude", self.constant_end_longitude_edit)
        self.constant_gps_fields_widget.setToolTip(
            "Points snap to the nearest official ASC base-route track. "
            "The end point must be farther along the route."
        )
        layout.addWidget(self.constant_gps_fields_widget)

        readout = QFrame()
        readout.setObjectName("socReadout")
        readout_layout = QVBoxLayout(readout)
        readout_layout.setContentsMargins(12, 8, 12, 9)
        readout_layout.setSpacing(1)
        readout_eyebrow = QLabel("MODEL-CHECK RESULT")
        readout_eyebrow.setObjectName("readoutEyebrow")
        self.constant_soc_loss_label = QLabel("Awaiting run")
        self.constant_soc_loss_label.setObjectName("readoutValue")
        self.constant_soc_detail_label = QLabel("Run the drive to measure SOC loss.")
        self.constant_soc_detail_label.setObjectName("readoutDetail")
        self.constant_soc_detail_label.setWordWrap(True)
        readout_layout.addWidget(readout_eyebrow)
        readout_layout.addWidget(self.constant_soc_loss_label)
        readout_layout.addWidget(self.constant_soc_detail_label)
        layout.insertWidget(1, readout)
        layout.addStretch()

        self.constant_speed_slider.valueChanged.connect(self._on_constant_speed_changed)
        self.constant_irradiance_source_combo.currentIndexChanged.connect(
            self._on_constant_irradiance_source_changed
        )
        self.constant_irradiance_spin.valueChanged.connect(
            self._on_constant_irradiance_changed
        )
        self.constant_drive_mode_combo.currentIndexChanged.connect(
            self._on_constant_drive_changed
        )
        for edit in (
            self.constant_start_latitude_edit,
            self.constant_start_longitude_edit,
            self.constant_end_latitude_edit,
            self.constant_end_longitude_edit,
        ):
            edit.editingFinished.connect(self._on_constant_drive_changed)
        self._on_constant_speed_changed(self.constant_speed_slider.value())
        self._on_constant_drive_changed()
        self._on_constant_irradiance_source_changed()
        return tab

    # Run button
    def _build_run_group(self) -> QGroupBox:
        grp = QGroupBox("Calculate strategy")
        self.run_group = grp
        layout = QVBoxLayout(grp)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(7)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.run_btn = QPushButton("Run optimization")
        self.run_btn.setObjectName("runPrimary")
        self.run_btn.setDefault(True)
        self.run_btn.setToolTip("Calculate the selected strategy (Ctrl+Enter)")
        self.run_btn.clicked.connect(self._on_run)
        # QPushButton.setText() clears a shortcut set on the button itself.
        QShortcut(QKeySequence("Ctrl+Return"), self, self.run_btn.click)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)

        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.stop_btn)
        layout.addLayout(btn_row)

        self.run_status_label = QLabel("Ready · Ctrl+Enter to run")
        self.run_status_label.setObjectName("runStatus")
        layout.addWidget(self.run_status_label)

        self.iter_label = QLabel("")
        self.iter_label.setAlignment(Qt.AlignLeft)
        layout.addWidget(self.iter_label)

        return grp

    # Plot area
    def _build_plot_area(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot_tabs = QTabWidget()

        profile_tab = QWidget()
        profile_layout = QVBoxLayout(profile_tab)
        profile_layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(9, 6))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, profile_tab)

        profile_layout.addWidget(self.toolbar)
        profile_layout.addWidget(self.canvas)
        self.plot_tabs.addTab(profile_tab, "Strategy output")

        map_tab = QWidget()
        map_layout = QVBoxLayout(map_tab)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.setSpacing(0)

        map_controls = QWidget()
        map_controls_layout = QHBoxLayout(map_controls)
        map_controls_layout.setContentsMargins(12, 7, 12, 7)
        map_controls_layout.setSpacing(9)
        map_controls_layout.addWidget(QLabel("Color route by"))
        self.map_metric_combo = QComboBox()
        self.map_metric_combo.setMinimumWidth(190)
        self.map_metric_combo.addItem("Elevation", "elevation")
        self.map_metric_combo.addItem("Recommended speed", "speed")
        speed_item = self.map_metric_combo.model().item(1)
        if speed_item is not None:
            speed_item.setEnabled(False)
        map_controls_layout.addWidget(self.map_metric_combo)
        self.map_status_label = QLabel("Speed available after a route run.")
        self.map_status_label.setObjectName("pageHint")
        map_controls_layout.addWidget(self.map_status_label)
        map_controls_layout.addStretch()

        self.map_figure = Figure(figsize=(9, 6))
        self.map_canvas = FigureCanvas(self.map_figure)
        self.map_toolbar = NavigationToolbar(self.map_canvas, map_tab)
        self.map_metric_combo.currentIndexChanged.connect(
            self._redraw_map_from_selection
        )

        map_layout.addWidget(map_controls)
        map_layout.addWidget(self.map_toolbar)
        map_layout.addWidget(self.map_canvas)
        self.plot_tabs.addTab(map_tab, "Route map")

        elevation_tab = QWidget()
        elevation_layout = QVBoxLayout(elevation_tab)
        elevation_layout.setContentsMargins(0, 0, 0, 0)
        self.elevation_figure = Figure(figsize=(9, 6))
        self.elevation_canvas = FigureCanvas(self.elevation_figure)
        self.elevation_toolbar = NavigationToolbar(self.elevation_canvas, elevation_tab)
        elevation_layout.addWidget(self.elevation_toolbar)
        elevation_layout.addWidget(self.elevation_canvas)
        self.plot_tabs.addTab(elevation_tab, "Route profile")

        layout.addWidget(self.plot_tabs)
        return container

    # Log area (Results / Iterations)
    def _build_log_area(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        self.log_tabs = QTabWidget()

        log_font = QFont("Cascadia Mono", 9)

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(log_font)
        self.results_text.setPlaceholderText(
            "Run an optimization to see the strategy summary."
        )
        self.log_tabs.addTab(self.results_text, "Run summary")

        self.iter_text = QTextEdit()
        self.iter_text.setReadOnly(True)
        self.iter_text.setFont(log_font)
        self.iter_text.setPlaceholderText(
            "Optimizer progress will appear here while a strategy is running."
        )
        self.log_tabs.addTab(self.iter_text, "Optimizer log")

        layout.addWidget(self.log_tabs)
        return container

    # Helpers
    def _populate_test_files(self):
        test_dir = Path(__file__).parent.parent / "test"
        files = sorted(test_dir.glob("*.csv")) + sorted(test_dir.glob("*.yaml"))
        for f in files:
            self.test_file_combo.addItem(f.name, str(f))

    def _load_route_metadata(self):
        try:
            self.route = load_asc_2026_route()
        except Exception as e:
            self.route = None
            self._route_load_error = str(e)

    def _populate_route_stops(self):
        if self.route is None:
            self.start_stop_combo.addItem("Route load failed", None)
            self.end_stop_combo.addItem("Route load failed", None)
            return
        for stop in self.route.stops:
            self.start_stop_combo.addItem(stop.name, stop.id)
            self.end_stop_combo.addItem(stop.name, stop.id)
        start_idx = self.start_stop_combo.findData(self.config.selected_start_stop_id)
        end_idx = self.end_stop_combo.findData(self.config.selected_end_stop_id)
        if start_idx >= 0:
            self.start_stop_combo.setCurrentIndex(start_idx)
        if end_idx >= 0:
            self.end_stop_combo.setCurrentIndex(end_idx)

    def _populate_time_combo(self, combo: QComboBox, selected: str):
        for seconds in range(6 * 3600, 21 * 3600 + 1, 15 * 60):
            label = seconds_to_time(seconds)
            combo.addItem(label, label)
        idx = combo.findData(selected)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _apply_config(self):
        """Validate a complete GUI snapshot before replacing the active config."""
        candidate = replace(self.config)
        candidate.dt = float(self.dt_edit.text())
        candidate.integration_dt = float(self.integration_dt_edit.text())
        candidate.driving_start_time = self.start_time_combo.currentData()
        candidate.driving_end_time = self.end_time_combo.currentData()
        candidate.sync_horizon_to_driving_window()
        candidate.vmin = float(self.vmin_edit.text()) / 3.6
        candidate.vmax = float(self.vmax_edit.text()) / 3.6
        candidate.max_iter = int(self.max_iter_edit.text())
        candidate.initial_soc = float(self.initial_soc_edit.text())
        candidate.min_soc = float(self.min_soc_edit.text())

        candidate.vehicle_mass_kg = self.vehicle_mass_spin.value()
        candidate.battery_capacity_wh = self.battery_capacity_spin.value() * 1000.0
        candidate.drag_coefficient = self.drag_coefficient_spin.value()
        candidate.frontal_area_m2 = self.frontal_area_spin.value()
        candidate.rolling_resistance_coefficient = self.rolling_resistance_spin.value()
        candidate.drivetrain_efficiency = (
            self.drivetrain_efficiency_spin.value() / 100.0
        )
        candidate.regenerative_efficiency = (
            self.regenerative_efficiency_spin.value() / 100.0
        )
        candidate.auxiliary_power_w = self.auxiliary_power_spin.value()
        candidate.air_density_kg_m3 = self.air_density_spin.value()
        candidate.solar_array_area_m2 = self.solar_array_area_spin.value()
        candidate.panel_efficiency = self.panel_efficiency_spin.value() / 100.0

        candidate.use_solcast = self.solcast_check.isChecked()
        candidate.race_start_date = self.race_date_edit.text().strip()
        candidate.race_timezone = self.race_timezone_edit.text().strip()
        candidate.solcast_period_minutes = int(self.solcast_period_combo.currentData())
        candidate.solcast_route_spacing_m = (
            float(self.solcast_spacing_edit.text()) * 1000.0
        )
        candidate.solcast_max_requests = int(self.solcast_request_limit_edit.text())
        entered_key = self.solcast_key_edit.text().strip()
        if entered_key:
            candidate.solcast_api_key = entered_key

        candidate.enable_optional_loops = self.loop_check.isChecked()
        candidate.enable_stationary_charging = (
            self.stationary_charging_check.isChecked()
        )
        candidate.route_selection_mode = self.route_mode_combo.currentData()
        candidate.open_ended_route = self.no_endpoint_check.isChecked()
        candidate.selected_start_stop_id = (
            self.start_stop_combo.currentData() or candidate.selected_start_stop_id
        )
        candidate.selected_end_stop_id = (
            self.end_stop_combo.currentData() or candidate.selected_end_stop_id
        )
        candidate.selected_start_latitude = float(self.start_latitude_edit.text())
        candidate.selected_start_longitude = float(self.start_longitude_edit.text())
        if not candidate.open_ended_route:
            candidate.selected_end_latitude = float(self.end_latitude_edit.text())
            candidate.selected_end_longitude = float(self.end_longitude_edit.text())
        candidate.validate()
        self.config = candidate
        _save_vehicle_settings(self.config, self._settings)

        if entered_key:
            # setText clears QLineEdit's undo history; clear() leaves secrets
            # recoverable through Undo on some Qt versions.
            self.solcast_key_edit.setText("")

    def _connect_vehicle_parameter_persistence(self):
        """Save edited car inputs immediately, even if no simulation is run."""
        for spin in (
            self.vehicle_mass_spin,
            self.battery_capacity_spin,
            self.drag_coefficient_spin,
            self.frontal_area_spin,
            self.rolling_resistance_spin,
            self.drivetrain_efficiency_spin,
            self.regenerative_efficiency_spin,
            self.auxiliary_power_spin,
            self.air_density_spin,
            self.solar_array_area_spin,
            self.panel_efficiency_spin,
        ):
            spin.valueChanged.connect(self._persist_vehicle_controls)

    def _persist_vehicle_controls(self, _value=None):
        candidate = replace(self.config)
        candidate.vehicle_mass_kg = self.vehicle_mass_spin.value()
        candidate.battery_capacity_wh = self.battery_capacity_spin.value() * 1000.0
        candidate.drag_coefficient = self.drag_coefficient_spin.value()
        candidate.frontal_area_m2 = self.frontal_area_spin.value()
        candidate.rolling_resistance_coefficient = self.rolling_resistance_spin.value()
        candidate.drivetrain_efficiency = (
            self.drivetrain_efficiency_spin.value() / 100.0
        )
        candidate.regenerative_efficiency = (
            self.regenerative_efficiency_spin.value() / 100.0
        )
        candidate.auxiliary_power_w = self.auxiliary_power_spin.value()
        candidate.air_density_kg_m3 = self.air_density_spin.value()
        candidate.solar_array_area_m2 = self.solar_array_area_spin.value()
        candidate.panel_efficiency = self.panel_efficiency_spin.value() / 100.0
        candidate.validate()
        _save_vehicle_settings(candidate, self._settings)

    def _save_api_key(self):
        """Persist a replacement key without ever placing it in GUI logs."""
        api_key = self.solcast_key_edit.text().strip()
        if not api_key:
            QMessageBox.information(
                self,
                "Solcast API key",
                "Enter an API key before saving.",
            )
            return
        try:
            save_solcast_api_key(api_key)
        except (ValueError, SecretStoreError) as exc:
            QMessageBox.critical(self, "Could not save API key", str(exc))
            return

        self.config.solcast_api_key = api_key
        self.solcast_key_edit.setText("")
        self.solcast_key_edit.setPlaceholderText("Configured — enter to replace")
        QMessageBox.information(
            self,
            "Solcast API key",
            "The API key was saved in your operating system's credential store.",
        )

    def _toggle_theme(self):
        self._apply_theme(dark=not self._dark_mode)

    def _invert_toolbar_icons(self, dark: bool):
        for toolbar in (self.toolbar, self.map_toolbar, self.elevation_toolbar):
            size = toolbar.iconSize()
            for action in toolbar.actions():
                icon = action.icon()
                if icon.isNull():
                    continue
                if not hasattr(action, "_original_icon"):
                    action._original_icon = icon
                if dark:
                    src = action._original_icon.pixmap(size)
                    result = QPixmap(src.size())
                    result.fill(Qt.transparent)
                    painter = QPainter(result)
                    painter.drawPixmap(0, 0, src)
                    painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
                    painter.fillRect(result.rect(), QColor("#dce6f2"))
                    painter.end()
                    action.setIcon(QIcon(result))
                else:
                    action.setIcon(action._original_icon)

    def _set_titlebar_dark(self, dark: bool):
        try:
            hwnd = int(self.winId())
            value = ctypes.c_int(1 if dark else 0)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, 20, ctypes.byref(value), ctypes.sizeof(value)
            )
        except Exception:
            pass

    def _apply_theme(self, dark: bool):
        self._dark_mode = dark
        app = QApplication.instance()
        app.setStyleSheet(_DARK_QSS if dark else _LIGHT_QSS)

        colors = _DARK_PLOT if dark else _LIGHT_PLOT
        self.iter_label.setStyleSheet(colors["iter_label"])

        # Title bar
        self._set_titlebar_dark(dark)

        # Theme toggle button
        if dark:
            self.theme_btn.setText("Light")
            self.theme_btn.setToolTip("Switch to light mode")
        else:
            self.theme_btn.setText("Dark")
            self.theme_btn.setToolTip("Switch to dark mode")

        # Matplotlib toolbar icons
        self._invert_toolbar_icons(dark)

        self.elevation_figure.patch.set_facecolor(colors["fig_bg"])
        self.canvas.setStyleSheet(f"background-color: {colors['fig_bg']};")
        self.map_canvas.setStyleSheet(f"background-color: {colors['fig_bg']};")
        self.elevation_canvas.setStyleSheet(f"background-color: {colors['fig_bg']};")

        if self.last_result is not None:
            self._redraw_plots(self.last_result)
        else:
            self._draw_strategy_empty_state()
        self._update_map_metric_availability()
        self._redraw_map_from_selection()
        self._redraw_elevation_from_selection()

    def _draw_strategy_empty_state(self):
        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT
        constant_drive = self._is_constant_drive_selected()
        title = (
            "Ready for a speed check"
            if constant_drive
            else "No strategy calculated yet"
        )
        subtitle = (
            "Choose a track and speed, then run the model check."
            if constant_drive
            else "Choose a scenario, confirm the limits, then run the optimizer."
        )
        self.figure.clear()
        self.figure.patch.set_facecolor(colors["fig_bg"])
        ax = self.figure.add_subplot(1, 1, 1)
        ax.set_facecolor(colors["ax_bg"])
        ax.set_axis_off()
        ax.text(
            0.5,
            0.57,
            title,
            ha="center",
            va="center",
            color=colors["text"],
            fontsize=15,
            fontweight="bold",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.49,
            subtitle,
            ha="center",
            va="center",
            color=colors["muted"],
            fontsize=10,
            transform=ax.transAxes,
        )
        ax.plot(
            [0.32, 0.68],
            [0.40, 0.40],
            color="#f4b942",
            linewidth=2,
            transform=ax.transAxes,
        )
        ax.scatter(
            [0.61],
            [0.40],
            s=48,
            color="#f4b942",
            edgecolors=colors["ax_bg"],
            linewidths=2,
            transform=ax.transAxes,
            zorder=3,
        )
        self.figure.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.03)
        self.canvas.draw()

    def _set_running(self, running: bool):
        self.run_btn.setEnabled(not running)
        idle_label = (
            "Run speed check"
            if self._is_constant_drive_selected()
            else "Run optimization"
        )
        self.run_btn.setText("Calculating…" if running else idle_label)
        self.stop_btn.setEnabled(running)
        self.run_status_label.setText(
            (
                "Model check in progress · You can stop this run"
                if self._is_constant_drive_selected()
                else "Optimization in progress · You can stop this run"
            )
            if running
            else "Ready · Ctrl+Enter to run"
        )
        if not running:
            self.iter_label.setText("")

    def _log(self, msg: str):
        stripped = msg.strip()
        if stripped and all(c == "-" for c in stripped) and len(stripped) > 5:
            self.results_text.append(
                '<span style="color: #aaa;">──────────────────────────────────────────────────</span>'
            )
        elif stripped == "Simulation Results":
            self.results_text.append(f"<b>{stripped}</b>")
        else:
            self.results_text.append(msg)

    def _iter_log(self, msg: str):
        self.iter_text.append(msg)
        m = re.search(r"Iter\s+(\d+)", msg)
        if m:
            self.iter_label.setText(f"Iter {int(m.group(1))} / {self.config.max_iter}")
        if self.log_tabs.currentIndex() != 1:
            self.log_tabs.setCurrentIndex(1)

    def _redraw_plots(self, res):
        if res.traces.get("simulation_kind") == "constant_speed":
            self._redraw_constant_speed_plots(res)
            return

        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT
        timeline = self._driver_timeline(res)
        self.last_driver_timeline = timeline

        self.figure.clear()
        self.figure.patch.set_facecolor(colors["fig_bg"])

        ax1 = self.figure.add_subplot(2, 1, 1)
        ax1.set_facecolor(colors["ax_bg"])
        ax1.set_title("Driver speed plan", color=colors["text"])
        self._draw_timeline_spans(
            ax1,
            timeline["loop_spans"],
            timeline["hold_spans"],
            label_loops=True,
        )
        ax1.step(
            timeline["speed_clock_s"],
            timeline["speed_kmh"],
            where="post",
            linewidth=2.2,
            color=colors["speed_line"],
        )
        ax1.set_ylabel("Speed (km/h)", color=colors["text"])
        peak_speed_kmh = float(np.max(timeline["speed_kmh"]))
        ax1.set_ylim(0.0, max(10.0, np.ceil(peak_speed_kmh / 10.0) * 10.0 + 5.0))
        ax1.tick_params(colors=colors["text"], labelbottom=False)
        ax1.grid(True, alpha=0.3, color=colors["grid"])
        for spine in ax1.spines.values():
            spine.set_edgecolor(colors["grid"])

        ax2 = self.figure.add_subplot(2, 1, 2, sharex=ax1)
        ax2.set_facecolor(colors["ax_bg"])
        ax2.set_title("Battery reserve", color=colors["text"])
        self._draw_timeline_spans(ax2, timeline["loop_spans"], timeline["hold_spans"])
        ax2.plot(
            timeline["battery_clock_s"],
            timeline["battery_soc_pct"],
            linewidth=2.0,
            label="Battery SOC",
            color=colors["soc_line"],
        )
        ax2.axhline(
            y=self.config.min_soc * 100.0,
            color=colors["threshold"],
            linestyle="--",
            linewidth=1.5,
            label=f"{self.config.min_soc * 100:.0f}% reserve",
        )
        handles, labels = ax2.get_legend_handles_labels()
        if timeline["loop_spans"]:
            handles.append(
                Patch(facecolor="#f4a261", alpha=0.18, label="Optional loop drive")
            )
        if timeline["hold_spans"]:
            handles.append(
                Patch(facecolor=colors["grid"], alpha=0.25, label="Hold / charging")
            )
        ax2.legend(
            handles=handles, facecolor=colors["ax_bg"], labelcolor=colors["text"]
        )
        ax2.set_ylabel("Battery SOC (%)", color=colors["text"])
        ax2.set_xlabel("Race time", color=colors["text"])
        ax2.set_ylim(0.0, 100.0)
        ax2.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _position: seconds_to_time(value))
        )
        timeline_start_s = float(timeline["speed_clock_s"][0])
        timeline_end_s = float(timeline["speed_clock_s"][-1])
        tick_step_s = (
            1800.0 if timeline_end_s - timeline_start_s <= 4 * 3600 else 3600.0
        )
        first_tick_s = np.ceil(timeline_start_s / tick_step_s) * tick_step_s
        ax2.set_xticks(
            np.arange(first_tick_s, timeline_end_s + 0.5 * tick_step_s, tick_step_s)
        )
        ax2.tick_params(colors=colors["text"])
        ax2.grid(True, alpha=0.3, color=colors["grid"])
        for spine in ax2.spines.values():
            spine.set_edgecolor(colors["grid"])

        self.figure.tight_layout(pad=1.2)
        self.canvas.draw()

    def _redraw_constant_speed_plots(self, res):
        """Draw a distance-first validation view for a constant-speed drive."""
        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT
        traces = res.traces
        distance_km = np.asarray(traces["distance_m"], dtype=float).reshape(-1) / 1000.0
        speed_kmh = np.asarray(traces["v"], dtype=float).reshape(-1) * 3.6
        battery_capacity_J = float(traces["battery_capacity_J"])
        battery_raw_J = np.asarray(
            traces.get("Ebat_raw_J", traces["Ebat_J"]), dtype=float
        ).reshape(-1)
        point_count = min(len(distance_km), len(battery_raw_J))
        distance_km = distance_km[:point_count]
        battery_soc_pct = (
            battery_raw_J[:point_count] / max(battery_capacity_J, 1.0e-9) * 100.0
        )

        self.figure.clear()
        self.figure.patch.set_facecolor(colors["fig_bg"])
        ax1 = self.figure.add_subplot(2, 1, 1)
        ax1.set_facecolor(colors["ax_bg"])
        if len(speed_kmh):
            speed_for_points = np.append(speed_kmh, speed_kmh[-1])[: len(distance_km)]
            ax1.step(
                distance_km,
                speed_for_points,
                where="post",
                linewidth=2.2,
                color=colors["speed_line"],
            )
        speed_value_kmh = float(traces["constant_speed_kmh"])
        irradiance_metadata = traces.get("irradiance", {})
        if irradiance_metadata.get("source") == "constant":
            irradiance_label = (
                f"{float(irradiance_metadata.get('ghi_W_m2', 0.0)):.0f} W/m²"
            )
        else:
            irradiance_label = "Solcast"
        ax1.set_title(
            "Constant-speed model check · "
            f"{speed_value_kmh:.0f} km/h · {irradiance_label}",
            color=colors["text"],
        )
        ax1.set_ylabel("Speed (km/h)", color=colors["text"])
        ax1.set_ylim(0.0, max(10.0, np.ceil(speed_value_kmh / 10.0) * 10.0 + 5.0))
        ax1.tick_params(colors=colors["text"], labelbottom=False)
        ax1.grid(True, alpha=0.3, color=colors["grid"])

        ax2 = self.figure.add_subplot(2, 1, 2, sharex=ax1)
        ax2.set_facecolor(colors["ax_bg"])
        ax2.plot(
            distance_km,
            battery_soc_pct,
            linewidth=2.2,
            color=colors["soc_line"],
        )
        ax2.axhline(
            y=self.config.min_soc * 100.0,
            color=colors["threshold"],
            linestyle="--",
            linewidth=1.4,
            label=f"{self.config.min_soc * 100:.0f}% reserve",
        )
        initial_soc_pct = float(battery_soc_pct[0])
        final_soc_pct = float(battery_soc_pct[-1])
        loss_points = initial_soc_pct - final_soc_pct
        outcome = (
            f"SOC loss · {loss_points:.2f} percentage points"
            if loss_points >= 0.0
            else f"SOC gain · {-loss_points:.2f} percentage points"
        )
        ax2.set_title(outcome, color=colors["text"])
        ax2.set_ylabel("Battery SOC (%)", color=colors["text"])
        ax2.set_xlabel("Distance (km)", color=colors["text"])
        lower_limit = min(0.0, np.floor(float(np.min(battery_soc_pct)) / 10.0) * 10.0)
        ax2.set_ylim(lower_limit, 100.0)
        ax2.legend(facecolor=colors["ax_bg"], labelcolor=colors["text"])
        ax2.tick_params(colors=colors["text"])
        ax2.grid(True, alpha=0.3, color=colors["grid"])

        for axis in (ax1, ax2):
            for spine in axis.spines.values():
                spine.set_edgecolor(colors["grid"])
        self.figure.tight_layout(pad=1.2)
        self.canvas.draw()

    def _driver_timeline(self, res):
        """Build a clock-aligned speed and SOC plan, including loop holds."""
        traces = res.traces
        clock_s = np.asarray(traces["clock_s"], dtype=float).reshape(-1)
        speed_mps = np.asarray(traces["v"], dtype=float).reshape(-1)
        battery_J = np.asarray(traces["Ebat_J"], dtype=float).reshape(-1)
        battery_capacity_J = float(
            traces.get(
                "battery_capacity_J",
                self.config.vehicle_params().bat_max_energy,
            )
        )

        speed_count = min(len(speed_mps), max(0, len(clock_s) - 1))
        battery_count = min(len(battery_J), len(clock_s))
        if speed_count == 0 or battery_count == 0:
            raise ValueError("Simulation result has no driver timeline data.")

        strategy = traces.get("loop_strategy")
        actions = list(strategy.actions) if strategy is not None else []
        loop_spans = []
        hold_spans = []
        route_distance_m = np.asarray(
            traces.get("distance_m", []), dtype=float
        ).reshape(-1)
        intermediate_events = list(traces.get("intermediate_hold_events", []))
        events_by_boundary = {}
        route_point_count = min(len(route_distance_m), speed_count + 1)
        for event in intermediate_events:
            if route_point_count < 2:
                continue
            boundary = int(
                np.searchsorted(
                    route_distance_m[:route_point_count],
                    float(event["distance_m"]),
                    side="left",
                )
            )
            boundary = min(max(boundary, 1), speed_count)
            events_by_boundary.setdefault(boundary, []).append(event)

        raw_base_clock_s = clock_s[: speed_count + 1]
        raw_speed_kmh = speed_mps[:speed_count] * 3.6
        speed_clock_s = [float(raw_base_clock_s[0])]
        speed_kmh = [float(raw_speed_kmh[0])]
        accumulated_hold_s = 0.0
        for boundary in range(1, speed_count + 1):
            boundary_clock_s = float(raw_base_clock_s[boundary]) + accumulated_hold_s
            next_speed_kmh = (
                float(raw_speed_kmh[boundary])
                if boundary < speed_count
                else (0.0 if actions else float(raw_speed_kmh[-1]))
            )
            events = events_by_boundary.get(boundary, [])
            speed_clock_s.append(boundary_clock_s)
            speed_kmh.append(0.0 if events else next_speed_kmh)
            for event_index, event in enumerate(events):
                duration_s = float(event["duration_s"])
                hold_end_s = boundary_clock_s + duration_s
                hold_spans.append(
                    {
                        "start_s": boundary_clock_s,
                        "end_s": hold_end_s,
                        "kind": "checkpoint",
                        "name": event.get("name", "Checkpoint"),
                    }
                )
                accumulated_hold_s += duration_s
                boundary_clock_s = hold_end_s
                speed_clock_s.append(boundary_clock_s)
                speed_kmh.append(
                    next_speed_kmh if event_index == len(events) - 1 else 0.0
                )

        raw_battery_clock_s = clock_s[:battery_count]
        raw_battery_soc_pct = (
            battery_J[:battery_count] / max(battery_capacity_J, 1.0e-9) * 100.0
        )
        battery_clock_s = []
        battery_soc_pct = []
        accumulated_hold_s = 0.0
        for boundary in range(battery_count):
            boundary_clock_s = float(raw_battery_clock_s[boundary]) + accumulated_hold_s
            events = events_by_boundary.get(boundary, [])
            soc_pct = (
                float(events[0].get("start_soc_J")) / battery_capacity_J * 100.0
                if events and events[0].get("start_soc_J") is not None
                else float(raw_battery_soc_pct[boundary])
            )
            battery_clock_s.append(boundary_clock_s)
            battery_soc_pct.append(soc_pct)
            for event in events:
                accumulated_hold_s += float(event["duration_s"])
                battery_clock_s.append(
                    float(raw_battery_clock_s[boundary]) + accumulated_hold_s
                )
                battery_soc_pct.append(
                    float(event.get("end_soc_J", event.get("start_soc_J", 0.0)))
                    / max(battery_capacity_J, 1.0e-9)
                    * 100.0
                    if (
                        event.get("end_soc_J") is not None
                        or event.get("start_soc_J") is not None
                    )
                    else soc_pct
                )

        if actions:
            base_finish_clock_s = float(speed_clock_s[-1])
            loop_start_clock_s = float(
                traces.get(
                    "loop_start_clock_s",
                    base_finish_clock_s
                    + float(traces.get("loop_required_hold_s", 0.0)),
                )
            )
            loop_start_clock_s = max(loop_start_clock_s, base_finish_clock_s)
            loop_start_soc_pct = (
                float(traces.get("loop_start_soc_J", battery_J[battery_count - 1]))
                / max(battery_capacity_J, 1.0e-9)
                * 100.0
            )

            if loop_start_clock_s > base_finish_clock_s:
                hold_spans.append(
                    {
                        "start_s": base_finish_clock_s,
                        "end_s": loop_start_clock_s,
                        "kind": "required",
                    }
                )
            speed_clock_s.append(loop_start_clock_s)
            speed_kmh.append(actions[0].speed_mps * 3.6)
            battery_clock_s.append(loop_start_clock_s)
            battery_soc_pct.append(loop_start_soc_pct)

            current_clock_s = loop_start_clock_s
            for index, action in enumerate(actions):
                drive_start_s = current_clock_s
                drive_end_s = drive_start_s + action.duration_s
                hold_end_s = drive_end_s + action.hold_s
                loop_spans.append(
                    {
                        "start_s": drive_start_s,
                        "end_s": drive_end_s,
                        "kind": action.loop_kind,
                        "name": action.loop_name,
                        "index": index + 1,
                    }
                )
                speed_clock_s.append(drive_end_s)
                speed_kmh.append(0.0)
                battery_clock_s.append(drive_end_s)
                drive_final_soc_J = getattr(
                    action, "drive_final_soc_J", action.final_soc_J
                )
                battery_soc_pct.append(
                    drive_final_soc_J / max(battery_capacity_J, 1.0e-9) * 100.0
                )

                if action.hold_s > 0.0:
                    hold_spans.append(
                        {
                            "start_s": drive_end_s,
                            "end_s": hold_end_s,
                            "kind": "loop",
                        }
                    )
                next_speed_kmh = (
                    actions[index + 1].speed_mps * 3.6
                    if index + 1 < len(actions)
                    else 0.0
                )
                speed_clock_s.append(hold_end_s)
                speed_kmh.append(next_speed_kmh)
                battery_clock_s.append(hold_end_s)
                battery_soc_pct.append(
                    action.final_soc_J / max(battery_capacity_J, 1.0e-9) * 100.0
                )
                current_clock_s = hold_end_s

        return {
            "speed_clock_s": np.asarray(speed_clock_s, dtype=float),
            "speed_kmh": np.asarray(speed_kmh, dtype=float),
            "battery_clock_s": np.asarray(battery_clock_s, dtype=float),
            "battery_soc_pct": np.asarray(battery_soc_pct, dtype=float),
            "loop_spans": loop_spans,
            "hold_spans": hold_spans,
        }

    def _draw_timeline_spans(self, ax, loop_spans, hold_spans, *, label_loops=False):
        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT
        for span in hold_spans:
            ax.axvspan(
                span["start_s"],
                span["end_s"],
                color=colors["grid"],
                alpha=0.22,
                zorder=0,
            )
        for span in loop_spans:
            color = "#ffd166" if span["kind"] == "extended" else "#f4a261"
            ax.axvspan(
                span["start_s"],
                span["end_s"],
                color=color,
                alpha=0.18,
                zorder=0,
            )
            if label_loops:
                ax.text(
                    (span["start_s"] + span["end_s"]) / 2.0,
                    0.96,
                    f"LOOP {span['index']}",
                    ha="center",
                    va="top",
                    color=colors["text"],
                    fontsize=8,
                    fontweight="bold",
                    transform=ax.get_xaxis_transform(),
                )

    def _on_route_selection_changed(self):
        self._update_route_field_visibility()
        self._update_method_availability()
        if hasattr(self, "route_mode_combo"):
            self._update_map_metric_availability()
            self._redraw_map_from_selection()
            self._redraw_elevation_from_selection()

    def _is_constant_drive_selected(self) -> bool:
        return (
            hasattr(self, "constant_drive_tab_index")
            and self.scenario_tabs.currentIndex() == self.constant_drive_tab_index
        )

    def _on_scenario_changed(self, _index=None):
        self._update_method_availability()
        if hasattr(self, "run_btn"):
            constant_drive = self._is_constant_drive_selected()
            self.run_group.setTitle(
                "Measure SOC change" if constant_drive else "Calculate strategy"
            )
            self.run_btn.setText(
                "Run speed check" if constant_drive else "Run optimization"
            )
            self.run_btn.setToolTip(
                "Simulate the selected constant-speed drive (Ctrl+Enter)"
                if constant_drive
                else "Calculate the selected strategy (Ctrl+Enter)"
            )
            self.run_status_label.setText("Ready · Ctrl+Enter to run")
        if hasattr(self, "log_tabs"):
            constant_drive = self._is_constant_drive_selected()
            self.log_tabs.setTabEnabled(1, not constant_drive)
            self.results_text.setPlaceholderText(
                "Run the speed check to see SOC loss and energy use."
                if constant_drive
                else "Run an optimization to see the strategy summary."
            )
        if hasattr(self, "figure") and self.last_result is None:
            self._draw_strategy_empty_state()
        if hasattr(self, "map_figure"):
            self._update_map_metric_availability()
            self._redraw_map_from_selection()
            self._redraw_elevation_from_selection()

    def _on_constant_speed_changed(self, speed_kmh: int):
        self.constant_speed_value_label.setText(f"{speed_kmh:d} km/h")
        self.constant_soc_loss_label.setText("Awaiting run")
        self.constant_soc_detail_label.setText(
            "Run the drive to measure SOC loss at this speed."
        )

    def _on_constant_irradiance_changed(self, _ghi_w_m2: float):
        self.constant_soc_loss_label.setText("Awaiting run")
        self.constant_soc_detail_label.setText(
            "Run the drive to measure SOC loss with this irradiance."
        )

    def _on_constant_irradiance_source_changed(self, _index=None):
        constant_source = (
            self.constant_irradiance_source_combo.currentData() == "constant"
        )
        self.constant_irradiance_fields_widget.setVisible(constant_source)
        self.constant_solcast_hint.setVisible(not constant_source)
        self.constant_soc_loss_label.setText("Awaiting run")
        self.constant_soc_detail_label.setText("Run the drive to measure SOC loss.")

    def _on_constant_drive_changed(self, _index=None):
        gps_mode = self.constant_drive_mode_combo.currentData() == "gps"
        self.constant_flat_fields_widget.setVisible(not gps_mode)
        self.constant_gps_fields_widget.setVisible(gps_mode)
        solcast_index = self.constant_irradiance_source_combo.findData("solcast")
        solcast_item = self.constant_irradiance_source_combo.model().item(solcast_index)
        if solcast_item is not None:
            solcast_item.setEnabled(gps_mode)
        if (
            not gps_mode
            and self.constant_irradiance_source_combo.currentData() == "solcast"
        ):
            self.constant_irradiance_source_combo.setCurrentIndex(
                self.constant_irradiance_source_combo.findData("constant")
            )
        self._on_constant_irradiance_source_changed()
        self.constant_soc_loss_label.setText("Awaiting run")
        self.constant_soc_detail_label.setText("Run the drive to measure SOC loss.")
        if hasattr(self, "map_figure"):
            self._update_map_metric_availability()
            self._redraw_map_from_selection()
            self._redraw_elevation_from_selection()

    def _constant_drive_settings(self) -> dict:
        drive_mode = self.constant_drive_mode_combo.currentData()
        settings = {
            "speed_kmh": float(self.constant_speed_slider.value()),
            "drive_mode": drive_mode,
            "irradiance_source": self.constant_irradiance_source_combo.currentData(),
            "constant_irradiance_w_m2": self.constant_irradiance_spin.value(),
        }
        if drive_mode == "flat":
            settings["flat_distance_km"] = self.constant_distance_spin.value()
        else:
            settings.update(
                {
                    "start_latitude": float(self.constant_start_latitude_edit.text()),
                    "start_longitude": float(self.constant_start_longitude_edit.text()),
                    "end_latitude": float(self.constant_end_latitude_edit.text()),
                    "end_longitude": float(self.constant_end_longitude_edit.text()),
                }
            )
        return settings

    def _update_route_field_visibility(self):
        if not hasattr(self, "coordinate_fields_widget"):
            return
        coordinates = self.route_mode_combo.currentData() == "coordinates"
        open_ended = self.no_endpoint_check.isChecked()
        self.coordinate_fields_widget.setVisible(coordinates)
        self.stop_fields_widget.setVisible(not coordinates)
        self.open_ended_hint.setVisible(open_ended)
        self.end_stop_combo.setVisible(not open_ended)
        self.end_stop_label.setVisible(not open_ended)
        self.end_latitude_edit.setVisible(not open_ended)
        self.end_latitude_label.setVisible(not open_ended)
        self.end_longitude_edit.setVisible(not open_ended)
        self.end_longitude_label.setVisible(not open_ended)

    def _update_method_availability(self):
        """Make optimizer availability match the selected simulation workflow."""
        if not hasattr(self, "method_combo"):
            return
        constant_drive = self._is_constant_drive_selected()
        self.method_combo.setEnabled(not constant_drive)
        self.method_row_widget.setVisible(not constant_drive)
        self.method_combo.setToolTip(
            "A constant-speed check uses the physics model directly; no optimizer runs."
            if constant_drive
            else self._optimizer_tooltip
        )

    def _current_route_slice(self):
        if self.route is None:
            return None
        if self._is_constant_drive_selected():
            if self.constant_drive_mode_combo.currentData() == "flat":
                return None
            return self.route.route_slice_between_coordinates(
                float(self.constant_start_latitude_edit.text()),
                float(self.constant_start_longitude_edit.text()),
                float(self.constant_end_latitude_edit.text()),
                float(self.constant_end_longitude_edit.text()),
                max_snap_distance_m=self.config.route_snap_max_distance_m,
                allow_intermediate_stops=True,
            )
        mode = self.route_mode_combo.currentData()
        if self.no_endpoint_check.isChecked():
            if mode == "stops":
                start_id = self.start_stop_combo.currentData()
                if start_id is None:
                    return None
                return self.route.route_slice_to_next_stage(start_id)
            if mode == "coordinates":
                return self.route.route_slice_from_coordinate_to_next_stage(
                    float(self.start_latitude_edit.text()),
                    float(self.start_longitude_edit.text()),
                    max_snap_distance_m=self.config.route_snap_max_distance_m,
                )
            return None
        if mode == "stops":
            start_id = self.start_stop_combo.currentData()
            end_id = self.end_stop_combo.currentData()
            if start_id is None or end_id is None:
                return None
            return self.route.route_slice(start_id, end_id)
        if mode == "coordinates":
            return self.route.route_slice_between_coordinates(
                float(self.start_latitude_edit.text()),
                float(self.start_longitude_edit.text()),
                float(self.end_latitude_edit.text()),
                float(self.end_longitude_edit.text()),
                max_snap_distance_m=self.config.route_snap_max_distance_m,
            )
        return None

    def _recommended_speed_values(self, route_slice, target_distance_m):
        """Map the last matching race-day speed trace onto a route slice."""
        if self.last_result is None:
            return None

        traces = self.last_result.traces
        if traces.get("route_label") != route_slice.label:
            return None

        result_route_distance = np.asarray(
            traces.get("route_distance_m", []), dtype=float
        ).reshape(-1)
        if not len(result_route_distance) or not np.isclose(
            result_route_distance[-1],
            route_slice.total_distance_m,
            rtol=1.0e-6,
            atol=5.0,
        ):
            return None

        distance_m = np.asarray(traces.get("distance_m", []), dtype=float).reshape(-1)
        speed_mps = np.asarray(traces.get("v", []), dtype=float).reshape(-1)
        point_count = min(len(distance_m), len(speed_mps))
        if point_count == 0:
            return None

        distance_m = distance_m[:point_count]
        speed_mps = speed_mps[:point_count]
        finite = np.isfinite(distance_m) & np.isfinite(speed_mps)
        distance_m = distance_m[finite]
        speed_mps = speed_mps[finite]
        if not len(distance_m):
            return None

        order = np.argsort(distance_m, kind="stable")
        distance_m = distance_m[order]
        speed_mps = speed_mps[order]
        distance_m, unique_indices = np.unique(distance_m, return_index=True)
        speed_mps = speed_mps[unique_indices]

        target_distance_m = np.asarray(target_distance_m, dtype=float)
        if len(distance_m) == 1:
            mapped_speed_mps = np.full_like(target_distance_m, speed_mps[0])
        else:
            mapped_speed_mps = np.interp(
                target_distance_m,
                distance_m,
                speed_mps,
                left=speed_mps[0],
                right=speed_mps[-1],
            )
        return mapped_speed_mps * 3.6

    def _update_map_metric_availability(self):
        if not hasattr(self, "map_metric_combo"):
            return False

        try:
            route_slice = self._current_route_slice()
        except (TypeError, ValueError):
            route_slice = None

        available = (
            route_slice is not None
            and self._recommended_speed_values(route_slice, route_slice.distance_m)
            is not None
        )
        speed_index = self.map_metric_combo.findData("speed")
        speed_item = self.map_metric_combo.model().item(speed_index)
        if speed_item is not None:
            speed_item.setEnabled(available)

        if not available and self.map_metric_combo.currentData() == "speed":
            self.map_metric_combo.blockSignals(True)
            self.map_metric_combo.setCurrentIndex(
                self.map_metric_combo.findData("elevation")
            )
            self.map_metric_combo.blockSignals(False)
        return available

    def _draw_map_empty_state(self, message: str):
        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT
        self.map_route_collection = None
        self.map_figure.clear()
        self.map_figure.patch.set_facecolor(colors["fig_bg"])
        ax = self.map_figure.add_axes([0.10, 0.17, 0.78, 0.70])
        ax.set_facecolor(colors["ax_bg"])
        ax.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            color=colors["text"],
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        self.map_canvas.draw()

    def _redraw_map_from_selection(self, _index=None):
        if not hasattr(self, "map_figure"):
            return

        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT
        try:
            route_slice = self._current_route_slice()
        except (TypeError, ValueError) as exc:
            self.map_status_label.setText("Update the route to view the map.")
            self._draw_map_empty_state(str(exc))
            return

        if route_slice is None or len(route_slice.lat) < 2:
            self.map_status_label.setText("Choose a valid start and end.")
            self._draw_map_empty_state("No route selected")
            return

        speed_available = self._update_map_metric_availability()
        metric = self.map_metric_combo.currentData()
        plot_slice = route_slice.interpolated(spacing_m=500.0)
        if metric == "speed":
            values = self._recommended_speed_values(route_slice, plot_slice.distance_m)
            if values is None:
                metric = "elevation"
                values = plot_slice.elevation_m
            metric_label = "Recommended speed (km/h)"
            color_map = "viridis"
            self.map_status_label.setText("Speed from the last matching run.")
        else:
            values = plot_slice.elevation_m
            metric_label = "Elevation (m)"
            color_map = "terrain"
            self.map_status_label.setText(
                "Speed ready from the last run."
                if speed_available
                else "Speed available after a route run."
            )

        points = np.column_stack((plot_slice.lon, plot_slice.lat))
        segments = np.stack((points[:-1], points[1:]), axis=1)
        segment_values = (values[:-1] + values[1:]) / 2.0

        self.map_figure.clear()
        self.map_figure.patch.set_facecolor(colors["fig_bg"])
        ax = self.map_figure.add_subplot(1, 1, 1)
        ax.set_facecolor(colors["ax_bg"])

        if self.route is not None:
            for segment in self.route.base_segments:
                ax.plot(
                    segment.lon,
                    segment.lat,
                    color=colors["grid"],
                    alpha=0.65,
                    linewidth=1.3,
                    zorder=0,
                )

        collection = LineCollection(
            segments,
            cmap=color_map,
            linewidth=5.0,
            zorder=2,
        )
        collection.set_array(segment_values)
        value_min = float(np.nanmin(segment_values))
        value_max = float(np.nanmax(segment_values))
        if np.isclose(value_min, value_max):
            value_min -= 0.5
            value_max += 0.5
        collection.set_clim(value_min, value_max)
        ax.add_collection(collection)
        self.map_route_collection = collection

        ax.scatter(
            plot_slice.lon[0],
            plot_slice.lat[0],
            s=64,
            marker="o",
            color="#f4b942",
            edgecolor=colors["ax_bg"],
            linewidth=2,
            zorder=4,
        )
        ax.scatter(
            plot_slice.lon[-1],
            plot_slice.lat[-1],
            s=64,
            marker="s",
            color=colors["speed_line"],
            edgecolor=colors["ax_bg"],
            linewidth=2,
            zorder=4,
        )
        ax.annotate(
            "START",
            (plot_slice.lon[0], plot_slice.lat[0]),
            xytext=(7, 8),
            textcoords="offset points",
            color=colors["text"],
            fontsize=8,
            fontweight="bold",
        )
        ax.annotate(
            "END",
            (plot_slice.lon[-1], plot_slice.lat[-1]),
            xytext=(7, 8),
            textcoords="offset points",
            color=colors["text"],
            fontsize=8,
            fontweight="bold",
        )

        center_latitude = float(np.mean(plot_slice.lat))
        ax.set_aspect(1.0 / max(np.cos(np.radians(center_latitude)), 0.1))
        ax.set_anchor("C")
        longitude_span = float(np.ptp(plot_slice.lon))
        latitude_span = float(np.ptp(plot_slice.lat))
        longitude_padding = max(longitude_span * 0.10, 0.02)
        latitude_padding = max(latitude_span * 0.10, 0.02)
        ax.set_xlim(
            float(np.min(plot_slice.lon)) - longitude_padding,
            float(np.max(plot_slice.lon)) + longitude_padding,
        )
        ax.set_ylim(
            float(np.min(plot_slice.lat)) - latitude_padding,
            float(np.max(plot_slice.lat)) + latitude_padding,
        )
        ax.set_title(route_slice.label, color=colors["text"], pad=10)
        ax.set_xlabel("Longitude", color=colors["text"])
        ax.set_ylabel("Latitude", color=colors["text"])
        ax.tick_params(colors=colors["muted"], labelsize=8)
        ax.grid(True, color=colors["grid"], alpha=0.35, linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_edgecolor(colors["grid"])

        colorbar_axis = self.map_figure.add_axes([0.90, 0.22, 0.025, 0.58])
        colorbar = self.map_figure.colorbar(collection, cax=colorbar_axis)
        colorbar.set_label(metric_label, color=colors["text"])
        colorbar.ax.tick_params(colors=colors["muted"], labelsize=8)
        colorbar.outline.set_edgecolor(colors["grid"])

        self.map_canvas.draw()

    def _redraw_elevation_from_selection(self):
        if not hasattr(self, "elevation_figure"):
            return
        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT
        self.elevation_figure.clear()
        self.elevation_figure.patch.set_facecolor(colors["fig_bg"])

        try:
            route_slice = self._current_route_slice()
        except Exception as e:
            route_slice = None
            error = str(e)
        else:
            error = None

        if route_slice is None:
            ax = self.elevation_figure.add_subplot(1, 1, 1)
            ax.set_facecolor(colors["ax_bg"])
            ax.text(
                0.5,
                0.5,
                error or "No route selected",
                ha="center",
                va="center",
                color=colors["text"],
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            self.elevation_canvas.draw()
            return

        route_slice = route_slice.interpolated(spacing_m=250.0)
        dist_km = route_slice.distance_m / 1000.0
        ax1 = self.elevation_figure.add_subplot(2, 1, 1)
        ax1.set_facecolor(colors["ax_bg"])
        ax1.set_title(route_slice.label, color=colors["text"])
        ax1.plot(
            dist_km, route_slice.elevation_m, color=colors["speed_line"], linewidth=1.3
        )
        ax1.set_ylabel("Elevation (m)", color=colors["text"])
        ax1.tick_params(colors=colors["text"])
        ax1.grid(True, alpha=0.3, color=colors["grid"])

        ax2 = self.elevation_figure.add_subplot(2, 1, 2, sharex=ax1)
        ax2.set_facecolor(colors["ax_bg"])
        ax2.plot(
            dist_km, route_slice.grade_deg, color=colors["soc_line"], linewidth=1.0
        )
        ax2.set_ylabel("Grade (deg)", color=colors["text"])
        ax2.set_xlabel("Distance (km)", color=colors["text"])
        ax2.tick_params(colors=colors["text"])
        ax2.grid(True, alpha=0.3, color=colors["grid"])

        for ax in (ax1, ax2):
            for spine in ax.spines.values():
                spine.set_edgecolor(colors["grid"])

        self.elevation_figure.tight_layout()
        self.elevation_canvas.draw()

    # Run handler
    def _on_run(self):
        if self.worker and self.worker.isRunning():
            return

        try:
            self._apply_config()
        except ValueError as e:
            self._log(f"Invalid config value: {e}")
            self.log_tabs.setCurrentIndex(0)
            self.run_status_label.setText(
                "Configuration needs attention · Review the summary"
            )
            return

        method = self.method_combo.currentData()
        is_test = self.scenario_tabs.currentIndex() == 0
        is_constant = self._is_constant_drive_selected()
        test_path = self.test_file_combo.currentData() if is_test else None
        try:
            constant_drive = self._constant_drive_settings() if is_constant else None
        except ValueError as e:
            self._log(f"Invalid model-check value: {e}")
            self.log_tabs.setCurrentIndex(0)
            self.run_status_label.setText(
                "Model check needs attention · Review the coordinates"
            )
            return

        self._set_running(True)
        self.results_text.clear()
        self.iter_text.clear()
        self.log_tabs.setCurrentIndex(0 if is_constant else 1)

        self.worker = SimulationWorker(
            scenario=(
                "test" if is_test else ("constant" if is_constant else "raceday")
            ),
            config=self.config,
            method=method,
            test_path=test_path,
            constant_drive=constant_drive,
        )
        self.worker.log_signal.connect(self._log)
        self.worker.iter_signal.connect(self._iter_log)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.error_signal.connect(self._on_error)
        self.worker.stopped_signal.connect(self._on_stopped)
        self.worker.start()

    def _on_stop(self):
        self.worker.requestInterruption()
        self.stop_btn.setEnabled(False)
        self.run_status_label.setText("Stopping…")

    def _on_stopped(self):
        self._set_running(False)
        self._log("Run stopped by user.")
        self.run_status_label.setText("Run stopped · Adjust the setup or try again")

    def _on_finished(self, res):
        self._set_running(False)
        self.last_result = res
        self.log_tabs.setCurrentIndex(0)

        if res is None:
            self._log("No result returned.")
            self.run_status_label.setText(
                "No strategy returned · Review the run summary"
            )
            return

        self._redraw_plots(res)
        if self._update_map_metric_availability():
            self.map_metric_combo.setCurrentIndex(
                self.map_metric_combo.findData("speed")
            )
        self._redraw_map_from_selection()
        if res.traces.get("simulation_kind") == "constant_speed":
            self._update_constant_result_readout(res)
            self.run_status_label.setText(
                "Model check ready · Review SOC loss and the distance plot"
            )
        else:
            self.run_status_label.setText(
                "Strategy ready · Review the output and summary"
            )

    def _update_constant_result_readout(self, res):
        traces = res.traces
        battery_capacity_J = float(traces["battery_capacity_J"])
        initial_soc_J = float(np.asarray(traces["Ebat_J"], dtype=float)[0])
        loss_J = initial_soc_J - float(res.final_soc_J)
        loss_points = loss_J / max(battery_capacity_J, 1.0e-9) * 100.0
        elapsed_min = float(np.asarray(traces["time_s"], dtype=float)[-1]) / 60.0
        distance_km = res.final_distance_m / 1000.0
        energy_wh = loss_J / 3600.0
        irradiance_metadata = traces.get("irradiance", {})
        if irradiance_metadata.get("source") == "constant":
            irradiance_text = (
                f"{float(irradiance_metadata.get('ghi_W_m2', 0.0)):.0f} W/m²"
            )
        else:
            average_ghi = float(np.mean(np.asarray(traces["ghi"], dtype=float)))
            irradiance_text = f"Solcast · {average_ghi:.0f} W/m² avg"
        if loss_points >= 0.0:
            self.constant_soc_loss_label.setText(f"{loss_points:.2f} pp")
            outcome = "SOC loss"
        else:
            self.constant_soc_loss_label.setText(f"+{-loss_points:.2f} pp")
            outcome = "SOC gain"
        self.constant_soc_detail_label.setText(
            f"{outcome} · {abs(energy_wh):.1f} Wh · "
            f"{distance_km:.1f} km in {elapsed_min:.1f} min · {irradiance_text}"
        )

    def _on_error(self, msg):
        self._set_running(False)
        self._log(f"ERROR: {msg}")
        self.log_tabs.setCurrentIndex(0)
        self.run_status_label.setText("Run failed · Review the summary for details")


# Entry point
def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

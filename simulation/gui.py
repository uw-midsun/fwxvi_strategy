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
    QScrollArea,
    QFrame,
    QTextEdit,
    QTabWidget,
    QSplitter,
    QSizePolicy,
    QMessageBox,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QIcon, QPainter, QPixmap

import matplotlib

matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.patches import Patch

if __package__:
    from .config import SimConfig
    from .route import load_asc_2026_route, seconds_to_time
    from .scenarios import run_raceday_scenario, run_test_scenario
    from .secrets import SecretStoreError, save_solcast_api_key
    from .simulation import wh_from_joules
else:  # pragma: no cover - supports running from simulation/
    from config import SimConfig
    from route import load_asc_2026_route, seconds_to_time
    from scenarios import run_raceday_scenario, run_test_scenario
    from secrets import SecretStoreError, save_solcast_api_key
    from simulation import wh_from_joules

# Theme definitions
_DARK_PLOT = {
    "fig_bg": "#2b2b2b",
    "ax_bg": "#1e1e1e",
    "text": "#dcdcdc",
    "grid": "#4a4a4a",
    "speed_line": "#5b9bd5",
    "soc_line": "#70b870",
    "threshold": "#e06c75",
    "iter_label": "color: #aaa; font-size: 11px;",
}
_LIGHT_PLOT = {
    "fig_bg": "white",
    "ax_bg": "white",
    "text": "black",
    "grid": "#cccccc",
    "speed_line": "#1f77b4",
    "soc_line": "#2ca02c",
    "threshold": "red",
    "iter_label": "color: #555; font-size: 11px;",
}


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


_DARK_QSS = """
QWidget {
    background-color: #2b2b2b;
    color: #dcdcdc;
}
QGroupBox {
    border: 1px solid #555;
    border-radius: 4px;
    margin-top: 8px;
    padding-top: 4px;
    color: #dcdcdc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    color: #bbb;
}
QLineEdit {
    background-color: #3c3f41;
    border: 1px solid #555;
    border-radius: 3px;
    padding: 2px 4px;
    color: #dcdcdc;
}
QLineEdit:focus {
    border: 1px solid #4a9eff;
}
QDoubleSpinBox {
    background-color: #3c3f41;
    border: 1px solid #555;
    border-radius: 3px;
    padding: 2px 4px;
    color: #dcdcdc;
}
QDoubleSpinBox:focus {
    border: 1px solid #4a9eff;
}
QComboBox {
    background-color: #3c3f41;
    border: 1px solid #555;
    border-radius: 3px;
    padding: 2px 4px;
    color: #dcdcdc;
}
QComboBox QAbstractItemView {
    background-color: #3c3f41;
    border: 1px solid #555;
    color: #dcdcdc;
    selection-background-color: #4a9eff;
    selection-color: #000;
}
QPushButton {
    background-color: #3c3f41;
    border: 1px solid #555;
    border-radius: 3px;
    padding: 4px 12px;
    color: #dcdcdc;
}
QPushButton:hover {
    background-color: #4c5052;
    border-color: #777;
}
QPushButton:pressed {
    background-color: #2b2b2b;
}
QPushButton:disabled {
    color: #666;
    background-color: #333;
    border-color: #444;
}
QTabWidget::pane {
    border: 1px solid #555;
}
QTabBar::tab {
    background-color: #3c3f41;
    border: 1px solid #555;
    padding: 4px 12px;
    color: #aaa;
}
QTabBar::tab:selected {
    background-color: #2b2b2b;
    color: #dcdcdc;
    border-bottom-color: #2b2b2b;
}
QTextEdit {
    background-color: #1e1e1e;
    border: 1px solid #555;
    color: #dcdcdc;
    padding: 6px;
}
QCheckBox {
    color: #dcdcdc;
    background: transparent;
}
QCheckBox::indicator {
    border: 1px solid #555;
    background-color: #3c3f41;
    width: 13px;
    height: 13px;
}
QCheckBox::indicator:checked {
    background-color: #4a9eff;
    border-color: #4a9eff;
}
QLabel {
    background: transparent;
    color: #dcdcdc;
}
QSplitter::handle {
    background-color: #444;
}
QScrollBar:vertical {
    background-color: #2b2b2b;
    width: 12px;
    border: none;
}
QScrollBar::handle:vertical {
    background-color: #555;
    border-radius: 6px;
    min-height: 20px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QMenuBar {
    background-color: #2b2b2b;
    color: #dcdcdc;
    border-bottom: 1px solid #444;
}
QMenuBar::item:selected {
    background-color: #3c3f41;
}
QMenu {
    background-color: #3c3f41;
    border: 1px solid #555;
    color: #dcdcdc;
}
QMenu::item:selected {
    background-color: #4a9eff;
    color: #000;
}
QMenu::indicator {
    width: 13px;
    height: 13px;
}
"""


class _NoWheelDoubleSpinBox(QDoubleSpinBox):
    """Avoid accidental parameter changes while scrolling the settings pane."""

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class SimulationWorker(QThread):
    """Runs a simulation scenario in a background thread."""

    log_signal = pyqtSignal(str)
    iter_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(object)
    error_signal = pyqtSignal(str)

    def __init__(self, scenario, config, method, test_path=None):
        super().__init__()
        self.scenario = scenario
        self.config = config
        self.method = method
        self.test_path = test_path

    def run(self):
        try:
            if self.scenario == "test":
                res = run_test_scenario(
                    self.test_path,
                    self.config,
                    method=self.method,
                    log_fn=self.log_signal.emit,
                    iter_log_fn=self.iter_signal.emit,
                )
            else:
                res = run_raceday_scenario(
                    self.config,
                    method=self.method,
                    log_fn=self.log_signal.emit,
                    iter_log_fn=self.iter_signal.emit,
                )
            self.finished_signal.emit(res)
        except Exception as e:
            self.error_signal.emit(
                _redact_error_message(str(e), self.config.solcast_api_key)
            )


# Main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FWXVI Strategy Testing Suite")
        self.setMinimumSize(1100, 750)

        self.config = SimConfig()
        self.worker = None
        self.last_result = None
        self.route = None
        self._dark_mode = False
        self._load_route_metadata()

        self._build_ui()
        self._apply_theme(dark=False)
        self._redraw_elevation_from_selection()

    # UI construction
    def _build_ui(self):
        self.menuBar().hide()

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self._build_config_group())
        left_layout.addWidget(self._build_scenario_group())
        left_layout.addWidget(self._build_run_group())
        left_layout.addStretch()

        self.settings_scroll = QScrollArea()
        self.settings_scroll.setObjectName("settingsScroll")
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.settings_scroll.setFrameShape(QFrame.NoFrame)
        self.settings_scroll.setWidget(left)

        right = QSplitter(Qt.Vertical)
        right.addWidget(self._build_plot_area())
        right.addWidget(self._build_log_area())
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.settings_scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([440, 660])

        root_layout.addWidget(splitter)

    # Config panel
    def _build_config_group(self) -> QGroupBox:
        grp = QGroupBox("Configuration")
        layout = QVBoxLayout(grp)
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setObjectName("settingsTabs")
        self.settings_tabs.addTab(self._build_run_settings_page(), "Run")
        self.settings_tabs.addTab(self._build_car_settings_page(), "Car")
        self.settings_tabs.addTab(self._build_solar_settings_page(), "Solar")
        layout.addWidget(self.settings_tabs)
        return grp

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
        if suffix:
            spin.setSuffix(suffix)
        if tooltip:
            spin.setToolTip(tooltip)
        return spin

    def _build_run_settings_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("runSettingsPage")
        form = QFormLayout(page)
        form.setVerticalSpacing(6)

        self.dt_edit = QLineEdit(str(self.config.dt))
        self.integration_dt_edit = QLineEdit(str(self.config.integration_dt))
        self.planner_speed_edit = QLineEdit(str(self.config.planner_speed_mps))
        self.tour_days_edit = QLineEdit(str(self.config.tour_max_days))
        form.addRow("Timestep (s):", self.dt_edit)
        form.addRow("Integration step (s):", self.integration_dt_edit)
        form.addRow("Tour speed (m/s):", self.planner_speed_edit)
        form.addRow("Tour days:", self.tour_days_edit)

        time_row = QHBoxLayout()
        self.start_time_combo = QComboBox()
        self.end_time_combo = QComboBox()
        self._populate_time_combo(self.start_time_combo, self.config.driving_start_time)
        self._populate_time_combo(self.end_time_combo, self.config.driving_end_time)
        time_row.addWidget(QLabel("Start:"))
        time_row.addWidget(self.start_time_combo)
        time_row.addSpacing(8)
        time_row.addWidget(QLabel("End:"))
        time_row.addWidget(self.end_time_combo)
        form.addRow("Driving window:", time_row)

        # Vmin / Vmax on one row
        v_row = QHBoxLayout()
        self.vmin_edit = QLineEdit(str(self.config.vmin))
        self.vmax_edit = QLineEdit(str(self.config.vmax))
        v_row.addWidget(QLabel("Min:"))
        v_row.addWidget(self.vmin_edit)
        v_row.addSpacing(8)
        v_row.addWidget(QLabel("Max:"))
        v_row.addWidget(self.vmax_edit)
        form.addRow("Speed (m/s):", v_row)

        # Max iterations / Min SOC on one row
        opt_row = QHBoxLayout()
        self.max_iter_edit = QLineEdit(str(self.config.max_iter))
        self.min_soc_edit = QLineEdit(str(self.config.min_soc))
        opt_row.addWidget(QLabel("Iter:"))
        opt_row.addWidget(self.max_iter_edit)
        opt_row.addSpacing(8)
        opt_row.addWidget(QLabel("Min SOC:"))
        opt_row.addWidget(self.min_soc_edit)
        form.addRow("Optimizer:", opt_row)

        self.loop_check = QCheckBox()
        self.loop_check.setChecked(self.config.enable_optional_loops)
        form.addRow("Optional loops:", self.loop_check)

        self.stationary_charging_check = QCheckBox()
        self.stationary_charging_check.setChecked(
            self.config.enable_stationary_charging
        )
        self.stationary_charging_check.setToolTip(
            "Apply solar charging during eligible holds and overnight stops"
        )
        form.addRow("Stationary charging:", self.stationary_charging_check)

        return page

    def _build_car_settings_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("carSettingsPage")
        form = QFormLayout(page)
        form.setVerticalSpacing(6)

        self.vehicle_mass_spin = self._parameter_spin(
            self.config.vehicle_mass_kg,
            minimum=1.0,
            maximum=5000.0,
            decimals=1,
            step=1.0,
            suffix=" kg",
            tooltip="Total race-ready vehicle mass, including driver",
        )
        form.addRow("Total mass:", self.vehicle_mass_spin)

        self.battery_capacity_spin = self._parameter_spin(
            self.config.battery_capacity_wh / 1000.0,
            minimum=0.001,
            maximum=100.0,
            decimals=4,
            step=0.1,
            suffix=" kWh",
            tooltip="Usable aggregate pack energy; converted internally to joules",
        )
        form.addRow("Battery capacity:", self.battery_capacity_spin)

        self.drag_coefficient_spin = self._parameter_spin(
            self.config.drag_coefficient,
            minimum=0.0,
            maximum=2.0,
            decimals=4,
            step=0.01,
            tooltip="Dimensionless aerodynamic drag coefficient (Cd)",
        )
        form.addRow("Drag coefficient:", self.drag_coefficient_spin)

        self.frontal_area_spin = self._parameter_spin(
            self.config.frontal_area_m2,
            minimum=0.0,
            maximum=20.0,
            decimals=3,
            step=0.01,
            suffix=" m²",
            tooltip="Vehicle frontal area used by aerodynamic drag",
        )
        form.addRow("Frontal area:", self.frontal_area_spin)

        self.rolling_resistance_spin = self._parameter_spin(
            self.config.rolling_resistance_coefficient,
            minimum=0.0,
            maximum=0.1,
            decimals=5,
            step=0.0001,
            tooltip="Dimensionless tire rolling-resistance coefficient (Crr)",
        )
        form.addRow("Rolling resistance:", self.rolling_resistance_spin)

        self.drivetrain_efficiency_spin = self._parameter_spin(
            self.config.drivetrain_efficiency * 100.0,
            minimum=0.01,
            maximum=100.0,
            decimals=2,
            step=0.5,
            suffix=" %",
            tooltip="Battery-to-wheel efficiency while driving",
        )
        form.addRow("Drive efficiency:", self.drivetrain_efficiency_spin)

        self.regenerative_efficiency_spin = self._parameter_spin(
            self.config.regenerative_efficiency * 100.0,
            minimum=0.0,
            maximum=100.0,
            decimals=2,
            step=0.5,
            suffix=" %",
            tooltip="Wheel-to-battery recovery efficiency on descents",
        )
        form.addRow("Regen efficiency:", self.regenerative_efficiency_spin)

        self.auxiliary_power_spin = self._parameter_spin(
            self.config.auxiliary_power_w,
            minimum=0.0,
            maximum=10_000.0,
            decimals=1,
            step=10.0,
            suffix=" W",
            tooltip="Constant electrical load from telemetry, controls, and accessories",
        )
        form.addRow("Auxiliary load:", self.auxiliary_power_spin)

        self.air_density_spin = self._parameter_spin(
            self.config.air_density_kg_m3,
            minimum=0.0,
            maximum=5.0,
            decimals=3,
            step=0.01,
            suffix=" kg/m³",
            tooltip="Air density used by aerodynamic drag; an advanced environment input",
        )
        form.addRow("Air density:", self.air_density_spin)

        return page

    def _build_solar_settings_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("solarSettingsPage")
        form = QFormLayout(page)
        form.setVerticalSpacing(6)

        self.solar_array_area_spin = self._parameter_spin(
            self.config.solar_array_area_m2,
            minimum=0.0,
            maximum=20.0,
            decimals=3,
            step=0.1,
            suffix=" m²",
            tooltip="Active solar-cell area receiving the configured irradiance",
        )
        form.addRow("Array area:", self.solar_array_area_spin)

        self.panel_efficiency_spin = self._parameter_spin(
            self.config.panel_efficiency * 100.0,
            minimum=0.0,
            maximum=100.0,
            decimals=2,
            step=0.1,
            suffix=" %",
            tooltip="Array conversion efficiency from GHI to electrical power",
        )
        form.addRow("Panel efficiency:", self.panel_efficiency_spin)

        self.solcast_check = QCheckBox()
        self.solcast_check.setChecked(self.config.use_solcast)
        self.solcast_check.setToolTip(
            "Fetch one frozen live forecast snapshot before optimization"
        )
        form.addRow("Live Solcast:", self.solcast_check)

        forecast_row = QHBoxLayout()
        self.race_date_edit = QLineEdit(self.config.race_start_date)
        self.race_date_edit.setPlaceholderText("YYYY-MM-DD")
        self.race_timezone_edit = QLineEdit(self.config.race_timezone)
        self.race_timezone_edit.setPlaceholderText("America/Chicago")
        forecast_row.addWidget(self.race_date_edit)
        forecast_row.addWidget(self.race_timezone_edit)
        form.addRow("Race date / timezone:", forecast_row)

        sampling_row = QHBoxLayout()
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
        sampling_row.addWidget(self.solcast_period_combo)
        sampling_row.addWidget(QLabel("km:"))
        sampling_row.addWidget(self.solcast_spacing_edit)
        sampling_row.addWidget(QLabel("cap:"))
        sampling_row.addWidget(self.solcast_request_limit_edit)
        form.addRow("Solcast sampling:", sampling_row)

        key_row = QHBoxLayout()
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
        key_row.addWidget(self.solcast_key_edit, 1)
        key_row.addWidget(self.save_key_btn)
        form.addRow("Solcast key:", key_row)

        return page

    # Scenario panel
    def _build_scenario_group(self) -> QGroupBox:
        grp = QGroupBox("Scenario")
        layout = QVBoxLayout(grp)

        self.scenario_tabs = QTabWidget()

        test_tab = QWidget()
        test_layout = QVBoxLayout(test_tab)
        self.test_file_combo = QComboBox()
        self._populate_test_files()
        test_layout.addWidget(QLabel("Test file:"))
        test_layout.addWidget(self.test_file_combo)
        test_layout.addStretch()
        self.scenario_tabs.addTab(test_tab, "Test (CSV/YAML)")

        race_tab = QWidget()
        race_layout = QVBoxLayout(race_tab)
        self.route_mode_combo = QComboBox()
        self.route_mode_combo.addItem("Full tour plan", "tour")
        self.route_mode_combo.addItem("Single base segment", "segment")
        self.route_mode_combo.addItem("Adjacent stop-to-stop range", "stops")
        self.route_mode_combo.currentIndexChanged.connect(
            self._on_route_selection_changed
        )

        self.segment_combo = QComboBox()
        self._populate_route_segments()
        self.segment_combo.currentIndexChanged.connect(self._on_route_selection_changed)

        self.start_stop_combo = QComboBox()
        self.end_stop_combo = QComboBox()
        self._populate_route_stops()
        self.start_stop_combo.currentIndexChanged.connect(
            self._on_route_selection_changed
        )
        self.end_stop_combo.currentIndexChanged.connect(
            self._on_route_selection_changed
        )

        race_layout.addWidget(QLabel("Route selection:"))
        race_layout.addWidget(self.route_mode_combo)
        race_layout.addWidget(QLabel("Base segment:"))
        race_layout.addWidget(self.segment_combo)
        race_layout.addWidget(QLabel("Start stop:"))
        race_layout.addWidget(self.start_stop_combo)
        race_layout.addWidget(QLabel("End stop:"))
        race_layout.addWidget(self.end_stop_combo)
        race_layout.addStretch()
        self.scenario_tabs.addTab(race_tab, "Race Day (GPX)")

        layout.addWidget(self.scenario_tabs)

        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Method:"))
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
        self.scenario_tabs.currentChanged.connect(self._update_method_availability)
        self._update_method_availability()
        method_row.addWidget(self.method_combo)
        layout.addLayout(method_row)

        return grp

    # Run button
    def _build_run_group(self) -> QGroupBox:
        grp = QGroupBox("Actions")
        layout = QVBoxLayout(grp)

        btn_row = QHBoxLayout()

        self.run_btn = QPushButton("Run Optimization")
        self.run_btn.setMinimumHeight(36)
        self.run_btn.clicked.connect(self._on_run)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setMinimumHeight(36)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet(
            "QPushButton:enabled { color: #c0392b; font-weight: bold; }"
        )
        self.stop_btn.clicked.connect(self._on_stop)

        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.stop_btn)
        layout.addLayout(btn_row)

        self.iter_label = QLabel("")
        self.iter_label.setAlignment(Qt.AlignCenter)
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

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar.addWidget(spacer)

        self.theme_btn = QToolButton()
        self.theme_btn.setText("☽")
        self.theme_btn.setToolTip("Switch to dark mode")
        self.theme_btn.setAutoRaise(True)
        self.theme_btn.setFont(QFont("Segoe UI", 14))
        self.theme_btn.setFixedSize(40, 40)
        self.theme_btn.clicked.connect(self._toggle_theme)
        self.toolbar.addWidget(self.theme_btn)

        profile_layout.addWidget(self.toolbar)
        profile_layout.addWidget(self.canvas)
        self.plot_tabs.addTab(profile_tab, "Strategy")

        elevation_tab = QWidget()
        elevation_layout = QVBoxLayout(elevation_tab)
        elevation_layout.setContentsMargins(0, 0, 0, 0)
        self.elevation_figure = Figure(figsize=(9, 6))
        self.elevation_canvas = FigureCanvas(self.elevation_figure)
        self.elevation_toolbar = NavigationToolbar(self.elevation_canvas, elevation_tab)
        elevation_layout.addWidget(self.elevation_toolbar)
        elevation_layout.addWidget(self.elevation_canvas)
        self.plot_tabs.addTab(elevation_tab, "Elevation")

        layout.addWidget(self.plot_tabs)
        return container

    # Log area (Results / Iterations)
    def _build_log_area(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        self.log_tabs = QTabWidget()

        log_font = QFont("Consolas", 9)
        log_style = "QTextEdit { padding: 6px; }"

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(log_font)
        self.results_text.setStyleSheet(log_style)
        self.log_tabs.addTab(self.results_text, "Results")

        self.iter_text = QTextEdit()
        self.iter_text.setReadOnly(True)
        self.iter_text.setFont(log_font)
        self.iter_text.setStyleSheet(log_style)
        self.log_tabs.addTab(self.iter_text, "Iterations")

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

    def _populate_route_segments(self):
        if self.route is None:
            self.segment_combo.addItem(
                f"Route load failed: {getattr(self, '_route_load_error', 'unknown error')}",
                None,
            )
            return
        for segment_id, label in self.route.segment_labels():
            self.segment_combo.addItem(label, segment_id)
        idx = self.segment_combo.findData(self.config.selected_segment_id)
        if idx >= 0:
            self.segment_combo.setCurrentIndex(idx)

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
        candidate.planner_speed_mps = float(self.planner_speed_edit.text())
        candidate.tour_max_days = int(self.tour_days_edit.text())
        candidate.driving_start_time = self.start_time_combo.currentData()
        candidate.driving_end_time = self.end_time_combo.currentData()
        candidate.sync_horizon_to_driving_window()
        candidate.vmin = float(self.vmin_edit.text())
        candidate.vmax = float(self.vmax_edit.text())
        candidate.max_iter = int(self.max_iter_edit.text())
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
        candidate.selected_segment_id = (
            self.segment_combo.currentData() or candidate.selected_segment_id
        )
        candidate.selected_start_stop_id = (
            self.start_stop_combo.currentData() or candidate.selected_start_stop_id
        )
        candidate.selected_end_stop_id = (
            self.end_stop_combo.currentData() or candidate.selected_end_stop_id
        )
        candidate.validate()
        self.config = candidate

        if entered_key:
            # setText clears QLineEdit's undo history; clear() leaves secrets
            # recoverable through Undo on some Qt versions.
            self.solcast_key_edit.setText("")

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
        size = self.toolbar.iconSize()
        for action in self.toolbar.actions():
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
                painter.fillRect(result.rect(), QColor("#dcdcdc"))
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
        app.setStyleSheet(_DARK_QSS if dark else "")

        colors = _DARK_PLOT if dark else _LIGHT_PLOT
        self.iter_label.setStyleSheet(colors["iter_label"])

        # Title bar
        self._set_titlebar_dark(dark)

        # Theme toggle button
        if dark:
            self.theme_btn.setText("☼")
            self.theme_btn.setToolTip("Switch to light mode")
        else:
            self.theme_btn.setText("☽")
            self.theme_btn.setToolTip("Switch to dark mode")

        # Matplotlib toolbar icons
        self._invert_toolbar_icons(dark)

        # Always update figure background (even before a result is drawn)
        self.figure.patch.set_facecolor(colors["fig_bg"])
        self.elevation_figure.patch.set_facecolor(colors["fig_bg"])
        self.canvas.setStyleSheet(f"background-color: {colors['fig_bg']};")
        self.elevation_canvas.setStyleSheet(f"background-color: {colors['fig_bg']};")
        self.canvas.draw()
        self.elevation_canvas.draw()

        if self.last_result is not None:
            self._redraw_plots(self.last_result)
        self._redraw_elevation_from_selection()

    def _set_running(self, running: bool):
        self.run_btn.setEnabled(not running)
        self.run_btn.setText("Running..." if running else "Run Optimization")
        self.stop_btn.setEnabled(running)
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
        colors = _DARK_PLOT if self._dark_mode else _LIGHT_PLOT

        dist_km = res.traces["distance_m"] / 1000
        soc_wh = wh_from_joules(res.traces["Ebat_J"])
        battery_capacity_J = res.traces.get("battery_capacity_J")
        if battery_capacity_J is None:
            battery_capacity_J = self.config.vehicle_params().bat_max_energy
        bat_max_wh = wh_from_joules(float(battery_capacity_J))

        v = res.traces["v"]
        n = min(len(dist_km), len(v), len(soc_wh))
        dist_km = dist_km[:n]
        v = v[:n]
        soc_wh = soc_wh[:n]
        dist_km, v, soc_wh, loop_spans = self._append_loop_plot_points(
            res, dist_km, v, soc_wh
        )

        self.figure.clear()
        self.figure.patch.set_facecolor(colors["fig_bg"])

        ax1 = self.figure.add_subplot(2, 1, 1)
        ax1.set_facecolor(colors["ax_bg"])
        ax1.set_title("Optimized Velocity Profile", color=colors["text"])
        self._draw_loop_spans(ax1, loop_spans)
        ax1.step(dist_km, v, where="post", linewidth=1.5, color=colors["speed_line"])
        ax1.plot(dist_km, v, "o", markersize=4, color=colors["speed_line"])
        ax1.set_ylabel("Speed (m/s)", color=colors["text"])
        ax1.tick_params(colors=colors["text"])
        ax1.grid(True, alpha=0.3, color=colors["grid"])
        for spine in ax1.spines.values():
            spine.set_edgecolor(colors["grid"])

        ax2 = self.figure.add_subplot(2, 1, 2, sharex=ax1)
        ax2.set_facecolor(colors["ax_bg"])
        ax2.set_title("Battery Energy", color=colors["text"])
        self._draw_loop_spans(ax2, loop_spans)
        ax2.plot(
            dist_km,
            soc_wh,
            marker="o",
            markersize=4,
            label="Remaining energy",
            color=colors["soc_line"],
        )
        threshold_wh = self.config.min_soc * bat_max_wh
        ax2.axhline(
            y=threshold_wh,
            color=colors["threshold"],
            linestyle="--",
            linewidth=1.5,
            label=f"{self.config.min_soc * 100:.0f}% minimum",
        )
        handles, labels = ax2.get_legend_handles_labels()
        if any(span["kind"] == "regular" for span in loop_spans):
            handles.append(
                Patch(facecolor="#f4a261", alpha=0.25, label="Optional loop")
            )
        if any(span["kind"] == "extended" for span in loop_spans):
            handles.append(
                Patch(facecolor="#ffd166", alpha=0.35, label="Extended loop")
            )
        ax2.legend(
            handles=handles, facecolor=colors["ax_bg"], labelcolor=colors["text"]
        )
        ax2.set_ylabel("Battery (Wh)", color=colors["text"])
        ax2.set_xlabel("Distance (km)", color=colors["text"])
        ax2.tick_params(colors=colors["text"])
        ax2.grid(True, alpha=0.3, color=colors["grid"])
        for spine in ax2.spines.values():
            spine.set_edgecolor(colors["grid"])

        self.figure.tight_layout()
        self.canvas.draw()

    def _append_loop_plot_points(self, res, dist_km, v, soc_wh):
        strategy = res.traces.get("loop_strategy")
        if strategy is None or not strategy.actions:
            return dist_km, v, soc_wh, []

        dist_values = list(dist_km)
        v_values = list(v)
        soc_values = list(soc_wh)
        loop_spans = []
        current_km = float(dist_values[-1]) if dist_values else 0.0
        current_soc = float(soc_values[-1]) if soc_values else 0.0
        previous_speed = float(v_values[-1]) if v_values else 0.0

        for action in strategy.actions:
            start_km = current_km
            end_km = start_km + action.distance_m / 1000.0
            current_km = end_km
            current_soc = float(wh_from_joules(action.final_soc_J))
            dist_values.extend([start_km, end_km])
            v_values.extend([action.speed_mps, action.speed_mps])
            soc_values.extend(
                [soc_values[-1] if soc_values else current_soc, current_soc]
            )
            loop_spans.append(
                {
                    "start_km": start_km,
                    "end_km": end_km,
                    "kind": action.loop_kind,
                    "name": action.loop_name,
                }
            )
            previous_speed = action.speed_mps

        if v_values:
            v_values[-1] = previous_speed
        return (
            np.asarray(dist_values, dtype=float),
            np.asarray(v_values, dtype=float),
            np.asarray(soc_values, dtype=float),
            loop_spans,
        )

    def _draw_loop_spans(self, ax, loop_spans):
        for span in loop_spans:
            color = "#ffd166" if span["kind"] == "extended" else "#f4a261"
            alpha = 0.35 if span["kind"] == "extended" else 0.25
            ax.axvspan(
                span["start_km"], span["end_km"], color=color, alpha=alpha, zorder=0
            )

    def _on_route_selection_changed(self):
        self._update_method_availability()
        if hasattr(self, "route_mode_combo"):
            self._redraw_elevation_from_selection()

    def _update_method_availability(self):
        """Make clear that full-tour planning uses its dedicated planner."""
        if not hasattr(self, "method_combo"):
            return
        full_tour = (
            self.scenario_tabs.currentIndex() == 1
            and self.route_mode_combo.currentData() == "tour"
        )
        self.method_combo.setEnabled(not full_tour)
        if full_tour:
            self.method_combo.setToolTip(
                "Full Tour Plan uses the dedicated multi-day tour and loop planner. "
                "Choose a segment or stop range to use a numerical optimizer."
            )
        else:
            self.method_combo.setToolTip(self._optimizer_tooltip)

    def _current_route_slice(self):
        if self.route is None:
            return None
        mode = self.route_mode_combo.currentData()
        if mode == "tour":
            return self.route.route_slice(
                self.route.stops[0].id, self.route.stops[-1].id
            )
        if mode == "stops":
            start_id = self.start_stop_combo.currentData()
            end_id = self.end_stop_combo.currentData()
            if start_id is None or end_id is None:
                return None
            return self.route.route_slice(start_id, end_id)
        segment_id = self.segment_combo.currentData()
        if segment_id is None:
            return None
        return self.route.segment_slice(segment_id)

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
            return

        method = self.method_combo.currentData()

        is_test = self.scenario_tabs.currentIndex() == 0
        test_path = self.test_file_combo.currentData() if is_test else None

        self._set_running(True)
        self.results_text.clear()
        self.iter_text.clear()
        self.log_tabs.setCurrentIndex(1)

        self.worker = SimulationWorker(
            scenario="test" if is_test else "raceday",
            config=self.config,
            method=method,
            test_path=test_path,
        )
        self.worker.log_signal.connect(self._log)
        self.worker.iter_signal.connect(self._iter_log)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.error_signal.connect(self._on_error)
        self.worker.start()

    def _on_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.terminate()
            self.worker.wait()
            self._log("Optimization stopped by user.")
        self._set_running(False)

    def _on_finished(self, res):
        self._set_running(False)
        self.last_result = res
        self.log_tabs.setCurrentIndex(0)

        if res is None:
            self._log("No result returned.")
            return

        self._redraw_plots(res)

    def _on_error(self, msg):
        self._set_running(False)
        self._log(f"ERROR: {msg}")


# Entry point
def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

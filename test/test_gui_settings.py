import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QLineEdit,
    QMessageBox,
    QToolButton,
)

from simulation import gui
from simulation.loop_strategy import LoopAction, LoopStrategyResult


@pytest.fixture(autouse=True)
def isolated_gui_settings(tmp_path, monkeypatch):
    """Keep per-user QSettings deterministic and private to each GUI test."""
    settings = QSettings(str(tmp_path / "fwxvi-test.ini"), QSettings.IniFormat)
    settings.clear()
    monkeypatch.setattr(gui, "_application_settings", lambda: settings)
    yield settings
    settings.clear()


def test_solcast_key_field_is_masked_and_saves_to_credential_store(monkeypatch):
    app = QApplication.instance() or QApplication([])
    saved = []
    monkeypatch.setattr(gui, "save_solcast_api_key", saved.append)
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)

    window = gui.MainWindow()
    window.solcast_key_edit.setText("replacement-key")

    assert window.solcast_key_edit.echoMode() == QLineEdit.Password
    window._save_api_key()
    assert saved == ["replacement-key"]
    assert window.config.solcast_api_key == "replacement-key"
    assert window.solcast_key_edit.text() == ""
    window.solcast_key_edit.undo()
    assert window.solcast_key_edit.text() == ""

    window.close()
    app.processEvents()


def test_gui_applies_live_forecast_calendar_and_sampling_settings():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    window.race_date_edit.setText("2026-07-21")
    window.race_timezone_edit.setText("America/Chicago")
    window.solcast_period_combo.setCurrentIndex(
        window.solcast_period_combo.findData(15)
    )
    window.solcast_spacing_edit.setText("125")
    window.solcast_request_limit_edit.setText("24")
    window._apply_config()

    assert window.config.race_start_date == "2026-07-21"
    assert window.config.race_timezone == "America/Chicago"
    assert window.config.solcast_period_minutes == 15
    assert window.config.solcast_route_spacing_m == 125_000.0
    assert window.config.solcast_max_requests == 24

    window.close()
    app.processEvents()


def test_gui_error_redaction_removes_active_key_and_authorization_values():
    message = (
        "failure sentinel-key Authorization: Bearer leaked "
        "https://example.invalid/?api_key=query-secret"
    )

    sanitized = gui._redact_error_message(message, "sentinel-key")

    assert "sentinel-key" not in sanitized
    assert "leaked" not in sanitized
    assert "query-secret" not in sanitized
    assert sanitized.count("<redacted>") == 3


def test_gui_exposes_every_supported_optimizer():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    methods = {
        window.method_combo.itemData(index)
        for index in range(window.method_combo.count())
    }

    assert methods == {
        "feasible_completion",
        "SLSQP",
        "COBYLA",
        "differential_evolution",
        "exhaustive",
    }

    window.close()
    app.processEvents()


def test_gui_exposes_only_control_and_coordinate_route_modes():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    window.scenario_tabs.setCurrentIndex(1)
    modes = {
        window.route_mode_combo.itemData(index)
        for index in range(window.route_mode_combo.count())
    }
    assert modes == {"stops", "coordinates"}
    assert window.method_combo.isEnabled()

    window.route_mode_combo.setCurrentIndex(
        window.route_mode_combo.findData("coordinates")
    )
    assert not window.coordinate_fields_widget.isHidden()
    assert window.stop_fields_widget.isHidden()
    assert window.method_combo.isEnabled()

    window.close()
    app.processEvents()


def test_gui_applies_gps_points_and_starting_soc():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    window.route_mode_combo.setCurrentIndex(
        window.route_mode_combo.findData("coordinates")
    )
    window.start_latitude_edit.setText("44.9760315")
    window.start_longitude_edit.setText("-93.2339528")
    window.end_latitude_edit.setText("43.852118")
    window.end_longitude_edit.setText("-91.265937")
    window.initial_soc_edit.setText("0.73")
    window._apply_config()

    assert window.config.route_selection_mode == "coordinates"
    assert window.config.selected_start_latitude == 44.9760315
    assert window.config.selected_end_longitude == -91.265937
    assert window.config.initial_soc == 0.73

    window.close()
    app.processEvents()


def test_gui_presents_and_converts_speed_limits_in_kmh():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    assert float(window.vmin_edit.text()) == pytest.approx(window.config.vmin * 3.6)
    assert float(window.vmax_edit.text()) == pytest.approx(
        window.config.vmax * 3.6, abs=0.001
    )

    window.vmin_edit.setText("40")
    window.vmax_edit.setText("100")
    window._apply_config()

    assert window.config.vmin == pytest.approx(40.0 / 3.6)
    assert window.config.vmax == pytest.approx(100.0 / 3.6)

    window.close()
    app.processEvents()


def test_parameter_fields_have_explicit_step_buttons_and_clear_option_cards():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    assert window.vehicle_mass_spin.buttonSymbols() == QAbstractSpinBox.NoButtons
    mass_control = window.vehicle_mass_spin.parentWidget()
    decrement = mass_control.findChild(QToolButton, "stepDownButton")
    increment = mass_control.findChild(QToolButton, "stepUpButton")
    assert decrement is not None
    assert increment is not None

    starting_mass = window.vehicle_mass_spin.value()
    increment.click()
    assert window.vehicle_mass_spin.value() == pytest.approx(starting_mass + 1.0)
    decrement.click()
    assert window.vehicle_mass_spin.value() == pytest.approx(starting_mass)

    option_checks = window.findChildren(QCheckBox, "optionCheck")
    assert {check.text() for check in option_checks} >= {
        "Include optional loops",
        "Charge during eligible stops",
        "Use live Solcast forecast",
        "No endpoint — estimate maximum route progress",
    }

    window.close()
    app.processEvents()


def test_all_vehicle_parameters_persist_across_application_restarts():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()
    edited_values = {
        "vehicle_mass_spin": 412.0,
        "battery_capacity_spin": 6.4,
        "drag_coefficient_spin": 0.17,
        "frontal_area_spin": 0.88,
        "rolling_resistance_spin": 0.0042,
        "drivetrain_efficiency_spin": 94.0,
        "regenerative_efficiency_spin": 71.0,
        "auxiliary_power_spin": 63.0,
        "air_density_spin": 1.18,
        "solar_array_area_spin": 5.8,
        "panel_efficiency_spin": 25.0,
    }
    for attribute, value in edited_values.items():
        getattr(window, attribute).setValue(value)
    window.close()
    app.processEvents()

    restored = gui.MainWindow()
    for attribute, value in edited_values.items():
        assert getattr(restored, attribute).value() == pytest.approx(value)
    assert set(gui._VEHICLE_SETTING_FIELDS) == {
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
    }

    restored.close()
    app.processEvents()


def test_constant_speed_check_switches_between_flat_and_gps_drives():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    window.scenario_tabs.setCurrentIndex(window.constant_drive_tab_index)
    assert window.constant_speed_value_label.text().endswith("km/h")
    assert not window.constant_flat_fields_widget.isHidden()
    assert window.constant_gps_fields_widget.isHidden()
    assert window.constant_irradiance_source_combo.currentData() == "constant"
    assert not window.constant_irradiance_fields_widget.isHidden()
    assert window.constant_solcast_hint.isHidden()
    solcast_index = window.constant_irradiance_source_combo.findData("solcast")
    assert (
        not window.constant_irradiance_source_combo.model()
        .item(solcast_index)
        .isEnabled()
    )
    assert not window.method_combo.isEnabled()
    assert window.run_btn.text() == "Run speed check"

    window.constant_speed_slider.setValue(82)
    window.constant_irradiance_spin.setValue(650.0)
    assert window.constant_speed_value_label.text() == "82 km/h"
    flat_settings = window._constant_drive_settings()
    assert flat_settings["constant_irradiance_w_m2"] == 650.0
    assert flat_settings["irradiance_source"] == "constant"

    window.constant_drive_mode_combo.setCurrentIndex(
        window.constant_drive_mode_combo.findData("gps")
    )
    assert window.constant_flat_fields_widget.isHidden()
    assert not window.constant_gps_fields_widget.isHidden()
    assert (
        window.constant_irradiance_source_combo.model().item(solcast_index).isEnabled()
    )
    window.constant_irradiance_source_combo.setCurrentIndex(solcast_index)
    assert window.constant_irradiance_fields_widget.isHidden()
    assert not window.constant_solcast_hint.isHidden()
    assert window._constant_drive_settings()["irradiance_source"] == "solcast"
    route_slice = window._current_route_slice()
    assert route_slice is not None
    assert route_slice.total_distance_m > 0.0

    window.constant_drive_mode_combo.setCurrentIndex(
        window.constant_drive_mode_combo.findData("flat")
    )
    assert window.constant_irradiance_source_combo.currentData() == "constant"

    window.close()
    app.processEvents()


def test_no_endpoint_mode_hides_only_end_fields_and_uses_stage_boundary():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    window.no_endpoint_check.setChecked(True)
    route_slice = window._current_route_slice()

    assert window.config.open_ended_route is False
    assert window.end_stop_combo.isHidden()
    assert not window.start_stop_combo.isHidden()
    assert not window.open_ended_hint.isHidden()
    assert route_slice.end_stop_id == "edwardsville-il"

    window.route_mode_combo.setCurrentIndex(
        window.route_mode_combo.findData("coordinates")
    )
    assert not window.start_latitude_edit.isHidden()
    assert not window.start_longitude_edit.isHidden()
    assert window.end_latitude_edit.isHidden()
    assert window.end_longitude_edit.isHidden()

    # Hidden endpoint text must not block a range run.
    window.end_latitude_edit.setText("not required")
    window.end_longitude_edit.setText("not required")
    window._apply_config()
    assert window.config.open_ended_route is True

    window.close()
    app.processEvents()


def test_route_map_starts_with_selected_route_elevation():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    speed_index = window.map_metric_combo.findData("speed")
    speed_item = window.map_metric_combo.model().item(speed_index)

    assert window.map_metric_combo.currentData() == "elevation"
    assert not speed_item.isEnabled()
    assert window.map_route_collection is not None
    assert np.isfinite(window.map_route_collection.get_array()).all()
    assert "route run" in window.map_status_label.text().lower()
    map_position = window.map_figure.axes[0].get_position()
    map_center = (map_position.x0 + map_position.x1) / 2.0
    assert map_center == pytest.approx(0.5, abs=0.03)

    window.close()
    app.processEvents()


def test_driver_timeline_uses_clock_kmh_and_separates_loop_holds():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()
    start_clock_s = 9 * 3600.0
    action = LoopAction(
        loop_id="A",
        loop_name="Loop A",
        loop_kind="regular",
        distance_m=1_000.0,
        duration_s=60.0,
        hold_s=30.0,
        speed_mps=15.0,
        drive_final_soc_J=750.0,
        final_soc_J=800.0,
    )
    result = SimpleNamespace(
        traces={
            "clock_s": np.asarray(
                [start_clock_s, start_clock_s + 60.0, start_clock_s + 120.0]
            ),
            "v": np.asarray([10.0, 20.0]),
            "Ebat_J": np.asarray([1_000.0, 900.0, 800.0]),
            "battery_capacity_J": 1_000.0,
            "loop_start_clock_s": start_clock_s + 180.0,
            "loop_start_soc_J": 850.0,
            "loop_strategy": LoopStrategyResult(
                actions=[action],
                official_distance_m=1_000.0,
                elapsed_s=90.0,
                final_soc_J=800.0,
                rejected_reasons=[],
            ),
        }
    )

    timeline = window._driver_timeline(result)

    assert np.allclose(
        timeline["speed_clock_s"],
        start_clock_s + np.asarray([0.0, 60.0, 120.0, 180.0, 240.0, 270.0]),
    )
    assert np.allclose(timeline["speed_kmh"], [36.0, 72.0, 0.0, 54.0, 0.0, 0.0])
    assert np.allclose(
        timeline["battery_soc_pct"], [100.0, 90.0, 80.0, 85.0, 75.0, 80.0]
    )
    assert len(timeline["loop_spans"]) == 1
    assert len(timeline["hold_spans"]) == 2

    window._redraw_plots(result)
    speed_axis, battery_axis = window.figure.axes
    assert speed_axis.get_ylabel() == "Speed (km/h)"
    assert battery_axis.get_ylabel() == "Battery SOC (%)"
    assert battery_axis.get_xlabel() == "Race time"
    assert battery_axis.xaxis.get_major_formatter()(start_clock_s, 0) == "09:00"

    window.close()
    app.processEvents()


def test_driver_timeline_inserts_mandatory_checkpoint_hold():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()
    start_clock_s = 9 * 3600.0
    result = SimpleNamespace(
        traces={
            "clock_s": start_clock_s + np.asarray([0.0, 60.0, 120.0]),
            "distance_m": np.asarray([0.0, 1_000.0, 2_000.0]),
            "v": np.asarray([10.0, 20.0]),
            "Ebat_J": np.asarray([1_000.0, 900.0, 800.0]),
            "battery_capacity_J": 1_000.0,
            "intermediate_hold_events": [
                {
                    "name": "Checkpoint",
                    "distance_m": 1_000.0,
                    "start_clock_s": start_clock_s + 60.0,
                    "duration_s": 30.0,
                    "start_soc_J": 900.0,
                    "end_soc_J": 950.0,
                }
            ],
        }
    )

    timeline = window._driver_timeline(result)

    assert np.allclose(
        timeline["speed_clock_s"],
        start_clock_s + np.asarray([0.0, 60.0, 90.0, 150.0]),
    )
    assert np.allclose(timeline["speed_kmh"], [36.0, 0.0, 72.0, 72.0])
    assert np.allclose(
        timeline["battery_clock_s"],
        start_clock_s + np.asarray([0.0, 60.0, 90.0, 150.0]),
    )
    assert np.allclose(timeline["battery_soc_pct"], [100.0, 90.0, 95.0, 80.0])
    assert len(timeline["hold_spans"]) == 1
    assert timeline["hold_spans"][0]["kind"] == "checkpoint"

    window.close()
    app.processEvents()


def test_matching_route_result_unlocks_speed_map_and_route_change_invalidates_it():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()
    route_slice = window._current_route_slice()
    distance_m = np.linspace(0.0, route_slice.total_distance_m, 4)
    window.last_result = SimpleNamespace(
        traces={
            "route_label": route_slice.label,
            "route_distance_m": route_slice.distance_m,
            "distance_m": distance_m,
            "v": np.asarray([10.0, 15.0, 20.0, 12.0]),
        }
    )

    assert window._update_map_metric_availability()
    speed_index = window.map_metric_combo.findData("speed")
    assert window.map_metric_combo.model().item(speed_index).isEnabled()

    window.map_metric_combo.setCurrentIndex(speed_index)
    mapped_speed_kmh = window.map_route_collection.get_array()
    assert window.map_metric_combo.currentData() == "speed"
    assert np.ptp(mapped_speed_kmh) > 10.0
    assert mapped_speed_kmh.min() >= 36.0
    assert mapped_speed_kmh.max() <= 72.0

    window.end_stop_combo.setCurrentIndex(window.end_stop_combo.currentIndex() + 1)

    assert window.map_metric_combo.currentData() == "elevation"
    assert not window.map_metric_combo.model().item(speed_index).isEnabled()

    window.close()
    app.processEvents()

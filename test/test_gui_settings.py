import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication, QLineEdit, QMessageBox

from simulation import gui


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


def test_gui_disables_numerical_method_for_dedicated_full_tour_planner():
    app = QApplication.instance() or QApplication([])
    window = gui.MainWindow()

    window.scenario_tabs.setCurrentIndex(1)
    assert window.route_mode_combo.currentData() == "tour"
    assert not window.method_combo.isEnabled()

    window.route_mode_combo.setCurrentIndex(
        window.route_mode_combo.findData("segment")
    )
    assert window.method_combo.isEnabled()

    window.close()
    app.processEvents()

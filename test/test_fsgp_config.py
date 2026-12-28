import dataclasses

import pytest

from fsgp.config import (
    FSGP_2027_DIR,
    TrackSettings,
    load_car_params,
    load_event_rules,
    load_track_settings,
    reference_car,
)
from fsgp.track import Track


def test_reference_car_derived_coefficients():
    car = reference_car()
    assert car.c0_n == pytest.approx(14.715)
    assert car.c1_n_per_mps == 0.0
    assert car.c2_n_per_mps2 == pytest.approx(0.072)
    assert car.round_trip_efficiency == pytest.approx(0.8208)


def test_car_params_are_frozen_and_validated():
    car = reference_car()
    with pytest.raises(dataclasses.FrozenInstanceError):
        car.mass_kg = 1.0
    with pytest.raises(ValueError):
        reference_car(drive_efficiency=1.2)
    with pytest.raises(ValueError):
        reference_car(mass_kg=0.0)
    with pytest.raises(ValueError):
        reference_car(regen_force_max_n=-1.0)
    assert reference_car(regen_efficiency=0.0).regen_efficiency == 0.0


def test_event_rules_yaml_loads():
    assert load_event_rules().name == "FSGP 2027"


def test_car_and_track_yaml_load():
    assert load_car_params() == reference_car()
    settings = load_track_settings()
    assert isinstance(settings, TrackSettings)
    assert settings.geometry_file is None
    assert settings.cell_length_m == 10.0
    assert settings.closed is True


def test_geometry_file_is_relative_to_the_yaml_file(tmp_path):
    (tmp_path / "line.csv").write_text("distance_m,elevation_m\n0,1\n50,2\n100,1\n")
    path = tmp_path / "track.yaml"
    path.write_text("name: X\ngeometry_file: line.csv\n", encoding="utf-8")
    assert Track.from_settings(load_track_settings(path)).length_m == 100.0


def test_yaml_loader_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "rules.yaml"
    bad.write_text("name: X\nbogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_event_rules(bad)


def test_unquoted_clock_times_load_as_clock_times(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(
        "name: X\n"
        "track_open_s: 09:00\n"
        "track_close_s: '17:00'\n"
        "charging_windows_s: [[07:00, 09:00], [17:00, 19:30]]\n"
        "driver_change_min_s: 90\n",
        encoding="utf-8",
    )
    rules = load_event_rules(path)
    assert rules.track_open_s == 9 * 3600.0
    assert rules.track_close_s == 17 * 3600.0
    assert rules.charging_windows_s == (
        (7 * 3600.0, 9 * 3600.0),
        (17 * 3600.0, 19.5 * 3600.0),
    )
    assert rules.driver_change_min_s == 90.0


@pytest.mark.parametrize(
    "load, text, field",
    [
        (load_track_settings, "closed: 'false'", "closed"),
        (load_track_settings, "closed: 1", "closed"),
        (load_track_settings, "speed_limit_mps: '15'", "speed_limit_mps"),
        (load_track_settings, "cell_length_m: null", "cell_length_m"),
        (load_track_settings, "cell_length_m: .nan", "cell_length_m"),
        (load_track_settings, "cell_length_m: -5.0", "cell_length_m"),
        (load_event_rules, "track_open_s: 0700", "track_open_s"),
        (load_event_rules, "track_open_s: 0900", "track_open_s"),
        (load_event_rules, "track_open_s: 9am", "track_open_s"),
        (load_event_rules, "track_open_s: 17:75", "track_open_s"),
        (load_event_rules, "track_open_s: 17:5", "track_open_s"),
        (load_event_rules, "track_open_s: 100:00", "track_open_s"),
        (load_event_rules, "track_open_s: 07:00.5", "track_open_s"),
        (load_event_rules, "track_open_s: -1:00", "track_open_s"),
        (load_event_rules, "charging_windows_s: [[7:5, 9:00]]", "charging_windows_s"),
        (load_event_rules, "event_days: 3:0", "event_days"),
        (load_event_rules, "track_open_s: true", "track_open_s"),
        (load_event_rules, "event_days: 3.5", "event_days"),
        (load_event_rules, "event_days: {value: 3}", "event_days"),
        (load_event_rules, "event_days: '3'", "event_days"),
        (
            load_event_rules,
            "charging_windows_s: [07:00, 09:00]",
            "charging_windows_s",
        ),
        (
            load_event_rules,
            "lap_counts_only_if_finished_before_close: 'no'",
            "lap_counts_only_if_finished_before_close",
        ),
    ],
)
def test_wrong_value_is_refused_with_its_file_and_field(tmp_path, load, text, field):
    path = tmp_path / "bad.yaml"
    path.write_text(f"name: X\n{text}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"bad\.yaml.*{field}"):
        load(path)


@pytest.mark.parametrize(
    "mass", ["'300'", "true", "0300", ".inf", "null", "412.0\nmass_kg: 300.0"]
)
def test_wrong_car_value_is_refused_with_its_file_and_field(tmp_path, mass):
    text = (FSGP_2027_DIR / "car.yaml").read_text("utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace("mass_kg: 300.0", f"mass_kg: {mass}"), "utf-8")
    with pytest.raises(ValueError, match=r"bad\.yaml.*mass_kg"):
        load_car_params(path)


def test_whole_numbers_and_powers_of_ten_are_numbers(tmp_path):
    text = (FSGP_2027_DIR / "car.yaml").read_text("utf-8")
    text = text.replace("mass_kg: 300.0", "mass_kg: 300")
    text = text.replace("drive_power_max_w: 2000.0", "drive_power_max_w: 2e3")
    path = tmp_path / "car.yaml"
    path.write_text(text, "utf-8")
    assert load_car_params(path) == reference_car()


def test_missing_car_value_is_refused_with_its_file_and_field(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("mass_kg: 300.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.yaml.*drag_area_m2"):
        load_car_params(path)

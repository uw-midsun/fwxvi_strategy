"""Constant-speed model-check scenario coverage."""

import numpy as np
import pytest

from simulation.config import SimConfig
from simulation.scenarios import run_constant_speed_scenario


def test_flat_constant_speed_check_matches_analytic_road_load():
    config = SimConfig(
        integration_dt=1.0,
        initial_soc=0.8,
        use_solcast=False,
    )
    speed_kmh = 72.0
    distance_km = 2.0
    irradiance_w_m2 = 600.0
    messages = []

    result = run_constant_speed_scenario(
        config,
        speed_kmh=speed_kmh,
        drive_mode="flat",
        flat_distance_km=distance_km,
        constant_irradiance_w_m2=irradiance_w_m2,
        log_fn=messages.append,
    )

    params = config.vehicle_params()
    speed_mps = speed_kmh / 3.6
    duration_s = distance_km * 1000.0 / speed_mps
    rolling_W = params.mass * params.gravity_const * params.C_RR * speed_mps
    drag_W = (
        0.5 * params.air_density * params.drag_coeff * params.front_area * speed_mps**3
    )
    solar_W = params.solar_area * params.panel_eff * irradiance_w_m2
    expected_loss_J = (
        (rolling_W + drag_W) / params.drive_eff + params.aux_power_W - solar_W
    ) * duration_s
    initial_soc_J = config.initial_soc * params.bat_max_energy

    assert result.final_distance_m == pytest.approx(distance_km * 1000.0)
    assert result.final_soc_J == pytest.approx(initial_soc_J - expected_loss_J)
    assert result.traces["simulation_kind"] == "constant_speed"
    assert result.traces["constant_speed_kmh"] == speed_kmh
    assert np.allclose(result.traces["v"], speed_mps)
    assert np.allclose(result.traces["theta_deg"], 0.0)
    assert np.allclose(result.traces["ghi"], irradiance_w_m2)
    assert result.traces["irradiance"] == {
        "source": "constant",
        "ghi_W_m2": irradiance_w_m2,
        "site_count": 0,
    }
    assert result.traces["time_s"][-1] == pytest.approx(duration_s)
    assert any("SOC loss:" in message for message in messages)
    assert not any(" m/s" in message for message in messages)


def test_gps_constant_speed_check_uses_route_terrain_and_exact_distance():
    config = SimConfig(
        integration_dt=30.0,
        initial_soc=0.9,
        use_solcast=False,
    )

    result = run_constant_speed_scenario(
        config,
        speed_kmh=80.0,
        drive_mode="gps",
        start_latitude=config.selected_start_latitude,
        start_longitude=config.selected_start_longitude,
        end_latitude=config.selected_end_latitude,
        end_longitude=config.selected_end_longitude,
        constant_irradiance_w_m2=650.0,
    )

    route_distance_m = np.asarray(result.traces["route_distance_m"], dtype=float)
    assert result.final_distance_m == pytest.approx(route_distance_m[-1])
    assert result.traces["drive_mode"] == "gps"
    assert len(result.traces["route_elevation_m"]) == len(route_distance_m)
    assert np.any(np.abs(result.traces["theta_deg"]) > 0.0)
    assert np.allclose(result.traces["v"] * 3.6, 80.0)
    assert np.allclose(result.traces["ghi"], 650.0)


def test_gps_constant_speed_check_can_use_solcast_snapshot(monkeypatch):
    config = SimConfig(integration_dt=30.0, initial_soc=0.9)
    calls = []

    class FakeRouteIrradiance:
        metadata = {"source": "solcast-forecast", "site_count": 2}

        def ghi(self, distance_m, clock_s, day=1):
            distance_m, clock_s = np.broadcast_arrays(distance_m, clock_s)
            calls.append((distance_m.copy(), clock_s.copy(), day))
            return np.full_like(distance_m, 725.0, dtype=float)

    def fake_prepare(route_slice, received_config, *, days, log_fn):
        assert route_slice.total_distance_m > 0.0
        assert received_config is config
        assert days == 1
        log_fn("Fake Solcast snapshot ready")
        return FakeRouteIrradiance()

    monkeypatch.setattr(
        "simulation.scenarios.prepare_route_irradiance",
        fake_prepare,
    )

    result = run_constant_speed_scenario(
        config,
        speed_kmh=80.0,
        drive_mode="gps",
        start_latitude=config.selected_start_latitude,
        start_longitude=config.selected_start_longitude,
        end_latitude=config.selected_end_latitude,
        end_longitude=config.selected_end_longitude,
        irradiance_source="solcast",
    )

    assert calls
    assert np.allclose(result.traces["ghi"], 725.0)
    assert result.traces["irradiance"]["source"] == "solcast-forecast"


@pytest.mark.parametrize(
    ("speed_kmh", "drive_mode", "flat_distance_km", "message"),
    [
        (0.0, "flat", 10.0, "speed"),
        (50.0, "flat", 0.0, "distance"),
        (50.0, "unknown", 10.0, "Drive type"),
    ],
)
def test_constant_speed_check_rejects_invalid_drive_inputs(
    speed_kmh,
    drive_mode,
    flat_distance_km,
    message,
):
    with pytest.raises(ValueError, match=message):
        run_constant_speed_scenario(
            SimConfig(use_solcast=False),
            speed_kmh=speed_kmh,
            drive_mode=drive_mode,
            flat_distance_km=flat_distance_km,
        )


def test_constant_speed_check_rejects_invalid_irradiance_inputs():
    config = SimConfig(use_solcast=False)
    with pytest.raises(ValueError, match="Constant irradiance"):
        run_constant_speed_scenario(
            config,
            speed_kmh=50.0,
            drive_mode="flat",
            flat_distance_km=10.0,
            constant_irradiance_w_m2=-1.0,
        )
    with pytest.raises(ValueError, match="Irradiance source"):
        run_constant_speed_scenario(
            config,
            speed_kmh=50.0,
            drive_mode="flat",
            flat_distance_km=10.0,
            irradiance_source="unknown",
        )
    with pytest.raises(ValueError, match="requires a GPS"):
        run_constant_speed_scenario(
            config,
            speed_kmh=50.0,
            drive_mode="flat",
            flat_distance_km=10.0,
            irradiance_source="solcast",
        )

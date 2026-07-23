import pytest

from simulation.config import SimConfig


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"dt": 0.0}, "Timestep"),
        ({"integration_dt": 120.0, "dt": 60.0}, "Integration step"),
        ({"vmin": 20.0, "vmax": 10.0}, "Maximum speed"),
        ({"initial_soc": 1.1}, "Starting SOC"),
        ({"initial_soc": 0.1, "min_soc": 0.2}, "below the minimum SOC"),
        ({"min_soc": 1.1}, "Minimum SOC"),
        ({"route_selection_mode": "tour"}, "Route selection mode"),
        ({"route_snap_max_distance_m": 0.0}, "Route snap distance"),
        ({"race_start_date": "07/20/2026"}, "Race start date"),
        ({"race_timezone": "Not/A_Real_Zone"}, "Race timezone"),
        ({"solcast_period_minutes": 17}, "Solcast period"),
        ({"solcast_route_spacing_m": 0.0}, "Solcast route spacing"),
        ({"solcast_max_requests": 0}, "Solcast request limit"),
    ],
)
def test_invalid_simulation_settings_are_rejected(updates, message):
    cfg = SimConfig(**updates)

    with pytest.raises(ValueError, match=message):
        cfg.validate()


def test_default_simulation_settings_are_valid():
    SimConfig().validate()

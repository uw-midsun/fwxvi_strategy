import pytest

from simulation.config import SimConfig


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"dt": 0.0}, "Timestep"),
        ({"integration_dt": 120.0, "dt": 60.0}, "Integration step"),
        ({"vmin": 20.0, "vmax": 10.0}, "Maximum speed"),
        ({"planner_speed_mps": 40.0}, "Tour speed"),
        ({"min_soc": 1.1}, "Minimum SOC"),
        ({"tour_max_days": 0}, "Tour days"),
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

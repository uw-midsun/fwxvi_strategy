import numpy as np

from simulation.config import SimConfig
from simulation.irradiance import DisabledIrradiance
from simulation.loop_strategy import choose_loop_strategy
from simulation.route import (
    driving_window_seconds,
    load_asc_2026_route,
    time_to_seconds,
)
from simulation.scenarios import run_raceday_scenario
from simulation.simulation import VehicleParams, simulate
from simulation.tour_strategy import plan_full_tour


def _no_sun(clock_s):
    return np.zeros_like(np.asarray(clock_s, dtype=float))


def test_asc_2026_route_files_parse():
    route = load_asc_2026_route()

    assert len(route.base_segments) == 8
    assert len(route.stops) == 9
    assert len([loop for loop in route.loops if loop.kind == "regular"]) == 7
    assert len([loop for loop in route.loops if loop.kind == "extended"]) == 4
    assert [segment.id for segment in route.base_segments] == [
        "1A",
        "1B",
        "1C",
        "2D",
        "2E",
        "3F",
        "3G",
        "4H",
    ]
    assert [stop.name for stop in route.stops] == [
        "Minneapolis, MN",
        "La Crosse, WI",
        "Normal, IL",
        "Edwardsville, IL",
        "Rolla, MO",
        "Carthage, MO",
        "Tulsa, OK",
        "Elk City, OK",
        "Amarillo, TX",
    ]


def test_base_segment_metrics_are_aligned_and_monotonic():
    route = load_asc_2026_route()

    for segment in route.base_segments:
        point_count = len(segment.lat)
        assert point_count > 1
        assert len(segment.lon) == point_count
        assert len(segment.elevation_m) == point_count
        assert len(segment.distance_m) == point_count
        assert len(segment.bearing_deg) == point_count
        assert len(segment.grade_deg) == point_count
        assert np.all(np.diff(segment.distance_m) >= 0.0)
        assert np.isfinite(segment.grade_deg).all()
        assert np.isfinite(segment.bearing_deg).all()


def test_stops_and_loops_are_associated_to_route_locations():
    route = load_asc_2026_route()

    assert route.stops[0].kind == "start"
    assert route.stops[-1].kind == "finish"
    assert all(stop.route_distance_m is not None for stop in route.stops)
    assert all(loop.associated_stop_id is not None for loop in route.loops)

    lacrosse_loops = route.loops_for_stop("la-crosse-wi")
    assert [loop.id for loop in lacrosse_loops] == ["A"]


def test_route_slice_interpolation_uses_regular_distance_axis():
    route = load_asc_2026_route()
    route_slice = route.segment_slice("1A")

    interpolated = route_slice.interpolated(spacing_m=1000.0)

    assert interpolated.distance_m[0] == 0.0
    assert np.isclose(interpolated.distance_m[-1], route_slice.total_distance_m)
    assert np.allclose(np.diff(interpolated.distance_m[:-1]), 1000.0)
    assert len(interpolated.elevation_m) == len(interpolated.distance_m)


def test_driving_window_updates_config_horizon():
    cfg = SimConfig(driving_start_time="09:00", driving_end_time="18:00")

    assert driving_window_seconds("09:00", "18:00") == 9 * 3600
    cfg.sync_horizon_to_driving_window()
    assert cfg.horizon == 9 * 3600
    assert time_to_seconds("09:15") == 9 * 3600 + 15 * 60


def test_loop_strategy_counts_only_full_feasible_loops():
    route = load_asc_2026_route()
    loops = route.loops_for_stop("la-crosse-wi")
    params = VehicleParams()
    min_soc_J = 0.2 * params.bat_max_energy
    loop = loops[0]
    speed_mps = 20.0
    hold_s = 300.0
    one_loop_time_s = loop.distance_m / speed_mps + hold_s

    no_time = choose_loop_strategy(
        loops=loops,
        remaining_time_s=one_loop_time_s - 1.0,
        starting_soc_J=params.bat_max_energy,
        min_soc_J=min_soc_J,
        average_speed_mps=speed_mps,
        loop_hold_s=hold_s,
        clock_start_s=time_to_seconds("12:00"),
        latest_loop_start_s=time_to_seconds("17:45"),
        ghi_fn=_no_sun,
        params=params,
    )
    assert no_time.official_distance_m == 0.0
    assert no_time.actions == []

    feasible = choose_loop_strategy(
        loops=loops,
        remaining_time_s=one_loop_time_s + 1.0,
        starting_soc_J=params.bat_max_energy,
        min_soc_J=min_soc_J,
        average_speed_mps=speed_mps,
        loop_hold_s=hold_s,
        clock_start_s=time_to_seconds("12:00"),
        latest_loop_start_s=time_to_seconds("17:45"),
        ghi_fn=_no_sun,
        params=params,
    )
    assert len(feasible.actions) == 1
    assert feasible.official_distance_m == loop.distance_m


def test_loop_strategy_reports_extended_loop_choice():
    route = load_asc_2026_route()
    loops = route.loops_for_stop("normal-il")
    params = VehicleParams()

    result = choose_loop_strategy(
        loops=loops,
        remaining_time_s=5 * 3600,
        starting_soc_J=params.bat_max_energy,
        min_soc_J=0.2 * params.bat_max_energy,
        average_speed_mps=20.0,
        loop_hold_s=300.0,
        clock_start_s=time_to_seconds("12:00"),
        latest_loop_start_s=time_to_seconds("17:45"),
        ghi_fn=_no_sun,
        params=params,
    )

    assert result.actions
    assert result.actions[0].loop_name == "Loop BX"
    assert result.actions[0].loop_kind == "extended"


def test_full_tour_plan_reports_endpoint_when_energy_limited():
    route = load_asc_2026_route()
    cfg = SimConfig(
        route_selection_mode="tour",
        planner_speed_mps=25.0,
        tour_max_days=1,
        integration_dt=300.0,
        enable_optional_loops=False,
    )

    result = plan_full_tour(route, cfg, DisabledIrradiance())
    plan = result.traces["tour_plan"]

    assert not plan.completed_base_route
    assert plan.base_distance_m > 0.0
    assert "Segment" in plan.endpoint_label
    assert plan.warnings


def test_full_tour_plan_recommends_loops_without_losing_base_finish():
    route = load_asc_2026_route()
    cfg = SimConfig(
        route_selection_mode="tour",
        planner_speed_mps=25.0,
        tour_max_days=4,
        integration_dt=300.0,
        enable_optional_loops=True,
    )
    params = VehicleParams(bat_max_energy=200000 * 3600.0, solar_area=6.0)

    result = plan_full_tour(route, cfg, DisabledIrradiance(), params=params)
    plan = result.traces["tour_plan"]

    assert plan.completed_base_route
    assert plan.loop_distance_m > 0.0
    assert plan.official_distance_m > plan.base_distance_m
    assert any(
        decision.loop_strategy is not None and decision.loop_strategy.actions
        for decision in plan.checkpoint_decisions
    )


def test_segment_completion_uses_clear_feasibility_logs():
    messages = []
    cfg = SimConfig(
        route_selection_mode="segment",
        selected_segment_id="1A",
        use_solcast=False,
        dt=1800.0,
        integration_dt=300.0,
        enable_optional_loops=False,
    )

    result = run_raceday_scenario(cfg, log_fn=messages.append, iter_log_fn=messages.append)

    assert result.final_distance_m > 235_000.0
    assert any("Searching shortest feasible" in message for message in messages)
    assert not any("Inequality constraints incompatible" in message for message in messages)


def test_downhill_grade_reduces_propulsion_energy():
    params = VehicleParams(solar_area=0.0, regen_eff=0.0)
    v = np.full(4, 15.0)

    def flat_theta(d):
        return np.zeros_like(d, dtype=float)

    def downhill_theta(d):
        return np.full_like(d, -2.0, dtype=float)

    def no_sun(d):
        return np.zeros_like(d, dtype=float)

    flat = simulate(v, 60.0, 0.0, flat_theta, no_sun, params)
    downhill = simulate(v, 60.0, 0.0, downhill_theta, no_sun, params)

    flat_use = params.bat_max_energy - flat.final_soc_J
    downhill_use = params.bat_max_energy - downhill.final_soc_J
    assert downhill_use < flat_use

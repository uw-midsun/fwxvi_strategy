import numpy as np
import pytest
from types import SimpleNamespace

from simulation.config import SimConfig
from simulation.irradiance import ConstantIrradiance
from simulation.loop_strategy import choose_loop_strategy
from simulation.route import (
    ASC_2026_CHECKPOINT_HOLD_S,
    ASC_2026_LOOP_HOLD_S,
    ASC_2026_MAX_SPEED_MPS,
    ASC_2026_MIN_HIGHWAY_SPEED_MPS,
    driving_window_seconds,
    load_asc_2026_route,
    time_to_seconds,
)
from simulation.scenarios import (
    _checkpoint_events_for_result,
    _charge_at_position,
    _effective_driving_end_clock_s,
    _validate_asc_2026_operating_limits,
    _validate_official_start_floor,
    run_raceday_scenario,
)
from simulation.simulation import VehicleParams, simulate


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


def test_official_2026_control_timing_is_attached_to_route_stops():
    route = load_asc_2026_route()
    la_crosse = route.stop_by_id("la-crosse-wi").timing
    normal = route.stop_by_id("normal-il").timing
    amarillo = route.stop_by_id("amarillo-tx").timing

    assert la_crosse is not None
    assert la_crosse.mandatory_hold_s == ASC_2026_CHECKPOINT_HOLD_S
    assert la_crosse.open_at.isoformat(timespec="minutes") == "2026-07-25T11:45"
    assert (
        la_crosse.earliest_release_at.isoformat(timespec="minutes")
        == "2026-07-25T14:30"
    )
    assert la_crosse.loop_close_at.isoformat(timespec="minutes") == ("2026-07-25T15:30")
    assert normal.earliest_release_at.isoformat(timespec="minutes") == (
        "2026-07-27T11:00"
    )
    assert amarillo.open_at.isoformat(timespec="minutes") == "2026-08-01T12:00"
    assert amarillo.close_at.isoformat(timespec="minutes") == "2026-08-01T16:00"
    assert SimConfig().vmin == pytest.approx(ASC_2026_MIN_HIGHWAY_SPEED_MPS)
    assert SimConfig().vmax == pytest.approx(ASC_2026_MAX_SPEED_MPS)
    assert SimConfig().loop_hold_s == pytest.approx(ASC_2026_LOOP_HOLD_S)


def test_checkpoint_stop_waits_for_open_and_earliest_release_but_closed_one_does_not():
    route = load_asc_2026_route()
    checkpoint = route.stop_by_id("la-crosse-wi")
    config = SimConfig(race_start_date="2026-07-25")
    result = SimpleNamespace(
        traces={
            "distance_m": np.asarray([0.0, 100.0]),
            "clock_s": np.asarray([9.0 * 3600.0, 12.0 * 3600.0]),
        }
    )

    events = _checkpoint_events_for_result(result, [(checkpoint, 100.0)], config)

    assert len(events) == 1
    assert events[0]["mandatory_hold_s"] == pytest.approx(30.0 * 60.0)
    assert events[0]["duration_s"] == pytest.approx(2.5 * 3600.0)
    assert events[0]["release_wait_s"] == pytest.approx(2.0 * 3600.0)

    result.traces["clock_s"][-1] = time_to_seconds("15:01")
    assert _checkpoint_events_for_result(result, [(checkpoint, 100.0)], config) == []


def test_race_plans_enforce_speed_release_and_stage_close_floors():
    route = load_asc_2026_route()
    with pytest.raises(ValueError, match="America/Chicago"):
        _validate_asc_2026_operating_limits(SimConfig(race_timezone="America/Toronto"))
    with pytest.raises(ValueError, match="65 mph"):
        _validate_asc_2026_operating_limits(
            SimConfig(vmax=ASC_2026_MAX_SPEED_MPS + 0.01)
        )
    with pytest.raises(ValueError, match="20 mph"):
        _validate_asc_2026_operating_limits(
            SimConfig(vmin=ASC_2026_MIN_HIGHWAY_SPEED_MPS - 0.01)
        )

    rolla_leg = route.route_slice("rolla-mo", "carthage-mo")
    with pytest.raises(ValueError, match="15:30"):
        _validate_official_start_floor(
            route,
            rolla_leg,
            SimConfig(
                race_start_date="2026-07-28",
                driving_start_time="15:15",
            ),
        )

    final_leg = route.route_slice("elk-city-ok", "amarillo-tx")
    assert _effective_driving_end_clock_s(
        route,
        final_leg,
        SimConfig(race_start_date="2026-08-01", driving_end_time="18:00"),
    ) == pytest.approx(16.0 * 3600.0)


def test_stationary_solar_charging_stops_at_battery_impound():
    config = SimConfig(integration_dt=30.0 * 60.0)
    params = VehicleParams(
        solar_area=1.0,
        panel_eff=1.0,
        bat_max_energy=10_000_000.0,
    )

    charged_J = _charge_at_position(
        0.0,
        time_to_seconds("19:30"),
        2.0 * 3600.0,
        0.0,
        day=1,
        config=config,
        params=params,
        irradiance=ConstantIrradiance(1_000.0),
    )

    assert charged_J == pytest.approx(1_000.0 * 30.0 * 60.0)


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


def test_gps_points_snap_to_a_forward_official_route_slice():
    route = load_asc_2026_route()
    segment = route.base_segments[0]
    start_index = len(segment.lat) // 4
    end_index = 3 * len(segment.lat) // 4

    route_slice = route.route_slice_between_coordinates(
        float(segment.lat[start_index]),
        float(segment.lon[start_index]),
        float(segment.lat[end_index]),
        float(segment.lon[end_index]),
    )

    expected_distance_m = (
        segment.distance_m[end_index] - segment.distance_m[start_index]
    )
    assert route_slice.start_snap_distance_m < 1.0
    assert route_slice.end_snap_distance_m < 1.0
    assert route_slice.total_distance_m == pytest.approx(expected_distance_m, abs=1.0)
    assert route_slice.distance_m[0] == 0.0
    assert np.all(np.diff(route_slice.distance_m) > 0.0)


def test_gps_route_slice_rejects_reverse_or_distant_points():
    route = load_asc_2026_route()
    segment = route.base_segments[0]

    with pytest.raises(ValueError, match="farther along"):
        route.route_slice_between_coordinates(
            float(segment.lat[-1]),
            float(segment.lon[-1]),
            float(segment.lat[0]),
            float(segment.lon[0]),
        )
    with pytest.raises(ValueError, match="from the ASC base route"):
        route.snap_to_base_route(0.0, 0.0, max_distance_m=100.0)


def test_gps_route_slice_cannot_skip_an_intermediate_control():
    route = load_asc_2026_route()

    with pytest.raises(ValueError, match="intermediate mandatory control"):
        route.route_slice_between_coordinates(
            route.stops[0].lat,
            route.stops[0].lon,
            route.stops[2].lat,
            route.stops[2].lon,
        )


def test_open_ended_route_uses_next_stage_point_from_control_or_gps():
    route = load_asc_2026_route()

    from_control = route.route_slice_to_next_stage("minneapolis-mn")
    assert from_control.end_stop_id == "edwardsville-il"
    assert from_control.total_distance_m == pytest.approx(
        route.stops[3].route_distance_m
    )

    first_segment = route.base_segments[0]
    point = len(first_segment.lat) // 2
    from_gps = route.route_slice_from_coordinate_to_next_stage(
        float(first_segment.lat[point]),
        float(first_segment.lon[point]),
    )
    assert from_gps.end_stop_id == "edwardsville-il"
    assert from_gps.start_snap_distance_m < 1.0
    assert from_gps.total_distance_m < from_control.total_distance_m
    assert "Stage Point Edwardsville, IL" in from_gps.label


def test_open_ended_route_rejects_a_start_after_the_final_stage_boundary():
    route = load_asc_2026_route()

    with pytest.raises(ValueError, match="No ASC Stage Point or finish remains"):
        route.route_slice_to_next_stage("amarillo-tx")


def test_open_ended_scenario_continues_without_hold_after_checkpoint_close():
    cfg = SimConfig(
        open_ended_route=True,
        route_selection_mode="stops",
        selected_start_stop_id="minneapolis-mn",
        use_solcast=False,
        dt=1800.0,
        integration_dt=300.0,
        enable_optional_loops=False,
        race_start_date="2026-07-25",
    )

    result = run_raceday_scenario(cfg, log_fn=lambda _message: None)

    assert result.traces["route_label"] == "Minneapolis, MN to Edwardsville, IL"
    assert result.final_distance_m > 235_000.0
    assert result.final_distance_m < result.traces["route_distance_m"][-1]
    assert result.traces["intermediate_hold_s"] == 0.0
    assert result.traces["intermediate_stop_s"] == 0.0
    assert result.traces["intermediate_hold_events"] == []
    assert np.isfinite(result.traces["predicted_stop_latitude"])
    assert np.isfinite(result.traces["predicted_stop_longitude"])


def test_control_completion_uses_clear_feasibility_logs():
    messages = []
    cfg = SimConfig(
        route_selection_mode="stops",
        selected_start_stop_id="minneapolis-mn",
        selected_end_stop_id="la-crosse-wi",
        use_solcast=False,
        dt=1800.0,
        integration_dt=300.0,
        enable_optional_loops=False,
    )

    result = run_raceday_scenario(
        cfg, log_fn=messages.append, iter_log_fn=messages.append
    )

    assert result.final_distance_m > 235_000.0
    assert any("Searching shortest feasible" in message for message in messages)
    assert not any(
        "Inequality constraints incompatible" in message for message in messages
    )


def test_coordinate_scenario_uses_starting_soc_and_reports_stop_gps():
    route = load_asc_2026_route()
    start = route.base_segments[0]
    cfg = SimConfig(
        route_selection_mode="coordinates",
        selected_start_latitude=float(start.lat[0]),
        selected_start_longitude=float(start.lon[0]),
        selected_end_latitude=float(start.lat[-1]),
        selected_end_longitude=float(start.lon[-1]),
        initial_soc=0.9,
        use_solcast=False,
        dt=1800.0,
        integration_dt=300.0,
        enable_optional_loops=False,
    )

    result = run_raceday_scenario(cfg, log_fn=lambda _message: None)

    assert result.traces["Ebat_J"][0] == pytest.approx(
        0.9 * result.traces["battery_capacity_J"]
    )
    assert np.isfinite(result.traces["predicted_stop_latitude"])
    assert np.isfinite(result.traces["predicted_stop_longitude"])
    assert result.traces["route_start_distance_m"] is not None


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

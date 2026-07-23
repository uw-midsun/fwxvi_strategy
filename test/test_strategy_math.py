import numpy as np
import pytest

from simulation.config import SimConfig
from simulation.irradiance import DisabledIrradiance
from simulation.loop_strategy import choose_loop_strategy, estimate_loop_energy
from simulation.route import AscRoute, OptionalLoop, RouteSlice, RouteStop, RouteTrack
from simulation.simulation import VehicleParams
from simulation.tour_strategy import (
    _PlannerState,
    _Timeline,
    _charge_stationary,
    _drive_base_chunk,
    _handle_control_stop,
    plan_full_tour,
)


class _TestIrradiance:
    def __init__(self, fn):
        self._fn = fn

    def ghi(self, distance_m, clock_s, day=1):
        del distance_m, day
        return self._fn(np.asarray(clock_s, dtype=float))


def _track(grade_deg):
    return RouteTrack(
        id="T",
        name="Test",
        description="",
        lat=np.array([0.0, 0.0]),
        lon=np.array([0.0, 0.001]),
        elevation_m=np.array([0.0, 50.0]),
        distance_m=np.array([0.0, 100.0]),
        bearing_deg=np.array([90.0, 90.0]),
        grade_deg=np.asarray(grade_deg, dtype=float),
    )


def _loop_with_elevations(elevation_m):
    elevation_m = np.asarray(elevation_m, dtype=float)
    point_count = len(elevation_m)
    distance_m = np.arange(point_count, dtype=float) * 100.0
    return OptionalLoop(
        id="L",
        name="Test loop",
        kind="regular",
        track=RouteTrack(
            id="L",
            name="Test loop",
            description="",
            lat=np.zeros(point_count),
            lon=np.arange(point_count, dtype=float) * 0.001,
            elevation_m=elevation_m,
            distance_m=distance_m,
            bearing_deg=np.full(point_count, 90.0),
            grade_deg=np.zeros(point_count),
        ),
        associated_stop_id="test",
    )


def _grade_only_params():
    return VehicleParams(
        mass=10.0,
        drag_coeff=0.0,
        front_area=0.0,
        C_RR=0.0,
        solar_area=0.0,
        panel_eff=0.0,
        bat_max_energy=2_000.0,
        air_density=0.0,
        gravity_const=10.0,
        drive_eff=1.0,
        regen_eff=1.0,
    )


def test_loop_energy_uses_start_of_segment_grade():
    loop = OptionalLoop(
        id="T",
        name="Test loop",
        kind="regular",
        track=_track([30.0, 0.0]),
        associated_stop_id="test",
    )
    params = VehicleParams(
        mass=100.0,
        drag_coeff=0.0,
        front_area=0.0,
        C_RR=0.0,
        solar_area=0.0,
        panel_eff=0.0,
        bat_max_energy=1_000_000.0,
        air_density=0.0,
        gravity_const=10.0,
        drive_eff=1.0,
    )

    energy_J = estimate_loop_energy(
        loop,
        speed_mps=10.0,
        clock_start_s=0.0,
        ghi_fn=lambda clock_s: np.zeros_like(clock_s),
        params=params,
    )

    expected_J = 100.0 * 10.0 * np.sin(np.deg2rad(30.0)) * 100.0
    assert energy_J == pytest.approx(expected_J)


def test_loop_irradiance_callback_receives_loop_and_midpoint_coordinates():
    loop = _loop_with_elevations([0.0, 0.0, 0.0])
    captured = {}

    def ghi_fn(loop_arg, distance_m, clock_s):
        captured["loop"] = loop_arg
        captured["distance_m"] = np.asarray(distance_m)
        captured["clock_s"] = np.asarray(clock_s)
        return np.zeros_like(distance_m)

    estimate_loop_energy(loop, 10.0, 100.0, ghi_fn, _grade_only_params())

    assert captured["loop"] is loop
    assert np.array_equal(captured["distance_m"], np.array([50.0, 150.0]))
    assert np.array_equal(captured["clock_s"], np.array([105.0, 115.0]))


def test_loop_strategy_rejects_temporary_pathwise_reserve_violation():
    loop = _loop_with_elevations([0.0, 5.0, 0.0])
    params = _grade_only_params()

    result = choose_loop_strategy(
        loops=[loop],
        remaining_time_s=20.0,
        starting_soc_J=1_200.0,
        min_soc_J=800.0,
        average_speed_mps=10.0,
        loop_hold_s=0.0,
        clock_start_s=0.0,
        latest_loop_start_s=1_000.0,
        ghi_fn=lambda clock_s: np.zeros_like(clock_s),
        params=params,
    )

    assert estimate_loop_energy(
        loop, 10.0, 0.0, lambda t: t * 0.0, params
    ) == pytest.approx(0.0)
    assert result.actions == []
    assert any("insufficient SOC" in reason for reason in result.rejected_reasons)


def test_loop_strategy_does_not_bank_regen_curtailed_at_full_capacity():
    loop = _loop_with_elevations([5.0, 0.0, 5.0])
    params = _grade_only_params()

    result = choose_loop_strategy(
        loops=[loop],
        remaining_time_s=20.0,
        starting_soc_J=params.bat_max_energy,
        min_soc_J=1_600.0,
        average_speed_mps=10.0,
        loop_hold_s=0.0,
        clock_start_s=0.0,
        latest_loop_start_s=1_000.0,
        ghi_fn=lambda clock_s: np.zeros_like(clock_s),
        params=params,
    )

    assert result.actions == []
    assert any("insufficient SOC" in reason for reason in result.rejected_reasons)


def test_tour_chunk_charges_from_partial_soc_and_caps_at_capacity():
    track = _track([0.0, 0.0])
    route_slice = RouteSlice(
        label="Test",
        start_stop_id="start",
        end_stop_id="end",
        lat=track.lat,
        lon=track.lon,
        elevation_m=np.zeros(2),
        distance_m=track.distance_m,
        bearing_deg=track.bearing_deg,
        grade_deg=np.zeros(2),
    )
    params = VehicleParams(
        mass=100.0,
        drag_coeff=0.0,
        front_area=0.0,
        C_RR=0.0,
        solar_area=1.0,
        panel_eff=1.0,
        bat_max_energy=1_000.0,
        air_density=0.0,
        gravity_const=10.0,
        drive_eff=1.0,
    )
    config = SimConfig(integration_dt=1.0)

    result = _drive_base_chunk(
        base_slice=route_slice,
        start_distance_m=0.0,
        target_distance_m=100.0,
        speed_mps=10.0,
        clock_start_s=13 * 3600.0,
        starting_soc_J=500.0,
        min_soc_J=200.0,
        config=config,
        params=params,
        day=1,
        irradiance=_TestIrradiance(lambda clock: np.full_like(clock, 100.0)),
    )

    assert result["soc_J"] == pytest.approx(params.bat_max_energy)
    assert not result["stopped_for_soc"]


def test_tour_chunk_stops_at_reserve_not_below_it():
    track = _track([0.0, 0.0])
    route_slice = RouteSlice(
        label="Test",
        start_stop_id="start",
        end_stop_id="end",
        lat=track.lat,
        lon=track.lon,
        elevation_m=np.zeros(2),
        distance_m=track.distance_m,
        bearing_deg=track.bearing_deg,
        grade_deg=np.zeros(2),
    )
    params = VehicleParams(
        mass=100.0,
        drag_coeff=0.0,
        front_area=0.0,
        C_RR=0.0,
        solar_area=0.0,
        panel_eff=0.0,
        bat_max_energy=1_000.0,
        air_density=0.0,
        gravity_const=10.0,
        drive_eff=1.0,
        aux_power_W=100.0,
    )
    config = SimConfig(integration_dt=1.0)

    result = _drive_base_chunk(
        base_slice=route_slice,
        start_distance_m=0.0,
        target_distance_m=100.0,
        speed_mps=10.0,
        clock_start_s=0.0,
        starting_soc_J=1_000.0,
        min_soc_J=250.0,
        config=config,
        params=params,
        day=1,
        irradiance=DisabledIrradiance(),
    )

    assert result["stopped_for_soc"]
    assert result["soc_J"] == pytest.approx(250.0)
    assert result["duration_s"] == pytest.approx(7.5)
    assert result["distance_m"] == pytest.approx(75.0)


def test_tour_chunk_does_not_invent_energy_when_starting_below_reserve():
    track = _track([0.0, 0.0])
    route_slice = RouteSlice(
        label="Test",
        start_stop_id="start",
        end_stop_id="end",
        lat=track.lat,
        lon=track.lon,
        elevation_m=np.zeros(2),
        distance_m=track.distance_m,
        bearing_deg=track.bearing_deg,
        grade_deg=np.zeros(2),
    )

    result = _drive_base_chunk(
        base_slice=route_slice,
        start_distance_m=10.0,
        target_distance_m=100.0,
        speed_mps=10.0,
        clock_start_s=0.0,
        starting_soc_J=100.0,
        min_soc_J=250.0,
        config=SimConfig(integration_dt=1.0),
        params=VehicleParams(bat_max_energy=1_000.0),
        day=1,
        irradiance=DisabledIrradiance(),
    )

    assert result == {
        "duration_s": 0.0,
        "distance_m": 10.0,
        "soc_J": 100.0,
        "stopped_for_soc": True,
    }


@pytest.mark.parametrize(
    ("arrival_clock_s", "hold_s", "expected_elapsed_s"),
    [
        (17 * 3600.0 + 40 * 60.0, 5 * 60.0, 5 * 60.0),
        (17 * 3600.0 + 45 * 60.0, 0.0, 0.0),
    ],
)
def test_checkpoint_declares_end_of_day_at_grace_boundary(
    arrival_clock_s, hold_s, expected_elapsed_s
):
    stop = RouteStop(
        id="checkpoint",
        kind="checkpoint",
        name="Checkpoint",
        description="",
        lat=0.0,
        lon=0.0,
        route_distance_m=100.0,
    )
    route = AscRoute(base_segments=[], stops=[stop], loops=[])
    state = _PlannerState(
        day=1,
        clock_s=arrival_clock_s,
        base_distance_m=100.0,
        official_distance_m=100.0,
        soc_J=1_000.0,
    )
    config = SimConfig(
        checkpoint_hold_s=hold_s,
        enable_stationary_charging=False,
    )

    result = _handle_control_stop(
        route=route,
        stop=stop,
        state=state,
        config=config,
        params=VehicleParams(bat_max_energy=1_000.0),
        speed_mps=10.0,
        base_route_total_m=1_000.0,
        min_soc_J=0.0,
        elapsed_s=0.0,
        timeline=_Timeline(),
        irradiance=DisabledIrradiance(),
    )

    assert result["end_day"] is True
    assert result["elapsed_s"] == pytest.approx(expected_elapsed_s)
    assert state.clock_s == pytest.approx(17 * 3600.0 + 45 * 60.0)
    assert state.pending_hold_s == pytest.approx(0.0)
    assert result["decision"].release_clock_s == pytest.approx(8 * 3600.0 + 45 * 60.0)


def test_overnight_timeline_uses_actual_wall_clock_gap():
    track = RouteTrack(
        id="base",
        name="Base",
        description="",
        lat=np.array([0.0, 0.0]),
        lon=np.array([0.0, 1.0]),
        elevation_m=np.zeros(2),
        distance_m=np.array([0.0, 400_000.0]),
        bearing_deg=np.full(2, 90.0),
        grade_deg=np.zeros(2),
        start_stop_id="start",
        end_stop_id="finish",
    )
    route = AscRoute(
        base_segments=[track],
        stops=[
            RouteStop("start", "start", "Start", "", 0.0, 0.0, 0.0),
            RouteStop("finish", "finish", "Finish", "", 0.0, 1.0, 400_000.0),
        ],
        loops=[],
    )
    config = SimConfig(
        planner_speed_mps=10.0,
        vmin=1.0,
        vmax=20.0,
        min_soc=0.0,
        tour_max_days=2,
        integration_dt=300.0,
        enable_optional_loops=False,
        enable_stationary_charging=False,
    )
    params = VehicleParams(
        C_RR=0.0,
        drag_coeff=0.0,
        front_area=0.0,
        solar_area=0.0,
        bat_max_energy=1.0e9,
        air_density=0.0,
    )

    result = plan_full_tour(route, config, DisabledIrradiance(), params=params)
    overnight_idx = int(np.flatnonzero(result.traces["event"] == "overnight")[0])

    assert result.traces["time_s"][overnight_idx] == pytest.approx(24.0 * 3600.0)
    assert result.traces["clock_s"][overnight_idx] == pytest.approx(9.0 * 3600.0)
    assert result.traces["day"][overnight_idx] == 2


def test_stationary_charge_uses_midpoint_quadrature():
    config = SimConfig(integration_dt=5.0, enable_stationary_charging=True)
    params = VehicleParams(
        solar_area=1.0,
        panel_eff=1.0,
        bat_max_energy=1_000.0,
    )

    final_soc_J = _charge_stationary(
        soc_J=0.0,
        clock_start_s=0.0,
        duration_s=10.0,
        config=config,
        params=params,
        day=1,
        route_distance_m=0.0,
        irradiance=_TestIrradiance(lambda clock: clock),
    )

    assert final_soc_J == pytest.approx(50.0)

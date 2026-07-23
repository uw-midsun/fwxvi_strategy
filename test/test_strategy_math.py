import numpy as np
import pytest

from simulation.loop_strategy import choose_loop_strategy, estimate_loop_energy
from simulation.route import OptionalLoop, RouteTrack
from simulation.simulation import VehicleParams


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


def test_loop_action_keeps_drive_energy_separate_from_hold_charging():
    loop = _loop_with_elevations([0.0, 0.0])
    params = _grade_only_params()

    result = choose_loop_strategy(
        loops=[loop],
        remaining_time_s=20.0,
        starting_soc_J=1_000.0,
        min_soc_J=0.0,
        average_speed_mps=10.0,
        loop_hold_s=10.0,
        clock_start_s=0.0,
        latest_loop_start_s=1_000.0,
        ghi_fn=lambda clock_s: np.zeros_like(clock_s),
        params=params,
        hold_charge_fn=lambda soc_J, _clock_s, _duration_s: soc_J + 100.0,
    )

    assert len(result.actions) == 1
    assert result.actions[0].drive_final_soc_J == pytest.approx(1_000.0)
    assert result.actions[0].final_soc_J == pytest.approx(1_100.0)


def test_loop_may_finish_at_close_then_serve_its_hold_after_close():
    loop = _loop_with_elevations([0.0, 0.0])
    params = _grade_only_params()

    result = choose_loop_strategy(
        loops=[loop],
        remaining_time_s=20.0,
        starting_soc_J=1_000.0,
        min_soc_J=0.0,
        average_speed_mps=10.0,
        loop_hold_s=10.0,
        clock_start_s=95.0,
        latest_loop_start_s=1_000.0,
        loop_close_s=105.0,
        ghi_fn=lambda clock_s: np.zeros_like(clock_s),
        params=params,
    )

    assert len(result.actions) == 1
    assert result.elapsed_s == pytest.approx(20.0)


def test_loop_that_would_finish_after_close_is_rejected():
    loop = _loop_with_elevations([0.0, 0.0])
    params = _grade_only_params()

    result = choose_loop_strategy(
        loops=[loop],
        remaining_time_s=20.0,
        starting_soc_J=1_000.0,
        min_soc_J=0.0,
        average_speed_mps=10.0,
        loop_hold_s=10.0,
        clock_start_s=96.0,
        latest_loop_start_s=1_000.0,
        loop_close_s=105.0,
        ghi_fn=lambda clock_s: np.zeros_like(clock_s),
        params=params,
    )

    assert result.actions == []
    assert any("after close" in reason for reason in result.rejected_reasons)

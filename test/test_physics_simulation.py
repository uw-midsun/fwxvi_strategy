"""Analytic checks for the longitudinal power and battery model."""

import numpy as np
import pytest

from simulation.simulation import (
    VehicleParams,
    drag_power,
    grade_power,
    power_components,
    rolling_power,
    simulate,
    solar_power,
)


def _constant_profile(value):
    return lambda samples: np.full_like(samples, value, dtype=float)


def _lossless_params(**overrides):
    values = {
        "mass": 100.0,
        "drag_coeff": 0.0,
        "front_area": 0.0,
        "C_RR": 0.0,
        "solar_area": 0.0,
        "panel_eff": 1.0,
        "bat_max_energy": 1_000_000_000.0,
        "air_density": 0.0,
        "gravity_const": 10.0,
        "drive_eff": 1.0,
        "regen_eff": 0.0,
        "aux_power_W": 0.0,
    }
    values.update(overrides)
    return VehicleParams(**values)


def test_default_pack_capacity_converts_amp_hours_to_joules_once():
    params = VehicleParams()

    expected_Wh = 40.0 * 3.63 * 36.0
    assert params.bat_max_energy == pytest.approx(expected_Wh * 3600.0)
    assert params.bat_max_energy / 3600.0 == pytest.approx(5_227.2)


def test_component_formulas_have_expected_si_units_and_grade_sign():
    speed = np.array([5.0, 10.0])
    angle = np.deg2rad(np.array([-6.0, 6.0]))

    assert np.allclose(
        rolling_power(speed, M=200.0, g=9.81, C_RR=0.01, theta_rad=angle),
        200.0 * 9.81 * 0.01 * np.cos(angle) * speed,
    )
    assert np.allclose(
        drag_power(speed, rho=1.2, Cd=0.2, A=1.5),
        0.5 * 1.2 * 0.2 * 1.5 * speed**3,
    )
    assert np.allclose(
        grade_power(speed, angle, M=200.0, g=9.81),
        200.0 * 9.81 * np.sin(angle) * speed,
    )
    assert grade_power(np.array([10.0]), np.deg2rad([-5.0]), 200.0, 9.81)[0] < 0.0
    assert grade_power(np.array([10.0]), np.deg2rad([5.0]), 200.0, 9.81)[0] > 0.0
    assert np.allclose(solar_power(np.array([-5.0, 0.0, 800.0]), 4.0, 0.25), [0, 0, 800])


def test_drivetrain_efficiency_is_applied_after_gravity_offsets_road_load():
    params = VehicleParams(
        mass=100.0,
        drag_coeff=0.0,
        front_area=0.0,
        C_RR=0.01,
        solar_area=0.0,
        air_density=0.0,
        gravity_const=10.0,
        drive_eff=0.8,
        regen_eff=0.5,
    )
    speed = np.array([10.0, 10.0])
    angle = np.array([0.0, -np.arcsin(0.02)])
    components = power_components(speed, angle, np.zeros(2), params)

    # Flat: 100 W wheel load / 0.8 traction efficiency = 125 W battery load.
    assert components["P_rr_W"][0] == pytest.approx(100.0)
    assert components["P_drive_W"][0] == pytest.approx(125.0)

    # Descent: -200 W gravity plus ~100 W rolling gives negative wheel power;
    # half of that is recovered at the battery rather than divided by 0.8.
    expected_wheel = (
        100.0 * np.cos(angle[1])
        + 100.0 * 10.0 * np.sin(angle[1]) * speed[1]
    )
    assert components["P_wheel_W"][1] == pytest.approx(expected_wheel)
    assert components["P_drive_W"][1] == pytest.approx(expected_wheel * 0.5)

    no_regen = power_components(
        speed[1:], angle[1:], np.zeros(1), VehicleParams(**{**params.__dict__, "regen_eff": 0.0})
    )
    assert no_regen["P_wheel_W"][0] < 0.0
    assert no_regen["P_drive_W"][0] == pytest.approx(0.0)


def test_uphill_and_regenerative_energy_match_change_in_potential_energy():
    speed_mps = 10.0
    duration_s = 100.0
    angle_deg = 30.0
    path_length_m = speed_mps * duration_s
    height_change_m = path_length_m * np.sin(np.deg2rad(angle_deg))
    potential_energy_J = 100.0 * 10.0 * height_change_m

    uphill_params = _lossless_params(drive_eff=0.8)
    uphill = simulate(
        [speed_mps],
        duration_s,
        0.0,
        _constant_profile(angle_deg),
        _constant_profile(0.0),
        uphill_params,
    )
    uphill_draw_J = uphill_params.bat_max_energy - uphill.final_soc_J
    assert uphill.final_distance_m == pytest.approx(path_length_m)
    assert uphill_draw_J == pytest.approx(potential_energy_J / 0.8)

    downhill_params = _lossless_params(regen_eff=0.5)
    starting_soc_J = 100_000_000.0
    downhill = simulate(
        [speed_mps],
        duration_s,
        0.0,
        _constant_profile(-angle_deg),
        _constant_profile(0.0),
        downhill_params,
        initial_soc_J=starting_soc_J,
    )
    assert downhill.final_soc_J - starting_soc_J == pytest.approx(
        potential_energy_J * 0.5
    )


def test_flat_energy_balance_includes_auxiliary_load_and_solar_generation():
    params = VehicleParams(
        mass=200.0,
        drag_coeff=0.2,
        front_area=1.5,
        C_RR=0.01,
        solar_area=2.0,
        panel_eff=0.25,
        bat_max_energy=10_000_000.0,
        air_density=1.2,
        gravity_const=9.81,
        drive_eff=0.8,
        regen_eff=0.0,
        aux_power_W=50.0,
    )
    speed_mps = 10.0
    duration_s = 60.0
    ghi_wm2 = 400.0

    result = simulate(
        [speed_mps],
        duration_s,
        0.0,
        _constant_profile(0.0),
        _constant_profile(ghi_wm2),
        params,
    )

    rolling_W = params.mass * params.gravity_const * params.C_RR * speed_mps
    drag_W = (
        0.5
        * params.air_density
        * params.drag_coeff
        * params.front_area
        * speed_mps**3
    )
    solar_W = params.solar_area * params.panel_eff * ghi_wm2
    expected_net_W = (rolling_W + drag_W) / params.drive_eff + 50.0 - solar_W
    assert result.traces["P_net_W"][0] == pytest.approx(expected_net_W)
    assert params.bat_max_energy - result.final_soc_J == pytest.approx(
        expected_net_W * duration_s
    )


def test_full_battery_cannot_bank_curtailed_solar_for_a_later_step():
    params = _lossless_params(
        C_RR=0.01,
        solar_area=1.0,
        bat_max_energy=1_000.0,
    )

    def clock_ghi(_distance_m, clock_s):
        return np.where(clock_s < 1.0, 1_000.0, 0.0)

    result = simulate(
        [0.0, 10.0],
        1.0,
        0.0,
        _constant_profile(0.0),
        clock_ghi,
        params,
    )

    # The first second's 1000 J of solar arrives while the battery is full and
    # is curtailed.  The second second therefore discharges the 100 W road load.
    assert np.allclose(result.traces["Ebat_raw_J"], [1_000.0, 1_000.0, 900.0])
    assert np.allclose(result.traces["E_net_J"], [-1_000.0, 100.0])
    assert np.allclose(result.traces["E_battery_J"], [0.0, 100.0])
    assert np.allclose(result.traces["E_curtailed_charge_J"], [1_000.0, 0.0])
    assert result.final_soc_J == pytest.approx(900.0)


def test_substeps_preserve_macro_distance_and_use_midpoint_quadrature():
    params = _lossless_params(solar_area=1.0)

    def clock_ghi(_distance_m, clock_s):
        return clock_s

    result = simulate(
        [0.0],
        10.0,
        0.0,
        _constant_profile(0.0),
        clock_ghi,
        params,
        integration_dt=3.0,
        initial_soc_J=0.0,
    )

    assert np.allclose(result.traces["time_s"], [0.0, 2.5, 5.0, 7.5, 10.0])
    assert np.allclose(result.traces["clock_s"], [0.0, 2.5, 5.0, 7.5, 10.0])
    assert np.allclose(result.traces["sample_time_s"], [1.25, 3.75, 6.25, 8.75])
    assert np.allclose(result.traces["ghi"], [1.25, 3.75, 6.25, 8.75])
    assert result.final_distance_m == pytest.approx(0.0)
    # Midpoint quadrature exactly integrates this linear 0..10 W ramp.
    assert result.final_soc_J == pytest.approx(50.0)


def test_interval_grade_callback_conserves_potential_energy_across_hills():
    params = _lossless_params()

    def elevation(distance_m):
        return 0.1 * distance_m + 50.0 * np.sin(2.0 * np.pi * distance_m / 1_000.0)

    def interval_grade(start_distance_m, end_distance_m):
        path_distance_m = end_distance_m - start_distance_m
        height_change_m = elevation(end_distance_m) - elevation(start_distance_m)
        return np.degrees(np.arcsin(height_change_m / path_distance_m))

    result = simulate(
        [10.0],
        100.0,
        0.0,
        interval_grade,
        _constant_profile(0.0),
        params,
        integration_dt=30.0,
    )

    expected_grade_energy_J = (
        params.mass
        * params.gravity_const
        * (elevation(result.final_distance_m) - elevation(0.0))
    )
    assert np.sum(result.traces["E_grade_J"]) == pytest.approx(
        expected_grade_energy_J
    )


def test_terrain_breakpoints_preserve_uphill_downhill_power_nonlinearity():
    params = _lossless_params()
    route_distance_m = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
    elevation_m = np.array([0.0, 50.0, 0.0, 50.0, 0.0])

    def interval_grade(start_distance_m, end_distance_m):
        start_elevation_m = np.interp(
            start_distance_m, route_distance_m, elevation_m
        )
        end_elevation_m = np.interp(end_distance_m, route_distance_m, elevation_m)
        sine = (end_elevation_m - start_elevation_m) / (
            end_distance_m - start_distance_m
        )
        return np.degrees(np.arcsin(sine))

    interval_grade.breakpoints_m = route_distance_m
    coarse = simulate(
        [10.0],
        40.0,
        0.0,
        interval_grade,
        _constant_profile(0.0),
        params,
        integration_dt=40.0,
    )
    fine = simulate(
        [10.0],
        40.0,
        0.0,
        interval_grade,
        _constant_profile(0.0),
        params,
        integration_dt=3.0,
    )

    # Net elevation is zero, but with no regen each 50 m climb still costs
    # m*g*dh while the matching descents are dissipated.
    expected_draw_J = 2.0 * params.mass * params.gravity_const * 50.0
    assert np.allclose(coarse.traces["time_s"], [0.0, 10.0, 20.0, 30.0, 40.0])
    assert np.sum(coarse.traces["E_grade_J"]) == pytest.approx(0.0)
    assert params.bat_max_energy - coarse.final_soc_J == pytest.approx(expected_draw_J)
    assert fine.final_soc_J == pytest.approx(coarse.final_soc_J)


def test_constant_conditions_are_energy_invariant_to_internal_substepping():
    params = VehicleParams(solar_area=0.0, aux_power_W=25.0)
    speeds = np.array([12.0, 18.0])
    args = (
        speeds,
        60.0,
        50.0,
        _constant_profile(2.0),
        _constant_profile(0.0),
        params,
    )

    coarse = simulate(*args)
    fine = simulate(*args, integration_dt=7.0)

    assert fine.final_distance_m == pytest.approx(coarse.final_distance_m)
    assert fine.final_soc_J == pytest.approx(coarse.final_soc_J)
    assert fine.traces["time_s"][-1] == pytest.approx(120.0)


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf])
def test_simulation_rejects_invalid_timestep(dt):
    with pytest.raises(ValueError, match="timestep"):
        simulate([10.0], dt, 0.0, _constant_profile(0.0), _constant_profile(0.0))


@pytest.mark.parametrize("speed", [-0.1, np.nan, np.inf])
def test_simulation_rejects_nonphysical_speed(speed):
    with pytest.raises(ValueError, match="Speed"):
        simulate([speed], 1.0, 0.0, _constant_profile(0.0), _constant_profile(0.0))


def test_simulation_rejects_finite_inputs_that_overflow_the_power_model():
    with pytest.raises(ValueError, match="overflowed"):
        simulate([1e200], 1.0, 0.0, _constant_profile(0.0), _constant_profile(0.0))


@pytest.mark.parametrize(
    "params, message",
    [
        (VehicleParams(drive_eff=0.0), "Drivetrain efficiency"),
        (VehicleParams(drive_eff=1.01), "Drivetrain efficiency"),
        (VehicleParams(regen_eff=-0.1), "Regenerative efficiency"),
        (VehicleParams(regen_eff=1.01), "Regenerative efficiency"),
        (VehicleParams(panel_eff=1.01), "Panel efficiency"),
        (VehicleParams(mass=0.0), "mass"),
    ],
)
def test_simulation_rejects_nonphysical_vehicle_parameters(params, message):
    with pytest.raises(ValueError, match=message):
        simulate([10.0], 1.0, 0.0, _constant_profile(0.0), _constant_profile(0.0), params)


def test_profile_callbacks_may_return_scalars_but_must_return_finite_values():
    result = simulate([10.0, 10.0], 1.0, 0.0, lambda _d: 0.0, lambda _d: 0.0)
    assert result.traces["theta_deg"].shape == (2,)
    assert result.traces["ghi"].shape == (2,)

    with pytest.raises(ValueError, match="Road-grade angle values must be finite"):
        simulate([10.0], 1.0, 0.0, lambda _d: np.nan, lambda _d: 0.0)


def test_clock_aware_irradiance_callback_does_not_hide_internal_type_error():
    def broken_model(_distance_m, _clock_s):
        raise TypeError("irradiance model bug")

    with pytest.raises(TypeError, match="irradiance model bug"):
        simulate([10.0], 1.0, 0.0, _constant_profile(0.0), broken_model)


def test_interval_grade_callback_does_not_hide_internal_type_error():
    def broken_model(_start_distance_m, _end_distance_m):
        raise TypeError("grade model bug")

    with pytest.raises(TypeError, match="grade model bug"):
        simulate([10.0], 1.0, 0.0, broken_model, _constant_profile(0.0))


@pytest.mark.parametrize("initial_soc_J", [-1.0, 1_000_000_001.0, np.nan])
def test_initial_battery_energy_must_be_inside_pack_capacity(initial_soc_J):
    params = _lossless_params()
    with pytest.raises(ValueError, match="Initial battery energy"):
        simulate(
            [0.0],
            1.0,
            0.0,
            _constant_profile(0.0),
            _constant_profile(0.0),
            params,
            initial_soc_J=initial_soc_J,
        )

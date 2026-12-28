from dataclasses import replace

import numpy as np
import pytest
from lap_helpers import (
    BUFFER,
    CAR,
    CAR_NO_REGEN,
    LAM,
    U,
    V,
    first_start,
    kinds_between,
    last_end,
    longest,
    speed_at,
)

from fsgp.car import CarModel
from fsgp.lap import theory
from fsgp.lap.dp import DPSettings, solve_lap, solve_segment
from fsgp.lap.simulate import Phase, PhaseSimulator
from fsgp.track import feature, from_grades, level, sinusoid


@pytest.fixture(scope="module")
def case1():
    return solve_lap(level(1000.0), CAR, LAM)


@pytest.fixture(scope="module")
def case3():
    return solve_lap(feature([(200.0, 0.05)], buffer_m=BUFFER), CAR, LAM)


@pytest.fixture(scope="module")
def track4():
    return feature([(200.0, -0.05)], buffer_m=BUFFER)


@pytest.fixture(scope="module")
def case4a(track4):
    return solve_lap(track4, CAR_NO_REGEN, LAM)


@pytest.fixture(scope="module")
def case4b(track4):
    return solve_lap(track4, CAR, LAM)


@pytest.fixture(scope="module")
def track5():
    return feature([(1000.0, -0.04)], buffer_m=BUFFER)


@pytest.fixture(scope="module")
def case5a(track5):
    return solve_lap(track5, CAR, LAM)


@pytest.fixture(scope="module")
def case5b(track5):
    return solve_lap(track5, CAR_NO_REGEN, LAM)


@pytest.fixture(scope="module")
def case6():
    return solve_lap(
        feature([(200.0, 0.05), (200.0, -0.05)], buffer_m=BUFFER), CAR, LAM
    )


@pytest.fixture(scope="module")
def case8():
    track = feature([(100.0, 0.0)], buffer_m=BUFFER).with_speed_limit(
        BUFFER, BUFFER + 100.0, 12.0
    )
    return solve_lap(track, CAR, LAM)


@pytest.fixture(scope="module")
def case9():
    return solve_lap(sinusoid(2000.0, 2.0), CAR, LAM)


@pytest.fixture(scope="module")
def case10():
    return solve_lap(sinusoid(2000.0, 20.0), CAR, LAM)


def test_case1_level_hold(case1):
    sol = case1
    one_cell = (sol.k_grid_j[1] - sol.k_grid_j[0]) / (CAR.mass_kg * 15.0)
    assert np.all(np.abs(sol.speed_mps - 15.00) <= one_cell)
    assert sol.bus_energy_j == pytest.approx(32_540.0, rel=0.002)
    assert sol.lap_time_s == pytest.approx(66.67, abs=0.01)
    assert sol.brake_work_j == 0.0
    assert sol.closure_residual_j == pytest.approx(0.0, abs=1e-6)


def test_case3_climb(case3):
    sol = case3
    foot, top = BUFFER, BUFFER + 200.0
    power = longest(sol, "power")
    assert foot - power.start_m == pytest.approx(45.0, abs=20.0)
    assert speed_at(sol, foot) == pytest.approx(15.94, abs=0.15)
    assert speed_at(sol, top) == pytest.approx(14.00, abs=0.15)
    assert power.end_m - top == pytest.approx(40.0, abs=20.0)
    assert power.v_end_mps == pytest.approx(V, abs=0.05)
    assert longest(sol, "hold").start_m == pytest.approx(power.end_m, abs=10.0)
    assert sol.brake_work_j == 0.0


def test_case4a_descent_without_regen(case4a):
    sol = case4a
    crest, bottom = BUFFER, BUFFER + 200.0
    coast = longest(sol, "coast")
    assert crest - coast.start_m == pytest.approx(312.0, abs=50.0)
    assert speed_at(sol, crest) == pytest.approx(12.85, abs=0.2)
    assert speed_at(sol, bottom) == pytest.approx(17.84, abs=0.2)
    assert coast.end_m - bottom == pytest.approx(410.0, abs=50.0)
    assert sol.brake_work_j == 0.0


def test_case4b_regen_available_changes_nothing(case4a, case4b):
    assert np.max(np.abs(case4b.speed_mps - case4a.speed_mps)) < 0.01
    assert case4b.regen_energy_j < 1.0
    assert case4b.brake_work_j == 0.0


def test_case5a_regen_hold_on_long_descent(case5a):
    sol = case5a
    crest, bottom = BUFFER, BUFFER + 1000.0
    lift = first_start(sol, "coast", after_m=crest - 1000.0, before_m=crest)
    assert crest - lift == pytest.approx(506.0, abs=50.0)
    assert speed_at(sol, crest) == pytest.approx(11.51, abs=0.2)
    hold = longest(sol, "regen_hold")
    assert hold.start_m - crest == pytest.approx(210.0, abs=50.0)
    assert hold.v_start_mps == pytest.approx(16.02, abs=0.1)
    assert U == pytest.approx(16.02, abs=0.01)
    assert hold.mean_force_n == pytest.approx(-84.5, abs=3.0)
    release = last_end(sol, ("regen", "regen_hold", "regen_partial"), before_m=bottom)
    assert release - hold.start_m == pytest.approx(448.0, abs=50.0)
    assert bottom - release == pytest.approx(342.0, abs=50.0)
    assert speed_at(sol, bottom) == pytest.approx(20.85, abs=0.2)
    back = longest(sol, "coast")
    assert back.start_m == pytest.approx(release, abs=10.0)
    assert back.end_m - bottom == pytest.approx(828.0, abs=50.0)


def test_case5b_long_descent_without_regen(case5a, case5b):
    sol = case5b
    crest, bottom = BUFFER, BUFFER + 1000.0
    assert kinds_between(sol, crest, bottom) == {"coast"}
    lift_b = first_start(sol, "coast", after_m=crest - 1500.0, before_m=crest)
    lift_a = first_start(case5a, "coast", after_m=crest - 1000.0, before_m=crest)
    assert lift_b < lift_a
    assert speed_at(sol, crest) >= 7.68
    assert sol.brake_work_j == 0.0


def test_case6_climb_then_descent(case6):
    sol = case6
    foot, crest, bottom = BUFFER, BUFFER + 200.0, BUFFER + 400.0
    power = longest(sol, "power")
    assert foot - power.start_m == pytest.approx(30.0, abs=30.0)
    assert speed_at(sol, foot) == pytest.approx(15.65, abs=0.2)
    coast = longest(sol, "coast")
    assert crest - coast.start_m == pytest.approx(51.0, abs=30.0)
    assert coast.v_start_mps == pytest.approx(14.21, abs=0.2)
    assert speed_at(sol, crest) == pytest.approx(11.91, abs=0.2)
    assert speed_at(sol, bottom) == pytest.approx(17.24, abs=0.2)
    assert coast.end_m - bottom == pytest.approx(325.0, abs=30.0)
    assert sol.regen_energy_j < 1.0


def test_case7a_hold_speed_with_array():
    p_s = 300.0
    car = CAR.replace(battery_efficiency=1.0)
    sol = solve_lap(level(1000.0), car, LAM, net_array_power_w=p_s)
    expected = (car.drive_efficiency * (LAM - p_s) / (2 * car.c2_n_per_mps2)) ** (1 / 3)
    assert np.all(np.abs(sol.speed_mps - expected) <= 0.05)


def test_case7a_600w_is_ill_posed_at_lambda_511():
    car = CAR.replace(battery_efficiency=1.0)
    settings = DPSettings(v_min_mps=2.0)
    sol = solve_lap(level(1000.0), car, LAM, net_array_power_w=600.0, settings=settings)
    assert np.median(sol.speed_mps) < 2.0 + 0.01
    assert theory.lambda_for_hold_speed(car, 2.0, 600.0) > LAM


@pytest.mark.parametrize(
    "p_s, expected, battery",
    [(300.0, 16.65, "discharging"), (500.0, 15.18, "zero"), (800.0, 11.68, "charging")],
)
def test_case7b_array_band(p_s, expected, battery):
    sol = solve_lap(level(1000.0), CAR, 1000.0, net_array_power_w=p_s)
    assert np.all(np.abs(sol.speed_mps - expected) <= 0.1)
    p_b = sol.battery_power_w
    if battery == "discharging":
        assert np.all(p_b > 5.0)
    elif battery == "zero":
        assert np.all(np.abs(p_b) <= 5.0)
    else:
        assert np.all(p_b < -5.0)


def test_case7c_sun_and_shade_plateaus():
    track = level(10_000.0)
    p_aux = 30.0
    p_s = np.where(track.cell_mid_m < 5000.0, 800.0, 0.0)
    car = CAR.replace(battery_efficiency=1.0, aux_power_w=p_aux)
    sol = solve_lap(track, car, 1281.6, net_array_power_w=p_s - car.aux_power_w)
    x = sol.distance_m
    sun = np.median(sol.speed_mps[(x > 1500.0) & (x < 3500.0)])
    shade = np.median(sol.speed_mps[(x > 6500.0) & (x < 8500.0)])
    np.testing.assert_allclose(sol.bus_power_w - sol.battery_power_w, p_s - p_aux)
    assert sun == pytest.approx(15.00, abs=0.1)
    assert shade == pytest.approx(20.53, abs=0.1)


def test_case8_speed_limit_zone(case8):
    sol = case8
    entry, exit_ = BUFFER, BUFFER + 100.0
    before = sol.distance_m < entry
    near_hold = sol.distance_m[before & (sol.speed_mps > V - 0.1)][-1]
    coasted = 0.1 * CAR.mass_kg * V / theory.Resistance.of(CAR).r(V)
    assert entry - near_hold + coasted == pytest.approx(435.5, abs=30.0)
    zone = (sol.distance_m[:-1] >= entry) & (sol.distance_m[1:] <= exit_)
    assert np.all(np.abs(sol.speed_mps[:-1][zone] - 12.0) < 1e-6)
    assert np.all(np.abs(sol.motor_force_n[zone] - 25.1) < 0.05)
    power = first_start(sol, "power", after_m=exit_ - 1e-6)
    assert power == pytest.approx(exit_, abs=1e-6)
    regained = last_end(sol, "power", after_m=exit_)
    assert regained - exit_ == pytest.approx(102.0, abs=30.0)
    assert sol.brake_work_j == 0.0
    assert np.all(sol.speed_mps <= sol.track.node_speed_limit_mps + 1e-6)


def test_case9_gentle_hills_hold(case9):
    sol = case9
    assert np.all(np.abs(sol.speed_mps - 15.00) < 0.05)
    assert np.ptp(sol.speed_mps) < 0.05
    assert sol.bus_energy_j == pytest.approx(65_080.0, rel=0.002)
    assert np.all(sol.motor_force_n > 0.0)


def _closure(sol):
    dx = sol.track.cell_length_m
    wheel = np.sum(sol.motor_force_n) * dx
    resist = sol.rolling_work_j + sol.aero_work_j + sol.cornering_work_j
    rhs = resist + sol.brake_work_j - sol.grade_work_j + sol.closure_residual_j
    f = sol.motor_force_n
    model = np.where(
        f >= 0.0,
        f / sol.car.drive_efficiency,
        f * sol.car.regen_efficiency * sol.car.battery_efficiency,
    )
    return wheel, rhs, float(np.sum(model) * dx)


@pytest.mark.parametrize("name", ["case5a", "case8", "case10"])
def test_case10_energy_closure(name, request):
    sol = request.getfixturevalue(name)
    wheel, rhs, battery = _closure(sol)
    assert wheel == pytest.approx(rhs, rel=1e-3)
    assert sol.objective_energy_j == pytest.approx(battery, rel=1e-3)
    if sol.track.closed:
        assert abs(sol.grade_work_j) < 1e-6
        assert np.sum(sol.motor_force_n) * sol.track.cell_length_m == pytest.approx(
            sol.rolling_work_j + sol.aero_work_j + sol.brake_work_j, rel=1e-3
        )


@pytest.mark.parametrize(
    "regen, switch_mps, coast_m, after",
    [(True, 11.04, 572.8, "regen"), (False, 7.68, 1018.9, "brake")],
)
def test_case11_stop_from_hold(regen, switch_mps, coast_m, after):
    car = CAR if regen else CAR_NO_REGEN
    track = level(3000.0)
    sol = solve_segment(
        track,
        car,
        LAM,
        v_start_mps=V,
        v_end_mps=0.0,
        settings=DPSettings(v_min_mps=0.0),
    )
    assert sol.speed_mps[-1] == pytest.approx(0.0, abs=1e-6)
    coast = longest(sol, "coast")
    assert coast.v_start_mps == pytest.approx(V, abs=0.05)
    assert coast.v_end_mps == pytest.approx(switch_mps, abs=0.2)
    assert coast.length_m == pytest.approx(coast_m, rel=0.05)
    nxt = first_start(sol, ("regen", "brake"), after_m=coast.end_m - 1e-6)
    assert nxt == pytest.approx(coast.end_m)
    assert first_start(sol, after, after_m=coast.end_m - 1e-6) == pytest.approx(
        coast.end_m
    )
    if not regen:
        assert sol.regen_energy_j == 0.0


def test_case13_costate_on_drive_hold(case1):
    assert np.median(case1.costate) == pytest.approx(1.0526, rel=0.02)


def test_case13_costate_on_regen_hold(case5a):
    hold = longest(case5a, "regen_hold")
    x = case5a.distance_m
    inside = (x > hold.start_m + 20.0) & (x < hold.end_m - 20.0)
    assert np.median(case5a.costate[inside]) == pytest.approx(0.864, rel=0.02)


def test_costate_lies_between_bounds_while_coasting(case4b):
    coast = longest(case4b, "coast")
    x = case4b.distance_m
    inside = (x > coast.start_m + 20.0) & (x < coast.end_m - 20.0)
    mu = case4b.costate[inside]
    assert np.all(mu < 1.0 / CAR.drive_efficiency + 0.01)
    assert np.all(mu > CAR.battery_efficiency * CAR.regen_efficiency - 0.01)


def test_solution_carries_phase2_to_phase4_outputs(case5a):
    sol = case5a
    n = sol.track.n_cells
    assert sol.cost_to_go_j.shape == (n + 1, len(sol.k_grid_j))
    assert sol.power_squared_integral_w2s == pytest.approx(
        float(np.sum(sol.bus_power_w**2 * sol.dt_s))
    )
    assert sol.power_squared_integral_w2s > 0.0
    assert sol.energy_swing_j > 0.0
    assert sol.rolling_work_j > 0.0 and sol.aero_work_j > 0.0
    assert sol.cost_j == pytest.approx(sol.objective_energy_j + LAM * sol.lap_time_s)
    for i in (0, 150, 220, 260, 400):
        f, b, k1 = sol.policy(i, sol.kinetic_j[i])
        assert k1[0] == pytest.approx(sol.kinetic_j[i + 1], abs=1e-6)
    k_fast = CarModel(CAR).kinetic(13.0)
    f, b, k1 = sol.policy(200, k_fast)
    assert b[0] == 0.0 and f[0] <= 0.0


def test_energy_swing_is_zero_without_regen_or_array(case4a):
    assert case4a.energy_swing_j == pytest.approx(0.0, abs=1e-6)


def test_custom_top_speed_sets_the_grid():
    sol = solve_lap(
        level(500.0), CAR, LAM, settings=DPSettings(n_k=200, v_max_mps=20.0)
    )
    assert sol.k_grid_j[-1] == pytest.approx(CarModel(CAR).kinetic(20.0))
    assert np.all(np.abs(sol.speed_mps - theory.hold_speed(CAR, LAM)) < 0.1)


def test_hold_with_linear_drag():
    car = CAR.replace(linear_drag_n_per_mps=0.5)
    sol = solve_lap(level(1000.0), car, LAM)
    c2 = 0.072
    roots = np.roots([2 * c2, 0.5, 0.0, -car.drive_efficiency * LAM])
    v = float(roots[np.isreal(roots)].real.max())
    drag = 300.0 * 9.81 * 0.005 + 0.5 * v + c2 * v**2
    assert np.all(np.abs(sol.speed_mps - v) < 0.05)
    assert sol.bus_energy_j == pytest.approx(drag * 1000.0 / 0.95, rel=0.002)


def test_hold_with_cornering_drag():
    kc, kappa = 1e-4, 0.01
    car = CAR.replace(cornering_drag_coeff_n_m2_per_j2=kc)
    track = replace(level(1000.0), curvature_1pm=np.full(100, kappa))
    sol = solve_lap(track, car, LAM)
    c4 = kc * (300.0 / 2) ** 2 * kappa**2
    roots = np.roots([4 * c4, 0.0, 2 * 0.072, 0.0, 0.0, -0.95 * LAM])
    v = float(roots[np.isreal(roots)].real.max())
    assert v < V - 1.0
    assert np.all(np.abs(sol.speed_mps - v) < 0.05)
    assert sol.cornering_work_j == pytest.approx(c4 * v**4 * 1000.0, rel=0.02)


@pytest.mark.parametrize("lam", [500.0, 1500.0])
def test_uniform_speed_limit_is_held_exactly(lam):
    track = level(1000.0).with_speed_limit(0.0, 1000.0, 10.0)
    sol = solve_lap(track, CAR, lam)
    np.testing.assert_allclose(sol.speed_mps, 10.0, atol=1e-6)
    assert sol.lap_time_s == pytest.approx(100.0)


@pytest.mark.parametrize("car", [CAR, CAR_NO_REGEN])
def test_policy_brakes_to_a_uniform_speed_limit(car):
    track = level(1000.0).with_speed_limit(0.0, 1000.0, 12.0)
    sol = solve_lap(track, car, LAM)
    model = CarModel(CAR)
    _, brake, k1 = sol.policy(20, model.kinetic([12.2, 13.0, 15.0]))
    np.testing.assert_allclose(model.speed(k1), 12.0, atol=1e-6)
    assert brake[-1] > 0.0


def test_policy_does_its_best_when_no_legal_control_exists():
    track = level(1000.0).with_speed_limit(500.0, 600.0, 8.0)
    sol = solve_lap(track, CAR, LAM)
    model = CarModel(CAR)
    force, brake, k1 = sol.policy(49, model.kinetic(20.0))
    mean_speed = 0.5 * (20.0 + model.speed(k1)[0])
    assert force[0] * mean_speed == pytest.approx(-CAR.regen_power_max_w)
    assert brake[0] == pytest.approx(CAR.brake_force_max_n)
    assert 8.0 < model.speed(k1)[0] < 20.0


@pytest.mark.parametrize("lam", [4500.0, 8000.0, 12_000.0])
def test_fast_lap_at_the_brake_limit_is_not_refused(lam):
    track = (
        sinusoid(2000.0, 20.0)
        .with_speed_limit(300.0, 400.0, 9.0)
        .with_speed_limit(1500.0, 1600.0, 10.0)
    )
    without_regen = solve_lap(track, CAR_NO_REGEN, lam)
    sol = solve_lap(track, CAR, lam)
    assert sol.cost_j <= without_regen.cost_j
    assert np.all(sol.speed_mps <= track.node_speed_limit_mps + 1e-6)
    assert np.max(sol.brake_force_n) <= CAR.brake_force_max_n + 1e-3


@pytest.mark.parametrize(
    "track, speeds",
    [
        (level(200.0), {"v_start_mps": 10.0, "v_end_mps": 25.0}),
        (level(20.0), {"v_start_mps": 25.0, "v_end_mps": 0.0}),
        (level(500.0).with_speed_limit(20.0, 200.0, 8.0), {"v_start_mps": 25.0}),
        (level(500.0).with_speed_limit(0.0, 500.0, 12.0), {"v_start_mps": 15.0}),
        (
            level(1000.0).with_speed_limit(900.0, 1000.0, 12.0),
            {"v_start_mps": 12.0, "v_end_mps": 12.05},
        ),
        (from_grades([(500.0, 0.08)]), {"v_start_mps": 10.0}),
    ],
    ids=["too_fast", "too_short_stop", "limit_ahead", "start_over", "end_over", "hill"],
)
def test_impossible_segment_is_refused(track, speeds):
    with pytest.raises(RuntimeError, match="no feasible"):
        solve_segment(track, CAR, LAM, settings=DPSettings(v_min_mps=0.0), **speeds)


def test_segment_with_free_start_respects_the_first_limit():
    track = level(1000.0).with_speed_limit(0.0, 100.0, 10.0)
    sol = solve_segment(track, CAR, LAM)
    assert sol.speed_mps[0] == pytest.approx(10.0)
    assert np.all(sol.speed_mps <= track.node_speed_limit_mps + 1e-6)


def test_open_track_lap_respects_a_limit_at_its_end():
    track = feature([(200.0, -0.05)], buffer_m=1000.0)
    track = track.with_speed_limit(2150.0, 2200.0, 10.0)
    sol = solve_lap(track, CAR, LAM)
    assert np.all(sol.speed_mps <= track.node_speed_limit_mps + 1e-6)
    assert sol.closure_residual_j == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "v_start, v_end", [(15.0, 15.0), (10.0, 12.0), (15.0, 0.0), (15.0, 3.0)]
)
def test_policy_follows_the_plan_to_a_fixed_end_speed(v_start, v_end):
    sol = solve_segment(
        level(1000.0),
        CAR,
        LAM,
        v_start_mps=v_start,
        v_end_mps=v_end,
        settings=DPSettings(v_min_mps=0.0),
    )
    last = sol.track.n_cells - 1
    force, brake, k1 = sol.policy(last, sol.kinetic_j[last])
    assert CarModel(CAR).speed(k1)[0] == pytest.approx(v_end, abs=1e-3)
    assert force[0] == pytest.approx(sol.motor_force_n[last], abs=1e-3)
    assert brake[0] == pytest.approx(sol.brake_force_n[last], abs=1e-3)


def test_policy_uses_full_power_when_too_slow_for_a_climb():
    track = from_grades([(500.0, 0.0), (100.0, 0.1), (400.0, 0.0)], closed=False)
    sol = solve_segment(track, CAR, LAM, v_start_mps=15.0)
    model = CarModel(CAR)
    force, brake, _ = sol.policy(50, model.kinetic(4.0))
    assert force[0] == pytest.approx(CAR.drive_force_max_n)
    assert brake[0] == 0.0


@pytest.mark.parametrize(
    "track, car, lam, regen",
    [
        (
            level(2000.0).with_speed_limit(10.0, 60.0, 8.0),
            CAR.replace(brake_force_max_n=1000.0),
            8000.0,
            False,
        ),
        (level(1000.0).with_speed_limit(0.0, 50.0, 1.5), CAR, LAM, True),
        (sinusoid(2000.0, 5.0), CAR.replace(brake_force_max_n=0.0), LAM, False),
        (sinusoid(2000.0, 5.0), CAR.replace(brake_force_max_n=0.0), 12_000.0, False),
    ],
    ids=["corner_after_start", "slow_start", "no_brakes", "no_brakes_fast"],
)
def test_drivable_lap_is_found_wherever_it_starts(track, car, lam, regen):
    if not regen:
        car = car.replace(regen_efficiency=0.0)
    sol = solve_lap(track, car, lam)
    assert sol.closure_residual_j == pytest.approx(0.0, abs=1e-6)
    assert np.all(sol.speed_mps <= track.node_speed_limit_mps + 1e-6)
    assert np.max(sol.brake_force_n) <= car.brake_force_max_n + 1e-3


@pytest.mark.parametrize("regen", [True, False])
def test_power_limits_hold_on_average_in_every_cell(regen):
    track = sinusoid(2000.0, 40.0).with_speed_limit(1000.0, 1060.0, 6.0)
    car = CAR.replace(drive_force_max_n=600.0, regen_force_max_n=600.0)
    if not regen:
        car = car.replace(regen_efficiency=0.0)
    sol = solve_lap(track, car, 4000.0)
    mean_speed = 0.5 * (sol.speed_mps[1:] + sol.speed_mps[:-1])
    wheel_power = sol.motor_force_n * mean_speed
    assert np.max(wheel_power) == pytest.approx(car.drive_power_max_w, rel=1e-4)
    if regen:
        assert np.min(wheel_power) == pytest.approx(-car.regen_power_max_w, rel=1e-4)


def test_full_power_acceleration_matches_the_reference():
    track = level(300.0)
    car = CAR.replace(drive_force_max_n=600.0, drive_power_max_w=5000.0)
    sol = solve_segment(track, car, 50_000.0, v_start_mps=3.0)
    ref = PhaseSimulator(track, car, 50_000.0).run([Phase("power")], 3.0)
    for x in (50.0, 100.0, 200.0):
        assert speed_at(sol, x) == pytest.approx(ref.speed_at(x), abs=0.05)


def test_full_power_out_of_a_corner_is_one_phase():
    track = level(1500.0).with_speed_limit(700.0, 760.0, 8.0)
    for force_max_n in (220.0, 600.0):
        sol = solve_lap(track, CAR.replace(drive_force_max_n=force_max_n), 3000.0)
        assert kinds_between(sol, 760.0, 1400.0) == {"power"}


def test_full_power_up_a_steep_climb_is_exactly_the_limit():
    track = from_grades([(400.0, 0.0), (200.0, 0.14), (400.0, 0.0), (200.0, -0.14)])
    track = track.with_speed_limit(380.0, 400.0, 3.0)
    car = CAR.replace(drive_power_max_w=1000.0, drive_force_max_n=500.0)
    sol = solve_lap(track, car, 600.0)
    speed = sol.speed_mps
    climb = (track.cell_mid_m > 410.0) & (track.cell_mid_m < 590.0)
    power = sol.motor_force_n * 0.5 * (speed[1:] + speed[:-1])
    np.testing.assert_allclose(power[climb], 1000.0, rtol=1e-9)

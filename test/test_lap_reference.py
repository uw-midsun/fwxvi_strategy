import numpy as np
import pytest
from lap_helpers import BUFFER, CAR, CAR_NO_REGEN, LAM, U, V
from scipy.optimize import brentq

from fsgp.lap import theory
from fsgp.lap.dp import solve_lap
from fsgp.lap.simulate import Phase, PhaseSimulator, hold_cost, optimize_switches
from fsgp.track import feature, level


def _excess(track, cost):
    ideal, _ = hold_cost(CAR, LAM, track, V)
    return cost - ideal


@pytest.fixture(scope="module")
def ref3():
    track = feature([(200.0, 0.05)], buffer_m=BUFFER)
    sim = PhaseSimulator(track, CAR, LAM)

    def fam(p):
        return sim.run(
            [
                Phase("hold", until_x_m=p[0]),
                Phase("power", until_v_mps=V, direction=+1),
                Phase("hold"),
            ],
            V,
        )

    p, cost = optimize_switches(lambda p: fam(p).cost_j, [1950.0], [(1700.0, 2000.0)])
    return track, fam(p), cost


def test_reference_case3(ref3):
    _, r, _ = ref3
    foot, top = BUFFER, BUFFER + 200.0
    assert foot - r.switch_x_m[0] == pytest.approx(45.0, abs=1.0)
    assert r.speed_at(foot) == pytest.approx(15.94, abs=0.01)
    assert r.speed_at(top) == pytest.approx(14.00, abs=0.01)
    assert r.switch_x_m[1] - top == pytest.approx(40.0, abs=1.0)


@pytest.fixture(scope="module")
def ref4():
    track = feature([(200.0, -0.05)], buffer_m=BUFFER)
    sim = PhaseSimulator(track, CAR, LAM)

    def fam(p):
        return sim.run(
            [
                Phase("hold", until_x_m=p[0]),
                Phase("coast", until_v_mps=V, direction=-1),
                Phase("hold"),
            ],
            V,
        )

    p, cost = optimize_switches(lambda p: fam(p).cost_j, [1700.0], [(1200.0, 2000.0)])
    return track, sim, fam(p), cost


def test_reference_case4a(ref4):
    _, _, r, _ = ref4
    crest, bottom = BUFFER, BUFFER + 200.0
    assert crest - r.switch_x_m[0] == pytest.approx(312.0, abs=1.0)
    assert r.speed_at(crest) == pytest.approx(12.85, abs=0.01)
    assert r.speed_at(bottom) == pytest.approx(17.84, abs=0.01)
    assert r.switch_x_m[1] - bottom == pytest.approx(410.0, abs=1.0)
    assert r.brake_work_j == 0.0
    assert r.regen_bus_energy_j == 0.0


def test_reference_case4c_forced_profiles(ref4):
    track, sim, _, cost = ref4
    crest = BUFFER
    optimal = _excess(track, cost)
    lift = _excess(
        track,
        sim.run(
            [
                Phase("hold", until_x_m=crest),
                Phase("coast", until_v_mps=V, direction=-1),
                Phase("hold"),
            ],
            V,
        ).cost_j,
    )
    on_regen = _excess(track, sim.run([Phase("hold")], V).cost_j)
    on_brakes = _excess(track, sim.run([Phase("brake_hold")], V).cost_j)
    assert optimal == pytest.approx(450.0, rel=0.05)
    assert lift == pytest.approx(1030.0, rel=0.05)
    assert on_regen == pytest.approx(4390.0, rel=0.05)
    assert on_brakes == pytest.approx(24_500.0, rel=0.05)
    assert optimal < lift < on_regen < on_brakes


@pytest.mark.parametrize("shift_m", [-100.0, 100.0])
def test_coasting_100_m_early_or_late_costs_little(ref4, shift_m):
    _, sim, r, cost = ref4
    shifted = sim.run(
        [
            Phase("hold", until_x_m=r.switch_x_m[0] + shift_m),
            Phase("coast", until_v_mps=V, direction=-1),
            Phase("hold"),
        ],
        V,
    )
    assert 0.0 < shifted.cost_j - cost < 100.0


def test_dp_matches_reference_case4(ref4):
    track, _, _, cost = ref4
    sol = solve_lap(track, CAR, LAM)
    assert sol.cost_j == pytest.approx(cost, abs=10.0)
    assert _excess(track, sol.cost_j) == pytest.approx(_excess(track, cost), rel=0.02)


@pytest.fixture(scope="module")
def ref5():
    track = feature([(1000.0, -0.04)], buffer_m=BUFFER)
    sim = PhaseSimulator(track, CAR, LAM)

    def fam(p):
        return sim.run(
            [
                Phase("hold", until_x_m=p[0]),
                Phase("coast", until_v_mps=U, direction=+1),
                Phase("hold", until_x_m=p[1]),
                Phase("coast", until_v_mps=V, direction=-1),
                Phase("hold"),
            ],
            V,
        )

    p, cost = optimize_switches(
        lambda p: fam(p).cost_j, [1500.0, 2650.0], [(1000.0, 2000.0), (2000.0, 3000.0)]
    )
    return track, fam(p), p, cost


def test_reference_case5a(ref5):
    _, r, p, _ = ref5
    crest, bottom = BUFFER, BUFFER + 1000.0
    assert crest - p[0] == pytest.approx(506.0, abs=2.0)
    assert r.speed_at(crest) == pytest.approx(11.51, abs=0.01)
    assert r.switch_x_m[1] - crest == pytest.approx(210.0, abs=2.0)
    assert r.switch_v_mps[1] == pytest.approx(16.02, abs=0.01)
    hold_force = r.force_n[r.phase_index == 2]
    assert np.median(hold_force) == pytest.approx(-84.5, abs=0.5)
    assert p[1] - r.switch_x_m[1] == pytest.approx(448.0, abs=2.0)
    assert bottom - p[1] == pytest.approx(342.0, abs=2.0)
    assert r.speed_at(bottom) == pytest.approx(20.85, abs=0.01)
    assert r.switch_x_m[3] - bottom == pytest.approx(828.0, abs=2.0)


def test_dp_matches_reference_case5a(ref5):
    track, _, _, cost = ref5
    sol = solve_lap(track, CAR, LAM)
    assert sol.cost_j == pytest.approx(cost, abs=15.0)


def test_reference_case5b():
    track = feature([(1000.0, -0.04)], buffer_m=BUFFER)
    sim = PhaseSimulator(track, CAR_NO_REGEN, LAM)

    def fam(p):
        return sim.run(
            [
                Phase("hold", until_x_m=p[0]),
                Phase("coast", until_v_mps=V, direction=-1),
                Phase("hold"),
            ],
            V,
        )

    p, cost = optimize_switches(lambda p: fam(p).cost_j, [1300.0], [(500.0, 2000.0)])
    r = fam(p)
    crest = BUFFER
    assert crest - p[0] > 506.0
    assert r.speed_at(crest) >= 7.68
    assert r.brake_work_j == 0.0
    sol = solve_lap(track, CAR_NO_REGEN, LAM)
    assert sol.cost_j == pytest.approx(cost, abs=15.0)


def test_reference_case6():
    track = feature([(200.0, 0.05), (200.0, -0.05)], buffer_m=BUFFER)
    sim = PhaseSimulator(track, CAR, LAM)

    def fam(p):
        return sim.run(
            [
                Phase("hold", until_x_m=p[0]),
                Phase("power", until_x_m=p[1]),
                Phase("coast", until_v_mps=V, direction=-1),
                Phase("hold"),
            ],
            V,
        )

    p, cost = optimize_switches(
        lambda p: fam(p).cost_j,
        [1970.0, 2150.0],
        [(1800.0, 2100.0), (2000.0, 2200.0)],
        step=10.0,
    )
    r = fam(p)
    foot, crest, bottom = BUFFER, BUFFER + 200.0, BUFFER + 400.0
    assert foot - p[0] == pytest.approx(30.0, abs=2.0)
    assert r.speed_at(foot) == pytest.approx(15.65, abs=0.01)
    assert crest - p[1] == pytest.approx(51.0, abs=2.0)
    assert r.speed_at(p[1]) == pytest.approx(14.21, abs=0.01)
    assert r.speed_at(crest) == pytest.approx(11.91, abs=0.05)
    assert r.speed_at(bottom) == pytest.approx(17.24, abs=0.05)
    assert r.switch_x_m[2] - bottom == pytest.approx(325.0, abs=3.0)
    assert r.regen_bus_energy_j == 0.0
    sol = solve_lap(track, CAR, LAM)
    assert sol.cost_j == pytest.approx(cost, abs=10.0)


def test_reference_case8():
    entry = BUFFER
    track = feature([(100.0, 0.0)], buffer_m=BUFFER).with_speed_limit(
        entry, entry + 100.0, 12.0
    )
    sim = PhaseSimulator(track, CAR, LAM)

    def coast_end(x1):
        r = sim.run(
            [Phase("hold", until_x_m=x1), Phase("coast", until_x_m=entry)],
            V,
            x_end_m=entry,
        )
        return r.v_mps[-1] - 12.0

    x1 = brentq(coast_end, entry - 800.0, entry - 100.0)
    r = sim.run(
        [
            Phase("hold", until_x_m=x1),
            Phase("coast", until_x_m=entry),
            Phase("hold", until_x_m=entry + 100.0),
            Phase("power", until_v_mps=V, direction=+1),
            Phase("hold"),
        ],
        V,
    )
    assert entry - x1 == pytest.approx(435.5, abs=1.0)
    assert r.force_n[r.phase_index == 2][1] == pytest.approx(25.1, abs=0.05)
    assert r.switch_x_m[3] - (entry + 100.0) == pytest.approx(102.0, abs=1.0)
    sol = solve_lap(track, CAR, LAM)
    assert sol.cost_j == pytest.approx(r.cost_j, abs=15.0)


@pytest.mark.parametrize("regen", [True, False])
def test_reference_case11_stop(regen):
    length = 3000.0
    car = CAR if regen else CAR_NO_REGEN
    sim = PhaseSimulator(level(length), car, LAM)
    hold_rate = theory.Resistance.of(car).r(V) / car.drive_efficiency + LAM / V

    def total(vs):
        phases = [Phase("coast", until_v_mps=vs, direction=-1)]
        if regen:
            phases.append(Phase("regen"))
        r = sim.run(phases, V, x_end_m=length)
        return hold_rate * (length - r.x_m[-1]) + r.cost_j, r

    (vs,), _ = optimize_switches(
        lambda p: total(p[0])[0], [10.0], [(3.0, 14.9)], xatol=1e-4
    )
    _, r = total(vs)
    if regen:
        assert vs == pytest.approx(11.04, abs=0.2)
        assert r.switch_x_m[0] == pytest.approx(572.8, rel=0.05)
        assert r.stopped
    else:
        assert vs == pytest.approx(7.68, abs=0.01)
        assert r.switch_x_m[0] == pytest.approx(1018.9, rel=0.002)


NO_DRAG = CAR.replace(rolling_resistance_coeff=0.0, drag_area_m2=0.0)


@pytest.mark.parametrize("step_m", [1.0, 0.1, 0.01])
def test_full_power_from_rest_matches_constant_acceleration(step_m):
    s, force, length = 500.0, CAR.drive_force_max_n, 50.0
    accel = force / CAR.mass_kg
    r = PhaseSimulator(level(length), NO_DRAG, LAM, s, step_m).run(
        [Phase("power")], 0.0
    )
    time = np.sqrt(2.0 * length / accel)
    charging_s = s * CAR.drive_efficiency / force / accel
    energy = force * length / CAR.drive_efficiency - s * time
    energy += (1.0 - CAR.battery_efficiency) * s * charging_s / 2.0
    assert r.time_s == pytest.approx(time, rel=1e-4)
    assert r.objective_energy_j == pytest.approx(energy, rel=1e-3)


@pytest.mark.parametrize("step_m", [1.0, 0.1, 0.01])
def test_stop_with_array_power_matches_constant_deceleration(step_m):
    s, force, v0 = 500.0, CAR.regen_force_max_n, 5.0
    time = v0 * CAR.mass_kg / force
    r = PhaseSimulator(level(100.0), NO_DRAG, LAM, s, step_m).run([Phase("regen")], v0)
    regen = CAR.regen_efficiency * force * v0 * time / 2.0
    assert r.stopped
    assert r.x_m[-1] == pytest.approx(v0 * time / 2.0)
    assert r.time_s == pytest.approx(time, rel=1e-3)
    assert r.objective_energy_j == pytest.approx(
        -CAR.battery_efficiency * (s * time + regen), rel=1e-3
    )


@pytest.mark.parametrize("mode", ["hold", "brake_hold", "coast"])
def test_a_car_at_rest_without_drive_stays_there(mode):
    r = PhaseSimulator(level(100.0), CAR, LAM).run([Phase(mode)], 0.0)
    assert r.stopped
    assert (r.x_m[-1], r.time_s) == (0.0, 0.0)

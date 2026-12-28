import pytest

from fsgp.config import reference_car
from fsgp.lap import theory

LAM = 511.58


def test_case14_regen_hold_and_brake_speeds():
    car = reference_car()
    res = theory.Resistance.of(car)
    v = theory.hold_speed(car, LAM)
    assert v == pytest.approx(15.00, abs=0.02)
    assert theory.regen_hold_speed(car, LAM) == pytest.approx(16.02, abs=0.02)
    assert theory.regen_hold_from_hold(res, v, car.round_trip_efficiency) == (
        pytest.approx(16.02, abs=0.02)
    )
    assert theory.regen_hold_speed(car.replace(battery_efficiency=1.0), LAM) == (
        pytest.approx(15.80, abs=0.02)
    )
    assert theory.regen_start_speed(res, v, car.round_trip_efficiency) == (
        pytest.approx(11.04, abs=0.02)
    )
    assert theory.brake_start_speed(res, v) == pytest.approx(7.68, abs=0.02)


def test_case14_pure_aero_regen_hold():
    aero = theory.Resistance(0.0, 0.0, 0.1)
    assert theory.regen_hold_from_hold(aero, 25.0, 0.8) == pytest.approx(
        26.93, abs=0.02
    )


def test_hold_speed_formula_and_inverse():
    car = reference_car()
    for lam in (300.0, 511.58, 1000.0):
        v = theory.hold_speed(car, lam)
        assert v == pytest.approx((car.drive_efficiency * lam / 0.144) ** (1 / 3))
        assert theory.lambda_for_hold_speed(car, v) == pytest.approx(lam)
    with pytest.raises(ValueError):
        theory.hold_speed(car, 300.0, net_array_w=600.0)


def test_array_band_speeds_case7b():
    car = reference_car()
    assert theory.level_cruise_speed(car, 1000.0, 300.0) == pytest.approx(
        16.65, abs=0.01
    )
    assert theory.level_cruise_speed(car, 1000.0, 500.0) == pytest.approx(
        15.18, abs=0.01
    )
    assert theory.level_cruise_speed(car, 1000.0, 800.0) == pytest.approx(
        11.68, abs=0.01
    )
    assert (
        theory.array_hold_speed(car.replace(battery_efficiency=1.0), 1000.0, 500.0)
        is None
    )
    assert theory.array_hold_speed(car, 1000.0, 0.0) is None


def test_costates_and_level_energy():
    car = reference_car()
    assert theory.costate_on_hold(car) == pytest.approx(1.0526, abs=1e-4)
    assert theory.costate_on_regen_hold(car) == pytest.approx(0.864)
    assert theory.level_lap_energy(car, 1000.0, 1000.0 / 15.0) == pytest.approx(
        32_542.1, abs=0.1
    )
    assert theory.level_lap_energy(car, 1000.0, 62.5) == pytest.approx(
        34_891.6, abs=0.1
    )
    assert theory.level_lap_energy_slope(car, 1000.0, 62.5) == pytest.approx(
        -620.87, abs=0.01
    )

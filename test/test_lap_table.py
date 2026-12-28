import itertools
from dataclasses import replace

import numpy as np
import pytest
from lap_helpers import CAR

from fsgp.lap import theory
from fsgp.lap.dp import DPSettings
from fsgp.lap.table import (
    TABLE_FORMAT_VERSION,
    Envelope,
    LapTable,
    SweepPoint,
    build_lap_table,
    inputs_hash,
    monotonicity_violations,
    sweep,
)
from fsgp.track import level, sinusoid

CAR_IDEAL_PACK = CAR.replace(battery_efficiency=1.0)
LAMS_LEVEL = np.linspace(300.0, 1000.0, 8)
LAMS_HILLY = np.linspace(300.0, 1500.0, 9)


@pytest.fixture(scope="module")
def level_sweep():
    return sweep(level(1000.0), CAR, LAMS_LEVEL)


@pytest.fixture(scope="module")
def hilly_table():
    return build_lap_table(sinusoid(2000.0, 20.0, name="hilly"), CAR, LAMS_HILLY)


def test_case2_level_sweep_matches_closed_form(level_sweep):
    for p in level_sweep:
        expected = theory.level_lap_energy(CAR, 1000.0, p.lap_time_s)
        assert p.energy_j == pytest.approx(expected, rel=0.003)
    env = Envelope.from_points(level_sweep)
    assert env.energy(62.5) == pytest.approx(34_890.0, rel=0.003)
    assert -env.lam_prime(62.5) == pytest.approx(-620.9, rel=0.02)
    assert monotonicity_violations(level_sweep) == []


def test_hilly_sweep_is_monotone_and_slope_is_minus_lambda(hilly_table):
    pts = sorted(hilly_table.sweep_on, key=lambda p: p.lam_w)
    assert monotonicity_violations(pts) == []
    times = np.array([p.lap_time_s for p in pts])
    assert np.all(np.diff(times) < 0.0)
    for a, b in itertools.pairwise(pts):
        slope = (b.energy_j - a.energy_j) / (b.lap_time_s - a.lap_time_s)
        assert -b.lam_w * 1.002 <= slope <= -a.lam_w * 0.998


def test_envelope_is_convex_and_decreasing(hilly_table):
    for env in (hilly_table.regen_on, hilly_table.regen_off):
        slopes = env.chord_slopes()
        assert np.all(slopes < 0.0)
        assert np.all(np.diff(slopes) > 0.0)
        t = np.linspace(*env.t_range_s, 50)
        e = env.energy(t)
        assert np.all(np.isfinite(e))
        lam = env.lam_prime(t)
        assert np.all(np.diff(lam) <= 1e-9)
    assert np.isnan(hilly_table.energy(1.0))


def test_production_table_energy_equals_objective_and_regen_off_costs_more(hilly_table):
    on = hilly_table.regen_on
    off = hilly_table.regen_off
    for p in hilly_table.sweep_on:
        assert p.energy_j == pytest.approx(p.bus_energy_j, rel=1e-12)
    t = np.linspace(
        max(on.t_range_s[0], off.t_range_s[0]),
        min(on.t_range_s[1], off.t_range_s[1]),
        9,
    )
    assert np.all(
        hilly_table.energy(t, regen=False) >= hilly_table.energy(t, regen=True) - 1e-6
    )
    assert np.all(on.energy_swing_j >= 0.0)
    assert on.energy_swing_j[-1] > 1000.0
    assert np.all(off.energy_swing_j == 0.0)
    assert np.all(on.power_squared_integral_w2s > 0.0)
    assert np.all(on.rolling_work_j > 0.0) and np.all(on.aero_work_j > 0.0)
    assert hilly_table.metadata["battery_efficiency"] == 1.0


def test_lap_table_save_load_and_hash(tmp_path, hilly_table):
    path = tmp_path / "table.json"
    hilly_table.save(path)
    loaded = LapTable.load(path, expected_hash=hilly_table.inputs_hash)
    assert loaded.inputs_hash == hilly_table.inputs_hash
    t = np.linspace(*hilly_table.regen_on.t_range_s, 7)
    for regen in (True, False):
        np.testing.assert_array_equal(
            loaded.energy(t, regen), hilly_table.energy(t, regen)
        )
        np.testing.assert_array_equal(
            loaded.lam_prime(t, regen), hilly_table.lam_prime(t, regen)
        )
    assert loaded.sweep_on == hilly_table.sweep_on
    with pytest.raises(ValueError, match="hash"):
        LapTable.load(path, expected_hash="0" * 64)


def test_table_file_of_another_format_is_refused(tmp_path, hilly_table):
    path = tmp_path / "table.json"
    hilly_table.save(path)
    text = path.read_text("utf-8")
    current = f'"format_version": {TABLE_FORMAT_VERSION}'
    assert current in text
    path.write_text(text.replace(current, '"format_version": 2'), "utf-8")
    with pytest.raises(ValueError, match="format"):
        LapTable.load(path)


def test_inputs_hash_changes_with_inputs():
    track = level(1000.0)
    base = inputs_hash(track, CAR, [500.0], DPSettings(), 0.0)
    assert base == inputs_hash(track, CAR, [500.0], DPSettings(), 0.0)
    assert base != inputs_hash(
        track, CAR.replace(mass_kg=301.0), [500.0], DPSettings(), 0.0
    )
    assert base != inputs_hash(level(1010.0), CAR, [500.0], DPSettings(), 0.0)
    assert base != inputs_hash(track, CAR, [501.0], DPSettings(), 0.0)
    assert base != inputs_hash(track, CAR, [500.0], DPSettings(n_k=300), 0.0)


def test_equal_inputs_have_equal_hashes():
    track = level(1000.0)
    whole = CAR.replace(mass_kg=300)
    assert whole == CAR
    assert inputs_hash(track, whole, [500], DPSettings(v_min_mps=1), 0) == inputs_hash(
        track, CAR, [500.0], DPSettings(), 0.0
    )


def test_inputs_hash_tells_a_loop_from_an_open_track():
    loop = level(1000.0).with_speed_limit(0.0, 10.0, 5.0)
    hashes = {
        inputs_hash(track, CAR, [500.0], DPSettings(), 0.0)
        for track in (loop, replace(loop, closed=False))
    }
    assert len(hashes) == 2


@pytest.mark.parametrize(
    "limit_mps, lams",
    [
        (None, [300.0, 500.0, 700.0, 1000.0, 2000.0]),
        (15.0, [300.0, 500.0, 700.0, 1000.0, 2000.0]),
        (15.0, [300.0, 400.0, 1000.0]),
        (15.0, [300.0, 400.0, 500.0, 1000.0]),
    ],
)
def test_slope_matches_the_closed_form_and_the_table_energy(limit_mps, lams):
    track = level(1000.0)
    if limit_mps is not None:
        track = track.with_speed_limit(0.0, 1000.0, limit_mps)
    env = Envelope.from_points(sweep(track, CAR_IDEAL_PACK, lams))
    t = np.linspace(*env.t_range_s, 20_001)
    exact = [-theory.level_lap_energy_slope(CAR, 1000.0, x) for x in t[1:-1:100]]
    np.testing.assert_allclose(env.lam_prime(t[1:-1:100]), exact, rtol=0.002)
    slope = env.lam_prime(t)
    spent = np.sum(0.5 * (slope[1:] + slope[:-1]) * np.diff(t))
    assert spent == pytest.approx(env.energy(t[0]) - env.energy(t[-1]), rel=1e-3)


def test_slope_is_the_lambda_of_a_lap_solved_between_two_sweep_points():
    track = sinusoid(4000.0, 8.0, wavelength_m=2000.0)
    solved = sweep(track, CAR_IDEAL_PACK, [2500.0, 2900.0, 5000.0])
    env = Envelope.from_points([solved[0], solved[2]])
    assert env.lam_prime(solved[1].lap_time_s) == pytest.approx(2900.0, rel=0.03)


def test_sweep_refuses_a_lambda_that_is_not_positive():
    with pytest.raises(ValueError, match="positive"):
        sweep(level(1000.0), CAR, [0.0, 500.0])


def test_solver_noise_does_not_reach_the_slope():
    lams = np.linspace(400.0, 1000.0, 31)
    points = []
    for i, lam in enumerate(lams):
        t = 1000.0 / theory.hold_speed(CAR, lam)
        e = theory.level_lap_energy(CAR, 1000.0, t) * (1.0 + 3e-4 * (i % 3 == 1))
        points.append(SweepPoint(lam, t, e, e, 0.0, 0.0, 0.0, 0.0))
    env = Envelope.from_points(points)
    assert len(env.lap_time_s) < len(points)
    t = np.linspace(*env.t_range_s, 200)[1:-1]
    exact = [-theory.level_lap_energy_slope(CAR, 1000.0, x) for x in t]
    np.testing.assert_allclose(env.lam_prime(t), exact, rtol=0.002)


def test_a_lap_above_the_envelope_is_left_out():
    def pt(lam, t, e):
        return SweepPoint(lam, t, e, e, 0.0, 0.0, 0.0, 0.0)

    env = Envelope.from_points(
        [pt(900, 50.0, 40_000.0), pt(700, 55.0, 38_500.0), pt(500, 60.0, 34_000.0)]
    )
    assert list(env.lap_time_s) == [50.0, 60.0]
    assert env.energy(55.0) == pytest.approx(37_000.0)
    assert env.lam_prime(55.0) == pytest.approx(600.0, rel=0.02)

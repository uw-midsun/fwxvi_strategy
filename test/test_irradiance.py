"""Offline tests for prepared, optimizer-facing irradiance fields."""

from datetime import date, datetime, timezone

import numpy as np
import pytest

from simulation.irradiance import (
    GhiPeriod,
    IrradianceCoverageError,
    PeriodGhiSeries,
    RaceClock,
    RouteIrradiance,
)


def _series(*values: float) -> PeriodGhiSeries:
    return PeriodGhiSeries.from_periods(
        GhiPeriod(index * 1800.0, (index + 1) * 1800.0, value)
        for index, value in enumerate(values)
    )


def test_race_clock_maps_one_based_local_days_to_utc():
    clock = RaceClock(date(2026, 7, 20), "America/Chicago")

    result = clock.utc_seconds(
        np.array([1, 2, 3]),
        np.array([9 * 3600.0, 9 * 3600.0, 18 * 3600.0]),
    )

    expected = np.array(
        [
            datetime(2026, 7, 20, 14, tzinfo=timezone.utc).timestamp(),
            datetime(2026, 7, 21, 14, tzinfo=timezone.utc).timestamp(),
            datetime(2026, 7, 22, 23, tzinfo=timezone.utc).timestamp(),
        ]
    )
    assert np.array_equal(result, expected)
    assert clock.local_datetime(2, 9 * 3600).date() == date(2026, 7, 21)


def test_race_clock_uses_wall_time_offset_on_dst_transition_day():
    clock = RaceClock(date(2026, 3, 8), "America/Chicago")

    result = clock.utc_seconds(1, 9 * 3600.0)

    expected = datetime(2026, 3, 8, 14, tzinfo=timezone.utc).timestamp()
    assert float(result) == expected


@pytest.mark.parametrize("day", [0, -1])
def test_race_clock_rejects_non_positive_days(day):
    clock = RaceClock.from_strings("2026-07-20", "UTC")

    with pytest.raises(ValueError, match="positive integers"):
        clock.utc_seconds(day, 0.0)


def test_period_end_records_are_piecewise_constant_not_smoothed():
    # These represent records ending at 00:30 and 01:00 respectively.
    series = _series(100.0, 500.0)

    values = series.values_at(np.array([0.0, 900.0, 1799.999, 1800.0, 2700.0]))

    assert np.array_equal(values, np.array([100.0, 100.0, 100.0, 500.0, 500.0]))


def test_exact_duplicate_period_uses_later_value_for_live_over_forecast():
    series = PeriodGhiSeries.from_periods(
        [
            GhiPeriod(0.0, 1800.0, 250.0),
            GhiPeriod(0.0, 1800.0, 275.0),
        ]
    )

    assert float(series.values_at(900.0)) == pytest.approx(275.0)


def test_route_irradiance_interpolates_spatially_and_broadcasts():
    clock = RaceClock.from_strings("1970-01-01", "UTC")
    field = RouteIrradiance(
        clock,
        np.array([0.0, 100.0]),
        [_series(100.0, 200.0), _series(300.0, 600.0)],
        {"source": "unit-test"},
    )

    values = field.ghi(
        np.array([0.0, 25.0, 50.0, 100.0]),
        np.array([900.0, 900.0, 2700.0, 2700.0]),
    )

    assert np.array_equal(values, np.array([100.0, 150.0, 400.0, 600.0]))
    assert field.metadata["source"] == "unit-test"


def test_route_irradiance_interpolates_geographically_for_off_route_loops():
    clock = RaceClock.from_strings("1970-01-01", "UTC")
    field = RouteIrradiance(
        clock,
        np.array([0.0, 100.0]),
        [_series(100.0), _series(300.0)],
        site_latitude=np.array([0.0, 0.0]),
        site_longitude=np.array([0.0, 2.0]),
    )

    values = field.ghi_at_coordinates(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 2.0]),
        900.0,
    )

    assert np.allclose(values, np.array([100.0, 200.0, 300.0]), atol=1e-6)


def test_route_irradiance_clamps_only_distance_not_time():
    clock = RaceClock.from_strings("1970-01-01", "UTC")
    field = RouteIrradiance(
        clock,
        np.array([10.0, 20.0]),
        [_series(100.0), _series(300.0)],
    )

    assert np.array_equal(
        field.ghi(np.array([-100.0, 100.0]), 900.0),
        np.array([100.0, 300.0]),
    )
    with pytest.raises(IrradianceCoverageError, match="No Solcast period"):
        field.ghi(15.0, 1801.0)


def test_period_series_detects_internal_gap_and_out_of_coverage_queries():
    series = PeriodGhiSeries.from_periods(
        [GhiPeriod(0.0, 600.0, 100.0), GhiPeriod(1200.0, 1800.0, 200.0)]
    )

    with pytest.raises(IrradianceCoverageError, match="continuously cover"):
        series.ensure_covers(0.0, 1800.0)
    with pytest.raises(IrradianceCoverageError, match="No Solcast period"):
        series.values_at(900.0)
    with pytest.raises(IrradianceCoverageError, match="No Solcast period"):
        series.values_at(-1.0)
    with pytest.raises(IrradianceCoverageError, match="No Solcast period"):
        series.values_at(1801.0)


@pytest.mark.parametrize(
    "period",
    [
        GhiPeriod(10.0, 10.0, 1.0),
        GhiPeriod(20.0, 10.0, 1.0),
        GhiPeriod(0.0, 10.0, -1.0),
        GhiPeriod(0.0, 10.0, float("nan")),
    ],
)
def test_period_series_rejects_invalid_intervals_and_ghi(period):
    with pytest.raises(RuntimeError, match="invalid"):
        PeriodGhiSeries.from_periods([period])

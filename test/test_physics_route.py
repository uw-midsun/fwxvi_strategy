"""Dimensional and sign checks for route geometry used by the power model."""

import numpy as np
import pytest

from simulation.route import (
    bearing,
    cumulative_distance,
    grade_angles,
    haversine,
)


def test_haversine_matches_one_degree_equatorial_arc_and_is_symmetric():
    expected_m = 6_371_000.0 * np.pi / 180.0
    forward_m = haversine(0.0, 0.0, 0.0, 1.0)
    reverse_m = haversine(0.0, 1.0, 0.0, 0.0)

    assert forward_m == pytest.approx(expected_m)
    assert reverse_m == pytest.approx(forward_m)


def test_cumulative_route_distance_is_in_metres_and_monotonic():
    distance_m = cumulative_distance(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.5, 1.0]),
    )

    assert distance_m[0] == 0.0
    assert np.all(np.diff(distance_m) > 0.0)
    assert distance_m[-1] == pytest.approx(6_371_000.0 * np.pi / 180.0)


def test_bearing_uses_true_compass_degrees():
    north = bearing(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    east = bearing(np.array([0.0, 0.0]), np.array([0.0, 1.0]))

    assert np.allclose(north, 0.0)
    assert np.allclose(east, 90.0)


def test_grade_angles_are_angles_not_percent_grade_and_preserve_sign():
    distance_m = np.array([0.0, 100.0, 200.0])
    uphill = grade_angles(np.array([0.0, 10.0, 20.0]), distance_m, window_size=1)
    downhill = grade_angles(np.array([20.0, 10.0, 0.0]), distance_m, window_size=1)
    expected_deg = np.degrees(np.arctan2(10.0, 100.0))

    assert np.allclose(uphill, expected_deg)
    assert np.allclose(downhill, -expected_deg)

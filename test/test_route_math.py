import numpy as np
import pytest

from simulation.route import (
    fill_missing_elevation,
    grade_at_distance,
    interval_grade_angles,
    load_asc_2026_route,
)


def test_missing_elevation_uses_nearest_edge_and_distance_interpolation():
    distance_m = np.array([0.0, 10.0, 30.0, 60.0])
    elevation_m = np.array([np.nan, 100.0, np.nan, 106.0])

    filled = fill_missing_elevation(elevation_m, distance_m)

    assert np.allclose(filled, [100.0, 100.0, 102.4, 106.0])


def test_route_grades_preserve_endpoint_elevation_change():
    route = load_asc_2026_route()

    for segment in route.base_segments:
        horizontal_m = np.diff(segment.distance_m)
        reconstructed_gain_m = np.sum(
            np.tan(np.deg2rad(segment.grade_deg[:-1])) * horizontal_m
        )
        endpoint_gain_m = segment.elevation_m[-1] - segment.elevation_m[0]
        assert np.isclose(reconstructed_gain_m, endpoint_gain_m, atol=1e-6), segment.id


def test_concatenated_route_preserves_segment_work_without_false_boundary_grades():
    route = load_asc_2026_route()
    route_slice = route.route_slice(route.stops[0].id, route.stops[-1].id)

    expected_gain_m = sum(
        segment.elevation_m[-1] - segment.elevation_m[0]
        for segment in route.base_segments
    )
    assert np.isclose(
        route_slice.elevation_m[-1] - route_slice.elevation_m[0],
        expected_gain_m,
        atol=1e-9,
    )

    offset_m = route.base_segments[0].total_distance_m
    for segment in route.base_segments[1:]:
        boundary_index = int(np.searchsorted(route_slice.distance_m, offset_m))
        expected_first_grade_deg = np.degrees(
            np.arctan2(
                segment.elevation_m[1] - segment.elevation_m[0],
                segment.distance_m[1] - segment.distance_m[0],
            )
        )
        assert route_slice.grade_deg[boundary_index] == pytest.approx(
            expected_first_grade_deg
        )
        offset_m += segment.total_distance_m


def test_piecewise_grade_lookup_preserves_route_elevation_change():
    route_slice = load_asc_2026_route().route_slice(
        "minneapolis-mn", "amarillo-tx"
    )
    interval_distance_m = np.diff(route_slice.distance_m)
    sample_distance_m = route_slice.distance_m[:-1]
    sampled_grade_deg = grade_at_distance(
        sample_distance_m, route_slice.distance_m, route_slice.grade_deg
    )

    reconstructed_gain_m = np.sum(
        np.tan(np.deg2rad(sampled_grade_deg)) * interval_distance_m
    )
    endpoint_gain_m = route_slice.elevation_m[-1] - route_slice.elevation_m[0]
    assert np.isclose(reconstructed_gain_m, endpoint_gain_m, atol=1e-6)


def test_interval_grade_conserves_elevation_at_coarse_resolution():
    route_slice = load_asc_2026_route().route_slice(
        "minneapolis-mn", "amarillo-tx"
    )
    starts = np.arange(0.0, route_slice.total_distance_m, 25_000.0)
    ends = np.minimum(starts + 25_000.0, route_slice.total_distance_m)
    angles_deg = interval_grade_angles(
        starts,
        ends,
        route_slice.distance_m,
        route_slice.elevation_m,
    )

    reconstructed_gain_m = np.sum(
        np.sin(np.deg2rad(angles_deg)) * (ends - starts)
    )
    endpoint_gain_m = route_slice.elevation_m[-1] - route_slice.elevation_m[0]
    assert np.isclose(reconstructed_gain_m, endpoint_gain_m, atol=1e-9)


def test_missing_initial_gpx_elevation_does_not_create_a_false_climb():
    segment = load_asc_2026_route().base_segments[0]

    assert np.allclose(segment.elevation_m[:3], [258.0, 258.0, 258.0])
    assert np.max(np.abs(segment.grade_deg[:2])) < 0.1

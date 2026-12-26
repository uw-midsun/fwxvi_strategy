import math

import numpy as np
import pytest

from fsgp.car import CarModel
from fsgp.config import TrackSettings, reference_car
from fsgp.track import (
    Track,
    feature,
    from_grades,
    level,
    load_csv,
    load_gpx,
    sinusoid,
)


def _noisy_loop(n=640, length=6400.0, seed=1):
    rng = np.random.default_rng(seed)
    d = np.linspace(0.0, length, n, endpoint=False)
    h = 20.0 * np.sin(2 * np.pi * d / length) + rng.normal(0.0, 0.5, n)
    return d, h, length


def test_profile_loader_smooths_and_closes_the_grade():
    d, h, length = _noisy_loop()
    raw = Track.from_profile(d, h, lap_length_m=length, elevation_smoothing_m=0.0)
    smooth = Track.from_profile(d, h, lap_length_m=length, elevation_smoothing_m=60.0)
    assert smooth.closed
    assert smooth.n_cells == 640
    assert smooth.cell_length_m == pytest.approx(10.0)
    assert abs(np.sum(smooth.sin_theta * smooth.cell_length_m)) < 1e-9
    assert abs(np.sum(raw.sin_theta * raw.cell_length_m)) < 1e-9
    assert np.max(np.abs(raw.sin_theta)) > 0.05
    assert np.max(np.abs(smooth.sin_theta)) < 0.03
    assert smooth.elevation_m[0] == pytest.approx(smooth.elevation_m[-1])


def test_closed_loop_drift_is_removed():
    d = np.linspace(0.0, 1000.0, 101)
    hill = 3.0 * np.sin(2 * np.pi * d / 1000.0)
    track = Track.from_profile(d, hill + 0.01 * d, elevation_smoothing_m=0.0)
    assert track.length_m == pytest.approx(1000.0)
    np.testing.assert_allclose(track.sin_theta, np.diff(hill) / 10.0, atol=1e-9)


def test_cell_takes_minimum_speed_limit_and_grid_divides_lap():
    d = np.array([0.0, 100.0, 104.0, 200.0, 1003.0])
    lim = np.array([20.0, 8.0, 20.0, 15.0, 15.0])
    track = Track.from_profile(
        d,
        np.zeros_like(d),
        speed_limit_mps=lim,
        closed=False,
        elevation_smoothing_m=0.0,
    )
    assert track.n_cells == 100
    assert track.cell_length_m == pytest.approx(10.03)
    cell = int(np.searchsorted(track.distance_m, 102.0) - 1)
    assert track.speed_limit_mps[cell] == 8.0
    assert track.speed_limit_mps[0] == 20.0
    assert track.speed_limit_mps[-1] == 15.0
    assert np.all(track.node_speed_limit_mps[cell : cell + 2] == 8.0)


def test_synthetic_builders():
    t = feature([(200.0, -0.05)], buffer_m=1500.0)
    assert not t.closed
    assert t.length_m == pytest.approx(3200.0)
    assert np.sum(t.sin_theta == -0.05) == 20
    assert t.elevation_m[-1] == pytest.approx(-10.0)
    loop = from_grades([(100.0, 0.05), (100.0, -0.05)])
    assert loop.closed
    s = sinusoid(2000.0, 2.0)
    assert s.closed and s.n_cells == 200
    assert abs(np.sum(s.sin_theta)) < 1e-12
    assert np.max(s.elevation_m) == pytest.approx(2.0, abs=1e-3)
    lim = level(1000.0).with_speed_limit(400.0, 500.0, 12.0)
    assert np.sum(np.isfinite(lim.speed_limit_mps)) == 10
    with pytest.raises(ValueError):
        from_grades([(15.0, 0.0)])


def test_two_tracks_are_independent():
    a = level(1000.0)
    b = a.with_speed_limit(0.0, 100.0, 10.0)
    assert np.all(np.isinf(a.speed_limit_mps))
    assert b.speed_limit_mps[0] == 10.0
    with pytest.raises(ValueError):
        a.sin_theta[0] = 1.0


def _circle_points(radius=500.0, n=400, lat0=37.0, lon0=-92.0):
    theta = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    r_earth = 6_371_008.8
    lat = lat0 + np.degrees(radius * np.sin(theta) / r_earth)
    lon = lon0 + np.degrees(
        radius * np.cos(theta) / (r_earth * math.cos(math.radians(lat0)))
    )
    ele = 300.0 + 5.0 * np.sin(theta)
    return lat, lon, ele


def _assert_climbs_then_descends(track):
    quarter = track.n_cells // 4
    assert np.all(track.sin_theta[: quarter - 5] > 0.0)
    assert np.all(track.sin_theta[quarter + 5 : 3 * quarter - 5] < 0.0)


def test_gpx_loader_on_synthetic_circle(tmp_path):
    lat, lon, ele = _circle_points()
    pts = "".join(
        f'<trkpt lat="{a:.9f}" lon="{b:.9f}"><ele>{e:.3f}</ele></trkpt>'
        for a, b, e in zip(lat, lon, ele)
    )
    gpx = (
        '<?xml version="1.0"?><gpx version="1.1" creator="test" '
        'xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        f"{pts}</trkseg></trk></gpx>"
    )
    path = tmp_path / "circle.gpx"
    path.write_text(gpx, encoding="utf-8")
    track = load_gpx(path, speed_limit_mps=25.0)
    assert track.closed
    assert track.length_m == pytest.approx(2 * np.pi * 500.0, rel=2e-3)
    assert abs(np.sum(track.sin_theta)) < 1e-9
    _assert_climbs_then_descends(track)
    assert np.median(track.curvature_1pm) == pytest.approx(1.0 / 500.0, rel=0.05)
    assert np.all(track.speed_limit_mps == 25.0)
    settings = TrackSettings(
        name="circle", geometry_file="circle.gpx", speed_limit_mps=25.0
    )
    again = Track.from_settings(settings, base_dir=tmp_path)
    assert again.n_cells == track.n_cells


def test_csv_loaders(tmp_path):
    lat, lon, ele = _circle_points()
    rows = ["lat,lon,elevation_m"] + [f"{a},{b},{e}" for a, b, e in zip(lat, lon, ele)]
    path = tmp_path / "circle.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    track = load_csv(path)
    assert track.name == "circle"
    assert track.length_m == pytest.approx(2 * np.pi * 500.0, rel=2e-3)
    _assert_climbs_then_descends(track)

    d = np.arange(0.0, 1001.0, 5.0)
    h = 3.0 * np.sin(2 * np.pi * d / 1000.0)
    rows = ["distance_m,elevation_m,speed_limit_mps"] + [
        f"{a},{b},{12.0 if 300 <= a < 400 else 30.0}" for a, b in zip(d, h)
    ]
    path = tmp_path / "profile.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    track = load_csv(path)
    assert track.length_m == pytest.approx(1000.0)
    assert abs(np.sum(track.sin_theta)) < 1e-9
    assert np.min(track.speed_limit_mps) == 12.0
    assert track.sin_theta[0] > 0.0 > track.sin_theta[50]


@pytest.mark.parametrize("general_limit", [None, 20.0])
@pytest.mark.parametrize("repeated_point", [False, True])
def test_lat_lon_csv_keeps_each_points_speed_limit(
    tmp_path, general_limit, repeated_point
):
    lat, lon, ele = _circle_points()
    limits = np.full(400, 25.0)
    limits[200:220] = 8.0
    if repeated_point:
        lat, lon, ele, limits = (
            np.insert(a, 50, a[50]) for a in (lat, lon, ele, limits)
        )
    rows = ["lat,lon,elevation_m,speed_limit_mps"] + [
        f"{a:.9f},{b:.9f},{e},{v}" for a, b, e, v in zip(lat, lon, ele, limits)
    ]
    (tmp_path / "loop.csv").write_text("\n".join(rows), encoding="utf-8")
    settings = TrackSettings(
        name="loop", geometry_file="loop.csv", speed_limit_mps=general_limit
    )
    track = Track.from_settings(settings, base_dir=tmp_path)
    corner = (track.cell_mid_m > 1580.0) & (track.cell_mid_m < 1720.0)
    elsewhere = (track.cell_mid_m < 1560.0) | (track.cell_mid_m > 1740.0)
    assert np.all(track.speed_limit_mps[corner] == 8.0)
    assert np.all(track.speed_limit_mps[elsewhere] == 25.0)


@pytest.mark.parametrize("no_limit", ["inf", "nan", "0"])
def test_no_limit_marker_does_not_erase_a_corner(tmp_path, no_limit):
    rows = ["distance_m,elevation_m,speed_limit_mps"] + [
        f"{d},0,{8.0 if 501 <= d < 519 else no_limit}" for d in range(0, 1001, 3)
    ]
    path = tmp_path / "corner.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    limits = load_csv(path).speed_limit_mps
    np.testing.assert_array_equal(limits[49:53], [np.inf, 8.0, 8.0, np.inf])


@pytest.mark.parametrize("noise_m", [0.0, 0.5])
def test_elevation_noise_does_not_lengthen_the_lap(tmp_path, noise_m):
    radius, height = 500.0, 40.0
    angle = np.arange(0.0, 2 * np.pi, 1.6 / radius)
    fine = np.linspace(0.0, 2 * np.pi, 100_001)
    true_length = np.sum(
        np.hypot(radius * np.diff(fine), height * np.diff(np.sin(fine)))
    )
    noise = np.random.default_rng(0).normal(0.0, noise_m, len(angle))
    lat = 37.8 + np.degrees(radius * np.sin(angle) / 6_371_008.8)
    lon = np.degrees(
        radius * np.cos(angle) / (6_371_008.8 * math.cos(math.radians(37.8)))
    )
    rows = ["lat,lon,elevation_m"] + [
        f"{a:.9f},{b:.9f},{e:.4f}"
        for a, b, e in zip(lat, lon, 300.0 + height * np.sin(angle) + noise)
    ]
    path = tmp_path / "loop.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    assert load_csv(path).length_m == pytest.approx(true_length, rel=5e-4)


def test_lat_lon_loop_with_repeated_start_point_removes_drift(tmp_path):
    lat, lon, ele = (np.append(a, a[0]) for a in _circle_points())
    ele = ele + np.linspace(0.0, 5.0, len(ele))
    rows = ["lat,lon,elevation_m"] + [
        f"{a:.9f},{b:.9f},{e}" for a, b, e in zip(lat, lon, ele)
    ]
    path = tmp_path / "loop.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    track = load_csv(path)
    assert track.length_m == pytest.approx(2 * np.pi * 500.0, abs=1.0)
    assert np.max(np.abs(track.sin_theta)) == pytest.approx(0.01, abs=0.001)
    _assert_climbs_then_descends(track)


@pytest.mark.parametrize("spacing_m, gap_m", [(1.0, 8.0), (15.0, 15.0), (15.0, 40.0)])
@pytest.mark.parametrize("drift_m", [0.0, 5.0])
@pytest.mark.parametrize("layout", ["lat_lon", "profile"])
def test_unrecorded_gap_at_the_start_line_is_not_a_hill(
    tmp_path, spacing_m, gap_m, drift_m, layout
):
    radius = 500.0
    lap = 2 * np.pi * radius
    d = np.append(np.arange(0.0, lap - gap_m, spacing_m), lap - gap_m)
    ele = 250.0 + 5.0 * np.sin(d / radius) + drift_m * d / lap
    if layout == "profile":
        track = Track.from_profile(d, ele, lap_length_m=lap)
    else:
        lat = 37.8 + np.degrees(radius * np.sin(d / radius) / 6_371_008.8)
        lon = -92.7 + np.degrees(
            radius * np.cos(d / radius) / (6_371_008.8 * math.cos(math.radians(37.8)))
        )
        rows = ["lat,lon,elevation_m"] + [
            f"{a:.9f},{b:.9f},{e}" for a, b, e in zip(lat, lon, ele)
        ]
        path = tmp_path / "loop.csv"
        path.write_text("\n".join(rows), encoding="utf-8")
        track = load_csv(path)
    true_grade = 0.01 * np.cos(track.cell_mid_m / radius)
    np.testing.assert_allclose(track.sin_theta, true_grade, atol=5e-4)


def _loop(shape, start=0.0, laps=1.0):
    turn = np.linspace(0.0, 2 * np.pi * laps, int(100_000 * laps) + 1) + start
    if shape == "circle":
        x, y = 500.0 * np.cos(turn), 500.0 * np.sin(turn)
    elif shape == "twice round, 20 m apart":
        radius = 300.0 + 10.0 * np.cos(turn)
        x, y = radius * np.cos(2 * turn), radius * np.sin(2 * turn)
    elif shape == "narrow figure eight":
        x, y = 500.0 * np.sin(turn), 300.0 * np.sin(2 * turn)
    else:
        x, y = 600.0 * np.sin(turn), 300.0 * np.sin(2 * turn)
    along = np.append(0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y))))
    d = np.arange(0.0, along[-1], 2.0)
    return np.interp(d, along, x), np.interp(d, along, y), along[100_000]


def _write_lat_lon(path, x, y, elevation, **columns):
    lat = 37.8 + np.degrees(y / 6_371_008.8)
    lon = np.degrees(x / (6_371_008.8 * math.cos(math.radians(37.8))))
    columns = {"lat": lat, "lon": lon, "elevation_m": elevation, **columns}
    rows = [",".join(columns)]
    rows += [",".join(f"{v:.9f}" for v in row) for row in zip(*columns.values())]
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def _slow_noise(rng, n, size_m):
    knots = np.arange(0, n + 50, 50)
    return np.interp(np.arange(n), knots, rng.normal(0.0, size_m, len(knots)))


@pytest.mark.parametrize("noise_m", [0.0, 2.0])
@pytest.mark.parametrize("past_line_m", [-30.0, 0.0, 3.0, 30.0, 200.0])
def test_lap_ends_where_the_car_passes_its_start(tmp_path, past_line_m, noise_m):
    x, y, lap = _loop("circle", laps=1.2)
    d = 2.0 * np.arange(len(x))
    use = d <= lap + past_line_m
    rng = np.random.default_rng(3)
    n = np.count_nonzero(use)
    x, y = (a[use] + _slow_noise(rng, n, noise_m) for a in (x, y))
    limit = np.where(d[use] < 40.0, 9.0, np.where(d[use] < lap, 25.0, 5.0))
    path = _write_lat_lon(
        tmp_path / "loop.csv",
        x,
        y,
        300.0 + 5.0 * np.sin(d[use] / 500.0),
        speed_limit_mps=limit,
    )
    track = load_csv(path)
    assert track.length_m == pytest.approx(lap, rel=1e-3 if noise_m == 0.0 else 5e-3)
    near_line = np.append(track.curvature_1pm[:5], track.curvature_1pm[-5:])
    assert np.max(np.abs(near_line)) < (1.1 if noise_m == 0.0 else 10.0) / 500.0
    if noise_m == 0.0:
        assert track.speed_limit_mps[1] == 9.0
        assert set(track.speed_limit_mps) == {9.0, 25.0}


@pytest.mark.parametrize("past_line_m", [-20.0, 50.0])
@pytest.mark.parametrize(
    "shape", ["twice round, 20 m apart", "figure eight", "narrow figure eight"]
)
def test_passing_close_to_the_start_does_not_end_the_lap(tmp_path, shape, past_line_m):
    x, y, lap = _loop(shape, laps=1.2)
    use = 2.0 * np.arange(len(x)) <= lap + past_line_m
    path = _write_lat_lon(tmp_path / "loop.csv", x[use], y[use], np.zeros(use.sum()))
    assert load_csv(path).length_m == pytest.approx(lap, rel=1e-3)


def test_gps_points_are_used_when_the_csv_also_has_distance(tmp_path):
    x, y, lap = _loop("circle", laps=1.2)
    d = 2.0 * np.arange(len(x))
    path = _write_lat_lon(tmp_path / "loop.csv", x, y, 0.0 * d, distance_m=d)
    track = load_csv(path)
    assert track.length_m == pytest.approx(lap, rel=1e-3)
    assert np.mean(track.curvature_1pm) == pytest.approx(1 / 500.0, rel=0.01)


def test_gpx_of_two_track_edges_is_refused(tmp_path):
    edges = ""
    for radius in (492.5, 507.5):
        points = "".join(
            f'<trkpt lat="{a:.9f}" lon="{b:.9f}"><ele>{e:.3f}</ele></trkpt>'
            for a, b, e in zip(*_circle_points(radius))
        )
        edges += f"<trk><trkseg>{points}</trkseg></trk>"
    path = tmp_path / "edges.gpx"
    path.write_text(
        '<?xml version="1.0"?><gpx version="1.1" creator="test" '
        f'xmlns="http://www.topografix.com/GPX/1/1">{edges}</gpx>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"edges\.gpx.*more than one track"):
        load_gpx(path)


def test_recording_of_several_laps_is_refused(tmp_path):
    x, y, _ = _loop("circle", laps=2.1)
    path = _write_lat_lon(tmp_path / "laps.csv", x, y, np.zeros(len(x)))
    with pytest.raises(ValueError, match="laps.csv.*more than one lap"):
        load_csv(path)


def test_recording_that_misses_its_start_is_refused(tmp_path):
    x, y, lap = _loop("circle", laps=1.2)
    d = 2.0 * np.arange(len(x))
    use = d <= lap + 100.0
    x = x + 15.0 * d / lap
    path = _write_lat_lon(tmp_path / "off.csv", x[use], y[use], np.zeros(use.sum()))
    with pytest.raises(ValueError, match="off.csv.*misses it"):
        load_csv(path)


@pytest.mark.parametrize(
    "part_of_lap, columns, message",
    [
        (0.75, {}, "stops 7.. m from its first point"),
        (1.0, {"lat": -92.7}, "latitude"),
        (1.0, {"speed_limit_kph": 28.8}, "speed_limit_kph"),
        (1.0, {"max_speed_mps": 8.0}, "max_speed_mps"),
        (1.0, {"speed_limit_mps": -8.0}, "negative"),
    ],
)
def test_file_that_would_give_a_wrong_lap_is_refused(
    tmp_path, part_of_lap, columns, message
):
    x, y, _ = _loop("circle")
    n = int(part_of_lap * len(x))
    columns = {name: np.full(n, value) for name, value in columns.items()}
    path = _write_lat_lon(tmp_path / "bad.csv", x[:n], y[:n], np.zeros(n), **columns)
    with pytest.raises(ValueError, match=message):
        load_csv(path)


def test_curvature_does_not_depend_on_the_start_point(tmp_path):
    side, radius = 200.0, 15.0
    straight = np.arange(5.0, side, 5.0)
    turn = np.radians(np.arange(0.0, 91.0, 30.0))
    x, y, heading, px, py = [], [], 0.0, 0.0, 0.0
    for _ in range(4):
        c, s = math.cos(heading), math.sin(heading)
        along = np.concatenate([straight, side + radius * np.sin(turn)])
        across = np.concatenate([0 * straight, radius * (1 - np.cos(turn))])
        x.extend(px + c * along - s * across)
        y.extend(py + s * along + c * across)
        px, py, heading = x[-1], y[-1], heading + math.pi / 2
    lat = 37.0 + np.degrees(np.array(y) / 6_371_008.8)
    lon = np.degrees(np.array(x) / (6_371_008.8 * math.cos(math.radians(37.001))))
    corner = len(straight)
    turned = []
    for start in (0, corner, corner + 1, corner + 2):
        rows = ["lat,lon,elevation_m"] + [
            f"{a:.9f},{b:.9f},0"
            for a, b in zip(np.roll(lat, -start), np.roll(lon, -start))
        ]
        path = tmp_path / f"square{start}.csv"
        path.write_text("\n".join(rows), encoding="utf-8")
        track = load_csv(path)
        turned.append(np.sum(track.curvature_1pm) * track.cell_length_m)
    np.testing.assert_allclose(turned, 2 * math.pi, rtol=0.05)
    assert np.ptp(turned) < 0.01 * 2 * math.pi


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("start_m", [496, 500, 504])
def test_a_corner_shorter_than_a_cell_keeps_its_turn(start_m, closed):
    d = np.arange(0.0, 1001.0)
    curvature = np.where((d >= start_m) & (d < start_m + 9), 1 / 6.0, 0.0)
    track = Track.from_profile(d, 0.0 * d, curvature_1pm=curvature, closed=closed)
    turned = np.sum(track.curvature_1pm) * track.cell_length_m
    assert turned == pytest.approx(9 / 6.0)


def test_csv_saved_by_excel_as_utf8_loads(tmp_path):
    path = tmp_path / "excel.csv"
    rows = ["distance_m,elevation_m", "0,1", "50,2", "100,1"]
    path.write_text("\r\n".join(rows), encoding="utf-8-sig")
    assert load_csv(path).length_m == pytest.approx(100.0)


@pytest.mark.parametrize(
    "row, column",
    [
        ("50,nan,20", "elevation_m"),
        ("50,,20", "elevation_m"),
        ("inf,1,20", "distance_m"),
        ("50,1,", "speed_limit_mps"),
        ("50,1,fast", "speed_limit_mps"),
        ("50,1", "speed_limit_mps"),
        ("50,1,20,7", "more values"),
    ],
)
def test_bad_csv_value_is_refused_with_its_file_row_and_column(tmp_path, row, column):
    path = tmp_path / "bad.csv"
    rows = ["distance_m,elevation_m,speed_limit_mps", "0,1,20", row, "100,1,20"]
    path.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"bad\.csv.*row 3.*{column}"):
        load_csv(path)


def test_bad_gpx_elevation_is_refused_with_its_file_and_point(tmp_path):
    points = "".join(
        f'<trkpt lat="37.{i}" lon="-92.0"><ele>{e}</ele></trkpt>'
        for i, e in enumerate(["1", "nan", "1"])
    )
    path = tmp_path / "bad.gpx"
    path.write_text(
        '<?xml version="1.0"?><gpx version="1.1" creator="test" '
        'xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        f"{points}</trkseg></trk></gpx>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"bad\.gpx.*point 2.*elevation"):
        load_gpx(path)


def test_from_settings_without_geometry_raises():
    with pytest.raises(FileNotFoundError):
        Track.from_settings(TrackSettings(name="none"))


def test_car_model_forces_limits_and_losses():
    car = reference_car()
    m = CarModel(car)
    k15 = m.kinetic(15.0)
    assert m.resistance_n(k15) == pytest.approx(14.715 + 0.072 * 225.0)
    assert m.grade_force_n(0.05) == pytest.approx(-300 * 9.81 * 0.05)
    assert m.drive_force_limit_n(5.0) == pytest.approx(220.0)
    assert m.drive_force_limit_n(20.0) == pytest.approx(100.0)
    assert m.regen_force_limit_n(10.0) == pytest.approx(150.0)
    assert m.regen_force_limit_n(20.0) == pytest.approx(100.0)
    no_regen = CarModel(car.replace(regen_efficiency=0.0))
    assert np.all(no_regen.regen_force_limit_n([5.0, 20.0]) == 0.0)
    assert m.bus_power_w(100.0, 10.0) == pytest.approx(1000.0 / 0.95)
    assert m.bus_power_w(-100.0, 10.0) == pytest.approx(-900.0)
    assert m.battery_rate_w(-100.0) == pytest.approx(-96.0)
    assert m.battery_rate_w(100.0) == pytest.approx(100.0)
    assert m.cornering_n(k15, 0.01) == 0.0
    mc = CarModel(car.replace(cornering_drag_coeff_n_m2_per_j2=1e-6))
    assert mc.cornering_n(k15, 0.01) == pytest.approx(1e-6 * k15**2 * 1e-4)

"""Tracks on a uniform distance grid, loaders and synthetic builders.

A `Track` is one racing line. It is a sequence of ``n`` cells of equal
length ``dx`` between ``n + 1`` nodes. Per-cell arrays hold grade
(``sin(theta)``), curvature and speed limit; per-node arrays hold distance and
smoothed elevation.

Synthetic builders (`level`, `from_grades`, `sinusoid`)
produce exact test geometry and do not smooth.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fsgp.config import TrackSettings

Array = NDArray[np.float64]

_SAME_POINT_M = 1.0
_MAX_CLOSING_GAP_M = 100.0
_GRADE_WINDOW_M = 60.0
_CLIMB_STEP_M = 2.0
_START_ZONE_M = 30.0
_START_HALF_WIDTH_M = 10.0
_HEADING_BASE_M = 10.0


@dataclass(frozen=True, eq=False)
class Track:
    """A racing line on a uniform grid.

    Attributes:
        name: Label of the racing line.
        cell_length_m: Grid spacing ``dx``.
        distance_m: Node positions, ``n + 1`` values from 0 to the lap length.
        elevation_m: Smoothed node elevation, ``n + 1`` values.
        sin_theta: Grade of each cell, ``n`` values (positive is uphill).
        curvature_1pm: Mean path curvature of each cell, ``n`` values.
        speed_limit_mps: Minimum speed limit within each cell, ``n`` values
            (``inf`` where unlimited).
        closed: True for a closed loop. A closed loop's grade sums to zero.
        metadata: Where the track came from (source file, smoothing, ...).
    """

    name: str
    cell_length_m: float
    distance_m: Array
    elevation_m: Array
    sin_theta: Array
    curvature_1pm: Array
    speed_limit_mps: Array
    closed: bool = True
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.sin_theta)
        if n < 1:
            raise ValueError("A track needs at least one cell")
        for name, arr, size in (
            ("distance_m", self.distance_m, n + 1),
            ("elevation_m", self.elevation_m, n + 1),
            ("curvature_1pm", self.curvature_1pm, n),
            ("speed_limit_mps", self.speed_limit_mps, n),
        ):
            if len(arr) != size:
                raise ValueError(f"Track.{name} must have {size} values")
        if np.any(np.abs(self.sin_theta) > 1.0):
            raise ValueError("Track grade must satisfy |sin(theta)| <= 1")
        if np.any(self.speed_limit_mps <= 0.0):
            raise ValueError("Track speed limits must be positive")
        for arr in (
            self.distance_m,
            self.elevation_m,
            self.sin_theta,
            self.curvature_1pm,
            self.speed_limit_mps,
        ):
            arr.setflags(write=False)

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return len(self.sin_theta)

    @property
    def length_m(self) -> float:
        """Lap (or segment) length."""
        return float(self.distance_m[-1])

    @property
    def cell_mid_m(self) -> Array:
        """Distance at the middle of each cell."""
        return 0.5 * (self.distance_m[:-1] + self.distance_m[1:])

    @property
    def node_speed_limit_mps(self) -> Array:
        """Speed limit at each node: the minimum over the adjacent cells."""
        lim = self.speed_limit_mps
        if self.closed:
            left = np.concatenate([lim[-1:], lim])
            right = np.concatenate([lim, lim[:1]])
        else:
            left = np.concatenate([lim[:1], lim])
            right = np.concatenate([lim, lim[-1:]])
        return np.minimum(left, right)

    def with_speed_limit(self, start_m: float, end_m: float, limit_mps: float) -> Track:
        """Return a copy with ``limit_mps`` imposed on cells overlapping
        ``[start_m, end_m]``."""
        lo = self.distance_m[:-1]
        hi = self.distance_m[1:]
        mask = (hi > start_m + 1e-9) & (lo < end_m - 1e-9)
        lim = np.array(self.speed_limit_mps, dtype=float)
        lim[mask] = np.minimum(lim[mask], limit_mps)
        return replace(self, speed_limit_mps=lim)

    @classmethod
    def from_profile(
        cls,
        distance_m: ArrayLike,
        elevation_m: ArrayLike,
        *,
        speed_limit_mps: ArrayLike | None = None,
        curvature_1pm: ArrayLike | None = None,
        cell_length_m: float = 10.0,
        elevation_smoothing_m: float = 60.0,
        curvature_smoothing_m: float = 30.0,
        closed: bool = True,
        lap_length_m: float | None = None,
        name: str = "track",
        metadata: dict | None = None,
    ) -> Track:
        """Build a Track from a distance/elevation profile.

        Args:
            distance_m: Increasing along-path distance of each sample.
            elevation_m: Elevation of each sample.
            speed_limit_mps: Optional speed limit at each sample, applying from
                that sample to the next. Each cell takes the minimum.
            curvature_1pm: Optional signed curvature at each sample.
            cell_length_m: Target grid spacing.
            elevation_smoothing_m: Moving-average width (applied twice).
            curvature_smoothing_m: Moving-average width for curvature.
            closed: True for a closed loop. The elevation of a closing sample
                may differ from the first (logger drift).
            lap_length_m: Loop length. Defaults to the last distance (closed
                loops should include the closing sample, or pass this).
            name: Label.
            metadata: Notes to keep with the Track, such as its source.

        Returns:
            The gridded track.
        """
        d = np.asarray(distance_m, dtype=float)
        h = np.asarray(elevation_m, dtype=float)
        if d.ndim != 1 or d.shape != h.shape or len(d) < 2:
            raise ValueError("distance and elevation must be 1-D and equal length")
        if np.any(np.diff(d) <= 0.0):
            raise ValueError("distance must be strictly increasing")
        d = d - d[0]
        length = float(lap_length_m if lap_length_m is not None else d[-1])
        if length <= 0.0:
            raise ValueError("track length must be positive")
        n = max(1, int(np.rint(length / cell_length_m)))
        dx = length / n
        nodes = np.linspace(0.0, length, n + 1)

        if closed:
            period_d = np.concatenate([d, [length]]) if d[-1] < length else d
            period_h = h
            if d[-1] < length:
                period_h = np.append(h, _closing_elevation(d, h, length - d[-1]))
            drift = np.interp(length, period_d, period_h) - h[0]
            period_h = period_h - drift * period_d / length
            h_nodes = np.interp(nodes[:-1], period_d, period_h)
            h_nodes = _smooth(h_nodes, elevation_smoothing_m / dx, wrap=True)
            h_nodes = np.concatenate([h_nodes, h_nodes[:1]])
        else:
            h_nodes = np.interp(nodes, d, h)
            h_nodes = _smooth(h_nodes, elevation_smoothing_m / dx, wrap=False)

        sin_theta = np.clip(np.diff(h_nodes) / dx, -1.0, 1.0)
        if closed:
            sin_theta = sin_theta - np.mean(sin_theta)
            h_nodes = h_nodes[0] + np.concatenate([[0.0], np.cumsum(sin_theta * dx)])

        if curvature_1pm is None:
            kappa = np.zeros(n)
        else:
            c = np.asarray(curvature_1pm, dtype=float)
            kappa = _cell_means(d, c, nodes, closed)
            kappa = _smooth(kappa, curvature_smoothing_m / dx, wrap=closed)

        if speed_limit_mps is None:
            limits = np.full(n, np.inf)
        else:
            limits = _cell_min_limits(d, np.asarray(speed_limit_mps, float), nodes)

        meta = {
            "elevation_smoothing_m": elevation_smoothing_m,
            "curvature_smoothing_m": curvature_smoothing_m,
        }
        meta.update(metadata or {})
        return cls(
            name=name,
            cell_length_m=dx,
            distance_m=nodes,
            elevation_m=h_nodes,
            sin_theta=sin_theta,
            curvature_1pm=kappa,
            speed_limit_mps=limits,
            closed=closed,
            metadata=meta,
        )

    @classmethod
    def from_settings(
        cls, settings: TrackSettings, base_dir: str | Path = "."
    ) -> Track:
        """Load the geometry named by ``settings``.

        Args:
            settings: Track settings.
            base_dir: Folder of a relative ``settings.geometry_file``.
                `load_track_settings` returns an absolute one.

        Raises:
            FileNotFoundError: When ``settings.geometry_file`` is ``None`` or the
                file does not exist.
        """
        if settings.geometry_file is None:
            raise FileNotFoundError(
                f"Track settings '{settings.name}' name no geometry file"
            )
        path = Path(base_dir) / settings.geometry_file
        kwargs = {
            "cell_length_m": settings.cell_length_m,
            "elevation_smoothing_m": settings.elevation_smoothing_m,
            "curvature_smoothing_m": settings.curvature_smoothing_m,
            "closed": settings.closed,
            "speed_limit_mps": settings.speed_limit_mps,
            "name": settings.name,
        }
        if path.suffix.lower() == ".gpx":
            return load_gpx(path, **kwargs)
        if path.suffix.lower() == ".csv":
            return load_csv(path, **kwargs)
        raise ValueError(f"Unsupported geometry file type: {path.suffix}")


def _moving_average(values: Array, width_cells: float, wrap: bool) -> Array:
    w = int(np.rint(width_cells))
    if w <= 1:
        return values
    if w % 2 == 0:
        w += 1
    half = w // 2
    if wrap:
        padded = np.concatenate([values[-half:], values, values[:half]])
    else:
        padded = np.concatenate(
            [np.full(half, values[0]), values, np.full(half, values[-1])]
        )
    kernel = np.ones(w) / w
    return np.convolve(padded, kernel, mode="valid")


def _smooth(values: Array, width_cells: float, wrap: bool) -> Array:
    if len(values) < 3:
        return values
    width_cells = min(width_cells, len(values) - 1)
    out = _moving_average(values, width_cells, wrap)
    return _moving_average(out, width_cells, wrap)


def _cell_means(d: Array, values: Array, nodes: Array, closed: bool) -> Array:
    x = np.union1d(d[d < nodes[-1]], nodes)
    if closed:
        lap = d < nodes[-1]
        y = np.interp(x, d[lap], values[lap], period=nodes[-1])
    else:
        y = np.interp(x, d, values)
    area = np.append(0.0, np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    return np.diff(area[np.searchsorted(x, nodes)]) / np.diff(nodes)


def _cell_min_limits(d: Array, limits: Array, nodes: Array) -> Array:
    if limits.shape != d.shape:
        raise ValueError("speed limits must have one value per sample")
    if np.any(limits < 0.0):
        raise ValueError("a speed limit must not be negative")
    limits = np.where(np.isfinite(limits) & (limits > 0.0), limits, np.inf)
    lo = np.searchsorted(d, nodes[:-1], side="right") - 1
    hi = np.searchsorted(d, nodes[1:], side="left") - 1
    lo = np.clip(lo, 0, len(d) - 1)
    hi = np.clip(np.maximum(hi, lo), 0, len(d) - 1)
    out = np.empty(len(nodes) - 1)
    for i, (a, b) in enumerate(zip(lo, hi)):
        out[i] = np.min(limits[a : b + 1])
    return out


def _closing_elevation(d: Array, h: Array, gap_m: float) -> float:
    if gap_m > _MAX_CLOSING_GAP_M:
        raise ValueError(f"the recording stops {gap_m:.0f} m from its first point")
    w = _GRADE_WINDOW_M
    before = h[-1] - np.interp(d[-1] - w, d, h)
    after = np.interp(d[0] + w, d, h) - h[0]
    return float(h[-1] + gap_m * 0.5 * (before + after) / w)


def _path_steps(x: Array, y: Array, z: Array) -> Array:
    flat = np.hypot(np.diff(x), np.diff(y))
    d = np.append(0.0, np.cumsum(flat))
    grid = np.linspace(0.0, d[-1], int(d[-1] / _CLIMB_STEP_M) + 2)
    height = _smooth(np.interp(grid, d, z), _GRADE_WINDOW_M / grid[1], wrap=False)
    return np.hypot(flat, np.diff(np.interp(d, grid, height)))


def _project(lat_deg: Array, lon_deg: Array) -> tuple[Array, Array]:
    r_earth = 6_371_008.8
    lat0 = math.radians(float(np.mean(lat_deg)))
    x = np.radians(lon_deg - lon_deg[0]) * r_earth * math.cos(lat0)
    y = np.radians(lat_deg - lat_deg[0]) * r_earth
    return x, y


def _start_crossings(along: Array, forward: Array, side: Array) -> list[float]:
    from_start = np.hypot(forward, side)
    crossings: list[float] = []
    seen = 0
    for i in np.nonzero((forward[:-1] < 0.0) & (forward[1:] >= 0.0))[0]:
        part = forward[i] / (forward[i] - forward[i + 1])
        offset = side[i] + part * (side[i + 1] - side[i])
        j = np.searchsorted(along, along[i] - _HEADING_BASE_M)
        same_way = -3.0 * forward[j] > abs(offset - side[j])
        left = from_start[seen : i + 1].max() > _START_ZONE_M
        if left and same_way and abs(offset) <= _START_HALF_WIDTH_M:
            crossings.append(float(i + part))
            seen = i + 1
    return crossings


def _stops_before_line(along: Array, forward: Array, side: Array) -> bool:
    j = np.searchsorted(along, along[-1] - _HEADING_BASE_M)
    straight = forward[-1] - forward[j] > 4.0 * abs(side[-1] - side[j])
    near = -_START_ZONE_M <= forward[-1] < 0.0 and abs(side[-1]) <= _START_HALF_WIDTH_M
    return bool(near and straight)


def _end_at_start_line(
    x: Array, y: Array, z: Array
) -> tuple[Array, Array, Array, Array]:
    point = np.arange(len(x))
    along = np.append(0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y))))
    from_start = np.hypot(x, y)
    if from_start.max() <= _START_ZONE_M:
        return x, y, z, point
    ahead = np.argmax(from_start >= _HEADING_BASE_M)
    ux, uy = x[ahead] / from_start[ahead], y[ahead] / from_start[ahead]
    forward = x * ux + y * uy
    side = y * ux - x * uy
    crossings = _start_crossings(along, forward, side)
    if len(crossings) > 1:
        raise ValueError("the recording holds more than one lap; keep only one")
    if crossings:
        last = int(crossings[0])
        end = [np.interp(crossings[0], point, a) for a in (x, y, z)]
    elif _stops_before_line(along, forward, side):
        last = len(x) - 1
        gap = -forward[-1]
        end = [x[-1] + gap * ux, y[-1] + gap * uy, _closing_elevation(along, z, gap)]
    else:
        j = np.searchsorted(along, along[-1] - _HEADING_BASE_M)
        still_leaving = x[-1] * (x[-1] - x[j]) + y[-1] * (y[-1] - y[j]) > 0.0
        if forward[-1] > _SAME_POINT_M and still_leaving:
            raise ValueError("the recording goes past its first point but misses it")
        return x, y, z, point
    x, y, z = (np.append(a[: last + 1], b) for a, b in zip((x, y, z), end))
    along = np.append(0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y))))
    done = along / along[-1]
    return x - end[0] * done, y - end[1] * done, z, np.append(point[: last + 1], last)


def _profile_from_points(
    lat_deg: Array, lon_deg: Array, elevation_m: Array, closed: bool
) -> tuple[Array, Array, Array, Array]:
    if np.any(np.abs(lat_deg) > 90.0):
        raise ValueError("latitude is outside -90 to 90, check for swapped columns")
    x, y = _project(lat_deg, lon_deg)
    z = elevation_m
    point = np.arange(len(x))
    if closed:
        x, y, z, point = _end_at_start_line(x, y, z)
        gap = math.hypot(x[-1], y[-1])
        if gap < _SAME_POINT_M:
            x[-1], y[-1] = x[0], y[0]
        else:
            along = np.append(0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y))))
            z = np.append(z, _closing_elevation(along, z, gap))
            x, y, point = (np.append(a, a[0]) for a in (x, y, point))
    seg = _path_steps(x, y, z)
    keep = seg > 1e-6
    if not np.all(keep):
        idx = np.concatenate([[0], np.nonzero(keep)[0] + 1])
        x, y, z, seg = x[idx], y[idx], z[idx], seg[keep]
        point = np.append(point[:-1][keep], point[-1])
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    heading = np.arctan2(np.diff(y), np.diff(x))
    mid = 0.5 * (dist[:-1] + dist[1:])
    if closed:
        heading = np.concatenate([heading[-1:], heading, heading[:1]])
        mid = np.concatenate([mid[-1:] - dist[-1], mid, mid[:1] + dist[-1]])
    heading = np.unwrap(heading)
    if len(heading) > 1:
        kappa_mid = np.diff(heading) / np.maximum(np.diff(mid), 1e-6)
        kappa = np.interp(dist, 0.5 * (mid[:-1] + mid[1:]), kappa_mid)
    else:
        kappa = np.zeros_like(dist)
    return dist, z, kappa, point


def _number(text: Any, where: str, unlimited: bool = False) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        value = None
    if value is None or not (unlimited or math.isfinite(value)):
        raise ValueError(f"{where}: expected a number, got {text!r}")
    return value


def load_gpx(
    path: str | Path,
    *,
    closed: bool = True,
    speed_limit_mps: float | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> Track:
    """Load a centreline with elevation from a GPX track (or route).

    Args:
        path: GPX file. Every point must carry elevation.
        closed: True for a closed loop (the last point joins the first).
        speed_limit_mps: Uniform speed limit to apply.
        name: Label; defaults to the file stem.
        kwargs: Passed to `Track.from_profile`.

    Returns:
        The gridded track.
    """
    import gpxpy

    with open(path, encoding="utf-8") as handle:
        gpx = gpxpy.parse(handle)
    if len(gpx.tracks or gpx.routes) > 1:
        raise ValueError(f"{path}: holds more than one track, keep only one")
    points = [p for t in gpx.tracks for s in t.segments for p in s.points]
    if not points:
        points = [p for r in gpx.routes for p in r.points]
    if len(points) < 3:
        raise ValueError(f"{path}: needs at least three points")
    if any(p.elevation is None for p in points):
        raise ValueError(f"{path}: every point needs an elevation")
    lat, lon, ele = (
        np.array(
            [
                _number(getattr(p, name), f"{path}: point {i}, {name}")
                for i, p in enumerate(points, start=1)
            ]
        )
        for name in ("latitude", "longitude", "elevation")
    )
    return _track_from_points(
        lat,
        lon,
        ele,
        closed,
        speed_limit_mps,
        name or Path(path).stem,
        str(path),
        kwargs,
    )


def _track_from_points(lat, lon, ele, closed, limit, name, source, kwargs) -> Track:
    try:
        dist, z, kappa, point = _profile_from_points(lat, lon, ele, closed)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from None
    limits = None if limit is None else np.broadcast_to(limit, lat.shape)[point]
    return Track.from_profile(
        dist,
        z,
        curvature_1pm=kappa,
        speed_limit_mps=limits,
        closed=closed,
        name=name,
        metadata={"source": source},
        **kwargs,
    )


def load_csv(
    path: str | Path,
    *,
    closed: bool = True,
    speed_limit_mps: float | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> Track:
    """Load a centreline from CSV.

    Two layouts are accepted (header names are case-insensitive):

    * ``distance_m, elevation_m`` with optional ``speed_limit_mps`` and
      ``curvature_1pm`` columns; for a closed loop, the last row is the point
      where the lap closes (its distance is the lap length);
    * ``lat, lon, elevation_m`` (or ``latitude``/``longitude``), with optional
      ``speed_limit_mps``. These points are used even if the file also has
      ``distance_m``.

    Every cell needs a number. In ``speed_limit_mps``, ``inf``, ``nan`` and
    ``0`` mean no limit.

    Args:
        path: CSV file.
        closed: True for a closed loop.
        speed_limit_mps: Uniform speed limit used when the file has none.
        name: Label; defaults to the file stem.
        kwargs: Passed to `Track.from_profile`.

    Returns:
        The gridded track.
    """
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        reader.fieldnames = [n.strip().lower() for n in reader.fieldnames or ()]
        rows = list(reader)
    if len(rows) < 3:
        raise ValueError(f"{path}: needs at least three rows")
    cols = set(rows[0])

    for i, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(f"{path}: row {i} has more values than the header")
    for col in cols - {"speed_limit_mps"}:
        if "limit" in col or "max" in col:
            raise ValueError(f"{path}: unknown column {col}, use speed_limit_mps")

    def column(*names: str, unlimited: bool = False) -> Array | None:
        for n in names:
            if n in cols:
                return np.array(
                    [
                        _number(r[n], f"{path}: row {i}, {n}", unlimited)
                        for i, r in enumerate(rows, start=2)
                    ]
                )
        return None

    label = name or Path(path).stem
    ele = column("elevation_m", "elevation", "ele")
    if ele is None:
        raise ValueError(f"{path}: needs an elevation_m column")
    limit_col = column("speed_limit_mps", unlimited=True)
    dist = column("distance_m", "distance")
    if limit_col is None and speed_limit_mps is not None:
        limit_col = np.full(len(rows), float(speed_limit_mps))
    lat = column("lat", "latitude")
    lon = column("lon", "longitude", "lng")
    if lat is not None and lon is not None:
        return _track_from_points(
            lat, lon, ele, closed, limit_col, label, str(path), kwargs
        )
    if dist is None:
        raise ValueError(f"{path}: needs distance_m or lat/lon columns")
    return Track.from_profile(
        dist,
        ele,
        curvature_1pm=column("curvature_1pm", "curvature"),
        speed_limit_mps=limit_col,
        closed=closed,
        name=label,
        metadata={"source": str(path)},
        **kwargs,
    )


def from_grades(
    segments: Iterable[tuple[float, float]],
    *,
    cell_length_m: float = 10.0,
    closed: bool | None = None,
    name: str = "synthetic",
) -> Track:
    """Build a track from ``(length_m, sin_theta)`` segments.

    Segment boundaries should be multiples of ``cell_length_m`` so each cell
    has exactly one grade.

    Args:
        segments: Consecutive segments of constant grade.
        cell_length_m: Grid spacing.
        closed: Whether the track is a closed loop. Defaults to True when the
            elevation returns to its start, else False (an open segment whose
            ends are level buffers).
        name: Label.

    Returns:
        A track with exact piecewise-constant grade.
    """
    segs = [(float(length), float(grade)) for length, grade in segments]
    grades: list[float] = []
    for length, grade in segs:
        cells = length / cell_length_m
        if abs(cells - round(cells)) > 1e-9:
            raise ValueError("segment lengths must be multiples of the cell length")
        grades.extend([grade] * int(np.rint(cells)))
    sin_theta = np.array(grades, dtype=float)
    n = len(sin_theta)
    nodes = np.arange(n + 1) * cell_length_m
    h = np.concatenate([[0.0], np.cumsum(sin_theta * cell_length_m)])
    if closed is None:
        closed = abs(h[-1]) < 1e-9
    return Track(
        name=name,
        cell_length_m=cell_length_m,
        distance_m=nodes,
        elevation_m=h,
        sin_theta=sin_theta,
        curvature_1pm=np.zeros(n),
        speed_limit_mps=np.full(n, np.inf),
        closed=bool(closed),
        metadata={"source": "synthetic", "segments": segs},
    )


def level(
    length_m: float, *, cell_length_m: float = 10.0, name: str = "level"
) -> Track:
    """A level closed loop."""
    return from_grades(
        [(length_m, 0.0)], cell_length_m=cell_length_m, closed=True, name=name
    )


def feature(
    profile: Sequence[tuple[float, float]],
    *,
    buffer_m: float = 2000.0,
    cell_length_m: float = 10.0,
    name: str = "feature",
) -> Track:
    """A feature (list of ``(length_m, sin_theta)``) between level buffers.

    The result is an open segment unless the feature's elevation closes.
    """
    segs = [(buffer_m, 0.0), *profile, (buffer_m, 0.0)]
    return from_grades(segs, cell_length_m=cell_length_m, name=name)


def sinusoid(
    length_m: float,
    amplitude_m: float,
    *,
    wavelength_m: float | None = None,
    cell_length_m: float = 10.0,
    name: str = "sinusoid",
) -> Track:
    """A closed loop with ``h(x) = A sin(2 pi x / wavelength)``.

    The grade of each cell is the exact chord slope of ``h`` over the cell, so
    the grade sums to zero.
    """
    wavelength = length_m if wavelength_m is None else wavelength_m
    n = int(np.rint(length_m / cell_length_m))
    nodes = np.linspace(0.0, length_m, n + 1)
    h = amplitude_m * np.sin(2.0 * np.pi * nodes / wavelength)
    h[-1] = h[0]
    sin_theta = np.diff(h) / (length_m / n)
    return Track(
        name=name,
        cell_length_m=length_m / n,
        distance_m=nodes,
        elevation_m=h,
        sin_theta=sin_theta,
        curvature_1pm=np.zeros(n),
        speed_limit_mps=np.full(n, np.inf),
        closed=True,
        metadata={"source": "synthetic", "amplitude_m": amplitude_m},
    )

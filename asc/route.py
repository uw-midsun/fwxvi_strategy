"""ASC 2026 route parsing and route data helpers.

Date: 2026-06-20
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Iterable, Literal
import math
import re
import xml.etree.ElementTree as ET

import numpy as np


ASC_2026_DIR = Path(__file__).parent.parent / "data" / "asc_2026"
BASE_ROUTE_FILE = "Base Route Segments.gpx"
REGULAR_LOOPS_FILE = "Optional Loops.gpx"
EXTENDED_LOOPS_FILE = "Optional Extended Loops.gpx"
STOPS_FILE = "Stops.gpx"

StopKind = Literal["start", "checkpoint", "stage_stop", "finish"]
LoopKind = Literal["regular", "extended"]

GPX_NS = {"gpx": "http://www.topografix.com/GPX/1/1"}

MILES_PER_HOUR_TO_MPS = 0.44704
ASC_2026_MIN_HIGHWAY_SPEED_MPS = 20.0 * MILES_PER_HOUR_TO_MPS
ASC_2026_MAX_SPEED_MPS = 65.0 * MILES_PER_HOUR_TO_MPS
ASC_2026_CHECKPOINT_HOLD_S = 30.0 * 60.0
ASC_2026_STAGE_LOOP_HOLD_S = 30.0 * 60.0
ASC_2026_LOOP_HOLD_S = 5.0 * 60.0
ASC_2026_END_OF_DAY_GRACE_EARLY_S = 15.0 * 60.0
ASC_2026_IMPOUND_START_S = 20.0 * 3600.0
ASC_2026_IMPOUND_END_S = 7.0 * 3600.0


@dataclass(frozen=True)
class ControlTiming:
    """Published ASC 2026 timing for one Stage/Check Point.

    Datetimes are naive because every 2026 Tour time is published in US
    Central Time. ``earliest_release_at`` applies to the next Base Leg;
    checkpoint loops may begin after the checkpoint hold has been served.
    """

    open_at: datetime | None = None
    earliest_release_at: datetime | None = None
    close_at: datetime | None = None
    loop_close_at: datetime | None = None
    driving_resumption_at: datetime | None = None
    next_stage_start_at: datetime | None = None
    mandatory_hold_s: float = 0.0


def _event_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


# Official Route Book, published July 1, 2026, including the Amarillo opening
# time published in Route Bulletin #3. Route Book timing is the source of truth
# when these values differ from generic defaults in the Regulations.
ASC_2026_CONTROL_TIMINGS: dict[str, ControlTiming] = {
    "minneapolis-mn": ControlTiming(
        next_stage_start_at=_event_time("2026-07-25T09:00")
    ),
    "la-crosse-wi": ControlTiming(
        open_at=_event_time("2026-07-25T11:45"),
        earliest_release_at=_event_time("2026-07-25T14:30"),
        close_at=_event_time("2026-07-25T15:00"),
        loop_close_at=_event_time("2026-07-25T15:30"),
        driving_resumption_at=_event_time("2026-07-25T14:45"),
        mandatory_hold_s=ASC_2026_CHECKPOINT_HOLD_S,
    ),
    "normal-il": ControlTiming(
        open_at=_event_time("2026-07-26T11:45"),
        earliest_release_at=_event_time("2026-07-27T11:00"),
        close_at=_event_time("2026-07-27T11:30"),
        loop_close_at=_event_time("2026-07-27T12:00"),
        driving_resumption_at=_event_time("2026-07-27T11:15"),
        mandatory_hold_s=ASC_2026_CHECKPOINT_HOLD_S,
    ),
    "edwardsville-il": ControlTiming(
        open_at=_event_time("2026-07-27T14:00"),
        close_at=_event_time("2026-07-27T18:00"),
        loop_close_at=_event_time("2026-07-27T18:00"),
        next_stage_start_at=_event_time("2026-07-28T09:00"),
        mandatory_hold_s=ASC_2026_STAGE_LOOP_HOLD_S,
    ),
    "rolla-mo": ControlTiming(
        open_at=_event_time("2026-07-28T12:15"),
        earliest_release_at=_event_time("2026-07-28T15:30"),
        close_at=_event_time("2026-07-28T16:45"),
        loop_close_at=_event_time("2026-07-28T17:00"),
        driving_resumption_at=_event_time("2026-07-28T15:45"),
        mandatory_hold_s=ASC_2026_CHECKPOINT_HOLD_S,
    ),
    "carthage-mo": ControlTiming(
        open_at=_event_time("2026-07-29T10:15"),
        close_at=_event_time("2026-07-29T18:00"),
        loop_close_at=_event_time("2026-07-29T18:00"),
        next_stage_start_at=_event_time("2026-07-30T09:00"),
        mandatory_hold_s=ASC_2026_STAGE_LOOP_HOLD_S,
    ),
    "tulsa-ok": ControlTiming(
        open_at=_event_time("2026-07-30T12:00"),
        earliest_release_at=_event_time("2026-07-30T15:15"),
        close_at=_event_time("2026-07-30T15:45"),
        loop_close_at=_event_time("2026-07-30T16:15"),
        driving_resumption_at=_event_time("2026-07-30T15:30"),
        mandatory_hold_s=ASC_2026_CHECKPOINT_HOLD_S,
    ),
    "elk-city-ok": ControlTiming(
        open_at=_event_time("2026-07-31T11:15"),
        close_at=_event_time("2026-07-31T18:00"),
        loop_close_at=_event_time("2026-07-31T18:00"),
        next_stage_start_at=_event_time("2026-08-01T09:00"),
        mandatory_hold_s=ASC_2026_STAGE_LOOP_HOLD_S,
    ),
    "amarillo-tx": ControlTiming(
        open_at=_event_time("2026-08-01T12:00"),
        close_at=_event_time("2026-08-01T16:00"),
    ),
}


@dataclass(frozen=True)
class SegmentFileSpec:
    """Known ASC 2026 segment metadata for the per-file GPX package."""

    filename: str
    segment_id: str
    start_name: str
    end_name: str
    end_kind: StopKind


ASC_2026_SEGMENT_FILES: tuple[SegmentFileSpec, ...] = (
    SegmentFileSpec(
        "Seg1A.gpx", "1A", "Minneapolis, MN", "La Crosse, WI", "checkpoint"
    ),
    SegmentFileSpec("Seg1B.gpx", "1B", "La Crosse, WI", "Normal, IL", "checkpoint"),
    SegmentFileSpec("Seg1C.gpx", "1C", "Normal, IL", "Edwardsville, IL", "stage_stop"),
    SegmentFileSpec("Seg2D.gpx", "2D", "Edwardsville, IL", "Rolla, MO", "checkpoint"),
    SegmentFileSpec("Seg2E.gpx", "2E", "Rolla, MO", "Carthage, MO", "stage_stop"),
    SegmentFileSpec("Seg3F.gpx", "3F", "Carthage, MO", "Tulsa, OK", "checkpoint"),
    SegmentFileSpec("Seg3G.gpx", "3G", "Tulsa, OK", "Elk City, OK", "stage_stop"),
    SegmentFileSpec("Seg4H.gpx", "4H", "Elk City, OK", "Amarillo, TX", "finish"),
)


@dataclass(frozen=True)
class RouteStop:
    """A start line, checkpoint, stage stop, or finish line on the ASC route."""

    id: str
    kind: StopKind
    name: str
    description: str
    lat: float
    lon: float
    route_distance_m: float | None = None
    timing: ControlTiming | None = None


@dataclass(frozen=True)
class RouteTrack:
    """A GPX track with computed route metrics aligned to each point."""

    id: str
    name: str
    description: str
    lat: np.ndarray
    lon: np.ndarray
    elevation_m: np.ndarray
    distance_m: np.ndarray
    bearing_deg: np.ndarray
    grade_deg: np.ndarray
    start_stop_id: str | None = None
    end_stop_id: str | None = None

    @property
    def total_distance_m(self) -> float:
        """Total track distance in meters."""
        return float(self.distance_m[-1]) if len(self.distance_m) else 0.0


@dataclass(frozen=True)
class OptionalLoop:
    """An optional checkpoint or stage-stop loop."""

    id: str
    name: str
    kind: LoopKind
    track: RouteTrack
    associated_stop_id: str | None
    min_speed_mps: float | None = None

    @property
    def distance_m(self) -> float:
        """Loop distance in meters."""
        return self.track.total_distance_m


@dataclass(frozen=True)
class RoutePosition:
    """A GPS coordinate projected onto the official ASC base route."""

    route_distance_m: float
    latitude: float
    longitude: float
    elevation_m: float
    snap_distance_m: float


@dataclass(frozen=True)
class RouteSlice:
    """A selected section of the official base route for simulation."""

    label: str
    start_stop_id: str
    end_stop_id: str
    lat: np.ndarray
    lon: np.ndarray
    elevation_m: np.ndarray
    distance_m: np.ndarray
    bearing_deg: np.ndarray
    grade_deg: np.ndarray
    start_route_distance_m: float | None = None
    end_route_distance_m: float | None = None
    start_snap_distance_m: float = 0.0
    end_snap_distance_m: float = 0.0

    @property
    def total_distance_m(self) -> float:
        """Total selected-route distance in meters."""
        return float(self.distance_m[-1]) if len(self.distance_m) else 0.0

    def interpolated(self, spacing_m: float = 250.0) -> "RouteSlice":
        """Return this route slice resampled at a regular distance spacing."""
        return interpolate_route_slice(self, spacing_m=spacing_m)


@dataclass(frozen=True)
class AscRoute:
    """Full ASC route package: base segments, stops, and optional loops."""

    base_segments: list[RouteTrack]
    stops: list[RouteStop]
    loops: list[OptionalLoop]

    def stop_by_id(self, stop_id: str) -> RouteStop:
        """Return a stop by stable id."""
        for stop in self.stops:
            if stop.id == stop_id:
                return stop
        raise KeyError(f"Unknown route stop: {stop_id}")

    def segment_labels(self) -> list[tuple[str, str]]:
        """Return GUI-friendly labels for selectable base segments."""
        return [
            (segment.id, _segment_label(segment, self.stops))
            for segment in self.base_segments
        ]

    def route_slice(self, start_stop_id: str, end_stop_id: str) -> RouteSlice:
        """Build a contiguous route slice between two stops.

        Args:
            start_stop_id: Stop id where the slice starts.
            end_stop_id: Stop id where the slice ends.

        Returns:
            RouteSlice with cumulative distance reset to zero.
        """
        start_idx = _stop_index(self.stops, start_stop_id)
        end_idx = _stop_index(self.stops, end_stop_id)
        if end_idx <= start_idx:
            raise ValueError("End stop must come after start stop.")

        segments = self.base_segments[start_idx:end_idx]
        if not segments:
            raise ValueError("No base route segments found for selected stop range.")

        lat_parts = []
        lon_parts = []
        ele_parts = []
        dist_parts = []
        bearing_parts = []
        offset = 0.0
        previous_elevation_m = None
        for idx, segment in enumerate(segments):
            start = 1 if idx > 0 else 0
            segment_elevation_m = segment.elevation_m
            if previous_elevation_m is not None:
                # Some official segment files start on opposite sides of a
                # control area. Their small, unknown connector is not part of
                # either GPX track or the summed official segment distance.
                # Align the next segment's elevation datum at the zero-distance
                # join so we preserve its internal climbs/descents without
                # inventing a steep boundary grade across the omitted connector.
                segment_elevation_m = segment_elevation_m + (
                    previous_elevation_m - segment_elevation_m[0]
                )
            lat_parts.append(segment.lat[start:])
            lon_parts.append(segment.lon[start:])
            ele_parts.append(segment_elevation_m[start:])
            bearing_parts.append(segment.bearing_deg[start:])
            dist_parts.append(segment.distance_m[start:] + offset)
            offset += segment.total_distance_m
            previous_elevation_m = float(segment_elevation_m[-1])

        distance_m = np.concatenate(dist_parts)
        distance_m -= distance_m[0]
        elevation_m = np.concatenate(ele_parts)
        start_stop = self.stop_by_id(start_stop_id)
        end_stop = self.stop_by_id(end_stop_id)
        return RouteSlice(
            label=f"{start_stop.name} to {end_stop.name}",
            start_stop_id=start_stop_id,
            end_stop_id=end_stop_id,
            lat=np.concatenate(lat_parts),
            lon=np.concatenate(lon_parts),
            elevation_m=elevation_m,
            distance_m=distance_m,
            bearing_deg=np.concatenate(bearing_parts),
            grade_deg=grade_angles(elevation_m, distance_m, window_size=1),
            start_route_distance_m=start_stop.route_distance_m,
            end_route_distance_m=end_stop.route_distance_m,
        )

    def snap_to_base_route(
        self,
        latitude: float,
        longitude: float,
        *,
        max_distance_m: float = 2_000.0,
    ) -> RoutePosition:
        """Project a GPS coordinate onto the nearest official base-route segment.

        Segment files are evaluated separately so a point cannot snap onto an
        artificial straight connector between two GPX files at a control area.
        ``route_distance_m`` is measured from the beginning of the base route.
        """
        _validate_coordinate(latitude, longitude)
        if not math.isfinite(max_distance_m) or max_distance_m <= 0.0:
            raise ValueError("Maximum route snap distance must be positive.")
        if not self.base_segments:
            raise ValueError("The loaded route has no base segments.")

        best: RoutePosition | None = None
        route_offset_m = 0.0
        for segment in self.base_segments:
            local = _snap_to_track(segment, latitude, longitude)
            candidate = RoutePosition(
                route_distance_m=route_offset_m + local.route_distance_m,
                latitude=local.latitude,
                longitude=local.longitude,
                elevation_m=local.elevation_m,
                snap_distance_m=local.snap_distance_m,
            )
            if best is None or candidate.snap_distance_m < best.snap_distance_m:
                best = candidate
            route_offset_m += segment.total_distance_m

        assert best is not None  # Every parsed base segment has at least one point.
        if best.snap_distance_m > max_distance_m:
            raise ValueError(
                "GPS coordinate is "
                f"{best.snap_distance_m / 1000.0:.2f} km from the ASC base route; "
                f"the allowed snap distance is {max_distance_m / 1000.0:.2f} km."
            )
        return best

    def route_slice_between_coordinates(
        self,
        start_latitude: float,
        start_longitude: float,
        end_latitude: float,
        end_longitude: float,
        *,
        max_snap_distance_m: float = 2_000.0,
        allow_intermediate_stops: bool = False,
    ) -> RouteSlice:
        """Build a forward base-route slice between two snapped GPS points.

        ``allow_intermediate_stops`` is reserved for non-strategy model checks.
        Race planning must stop at mandatory controls so their holds can be
        modelled explicitly.
        """
        start = self.snap_to_base_route(
            start_latitude,
            start_longitude,
            max_distance_m=max_snap_distance_m,
        )
        end = self.snap_to_base_route(
            end_latitude,
            end_longitude,
            max_distance_m=max_snap_distance_m,
        )
        if end.route_distance_m <= start.route_distance_m + 1.0:
            raise ValueError(
                "End GPS point must be farther along the official ASC base route "
                "than the start GPS point."
            )
        intermediate_stops = [
            stop
            for stop in self.stops
            if stop.route_distance_m is not None
            and start.route_distance_m + 1.0
            < stop.route_distance_m
            < end.route_distance_m - 1.0
        ]
        if intermediate_stops and not allow_intermediate_stops:
            names = ", ".join(stop.name for stop in intermediate_stops)
            raise ValueError(
                "GPS route slice crosses an intermediate mandatory control "
                f"({names}). End the plan at that control and start a new plan "
                "after its required hold."
            )

        full_route = self.route_slice(self.stops[0].id, self.stops[-1].id)
        start_stop = self.stop_at_distance(start.route_distance_m, tolerance_m=50.0)
        end_stop = self.stop_at_distance(end.route_distance_m, tolerance_m=50.0)
        start_label = (
            start_stop.name
            if start_stop is not None
            else f"GPS {start.latitude:.5f}, {start.longitude:.5f}"
        )
        end_label = (
            end_stop.name
            if end_stop is not None
            else f"GPS {end.latitude:.5f}, {end.longitude:.5f}"
        )
        sliced = _slice_route_by_distance(
            full_route,
            start,
            end,
            label=f"{start_label} to {end_label}",
            start_stop_id=start_stop.id if start_stop is not None else "gps-start",
            end_stop_id=end_stop.id if end_stop is not None else "gps-end",
        )
        return sliced

    def next_stage_boundary_after_distance(self, distance_m: float) -> RouteStop:
        """Return the next Stage Point or finish after a base-route position."""
        for stop in self.stops:
            if (
                stop.kind in {"stage_stop", "finish"}
                and stop.route_distance_m is not None
                and stop.route_distance_m > distance_m + 1.0
            ):
                return stop
        raise ValueError(
            "No ASC Stage Point or finish remains after the selected start."
        )

    def route_slice_to_next_stage(self, start_stop_id: str) -> RouteSlice:
        """Build the remaining base route from a control to its Stage Point."""
        start_stop = self.stop_by_id(start_stop_id)
        if start_stop.route_distance_m is None:
            raise ValueError(f"{start_stop.name} has no base-route distance.")
        boundary = self.next_stage_boundary_after_distance(start_stop.route_distance_m)
        return self.route_slice(start_stop.id, boundary.id)

    def route_slice_from_coordinate_to_next_stage(
        self,
        start_latitude: float,
        start_longitude: float,
        *,
        max_snap_distance_m: float = 2_000.0,
    ) -> RouteSlice:
        """Build a forward slice from a GPS point to the next Stage Point."""
        start = self.snap_to_base_route(
            start_latitude,
            start_longitude,
            max_distance_m=max_snap_distance_m,
        )
        boundary = self.next_stage_boundary_after_distance(start.route_distance_m)
        assert boundary.route_distance_m is not None

        full_route = self.route_slice(self.stops[0].id, self.stops[-1].id)
        end_distance_m = float(boundary.route_distance_m)
        end = RoutePosition(
            route_distance_m=end_distance_m,
            latitude=float(
                np.interp(end_distance_m, full_route.distance_m, full_route.lat)
            ),
            longitude=float(
                np.interp(end_distance_m, full_route.distance_m, full_route.lon)
            ),
            elevation_m=float(
                np.interp(end_distance_m, full_route.distance_m, full_route.elevation_m)
            ),
            snap_distance_m=0.0,
        )
        start_stop = self.stop_at_distance(start.route_distance_m, tolerance_m=50.0)
        start_label = (
            start_stop.name
            if start_stop is not None
            else f"GPS {start.latitude:.5f}, {start.longitude:.5f}"
        )
        return _slice_route_by_distance(
            full_route,
            start,
            end,
            label=f"{start_label} onward · Stage Point {boundary.name}",
            start_stop_id=start_stop.id if start_stop is not None else "gps-start",
            end_stop_id=boundary.id,
        )

    def segment_slice(self, segment_id: str) -> RouteSlice:
        """Build a route slice for a single base route segment."""
        for segment in self.base_segments:
            if segment.id == segment_id:
                if segment.start_stop_id is None or segment.end_stop_id is None:
                    raise ValueError(
                        f"Segment {segment_id} is missing stop associations."
                    )
                return RouteSlice(
                    label=_segment_label(segment, self.stops),
                    start_stop_id=segment.start_stop_id,
                    end_stop_id=segment.end_stop_id,
                    lat=segment.lat.copy(),
                    lon=segment.lon.copy(),
                    elevation_m=segment.elevation_m.copy(),
                    distance_m=segment.distance_m.copy(),
                    bearing_deg=segment.bearing_deg.copy(),
                    grade_deg=segment.grade_deg.copy(),
                )
        raise KeyError(f"Unknown segment id: {segment_id}")

    def loops_for_stop(self, stop_id: str) -> list[OptionalLoop]:
        """Return loops associated with the selected stop."""
        return [loop for loop in self.loops if loop.associated_stop_id == stop_id]

    def stop_after_distance(self, distance_m: float) -> RouteStop | None:
        """Return the next route stop after a cumulative base-route distance."""
        for stop in self.stops:
            if stop.route_distance_m is not None and stop.route_distance_m > distance_m:
                return stop
        return None

    def stop_at_distance(
        self, distance_m: float, tolerance_m: float = 1.0
    ) -> RouteStop | None:
        """Return a route stop at a cumulative base-route distance, if any."""
        for stop in self.stops:
            if stop.route_distance_m is None:
                continue
            if abs(stop.route_distance_m - distance_m) <= tolerance_m:
                return stop
        return None

    def distance_label(self, distance_m: float) -> str:
        """Return a human-readable location label for a base-route distance."""
        if not self.base_segments:
            return f"{distance_m / 1000:.1f} km"

        offset = 0.0
        for segment in self.base_segments:
            end = offset + segment.total_distance_m
            if distance_m <= end + 1.0:
                start = next(
                    (
                        stop.name
                        for stop in self.stops
                        if stop.id == segment.start_stop_id
                    ),
                    "Unknown",
                )
                finish = next(
                    (
                        stop.name
                        for stop in self.stops
                        if stop.id == segment.end_stop_id
                    ),
                    "Unknown",
                )
                into_segment_km = max(0.0, distance_m - offset) / 1000.0
                return (
                    f"{into_segment_km:.1f} km into Segment {segment.id} "
                    f"({start} to {finish})"
                )
            offset = end

        return f"{distance_m / 1000:.1f} km, beyond final base segment"


def load_asc_2026_route(route_dir: str | Path = ASC_2026_DIR) -> AscRoute:
    """Parse all ASC 2026 GPX route files into an AscRoute."""
    route_dir = Path(route_dir)
    if not (route_dir / STOPS_FILE).exists():
        return _load_individual_asc_2026_route(route_dir)

    stops = parse_stops(route_dir / STOPS_FILE)
    segments = parse_tracks(route_dir / BASE_ROUTE_FILE)
    segments = _associate_segments_with_stops(segments, stops)
    stops = _attach_asc_2026_timings(_attach_stop_distances(stops, segments))

    loops = []
    loops.extend(
        _wrap_loops(
            parse_tracks(route_dir / REGULAR_LOOPS_FILE), "regular", stops, segments
        )
    )
    loops.extend(
        _wrap_loops(
            parse_tracks(route_dir / EXTENDED_LOOPS_FILE), "extended", stops, segments
        )
    )
    return AscRoute(base_segments=segments, stops=stops, loops=loops)


def _load_individual_asc_2026_route(route_dir: Path) -> AscRoute:
    """Parse the per-segment ASC 2026 GPX package distributed by route file."""
    stops_by_name: dict[str, RouteStop] = {}
    segments: list[RouteTrack] = []

    for idx, spec in enumerate(ASC_2026_SEGMENT_FILES):
        path = route_dir / spec.filename
        if not path.exists():
            raise FileNotFoundError(f"Missing ASC 2026 route file: {path}")

        track = _retitled_track(
            parse_tracks(path)[0],
            track_id=spec.segment_id,
            name=f"Segment {spec.segment_id}",
            description=f"{spec.start_name} to {spec.end_name}",
        )

        start_kind: StopKind = (
            "start" if idx == 0 else stops_by_name[spec.start_name].kind
        )
        start_stop = stops_by_name.get(spec.start_name)
        if start_stop is None:
            start_stop = RouteStop(
                id=_slugify(spec.start_name),
                kind=start_kind,
                name=spec.start_name,
                description="",
                lat=float(track.lat[0]),
                lon=float(track.lon[0]),
            )
            stops_by_name[spec.start_name] = start_stop

        end_stop = stops_by_name.get(spec.end_name)
        if end_stop is None:
            end_stop = RouteStop(
                id=_slugify(spec.end_name),
                kind=spec.end_kind,
                name=spec.end_name,
                description="",
                lat=float(track.lat[-1]),
                lon=float(track.lon[-1]),
            )
            stops_by_name[spec.end_name] = end_stop

        segments.append(
            _with_stop_association(
                track,
                start_stop_id=start_stop.id,
                end_stop_id=end_stop.id,
            )
        )

    stops = list(stops_by_name.values())
    stops = _attach_asc_2026_timings(_attach_stop_distances(stops, segments))
    loops = _load_individual_loops(route_dir, stops, segments)
    return AscRoute(base_segments=segments, stops=stops, loops=loops)


def _attach_asc_2026_timings(stops: list[RouteStop]) -> list[RouteStop]:
    """Attach the published schedule without coupling it to mutable GUI values."""
    return [
        replace(stop, timing=ASC_2026_CONTROL_TIMINGS.get(stop.id)) for stop in stops
    ]


def _load_individual_loops(
    route_dir: Path, stops: list[RouteStop], segments: list[RouteTrack]
) -> list[OptionalLoop]:
    loops = []
    for path in sorted(route_dir.glob("Loop*.gpx")):
        loop_id = path.stem.removeprefix("Loop").upper()
        kind: LoopKind = "extended" if loop_id.endswith("X") else "regular"
        track = _retitled_track(
            parse_tracks(path)[0],
            track_id=loop_id,
            name=f"Loop {loop_id}",
            description="",
        )
        associated_stop_id = _loop_stop_from_id(loop_id, segments)
        if associated_stop_id is None:
            associated_stop_id = _nearest_stop_id(track.lat[0], track.lon[0], stops)
        loops.append(
            OptionalLoop(
                id=loop_id,
                name=f"Loop {loop_id}",
                kind=kind,
                track=track,
                associated_stop_id=associated_stop_id,
            )
        )
    return loops


def _retitled_track(
    track: RouteTrack, track_id: str, name: str, description: str
) -> RouteTrack:
    return RouteTrack(
        id=track_id,
        name=name,
        description=description,
        lat=track.lat,
        lon=track.lon,
        elevation_m=track.elevation_m,
        distance_m=track.distance_m,
        bearing_deg=track.bearing_deg,
        grade_deg=track.grade_deg,
        start_stop_id=track.start_stop_id,
        end_stop_id=track.end_stop_id,
    )


def _with_stop_association(
    track: RouteTrack, start_stop_id: str, end_stop_id: str
) -> RouteTrack:
    return RouteTrack(
        id=track.id,
        name=track.name,
        description=track.description,
        lat=track.lat,
        lon=track.lon,
        elevation_m=track.elevation_m,
        distance_m=track.distance_m,
        bearing_deg=track.bearing_deg,
        grade_deg=track.grade_deg,
        start_stop_id=start_stop_id,
        end_stop_id=end_stop_id,
    )


def interpolate_route_slice(
    route_slice: RouteSlice, spacing_m: float = 250.0
) -> RouteSlice:
    """Resample a route slice to regularly spaced distance points.

    Args:
        route_slice: Route section to resample.
        spacing_m: Target spacing between plotted/interpolated points.

    Returns:
        RouteSlice with lat/lon/elevation/bearing/grade aligned to a uniform
        distance axis. The final point is always included.
    """
    if len(route_slice.distance_m) < 2 or route_slice.total_distance_m <= 0.0:
        return route_slice
    spacing_m = max(float(spacing_m), 1.0)
    distance_m = np.arange(0.0, route_slice.total_distance_m, spacing_m)
    if len(distance_m) == 0 or distance_m[-1] < route_slice.total_distance_m:
        distance_m = np.append(distance_m, route_slice.total_distance_m)
    elevation_m = np.interp(distance_m, route_slice.distance_m, route_slice.elevation_m)
    return RouteSlice(
        label=route_slice.label,
        start_stop_id=route_slice.start_stop_id,
        end_stop_id=route_slice.end_stop_id,
        lat=np.interp(distance_m, route_slice.distance_m, route_slice.lat),
        lon=np.interp(distance_m, route_slice.distance_m, route_slice.lon),
        elevation_m=elevation_m,
        distance_m=distance_m,
        bearing_deg=np.interp(
            distance_m, route_slice.distance_m, route_slice.bearing_deg
        ),
        grade_deg=grade_angles(elevation_m, distance_m, window_size=1),
        start_route_distance_m=route_slice.start_route_distance_m,
        end_route_distance_m=route_slice.end_route_distance_m,
        start_snap_distance_m=route_slice.start_snap_distance_m,
        end_snap_distance_m=route_slice.end_snap_distance_m,
    )


def _snap_to_track(
    track: RouteTrack, latitude: float, longitude: float
) -> RoutePosition:
    """Return the nearest projection of a coordinate onto one route track."""
    if len(track.lat) == 0:
        raise ValueError(f"Route track {track.id} has no points.")
    if len(track.lat) == 1:
        return RoutePosition(
            route_distance_m=0.0,
            latitude=float(track.lat[0]),
            longitude=float(track.lon[0]),
            elevation_m=float(track.elevation_m[0]),
            snap_distance_m=haversine(
                latitude, longitude, float(track.lat[0]), float(track.lon[0])
            ),
        )

    earth_radius_m = 6_371_000.0
    latitude_scale = math.pi * earth_radius_m / 180.0
    longitude_scale = latitude_scale * math.cos(math.radians(latitude))
    x = (np.asarray(track.lon, dtype=float) - longitude) * longitude_scale
    y = (np.asarray(track.lat, dtype=float) - latitude) * latitude_scale
    start_xy = np.column_stack((x[:-1], y[:-1]))
    delta_xy = np.column_stack((np.diff(x), np.diff(y)))
    lengths_sq = np.sum(delta_xy * delta_xy, axis=1)
    projection = np.zeros(len(delta_xy), dtype=float)
    usable = lengths_sq > 1.0e-12
    projection[usable] = (
        -np.sum(start_xy[usable] * delta_xy[usable], axis=1) / lengths_sq[usable]
    )
    projection = np.clip(projection, 0.0, 1.0)
    projected_xy = start_xy + projection[:, None] * delta_xy
    projected_distance_sq = np.sum(projected_xy * projected_xy, axis=1)
    segment_index = int(np.argmin(projected_distance_sq))
    fraction = float(projection[segment_index])

    snapped_latitude = float(
        track.lat[segment_index]
        + fraction * (track.lat[segment_index + 1] - track.lat[segment_index])
    )
    snapped_longitude = float(
        track.lon[segment_index]
        + fraction * (track.lon[segment_index + 1] - track.lon[segment_index])
    )
    snapped_elevation_m = float(
        track.elevation_m[segment_index]
        + fraction
        * (track.elevation_m[segment_index + 1] - track.elevation_m[segment_index])
    )
    route_distance_m = float(
        track.distance_m[segment_index]
        + fraction
        * (track.distance_m[segment_index + 1] - track.distance_m[segment_index])
    )
    return RoutePosition(
        route_distance_m=route_distance_m,
        latitude=snapped_latitude,
        longitude=snapped_longitude,
        elevation_m=snapped_elevation_m,
        snap_distance_m=haversine(
            latitude, longitude, snapped_latitude, snapped_longitude
        ),
    )


def _slice_route_by_distance(
    full_route: RouteSlice,
    start: RoutePosition,
    end: RoutePosition,
    *,
    label: str,
    start_stop_id: str,
    end_stop_id: str,
) -> RouteSlice:
    """Cut a route slice at two along-route distances, including exact bounds."""
    source_distance_m = np.asarray(full_route.distance_m, dtype=float)
    interior = (source_distance_m > start.route_distance_m + 1.0e-6) & (
        source_distance_m < end.route_distance_m - 1.0e-6
    )
    absolute_distance_m = np.concatenate(
        (
            np.asarray([start.route_distance_m]),
            source_distance_m[interior],
            np.asarray([end.route_distance_m]),
        )
    )
    latitude = np.concatenate(
        (
            np.asarray([start.latitude]),
            full_route.lat[interior],
            np.asarray([end.latitude]),
        )
    )
    longitude = np.concatenate(
        (
            np.asarray([start.longitude]),
            full_route.lon[interior],
            np.asarray([end.longitude]),
        )
    )
    elevation_m = np.concatenate(
        (
            np.asarray(
                [
                    np.interp(
                        start.route_distance_m,
                        source_distance_m,
                        full_route.elevation_m,
                    )
                ]
            ),
            full_route.elevation_m[interior],
            np.asarray(
                [
                    np.interp(
                        end.route_distance_m,
                        source_distance_m,
                        full_route.elevation_m,
                    )
                ]
            ),
        )
    )
    distance_m = absolute_distance_m - start.route_distance_m
    return RouteSlice(
        label=label,
        start_stop_id=start_stop_id,
        end_stop_id=end_stop_id,
        lat=latitude,
        lon=longitude,
        elevation_m=elevation_m,
        distance_m=distance_m,
        bearing_deg=bearing(latitude, longitude),
        grade_deg=grade_angles(elevation_m, distance_m, window_size=1),
        start_route_distance_m=start.route_distance_m,
        end_route_distance_m=end.route_distance_m,
        start_snap_distance_m=start.snap_distance_m,
        end_snap_distance_m=end.snap_distance_m,
    )


def _validate_coordinate(latitude: float, longitude: float) -> None:
    if not math.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
        raise ValueError("Latitude must be a finite value between -90 and 90.")
    if not math.isfinite(longitude) or not -180.0 <= longitude <= 180.0:
        raise ValueError("Longitude must be a finite value between -180 and 180.")


def parse_stops(path: str | Path) -> list[RouteStop]:
    """Parse route stops from a GPX waypoint file."""
    root = _parse_xml(path)
    stops = []
    for idx, wpt in enumerate(root.findall("gpx:wpt", GPX_NS)):
        raw_name = _child_text(wpt, "name").strip()
        name = " ".join(raw_name.split())
        description = _extension_description(wpt)
        kind = _stop_kind(name)
        stop_id = _slugify(name) or f"stop-{idx + 1}"
        stops.append(
            RouteStop(
                id=stop_id,
                kind=kind,
                name=name,
                description=description,
                lat=float(wpt.attrib["lat"]),
                lon=float(wpt.attrib["lon"]),
            )
        )
    if not stops:
        raise ValueError(f"No waypoints found in {path}")
    return stops


def parse_tracks(path: str | Path) -> list[RouteTrack]:
    """Parse GPX tracks and compute distance, bearing, and grade arrays."""
    root = _parse_xml(path)
    tracks = []
    for idx, trk in enumerate(root.findall("gpx:trk", GPX_NS)):
        name = _child_text(trk, "name").strip() or f"Track {idx + 1}"
        description = _extension_description(trk)
        points = []
        for trkseg in trk.findall("gpx:trkseg", GPX_NS):
            for point in trkseg.findall("gpx:trkpt", GPX_NS):
                elevation_text = _child_text(point, "ele").strip()
                elevation = float(elevation_text) if elevation_text else float("nan")
                points.append(
                    (float(point.attrib["lat"]), float(point.attrib["lon"]), elevation)
                )
        if not points:
            continue
        pts = np.asarray(points, dtype=float)
        distance_m = cumulative_distance(pts[:, 0], pts[:, 1])
        elevation_m = moving_median(
            fill_missing_elevation(pts[:, 2], distance_m), window_size=3
        )
        bearing_deg = bearing(pts[:, 0], pts[:, 1])
        grade_deg = grade_angles(elevation_m, distance_m, window_size=1)
        tracks.append(
            RouteTrack(
                id=_track_id(name) or str(idx + 1),
                name=name,
                description=description,
                lat=pts[:, 0],
                lon=pts[:, 1],
                elevation_m=elevation_m,
                distance_m=distance_m,
                bearing_deg=bearing_deg,
                grade_deg=grade_deg,
            )
        )
    if not tracks:
        raise ValueError(f"No tracks found in {path}")
    return tracks


def cumulative_distance(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Compute cumulative haversine distance for route points."""
    distance_m = np.zeros(len(lat), dtype=float)
    for idx in range(1, len(lat)):
        distance_m[idx] = distance_m[idx - 1] + haversine(
            lat[idx - 1], lon[idx - 1], lat[idx], lon[idx]
        )
    return distance_m


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in meters between two latitude/longitude points."""
    earth_radius_m = 6371000.0
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * earth_radius_m * np.arcsin(np.sqrt(a)))


def bearing(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Compute true bearing in degrees at each route point."""
    bearings = np.zeros(len(lat), dtype=float)
    if len(lat) < 2:
        return bearings

    for idx in range(len(lat) - 1):
        lat1, lon1, lat2, lon2 = map(
            math.radians, (lat[idx], lon[idx], lat[idx + 1], lon[idx + 1])
        )
        dlon = lon2 - lon1
        y = math.sin(dlon) * math.cos(lat2)
        x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(
            lat2
        ) * math.cos(dlon)
        bearings[idx] = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    bearings[-1] = bearings[-2]
    return bearings


def grade_angles(
    elevation_m: np.ndarray, distance_m: np.ndarray, window_size: int = 3
) -> np.ndarray:
    """Compute road grade angles after smoothing elevation.

    Smoothing slopes directly breaks conservation of gravitational potential
    energy: integrating the resulting grades no longer reproduces the route's
    endpoint elevation change. Smoothing elevation first keeps that invariant.
    """
    grade = np.zeros(len(distance_m), dtype=float)
    if len(distance_m) < 2:
        return grade

    smoothed_elevation = moving_median(elevation_m, window_size)
    d_ele = np.diff(smoothed_elevation)
    d_dist = np.diff(distance_m)
    mask = d_dist > 1e-6
    segment_grade = np.zeros(len(d_dist), dtype=float)
    segment_grade[mask] = np.degrees(np.arctan2(d_ele[mask], d_dist[mask]))
    grade[:-1] = segment_grade
    grade[-1] = segment_grade[-1]
    return grade


def fill_missing_elevation(
    elevation_m: np.ndarray, distance_m: np.ndarray
) -> np.ndarray:
    """Interpolate missing GPX elevations and extend nearest values at edges."""
    elevation = np.asarray(elevation_m, dtype=float)
    distance = np.asarray(distance_m, dtype=float)
    if elevation.shape != distance.shape:
        raise ValueError("Elevation and distance arrays must have the same shape.")
    if len(elevation) == 0:
        return elevation.copy()

    valid = np.isfinite(elevation)
    if not np.any(valid):
        return np.zeros_like(elevation)
    if np.count_nonzero(valid) == 1:
        return np.full_like(elevation, elevation[valid][0])
    return np.interp(distance, distance[valid], elevation[valid])


def grade_at_distance(
    query_distance_m: np.ndarray | float,
    route_distance_m: np.ndarray,
    grade_deg: np.ndarray,
) -> np.ndarray:
    """Return the left-segment grade for each route-distance query.

    A stored grade belongs to the interval beginning at the corresponding route
    point. Linear interpolation between adjacent segment slopes invents grades
    that do not preserve the GPX elevation change, so simulation lookups use a
    piecewise-constant interval selection instead.
    """
    distance = np.asarray(route_distance_m, dtype=float)
    grades = np.asarray(grade_deg, dtype=float)
    query = np.asarray(query_distance_m, dtype=float)
    if distance.ndim != 1 or grades.ndim != 1 or distance.shape != grades.shape:
        raise ValueError("Route distance and grade must be aligned 1D arrays.")
    if len(distance) < 2:
        return np.full_like(query, grades[0] if len(grades) else 0.0, dtype=float)
    if np.any(np.diff(distance) < 0.0):
        raise ValueError("Route distance must be monotonic.")

    indices = np.searchsorted(distance, query, side="right") - 1
    indices = np.clip(indices, 0, len(grades) - 2)
    return grades[indices]


def interval_grade_angles(
    start_distance_m: np.ndarray | float,
    end_distance_m: np.ndarray | float,
    route_distance_m: np.ndarray,
    elevation_m: np.ndarray,
) -> np.ndarray:
    """Return energy-conserving effective grade angles over route intervals.

    The simulator advances its route coordinate by ``v * dt``. Choosing an
    effective angle whose sine is ``delta_elevation / delta_distance`` makes
    integrated gravitational energy exactly ``m * g * delta_elevation``, even
    when one integration step crosses many GPX samples.
    """
    distance = np.asarray(route_distance_m, dtype=float)
    elevation = np.asarray(elevation_m, dtype=float)
    starts, ends = np.broadcast_arrays(
        np.asarray(start_distance_m, dtype=float),
        np.asarray(end_distance_m, dtype=float),
    )
    if distance.ndim != 1 or elevation.ndim != 1 or distance.shape != elevation.shape:
        raise ValueError("Route distance and elevation must be aligned 1D arrays.")
    if len(distance) < 2:
        return np.zeros_like(starts, dtype=float)
    if np.any(np.diff(distance) < 0.0):
        raise ValueError("Route distance must be monotonic.")

    interval_distance_m = ends - starts
    if np.any(interval_distance_m < 0.0):
        raise ValueError("Grade intervals cannot run backward.")
    start_elevation_m = np.interp(starts, distance, elevation)
    end_elevation_m = np.interp(ends, distance, elevation)
    sine = np.divide(
        end_elevation_m - start_elevation_m,
        interval_distance_m,
        out=np.zeros_like(interval_distance_m, dtype=float),
        where=interval_distance_m > 1e-12,
    )
    tolerance = 1e-9
    if np.any(np.abs(sine) > 1.0 + tolerance):
        raise ValueError("Elevation change exceeds modeled path distance.")
    return np.degrees(np.arcsin(np.clip(sine, -1.0, 1.0)))


def moving_median(values: np.ndarray, window_size: int) -> np.ndarray:
    """Apply a centered moving median with edge padding."""
    if window_size <= 1 or len(values) == 0:
        return values.copy()
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")

    half = window_size // 2
    padded = np.pad(values, (half, half), mode="edge")
    result = np.zeros(len(values), dtype=float)
    for idx in range(len(values)):
        result[idx] = float(np.median(padded[idx : idx + window_size]))
    return result


def time_to_seconds(value: str) -> int:
    """Convert HH:MM text to seconds after midnight."""
    match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", value.strip())
    if not match:
        raise ValueError(f"Invalid time value: {value!r}. Expected HH:MM.")
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60


def seconds_to_time(seconds: int | float) -> str:
    """Format seconds after midnight as HH:MM."""
    seconds = int(seconds) % 86400
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}"


def driving_window_seconds(start_time: str, end_time: str) -> float:
    """Return driving duration in seconds for same-day start/end times."""
    start_s = time_to_seconds(start_time)
    end_s = time_to_seconds(end_time)
    if end_s <= start_s:
        raise ValueError("Driving end time must be after start time.")
    return float(end_s - start_s)


def _parse_xml(path: str | Path) -> ET.Element:
    text = Path(path).read_text(encoding="utf-8")
    text = _sanitize_gpx(text)
    return ET.fromstring(text)


def _sanitize_gpx(text: str) -> str:
    first_open = text.find("<trkpt")
    first_close = text.find("</trkpt>")
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        text = text[:first_close] + text[first_close + len("</trkpt>") :]
    return text


def _child_text(element: ET.Element, tag: str) -> str:
    child = element.find(f"gpx:{tag}", GPX_NS)
    return "" if child is None or child.text is None else child.text


def _extension_description(element: ET.Element) -> str:
    extensions = element.find("gpx:extensions", GPX_NS)
    if extensions is None:
        return ""
    for node in extensions.iter():
        if node.tag.endswith("description") and node.text:
            return " ".join(node.text.split())
    return ""


def _stop_kind(name: str) -> StopKind:
    lowered = name.lower()
    if lowered.startswith("start line"):
        return "start"
    if lowered.startswith("checkpoint"):
        return "checkpoint"
    if lowered.startswith("stage stop"):
        return "stage_stop"
    if lowered.startswith("finish line"):
        return "finish"
    raise ValueError(f"Unknown stop kind from waypoint name: {name}")


def _slugify(value: str) -> str:
    value = value.split(":", 1)[-1]
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return value


def _track_id(name: str) -> str:
    if match := re.search(r"(?:Segment|Loop)\s+([A-Z0-9]+)", name, flags=re.IGNORECASE):
        return match.group(1).upper()
    return _slugify(name).upper()


def _associate_segments_with_stops(
    segments: Iterable[RouteTrack], stops: list[RouteStop]
) -> list[RouteTrack]:
    stop_by_city = {_city_key(stop.name): stop for stop in stops}
    associated = []
    for segment in segments:
        start_stop_id = None
        end_stop_id = None
        if " to " in segment.description:
            start_name, end_name = segment.description.split(" to ", 1)
            start_stop = stop_by_city.get(_city_key(start_name))
            end_stop = stop_by_city.get(_city_key(end_name))
            start_stop_id = start_stop.id if start_stop else None
            end_stop_id = end_stop.id if end_stop else None
        if start_stop_id is None:
            start_stop_id = _nearest_stop_id(segment.lat[0], segment.lon[0], stops)
        if end_stop_id is None:
            end_stop_id = _nearest_stop_id(segment.lat[-1], segment.lon[-1], stops)
        associated.append(
            RouteTrack(
                id=segment.id,
                name=segment.name,
                description=segment.description,
                lat=segment.lat,
                lon=segment.lon,
                elevation_m=segment.elevation_m,
                distance_m=segment.distance_m,
                bearing_deg=segment.bearing_deg,
                grade_deg=segment.grade_deg,
                start_stop_id=start_stop_id,
                end_stop_id=end_stop_id,
            )
        )
    return associated


def _attach_stop_distances(
    stops: list[RouteStop], segments: list[RouteTrack]
) -> list[RouteStop]:
    cumulative_by_stop = {}
    cumulative = 0.0
    for segment in segments:
        if segment.start_stop_id not in cumulative_by_stop:
            cumulative_by_stop[segment.start_stop_id] = cumulative
        cumulative += segment.total_distance_m
        cumulative_by_stop[segment.end_stop_id] = cumulative

    return [
        RouteStop(
            id=stop.id,
            kind=stop.kind,
            name=stop.name,
            description=stop.description,
            lat=stop.lat,
            lon=stop.lon,
            route_distance_m=cumulative_by_stop.get(stop.id),
        )
        for stop in stops
    ]


def _wrap_loops(
    tracks: Iterable[RouteTrack],
    kind: LoopKind,
    stops: list[RouteStop],
    segments: list[RouteTrack],
) -> list[OptionalLoop]:
    loops = []
    for track in tracks:
        associated_stop_id = _loop_stop_from_id(track.id, segments)
        if associated_stop_id is None:
            associated_stop_id = _nearest_stop_id(track.lat[0], track.lon[0], stops)
        loops.append(
            OptionalLoop(
                id=track.id,
                name=track.name,
                kind=kind,
                track=track,
                associated_stop_id=associated_stop_id,
            )
        )
    return loops


def _loop_stop_from_id(loop_id: str, segments: list[RouteTrack]) -> str | None:
    base_id = re.sub(r"X$", "", loop_id.upper())
    for segment in segments:
        if segment.id.endswith(base_id):
            return segment.end_stop_id
    return None


def _city_key(value: str) -> str:
    value = value.split(":", 1)[-1].split(",", 1)[0].strip().lower()
    return re.sub(r"[^a-z0-9]+", "", value)


def _nearest_stop_id(lat: float, lon: float, stops: list[RouteStop]) -> str:
    nearest = min(stops, key=lambda stop: haversine(lat, lon, stop.lat, stop.lon))
    return nearest.id


def _stop_index(stops: list[RouteStop], stop_id: str) -> int:
    for idx, stop in enumerate(stops):
        if stop.id == stop_id:
            return idx
    raise KeyError(f"Unknown route stop: {stop_id}")


def _segment_label(segment: RouteTrack, stops: list[RouteStop]) -> str:
    start = next(
        (stop.name for stop in stops if stop.id == segment.start_stop_id), "Unknown"
    )
    end = next(
        (stop.name for stop in stops if stop.id == segment.end_stop_id), "Unknown"
    )
    return f"{segment.name}: {start} to {end}"

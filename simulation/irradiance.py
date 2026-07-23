"""Prepared irradiance fields used by race simulations.

The optimizer-facing objects in this module are deliberately network-free.
They convert race-local clock values to UTC and look up immutable, prefetched
period-average GHI data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from types import MappingProxyType
from typing import Iterable, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np


class IrradianceError(RuntimeError):
    """Base error for unavailable or invalid irradiance data."""


class IrradianceCoverageError(IrradianceError):
    """Raised when a simulation asks for time outside a prepared snapshot."""


@dataclass(frozen=True)
class RaceClock:
    """Map a one-based race day and local seconds-after-midnight to UTC."""

    start_date: date
    timezone_name: str

    @classmethod
    def from_strings(cls, start_date: str, timezone_name: str) -> "RaceClock":
        try:
            parsed_date = date.fromisoformat(start_date)
        except (TypeError, ValueError) as exc:
            raise ValueError("Race start date must use YYYY-MM-DD format.") from exc
        try:
            ZoneInfo(timezone_name)
        except (TypeError, ZoneInfoNotFoundError) as exc:
            raise ValueError(
                f"Race timezone {timezone_name!r} is not available on this system."
            ) from exc
        return cls(parsed_date, timezone_name)

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    def local_datetime(self, day: int, clock_s: float) -> datetime:
        """Return an aware race-local datetime for one simulation instant."""
        if int(day) != day or day < 1:
            raise ValueError("Race day numbers must be positive integers.")
        if not np.isfinite(clock_s):
            raise ValueError("Race clock seconds must be finite.")
        local_naive = datetime.combine(
            self.start_date + timedelta(days=int(day) - 1), time.min
        ) + timedelta(seconds=float(clock_s))
        return local_naive.replace(tzinfo=self.timezone)

    def utc_seconds(
        self,
        day: np.ndarray | int,
        clock_s: np.ndarray | float,
    ) -> np.ndarray:
        """Vectorize race day/clock conversion into Unix UTC seconds.

        Ordinary days use one UTC offset and stay fully vectorized. On a
        daylight-saving transition date, values are converted as local wall
        times individually so post-transition driving remains correct.
        """
        day_values, clocks = np.broadcast_arrays(
            np.asarray(day, dtype=float), np.asarray(clock_s, dtype=float)
        )
        if not np.all(np.isfinite(day_values)) or np.any(
            day_values != np.floor(day_values)
        ):
            raise ValueError("Race day numbers must be positive integers.")
        days = day_values.astype(int)
        if np.any(days < 1):
            raise ValueError("Race day numbers must be positive integers.")
        if not np.all(np.isfinite(clocks)):
            raise ValueError("Race clock seconds must be finite.")

        result = np.empty(days.shape, dtype=float)
        for day_value in np.unique(days):
            local_date = self.start_date + timedelta(days=int(day_value) - 1)
            local_midnight = datetime.combine(
                local_date, time.min, tzinfo=self.timezone
            )
            mask = days == day_value
            next_midnight = datetime.combine(
                local_date + timedelta(days=1), time.min, tzinfo=self.timezone
            )
            if local_midnight.utcoffset() == next_midnight.utcoffset():
                result[mask] = local_midnight.timestamp() + clocks[mask]
            else:
                # DST transition days need wall-clock conversion per value;
                # ordinary race days retain the fully vectorized fast path.
                result[mask] = np.asarray(
                    [
                        (
                            datetime.combine(local_date, time.min)
                            + timedelta(seconds=float(clock_value))
                        )
                        .replace(tzinfo=self.timezone)
                        .timestamp()
                        for clock_value in clocks[mask]
                    ],
                    dtype=float,
                )
        return result


@dataclass(frozen=True)
class GhiPeriod:
    """One period-average GHI observation on a UTC half-open interval."""

    start_utc_s: float
    end_utc_s: float
    ghi_W_m2: float


@dataclass(frozen=True)
class PeriodGhiSeries:
    """Validated period-average GHI values for one geographic site."""

    starts_utc_s: np.ndarray
    ends_utc_s: np.ndarray
    ghi_W_m2: np.ndarray

    @classmethod
    def from_periods(cls, periods: Iterable[GhiPeriod]) -> "PeriodGhiSeries":
        # Later inputs replace an exact interval. The Solcast builder supplies
        # forecast records first and live estimated actuals second, so measured
        # history wins wherever the two products overlap.
        unique: dict[tuple[float, float], float] = {}
        for period in periods:
            start = float(period.start_utc_s)
            end = float(period.end_utc_s)
            ghi = float(period.ghi_W_m2)
            if not np.isfinite(start) or not np.isfinite(end) or end <= start:
                raise IrradianceError("Solcast returned an invalid time interval.")
            if not np.isfinite(ghi) or ghi < -1e-6:
                raise IrradianceError("Solcast returned invalid GHI data.")
            unique[(start, end)] = max(0.0, ghi)

        if not unique:
            raise IrradianceError("Solcast returned no irradiance periods.")
        ordered = sorted(
            ((start, end, ghi) for (start, end), ghi in unique.items()),
            key=lambda item: (item[0], item[1]),
        )
        starts = np.asarray([item[0] for item in ordered], dtype=float)
        ends = np.asarray([item[1] for item in ordered], dtype=float)
        values = np.asarray([item[2] for item in ordered], dtype=float)
        if np.any(np.diff(starts) < 0.0):
            raise IrradianceError("Solcast periods are not monotonic.")
        starts.setflags(write=False)
        ends.setflags(write=False)
        values.setflags(write=False)
        return cls(starts, ends, values)

    @property
    def coverage_start_utc_s(self) -> float:
        return float(self.starts_utc_s[0])

    @property
    def coverage_end_utc_s(self) -> float:
        return float(np.max(self.ends_utc_s))

    def ensure_covers(self, start_utc_s: float, end_utc_s: float) -> None:
        """Require a continuous union of periods over the requested range."""
        if end_utc_s < start_utc_s:
            raise ValueError("Irradiance coverage end cannot precede its start.")
        tolerance_s = 1.0
        covered_until = float(start_utc_s)
        for period_start, period_end in zip(self.starts_utc_s, self.ends_utc_s):
            if period_end < covered_until - tolerance_s:
                continue
            if period_start > covered_until + tolerance_s:
                break
            covered_until = max(covered_until, float(period_end))
            if covered_until >= end_utc_s - tolerance_s:
                return
        start_text = datetime.fromtimestamp(start_utc_s, tz=ZoneInfo("UTC")).isoformat()
        end_text = datetime.fromtimestamp(end_utc_s, tz=ZoneInfo("UTC")).isoformat()
        raise IrradianceCoverageError(
            f"Solcast data does not continuously cover {start_text} through {end_text}."
        )

    def values_at(self, utc_s: np.ndarray | float) -> np.ndarray:
        """Return the period mean applying at each UTC instant."""
        query = np.asarray(utc_s, dtype=float)
        flat = query.reshape(-1)
        indices = np.searchsorted(self.starts_utc_s, flat, side="right") - 1
        safe_indices = np.clip(indices, 0, len(self.starts_utc_s) - 1)
        valid = indices >= 0
        valid &= flat <= self.ends_utc_s[safe_indices] + 1e-6
        if not np.all(valid):
            missing = float(flat[np.flatnonzero(~valid)[0]])
            missing_text = datetime.fromtimestamp(
                missing, tz=ZoneInfo("UTC")
            ).isoformat()
            raise IrradianceCoverageError(
                f"No Solcast period covers simulation time {missing_text}."
            )
        return self.ghi_W_m2[safe_indices].reshape(query.shape)


class RouteIrradiance:
    """Immutable route-distance and time irradiance interpolation field."""

    def __init__(
        self,
        clock: RaceClock,
        route_distances_m: np.ndarray,
        site_series: list[PeriodGhiSeries],
        metadata: Mapping[str, object] | None = None,
        *,
        site_latitude: np.ndarray | None = None,
        site_longitude: np.ndarray | None = None,
    ) -> None:
        distances = np.asarray(route_distances_m, dtype=float)
        if distances.ndim != 1 or len(distances) == 0:
            raise ValueError("Route irradiance requires at least one distance knot.")
        if not np.all(np.isfinite(distances)) or np.any(np.diff(distances) <= 0.0):
            if not (len(distances) == 1 and np.isfinite(distances[0])):
                raise ValueError(
                    "Irradiance route distances must be strictly increasing."
                )
        if len(site_series) != len(distances):
            raise ValueError("Every irradiance route knot requires one time series.")
        distances = distances.copy()
        distances.setflags(write=False)
        self.clock = clock
        self.route_distances_m = distances
        self.site_series = tuple(site_series)
        self.metadata = MappingProxyType(dict(metadata or {}))
        if (site_latitude is None) != (site_longitude is None):
            raise ValueError("Site latitude and longitude must be supplied together.")
        if site_latitude is None:
            self.site_latitude = None
            self.site_longitude = None
        else:
            latitude = np.asarray(site_latitude, dtype=float)
            longitude = np.asarray(site_longitude, dtype=float)
            if (
                latitude.shape != distances.shape
                or longitude.shape != distances.shape
                or not np.all(np.isfinite(latitude))
                or not np.all(np.isfinite(longitude))
                or np.any((latitude < -90.0) | (latitude > 90.0))
                or np.any((longitude < -180.0) | (longitude > 180.0))
            ):
                raise ValueError("Irradiance site coordinates are invalid.")
            latitude = latitude.copy()
            longitude = longitude.copy()
            latitude.setflags(write=False)
            longitude.setflags(write=False)
            self.site_latitude = latitude
            self.site_longitude = longitude

    def ensure_covers(self, start_utc_s: float, end_utc_s: float) -> None:
        for series in self.site_series:
            series.ensure_covers(start_utc_s, end_utc_s)

    def ghi(
        self,
        distance_m: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray:
        """Return GHI using period lookup in time and linear route interpolation."""
        distances, clocks, days = np.broadcast_arrays(
            np.asarray(distance_m, dtype=float),
            np.asarray(clock_s, dtype=float),
            np.asarray(day, dtype=int),
        )
        if not np.all(np.isfinite(distances)):
            raise ValueError("Irradiance route distance must be finite.")
        utc_s = self.clock.utc_seconds(days, clocks)
        flat_utc = utc_s.reshape(-1)
        site_values = np.vstack(
            [series.values_at(flat_utc) for series in self.site_series]
        )

        flat_distance = np.clip(
            distances.reshape(-1),
            self.route_distances_m[0],
            self.route_distances_m[-1],
        )
        if len(self.route_distances_m) == 1:
            result = site_values[0]
        else:
            right = np.searchsorted(self.route_distances_m, flat_distance, side="right")
            right = np.clip(right, 1, len(self.route_distances_m) - 1)
            left = right - 1
            left_distance = self.route_distances_m[left]
            right_distance = self.route_distances_m[right]
            weight = np.divide(
                flat_distance - left_distance,
                right_distance - left_distance,
                out=np.zeros_like(flat_distance),
                where=right_distance > left_distance,
            )
            columns = np.arange(len(flat_distance))
            result = (
                site_values[left, columns] * (1.0 - weight)
                + site_values[right, columns] * weight
            )
        return np.asarray(result, dtype=float).reshape(distances.shape)

    def ghi_at_coordinates(
        self,
        latitude: np.ndarray | float,
        longitude: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray:
        """Return GHI using inverse-distance interpolation across nearby sites."""
        if self.site_latitude is None or self.site_longitude is None:
            raise IrradianceError(
                "This irradiance snapshot has no geographic site coordinates."
            )
        latitude, longitude, clocks, days = np.broadcast_arrays(
            np.asarray(latitude, dtype=float),
            np.asarray(longitude, dtype=float),
            np.asarray(clock_s, dtype=float),
            np.asarray(day, dtype=float),
        )
        if (
            not np.all(np.isfinite(latitude))
            or not np.all(np.isfinite(longitude))
            or np.any((latitude < -90.0) | (latitude > 90.0))
            or np.any((longitude < -180.0) | (longitude > 180.0))
        ):
            raise ValueError("Irradiance query coordinates are invalid.")

        utc_s = self.clock.utc_seconds(days, clocks).reshape(-1)
        site_values = np.vstack(
            [series.values_at(utc_s) for series in self.site_series]
        )
        if len(self.site_series) == 1:
            return site_values[0].reshape(latitude.shape)

        query_lat = np.radians(latitude.reshape(-1))[None, :]
        query_lon = np.radians(longitude.reshape(-1))[None, :]
        site_lat = np.radians(self.site_latitude)[:, None]
        site_lon = np.radians(self.site_longitude)[:, None]
        delta_lat = query_lat - site_lat
        delta_lon = query_lon - site_lon
        haversine_a = np.sin(delta_lat / 2.0) ** 2 + (
            np.cos(site_lat) * np.cos(query_lat) * np.sin(delta_lon / 2.0) ** 2
        )
        separation_m = (
            2.0 * 6_371_000.0 * np.arcsin(np.sqrt(np.clip(haversine_a, 0.0, 1.0)))
        )
        neighbor_count = min(3, len(self.site_series))
        neighbor_index = np.argsort(separation_m, axis=0)[:neighbor_count]
        columns = np.arange(separation_m.shape[1])[None, :]
        neighbor_distance = separation_m[neighbor_index, columns]
        neighbor_values = site_values[neighbor_index, columns]
        exact = neighbor_distance[0] <= 1e-6
        weights = np.divide(
            1.0,
            np.maximum(neighbor_distance, 1.0) ** 2,
        )
        result = np.sum(weights * neighbor_values, axis=0) / np.sum(weights, axis=0)
        result[exact] = neighbor_values[0, exact]
        return result.reshape(latitude.shape)


class ConstantIrradiance:
    """A spatially and temporally constant GHI field for controlled checks."""

    def __init__(self, ghi_W_m2: float) -> None:
        value = float(ghi_W_m2)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("Constant irradiance must be a finite non-negative value.")
        self.ghi_W_m2 = value
        self.metadata = MappingProxyType(
            {
                "source": "constant",
                "ghi_W_m2": value,
                "site_count": 0,
            }
        )

    def ghi(
        self,
        distance_m: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray:
        distance, clock, day_array = np.broadcast_arrays(
            np.asarray(distance_m, dtype=float),
            np.asarray(clock_s, dtype=float),
            np.asarray(day, dtype=int),
        )
        del clock, day_array
        return np.full_like(distance, self.ghi_W_m2, dtype=float)

    def ghi_at_coordinates(
        self,
        latitude: np.ndarray | float,
        longitude: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray:
        latitude, longitude, clock, day_array = np.broadcast_arrays(
            np.asarray(latitude, dtype=float),
            np.asarray(longitude, dtype=float),
            np.asarray(clock_s, dtype=float),
            np.asarray(day, dtype=float),
        )
        del longitude, clock, day_array
        return np.full_like(latitude, self.ghi_W_m2, dtype=float)


class DisabledIrradiance:
    """Explicit no-solar input used only when live irradiance is disabled."""

    metadata = MappingProxyType({"source": "disabled", "site_count": 0})

    def ghi(
        self,
        distance_m: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray:
        distance, clock, day_array = np.broadcast_arrays(
            np.asarray(distance_m, dtype=float),
            np.asarray(clock_s, dtype=float),
            np.asarray(day, dtype=int),
        )
        del clock, day_array
        return np.zeros_like(distance, dtype=float)

    def ghi_at_coordinates(
        self,
        latitude: np.ndarray | float,
        longitude: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray:
        latitude, longitude, clock, day_array = np.broadcast_arrays(
            np.asarray(latitude, dtype=float),
            np.asarray(longitude, dtype=float),
            np.asarray(clock_s, dtype=float),
            np.asarray(day, dtype=float),
        )
        del longitude, clock, day_array
        return np.zeros_like(latitude, dtype=float)

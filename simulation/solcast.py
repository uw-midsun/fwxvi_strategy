"""Live Solcast forecast retrieval and route snapshot preparation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import email.utils
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Callable, Mapping

import numpy as np
import requests
from platformdirs import user_cache_path

if __package__:
    from .irradiance import GhiPeriod, PeriodGhiSeries, RaceClock, RouteIrradiance
    from .route import RouteSlice, time_to_seconds
else:  # pragma: no cover - supports running from simulation/
    from irradiance import GhiPeriod, PeriodGhiSeries, RaceClock, RouteIrradiance
    from route import RouteSlice, time_to_seconds


SOLCAST_ORIGIN = "https://api.solcast.com.au"
FORECAST_PATH = "/data/forecast/radiation_and_weather"
LIVE_PATH = "/data/live/radiation_and_weather"
SUPPORTED_PERIODS = frozenset({"PT5M", "PT10M", "PT15M", "PT20M", "PT30M", "PT60M"})
_PERIOD_PATTERN = re.compile(r"PT(5|10|15|20|30|60)M")
_CONTROL_PATTERN = re.compile(r"[\x00-\x1f\x7f]")
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_CACHE_SCHEMA_VERSION = 1


class SolcastError(RuntimeError):
    """Sanitized Solcast transport, entitlement, or response failure."""


@dataclass(frozen=True)
class SolcastFetchStats:
    requests: int = 0
    cache_hits: int = 0
    retries: int = 0


class SolcastClient:
    """Small authenticated client with a response-only per-user cache."""

    def __init__(
        self,
        api_key: str,
        *,
        cache_dir: str | Path | None = None,
        cache_ttl_s: float = 900.0,
        timeout_s: float = 20.0,
        max_attempts: int = 3,
        request_budget: int | None = None,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._api_key = _validate_api_key(api_key)
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        if not math.isfinite(cache_ttl_s) or cache_ttl_s < 0.0:
            raise ValueError("Solcast cache lifetime must be non-negative.")
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("Solcast timeout must be positive.")
        if max_attempts < 1 or max_attempts > 5:
            raise ValueError("Solcast attempts must be between 1 and 5.")
        if request_budget is not None and request_budget < 1:
            raise ValueError("Solcast request budget must be at least one.")
        self.cache_ttl_s = float(cache_ttl_s)
        self.timeout_s = float(timeout_s)
        self.max_attempts = int(max_attempts)
        self.request_budget = None if request_budget is None else int(request_budget)
        self._session = session or requests.Session()
        # Avoid netrc credential injection. System CA verification remains on;
        # explicit team proxies can still be configured in code if ever needed.
        self._session.trust_env = False
        self._sleep = sleep_fn
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self._requests = 0
        self._cache_hits = 0
        self._retries = 0

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(cache_dir={str(self.cache_dir)!r}, "
            "api_key=<redacted>)"
        )

    @property
    def stats(self) -> SolcastFetchStats:
        return SolcastFetchStats(self._requests, self._cache_hits, self._retries)

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "SolcastClient":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    def forecast(
        self, latitude: float, longitude: float, hours: int, period: str
    ) -> tuple[list[GhiPeriod], datetime]:
        payload, fetched_at = self._get(
            FORECAST_PATH,
            latitude,
            longitude,
            hours,
            period,
            expected_field="forecasts",
            max_hours=336,
        )
        return _parse_payload(payload, "forecasts", expected_period=period), fetched_at

    def live(
        self, latitude: float, longitude: float, hours: int, period: str
    ) -> tuple[list[GhiPeriod], datetime]:
        payload, fetched_at = self._get(
            LIVE_PATH,
            latitude,
            longitude,
            hours,
            period,
            expected_field="estimated_actuals",
            max_hours=168,
        )
        return _parse_payload(
            payload, "estimated_actuals", expected_period=period
        ), fetched_at

    def _get(
        self,
        path: str,
        latitude: float,
        longitude: float,
        hours: int,
        period: str,
        *,
        expected_field: str,
        max_hours: int,
    ) -> tuple[Mapping[str, object], datetime]:
        latitude, longitude = _validate_coordinate(latitude, longitude)
        if (
            isinstance(hours, bool)
            or int(hours) != hours
            or not 1 <= hours <= max_hours
        ):
            raise ValueError(f"Solcast hours must be an integer from 1 to {max_hours}.")
        if period not in SUPPORTED_PERIODS:
            raise ValueError("Unsupported Solcast forecast period.")
        params: dict[str, object] = {
            "latitude": round(latitude, 6),
            "longitude": round(longitude, 6),
            "hours": int(hours),
            "period": period,
            "output_parameters": "ghi",
            "format": "json",
        }
        cache_key = _cache_key(path, params)
        cached = self._read_cache(cache_key, expected_field, period)
        if cached is not None:
            self._cache_hits += 1
            return cached

        url = SOLCAST_ORIGIN + path
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "fwxvi-strategy/0.1",
        }
        for attempt in range(1, self.max_attempts + 1):
            if (
                self.request_budget is not None
                and self._requests >= self.request_budget
            ):
                raise SolcastError(
                    "The configured Solcast request budget was exhausted."
                )
            self._requests += 1
            try:
                response = self._session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=(min(5.0, self.timeout_s), self.timeout_s),
                    allow_redirects=False,
                    verify=True,
                )
            except (requests.Timeout, requests.ConnectionError):
                if attempt >= self.max_attempts:
                    raise SolcastError(
                        "Solcast is temporarily unreachable after bounded retries."
                    ) from None
                self._retry_wait(attempt, None)
                continue
            except requests.RequestException as exc:
                del exc
                raise SolcastError(
                    "Solcast request failed before a response arrived."
                ) from None

            try:
                if 300 <= response.status_code < 400:
                    raise SolcastError("Solcast returned an unexpected redirect.")
                if response.status_code in {429, 500, 502, 503, 504}:
                    if attempt < self.max_attempts:
                        self._retry_wait(attempt, response.headers.get("Retry-After"))
                        continue
                    raise _status_error(response.status_code)
                if response.status_code != 200:
                    raise _status_error(response.status_code)
                content_length = response.headers.get("Content-Length")
                if content_length:
                    try:
                        if int(content_length) > _MAX_RESPONSE_BYTES:
                            raise SolcastError(
                                "Solcast response exceeded the safe size limit."
                            )
                    except ValueError:
                        pass
                if len(response.content) > _MAX_RESPONSE_BYTES:
                    raise SolcastError("Solcast response exceeded the safe size limit.")
                content_type = response.headers.get("Content-Type", "")
                if content_type and "json" not in content_type.lower():
                    raise SolcastError("Solcast returned an unexpected content type.")
                try:
                    payload = response.json()
                except (ValueError, json.JSONDecodeError):
                    raise SolcastError("Solcast returned malformed JSON.") from None
                if not isinstance(payload, dict):
                    raise SolcastError("Solcast returned an unexpected JSON structure.")
                # Only validated, response-derived weather is persisted. Parsing
                # here prevents malformed successful responses entering cache.
                _parse_payload(payload, expected_field, expected_period=period)
                fetched_at = self._now().astimezone(timezone.utc)
                self._write_cache(cache_key, path, params, payload, fetched_at)
                return payload, fetched_at
            finally:
                response.close()

        raise SolcastError("Solcast request failed.")  # pragma: no cover

    def _retry_wait(self, attempt: int, retry_after: str | None) -> None:
        self._retries += 1
        wait_s = _retry_after_seconds(retry_after, self._now())
        if wait_s is None:
            wait_s = min(5.0, 0.5 * (2 ** (attempt - 1)) + random.random() * 0.25)
        self._sleep(min(10.0, max(0.0, wait_s)))

    def _read_cache(
        self, cache_key: str, expected_field: str, expected_period: str
    ) -> tuple[Mapping[str, object], datetime] | None:
        path = self.cache_dir / f"{cache_key}.json"
        try:
            if path.is_symlink() or not path.is_file():
                return None
            if path.stat().st_size > _MAX_RESPONSE_BYTES + 1024 * 1024:
                return None
            document = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                return None
            if document.get("schema_version") != _CACHE_SCHEMA_VERSION:
                return None
            fetched_at = _parse_timestamp(document["fetched_at"])
            age_s = (self._now().astimezone(timezone.utc) - fetched_at).total_seconds()
            if age_s < -60.0 or age_s > self.cache_ttl_s:
                return None
            payload = document.get("payload")
            if not isinstance(payload, dict):
                return None
            _parse_payload(payload, expected_field, expected_period=expected_period)
            return payload, fetched_at
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
            SolcastError,
        ):
            return None

    def _write_cache(
        self,
        cache_key: str,
        endpoint: str,
        params: Mapping[str, object],
        payload: Mapping[str, object],
        fetched_at: datetime,
    ) -> None:
        temp_name = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.cache_dir.is_symlink():
                return
            try:
                os.chmod(self.cache_dir, 0o700)
            except OSError:
                pass
            document = {
                "schema_version": _CACHE_SCHEMA_VERSION,
                "fetched_at": fetched_at.astimezone(timezone.utc).isoformat(),
                "request": {"endpoint": endpoint, **dict(params)},
                "payload": payload,
            }
            serialized = json.dumps(document, separators=(",", ":"), allow_nan=False)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=f".{cache_key}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_name = handle.name
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temp_name, 0o600)
            except OSError:
                pass
            os.replace(temp_name, self.cache_dir / f"{cache_key}.json")
        except (OSError, TypeError, ValueError):
            # Forecast use must not fail merely because an OS cache is unavailable.
            if temp_name:
                try:
                    Path(temp_name).unlink(missing_ok=True)
                except OSError:
                    pass


def default_cache_dir() -> Path:
    """Return a per-user, non-repository Solcast response cache."""
    return Path(user_cache_path("FWXVI Strategy", appauthor="Midnight Sun")) / "solcast"


def prepare_route_irradiance(
    route_slice: RouteSlice,
    config,
    *,
    days: int,
    log_fn: Callable[[str], None] | None = None,
    client: SolcastClient | None = None,
    now_utc: datetime | None = None,
) -> RouteIrradiance:
    """Fetch and freeze all Solcast GHI needed for one simulation run."""
    log = log_fn or (lambda _message: None)
    if not config.solcast_api_key:
        raise SolcastError(
            "Live Solcast is enabled but no API key is configured. "
            "Save one in Settings before running."
        )
    if days < 1:
        raise ValueError("Forecast days must be at least one.")
    clock = RaceClock.from_strings(config.race_start_date, config.race_timezone)
    start_local = clock.local_datetime(1, time_to_seconds(config.driving_start_time))
    end_local = clock.local_datetime(days, time_to_seconds(config.driving_end_time))
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    period = f"PT{int(config.solcast_period_minutes)}M"
    if period not in SUPPORTED_PERIODS:
        raise ValueError("Unsupported Solcast forecast period setting.")

    live_hours = 0
    forecast_hours = 0
    buffer_hours = max(1, math.ceil(config.solcast_period_minutes / 60.0))
    if start_utc < now:
        live_delta_hours = (now - start_utc).total_seconds() / 3600.0
        if live_delta_hours > 168:
            raise SolcastError(
                "The race start is outside Solcast's seven-day live-data window."
            )
        live_hours = min(168, max(1, math.ceil(live_delta_hours) + buffer_hours))
    if end_utc > now:
        forecast_delta_hours = (end_utc - now).total_seconds() / 3600.0
        if forecast_delta_hours > 336:
            raise SolcastError(
                "The race end is outside Solcast's 14-day forecast window."
            )
        forecast_hours = min(
            336, max(1, math.ceil(forecast_delta_hours) + buffer_hours)
        )
    if not live_hours and not forecast_hours:
        raise SolcastError("The requested race window is unavailable from Solcast.")

    knot_distance, knot_lat, knot_lon = _route_knots(
        route_slice,
        spacing_m=float(config.solcast_route_spacing_m),
        max_locations=int(config.solcast_max_locations),
    )
    endpoint_count = int(bool(live_hours)) + int(bool(forecast_hours))
    planned_requests = len(knot_distance) * endpoint_count
    if planned_requests > int(config.solcast_max_requests):
        raise SolcastError(
            f"Solcast preflight needs {planned_requests} requests, exceeding the "
            f"configured per-run limit of {config.solcast_max_requests}. Increase "
            "the route spacing, request limit, or choose fewer route locations."
        )
    effective_spacing_km = (
        float(np.max(np.diff(knot_distance))) / 1000.0
        if len(knot_distance) > 1
        else 0.0
    )
    log(
        f"Preparing live Solcast snapshot: {len(knot_distance)} route sites "
        f"(maximum {effective_spacing_km:.1f} km apart), "
        f"up to {planned_requests} API requests before cache hits."
    )

    owns_client = client is None
    active_client = client or SolcastClient(
        config.solcast_api_key,
        cache_ttl_s=float(config.solcast_cache_ttl_s),
        timeout_s=float(config.solcast_timeout_s),
        request_budget=int(config.solcast_max_requests),
    )
    site_series: list[PeriodGhiSeries] = []
    fetched_times: list[datetime] = []
    try:
        for index, (lat, lon) in enumerate(zip(knot_lat, knot_lon), 1):
            periods: list[GhiPeriod] = []
            if forecast_hours:
                forecast, fetched_at = active_client.forecast(
                    float(lat), float(lon), forecast_hours, period
                )
                periods.extend(forecast)
                fetched_times.append(fetched_at)
            if live_hours:
                actuals, fetched_at = active_client.live(
                    float(lat), float(lon), live_hours, period
                )
                periods.extend(actuals)
                fetched_times.append(fetched_at)
            series = PeriodGhiSeries.from_periods(periods)
            series.ensure_covers(start_utc.timestamp(), end_utc.timestamp())
            site_series.append(series)
            log(f"Solcast site {index}/{len(knot_distance)} prepared.")
    finally:
        if owns_client:
            active_client.close()

    stats = active_client.stats
    snapshot_seed = {
        "distances_m": [round(float(value), 3) for value in knot_distance],
        "start_utc": start_utc.isoformat(),
        "end_utc": end_utc.isoformat(),
        "period": period,
        "fetched_at": [value.isoformat() for value in fetched_times],
    }
    snapshot_id = hashlib.sha256(
        json.dumps(snapshot_seed, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    if live_hours and forecast_hours:
        source = "solcast-live+forecast"
    elif live_hours:
        source = "solcast-live"
    else:
        source = "solcast-forecast"
    metadata = {
        "source": source,
        "snapshot_id": snapshot_id,
        "coverage_start_utc": start_utc.isoformat(),
        "coverage_end_utc": end_utc.isoformat(),
        "period": period,
        "site_count": len(knot_distance),
        "max_site_spacing_m": (
            float(np.max(np.diff(knot_distance))) if len(knot_distance) > 1 else 0.0
        ),
        "planned_requests": planned_requests,
        "network_requests": stats.requests,
        "cache_hits": stats.cache_hits,
        "retries": stats.retries,
        "fetched_at_utc": max(fetched_times).isoformat() if fetched_times else None,
    }
    log(
        f"Solcast snapshot {snapshot_id} ready "
        f"({stats.requests} network requests, {stats.cache_hits} cache hits)."
    )
    return RouteIrradiance(
        clock,
        knot_distance,
        site_series,
        metadata,
        site_latitude=knot_lat,
        site_longitude=knot_lon,
    )


def _route_knots(
    route_slice: RouteSlice, spacing_m: float, max_locations: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not math.isfinite(spacing_m) or spacing_m <= 0.0:
        raise ValueError("Solcast route spacing must be positive.")
    if max_locations < 1:
        raise ValueError("Solcast location limit must be at least one.")
    source_distance = np.asarray(route_slice.distance_m, dtype=float)
    source_lat = np.asarray(route_slice.lat, dtype=float)
    source_lon = np.asarray(route_slice.lon, dtype=float)
    if (
        source_distance.ndim != 1
        or len(source_distance) == 0
        or source_lat.shape != source_distance.shape
        or source_lon.shape != source_distance.shape
        or not np.all(np.isfinite(source_distance))
        or not np.all(np.isfinite(source_lat))
        or not np.all(np.isfinite(source_lon))
        or np.any(np.diff(source_distance) < 0.0)
        or np.any((source_lat < -90.0) | (source_lat > 90.0))
        or np.any((source_lon < -180.0) | (source_lon > 180.0))
    ):
        raise ValueError("Route coordinates are invalid for Solcast sampling.")
    total = float(route_slice.total_distance_m)
    if total <= 0.0:
        distances = np.asarray([0.0])
    else:
        requested_count = max(2, int(math.ceil(total / spacing_m)) + 1)
        count = min(max_locations, requested_count)
        distances = np.linspace(0.0, total, count, dtype=float)
    lat = np.interp(distances, source_distance, source_lat)
    lon = np.interp(distances, source_distance, source_lon)
    # Deduplicate coordinates after the same six-decimal rounding used by requests.
    keep: list[int] = []
    seen: set[tuple[float, float]] = set()
    for index, coordinate in enumerate(zip(np.round(lat, 6), np.round(lon, 6))):
        key = (float(coordinate[0]), float(coordinate[1]))
        if key not in seen:
            keep.append(index)
            seen.add(key)
    return distances[keep], lat[keep], lon[keep]


def _parse_payload(
    payload: Mapping[str, object],
    field: str,
    *,
    expected_period: str | None = None,
) -> list[GhiPeriod]:
    records = payload.get(field)
    if not isinstance(records, list) or len(records) > 100_000:
        raise SolcastError(
            "Solcast response is missing the expected irradiance records."
        )
    periods: list[GhiPeriod] = []
    for record in records:
        if not isinstance(record, dict):
            raise SolcastError("Solcast returned a malformed irradiance record.")
        try:
            ghi = float(record["ghi"])
            end = _parse_timestamp(record["period_end"])
            record_period = record["period"]
            if expected_period is not None and record_period != expected_period:
                raise ValueError("unexpected period")
            duration_s = _period_seconds(record_period)
        except (KeyError, TypeError, ValueError):
            raise SolcastError(
                "Solcast returned a malformed irradiance record."
            ) from None
        if not math.isfinite(ghi) or ghi < -1e-6 or ghi > 2_000.0:
            raise SolcastError("Solcast returned out-of-range GHI data.")
        periods.append(
            GhiPeriod(end.timestamp() - duration_s, end.timestamp(), max(0.0, ghi))
        )
    if not periods:
        raise SolcastError("Solcast returned no irradiance records.")
    return periods


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or len(value) > 64:
        raise ValueError("invalid timestamp")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp is missing UTC offset")
    return parsed.astimezone(timezone.utc)


def _period_seconds(value: object) -> float:
    if not isinstance(value, str):
        raise ValueError("invalid period")
    match = _PERIOD_PATTERN.fullmatch(value)
    if not match:
        raise ValueError("unsupported period")
    return float(int(match.group(1)) * 60)


def _validate_api_key(api_key: str) -> str:
    if not isinstance(api_key, str):
        raise ValueError("Solcast API key must be text.")
    if _CONTROL_PATTERN.search(api_key):
        raise ValueError("Solcast API key is empty or contains invalid characters.")
    value = api_key.strip()
    if not value or len(value) > 512:
        raise ValueError("Solcast API key is empty or contains invalid characters.")
    return value


def _validate_coordinate(latitude: float, longitude: float) -> tuple[float, float]:
    latitude = float(latitude)
    longitude = float(longitude)
    if not math.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
        raise ValueError("Solcast latitude must be between -90 and 90 degrees.")
    if not math.isfinite(longitude) or not -180.0 <= longitude <= 180.0:
        raise ValueError("Solcast longitude must be between -180 and 180 degrees.")
    return latitude, longitude


def _cache_key(endpoint: str, params: Mapping[str, object]) -> str:
    canonical = json.dumps(
        {
            "schema_version": _CACHE_SCHEMA_VERSION,
            "endpoint": endpoint,
            "params": dict(params),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _retry_after_seconds(value: str | None, now: datetime) -> float | None:
    if not value:
        return None
    try:
        return min(10.0, max(0.0, float(value)))
    except ValueError:
        try:
            retry_at = email.utils.parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return min(10.0, max(0.0, (retry_at - now).total_seconds()))
        except (TypeError, ValueError, OverflowError):
            return None


def _status_error(status_code: int) -> SolcastError:
    messages = {
        400: "Solcast rejected the forecast request settings (HTTP 400).",
        401: "Solcast rejected the configured API key (HTTP 401).",
        402: "The Solcast account has no transactions or entitlement remaining (HTTP 402).",
        403: "The Solcast account cannot access this forecast option (HTTP 403).",
        404: "The Solcast forecast endpoint was unavailable (HTTP 404).",
        429: "Solcast rate-limited the request after bounded retries (HTTP 429).",
        500: "Solcast encountered a temporary server error (HTTP 500).",
        502: "Solcast encountered a temporary gateway error (HTTP 502).",
        503: "Solcast is temporarily unavailable (HTTP 503).",
        504: "Solcast timed out upstream (HTTP 504).",
    }
    return SolcastError(
        messages.get(status_code, f"Solcast request failed (HTTP {status_code}).")
    )

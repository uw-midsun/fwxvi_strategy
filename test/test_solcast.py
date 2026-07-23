"""Offline transport, cache, parsing, and prefetch tests for Solcast."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import stat

import numpy as np
import pytest
import requests

from simulation.config import SimConfig
from simulation.irradiance import GhiPeriod
from simulation.route import RouteSlice
from simulation.solcast import (
    FORECAST_PATH,
    LIVE_PATH,
    SolcastClient,
    SolcastError,
    SolcastFetchStats,
    prepare_route_irradiance,
)


SENTINEL_KEY = "sentinel-solcast-key-for-tests-only"
FETCHED_AT = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)


def _forecast_payload(
    *,
    field: str = "forecasts",
    ghi: float = 321.5,
    period_end: str = "2026-07-20T12:30:00Z",
    period: str = "PT30M",
):
    return {
        field: [
            {"ghi": ghi, "period_end": period_end, "period": period},
        ]
    }


class FakeResponse:
    def __init__(self, status_code=200, payload=None, *, headers=None, json_error=None):
        self.status_code = status_code
        self._payload = _forecast_payload() if payload is None else payload
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self._json_error = json_error
        self.closed = False
        self.content = json.dumps(self._payload).encode("utf-8")

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.closed = False
        self.trust_env = True

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if not self.outcomes:
            raise AssertionError("unexpected network request")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self):
        self.closed = True


def _client(tmp_path: Path, session: FakeSession, **kwargs) -> SolcastClient:
    return SolcastClient(
        SENTINEL_KEY,
        cache_dir=tmp_path,
        session=session,
        now_fn=lambda: FETCHED_AT,
        sleep_fn=lambda _seconds: None,
        **kwargs,
    )


def test_client_uses_bearer_header_and_never_places_key_in_url_params_or_cache(
    tmp_path,
):
    response = FakeResponse()
    session = FakeSession(response)
    client = _client(tmp_path, session, max_attempts=1)

    periods, fetched_at = client.forecast(44.98, -93.26, 24, "PT30M")

    assert fetched_at == FETCHED_AT
    assert periods == [
        GhiPeriod(
            datetime(2026, 7, 20, 12, tzinfo=timezone.utc).timestamp(),
            datetime(2026, 7, 20, 12, 30, tzinfo=timezone.utc).timestamp(),
            321.5,
        )
    ]
    url, request = session.calls[0]
    assert url.endswith(FORECAST_PATH)
    assert SENTINEL_KEY not in url
    assert request["headers"]["Authorization"] == f"Bearer {SENTINEL_KEY}"
    assert "api_key" not in request["params"]
    assert SENTINEL_KEY not in repr(request["params"])
    assert request["allow_redirects"] is False
    assert request["verify"] is True
    assert session.trust_env is False
    assert response.closed
    assert SENTINEL_KEY not in repr(client)

    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 1
    assert SENTINEL_KEY not in cache_files[0].name
    assert SENTINEL_KEY not in cache_files[0].read_text(encoding="utf-8")


def test_redirect_is_rejected_without_following_or_replaying_authorization(tmp_path):
    redirect = FakeResponse(302, headers={"Location": "https://attacker.invalid/"})
    session = FakeSession(redirect)
    client = _client(tmp_path, session, max_attempts=1)

    with pytest.raises(SolcastError, match="unexpected redirect"):
        client.forecast(1.0, 2.0, 1, "PT30M")

    assert len(session.calls) == 1
    assert session.calls[0][1]["allow_redirects"] is False
    assert redirect.closed


@pytest.mark.parametrize(
    ("status_code", "message"),
    [
        (400, "HTTP 400"),
        (401, "API key.*HTTP 401"),
        (402, "entitlement.*HTTP 402"),
        (403, "access.*HTTP 403"),
        (404, "HTTP 404"),
        (418, "HTTP 418"),
    ],
)
def test_non_retryable_statuses_have_sanitized_actionable_errors(
    tmp_path, status_code, message
):
    session = FakeSession(FakeResponse(status_code, payload={"error": SENTINEL_KEY}))
    client = _client(tmp_path, session, max_attempts=3)

    with pytest.raises(SolcastError, match=message) as exc_info:
        client.forecast(1.0, 2.0, 1, "PT30M")

    assert SENTINEL_KEY not in str(exc_info.value)
    assert len(session.calls) == 1


def test_rate_limit_is_retried_with_retry_after_then_succeeds(tmp_path):
    throttled = FakeResponse(429, headers={"Retry-After": "0"})
    success = FakeResponse()
    session = FakeSession(throttled, success)
    sleeps = []
    client = SolcastClient(
        SENTINEL_KEY,
        cache_dir=tmp_path,
        session=session,
        now_fn=lambda: FETCHED_AT,
        sleep_fn=sleeps.append,
        max_attempts=2,
    )

    periods, _ = client.forecast(1.0, 2.0, 1, "PT30M")

    assert periods[0].ghi_W_m2 == pytest.approx(321.5)
    assert len(session.calls) == 2
    assert sleeps == [0.0]
    assert client.stats == SolcastFetchStats(requests=2, cache_hits=0, retries=1)
    assert throttled.closed and success.closed


def test_transient_server_error_is_retried_then_succeeds(tmp_path):
    session = FakeSession(FakeResponse(503), FakeResponse())
    client = _client(tmp_path, session, max_attempts=2)

    periods, _ = client.forecast(1.0, 2.0, 1, "PT30M")

    assert periods[0].ghi_W_m2 == pytest.approx(321.5)
    assert len(session.calls) == 2
    assert client.stats.retries == 1


def test_request_budget_caps_retry_attempts(tmp_path):
    session = FakeSession(FakeResponse(503), FakeResponse())
    client = SolcastClient(
        SENTINEL_KEY,
        cache_dir=tmp_path,
        session=session,
        now_fn=lambda: FETCHED_AT,
        sleep_fn=lambda _seconds: None,
        max_attempts=3,
        request_budget=1,
    )

    with pytest.raises(SolcastError, match="request budget was exhausted"):
        client.forecast(1.0, 2.0, 1, "PT30M")

    assert len(session.calls) == 1


def test_api_key_with_header_control_characters_is_rejected_before_network(tmp_path):
    session = FakeSession()

    with pytest.raises(ValueError, match="invalid characters"):
        SolcastClient(
            "sentinel\r\nInjected: value", cache_dir=tmp_path, session=session
        )

    assert session.calls == []


def test_transport_exception_text_cannot_leak_key(tmp_path):
    session = FakeSession(requests.ConnectionError(f"socket failed: {SENTINEL_KEY}"))
    client = _client(tmp_path, session, max_attempts=1)

    with pytest.raises(SolcastError, match="temporarily unreachable") as exc_info:
        client.forecast(1.0, 2.0, 1, "PT30M")

    assert SENTINEL_KEY not in str(exc_info.value)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"forecasts": None},
        {"forecasts": []},
        {"forecasts": [None]},
        {"forecasts": [{"period_end": "2026-07-20T12:30:00Z", "period": "PT30M"}]},
        _forecast_payload(period_end="2026-07-20T12:30:00"),
        _forecast_payload(period="PT1H"),
        _forecast_payload(period="PT60M"),
        _forecast_payload(ghi=-1.0),
        _forecast_payload(ghi=2001.0),
    ],
)
def test_malformed_or_out_of_range_schema_is_rejected_before_caching(tmp_path, payload):
    session = FakeSession(FakeResponse(payload=payload))
    client = _client(tmp_path, session, max_attempts=1)

    with pytest.raises(SolcastError):
        client.forecast(1.0, 2.0, 1, "PT30M")

    assert list(tmp_path.glob("*.json")) == []


def test_live_endpoint_parses_estimated_actual_records(tmp_path):
    session = FakeSession(
        FakeResponse(payload=_forecast_payload(field="estimated_actuals"))
    )
    client = _client(tmp_path, session, max_attempts=1)

    periods, _ = client.live(1.0, 2.0, 24, "PT30M")

    assert periods[0].ghi_W_m2 == pytest.approx(321.5)
    assert session.calls[0][0].endswith(LIVE_PATH)


def test_fresh_cache_hit_performs_zero_network_requests(tmp_path):
    first_session = FakeSession(FakeResponse())
    first = _client(tmp_path, first_session, max_attempts=1)
    first.forecast(1.0, 2.0, 1, "PT30M")

    second_session = FakeSession()
    second = _client(tmp_path, second_session, max_attempts=1)
    periods, fetched_at = second.forecast(1.0, 2.0, 1, "PT30M")

    assert periods[0].ghi_W_m2 == pytest.approx(321.5)
    assert fetched_at == FETCHED_AT
    assert second_session.calls == []
    assert second.stats == SolcastFetchStats(requests=0, cache_hits=1, retries=0)


def test_schema_invalid_cache_is_ignored_and_refetched(tmp_path):
    first = _client(tmp_path, FakeSession(FakeResponse()), max_attempts=1)
    first.forecast(1.0, 2.0, 1, "PT30M")
    cache_file = next(tmp_path.glob("*.json"))
    document = json.loads(cache_file.read_text(encoding="utf-8"))
    document["payload"] = {"forecasts": []}
    cache_file.write_text(json.dumps(document), encoding="utf-8")

    session = FakeSession(FakeResponse(payload=_forecast_payload(ghi=444.0)))
    second = _client(tmp_path, session, max_attempts=1)
    periods, _ = second.forecast(1.0, 2.0, 1, "PT30M")

    assert periods[0].ghi_W_m2 == pytest.approx(444.0)
    assert len(session.calls) == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits are not portable")
def test_cache_directory_and_files_have_private_posix_permissions(tmp_path):
    cache_dir = tmp_path / "private" / "solcast"
    client = _client(cache_dir, FakeSession(FakeResponse()), max_attempts=1)

    client.forecast(1.0, 2.0, 1, "PT30M")

    cache_file = next(cache_dir.glob("*.json"))
    assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cache_file.stat().st_mode) == 0o600


def _route_slice() -> RouteSlice:
    return RouteSlice(
        label="test route",
        start_stop_id="start",
        end_stop_id="finish",
        lat=np.array([40.0, 41.0]),
        lon=np.array([-90.0, -89.0]),
        elevation_m=np.zeros(2),
        distance_m=np.array([0.0, 1000.0]),
        bearing_deg=np.array([90.0, 90.0]),
        grade_deg=np.zeros(2),
    )


def _periods(start: datetime, end: datetime, value: float) -> list[GhiPeriod]:
    result = []
    cursor = start
    while cursor < end:
        period_end = cursor + timedelta(minutes=30)
        result.append(GhiPeriod(cursor.timestamp(), period_end.timestamp(), value))
        cursor = period_end
    return result


class PreparedFakeClient:
    def __init__(self, now: datetime):
        self.now = now
        self.calls = []

    @property
    def stats(self):
        return SolcastFetchStats(requests=len(self.calls), cache_hits=0, retries=0)

    def forecast(self, latitude, longitude, hours, period):
        self.calls.append(("forecast", latitude, longitude, hours, period))
        value = 150.0 + (latitude - 40.0) * 200.0
        return _periods(self.now, self.now + timedelta(hours=hours), value), self.now

    def live(self, latitude, longitude, hours, period):
        self.calls.append(("live", latitude, longitude, hours, period))
        value = 100.0 + (latitude - 40.0) * 200.0
        return _periods(
            self.now - timedelta(hours=hours),
            self.now + timedelta(minutes=30),
            value,
        ), self.now


def _solcast_config(**updates) -> SimConfig:
    values = dict(
        solcast_api_key=SENTINEL_KEY,
        race_start_date="2026-07-20",
        race_timezone="UTC",
        driving_start_time="09:00",
        driving_end_time="18:00",
        solcast_period_minutes=30,
        solcast_route_spacing_m=1000.0,
        solcast_max_locations=2,
        solcast_max_requests=10,
    )
    values.update(updates)
    return SimConfig(**values)


def test_prepare_route_irradiance_prefetches_once_and_returns_snapshot_metadata():
    now = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)
    fake = PreparedFakeClient(now)
    messages = []

    field = prepare_route_irradiance(
        _route_slice(),
        _solcast_config(),
        days=1,
        client=fake,
        now_utc=now,
        log_fn=messages.append,
    )

    assert fake.calls == [
        ("forecast", 40.0, -90.0, 7, "PT30M"),
        ("live", 40.0, -90.0, 4, "PT30M"),
        ("forecast", 41.0, -89.0, 7, "PT30M"),
        ("live", 41.0, -89.0, 4, "PT30M"),
    ]
    # Live estimated actuals replace forecast values in their overlap.
    assert float(field.ghi(500.0, 12 * 3600 + 15 * 60)) == pytest.approx(200.0)
    assert float(field.ghi(500.0, 13 * 3600 + 15 * 60)) == pytest.approx(250.0)
    assert field.metadata["source"] == "solcast-live+forecast"
    assert field.metadata["site_count"] == 2
    assert field.metadata["network_requests"] == 4
    assert field.metadata["cache_hits"] == 0
    assert len(field.metadata["snapshot_id"]) == 16
    assert any("up to 4 API requests" in message for message in messages)
    assert any("snapshot" in message.lower() for message in messages)


def test_prepare_route_irradiance_enforces_request_limit_before_fetching():
    now = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)
    fake = PreparedFakeClient(now)

    with pytest.raises(SolcastError, match="preflight needs 4 requests"):
        prepare_route_irradiance(
            _route_slice(),
            _solcast_config(solcast_max_requests=3),
            days=1,
            client=fake,
            now_utc=now,
        )

    assert fake.calls == []


def test_prepare_route_irradiance_caps_buffer_at_live_endpoint_limit():
    now = datetime(2026, 7, 27, 8, 30, tzinfo=timezone.utc)
    fake = PreparedFakeClient(now)

    field = prepare_route_irradiance(
        _route_slice(),
        _solcast_config(),
        days=1,
        client=fake,
        now_utc=now,
    )

    assert [call[3] for call in fake.calls] == [168, 168]
    assert field.metadata["source"] == "solcast-live"


def test_prepare_route_irradiance_caps_buffer_at_forecast_endpoint_limit():
    now = datetime(2026, 7, 20, 18, 30, tzinfo=timezone.utc)
    fake = PreparedFakeClient(now)

    field = prepare_route_irradiance(
        _route_slice(),
        _solcast_config(race_start_date="2026-07-21"),
        days=14,
        client=fake,
        now_utc=now,
    )

    assert [call[3] for call in fake.calls] == [336, 336]
    assert field.metadata["source"] == "solcast-forecast"


def test_invalid_route_coordinates_fail_before_any_fetch():
    now = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)
    fake = PreparedFakeClient(now)
    route = _route_slice()
    object.__setattr__(route, "lat", np.array([40.0, np.nan]))

    with pytest.raises(ValueError, match="Route coordinates"):
        prepare_route_irradiance(
            route,
            _solcast_config(),
            days=1,
            client=fake,
            now_utc=now,
        )

    assert fake.calls == []

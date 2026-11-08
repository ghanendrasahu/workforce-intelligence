"""Contract tests for the dashboard's API client (cold-start handling)."""

from __future__ import annotations

import httpx
import pytest

from apps.dashboard import client


def _response(status: int, payload: dict | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        json=payload or {"status": "ok"},
        request=httpx.Request("GET", "http://test"),
    )


def test_get_transport_error_maps_to_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(*args, **kwargs):
        raise httpx.ReadTimeout("boom")

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(client.ApiError) as excinfo:
        client.get("/health")
    assert excinfo.value.status_code is None
    assert client.is_retryable(excinfo.value)


def test_get_5xx_maps_to_retryable_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _response(503, {}))
    with pytest.raises(client.ApiError) as excinfo:
        client.get("/health")
    assert excinfo.value.status_code == 503
    assert client.is_retryable(excinfo.value)


def test_get_4xx_is_not_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _response(401, {}))
    with pytest.raises(client.ApiError) as excinfo:
        client.get("/health")
    assert excinfo.value.status_code == 401
    assert not client.is_retryable(excinfo.value)


def test_wait_for_health_returns_once_api_wakes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = iter([503, 503, 200])

    def fake_get(path: str, **kwargs):
        status = next(calls)
        if status == 200:
            return {"status": "ok"}
        raise client.ApiError("waking", status_code=503)

    monkeypatch.setattr(client, "get", fake_get)
    health = client.wait_for_health(total_s=75, interval_s=1, sleep=lambda _: None)
    assert health["status"] == "ok"


def test_wait_for_health_gives_up_after_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        client,
        "get",
        lambda *a, **k: (_ for _ in ()).throw(client.ApiError("waking", status_code=503)),
    )
    clock = {"t": 0.0}

    def fake_now() -> float:
        return clock["t"]

    def fake_sleep(seconds: float) -> None:
        clock["t"] += seconds + 10.0  # simulate each probe also burning 10s

    with pytest.raises(client.ApiError):
        client.wait_for_health(total_s=30, interval_s=1, sleep=fake_sleep, now=fake_now)


def test_wait_for_health_does_not_retry_fatal_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(path: str, **kwargs):
        raise client.ApiError("bad config", status_code=401)

    monkeypatch.setattr(client, "get", fake_get)
    with pytest.raises(client.ApiError) as excinfo:
        client.wait_for_health(total_s=75, interval_s=1, sleep=lambda _: None)
    assert excinfo.value.status_code == 401

"""Thin httpx client wrapper around the Workforce Intelligence API."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

DEFAULT_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

API_KEY = os.environ.get("API_KEY", "")
DEFAULT_HEADERS: dict[str, str] = {"X-API-Key": API_KEY} if API_KEY else {}

# Status codes the Render edge returns while a free instance is cold-starting.
RETRYABLE_STATUS = frozenset({502, 503, 504})


class ApiError(RuntimeError):
    """Raised when the analytics service cannot answer a request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def is_retryable(exc: ApiError) -> bool:
    """True when the failure is a cold-start blip rather than a real error."""
    return exc.status_code is None or exc.status_code in RETRYABLE_STATUS


def get(
    path: str,
    params: dict | None = None,
    base_url: str = DEFAULT_BASE_URL,
    *,
    timeout: float = 60,
) -> Any:
    try:
        resp = httpx.get(
            f"{base_url}{path}", params=params, timeout=timeout, headers=DEFAULT_HEADERS
        )
    except httpx.HTTPError as exc:
        raise ApiError("The analytics service is unavailable right now.") from exc
    if resp.status_code >= 400:
        raise ApiError(
            "The analytics service could not complete this request.",
            status_code=resp.status_code,
        )
    return resp.json()


def post(
    path: str,
    payload: dict,
    base_url: str = DEFAULT_BASE_URL,
    *,
    timeout: float = 120,
) -> Any:
    try:
        resp = httpx.post(
            f"{base_url}{path}", json=payload, timeout=timeout, headers=DEFAULT_HEADERS
        )
    except httpx.HTTPError as exc:
        raise ApiError("The analytics service is unavailable right now.") from exc
    if resp.status_code >= 400:
        raise ApiError(
            "The analytics service could not complete this request.",
            status_code=resp.status_code,
        )
    return resp.json()


def wait_for_health(
    *,
    total_s: float = 75.0,
    interval_s: float = 3.0,
    request_timeout_s: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> dict:
    """Poll ``/health`` until the API answers or the budget runs out.

    Render free tier spins the API down after 15 minutes idle; the edge
    answers 503 while the instance boots (~30-60s). A single probe would
    flash a false "service unavailable" error, so keep polling.
    """
    deadline = now() + total_s
    while True:
        try:
            return get("/health", timeout=request_timeout_s)
        except ApiError as exc:
            if not is_retryable(exc):
                raise
            remaining = deadline - now()
            if remaining <= 0:
                raise exc
            sleep(min(interval_s, remaining))

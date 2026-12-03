"""FastAPI application exposing the workforce intelligence engine."""

from __future__ import annotations

import logging
import secrets
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from ai.agent.analyst import ask_analyst
from apps.api.app.schemas import (
    AgentAskRequest,
    AgentAskResponse,
    BatchRiskRequest,
    DriverContribution,
    EmployeeRisk,
    HealthResponse,
    ScenarioRequest,
    WhatIfRequest,
)
from core.config import get_settings
from core.logging import configure_logging
from ml.inference.predictor import ModelRegistry, get_registry

_state: dict[str, object] = {}

logger = logging.getLogger("apps.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(json_logs=settings.log_json, level=settings.log_level)
    logger.info(
        "starting %s v%s (log_json=%s)",
        settings.app_name,
        settings.version,
        settings.log_json,
    )
    if settings.api_keys:
        logger.info("api auth: %d key(s) configured", len(settings.api_keys))
    else:
        logger.warning("api auth DISABLED: no API_KEYS configured")
    try:
        registry = get_registry()
        _state["registry"] = registry
        _state["model"] = registry.meta.get("best_model_name")
        _state["fingerprint"] = registry.meta.get("data_fingerprint")
        # Bind the analyst tool layer once, not on every chat request.
        from ai.tools import analytics_tools

        analytics_tools.register_all(registry)
        logger.info(
            "model registry loaded: model=%s data_fingerprint=%s employees=%d",
            _state["model"],
            _state["fingerprint"],
            registry.headcount,
        )
    except FileNotFoundError as exc:
        _state["registry"] = None
        _state["error"] = (
            f"Artifacts not found under {settings.data_dir} / {settings.models_dir}. "
            f"Run `python -m data.ingestion.synthetic_generator` and "
            f"`python -m ml.training.train` first. ({exc})"
        )
        logger.error("startup degraded: %s", _state["error"])
    yield
    logger.info("shutdown")


# Health/docs stay probe-accessible; everything else may require a key.
_PUBLIC_PATHS = frozenset({"/health", "/docs", "/redoc", "/openapi.json"})


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Gate every route unless ``api_keys`` is empty (auth off) or public."""
    keys = get_settings().api_keys
    if not keys or request.url.path in _PUBLIC_PATHS:
        return
    if not x_api_key or not any(
        secrets.compare_digest(x_api_key.encode(), key.encode()) for key in keys
    ):
        logger.warning("rejected client: invalid or missing API key path=%s", request.url.path)
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


app = FastAPI(
    title=get_settings().app_name,
    version=get_settings().version,
    lifespan=lifespan,
    dependencies=[Depends(require_api_key)],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    allow_credentials=False,
)


@app.middleware("http")
async def security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Apply the fleet's baseline security headers to every response."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


def reg() -> ModelRegistry:
    if _state.get("registry") is None:
        raise HTTPException(status_code=503, detail=str(_state.get("error")))
    return _state["registry"]  # type: ignore[return-value]


# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if _state.get("registry") is not None else "degraded",
        app=get_settings().app_name,
        version=get_settings().version,
        model_name=_state.get("model"),  # type: ignore[arg-type]
        data_fingerprint=_state.get("fingerprint"),  # type: ignore[arg-type]
    )


@app.get("/api/v1/employees/search")
def search_employees(
    q: str = Query("", max_length=100),
    limit: int = Query(20, ge=1, le=100),
) -> list[dict]:
    frame = reg().search_employees(q, limit)
    return frame.to_dict(orient="records")


def _risk_payloads(r: ModelRegistry, rows: pd.DataFrame) -> list[dict]:
    """Score a frame once, explain it once, then build API payloads."""
    if not len(rows):
        return []
    raw, calibrated = r.score_frame(rows)
    calibrated = np.clip(calibrated, 0, 1)
    explanations = r.local_drivers_batch(rows, top_k=6)
    confidences = r.whatif.confidence_batch(rows)

    payloads: list[dict] = []
    for i, (_, row) in enumerate(rows.iterrows()):
        drivers = [DriverContribution(**c) for c in explanations[i]["contributions"]]
        emp = EmployeeRisk(
            employee_id=str(row["employee_id"]),
            department=str(row["department"]),
            location=str(row["location"]),
            level=int(row["level"]),
            salary=float(row["salary"]),
            risk=round(float(calibrated[i]), 4),
            risk_raw=round(float(raw[i]), 4),
            band=r.band(float(calibrated[i])),
            top_drivers=drivers,
            confidence=float(confidences[i]),
        )
        payloads.append(emp.model_dump())
    return payloads


@app.get("/api/v1/employees/{employee_id}/risk", response_model=EmployeeRisk)
def employee_risk(employee_id: str) -> dict:
    r = reg()
    row = r.latest_row(employee_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown employee {employee_id}")
    return _risk_payloads(r, pd.DataFrame([row]))[0]


@app.post("/api/v1/risk/batch", response_model=list[EmployeeRisk])
def batch_risk(payload: BatchRiskRequest) -> list[dict]:
    r = reg()
    rows = []
    for employee_id in payload.employee_ids:
        row = r.latest_row(employee_id)
        if row is not None:
            rows.append(row)
    if not rows:
        return []
    return _risk_payloads(r, pd.DataFrame(rows).reset_index(drop=True))


@app.get("/api/v1/insights/global-drivers")
def global_drivers() -> list[dict]:
    return reg().global_drivers()


@app.get("/api/v1/insights/partial-dependence")
def partial_dependence_data() -> dict:
    data = reg().partial_dependence()
    if data is None:
        raise HTTPException(status_code=404, detail="PDP artifacts missing")
    return data


@app.get("/api/v1/analytics/trend")
def attrition_trend() -> list[dict]:
    frame = reg().attrition_trend()
    frame["date"] = frame["date"].astype(str)
    return frame.to_dict(orient="records")


@app.get("/api/v1/analytics/departments")
def department_metrics() -> list[dict]:
    return reg().department_metrics().reset_index().to_dict(orient="records")


@app.get("/api/v1/analytics/high-risk")
def high_risk(top_k: int = Query(25, ge=1, le=200)) -> list[dict]:
    return reg().high_risk_employees(top_k).to_dict(orient="records")


@app.get("/api/v1/analytics/cohort")
def cohort(
    department: str | None = None,
    location: str | None = None,
    level_min: int = Query(1, ge=1, le=5),
    level_max: int = Query(5, ge=1, le=5),
) -> dict:
    return reg().cohort_analysis(department, location, level_min, level_max)


@app.get("/api/v1/employees/{employee_id}/reviews")
def employee_reviews(
    employee_id: str,
    limit: int = Query(5, ge=1, le=50),
) -> list[dict]:
    rev = reg().reviews_sample(employee_id, limit)
    rev["date"] = rev["date"].astype(str)
    return rev.to_dict(orient="records")


# ---------------------------------------------------------------------------
@app.post("/api/v1/whatif/simulate")
def whatif_simulate(payload: WhatIfRequest) -> dict:
    r = reg()
    row = r.latest_row(payload.employee_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown employee {payload.employee_id}")
    result = r.whatif.simulate(row, payload.interventions, r.raw_scores)
    return {
        "employee_id": payload.employee_id,
        **result.__dict__,
        "band_before": r.band(result.risk_before),
        "band_after": r.band(result.risk_after),
    }


@app.post("/api/v1/whatif/scenario")
def whatif_scenario(payload: ScenarioRequest) -> dict:
    r = reg()
    sub = r.latest_frame(payload.department, payload.location, payload.level_min, payload.level_max)
    if payload.min_risk is not None:
        # Filter on the cached calibrated risks; scoring happens once at startup.
        sub = sub[r.risk_scores(sub) >= payload.min_risk]
    sub = sub.head(payload.limit)
    scenario = r.whatif.cohort_scenario(sub, payload.interventions, r.raw_scores)
    scenario["filter"] = {
        "department": payload.department,
        "location": payload.location,
        "level_min": payload.level_min,
        "level_max": payload.level_max,
        "min_risk": payload.min_risk,
    }
    return scenario


# ---------------------------------------------------------------------------
@app.post("/api/v1/agent/ask", response_model=AgentAskResponse)
def agent_ask(payload: AgentAskRequest) -> AgentAskResponse:
    answer, tools_used = ask_analyst(payload.question, reg())
    return AgentAskResponse(answer=answer, tools_used=tools_used, configured=True)

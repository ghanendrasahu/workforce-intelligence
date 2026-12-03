"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from ml.explainability.whatif import InterventionParams

# Must mirror the ranges advertised to the AI analyst in ai.tools.analytics_tools.
_INTERVENTION_RANGES: dict[str, tuple[float, float]] = {
    "salary_raise_pct": (0.0, 50.0),
    "workload_reduction_pct": (0.0, 100.0),
    "engagement_boost_points": (0.0, 30.0),
    "manager_sentiment_boost": (0.0, 1.0),
}


def _validated_interventions(value: InterventionParams) -> InterventionParams:
    for name, (low, high) in _INTERVENTION_RANGES.items():
        amount = float(getattr(value, name))
        if not low <= amount <= high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}")
    return value


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    model_name: str | None = None
    data_fingerprint: str | None = None


class DriverContribution(BaseModel):
    feature: str
    value: object
    shap_log_odds: float = 0.0
    risk_points: float = 0.0
    direction: str = "increases"


class EmployeeRisk(BaseModel):
    employee_id: str
    department: str
    location: str
    level: int
    salary: float
    risk: float
    risk_raw: float
    band: str
    top_drivers: list[DriverContribution] = Field(default_factory=list)
    confidence: float = Field(1.0, description="feature-envelope confidence 0-1")


class BatchRiskRequest(BaseModel):
    employee_ids: list[str] = Field(min_length=1, max_length=500)


class WhatIfRequest(BaseModel):
    employee_id: str
    interventions: InterventionParams

    @field_validator("interventions")
    @classmethod
    def _check_ranges(cls, value: InterventionParams) -> InterventionParams:
        return _validated_interventions(value)


class ScenarioRequest(BaseModel):
    """Cohort-level what-if scenario with business costing."""

    department: str | None = None
    location: str | None = None
    level_min: int = Field(1, ge=1, le=5)
    level_max: int = Field(5, ge=1, le=5)
    min_risk: float | None = Field(
        None, ge=0.0, le=1.0, description="only employees with calibrated risk >= this"
    )
    limit: int = Field(2000, ge=1, le=20_000)
    interventions: InterventionParams

    @field_validator("interventions")
    @classmethod
    def _check_ranges(cls, value: InterventionParams) -> InterventionParams:
        return _validated_interventions(value)


class AgentAskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class AgentAskResponse(BaseModel):
    answer: str
    tools_used: list[str] = Field(default_factory=list)
    configured: bool = True

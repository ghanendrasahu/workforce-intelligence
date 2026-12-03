"""Model registry: loads trained artifacts once, serves risk/explanations.

Single entry point for the FastAPI app, the AI agent tools and the dashboard.
Analytics run against the engineered snapshot panel held in memory.

Everything derived from the frozen artifacts (calibrated risks, trend, department
scorecard, ranked high-risk list, JSON metrics) is computed once at startup, so
read endpoints are O(1)-ish instead of re-scoring the whole panel per request.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from core.config import Settings, get_settings
from data.pipelines.build_dataset import FEATURE_COLUMNS, engineer_features
from ml.explainability.explainer import AttritionExplainer
from ml.explainability.whatif import CostConfig, MarketLookup, WhatIfEngine


class ModelRegistry:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        root_data = Path(self.settings.data_dir)
        root_models = Path(self.settings.models_dir)

        self.meta = json.loads((root_models.parent / "meta.json").read_text())
        self.model = joblib.load(root_models / "attrition_model.joblib")
        self.calibrator = joblib.load(root_models / "calibrator.joblib")
        self.anomaly_model: Any = None
        anomaly_path = root_models / "salary_anomaly.joblib"
        if anomaly_path.exists():
            self.anomaly_model = joblib.load(anomaly_path)

        thresholds = self.meta.get("thresholds", {})
        self.medium_cut = float(thresholds.get("medium_cutoff", 0.30))
        self.high_cut = float(thresholds.get("high_cutoff", 0.60))

        self.snapshots = pd.read_parquet(root_data / "snapshots.parquet")
        self.employees = pd.read_parquet(root_data / "employees.parquet")
        self.reviews = pd.read_parquet(root_data / "reviews.parquet")

        engineered, ot_mean, ot_std = engineer_features(
            self.snapshots,
            self.meta["overtime_mean"],
            self.meta["overtime_std"],
        )
        self.cat_dtypes = {c: engineered[c].dtype for c in self.meta["categorical_features"]}
        self.feature_columns = list(self.meta["feature_columns"])
        self._latest = (
            engineered.sort_values("month_index").groupby("employee_id", sort=False).tail(1)
        )
        self._latest = self._latest.reset_index(drop=True)

        # --- frozen derived state (computed once, reused by every request) ----
        self._latest_pos = self._employee_positions(self._latest)
        self._risks = self.calibrated_scores(self._latest)
        self._latest_risk = self._latest.assign(risk=self._risks)
        self._window = self._recent_window(self.snapshots)
        self._trend = self._compute_trend()
        self._department_metrics = self._compute_department_metrics()
        self._high_risk = self._compute_high_risk()
        self._search_columns, self._search = self._build_search_frame()
        self._review_positions = {
            str(key): value
            for key, value in self.reviews.groupby("employee_id", sort=False).indices.items()
        }
        # Only a sample is needed for the SHAP fallback; the full engineered
        # panel would waste ~100 MB on the free hosting tier.
        self._explain_sample = engineered.sample(min(2000, len(engineered)), random_state=0)
        self._metric_cache: dict[str, Any] = {}

        market_table = pd.read_parquet(root_data / "market_salary.parquet")
        bounds = {k: tuple(v) for k, v in self.meta["numeric_bounds"].items()}
        costs = CostConfig(
            replacement_cost_multiplier=self.settings.replacement_cost_multiplier,
            training_cost_per_employee=self.settings.training_cost_per_employee,
            coaching_cost_per_employee=self.settings.coaching_cost_per_employee,
        )
        self.whatif = WhatIfEngine(
            MarketLookup(table=market_table),
            ot_mean,
            ot_std,
            bounds,
            costs,
        )
        self.explainer = AttritionExplainer(self.model, list(FEATURE_COLUMNS), self._explain_sample)

    # ------------------------------------------------------------------
    # Startup-derived helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _employee_positions(frame: pd.DataFrame) -> dict[str, int]:
        positions: dict[str, int] = {}
        for pos, employee_id in enumerate(frame["employee_id"].tolist()):
            positions.setdefault(str(employee_id), pos)
        return positions

    @staticmethod
    def _recent_window(snapshots: pd.DataFrame, months: int = 12) -> pd.DataFrame:
        last_month = int(snapshots["month_index"].max())
        return snapshots[snapshots["month_index"] > last_month - months]

    def _compute_trend(self) -> pd.DataFrame:
        grouped = self.snapshots.groupby("month_index")["attrition_event"]
        rate = grouped.mean() * 12
        n_active = grouped.count()
        dates = self.snapshots.groupby("month_index")["date"].first()
        return pd.DataFrame(
            {
                "month_index": rate.index,
                "date": pd.to_datetime(dates.values),
                "annualized_rate": np.round(rate.to_numpy() * 100, 2),
                "n_active": n_active.values,
            }
        )

    def _compute_department_metrics(self) -> pd.DataFrame:
        latest = self._latest_risk
        grouped = latest.groupby("department", observed=True)
        events = self._window.groupby("department", observed=True)["attrition_event"].sum()
        headcount = grouped.size()
        metrics = pd.DataFrame(
            {
                "headcount": headcount,
                "attrition_events_12m": events.reindex(headcount.index).fillna(0).astype(int),
                "avg_comp_ratio": grouped["comp_ratio"].mean().round(3),
                "avg_engagement": grouped["engagement_score"].mean().round(1),
                "avg_overtime": grouped["overtime_hours"].mean().round(1),
                "avg_risk": grouped["risk"].mean().round(4),
                "high_risk_employees": latest["risk"]
                .ge(self.high_cut)
                .groupby(latest["department"], observed=True)
                .sum(),
            }
        )
        metrics["annualized_attrition_pct"] = (
            metrics["attrition_events_12m"] / headcount * 100
        ).round(2)
        return metrics.sort_values("annualized_attrition_pct", ascending=False)

    def _compute_high_risk(self) -> pd.DataFrame:
        cols = [
            "employee_id",
            "department",
            "location",
            "level",
            "salary",
            "comp_ratio",
            "engagement_score",
            "overtime_hours",
            "risk",
        ]
        ranked = self._latest_risk.sort_values("risk", ascending=False)
        return ranked[cols]

    def _build_search_frame(self) -> tuple[list[str], pd.DataFrame]:
        columns = ["employee_id", "department", "location", "level"]
        if "role" in self._latest.columns:
            columns.append("role")
        frame = self._latest[columns].copy()
        haystack_columns = [
            c for c in ("employee_id", "department", "location", "role") if c in columns
        ]
        haystack = frame[haystack_columns[0]].astype(str).str.lower()
        for column in haystack_columns[1:]:
            haystack = haystack + " " + frame[column].astype(str).str.lower()
        frame["_haystack"] = haystack
        return columns, frame

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _conform(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Align feature frame to the exact training schema/dtypes."""
        missing = [c for c in FEATURE_COLUMNS if c not in rows.columns]
        if missing:
            raise ValueError(f"missing features: {missing}")
        out = rows[FEATURE_COLUMNS]
        casts = {col: dt for col, dt in self.cat_dtypes.items() if out[col].dtype != dt}
        if casts:
            out = out.copy()
            for col, dt in casts.items():
                out[col] = out[col].astype(dt)
        return out

    def raw_scores(self, rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(self._conform(rows)))[:, 1]

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        return np.asarray(self.calibrator.predict(raw), dtype=float)

    def calibrated_scores(self, rows: pd.DataFrame) -> np.ndarray:
        return self.calibrate(self.raw_scores(rows))

    def score_frame(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Raw + calibrated probabilities from a single model pass."""
        raw = self.raw_scores(rows)
        return raw, self.calibrate(raw)

    def band(self, risk: float) -> str:
        if risk >= self.high_cut:
            return "high"
        if risk >= self.medium_cut:
            return "medium"
        return "low"

    def latest_row(self, employee_id: str) -> pd.Series | None:
        position = self._latest_pos.get(employee_id)
        if position is None:
            return None
        return self._latest.iloc[position]

    def latest_frame(
        self,
        department: str | None = None,
        location: str | None = None,
        level_min: int = 1,
        level_max: int = 5,
    ) -> pd.DataFrame:
        frame = self._latest
        mask = frame["level"].between(level_min, level_max).to_numpy()
        if department is not None:
            mask &= frame["department"].eq(department).to_numpy()
        if location is not None:
            mask &= frame["location"].eq(location).to_numpy()
        return frame[mask]

    def risk_scores(self, rows: pd.DataFrame) -> np.ndarray:
        """Cached calibrated risk for rows taken from :meth:`latest_frame`."""
        try:
            positions = rows.index.to_numpy(dtype=np.int64)
        except (TypeError, ValueError):
            return self.calibrated_scores(rows)
        if len(positions) and (positions.min() < 0 or positions.max() >= len(self._risks)):
            return self.calibrated_scores(rows)
        return self._risks[positions]

    def employee_ids(self, limit: int = 50) -> list[str]:
        return self._latest["employee_id"].head(limit).tolist()

    @property
    def headcount(self) -> int:
        """Number of employees in the latest snapshot panel."""
        return len(self._latest)

    def local_drivers(self, row: pd.Series, top_k: int = 6) -> dict[str, Any]:
        frame = self._conform(pd.DataFrame([row]))
        return self.explainer.local_explanations(frame, top_k=top_k)[0]

    def local_drivers_batch(self, rows: pd.DataFrame, top_k: int = 6) -> list[dict[str, Any]]:
        """One SHAP pass for many employees (used by the batch risk endpoint)."""
        return self.explainer.local_explanations(self._conform(rows), top_k=top_k)

    def search_employees(self, query: str = "", limit: int = 20) -> pd.DataFrame:
        q = query.strip().lower()
        frame = self._search
        if q:
            frame = frame[frame["_haystack"].str.contains(q, regex=False, na=False)]
        return frame[self._search_columns].head(max(int(limit), 0))

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------
    def attrition_window(self) -> pd.DataFrame:
        """Snapshots from the last 12 observable months (cached, read-only).

        Returned without a copy because it is the largest cached frame; callers
        must filter into new frames rather than mutate it in place.
        """
        return self._window

    def attrition_trend(self) -> pd.DataFrame:
        return self._trend.copy()

    def department_metrics(self) -> pd.DataFrame:
        return self._department_metrics.copy()

    def high_risk_employees(self, top_k: int = 25) -> pd.DataFrame:
        return self._high_risk.head(max(int(top_k), 0)).copy()

    def _metric_json(self, filename: str) -> Any | None:
        """Load a metrics artifact once and keep it in memory."""
        if filename not in self._metric_cache:
            path = Path(self.settings.metrics_dir) / filename
            self._metric_cache[filename] = json.loads(path.read_text()) if path.exists() else None
        return self._metric_cache[filename]

    def global_drivers(self) -> list[dict[str, Any]]:
        cached = self._metric_json("global_shap.json")
        if cached:
            return cached  # type: ignore[no-any-return]
        return self.explainer.global_importance(self._explain_sample)

    def partial_dependence(self) -> dict[str, Any] | None:
        return self._metric_json("pdp.json")  # type: ignore[no-any-return]

    def cohort_analysis(
        self,
        department: str | None = None,
        location: str | None = None,
        level_min: int = 1,
        level_max: int = 5,
    ) -> dict[str, object]:
        sub = self.latest_frame(department, location, level_min, level_max)
        if not len(sub):
            return {"n_employees": 0}
        risks = self.risk_scores(sub)
        drivers = {}
        for feat in [
            "comp_ratio",
            "engagement_score",
            "manager_sentiment",
            "months_since_promotion",
            "overtime_hours",
        ]:
            drivers[feat] = round(float(sub[feat].astype(float).mean()), 3)
        return {
            "n_employees": int(len(sub)),
            "avg_risk": round(float(risks.mean()), 4),
            "p90_risk": round(float(np.quantile(risks, 0.9)), 4),
            "high_risk_share": round(float((risks >= self.high_cut).mean()), 4),
            "driver_means": drivers,
        }

    def reviews_sample(self, employee_id: str, limit: int = 5) -> pd.DataFrame:
        limit = max(int(limit), 0)
        positions = self._review_positions.get(employee_id)
        if positions is None or not limit:
            return self.reviews.iloc[0:0].copy()
        return self.reviews.iloc[positions[-limit:]].copy()


@lru_cache(maxsize=1)
def get_registry() -> ModelRegistry:
    return ModelRegistry()

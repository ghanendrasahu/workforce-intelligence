"""Predictor + what-if engine behaviour on the trained tiny stack."""

from __future__ import annotations

import numpy as np
import pandas as pd
from conftest import TinyStack

from ml.explainability.whatif import InterventionParams


def test_risk_scoring_bounds(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    rows = reg._latest.head(50)
    risks = reg.calibrated_scores(rows)
    assert ((risks >= 0) & (risks <= 1)).all()


def test_salary_raise_reduces_underpaid_cohort_risk(tiny_stack: TinyStack) -> None:
    """Causal direction check: paying underpaid staff more must lower risk."""
    reg = tiny_stack["registry"]
    underpaid = reg._latest[reg._latest["comp_ratio"] < 0.85].head(200)
    assert len(underpaid) >= 20
    before = reg.raw_scores(underpaid).mean()
    raised = pd.DataFrame(
        [
            reg.whatif.apply(r, InterventionParams(salary_raise_pct=15))
            for _, r in underpaid.iterrows()
        ]
    )
    after = reg.raw_scores(raised).mean()
    assert after < before, f"raise should reduce risk: {before:.4f} -> {after:.4f}"


def test_local_drivers_sum_to_risk(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    row = reg.latest_row(reg.employee_ids(5)[-1])
    assert row is not None
    local = reg.local_drivers(row, top_k=10)
    baseline_pp = local["baseline_risk"] * 100  # type: ignore[operator]
    total = baseline_pp + sum(c["risk_points"] for c in local["contributions"])  # type: ignore[union-attr]
    final_pp = local["risk"] * 100  # type: ignore[operator]
    assert abs(total - final_pp) < 2.0, f"{total:.2f} vs {final_pp:.2f}"


def test_confidence_within_envelope(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    row = reg.latest_row(reg.employee_ids(3)[0])
    assert row is not None
    res = reg.whatif.simulate(
        row, InterventionParams(salary_raise_pct=5), lambda x: reg.raw_scores(x)
    )
    assert 0.0 <= res.confidence <= 1.0
    assert res.reduction_pp != 0 or res.risk_before == res.risk_after


def test_anomaly_model_flags_extreme_salary(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    assert reg.anomaly_model is not None
    row = reg._latest.iloc[[0]].copy()
    row["comp_ratio"] = 3.0
    feats = row[["salary_log", "comp_ratio", "level", "log_tenure_months"]].astype(float)
    score_normal = float(
        reg.anomaly_model.decision_function(
            reg._latest.iloc[[0]][
                ["salary_log", "comp_ratio", "level", "log_tenure_months"]
            ].astype(float)
        )[0]
    )
    score_extreme = float(reg.anomaly_model.decision_function(feats)[0])
    assert score_extreme < score_normal


def test_vectorized_apply_matches_scalar(tiny_stack: TinyStack) -> None:
    """The cohort path must produce exactly the same rows as the scalar path."""
    reg = tiny_stack["registry"]
    rows = reg._latest.head(40)
    params = InterventionParams(
        salary_raise_pct=12.5,
        workload_reduction_pct=20,
        promotion=True,
        engagement_boost_points=5,
        manager_sentiment_boost=0.2,
    )
    scalar = pd.DataFrame([reg.whatif.apply(row, params) for _, row in rows.iterrows()])
    vector = reg.whatif.apply_many(rows, params)

    assert list(scalar.columns) == list(vector.columns)
    for column in scalar.columns:
        expected, actual = scalar[column], vector[column]
        if pd.api.types.is_numeric_dtype(expected) and pd.api.types.is_numeric_dtype(actual):
            np.testing.assert_allclose(
                expected.to_numpy(dtype=float),
                actual.to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"column {column} diverged",
            )
        else:
            assert expected.tolist() == actual.tolist(), column


def test_market_lookup_batch_matches_scalar(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    rows = reg._latest.head(60)
    expected = np.array(
        [
            reg.whatif.market(
                row["department"],
                int(row["level"]),
                row["location"],
                pd.Timestamp(row["date"]).year,
            )
            for _, row in rows.iterrows()
        ]
    )
    actual = reg.whatif.market.resolve_many(rows)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_cached_risks_match_fresh_scores(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    sub = reg.latest_frame(level_min=1, level_max=5).head(50)
    np.testing.assert_allclose(
        reg.risk_scores(sub), reg.calibrated_scores(sub), rtol=1e-12, atol=1e-12
    )


def test_cached_analytics_consistency(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    metrics = reg.department_metrics()
    assert int(metrics["headcount"].sum()) == reg.headcount
    expected_high_risk = int((reg._risks >= reg.high_cut).sum())
    assert int(metrics["high_risk_employees"].sum()) == expected_high_risk

    ranked = reg.high_risk_employees(10)
    assert ranked["risk"].is_monotonic_decreasing
    assert abs(float(ranked["risk"].iloc[0]) - float(reg._risks.max())) < 1e-12
    assert reg.latest_row("NOPE999") is None

"""Serving contract: derived analytics are built once, and accessors are safe.

These are structural guards rather than timing assertions. A timing budget on a
450-employee fixture would not catch a regression on the real 263k-row panel, and
wall-clock thresholds are flaky on shared CI runners. Asserting that the
precomputed state exists right after construction fails the moment someone moves
aggregation back into the request path.
"""

from __future__ import annotations

from conftest import TinyStack

PRECOMPUTED = (
    "_risks",
    "_trend",
    "_department_metrics",
    "_high_risk",
    "_search",
    "_review_positions",
    "_window",
)


def test_derived_analytics_are_precomputed_at_construction(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    for attr in PRECOMPUTED:
        assert hasattr(reg, attr), f"{attr} should be built in ModelRegistry.__init__"
    assert len(reg._risks) == len(reg._latest)
    assert not reg._trend.empty
    assert not reg._department_metrics.empty
    assert not reg._high_risk.empty
    assert not reg._search.empty
    assert reg._review_positions


def test_registry_does_not_retain_the_engineered_panel(tiny_stack: TinyStack) -> None:
    """The full panel must be dropped so the service fits free-tier memory."""
    reg = tiny_stack["registry"]
    assert not hasattr(reg, "df")
    assert len(reg._explain_sample) <= 2000


def test_frame_accessors_return_defensive_copies(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]

    metrics = reg.department_metrics()
    first = metrics.index[0]
    headcount = int(metrics.loc[first, "headcount"])
    metrics.loc[first, "headcount"] = -1
    assert int(reg.department_metrics().loc[first, "headcount"]) == headcount

    trend = reg.attrition_trend()
    idx = trend.index[0]
    rate = float(trend.loc[idx, "annualized_rate"])
    trend.loc[idx, "annualized_rate"] = rate - 1.0
    assert float(reg.attrition_trend().loc[idx, "annualized_rate"]) == rate

    ranked = reg.high_risk_employees(5)
    top = ranked.index[0]
    risk = float(ranked.loc[top, "risk"])
    ranked.loc[top, "risk"] = -1.0
    assert float(reg.high_risk_employees(5).loc[top, "risk"]) == risk


def test_reviews_sample_is_a_copy_and_respects_limit(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    employee_id = next(iter(reg._review_positions))
    sample = reg.reviews_sample(employee_id, limit=2)
    assert len(sample) == min(2, len(reg._review_positions[employee_id]))
    if len(sample):
        pos = sample.index[0]
        original = float(sample.loc[pos, "sentiment_score"])
        sample.loc[pos, "sentiment_score"] = 99.0
        reread = reg.reviews_sample(employee_id, limit=2)
        assert float(reread.loc[pos, "sentiment_score"]) == original
    assert reg.reviews_sample(employee_id, limit=0).empty
    assert reg.reviews_sample("NOPE999", limit=5).empty


def test_search_is_case_insensitive_and_bounded(tiny_stack: TinyStack) -> None:
    reg = tiny_stack["registry"]
    assert len(reg.search_employees("", limit=1)) == 1
    assert reg.search_employees("", limit=0).empty
    assert reg.search_employees("zzz-no-such-person").empty

    department = str(reg.search_employees("", limit=1).iloc[0]["department"])
    assert not reg.search_employees(department.upper(), limit=5).empty

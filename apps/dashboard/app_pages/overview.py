"""Executive overview: KPIs, attrition trend, high-risk teams, top drivers."""

import altair as alt
import pandas as pd
import streamlit as st
import theme

import apps.dashboard.client as api

theme.masthead(
    "Executive overview",
    "Workforce intelligence",
    "Attrition risk, retention drivers and team health across the enterprise.",
    status="Live model",
    status_tone="ok",
)


@st.cache_data(ttl=60)
def trend() -> list[dict]:
    return api.get("/api/v1/analytics/trend")  # type: ignore[no-any-return]


@st.cache_data(ttl=60)
def departments() -> list[dict]:
    return api.get("/api/v1/analytics/departments")  # type: ignore[no-any-return]


@st.cache_data(ttl=60)
def drivers() -> list[dict]:
    return api.get("/api/v1/insights/global-drivers")  # type: ignore[no-any-return]


@st.cache_data(ttl=60)
def high_risk() -> list[dict]:
    return api.get("/api/v1/analytics/high-risk", {"top_k": 10})  # type: ignore[no-any-return]


try:
    trend_rows = trend()
    dept_rows = departments()
    driver_rows = drivers()
    high_risk_rows = high_risk()
except api.ApiError:
    theme.error_state(
        "The analytics service could not load the overview right now.",
        title="Overview unavailable",
        hint="Refresh the page in a moment.",
    )
    st.stop()

if not trend_rows:
    theme.empty_state(
        "No trend data yet",
        "The workforce snapshot has not been generated for this deployment.",
        hint="Check back once the analytics service finishes starting.",
        icon_name="chart",
    )
    st.stop()

trend_df = pd.DataFrame(trend_rows).tail(18)
trend_df["date"] = pd.to_datetime(trend_df["date"])
dept_df = pd.DataFrame(dept_rows)

latest_rate = float(trend_df["annualized_rate"].iloc[-1])
prev_rate = float(trend_df["annualized_rate"].iloc[-2]) if len(trend_df) > 1 else latest_rate
high_risk_n = int(dept_df["high_risk_employees"].sum()) if "high_risk_employees" in dept_df else 0
total_headcount = (
    int(dept_df["headcount"].sum())
    if "headcount" in dept_df
    else int(trend_df["n_active"].iloc[-1])
)
avg_comp = float(dept_df["avg_comp_ratio"].mean()) if "avg_comp_ratio" in dept_df else 0.0

theme.kpi_ledger(
    [
        {
            "label": "Attrition, annualized",
            "value": f"{latest_rate:.1f}",
            "unit": "%",
            "delta": latest_rate - prev_rate,
            "suffix": " pp",
            "good_direction": "down",
            "caption": "vs. previous month",
        },
        {
            "label": "High-risk employees",
            "value": f"{max(high_risk_n, 0):,}",
            "caption": "above the high-risk threshold",
        },
        {
            "label": "Headcount",
            "value": f"{total_headcount:,}",
            "caption": "active employees",
        },
        {
            "label": "Avg comp ratio",
            "value": f"{avg_comp:.2f}",
            "caption": "market benchmark = 1.00",
        },
    ]
)

left, right = st.columns([1.62, 1], gap="large")

with left:
    with st.container(key="panel-trend"):
        average = float(trend_df["annualized_rate"].mean())
        theme.panel_head(
            "Attrition trend",
            f"Annualized attrition over the last 18 months. The dashed line marks the "
            f"period average of {average:.1f}%.",
        )
        base = alt.Chart(trend_df)
        area = base.mark_area(color=theme.ACCENT, opacity=0.07)
        line = base.mark_line(color=theme.ACCENT, strokeWidth=2)
        rule_df = pd.DataFrame({"average": [average]})
        average_rule = (
            alt.Chart(rule_df)
            .mark_rule(color=theme.MUTED, strokeDash=[3, 3], strokeWidth=1)
            .encode(y="average:Q")
        )
        chart = (area + line + average_rule).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %y", tickCount=6, labelAngle=0)),
            y=alt.Y(
                "annualized_rate:Q",
                title="Annualized attrition (%)",
                axis=alt.Axis(format=".0f"),
            ),
            tooltip=[
                alt.Tooltip("date:T", format="%b %Y", title="Month"),
                alt.Tooltip("annualized_rate:Q", format=".1f", title="Attrition (%)"),
                alt.Tooltip("n_active:Q", format=",", title="Active"),
            ],
        )
        st.altair_chart(theme.style_chart(chart, height=250), width="stretch", theme=None)

    with st.container(key="panel-scorecard"):
        theme.panel_head(
            "Department scorecard",
            "Headcount, attrition and compensation health by team. Risk bars are scaled "
            "to the largest department count.",
        )
        max_risk = max(int(dept_df["high_risk_employees"].max()), 1)
        department_rows = [
            [
                f'<span class="strong">{row["department"]}</span>',
                f"{int(row['headcount']):,}",
                f"{float(row['annualized_attrition_pct']):.1f}%",
                f"{int(row['attrition_events_12m']):,}",
                f"{float(row['avg_comp_ratio']):.2f}",
                theme.bar_cell(
                    int(row["high_risk_employees"]) / max_risk,
                    f"{int(row['high_risk_employees']):,}",
                    tone="accent",
                ),
            ]
            for _, row in dept_df.sort_values(
                "annualized_attrition_pct", ascending=False
            ).iterrows()
        ]
        theme.table(
            ["Department", "Headcount", "Attrition", "Leavers 12m", "Comp ratio", "High risk"],
            department_rows,
            numeric=(1, 2, 3, 4, 5),
            hide_mobile=(1, 3, 4),
        )

with right:
    with st.container(key="panel-drivers"):
        theme.panel_head(
            "Top attrition drivers",
            "Average impact on predicted risk, in percentage points (SHAP).",
        )
        driver_df = pd.DataFrame(driver_rows).head(8).copy()
        driver_df["Driver"] = driver_df["feature"].str.replace("_", " ").str.title()
        theme.bar_list(
            [
                {
                    "label": row["Driver"],
                    "value": float(row["risk_points"]),
                    "display": f"+{float(row['risk_points']):.1f} pp",
                    "tone": "accent",
                }
                for _, row in driver_df.iterrows()
            ]
        )

    with st.container(key="panel-watchlist"):
        theme.panel_head(
            "Watchlist",
            "Employees with the highest calibrated exit probability this month.",
        )
        hr = pd.DataFrame(high_risk_rows).head(6)
        if len(hr):
            watch_rows = [
                [
                    f'<span class="strong">{row["employee_id"]}</span>',
                    f'<span class="muted">{row["department"]} · L{int(row["level"])}</span>',
                    theme.bar_cell(
                        float(row["risk"]),
                        f"{float(row['risk']) * 100:.0f}%",
                        tone="danger" if float(row["risk"]) >= 0.5 else "warning",
                    ),
                ]
                for _, row in hr.iterrows()
            ]
            theme.table(["Employee", "Team", "Risk"], watch_rows, numeric=(2,))
            st.page_link("app_pages/employees.py", label="Open employee risk profiles")
        else:
            theme.empty_state(
                "No high-risk employees",
                "No one is currently above the high-risk threshold.",
                icon_name="check",
            )

theme.note(
    "Scores are calibrated probabilities of voluntary exit within six months, trained on the "
    "synthetic enterprise workforce dataset. Driver impact is the mean absolute SHAP "
    "contribution converted to percentage points of risk."
)

"""What-if simulator: interventions on one employee or a cohort, with ROI."""

import streamlit as st
import theme

import apps.dashboard.client as api

BANDS = {
    "high": ("High risk", "danger"),
    "medium": ("Medium risk", "warning"),
    "low": ("Low risk", "success"),
}

theme.masthead(
    "Scenario planning",
    "What-if simulator",
    "Re-score employees after retention interventions and estimate the cost, risk "
    "reduction and return.",
)


@st.cache_data(ttl=120)
def departments() -> list[str]:
    rows = api.get("/api/v1/analytics/departments")
    return [row["department"] for row in rows]  # type: ignore[misc]


mode = st.segmented_control("Scope", ["Single employee", "Cohort"], default="Cohort")

with st.container(key="panel-bundle"):
    theme.panel_head(
        "Intervention bundle",
        "Set the levers applied in this scenario. Every result below re-scores the "
        "model with these values.",
        eyebrow="Scenario desk",
    )
    lever_left, lever_right = st.columns(2, gap="large")
    with lever_left:
        raise_pct = st.slider("Salary adjustment", 0, 30, 10, 1, format="%d%%")
        workload_cut = st.slider("Workload reduction", 0, 60, 20, 5, format="%d%%")
    with lever_right:
        engagement_boost = st.slider("Training investment (engagement pts)", 0, 15, 5, 1)
        coaching = st.slider("Manager coaching (sentiment pts)", 0.0, 0.5, 0.2, 0.1, format="%.1f")
    promote = st.toggle("Accelerate promotion")
    bundle = [f"{raise_pct}% raise", f"{workload_cut}% workload cut"]
    if promote:
        bundle.append("promotion fast-track")
    bundle.append(f"+{engagement_boost} engagement pts")
    bundle.append(f"+{coaching:.1f} manager sentiment")
    st.caption(" · ".join(bundle))

params = {
    "salary_raise_pct": float(raise_pct),
    "workload_reduction_pct": float(workload_cut),
    "promotion": promote,
    "engagement_boost_points": float(engagement_boost),
    "manager_sentiment_boost": float(coaching),
}

if mode == "Single employee":
    theme.section(
        "Single employee scenario",
        "Re-score one person after the intervention bundle above.",
        eyebrow="Outcome",
    )
    with st.container(key="panel-target"):
        theme.panel_head(
            "Target employee",
            "Enter the employee ID shown on their risk profile.",
        )
        eid = st.text_input("Employee ID", placeholder="EMP00123")
        submitted = st.button("Simulate employee", type="primary")
    if submitted:
        if not eid.strip():
            theme.error_state(
                "Enter an employee ID before running the simulation.",
                title="Employee ID required",
                hint="IDs look like EMP00123.",
            )
        else:
            try:
                res = api.post(
                    "/api/v1/whatif/simulate",
                    {"employee_id": eid.strip(), "interventions": params},
                )
            except api.ApiError:
                theme.error_state(
                    "The employee could not be re-scored right now.",
                    title="Simulation unavailable",
                    hint="Check the employee ID or try again in a moment.",
                )
            else:
                before_label, before_tone = BANDS.get(res["band_before"], ("Before", "neutral"))
                after_label, after_tone = BANDS.get(res["band_after"], ("After", "neutral"))
                risk_before = float(res["risk_before"])
                risk_after = float(res["risk_after"])
                reduction = float(res["reduction_pp"])
                cost = float(res["annual_cost"])
                avoided = float(res["annual_cost_avoided"])
                roi = avoided / cost if cost else None
                roi_text = f"{roi:.2f}x" if roi is not None else "—"

                outcome, economics = st.columns([1.25, 1], gap="large")
                with outcome:
                    with st.container(key="panel-outcome"):
                        theme.panel_head(
                            "Risk after intervention",
                            f"Calibrated six-month exit probability for {res['employee_id']}.",
                        )
                        theme.figure_row(
                            [
                                {
                                    "label": "Before",
                                    "value": f"{risk_before * 100:.1f}",
                                    "unit": "%",
                                    "note": before_label,
                                },
                                "arrow",
                                {
                                    "label": "After",
                                    "value": f"{risk_after * 100:.1f}",
                                    "unit": "%",
                                    "note": after_label,
                                },
                                {
                                    "label": "Reduction",
                                    "value": f"{reduction:.1f}",
                                    "unit": "pp",
                                    "note": "risk points removed",
                                },
                            ]
                        )
                        theme.comparison_bars(
                            [
                                {
                                    "label": "Before",
                                    "value": risk_before,
                                    "display": f"{risk_before * 100:.1f}%",
                                    "tone": "warning",
                                },
                                {
                                    "label": "After",
                                    "value": risk_after,
                                    "display": f"{risk_after * 100:.1f}%",
                                    "tone": "accent",
                                },
                            ],
                            caption=f"Model confidence {float(res['confidence']):.0%}.",
                        )
                        st.markdown(
                            f"{theme.chip(before_label, before_tone)} "
                            f'<span style="color:var(--wi-muted)">&rarr;</span> '
                            f"{theme.chip(after_label, after_tone)}",
                            unsafe_allow_html=True,
                        )

                with economics:
                    with st.container(key="panel-economics"):
                        theme.panel_head(
                            "Unit economics",
                            "Annualised cost of the bundle against the expected cost of "
                            "replacing this employee.",
                        )
                        theme.table(
                            ["Line", "Per year"],
                            [
                                ["Intervention cost", f"Rs {cost / 100000:.1f}L"],
                                ["Expected cost avoided", f"Rs {avoided / 100000:.1f}L"],
                                [
                                    '<span class="strong">Return on spend</span>',
                                    f'<span class="strong">{roi_text}</span>',
                                ],
                            ],
                            numeric=(1,),
                        )
                        if roi is not None:
                            st.caption(
                                "Clears break-even at these settings."
                                if roi >= 1
                                else "Below break-even at these settings."
                            )

else:
    theme.section(
        "Cohort scenario",
        "Apply the bundle to a filtered group and compare the aggregate outcome.",
        eyebrow="Outcome",
    )
    with st.container(key="panel-filters"):
        theme.panel_head("Cohort filters", "Narrow the population before re-scoring.")
        c1, c2, c3 = st.columns(3, gap="large")
        dept = c1.selectbox("Department", ["All"] + departments())
        risk_floor = c2.slider("Only employees with risk above", 0, 90, 30, 5, format="%d%%")
        limit = c3.select_slider("Cohort size cap", [200, 500, 1000, 2000, 5000], value=2000)
        submitted = st.button("Run scenario", type="primary")

    if submitted:
        payload = {
            "department": None if dept == "All" else dept,
            "min_risk": risk_floor / 100 if risk_floor > 0 else None,
            "limit": limit,
            "interventions": params,
        }
        with st.spinner("Re-scoring cohort…"):
            try:
                sc = api.post("/api/v1/whatif/scenario", payload)
            except api.ApiError:
                theme.error_state(
                    "The cohort could not be re-scored right now.",
                    title="Scenario unavailable",
                    hint="Try again in a moment.",
                )
            else:
                roi = sc.get("roi_multiple")
                before = float(sc["avg_risk_before"])
                after = float(sc["avg_risk_after"])
                delta_pp = (after - before) * 100
                cost = float(sc["annual_cost_of_intervention"])
                avoided = float(sc["annual_cost_avoided"])
                n_matched = int(sc["n_employees"])
                moved = int(sc["employees_moved_out_of_high_risk"])
                roi_text = f"{float(roi):.2f}x" if roi else "—"

                outcome, economics = st.columns([1.25, 1], gap="large")
                with outcome:
                    with st.container(key="panel-outcome"):
                        theme.panel_head(
                            "Cohort risk shift",
                            f"{n_matched:,} employees matched the filters.",
                        )
                        theme.figure_row(
                            [
                                {
                                    "label": "Average before",
                                    "value": f"{before * 100:.1f}",
                                    "unit": "%",
                                    "note": "expected attrition proxy",
                                },
                                "arrow",
                                {
                                    "label": "Average after",
                                    "value": f"{after * 100:.1f}",
                                    "unit": "%",
                                    "note": f"{delta_pp:+.1f} pp",
                                },
                                {
                                    "label": "Moved out",
                                    "value": f"{moved:,}",
                                    "note": "below the high-risk line",
                                },
                            ]
                        )
                        theme.comparison_bars(
                            [
                                {
                                    "label": "Before",
                                    "value": before,
                                    "display": f"{before * 100:.1f}%",
                                    "tone": "warning",
                                },
                                {
                                    "label": "After",
                                    "value": after,
                                    "display": f"{after * 100:.1f}%",
                                    "tone": "accent",
                                },
                            ],
                            caption=(
                                f"Expected attrition falls from {sc['expected_attrition_before']} "
                                f"to {sc['expected_attrition_after']}."
                            ),
                        )

                with economics:
                    with st.container(key="panel-economics"):
                        theme.panel_head(
                            "Cohort economics",
                            "Annualised spend and replacement savings for the matched group.",
                        )
                        theme.table(
                            ["Line", "Value"],
                            [
                                ["Intervention cost", f"Rs {cost / 100000:.1f}L"],
                                ["Expected cost avoided", f"Rs {avoided / 100000:.1f}L"],
                                [
                                    '<span class="strong">Return on spend</span>',
                                    f'<span class="strong">{roi_text}</span>',
                                ],
                            ],
                            numeric=(1,),
                        )
                        if roi:
                            st.caption(
                                "Clears break-even at these settings."
                                if float(roi) >= 1
                                else "Below break-even at these settings - target a narrower, "
                                "higher-risk cohort."
                            )

theme.note(
    "Scenario results re-score the calibrated attrition model with the selected levers. "
    "Costs are annualised estimates; ROI compares expected replacement savings with the "
    "cost of the bundle."
)

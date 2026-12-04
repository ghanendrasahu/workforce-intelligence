"""Employee risk explorer: search, risk card, SHAP drivers, reviews."""

import pandas as pd
import streamlit as st
import theme

import apps.dashboard.client as api

BANDS = {
    "high": ("High risk", "danger"),
    "medium": ("Medium risk", "warning"),
    "low": ("Low risk", "success"),
}
SENTIMENT_TONES = {"negative": "danger", "positive": "success", "neutral": "neutral"}

theme.masthead(
    "Individual view",
    "Employee risk",
    "Understand who is at risk, why the model scored them that way, and what their "
    "recent review signals say.",
)


@st.cache_data(ttl=60)
def search(q: str) -> list[dict]:
    return api.get("/api/v1/employees/search", {"q": q, "limit": 15})  # type: ignore[no-any-return]


@st.cache_data(ttl=60)
def reviews(eid: str) -> list[dict]:
    return api.get(f"/api/v1/employees/{eid}/reviews")  # type: ignore[no-any-return]


with st.container(key="panel-search"):
    theme.panel_head(
        "Find an employee",
        "Search by employee ID, department or location, then choose the person to open "
        "their profile.",
    )
    q = st.text_input(
        "Search employees",
        placeholder="Employee ID, department or location",
        label_visibility="collapsed",
    )

    try:
        rows = search(q)
    except api.ApiError:
        theme.error_state(
            "The employee directory could not be loaded right now.",
            title="Search unavailable",
            hint="Refresh the page in a moment.",
        )
        st.stop()

    if not rows:
        theme.empty_state(
            "No matching employees",
            "Try a different employee ID, department or location.",
            hint="Search is not case sensitive.",
            icon_name="search",
        )
        st.stop()

    frame = pd.DataFrame(rows)
    frame["label"] = (
        frame["employee_id"] + " — " + frame["department"] + " · L" + frame["level"].astype(str)
    )
    if len(frame) == 1:
        selected = frame.iloc[0]
    else:
        choice = st.selectbox("Employee", frame["label"])
        selected = frame[frame["label"] == choice].iloc[0]

eid = str(selected["employee_id"])

try:
    risk = api.get(f"/api/v1/employees/{eid}/risk")
except api.ApiError:
    theme.error_state(
        "The risk profile for this employee could not be loaded right now.",
        title="Profile unavailable",
        hint="Choose another employee or refresh the page.",
    )
    st.stop()

band_label, band_tone = BANDS.get(risk["band"], ("Risk band", "neutral"))
salary = float(risk["salary"]) / 100000
confidence = float(risk["confidence"])
confidence_chip = theme.chip(f"Confidence {confidence:.0%}", "neutral")

st.markdown(
    '<div class="wi-record"><div>'
    '<div class="wi-section-eyebrow">Employee record</div>'
    f'<h2 class="wi-record-id">{eid}</h2>'
    '<div class="wi-record-meta">'
    f"<span>{risk['department']}</span><span>Level {risk['level']}</span>"
    f"<span>{risk['location']}</span><span>Rs {salary:.1f}L</span>"
    "</div></div>"
    '<div class="wi-record-right">'
    '<div class="wi-figure-label">Attrition risk · 6 months</div>'
    f'<div class="wi-figure">{float(risk["risk"]) * 100:.1f}<span>%</span></div>'
    '<div class="wi-record-chips">'
    f"{theme.chip(band_label, band_tone)}"
    f"{confidence_chip}"
    "</div></div></div>",
    unsafe_allow_html=True,
)

theme.meter(
    float(risk["risk"]),
    tone=band_tone,
    label="Calibrated probability of voluntary exit within six months",
    note=f"Raw model score {float(risk['risk_raw']):.3f}, calibrated before display.",
)

left, right = st.columns([1.55, 1], gap="large")

with left:
    with st.container(key="panel-drivers"):
        theme.panel_head(
            "Why this score",
            "Each factor's contribution to the predicted risk, in percentage points.",
        )
        driver_df = pd.DataFrame(risk["top_drivers"])
        if len(driver_df):
            driver_items = []
            for _, row in driver_df.iterrows():
                value = row["value"]
                shown = f"{value:.2f}" if isinstance(value, float) else str(value)
                label = str(row["feature"]).replace("_", " ").title()
                increases = row["direction"] == "increases"
                sign = "+" if increases else "\u2212"
                driver_items.append(
                    {
                        "label": label,
                        "sub": f"Value {shown}",
                        "value": float(row["risk_points"]),
                        "display": f"{sign}{abs(float(row['risk_points'])):.1f} pp",
                        "tone": "danger" if increases else "success",
                    }
                )
            theme.bar_list(driver_items)
        else:
            theme.empty_state(
                "No driver detail",
                "The model did not return factor contributions for this employee.",
                icon_name="info",
            )

with right:
    with st.container(key="panel-reviews"):
        theme.panel_head(
            "Recent review signals",
            "Themes from the employee's latest written reviews, newest first.",
        )
        try:
            revs = reviews(eid)
        except api.ApiError:
            theme.error_state(
                "Review signals could not be loaded right now.",
                title="Reviews unavailable",
            )
        else:
            if not revs:
                theme.empty_state(
                    "No reviews on record",
                    "This employee has not submitted a written review yet.",
                    icon_name="message",
                )
            theme.quotes(
                [
                    {
                        "date": pd.to_datetime(review["date"]).strftime("%b %Y"),
                        "topic": str(review["topic_primary"]).replace("_", " ").title(),
                        "tone": SENTIMENT_TONES.get(review["sentiment_label"], "neutral"),
                        "score": float(review["sentiment_score"]),
                        "text": str(review["text"]),
                    }
                    for review in revs[::-1]
                ]
            )

st.page_link(
    "app_pages/simulator.py",
    label="Model a retention intervention for this employee",
)

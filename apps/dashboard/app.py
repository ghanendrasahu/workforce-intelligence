"""Workforce Intelligence executive dashboard (Streamlit)."""

import sys
from pathlib import Path

# `streamlit run apps/dashboard/app.py` only puts apps/dashboard on sys.path.
# Add the repo root so `apps.dashboard.client` and the page modules resolve.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
import ui  # noqa: E402

import apps.dashboard.client as api  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"

ui.setup("Workforce Intelligence", icon=ui.app_icon(ASSETS))

overview = st.Page("app_pages/overview.py", title="Overview", default=True)
employees = st.Page("app_pages/employees.py", title="Employee risk")
simulator = st.Page("app_pages/simulator.py", title="What-if simulator")
analyst = st.Page("app_pages/analyst.py", title="AI analyst")

# The API is a separate free-tier service that sleeps after 15 minutes idle;
# waking takes ~30-60s. Poll patiently instead of flashing a false error.
health: dict | None
with st.spinner("Waking the analytics service — this can take up to a minute…"):
    try:
        health = api.wait_for_health(total_s=75, interval_s=3)
    except api.ApiError:
        health = None

if health is None:
    ui.page_header(
        "Workforce intelligence",
        "Attrition risk, retention drivers and team health across the enterprise.",
        eyebrow="PEOPLE ANALYTICS",
        badge="Service unavailable",
        badge_tone="danger",
        icon_name="briefcase",
    )
    ui.error_state(
        "The analytics service did not respond within ~75 seconds. It is a separate "
        "free-tier service and may still be waking up.",
        title="Dashboard unavailable",
        hint="Retry now — or refresh the page in a moment.",
    )
    if st.button("Retry now", type="primary"):
        st.rerun()
    st.stop()

if health.get("status") != "ok":
    ui.page_header(
        "Workforce intelligence",
        "Attrition risk, retention drivers and team health across the enterprise.",
        eyebrow="PEOPLE ANALYTICS",
        badge="Models not ready",
        badge_tone="warning",
        icon_name="briefcase",
    )
    ui.error_state(
        "The analytics service is running but its trained models are not ready yet.",
        title="Models not ready",
        hint="Refresh once the deployment has finished starting.",
    )
    st.stop()

with st.sidebar:
    st.markdown(
        ui.badge("Model ready", "success"),
        unsafe_allow_html=True,
    )
    model_name = health.get("model_name") or "attrition model"
    st.caption(f"Scoring model: {model_name}")
    fingerprint = str(health.get("data_fingerprint") or "")[:8]
    if fingerprint:
        st.caption(f"Data snapshot: {fingerprint}")

pg = st.navigation([overview, employees, simulator, analyst], position="sidebar")
pg.run()

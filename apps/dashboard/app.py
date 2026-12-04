"""Workforce Intelligence executive dashboard (Streamlit)."""

import sys
from pathlib import Path

# `streamlit run apps/dashboard/app.py` only puts apps/dashboard on sys.path.
# Add the repo root so `apps.dashboard.client` and the page modules resolve.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
import theme  # noqa: E402

import apps.dashboard.client as api  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"

theme.setup("Workforce Intelligence", icon=theme.app_icon(ASSETS))

overview = st.Page("app_pages/overview.py", title="Overview", default=True)
employees = st.Page("app_pages/employees.py", title="Employee risk")
simulator = st.Page("app_pages/simulator.py", title="What-if simulator")
analyst = st.Page("app_pages/analyst.py", title="AI analyst")

# Built-in nav is hidden: the sidebar renders the product wordmark, a numbered
# section list and the pipeline status in one column.
pg = st.navigation([overview, employees, simulator, analyst], position="hidden")

# The API is a separate free-tier service that sleeps after 15 minutes idle;
# waking takes ~30-60s. Poll patiently instead of flashing a false error.
health: dict | None
with st.spinner("Connecting to the analytics service…"):
    try:
        health = api.wait_for_health(total_s=75, interval_s=3)
    except api.ApiError:
        health = None

with st.sidebar:
    theme.brand()
    theme.sidebar_nav(
        [
            ("Overview", "app_pages/overview.py"),
            ("Employee risk", "app_pages/employees.py"),
            ("What-if simulator", "app_pages/simulator.py"),
            ("AI analyst", "app_pages/analyst.py"),
        ]
    )
    theme.sidebar_status(health)

if health is None:
    theme.masthead(
        "People analytics",
        "Workforce intelligence",
        "Attrition risk, retention drivers and team health across the enterprise.",
        status="Service unavailable",
        status_tone="bad",
    )
    theme.error_state(
        "The analytics service did not respond within ~75 seconds. It is a separate "
        "free-tier service and may still be waking up.",
        title="Dashboard unavailable",
        hint="Retry now — or refresh the page in a moment.",
    )
    if st.button("Retry now", type="primary"):
        st.rerun()
    st.stop()

if health.get("status") != "ok":
    theme.masthead(
        "People analytics",
        "Workforce intelligence",
        "Attrition risk, retention drivers and team health across the enterprise.",
        status="Models warming",
        status_tone="warn",
    )
    theme.error_state(
        "The analytics service is running but its trained models are not ready yet.",
        title="Models not ready",
        hint="Refresh once the deployment has finished starting.",
    )
    st.stop()

pg.run()

"""AI decision analyst: grounded chat over the analytics tool layer."""

import streamlit as st
import theme

import apps.dashboard.client as api

SUGGESTIONS = {
    "Why is attrition increasing?": ("Why is attrition increasing and which departments drive it?"),
    "Which teams are at highest risk?": (
        "Which cohorts have the highest attrition risk right now?"
    ),
    "What if we raise salaries 10%?": (
        "What happens if we give a 10% salary increase to high-risk employees - estimate the ROI."
    ),
}

theme.masthead(
    "Conversational analytics",
    "AI decision analyst",
    "Ask questions about attrition, teams, drivers and interventions. Answers are grounded "
    "in the platform's analytics engine.",
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def _queue(question: str) -> None:
    st.session_state.pending = question


if not st.session_state.messages:
    with st.container(key="panel-briefing"):
        theme.panel_head(
            "Briefing",
            "The analyst answers from live attrition, driver and what-if analysis rather "
            "than general knowledge. Pick a starting question or write your own below.",
            eyebrow="Start here",
        )
        for index, question in enumerate(SUGGESTIONS, start=1):
            with st.container(key=f"q{index}"):
                st.button(
                    question,
                    key=f"suggestion-{index}",
                    on_click=_queue,
                    args=(SUGGESTIONS[question],),
                )

for index, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        with st.container(key=f"ask-{index}"):
            st.markdown('<div class="wi-ask-label">You asked</div>', unsafe_allow_html=True)
            st.markdown(msg["content"])
    else:
        st.markdown('<div class="wi-answer-label">Analyst</div>', unsafe_allow_html=True)
        with st.container(key=f"answer-{index}"):
            st.markdown(msg["content"])
        if msg.get("tools"):
            st.caption("Answer grounded in live analytics.")

prompt = st.chat_input("Ask anything about your workforce…", submit_mode="disable")

pending = st.session_state.pop("pending", "")
if pending and prompt is None:
    prompt = pending

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.container(key="ask-live"):
        st.markdown('<div class="wi-ask-label">You asked</div>', unsafe_allow_html=True)
        st.markdown(prompt)
    st.markdown('<div class="wi-answer-label">Analyst</div>', unsafe_allow_html=True)
    with st.container(key="answer-live"):
        try:
            resp = api.post("/api/v1/agent/ask", {"question": prompt})
            answer = str(resp["answer"])
            tools = list(resp.get("tools_used", []))
        except api.ApiError as exc:
            if exc.status_code == 503:
                answer = (
                    "The AI analyst is not enabled in this environment yet. "
                    "The overview, employee risk and what-if simulator remain available."
                )
            else:
                answer = "The analyst is unavailable right now. Try again in a moment."
            tools = []
        st.markdown(answer)
    if tools:
        st.caption("Answer grounded in live analytics.")
    st.session_state.messages.append({"role": "assistant", "content": answer, "tools": tools})
    st.rerun()

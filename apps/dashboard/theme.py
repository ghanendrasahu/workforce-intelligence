# ruff: noqa: E501
"""Workforce Intelligence design system.

A calm, editorial layer for the dashboard: warm paper, ink typography and one
petrol accent. It is deliberately local to this app - the fleet-wide ``ui.py``
stays untouched so the other dashboards do not drift.

Usage:
    import theme
    theme.setup("Overview")
    theme.masthead("Executive overview", "Workforce intelligence", "...")
    theme.kpi_ledger([{"label": "Headcount", "value": "10,716"}])
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Literal

import streamlit as st
from ui import svg

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
PAPER = "#F4F0E6"
PAPER_DEEP = "#EAE4D5"
SURFACE = "#FFFDF8"
SURFACE_ALT = "#FAF6EC"
INK = "#15181C"
INK_SOFT = "#333A42"
MUTED = "#5C6470"
RULE = "#DDD5C5"
RULE_STRONG = "#C6BCA9"
ACCENT = "#0E4C57"
ACCENT_DEEP = "#093A43"
ACCENT_TINT = "#E4EDEE"
SUCCESS = "#1F6A4C"
SUCCESS_TINT = "#E4EFE7"
WARNING = "#8A5A0B"
WARNING_TINT = "#F4EAD5"
DANGER = "#9F3A2B"
DANGER_TINT = "#F6E3DE"

SERIF = "'Newsreader', 'Iowan Old Style', Georgia, 'Times New Roman', serif"
SANS = "'IBM Plex Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=IBM+Plex+Sans:wght@400;500;600&"
    "family=Newsreader:opsz,wght@6..72,400..600&display=swap');"
)

CHART_COLORS = [ACCENT, "#5B7C87", "#B08D57", DANGER, SUCCESS, "#8C8577"]

_TONES = {
    "neutral": (MUTED, RULE, SURFACE_ALT),
    "accent": (ACCENT, "#BFD3D5", ACCENT_TINT),
    "success": (SUCCESS, "#BFD5C8", SUCCESS_TINT),
    "warning": (WARNING, "#DFC99F", WARNING_TINT),
    "danger": (DANGER, "#E3BDB4", DANGER_TINT),
}

_ROOT = f"""
:root {{
  --wi-paper: {PAPER};
  --wi-paper-deep: {PAPER_DEEP};
  --wi-surface: {SURFACE};
  --wi-surface-alt: {SURFACE_ALT};
  --wi-ink: {INK};
  --wi-ink-soft: {INK_SOFT};
  --wi-muted: {MUTED};
  --wi-rule: {RULE};
  --wi-rule-strong: {RULE_STRONG};
  --wi-accent: {ACCENT};
  --wi-accent-deep: {ACCENT_DEEP};
  --wi-accent-tint: {ACCENT_TINT};
  --wi-success: {SUCCESS};
  --wi-success-tint: {SUCCESS_TINT};
  --wi-warning: {WARNING};
  --wi-warning-tint: {WARNING_TINT};
  --wi-danger: {DANGER};
  --wi-danger-tint: {DANGER_TINT};
  --wi-serif: {SERIF};
  --wi-sans: {SANS};
  --wi-radius: 3px;
  --wi-radius-lg: 4px;
}}
"""

_CSS = """
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--wi-paper) !important;
  color: var(--wi-ink);
  font-family: var(--wi-sans);
  -webkit-font-smoothing: antialiased;
}
[data-testid="stHeader"] {
  background: transparent !important;
  height: 40px !important;
  min-height: 40px !important;
}
[data-testid="stDecoration"], [data-testid="stStatusWidget"], #MainMenu, footer,
.stDeployButton, [data-testid="stDeployButton"], [data-testid="stAppDeployButton"],
[data-testid="stAppIframeResizerAnchor"] {
  display: none !important;
}
[data-testid="stToolbar"] {
  background: transparent !important;
  padding: 0 !important;
  position: fixed !important;
  top: .35rem; right: .5rem;
  width: auto !important; height: auto !important;
  z-index: 1000;
}
[data-testid="stToolbar"] [data-testid="stActionButton"],
[data-testid="stToolbar"] [data-testid="stMainMenuButton"],
[data-testid="stToolbar"] [data-testid="stDeployButton"] { display: none !important; }
[data-testid="stExpandSidebarButton"] {
  border: 1px solid var(--wi-rule) !important;
  background: var(--wi-surface) !important;
  border-radius: var(--wi-radius) !important;
  color: var(--wi-ink) !important;
  position: fixed !important;
  top: .4rem !important;
  right: .6rem !important;
  left: auto !important;
  min-width: 44px !important; min-height: 44px !important;
  display: inline-flex !important;
  align-items: center !important; justify-content: center !important;
  padding: 0 !important;
  z-index: 1001;
}
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1180px !important;
  padding: 1.9rem 2.4rem 4.5rem !important;
}

/* ---------- type ---------- */
h1, h2, h3, h4, h5, h6 {
  font-family: var(--wi-serif);
  color: var(--wi-ink);
  letter-spacing: -0.012em;
  font-weight: 500;
}
p, li, label, .stMarkdown, [data-testid="stMarkdownContainer"] p {
  font-family: var(--wi-sans);
  font-size: 14.5px;
  line-height: 1.62;
  color: var(--wi-ink-soft);
}
[data-testid="stMarkdownContainer"] p { margin-bottom: .55rem; }
[data-testid="stHeading"] h1, [data-testid="stMarkdownContainer"] h1 { font-size: 38px !important; }
[data-testid="stHeading"] h2, [data-testid="stMarkdownContainer"] h2 { font-size: 24px !important; font-weight: 500 !important; }
[data-testid="stHeading"] h3, [data-testid="stMarkdownContainer"] h3 { font-size: 19px !important; font-weight: 500 !important; }
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] {
  font-size: 12.5px !important;
  color: var(--wi-muted) !important;
  line-height: 1.5 !important;
}
a { color: var(--wi-accent); text-decoration: none; }
a:hover { text-decoration: underline; text-underline-offset: 2px; }
strong { font-weight: 600; }
hr { border-color: var(--wi-rule) !important; }
code {
  background: var(--wi-surface-alt); color: var(--wi-ink);
  border: 1px solid var(--wi-rule); border-radius: 2px;
  padding: .05rem .3rem; font-size: .86em;
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--wi-surface) !important;
  border-right: 1px solid var(--wi-rule);
  min-width: 272px !important;
  max-width: 272px !important;
}
[data-testid="stSidebarContent"] {
  padding: 0 1.1rem 1.4rem !important;
}
[data-testid="stSidebarHeader"] {
  height: 46px !important;
  min-height: 46px !important;
  padding: 0 !important;
}
[data-testid="stSidebarCollapseButton"] button { color: var(--wi-muted) !important; }
[data-testid="stSidebarCollapseButton"] button:hover { color: var(--wi-ink) !important; }
[data-testid="stSidebarResizeHandle"] { background: var(--wi-rule) !important; }
[data-testid="stSidebarUserContent"] {
  padding: 0 !important;
  display: flex;
  flex-direction: column;
  min-height: calc(100vh - 130px);
}
[data-testid="stSidebarUserContent"] .stMarkdown p { font-size: 13px; }

.wi-brand {
  display: flex; align-items: center; gap: .7rem;
  padding: .2rem 0 1.1rem;
  border-bottom: 1px solid var(--wi-rule);
  margin-bottom: 1.1rem;
}
.wi-mark {
  width: 32px; height: 32px; flex: 0 0 auto;
  display: inline-flex; align-items: center; justify-content: center;
  background: var(--wi-ink); color: var(--wi-paper); border-radius: 2px;
}
.wi-brand-name {
  font-family: var(--wi-serif); font-size: 17px; line-height: 1.05;
  color: var(--wi-ink); font-weight: 500; letter-spacing: -.01em;
}
.wi-brand-sub {
  font-size: 9.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--wi-muted); margin-top: 3px;
}

.wi-nav-label {
  font-size: 9.5px; letter-spacing: .17em; text-transform: uppercase;
  color: var(--wi-muted); padding: 0 .55rem .45rem;
}
[data-testid="stPageLink"] { margin: 0 0 1px; }
[data-testid="stPageLink-NavLink"] {
  padding: .44rem .55rem !important;
  border-radius: 2px !important;
  border-left: 2px solid transparent;
  min-height: 36px;
  background: transparent !important;
}
[data-testid="stPageLink-NavLink"]:hover {
  background: var(--wi-surface-alt) !important;
  text-decoration: none !important;
}
[data-testid="stPageLink-NavLink"]:focus-visible {
  outline: 2px solid var(--wi-accent) !important;
  outline-offset: -2px;
}
[data-testid="stPageLink-NavLink"] > span {
  font-family: var(--wi-sans); font-size: 13.5px; color: var(--wi-ink-soft);
  letter-spacing: -.005em;
}
[data-testid="stPageLink-NavLink"]:has(strong) {
  background: var(--wi-accent-tint) !important;
  border-left-color: var(--wi-accent) !important;
}
[data-testid="stPageLink-NavLink"]:has(strong) > span,
[data-testid="stPageLink-NavLink"] strong { color: var(--wi-ink) !important; font-weight: 600; }
[data-testid="stPageLink-NavLink"] svg, [data-testid="stPageLink-NavLink"] span[role="img"] { display: none !important; }
.st-key-nav-1 [data-testid="stPageLink-NavLink"]::before { content: "01"; }
.st-key-nav-2 [data-testid="stPageLink-NavLink"]::before { content: "02"; }
.st-key-nav-3 [data-testid="stPageLink-NavLink"]::before { content: "03"; }
.st-key-nav-4 [data-testid="stPageLink-NavLink"]::before { content: "04"; }
.st-key-nav-5 [data-testid="stPageLink-NavLink"]::before { content: "05"; }
.st-key-nav-6 [data-testid="stPageLink-NavLink"]::before { content: "06"; }
[data-testid="stPageLink-NavLink"]::before {
  font-family: var(--wi-sans); font-size: 10px; font-variant-numeric: tabular-nums;
  color: var(--wi-muted); width: 20px; flex: 0 0 20px; letter-spacing: .06em;
}
[data-testid="stPageLink-NavLink"] > span { flex: 1 1 auto; }

[class*="st-key-sidefooter"] { margin-top: auto; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
  display: flex; flex-direction: column; min-height: calc(100vh - 120px);
}
[data-testid="stSidebarUserContent"] [data-testid="stLayoutWrapper"]:has(.st-key-sidefooter) {
  margin-top: auto;
}
.wi-side-block {
  border-top: 1px solid var(--wi-rule);
  padding-top: .9rem;
}
.wi-side-label {
  font-size: 9.5px; letter-spacing: .17em; text-transform: uppercase;
  color: var(--wi-muted); margin-bottom: .55rem;
}
.wi-side-row {
  display: flex; align-items: center; gap: .45rem;
  font-size: 12px; color: var(--wi-ink-soft); line-height: 1.6;
}
.wi-side-row + .wi-side-row { margin-top: .15rem; }
.wi-side-row.is-muted { color: var(--wi-muted); }
.wi-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--wi-muted); flex: 0 0 auto; }
.wi-dot.ok { background: var(--wi-success); }
.wi-dot.warn { background: var(--wi-warning); }
.wi-dot.bad { background: var(--wi-danger); }

/* ---------- masthead ---------- */
.wi-masthead {
  border-bottom: 1px solid var(--wi-rule);
  padding-bottom: 1.35rem;
  margin-bottom: 1.7rem;
}
.wi-masthead-top {
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  margin-bottom: .85rem;
}
.wi-eyebrow {
  font-size: 10px; font-weight: 600; letter-spacing: .18em; text-transform: uppercase;
  color: var(--wi-muted);
}
.wi-status {
  display: inline-flex; align-items: center; gap: .45rem;
  font-size: 10.5px; letter-spacing: .1em; text-transform: uppercase;
  color: var(--wi-muted); white-space: nowrap;
}
.wi-title {
  font-family: var(--wi-serif) !important;
  font-size: 46px !important; line-height: 1.02 !important;
  font-weight: 500 !important; letter-spacing: -.018em !important;
  margin: 0 !important; color: var(--wi-ink);
}
.wi-standfirst {
  font-size: 15.5px !important; line-height: 1.55 !important;
  color: var(--wi-muted) !important; max-width: 66ch; margin: .7rem 0 0 !important;
}
.wi-masthead-meta {
  display: flex; flex-wrap: wrap; gap: .3rem 1.4rem;
  margin-top: 1rem; font-size: 11.5px; color: var(--wi-muted);
}
.wi-masthead-meta span strong { color: var(--wi-ink-soft); font-weight: 500; }

/* ---------- kpi ledger ---------- */
.wi-ledger {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  border-top: 1.5px solid var(--wi-ink);
  border-bottom: 1px solid var(--wi-rule);
  margin: .2rem 0 1.9rem;
}
.wi-ledger-cell { padding: 1rem 1.15rem 1.05rem; border-left: 1px solid var(--wi-rule); }
.wi-ledger-cell:first-child { border-left: 0; padding-left: 0; }
.wi-ledger-label {
  font-size: 9.5px; letter-spacing: .13em; text-transform: uppercase;
  color: var(--wi-muted); margin-bottom: .45rem;
}
.wi-ledger-value {
  font-family: var(--wi-serif); font-size: 37px; line-height: 1;
  font-weight: 500; letter-spacing: -.02em; color: var(--wi-ink);
  font-variant-numeric: tabular-nums;
}
.wi-ledger-value small { font-size: 15px; font-family: var(--wi-sans); color: var(--wi-muted); letter-spacing: 0; }
.wi-ledger-delta {
  display: inline-flex; align-items: center; gap: .2rem;
  font-size: 11.5px; font-weight: 600; margin-top: .45rem;
  font-variant-numeric: tabular-nums;
}
.wi-ledger-delta.good { color: var(--wi-success); }
.wi-ledger-delta.bad { color: var(--wi-danger); }
.wi-ledger-delta.neutral { color: var(--wi-muted); }
.wi-ledger-caption { font-size: 11.5px; color: var(--wi-muted); margin-top: .35rem; line-height: 1.45; }

/* ---------- section ---------- */
.wi-section { margin: 2.1rem 0 .95rem; }
.wi-section-eyebrow {
  font-size: 9.5px; letter-spacing: .17em; text-transform: uppercase;
  color: var(--wi-muted); margin-bottom: .3rem;
}
.wi-section h2 {
  font-family: var(--wi-serif) !important; font-size: 25px !important;
  font-weight: 500 !important; margin: 0 !important; letter-spacing: -.012em;
}
.wi-section p { font-size: 13px !important; color: var(--wi-muted); margin: .25rem 0 0 !important; }
.wi-rule { border-top: 1px solid var(--wi-rule); margin: 1.9rem 0 1.1rem; }

/* ---------- panels ---------- */
[class*="st-key-panel-"] {
  background: var(--wi-surface);
  border: 1px solid var(--wi-rule) !important;
  border-radius: var(--wi-radius-lg) !important;
  padding: 1.15rem 1.25rem 1.1rem !important;
  box-shadow: none !important;
}
.wi-panel-head { margin-bottom: .55rem; }
.wi-panel-title {
  font-family: var(--wi-serif); font-size: 20px; line-height: 1.2;
  color: var(--wi-ink); font-weight: 500; margin: 0;
}
.wi-panel-note {
  font-size: 12px; color: var(--wi-muted); margin: .3rem 0 0;
  line-height: 1.5; max-width: 58ch;
}
.wi-panel-eyebrow {
  font-size: 9.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--wi-muted); margin-bottom: .3rem;
}
[class*="st-key-panel-bundle"] [data-testid="stCaptionContainer"] {
  margin-top: 1rem; padding-top: .7rem; border-top: 1px solid var(--wi-rule);
}
[class*="st-key-panel-target"] .stButton,
[class*="st-key-panel-filters"] .stButton { margin-top: .7rem; }
[data-testid="stVerticalBlock"] { gap: .55rem; }

/* ---------- tables ---------- */
.wi-table-wrap { overflow-x: auto; margin: .35rem -.2rem 0; }
.wi-table {
  width: 100%; border-collapse: collapse;
  font-family: var(--wi-sans); font-size: 12.5px; color: var(--wi-ink-soft);
}
.wi-table th {
  font-size: 9.5px; letter-spacing: .1em; text-transform: uppercase;
  color: var(--wi-muted); font-weight: 600; text-align: left;
  padding: .3rem .55rem .45rem; border-bottom: 1px solid var(--wi-rule-strong);
  white-space: nowrap;
}
.wi-table td {
  padding: .5rem .55rem; border-bottom: 1px solid var(--wi-rule);
  vertical-align: middle; white-space: nowrap;
}
.wi-table tr:last-child td { border-bottom: 0; }
.wi-table tbody tr:hover td { background: var(--wi-surface-alt); }
.wi-table .num { text-align: right; font-variant-numeric: tabular-nums; }
.wi-table .strong { font-weight: 600; color: var(--wi-ink); }
.wi-table .muted { color: var(--wi-muted); }
.wi-table .first { padding-left: 0; }
.wi-table .last { padding-right: 0; }
@media (max-width: 640px) { .wi-table .hide-sm { display: none; } }
.wi-cell-bar { display: flex; align-items: center; gap: .5rem; justify-content: flex-end; }
.wi-cell-bar .track { width: 52px; height: 4px; background: var(--wi-paper-deep); flex: 0 0 auto; display: block; }
.wi-cell-bar .fill { height: 100%; display: block; background: var(--wi-accent); }

/* ---------- bars ---------- */
.wi-bars { display: flex; flex-direction: column; }
.wi-bar-row {
  display: grid; grid-template-columns: minmax(0, 1fr) 78px;
  gap: .9rem; align-items: center;
  padding: .53rem 0; border-bottom: 1px solid var(--wi-rule);
}
.wi-bar-row:last-child { border-bottom: 0; }
.wi-bar-label {
  font-size: 12.5px; color: var(--wi-ink-soft); line-height: 1.35;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.wi-bar-sub { font-size: 10.5px; color: var(--wi-muted); margin-top: 1px; }
.wi-bar-track { height: 4px; background: var(--wi-paper-deep); margin-top: 5px; }
.wi-bar-fill { height: 100%; }
.wi-bar-value {
  text-align: right; font-size: 12px; font-variant-numeric: tabular-nums;
  color: var(--wi-ink); font-weight: 500;
}

/* ---------- chips ---------- */
.wi-chip {
  display: inline-flex; align-items: center; gap: .3rem;
  font-size: 9.5px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase;
  border: 1px solid; border-radius: 2px; padding: .16rem .42rem;
  white-space: nowrap; line-height: 1.5;
}
.wi-chip.neutral { color: var(--wi-muted); border-color: var(--wi-rule-strong); background: var(--wi-surface-alt); }
.wi-chip.accent { color: var(--wi-accent); border-color: #BFD3D5; background: var(--wi-accent-tint); }
.wi-chip.success { color: var(--wi-success); border-color: #BFD5C8; background: var(--wi-success-tint); }
.wi-chip.warning { color: var(--wi-warning); border-color: #DFC99F; background: var(--wi-warning-tint); }
.wi-chip.danger { color: var(--wi-danger); border-color: #E3BDB4; background: var(--wi-danger-tint); }

/* ---------- figures ---------- */
.wi-figure {
  font-family: var(--wi-serif); font-size: 46px; line-height: .98;
  letter-spacing: -.025em; color: var(--wi-ink); font-variant-numeric: tabular-nums;
}
.wi-figure span { font-family: var(--wi-sans); font-size: 15px; color: var(--wi-muted); letter-spacing: 0; }
.wi-figure-label {
  font-size: 9.5px; letter-spacing: .14em; text-transform: uppercase;
  color: var(--wi-muted); margin-bottom: .45rem;
}
.wi-figure-note { font-size: 11.5px; color: var(--wi-muted); margin-top: .45rem; }
.wi-figure-row { display: flex; align-items: flex-end; gap: 1.6rem; flex-wrap: wrap; }
.wi-figure-cell { flex: 1 1 130px; }
.wi-arrow {
  font-family: var(--wi-sans); font-size: 18px; color: var(--wi-muted);
  padding-bottom: 26px; align-self: flex-end;
}

/* ---------- record header ---------- */
.wi-record {
  display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(180px, auto);
  gap: 2rem; align-items: start;
  border-top: 1.5px solid var(--wi-ink);
  border-bottom: 1px solid var(--wi-rule);
  padding: 1.05rem 0 1.15rem; margin: .2rem 0 1.6rem;
}
.wi-record-id {
  font-family: var(--wi-serif); font-size: 40px; line-height: 1;
  font-weight: 500; letter-spacing: -.02em; color: var(--wi-ink); margin: 0;
  font-variant-numeric: tabular-nums;
}
.wi-record-meta {
  display: flex; flex-wrap: wrap; gap: .15rem .55rem;
  font-size: 12.5px; color: var(--wi-muted); margin-top: .5rem;
}
.wi-record-meta span + span::before { content: "·"; margin-right: .55rem; color: var(--wi-rule-strong); }
.wi-record-right { text-align: right; }
.wi-record-right .wi-figure { font-size: 54px; }
.wi-record-chips { display: flex; gap: .4rem; justify-content: flex-end; margin-top: .55rem; flex-wrap: wrap; }
.wi-meter { height: 6px; background: var(--wi-paper-deep); margin: .35rem 0 0; position: relative; }
.wi-meter-fill { height: 100%; }
.wi-meter-label { font-size: 11.5px; color: var(--wi-muted); margin: .85rem 0 .4rem; }
.wi-meter-scale {
  display: flex; justify-content: space-between; gap: 1rem;
  font-size: 10.5px; color: var(--wi-muted); margin-top: .3rem;
}
.wi-meter-note { font-size: 11.5px; color: var(--wi-muted); margin-top: .5rem; }

/* ---------- comparison bars ---------- */
.wi-compare { margin: .35rem 0 .2rem; }
.wi-compare-row {
  display: grid; grid-template-columns: 52px minmax(0, 1fr) 58px;
  gap: .7rem; align-items: center; padding: .3rem 0;
}
.wi-compare-label {
  font-size: 9.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--wi-muted);
}
.wi-compare-track { height: 8px; background: var(--wi-paper-deep); display: block; }
.wi-compare-fill { height: 100%; display: block; }
.wi-compare-value {
  font-size: 12px; text-align: right; font-variant-numeric: tabular-nums;
  color: var(--wi-ink); font-weight: 500;
}
.wi-compare-caption { font-size: 11.5px; color: var(--wi-muted); margin-top: .45rem; }

/* ---------- review quotes ---------- */
.wi-quote { padding: .85rem 0; border-bottom: 1px solid var(--wi-rule); }
.wi-quote:first-child { padding-top: .15rem; }
.wi-quote:last-child { border-bottom: 0; padding-bottom: 0; }
.wi-quote-head {
  display: flex; align-items: center; justify-content: space-between;
  gap: .6rem; margin-bottom: .3rem;
}
.wi-quote-date {
  font-size: 10px; letter-spacing: .12em; text-transform: uppercase; color: var(--wi-muted);
}
.wi-quote-text {
  font-family: var(--wi-serif); font-size: 15px; line-height: 1.55;
  color: var(--wi-ink-soft); margin: 0;
}
.wi-quote-foot { font-size: 10.5px; color: var(--wi-muted); margin-top: .35rem; font-variant-numeric: tabular-nums; }

/* ---------- notes + states ---------- */
.wi-note {
  font-size: 11.5px; line-height: 1.55; color: var(--wi-muted);
  border-top: 1px solid var(--wi-rule); padding-top: .8rem; margin-top: 1.9rem;
}
.wi-empty {
  border: 1px solid var(--wi-rule); background: var(--wi-surface);
  padding: 2.4rem 1.6rem; text-align: center; border-radius: var(--wi-radius-lg);
}
.wi-empty-icon {
  display: inline-flex; align-items: center; justify-content: center;
  width: 34px; height: 34px; border-radius: 2px; margin-bottom: .8rem;
  background: var(--wi-ink); color: var(--wi-paper);
}
.wi-empty-title {
  font-family: var(--wi-serif); font-size: 19px; font-weight: 500;
  color: var(--wi-ink); margin-bottom: .25rem;
}
.wi-empty-body { font-size: 13px; color: var(--wi-muted); max-width: 52ch; margin: 0 auto; line-height: 1.6; }
.wi-empty-hint { font-size: 11.5px; color: var(--wi-muted); margin-top: .5rem; }
.wi-error {
  display: flex; gap: .85rem; align-items: flex-start;
  padding: .95rem 1.05rem; border-radius: var(--wi-radius-lg);
  background: var(--wi-danger-tint); border: 1px solid #E3BDB4;
}
.wi-error-icon { color: var(--wi-danger); flex: 0 0 auto; margin-top: 1px; }
.wi-error-title { font-family: var(--wi-serif); font-size: 16px; color: var(--wi-ink); margin: 0 0 .1rem; font-weight: 500; }
.wi-error-body { font-size: 12.5px; color: var(--wi-ink-soft); line-height: 1.55; margin: 0; }
.wi-error-hint { font-size: 11.5px; color: var(--wi-muted); margin: .3rem 0 0; }

/* ---------- buttons ---------- */
.stButton > button, [data-testid="stBaseButton-secondary"] {
  background: transparent !important;
  color: var(--wi-ink) !important;
  border: 1px solid var(--wi-rule-strong) !important;
  border-radius: var(--wi-radius) !important;
  padding: .5rem 1rem !important;
  font-family: var(--wi-sans) !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  min-height: 38px;
  transition: background .15s ease, border-color .15s ease, color .15s ease;
  box-shadow: none !important;
}
.stButton > button:hover, [data-testid="stBaseButton-secondary"]:hover {
  background: var(--wi-surface-alt) !important;
  border-color: var(--wi-ink-soft) !important;
  color: var(--wi-ink) !important;
}
.stButton > button:active { transform: none; }
.stButton > button:focus-visible,
[data-testid="stBaseButton-secondary"]:focus-visible {
  outline: 2px solid var(--wi-accent) !important;
  outline-offset: 2px !important;
  box-shadow: none !important;
}
.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
  background: var(--wi-accent) !important;
  border: 1px solid var(--wi-accent) !important;
  color: #FFFDF8 !important;
  font-weight: 500 !important;
  letter-spacing: .01em;
}
.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: var(--wi-accent-deep) !important;
  border-color: var(--wi-accent-deep) !important;
  color: #FFFFFF !important;
}
.stButton > button p, [data-testid="stBaseButton-secondary"] p { color: inherit !important; }
.stButton > button[kind="primary"] p,
[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primaryFormSubmit"] p { color: #FFFDF8 !important; }
.stButton > button:disabled { opacity: .45 !important; cursor: not-allowed; }
[data-testid="stFormSubmitButton"] button { width: auto !important; }

/* ---------- inputs ---------- */
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stDateInput"] [data-baseweb="input"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stTextInput"] .react-aria-TextField > div,
[data-testid="stNumberInput"] .react-aria-TextField > div,
[data-testid="stTextArea"] .react-aria-TextField > div,
[data-testid="stSelectbox"] [role="group"] {
  background: var(--wi-surface) !important;
  border: 1px solid var(--wi-rule-strong) !important;
  border-radius: var(--wi-radius) !important;
  box-shadow: none !important;
  min-height: 40px;
}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] [role="combobox"] {
  background: transparent !important; border: 0 !important;
  color: var(--wi-ink) !important; font-size: 13.5px !important;
  font-family: var(--wi-sans) !important; box-shadow: none !important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stSelectbox"] input::placeholder { color: #8A9099 !important; }
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
[data-testid="stTextInput"] .react-aria-TextField > div:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within {
  border-color: var(--wi-accent) !important;
  box-shadow: 0 0 0 3px rgba(14,76,87,.12) !important;
}
[data-testid="stSelectbox"] button { color: var(--wi-muted) !important; background: transparent !important; }
[data-testid="stWidgetLabel"] p, label p {
  font-size: 11px !important; font-weight: 600 !important;
  letter-spacing: .08em !important; text-transform: uppercase !important;
  color: var(--wi-muted) !important;
}
[data-testid="stNumberInput"] [data-baseweb="base-input"] {
  background: transparent !important; border-color: transparent !important; box-shadow: none !important;
}
[role="listbox"] {
  background: var(--wi-surface) !important; border: 1px solid var(--wi-rule-strong) !important;
  border-radius: var(--wi-radius) !important;
}
[role="option"] { color: var(--wi-ink) !important; font-size: 13px !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: var(--wi-surface-alt) !important; }

/* ---------- segmented control + tabs ---------- */
[data-testid="stButtonGroup"] {
  gap: 0 !important; border-bottom: 1px solid var(--wi-rule);
  margin: 0 0 1.4rem; flex-wrap: wrap;
}
[data-testid="stButtonGroup"] button[role="radio"],
button[kind="segmented_control"], button[data-variant="segmented_control"] {
  background: transparent !important;
  border: 0 !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  color: var(--wi-muted) !important;
  font-size: 12px !important; font-weight: 500 !important;
  letter-spacing: .06em; text-transform: uppercase;
  padding: .45rem .9rem !important;
  min-height: 34px;
  margin: 0 !important;
}
[data-testid="stButtonGroup"] button[role="radio"]:hover,
button[kind="segmented_control"]:hover, button[data-variant="segmented_control"]:hover {
  color: var(--wi-ink) !important; background: var(--wi-surface-alt) !important;
}
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"],
button[kind="segmented_controlActive"], button[data-variant="segmented_control"][data-selected] {
  color: var(--wi-ink) !important;
  border-bottom-color: var(--wi-accent) !important;
  background: transparent !important;
  font-weight: 600 !important;
}
[data-testid="stButtonGroup"] button[role="radio"] span[role="img"] { display: none !important; }
[data-baseweb="tab-list"] { gap: .2rem; border-bottom: 1px solid var(--wi-rule); }
button[data-baseweb="tab"] {
  color: var(--wi-muted) !important; font-size: 12px !important; font-weight: 500 !important;
  letter-spacing: .06em; text-transform: uppercase; padding: .5rem .8rem !important;
  background: transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] { color: var(--wi-ink) !important; }
[data-baseweb="tab-highlight"] { background: var(--wi-accent) !important; height: 2px !important; }
[data-baseweb="tab-border"] { background: var(--wi-rule) !important; }

/* ---------- slider / toggle ---------- */
[data-testid="stSlider"] [role="slider"] { background: var(--wi-accent) !important; border-color: var(--wi-surface) !important; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] p {
  color: var(--wi-ink) !important; font-size: 12px !important; font-weight: 600 !important;
}
[data-testid="stSlider"] [data-testid="stSliderTickBar"] p {
  color: var(--wi-muted) !important; font-size: 10.5px !important;
}
[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
[data-testid="stSlider"] [data-testid="stSliderTickBarMax"] { color: var(--wi-muted) !important; }
[data-testid="stCheckbox"] label p, [data-testid="stToggle"] label p {
  text-transform: none !important; letter-spacing: 0 !important;
  font-size: 13px !important; font-weight: 400 !important; color: var(--wi-ink-soft) !important;
}

/* ---------- charts + dataframes ---------- */
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { margin-top: .1rem; }
[data-testid="stDataFrame"] {
  border: 1px solid var(--wi-rule) !important;
  border-radius: var(--wi-radius) !important;
  overflow: hidden;
}
[data-testid="stDataFrame"] [data-testid="stElementToolbar"] { display: none !important; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] {
  background: transparent !important;
  border: 0 !important;
  border-radius: 0 !important;
  padding: 0 !important;
  gap: 0 !important;
}
[data-testid="stChatMessage"] [data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessage"] [data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessage"] > div:first-child {
  display: none !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { font-size: 14px; }
[class*="st-key-ask-"] {
  border-left: 2px solid var(--wi-accent);
  padding: .15rem 0 .15rem .9rem;
  margin: 1.2rem 0 .2rem;
}
[class*="st-key-answer-"] { padding: .1rem 0 .2rem 1.05rem; margin-bottom: .5rem; }
[class*="st-key-answer-"] [data-testid="stMarkdownContainer"] p { font-size: 14px; line-height: 1.66; }
.wi-ask-label {
  font-size: 9.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--wi-muted); margin-bottom: .1rem;
}
.wi-answer-label {
  font-size: 9.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--wi-accent); margin: .4rem 0 .2rem 1.05rem;
}
[class*="st-key-q"] [data-testid="stElementContainer"] { width: 100% !important; }
[class*="st-key-q"] .stButton { width: 100% !important; }
[class*="st-key-q"] .stButton > button {
  width: 100% !important; justify-content: flex-start !important;
  text-align: left !important; border: 0 !important;
  border-bottom: 1px solid var(--wi-rule) !important;
  border-radius: 0 !important; padding: .62rem 2.3rem .62rem .15rem !important;
  position: relative;
  font-size: 13.5px !important; font-weight: 400 !important;
  color: var(--wi-ink-soft) !important; min-height: 44px;
}
[class*="st-key-q"] .stButton > button > div,
[class*="st-key-q"] .stButton > button > div > span {
  width: 100% !important; justify-content: flex-start !important;
}
[class*="st-key-q"] .stButton > button p { margin: 0 !important; }
[class*="st-key-q"] .stButton > button::after {
  content: ""; position: absolute; right: .95rem; top: 50%;
  width: 15px; height: 15px; margin: 0; padding: 0;
  transform: translateY(-50%);
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' fill='none' stroke='%235C6470' stroke-width='1.35' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M2.5 8h11M9.5 4l4 4-4 4'/%3E%3C/svg%3E") no-repeat center / 15px 15px;
}
[class*="st-key-q"] .stButton > button:hover {
  color: var(--wi-ink) !important; background: var(--wi-surface-alt) !important;
  padding-left: .45rem !important;
}
[class*="st-key-q"] .stButton > button div[data-testid="stMarkdownContainer"] {
  text-align: left !important; width: 100%;
}
[class*="st-key-q"] .stButton > button div[data-testid="stMarkdownContainer"] p {
  text-align: left !important; font-size: 13.5px !important;
}
[data-testid="stChatInput"] {
  background: var(--wi-surface) !important;
  border: 1px solid var(--wi-rule-strong) !important;
  border-radius: var(--wi-radius) !important;
  min-height: 52px;
}
[data-testid="stChatInput"] textarea {
  color: var(--wi-ink) !important; font-family: var(--wi-sans) !important;
  font-size: 14px !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #8A9099 !important; }
[data-testid="stChatInput"]:focus-within {
  border-color: var(--wi-accent) !important;
  box-shadow: 0 0 0 3px rgba(14,76,87,.12) !important;
}
[data-testid="stChatInput"] button { color: var(--wi-accent) !important; background: transparent !important; }
[data-testid="stChatInput"] button:hover { background: var(--wi-accent-tint) !important; }
[data-testid="stChatInputSubmitButton"] { background: transparent !important; }
[data-testid="stBottomBlockContainer"] { background: var(--wi-paper) !important; }

/* ---------- misc widgets ---------- */
[data-testid="stExpander"] details {
  background: var(--wi-surface) !important;
  border: 1px solid var(--wi-rule) !important;
  border-radius: var(--wi-radius) !important;
}
[data-testid="stExpander"] summary { font-size: 13px !important; font-weight: 500 !important; color: var(--wi-ink) !important; }
[data-testid="stAlert"] {
  border-radius: var(--wi-radius) !important;
  border: 1px solid var(--wi-rule) !important;
  background: var(--wi-surface) !important;
}
[data-testid="stAlert"] p { font-size: 13px !important; }
[data-testid="stProgress"] > div { background: var(--wi-paper-deep) !important; }
[data-testid="stProgress"] > div > div { background: var(--wi-accent) !important; }
[data-testid="stForm"] {
  background: var(--wi-surface) !important;
  border: 1px solid var(--wi-rule) !important;
  border-radius: var(--wi-radius-lg) !important;
  padding: 1.2rem 1.3rem !important;
}
[data-testid="stSpinner"] p { font-size: 12.5px !important; color: var(--wi-muted) !important; }
[data-testid="stPageLink"] a {
  font-weight: 500 !important; color: var(--wi-accent) !important; font-size: 13px !important;
}
[data-testid="stPageLink"] a:hover { text-decoration: underline !important; text-underline-offset: 3px; }
[data-testid="stMain"] [data-testid="stPageLink"] { margin-top: .75rem; }
[data-testid="stMain"] [data-testid="stPageLink"] a {
  display: inline-flex; align-items: center; gap: .55rem;
  padding: .1rem 0 .3rem !important;
  border-bottom: 1px solid var(--wi-rule-strong);
  text-decoration: none !important;
  font-size: 12.5px !important; letter-spacing: .02em;
}
[data-testid="stMain"] [data-testid="stPageLink"] a p { font-size: 12.5px !important; }
[data-testid="stMain"] [data-testid="stPageLink"] a::after {
  content: ""; width: 13px; height: 13px; flex: none;
  background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' fill='none' stroke='%230E4C57' stroke-width='1.35' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M2.5 8h11M9.5 4l4 4-4 4'/%3E%3C/svg%3E") no-repeat center / 13px 13px;
  transition: transform .18s ease;
}
[data-testid="stMain"] [data-testid="stPageLink"] a:hover {
  text-decoration: none !important; border-bottom-color: var(--wi-accent);
}
[data-testid="stMain"] [data-testid="stPageLink"] a:hover::after { transform: translateX(2px); }
[data-testid="stMain"] [data-testid="stPageLink"] a:focus-visible {
  outline: 2px solid var(--wi-accent) !important; outline-offset: 3px;
}
.stButton > button, [data-testid="stPageLink-NavLink"],
[data-testid="stExpandSidebarButton"] { touch-action: manipulation; }
.wi-title, .wi-section h2 { text-wrap: balance; }

/* ---------- responsive ---------- */
@media (max-width: 1024px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1.5rem 1.5rem 3.5rem !important; }
  .wi-title { font-size: 38px !important; }
}
/* Streamlit's 768px boundary keeps the collapsed rail's width reserved; make
   the sidebar an overlay there so the page uses the full tablet width. */
@media (min-width: 768px) and (max-width: 768px) {
  [data-testid="stSidebar"] {
    position: fixed !important;
    top: 0; left: 0; height: 100vh;
    z-index: 1001;
  }
}
@media (max-width: 900px) {
  .wi-title { font-size: 33px !important; }
  .wi-ledger { grid-template-columns: 1fr 1fr; }
  .wi-ledger-cell { border-left: 1px solid var(--wi-rule); padding-left: 1rem; }
  .wi-ledger-cell:nth-child(odd) { border-left: 0; padding-left: 0; }
  .wi-ledger-cell:nth-child(n+3) { border-top: 1px solid var(--wi-rule); }
  [data-testid="stHorizontalBlock"] { flex-direction: column !important; gap: .9rem !important; }
  [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }
  .wi-figure { font-size: 38px; }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1.2rem 1rem 3rem !important; }
  .wi-title { font-size: 29px !important; }
  .wi-standfirst { font-size: 14.5px !important; }
  .wi-masthead-top .wi-status { display: none !important; }
  [data-testid="stPageLink-NavLink"] { min-height: 44px; padding: .6rem .55rem !important; }
  .wi-ledger-value { font-size: 30px; }
  .wi-masthead-top { flex-wrap: wrap; gap: .4rem; }
  .wi-masthead { padding-bottom: 1rem; margin-bottom: 1.2rem; }
  .wi-empty { padding: 1.8rem 1rem; }
  .wi-record { grid-template-columns: 1fr; gap: .9rem; }
  .wi-record-right { text-align: left; }
  .wi-record-chips { justify-content: flex-start; }
  .wi-record-right .wi-figure { font-size: 44px; }
  [class*="st-key-panel-"] { padding: .9rem .85rem !important; }
  .wi-figure-row { gap: 1rem; }
  .wi-arrow { display: none; }
  .wi-bar-row { grid-template-columns: minmax(0, 1fr) 64px; gap: .6rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; }
}
"""


# ---------------------------------------------------------------------------
# Page setup + shell
# ---------------------------------------------------------------------------
def setup(
    page_title: str,
    *,
    icon: str | Path | None = None,
    layout: Literal["centered", "wide"] = "wide",
    sidebar_state: Literal["auto", "expanded", "collapsed"] = "auto",
) -> None:
    """Configure the page and inject the design system. Call once, first."""
    icon_value: str | None = None
    if icon is not None:
        if isinstance(icon, Path):
            icon_value = str(icon) if icon.exists() else None
        else:
            icon_value = icon
    st.set_page_config(
        page_title=page_title,
        page_icon=icon_value,
        layout=layout,
        initial_sidebar_state=sidebar_state,
    )
    st.markdown(f"<style>{FONT_IMPORT}{_ROOT}{_CSS}</style>", unsafe_allow_html=True)


def app_icon(assets_dir: Path) -> Path | None:
    for name in ("icon.png", "app_icon.png"):
        candidate = assets_dir / name
        if candidate.exists():
            return candidate
    return None


def _mark_svg() -> str:
    return (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true">'
        '<circle cx="12" cy="5.5" r="2.3"/><circle cx="5.5" cy="18.5" r="2.3"/>'
        '<circle cx="18.5" cy="18.5" r="2.3"/>'
        '<path d="M12 7.8v4.4M12 12.2 6.8 16.6M12 12.2l5.2 4.4"/>'
        "</svg>"
    )


def brand(name: str = "Workforce", sub: str = "Intelligence") -> None:
    """Product wordmark at the top of the sidebar."""
    st.markdown(
        f'<div class="wi-brand"><span class="wi-mark">{_mark_svg()}</span>'
        f'<div><div class="wi-brand-name">{escape(name)}</div>'
        f'<div class="wi-brand-sub">{escape(sub)}</div></div></div>',
        unsafe_allow_html=True,
    )


def sidebar_nav(items: Sequence[tuple[str, str]]) -> None:
    """Numbered page links. Call after ``brand`` and before the status block."""
    st.markdown('<div class="wi-nav-label">Sections</div>', unsafe_allow_html=True)
    for index, (label, path) in enumerate(items, start=1):
        with st.container(key=f"nav-{index}"):
            st.page_link(path, label=label)


def sidebar_status(health: dict | None) -> None:
    """Quiet model/status block pinned to the bottom of the sidebar."""
    if not health:
        rows = '<div class="wi-side-row"><span class="wi-dot bad"></span>Service unreachable</div>'
    else:
        ready = health.get("status") == "ok"
        tone = "ok" if ready else "warn"
        label = "Ready" if ready else "Models warming"
        model = escape(str(health.get("model_name") or "attrition model"))
        rows = (
            f'<div class="wi-side-row"><span class="wi-dot {tone}"></span>{label}'
            f'<span style="color:var(--wi-muted)">&middot; {model}</span></div>'
        )
        fingerprint = str(health.get("data_fingerprint") or "")[:8]
        if fingerprint:
            rows += (
                '<div class="wi-side-row is-muted">Snapshot '
                f'<span style="font-variant-numeric:tabular-nums">{escape(fingerprint)}</span></div>'
            )
    with st.container(key="sidefooter"):
        st.markdown(
            f'<div class="wi-side-block"><div class="wi-side-label">Data pipeline</div>{rows}</div>',
            unsafe_allow_html=True,
        )


def masthead(
    eyebrow: str,
    title: str,
    standfirst: str = "",
    *,
    status: str = "",
    status_tone: str = "ok",
    meta: Sequence[tuple[str, str]] = (),
) -> None:
    """Editorial page opener: eyebrow, serif title, standfirst, status, meta."""
    status_html = ""
    if status:
        status_html = f'<div class="wi-status"><span class="wi-dot {status_tone}"></span>{escape(status)}</div>'
    meta_html = ""
    if meta:
        meta_html = (
            '<div class="wi-masthead-meta">'
            + "".join(
                f"<span>{escape(label)} <strong>{escape(value)}</strong></span>"
                for label, value in meta
            )
            + "</div>"
        )
    standfirst_html = f'<p class="wi-standfirst">{escape(standfirst)}</p>' if standfirst else ""
    st.markdown(
        f'<div class="wi-masthead"><div class="wi-masthead-top">'
        f'<div class="wi-eyebrow">{escape(eyebrow)}</div>{status_html}</div>'
        f'<h1 class="wi-title">{escape(title)}</h1>{standfirst_html}{meta_html}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, description: str = "", *, eyebrow: str = "") -> None:
    eyebrow_html = f'<div class="wi-section-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    desc = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(
        f'<div class="wi-section">{eyebrow_html}<h2>{escape(title)}</h2>{desc}</div>',
        unsafe_allow_html=True,
    )


def rule() -> None:
    st.markdown('<div class="wi-rule"></div>', unsafe_allow_html=True)


def panel_head(title: str, note: str = "", *, eyebrow: str = "") -> None:
    """Heading for a bordered ``st.container`` panel."""
    eyebrow_html = f'<div class="wi-panel-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    note_html = f'<p class="wi-panel-note">{escape(note)}</p>' if note else ""
    st.markdown(
        f'<div class="wi-panel-head">{eyebrow_html}'
        f'<h3 class="wi-panel-title">{escape(title)}</h3>{note_html}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data display
# ---------------------------------------------------------------------------
def _delta_html(delta: float | None, suffix: str, good_direction: str | None) -> str:
    if delta is None:
        return ""
    tone = "neutral"
    if good_direction in ("up", "down") and delta != 0:
        rising = delta > 0
        tone = "good" if (rising == (good_direction == "up")) else "bad"
    if delta == 0:
        # A flat change gets a neutral marker - no arrow, because either arrow
        # would misread as a movement in one direction.
        return f'<div class="wi-ledger-delta {tone}">{delta:+.1f}{escape(suffix)}</div>'
    arrow = svg("arrow-up", 11) if delta > 0 else svg("arrow-down", 11)
    return f'<div class="wi-ledger-delta {tone}">{arrow}{delta:+.1f}{escape(suffix)}</div>'


def kpi_ledger(items: Sequence[dict]) -> None:
    """Hairline KPI strip - closer to a print ledger than a card grid.

    Each item accepts: label, value, delta, suffix, good_direction, caption, unit.
    """
    cells = []
    for item in items:
        unit = str(item.get("unit", ""))
        unit_html = f"<small>{escape(unit)}</small>" if unit else ""
        caption = str(item.get("caption", ""))
        caption_html = f'<div class="wi-ledger-caption">{escape(caption)}</div>' if caption else ""
        cells.append(
            '<div class="wi-ledger-cell">'
            f'<div class="wi-ledger-label">{escape(str(item.get("label", "")))}</div>'
            f'<div class="wi-ledger-value">{escape(str(item.get("value", "")))}{unit_html}</div>'
            f"{_delta_html(item.get('delta'), str(item.get('suffix', '')), item.get('good_direction'))}"
            f"{caption_html}</div>"
        )
    st.markdown(f'<div class="wi-ledger">{"".join(cells)}</div>', unsafe_allow_html=True)


def figure(label: str, value: str, *, unit: str = "", note: str = "") -> str:
    """Return HTML for a large serif figure (compose rows in page code)."""
    unit_html = f"<span>{escape(unit)}</span>" if unit else ""
    note_html = f'<div class="wi-figure-note">{escape(note)}</div>' if note else ""
    return (
        f'<div class="wi-figure-label">{escape(label)}</div>'
        f'<div class="wi-figure">{escape(value)}{unit_html}</div>{note_html}'
    )


def figure_row(items: Sequence[dict | str]) -> None:
    """Compose large figures in one row. Pass the string ``"arrow"`` as a separator."""
    cells = []
    for item in items:
        if item == "arrow":
            cells.append('<div class="wi-arrow">&rarr;</div>')
            continue
        if not isinstance(item, dict):
            continue
        cell = figure(
            str(item.get("label", "")),
            str(item.get("value", "")),
            unit=str(item.get("unit", "")),
            note=str(item.get("note", "")),
        )
        cells.append(f'<div class="wi-figure-cell">{cell}</div>')
    st.markdown(f'<div class="wi-figure-row">{"".join(cells)}</div>', unsafe_allow_html=True)


def bar_list(items: Sequence[dict], *, max_value: float | None = None) -> None:
    """Ranked horizontal bars with values, rendered as plain HTML.

    Items: label, value, display (optional), sub (optional), tone.
    """
    values = [abs(float(item.get("value", 0.0))) for item in items]
    ceiling = max_value or (max(values) if values else 0.0) or 1.0
    rows = []
    for item in items:
        value = abs(float(item.get("value", 0.0)))
        width = max(1.5, min(100.0, value / ceiling * 100.0))
        tone = str(item.get("tone", "accent"))
        colour = _TONES.get(tone, _TONES["accent"])[0]
        sub = str(item.get("sub", ""))
        sub_html = f'<div class="wi-bar-sub">{escape(sub)}</div>' if sub else ""
        display = str(item.get("display", f"{value:.1f}"))
        rows.append(
            '<div class="wi-bar-row"><div>'
            f'<div class="wi-bar-label">{escape(str(item.get("label", "")))}</div>{sub_html}'
            f'<div class="wi-bar-track"><div class="wi-bar-fill" '
            f'style="width:{width:.1f}%;background:{colour}"></div></div></div>'
            f'<div class="wi-bar-value">{escape(display)}</div></div>'
        )
    st.markdown(f'<div class="wi-bars">{"".join(rows)}</div>', unsafe_allow_html=True)


def table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    numeric: Sequence[int] = (),
    hide_mobile: Sequence[int] = (),
) -> None:
    """Hairline table. Cells may contain prebuilt HTML."""

    def _class(index: int) -> str:
        parts = []
        if index in numeric:
            parts.append("num")
        if index in hide_mobile:
            parts.append("hide-sm")
        return " ".join(parts)

    head = "".join(
        f'<th class="{_class(index)}">{escape(label)}</th>' for index, label in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = "".join(
            f'<td class="{_class(index)}">{cell}</td>' for index, cell in enumerate(row)
        )
        body.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div class="wi-table-wrap"><table class="wi-table"><thead><tr>{head}</tr>'
        f"</thead><tbody>{''.join(body)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def bar_cell(fraction: float, label: str, *, tone: str = "accent") -> str:
    """Bar + label cell for tables. ``fraction`` is 0-1 of the track."""
    colour = _TONES.get(tone, _TONES["accent"])[0]
    width = max(0.0, min(1.0, float(fraction))) * 100
    return (
        f'<span class="wi-cell-bar">'
        f'<span class="track"><span class="fill" style="width:{width:.0f}%;background:{colour}"></span></span>'
        f"<span>{escape(label)}</span></span>"
    )


def chip(text: str, tone: str = "neutral") -> str:
    """Inline status chip (returns HTML)."""
    return f'<span class="wi-chip {escape(tone)}">{escape(text)}</span>'


def meter(value: float, *, tone: str = "accent", label: str = "", note: str = "") -> None:
    """Slim probability meter with a label and a 0-100% scale."""
    colour = _TONES.get(tone, _TONES["accent"])[0]
    pct = max(0.0, min(1.0, float(value))) * 100
    label_html = f'<div class="wi-meter-label">{escape(label)}</div>' if label else ""
    note_html = f'<div class="wi-meter-note">{escape(note)}</div>' if note else ""
    st.markdown(
        f'{label_html}<div class="wi-meter"><div class="wi-meter-fill" '
        f'style="width:{pct:.1f}%;background:{colour}"></div></div>'
        '<div class="wi-meter-scale"><span>0%</span><span>100%</span></div>'
        f"{note_html}",
        unsafe_allow_html=True,
    )


def comparison_bars(rows: Sequence[dict], *, caption: str = "") -> None:
    """Before/after risk bars. Rows: label, value (0-1), display, tone."""
    blocks = []
    for row in rows:
        colour = _TONES.get(str(row.get("tone", "accent")), _TONES["accent"])[0]
        pct = max(0.0, min(1.0, float(row.get("value", 0.0)))) * 100
        blocks.append(
            '<div class="wi-compare-row">'
            f'<span class="wi-compare-label">{escape(str(row.get("label", "")))}</span>'
            f'<span class="wi-compare-track"><span class="wi-compare-fill" '
            f'style="width:{pct:.1f}%;background:{colour}"></span></span>'
            f'<span class="wi-compare-value">{escape(str(row.get("display", "")))}</span></div>'
        )
    caption_html = f'<div class="wi-compare-caption">{escape(caption)}</div>' if caption else ""
    st.markdown(
        f'<div class="wi-compare">{"".join(blocks)}{caption_html}</div>', unsafe_allow_html=True
    )


def quotes(items: Sequence[dict]) -> None:
    """Editorial review feed. Items: date, topic, tone, score, text."""
    blocks = []
    for item in items:
        score = item.get("score")
        score_html = (
            f'<div class="wi-quote-foot">Sentiment {float(score):+.2f}</div>'
            if score is not None
            else ""
        )
        blocks.append(
            '<div class="wi-quote"><div class="wi-quote-head">'
            f'<span class="wi-quote-date">{escape(str(item.get("date", "")))}</span>'
            f"{chip(str(item.get('topic', '')), str(item.get('tone', 'neutral')))}</div>"
            f'<p class="wi-quote-text">{escape(str(item.get("text", "")))}</p>{score_html}</div>'
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="wi-note">{escape(text)}</div>', unsafe_allow_html=True)


def empty_state(title: str, body: str = "", *, hint: str = "", icon_name: str = "sparkles") -> None:
    hint_html = f'<div class="wi-empty-hint">{escape(hint)}</div>' if hint else ""
    st.markdown(
        f'<div class="wi-empty"><span class="wi-empty-icon">{svg(icon_name, 18)}</span>'
        f'<div class="wi-empty-title">{escape(title)}</div>'
        f'<div class="wi-empty-body">{escape(body)}</div>{hint_html}</div>',
        unsafe_allow_html=True,
    )


def error_state(
    message: str,
    *,
    title: str = "Something went wrong",
    hint: str = "Try again in a moment.",
) -> None:
    hint_html = f'<p class="wi-error-hint">{escape(hint)}</p>' if hint else ""
    st.markdown(
        f'<div class="wi-error"><span class="wi-error-icon">{svg("alert", 18)}</span>'
        f'<div><p class="wi-error-title">{escape(title)}</p>'
        f'<p class="wi-error-body">{escape(message)}</p>{hint_html}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def style_chart(chart, *, height: int | None = None):
    """Apply the house chart style to an Altair chart."""
    chart = (
        chart.configure_view(stroke=None)
        .configure(
            background="transparent",
            font=SANS,
            padding=4,
        )
        .configure_axis(
            gridColor=RULE,
            domainColor=RULE_STRONG,
            tickColor=RULE_STRONG,
            labelColor=MUTED,
            titleColor=MUTED,
            labelFont=SANS,
            titleFont=SANS,
            labelFontSize=11,
            titleFontSize=10,
            titleFontWeight=600,
            titlePadding=8,
            gridDash=[2, 3],
            domain=False,
            ticks=False,
        )
        .configure_legend(
            labelColor=MUTED,
            titleColor=MUTED,
            labelFont=SANS,
            titleFont=SANS,
            labelFontSize=11,
            titleFontSize=10,
            orient="top",
            direction="horizontal",
        )
    )
    if height:
        chart = chart.properties(height=height)
    return chart

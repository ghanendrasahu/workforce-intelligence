"""Tests for the Streamlit design-system helpers.

``apps/dashboard/theme.py`` and ``apps/dashboard/ui.py`` are rendered by
Streamlit, so the modules are imported the same way ``streamlit run`` does it:
``apps/dashboard`` goes on ``sys.path`` and the helpers are imported flat
(``import theme`` / ``import ui``).

Streamlit calls are captured with a stub so the assertions can inspect the
HTML that would have been rendered.
"""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "apps" / "dashboard"
for _path in (str(DASHBOARD), str(ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import theme  # noqa: E402
import ui  # noqa: E402


class StreamlitStub:
    """Minimal ``streamlit`` stand-in that records rendered output."""

    def __init__(self) -> None:
        self.markdown_calls: list[str] = []
        self.unsafe_allow_html_flags: list[bool] = []
        self.page_links: list[tuple[str, str]] = []
        self.page_config: dict[str, Any] | None = None
        self.containers: list[str] = []

    def markdown(self, body: str, *, unsafe_allow_html: bool = False) -> None:
        self.markdown_calls.append(body)
        self.unsafe_allow_html_flags.append(unsafe_allow_html)

    def page_link(self, path: str, *, label: str = "") -> None:
        self.page_links.append((path, label))

    def set_page_config(self, **kwargs: Any) -> None:
        self.page_config = kwargs

    def container(self, *, key: str | None = None) -> _Container:
        self.containers.append(key or "")
        return _Container()

    @property
    def html(self) -> str:
        """All markdown bodies concatenated."""
        return "\n".join(self.markdown_calls)

    def clear(self) -> None:
        """Forget the recorded output so the next assertion is unambiguous."""
        self.markdown_calls.clear()
        self.unsafe_allow_html_flags.clear()


class _Container:
    """Context manager returned by :meth:`StreamlitStub.container`."""

    def __enter__(self) -> _Container:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture()
def stub(monkeypatch: pytest.MonkeyPatch) -> StreamlitStub:
    """Replace ``streamlit`` inside the design-system modules with a stub."""
    recorder = StreamlitStub()
    monkeypatch.setattr(theme, "st", recorder)
    monkeypatch.setattr(ui, "st", recorder)
    return recorder


class _FakeFig:
    """Records the keyword arguments passed to ``update_layout``."""

    def __init__(self) -> None:
        self.layout: dict[str, Any] = {}

    def update_layout(self, **kwargs: Any) -> None:
        self.layout.update(kwargs)


class _FakeChart:
    """Records the Altair-style configuration calls made by ``style_chart``."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.kwargs: dict[str, dict[str, Any]] = {}
        self.height: int | None = None

    def _record(self, name: str, kwargs: dict[str, Any]) -> _FakeChart:
        self.calls.append(name)
        self.kwargs[name] = kwargs
        return self

    def configure_view(self, **kwargs: Any) -> _FakeChart:
        return self._record("configure_view", kwargs)

    def configure(self, **kwargs: Any) -> _FakeChart:
        return self._record("configure", kwargs)

    def configure_axis(self, **kwargs: Any) -> _FakeChart:
        return self._record("configure_axis", kwargs)

    def configure_legend(self, **kwargs: Any) -> _FakeChart:
        return self._record("configure_legend", kwargs)

    def properties(self, **kwargs: Any) -> _FakeChart:
        self.height = kwargs.get("height")
        return self


class TestThemeHtml:
    """``theme.py`` - the pure HTML builders."""

    def test_figure_escapes_label_value_and_renders_optional_parts(self) -> None:
        html = theme.figure("A & B", "<value>", unit="pp", note="a note")
        assert escape("A & B") in html
        assert escape("<value>") in html
        assert "<span>pp</span>" in html
        assert "a note" in html

    def test_figure_omits_empty_unit_and_note(self) -> None:
        html = theme.figure("Label", "Value")
        assert "wi-figure-label" in html
        assert "wi-figure-note" not in html
        assert "<span>" not in html

    def test_bar_cell_clamps_fraction_to_zero_one(self) -> None:
        assert "width:0%" in theme.bar_cell(-3.0, "neg")
        assert "width:100%" in theme.bar_cell(4.2, "over")
        assert "width:50%" in theme.bar_cell(0.5, "half")

    def test_bar_cell_escapes_label(self) -> None:
        assert escape("<script>") in theme.bar_cell(0.5, "<script>")

    def test_bar_cell_falls_back_to_the_accent_tone_for_an_unknown_tone(self) -> None:
        assert theme.bar_cell(0.5, "x", tone="not-a-tone") == theme.bar_cell(0.5, "x")

    def test_chip_escapes_text_and_tone(self) -> None:
        chip = theme.chip("<b>hi</b>", "bad&co")
        assert escape("<b>hi</b>") in chip
        assert escape("bad&co") in chip

    def test_delta_html_is_empty_when_delta_is_none(self) -> None:
        assert theme._delta_html(None, "pp", "up") == ""

    def test_delta_html_marks_rising_value_as_good_when_up_is_desired(self) -> None:
        html = theme._delta_html(2.5, " pp", "up")
        assert "wi-ledger-delta good" in html
        assert "+2.5" in html
        assert "M12 19V5" in html  # arrow-up glyph

    def test_delta_html_marks_rising_value_as_bad_when_down_is_desired(self) -> None:
        html = theme._delta_html(2.5, " pp", "down")
        assert "wi-ledger-delta bad" in html

    def test_delta_html_is_neutral_without_a_desired_direction(self) -> None:
        html = theme._delta_html(2.5, "", None)
        assert "wi-ledger-delta neutral" in html

    def test_delta_html_uses_down_arrow_for_negative_delta(self) -> None:
        assert "M12 5v14" in theme._delta_html(-1.0, "", "down")

    def test_delta_html_is_neutral_and_flat_for_a_zero_delta(self) -> None:
        html = theme._delta_html(0.0, " pp", "up")
        assert "wi-ledger-delta neutral" in html
        assert "M12 19V5" not in html  # not an up arrow
        assert "M12 5v14" not in html  # not a down arrow either

    def test_mark_svg_returns_inline_svg(self) -> None:
        assert theme._mark_svg().startswith("<svg")


class TestThemeRendering:
    """``theme.py`` - the helpers that call Streamlit."""

    def test_setup_configures_page_and_injects_css(self, stub: StreamlitStub) -> None:
        theme.setup("Workforce", layout="centered", sidebar_state="collapsed")
        assert stub.page_config is not None
        assert stub.page_config["page_title"] == "Workforce"
        assert stub.page_config["layout"] == "centered"
        assert stub.page_config["initial_sidebar_state"] == "collapsed"
        assert "<style>" in stub.html

    def test_setup_ignores_an_icon_path_that_does_not_exist(
        self, tmp_path: Path, stub: StreamlitStub
    ) -> None:
        theme.setup("Workforce", icon=tmp_path / "missing.png")
        assert stub.page_config is not None
        assert stub.page_config["page_icon"] is None

    def test_setup_keeps_an_icon_string(self, stub: StreamlitStub) -> None:
        theme.setup("Workforce", icon="rocket.png")
        assert stub.page_config is not None
        assert stub.page_config["page_icon"] == "rocket.png"

    def test_setup_keeps_an_icon_path_that_exists(
        self, tmp_path: Path, stub: StreamlitStub
    ) -> None:
        icon = tmp_path / "icon.png"
        icon.write_bytes(b"x")
        theme.setup("Workforce", icon=icon)
        assert stub.page_config is not None
        assert stub.page_config["page_icon"] == str(icon)

    @pytest.mark.parametrize("module", [theme, ui], ids=["theme", "ui"])
    def test_app_icon_prefers_icon_png(self, module: Any, tmp_path: Path) -> None:
        (tmp_path / "icon.png").write_bytes(b"x")
        (tmp_path / "app_icon.png").write_bytes(b"x")
        assert module.app_icon(tmp_path) == tmp_path / "icon.png"

    @pytest.mark.parametrize("module", [theme, ui], ids=["theme", "ui"])
    def test_app_icon_falls_back_to_app_icon_png(self, module: Any, tmp_path: Path) -> None:
        (tmp_path / "app_icon.png").write_bytes(b"x")
        assert module.app_icon(tmp_path) == tmp_path / "app_icon.png"

    @pytest.mark.parametrize("module", [theme, ui], ids=["theme", "ui"])
    def test_app_icon_returns_none_when_nothing_is_present(
        self, module: Any, tmp_path: Path
    ) -> None:
        assert module.app_icon(tmp_path) is None

    def test_brand_renders_the_wordmark(self, stub: StreamlitStub) -> None:
        theme.brand("Acme & Co", "Analytics")
        html = stub.html
        assert escape("Acme & Co") in html
        assert "wi-brand-name" in html
        assert "Analytics" in html

    def test_sidebar_nav_creates_a_numbered_link_per_item(self, stub: StreamlitStub) -> None:
        theme.sidebar_nav([("Overview", "app_pages/overview.py"), ("Risk", "app_pages/risk.py")])
        assert stub.page_links == [
            ("app_pages/overview.py", "Overview"),
            ("app_pages/risk.py", "Risk"),
        ]
        assert stub.containers == ["nav-1", "nav-2"]
        assert "wi-nav-label" in stub.html

    def test_sidebar_status_reports_an_unreachable_service(self, stub: StreamlitStub) -> None:
        theme.sidebar_status(None)
        assert "Service unreachable" in stub.html

    def test_sidebar_status_reports_a_ready_service(self, stub: StreamlitStub) -> None:
        theme.sidebar_status({"status": "ok", "model_name": "churn_v3"})
        html = stub.html
        assert "Ready" in html
        assert "churn_v3" in html

    def test_sidebar_status_shows_a_warming_model(self, stub: StreamlitStub) -> None:
        theme.sidebar_status({"status": "starting"})
        assert "Models warming" in stub.html

    def test_sidebar_status_falls_back_to_the_default_model_name(self, stub: StreamlitStub) -> None:
        theme.sidebar_status({"status": "ok"})
        assert "attrition model" in stub.html

    def test_sidebar_status_renders_the_data_fingerprint(self, stub: StreamlitStub) -> None:
        theme.sidebar_status({"status": "ok", "data_fingerprint": "abcdef0123456789"})
        html = stub.html
        assert "abcdef01" in html
        assert "Snapshot" in html

    def test_sidebar_status_omits_the_snapshot_row_without_a_fingerprint(
        self, stub: StreamlitStub
    ) -> None:
        theme.sidebar_status({"status": "ok"})
        assert "Snapshot" not in stub.html

    def test_masthead_renders_status_and_meta(self, stub: StreamlitStub) -> None:
        theme.masthead("Overview", "Workforce", "Standfirst", status="Live", meta=[("Rows", "1k")])
        html = stub.html
        assert "wi-eyebrow" in html
        assert "Live" in html
        assert "Standfirst" in html
        assert "Rows" in html and "1k" in html

    def test_masthead_omits_status_and_meta_when_absent(self, stub: StreamlitStub) -> None:
        theme.masthead("Overview", "Workforce")
        assert "wi-status" not in stub.html
        assert "wi-masthead-meta" not in stub.html

    def test_section_renders_eyebrow_and_description(self, stub: StreamlitStub) -> None:
        theme.section("Title", "Description", eyebrow="Eyebrow")
        html = stub.html
        assert "wi-section-eyebrow" in html
        assert "Eyebrow" in html
        assert "<p>Description</p>" in html

    def test_section_omits_the_description_when_empty(self, stub: StreamlitStub) -> None:
        theme.section("Title")
        assert "<p>" not in stub.html

    def test_rule_renders_the_divider(self, stub: StreamlitStub) -> None:
        theme.rule()
        assert "wi-rule" in stub.html

    def test_panel_head_renders_title_note_and_eyebrow(self, stub: StreamlitStub) -> None:
        theme.panel_head("Panel", "Note", eyebrow="Eyebrow")
        html = stub.html
        assert "wi-panel-title" in html
        assert "Note" in html
        assert "wi-panel-eyebrow" in html

    def test_kpi_ledger_renders_label_value_and_caption(self, stub: StreamlitStub) -> None:
        theme.kpi_ledger(
            [
                {
                    "label": "Attrition",
                    "value": "12%",
                    "delta": 1.5,
                    "suffix": " pp",
                    "good_direction": "down",
                    "caption": "vs last month",
                    "unit": "employees",
                }
            ]
        )
        html = stub.html
        assert "Attrition" in html
        assert "12%" in html
        assert "vs last month" in html
        assert "employees" in html

    def test_kpi_ledger_handles_an_item_without_a_delta(self, stub: StreamlitStub) -> None:
        theme.kpi_ledger([{"label": "Headcount", "value": "42"}])
        html = stub.html
        assert "Headcount" in html
        assert "wi-ledger-delta" not in html

    def test_figure_row_renders_figures_and_the_arrow_separator(self, stub: StreamlitStub) -> None:
        theme.figure_row([{"label": "A", "value": "1"}, "arrow", {"label": "B", "value": "2"}])
        html = stub.html
        assert "wi-figure-row" in html
        assert "wi-arrow" in html
        assert ">A<" in html and ">B<" in html

    def test_figure_row_skips_non_dict_items(self, stub: StreamlitStub) -> None:
        theme.figure_row(["arrow", 42, None, {"label": "A", "value": "1"}])
        assert stub.html.count("wi-figure-cell") == 1

    def test_bar_list_renders_rows_with_widths(self, stub: StreamlitStub) -> None:
        theme.bar_list([{"label": "Eng", "value": 10.0}, {"label": "Ops", "value": 30.0}])
        html = stub.html
        assert "wi-bars" in html
        assert ">Eng<" in html and ">Ops<" in html
        assert "width:33.3%" in html
        assert "width:100.0%" in html

    def test_bar_list_honours_an_explicit_max_value(self, stub: StreamlitStub) -> None:
        theme.bar_list([{"label": "Eng", "value": 5.0}], max_value=20.0)
        assert "width:25.0%" in stub.html

    def test_bar_list_renders_the_sub_line(self, stub: StreamlitStub) -> None:
        theme.bar_list([{"label": "Eng", "value": 1.0, "sub": "dept"}])
        html = stub.html
        assert "wi-bar-sub" in html
        assert "dept" in html

    def test_bar_list_uses_an_explicit_display_value(self, stub: StreamlitStub) -> None:
        theme.bar_list([{"label": "Eng", "value": 1.0, "display": "42 employees"}])
        assert "42 employees" in stub.html

    def test_bar_list_keeps_a_visible_bar_for_a_zero_value(self, stub: StreamlitStub) -> None:
        theme.bar_list([{"label": "Zero", "value": 0.0}])
        assert "width:1.5%" in stub.html

    def test_bar_list_renders_nothing_for_an_empty_list(self, stub: StreamlitStub) -> None:
        theme.bar_list([])
        assert "wi-bar-row" not in stub.html

    def test_table_marks_numeric_and_hidden_columns(self, stub: StreamlitStub) -> None:
        theme.table(["Name", "Value"], [["a", "1"], ["b", "2"]], numeric=(1,), hide_mobile=(0,))
        html = stub.html
        assert "wi-table" in html
        assert 'class="num"' in html
        assert "hide-sm" in html
        assert "<th" in html and "<td" in html

    def test_table_without_column_flags_has_no_extra_classes(self, stub: StreamlitStub) -> None:
        theme.table(["Name"], [["a"]])
        html = stub.html
        assert "num" not in html
        assert "hide-sm" not in html

    def test_meter_renders_the_scale_and_clamps_the_value(self, stub: StreamlitStub) -> None:
        theme.meter(1.5, label="Risk", note="note")
        html = stub.html
        assert "width:100.0%" in html
        assert "wi-meter-label" in html
        assert "0%" in html and "100%" in html
        assert "note" in html

    def test_meter_clamps_a_negative_value_to_zero(self, stub: StreamlitStub) -> None:
        theme.meter(-1.0)
        assert "width:0.0%" in stub.html

    def test_meter_uses_the_requested_tone_colour(self, stub: StreamlitStub) -> None:
        theme.meter(0.5, tone="danger")
        assert theme._TONES["danger"][0] in stub.html

    def test_meter_falls_back_to_the_accent_colour_for_an_unknown_tone(
        self, stub: StreamlitStub
    ) -> None:
        theme.meter(0.5, tone="not-a-tone")
        assert theme._TONES["accent"][0] in stub.html

    def test_comparison_bars_renders_rows_and_caption(self, stub: StreamlitStub) -> None:
        theme.comparison_bars(
            [{"label": "Before", "value": 0.25, "display": "25%"}], caption="Scenario"
        )
        html = stub.html
        assert "wi-compare" in html
        assert ">Before<" in html
        assert "25%" in html
        assert "Scenario" in html

    def test_quotes_renders_text_topic_and_optional_score(self, stub: StreamlitStub) -> None:
        theme.quotes(
            [{"date": "Jan", "topic": "Pay", "tone": "good", "score": 0.5, "text": "Nice"}]
        )
        html = stub.html
        assert ">Jan<" in html
        assert "Pay" in html
        assert "Nice" in html
        assert "+0.50" in html

    def test_quotes_omits_the_score_when_absent(self, stub: StreamlitStub) -> None:
        theme.quotes([{"date": "Jan", "topic": "Pay", "text": "Nice"}])
        assert "Sentiment" not in stub.html

    def test_quotes_keeps_a_zero_score(self, stub: StreamlitStub) -> None:
        theme.quotes([{"date": "Jan", "topic": "Pay", "score": 0.0, "text": "Flat"}])
        assert "Sentiment +0.00" in stub.html

    def test_note_renders_escaped_text(self, stub: StreamlitStub) -> None:
        theme.note("<b>careful</b>")
        assert escape("<b>careful</b>") in stub.html
        assert "wi-note" in stub.html

    def test_empty_state_renders_title_body_and_hint(self, stub: StreamlitStub) -> None:
        theme.empty_state("No data", "Nothing here", hint="Upload a file")
        html = stub.html
        assert "No data" in html
        assert "Nothing here" in html
        assert "Upload a file" in html

    def test_error_state_renders_title_and_body(self, stub: StreamlitStub) -> None:
        theme.error_state("Failed", title="Boom", hint="Retry")
        html = stub.html
        assert "Boom" in html
        assert "Failed" in html
        assert "Retry" in html

    def test_every_builder_requests_unsafe_html(self, stub: StreamlitStub) -> None:
        theme.brand("B")
        theme.rule()
        theme.section("S")
        theme.panel_head("P")
        theme.kpi_ledger([{"label": "L", "value": "V"}])
        theme.figure_row([{"label": "L", "value": "V"}])
        theme.bar_list([{"label": "L", "value": 1.0}])
        theme.table(["H"], [["C"]])
        theme.meter(0.5)
        theme.comparison_bars([{"label": "L", "value": 0.5}])
        theme.quotes([{"date": "D", "topic": "T", "text": "X"}])
        theme.note("N")
        theme.empty_state("E")
        theme.error_state("E")
        assert stub.markdown_calls
        assert all(stub.unsafe_allow_html_flags)


class TestThemeCharts:
    """``theme.py`` - the Altair chart styling."""

    def test_style_chart_applies_the_house_style_and_height(self) -> None:
        chart = _FakeChart()
        returned = theme.style_chart(chart, height=420)
        assert returned is chart
        assert chart.calls == [
            "configure_view",
            "configure",
            "configure_axis",
            "configure_legend",
        ]
        assert chart.height == 420

    def test_style_chart_passes_the_house_style_values(self) -> None:
        chart = _FakeChart()
        theme.style_chart(chart)
        assert chart.kwargs["configure_view"]["stroke"] is None
        assert chart.kwargs["configure"]["background"] == "transparent"
        assert chart.kwargs["configure_legend"]["orient"] == "top"
        assert chart.kwargs["configure_axis"]["gridColor"] == theme.RULE

    def test_style_chart_without_height_leaves_the_chart_alone(self) -> None:
        chart = _FakeChart()
        theme.style_chart(chart)
        assert chart.height is None


class TestUiComponents:
    """``ui.py`` - the shared fleet design system."""

    def test_svg_returns_an_inline_icon_and_falls_back_to_sparkles(self) -> None:
        icon = ui.svg("sparkles", size=24, stroke=2.0)
        assert icon.startswith("<svg")
        assert 'width="24"' in icon
        assert 'stroke-width="2.0"' in icon
        assert ui.svg("does-not-exist") == ui.svg("sparkles")

    def test_mark_returns_the_fleet_monogram(self) -> None:
        html = ui.mark(size=40)
        assert "ui-mark" in html
        assert "width:40px" in html
        assert "GS" in html

    def test_badge_renders_text_and_tone(self) -> None:
        assert ui.badge("New", "good") == '<span class="ui-header-badge good">New</span>'

    def test_setup_configures_the_page_and_injects_css(self, stub: StreamlitStub) -> None:
        ui.setup("Overview", layout="wide")
        assert stub.page_config is not None
        assert stub.page_config["page_title"] == "Overview"
        assert stub.page_config["layout"] == "wide"
        assert "<style>" in stub.html

    def test_setup_ignores_an_icon_path_that_does_not_exist(
        self, tmp_path: Path, stub: StreamlitStub
    ) -> None:
        ui.setup("Overview", icon=tmp_path / "missing.png")
        assert stub.page_config is not None
        assert stub.page_config["page_icon"] is None

    def test_setup_keeps_an_icon_string(self, stub: StreamlitStub) -> None:
        ui.setup("Overview", icon="rocket.png")
        assert stub.page_config is not None
        assert stub.page_config["page_icon"] == "rocket.png"

    def test_sidebar_brand_renders_the_wordmark(self, stub: StreamlitStub) -> None:
        ui.sidebar_brand("Acme", "Portfolio")
        html = stub.html
        assert "Acme" in html
        assert "Portfolio" in html

    def test_page_header_renders_eyebrow_title_and_description(self, stub: StreamlitStub) -> None:
        ui.page_header("Credit Risk", "Estimate the score", eyebrow="Credit Risk Lab")
        html = stub.html
        assert "Credit Risk" in html
        assert "Estimate the score" in html
        assert "Credit Risk Lab" in html

    def test_page_header_renders_a_badge(self, stub: StreamlitStub) -> None:
        ui.page_header("Title", badge="New", badge_tone="good")
        html = stub.html
        assert "ui-header-badge" in html
        assert "New" in html

    def test_page_header_can_hide_the_mark(self, stub: StreamlitStub) -> None:
        ui.page_header("Title", show_mark=False)
        assert "ui-empty-icon" in stub.html

    def test_section_renders_title_and_description(self, stub: StreamlitStub) -> None:
        ui.section("Details", "More info")
        html = stub.html
        assert "Details" in html
        assert "More info" in html

    def test_section_omits_the_description_when_empty(self, stub: StreamlitStub) -> None:
        ui.section("Details")
        assert "<p>" not in stub.html

    def test_empty_state_renders_title_body_and_hint(self, stub: StreamlitStub) -> None:
        ui.empty_state("No assessment", "Fill in the form", hint="Start at the top")
        html = stub.html
        assert "No assessment" in html
        assert "Fill in the form" in html
        assert "Start at the top" in html

    def test_error_state_renders_title_and_body(self, stub: StreamlitStub) -> None:
        ui.error_state("Service down", title="Down", hint="Check the API")
        html = stub.html
        assert "Down" in html
        assert "Service down" in html
        assert "Check the API" in html

    def test_metric_card_renders_value_and_caption(self, stub: StreamlitStub) -> None:
        ui.metric_card("Default probability", "18.4%", delta=-2.1, suffix="pp", caption="vs prior")
        html = stub.html
        assert "Default probability" in html
        assert "18.4%" in html
        assert "vs prior" in html

    def test_metric_card_tone_follows_the_desired_direction(self, stub: StreamlitStub) -> None:
        ui.metric_card("Metric", "1", delta=2.0, good_direction="up")
        assert "ui-metric-delta good" in stub.html
        stub.clear()
        ui.metric_card("Metric", "1", delta=2.0, good_direction="down")
        assert "ui-metric-delta bad" in stub.html
        stub.clear()
        ui.metric_card("Metric", "1", delta=2.0)
        assert "ui-metric-delta neutral" in stub.html

    def test_metric_card_omits_the_delta_when_absent(self, stub: StreamlitStub) -> None:
        ui.metric_card("Metric", "1")
        assert "ui-metric-delta" not in stub.html

    def test_metric_card_treats_a_zero_delta_as_neutral(self, stub: StreamlitStub) -> None:
        ui.metric_card("Metric", "1", delta=0.0, good_direction="up")
        html = stub.html
        assert "ui-metric-delta neutral" in html
        assert "M12 19V5" not in html  # not an up arrow
        assert "M12 5v14" not in html  # not a down arrow either

    def test_metric_grid_renders_one_card_per_item(self, stub: StreamlitStub) -> None:
        ui.metric_grid([{"label": "A", "value": "1"}, {"label": "B", "value": "2"}])
        html = stub.html
        assert html.count('class="ui-metric"') == 2
        assert "A" in html and "B" in html

    def test_meter_renders_a_clamped_percentage(self, stub: StreamlitStub) -> None:
        ui.meter(0.42, caption="confidence")
        html = stub.html
        assert "width:42.0%" in html
        assert "confidence" in html

    def test_meter_clamps_out_of_range_values(self, stub: StreamlitStub) -> None:
        ui.meter(2.0)
        assert "width:100.0%" in stub.html
        stub.clear()
        ui.meter(-1.0)
        assert "width:0.0%" in stub.html

    def test_meter_uses_the_requested_tone_colour(self, stub: StreamlitStub) -> None:
        ui.meter(0.5, tone="danger")
        assert ui.DANGER in stub.html

    def test_meter_falls_back_to_the_primary_colour_for_an_unknown_tone(
        self, stub: StreamlitStub
    ) -> None:
        ui.meter(0.5, tone="not-a-tone")
        assert ui.PRIMARY in stub.html

    def test_style_fig_applies_the_shared_plotly_look(self) -> None:
        fig = _FakeFig()
        returned = ui.style_fig(fig, height=300)
        assert returned is fig
        assert fig.layout["height"] == 300
        assert fig.layout["paper_bgcolor"] == "rgba(0,0,0,0)"
        assert fig.layout["plot_bgcolor"] == "rgba(0,0,0,0)"

    def test_style_fig_without_height_omits_the_height_key(self) -> None:
        fig = _FakeFig()
        ui.style_fig(fig)
        assert "height" not in fig.layout

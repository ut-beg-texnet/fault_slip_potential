"""Direct scientific graph artifacts for probabilistic FSP outputs."""
import html
import json
import os
import re
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fsp.probabilistic_fsp import displayed_legacy_fsp
from graphs.artifacts import (
    MODERN_AXIS_COLOR,
    MODERN_BORDER_COLOR,
    MODERN_CONTROL_BG,
    MODERN_FONT_FAMILY,
    MODERN_GRID_COLOR,
    MODERN_HEAT_COLORSCALE,
    MODERN_MUTED_TEXT_COLOR,
    MODERN_PAPER_BG,
    MODERN_PLOT_BG,
    MODERN_SHADOW,
    MODERN_TEXT_COLOR,
    PLOTLY_CONFIG,
    SCIENTIFIC_COLORS,
    FSP_COLOR_SCALE,
    SLIP_PRESSURE_COLOR_SCALE,
    YEAR_COLUMN,
    add_graph_warning,
    apply_modern_subplots_layout,
    apply_scientific_layout,
    graph_artifacts_dir,
    has_columns,
    modern_colorbar,
    modern_updatemenu,
    remove_step_messages,
    remove_graph_artifact,
    write_plotly_artifact,
    default_year,
    year_select_css,
    year_select_html,
    years_in,
)


def _warn_prefix(title):
    return f"{title} graph was not generated"


def _colorscale_css_stops(stops) -> str:
    """Format Plotly-style [t, hex] stops as a CSS linear-gradient color list."""
    return ", ".join(f"{color} {round(float(stop) * 100):.0f}%" for stop, color in stops)


def _write_html_artifact(
    helper,
    *,
    artifact_key: str,
    title: str,
    html_text: str,
    caption: str,
    display_order: int,
    preferred_height: int,
):
    output_path = os.path.join(graph_artifacts_dir(helper), f"{artifact_key}.html")
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html_text)

    remove_graph_artifact(helper, artifact_key)
    helper.saveGraphArtifact(
        key=artifact_key,
        title=title,
        renderer="html",
        path=output_path,
        contentType="text/html",
        caption=caption,
        displayOrder=display_order,
        preferredHeight=preferred_height,
    )
    return output_path


def _clean(df, numeric_columns):
    result = df.copy()
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.dropna(subset=numeric_columns)


def _visibility_mask(trace_count: int, visible_index=None):
    if visible_index is None:
        return [True] * trace_count
    if visible_index == "none":
        return [False] * trace_count
    return [index == visible_index for index in range(trace_count)]


def _hex_to_rgb(hex_color: str):
    color = str(hex_color).lstrip("#")
    return tuple(int(color[index:index + 2], 16) for index in (0, 2, 4))


def _rgb_to_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _interpolate_colorscale(stops, normalized: float) -> str:
    palette = [(float(stop), _hex_to_rgb(color)) for stop, color in stops]
    if not palette:
        return SCIENTIFIC_COLORS[0]

    normalized = max(0.0, min(1.0, float(normalized)))
    if normalized <= palette[0][0]:
        return _rgb_to_hex(palette[0][1])

    for index in range(1, len(palette)):
        stop, color = palette[index]
        previous_stop, previous_color = palette[index - 1]
        if normalized <= stop:
            span = stop - previous_stop or 1.0
            ratio = (normalized - previous_stop) / span
            blended = tuple(
                int(round(previous_color[channel] + (color[channel] - previous_color[channel]) * ratio))
                for channel in range(3)
            )
            return _rgb_to_hex(blended)

    return _rgb_to_hex(palette[-1][1])


def _series_colors_from_payload(series_payload: dict) -> dict:
    deterministic_pressures = {}
    for series_id, payload in series_payload.items():
        value = payload.get("detSlipPressure")
        if value is None:
            continue
        try:
            deterministic_pressures[series_id] = float(value)
        except (TypeError, ValueError):
            continue

    if deterministic_pressures:
        min_value = min(deterministic_pressures.values())
        max_value = max(deterministic_pressures.values())
        span = max_value - min_value
        colors = {}
        for series_id in series_payload:
            value = deterministic_pressures.get(series_id)
            if value is None:
                colors[series_id] = SCIENTIFIC_COLORS[len(colors) % len(SCIENTIFIC_COLORS)]
                continue
            normalized = 0.5 if span <= 0 else (value - min_value) / span
            colors[series_id] = _interpolate_colorscale(SLIP_PRESSURE_COLOR_SCALE, normalized)
        return colors

    return {
        series_id: SCIENTIFIC_COLORS[index % len(SCIENTIFIC_COLORS)]
        for index, series_id in enumerate(series_payload)
    }


def _deterministic_pressure_range_from_payload(series_payload: dict):
    values = []
    for payload in series_payload.values():
        value = payload.get("detSlipPressure")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        values.append(numeric_value)

    if not values:
        return None, None

    min_value = min(values)
    max_value = max(values)
    if min_value == max_value:
        min_value -= 1.0
        max_value += 1.0
    return round(min_value, 6), round(max_value, 6)


# ---------------------------------------------------------------------------
# Year dropdown support for multi-year artifacts.
#
# With two or more distinct years in the input, a graph embeds one series
# payload per year (``yearPayloads``, keyed by str(year)) and a toolbar
# ``<select id="year-select">``. Every year's payload carries the same series
# ids (the union over all years; a series missing from a year has empty data),
# so switching years only swaps ``seriesPayload`` in place and re-renders:
# selection, sort and colour-range state live outside the payload and survive.
# With fewer than two years the templates receive ``year_view=None`` and every
# year fragment below is an empty string, so the HTML is byte-identical to the
# single-year output.
# ---------------------------------------------------------------------------

_YEAR_SELECT_ONCHANGE = "onYearChange(this.value)"

_YEAR_SWITCH_JS_TEMPLATE = """
    function yearAxisRange(valuesOf, padFraction, toZero) {
      // Axis range over every year for the selected series, so axes compare between years.
      let low = Infinity;
      let high = -Infinity;
      Object.keys(yearPayloads).forEach(function(year) {
        const payload = yearPayloads[year] || {};
        selectedSeriesIds.forEach(function(seriesId) {
          const series = payload[seriesId];
          if (!series) return;
          valuesOf(series).forEach(function(values) {
            (values || []).forEach(function(value) {
              if (Number.isFinite(value)) {
                if (value < low) low = value;
                if (value > high) high = value;
              }
            });
          });
        });
      });
      if (!Number.isFinite(low) || !Number.isFinite(high)) return null;
      if (toZero) {
        low = Math.min(0, low);
        high = Math.max(0, high);
      }
      const span = (high - low) || Math.abs(high) || 1;
      return [toZero && low === 0 ? 0 : low - span * padFraction, high + span * padFraction];
    }

    function yearRangeOption(valuesOf, padFraction, toZero) {
      const range = yearAxisRange(valuesOf, padFraction, toZero);
      return range ? { range: range } : {};
    }

    function onYearChange(value) {
      const year = String(value);
      if (!Object.prototype.hasOwnProperty.call(yearPayloads, year)) return;
      currentYear = year;
      Object.keys(seriesPayload).forEach(function(seriesId) {
        delete seriesPayload[seriesId];
      });
      Object.assign(seriesPayload, yearPayloads[year]);
      const titleElement = document.querySelector('.toolbar-title');
      if (titleElement) titleElement.textContent = yearTitles[year] || title;
__AFTER_SWAP__
    }

    (function syncYearSelect() {
      // Browsers may restore a stale <select> value on reload; keep it on the rendered year.
      const yearSelect = document.getElementById('year-select');
      if (yearSelect) yearSelect.value = currentYear;
    })();
"""

# Re-render after a year swap, keeping the legend's scroll position.
_YEAR_REBUILD_LEGEND_JS = """      const legendElement = document.getElementById('series-legend');
      const legendScrollTop = legendElement ? legendElement.scrollTop : 0;
      populateLegend();
      if (legendElement) legendElement.scrollTop = legendScrollTop;
      renderSeries();"""


def _year_titles(title: str, years, selected_year) -> dict:
    """Per-year page titles: a year token in ``title`` is replaced with each year."""
    candidates = ([int(selected_year)] if selected_year is not None else []) + list(years)
    for candidate in candidates:
        pattern = rf"(?<!\d){candidate}(?!\d)"
        if re.search(pattern, title):
            return {str(year): re.sub(pattern, str(year), title) for year in years}
    return {str(year): title for year in years}


def _frames_by_year(df: pd.DataFrame, years) -> dict:
    year_values = pd.to_numeric(df[YEAR_COLUMN], errors="coerce")
    return {year: df[year_values == year] for year in years}


def _year_view(
    *, title: str, years, initial_year: int, payloads: dict, selected_year, shared_fields: Optional[dict] = None,
) -> dict:
    """``shared_fields`` ({series_id: {field: value}}) are year-independent fields embedded once
    and merged into every year's series entry in the page (e.g. the geomechanics CDF)."""
    return {
        "years": list(years),
        "initial": int(initial_year),
        "payloads": payloads,
        "titles": _year_titles(title, years, selected_year),
        "shared_fields": shared_fields,
    }


def _year_fragments(year_view: Optional[dict], *, title: str, after_swap_js: str) -> dict:
    """HTML/JS fragments for the year dropdown; all empty when ``year_view`` is None."""
    if year_view is None:
        return {
            "title_html": html.escape(title),
            "css": "",
            "toolbar": "",
            "data_js": "",
            "payload_js": None,
            "layout_js": "",
            "functions_js": "",
        }
    initial_key = str(year_view["initial"])
    data_js = (
        f"    const yearPayloads = {json.dumps(year_view['payloads'], separators=(',', ':'))};\n"
        f"    const yearTitles = {json.dumps(year_view['titles'], separators=(',', ':'))};\n"
        f"    let currentYear = {json.dumps(initial_key)};\n"
    )
    if year_view.get("shared_fields"):
        data_js += (
            f"    const yearSharedFields = {json.dumps(year_view['shared_fields'], separators=(',', ':'))};\n"
            "    Object.keys(yearPayloads).forEach(function(year) {\n"
            "      Object.keys(yearPayloads[year]).forEach(function(seriesId) {\n"
            "        Object.assign(yearPayloads[year][seriesId], yearSharedFields[seriesId] || {});\n"
            "      });\n"
            "    });\n"
        )
    return {
        "title_html": html.escape(year_view["titles"].get(initial_key, title)),
        "css": year_select_css(),
        "toolbar": "\n      " + year_select_html(
            year_view["years"], year_view["initial"], onchange=_YEAR_SELECT_ONCHANGE,
        ),
        "data_js": data_js,
        "payload_js": "Object.assign({}, yearPayloads[currentYear])",
        # Constant uirevision keeps the user's zoom/pan across Plotly.react calls
        # (Plotly only overrides it when the layout's own range value changes).
        "layout_js": "\n        uirevision: 'year-select',",
        "functions_js": _YEAR_SWITCH_JS_TEMPLATE.replace("__AFTER_SWAP__", after_swap_js),
    }


# Multi-year CDF payloads are embedded once per year, so they are compacted: at most
# this many drawn points per curve, pressures to 0.01 psi, probabilities to 1e-4.
# The curves are monotone exceedance steps, so this is visually lossless. Anything
# computed from the samples (displayed FSP, stats) still uses the full data.
YEAR_CDF_MAX_POINTS = 200
YEAR_CDF_X_DECIMALS = 2
YEAR_CDF_Y_DECIMALS = 4


def _compact_curve_points(x_values, y_values, *, x_decimals: Optional[int] = None, y_decimals: Optional[int] = None):
    """Compacted (x, y) lists for multi-year payloads: at most YEAR_CDF_MAX_POINTS points,
    keeping the first and last points and evenly spaced indices in between, then rounded
    (default YEAR_CDF_X_DECIMALS / YEAR_CDF_Y_DECIMALS)."""
    x_decimals = YEAR_CDF_X_DECIMALS if x_decimals is None else x_decimals
    y_decimals = YEAR_CDF_Y_DECIMALS if y_decimals is None else y_decimals
    x_array = np.asarray(x_values, dtype=float)
    y_array = np.asarray(y_values, dtype=float)
    if len(x_array) > YEAR_CDF_MAX_POINTS:
        indices = np.unique(np.round(np.linspace(0, len(x_array) - 1, YEAR_CDF_MAX_POINTS)).astype(int))
        x_array = x_array[indices]
        y_array = y_array[indices]
    return np.round(x_array, x_decimals).tolist(), np.round(y_array, y_decimals).tolist()


def _fill_year_payloads(payloads_by_year: dict, series_ids, missing_entry) -> dict:
    """Give every year an entry for every series id (``missing_entry(id)`` where absent)."""
    return {
        str(year): {series_id: payload.get(series_id) or missing_entry(series_id) for series_id in series_ids}
        for year, payload in payloads_by_year.items()
    }


def _single_series_plotly_html(
    *,
    title: str,
    series_payload: dict,
    default_id: str,
    x_label: str,
    y_label: str,
    auto_color_min=None,
    auto_color_max=None,
    y_range=None,
    x_type: str = "linear",
    y_tickformat: Optional[str] = None,
    year_of_interest: Optional[float] = None,
    show_fsp_background: bool = False,
    show_color_tab: bool = True,
    color_tab_label: str = "Color Range",
    default_color_min: Optional[float] = None,
    default_color_max: Optional[float] = None,
    year_view: Optional[dict] = None,
):
    yv = _year_fragments(year_view, title=title, after_swap_js=_YEAR_REBUILD_LEGEND_JS)
    yv_xaxis_js = (
        "\n          ...(xType === 'log' ? {} : yearRangeOption(function(series) { return [series.x]; }, 0.02, false)),"
        if year_view is not None else ""
    )
    title_html = yv["title_html"]
    payload_json = yv["payload_js"] or json.dumps(series_payload, separators=(",", ":"))
    default_id_json = json.dumps(default_id)
    title_json = json.dumps(title)
    x_label_json = json.dumps(x_label)
    y_label_json = json.dumps(y_label)
    y_range_json = json.dumps(y_range)
    x_type_json = json.dumps(x_type)
    y_tickformat_json = json.dumps(y_tickformat)
    config_json = json.dumps(PLOTLY_CONFIG)
    series_ids_json = json.dumps(list(series_payload.keys()))
    auto_color_min_json = json.dumps(auto_color_min)
    auto_color_max_json = json.dumps(auto_color_max)
    # FSP Through Time: green at 0 (low/safe), red at 1 (high). Other charts use
    # the slip-pressure scale (red at low pressure, green at high).
    active_color_scale = FSP_COLOR_SCALE if show_fsp_background else SLIP_PRESSURE_COLOR_SCALE
    color_scale_json = json.dumps(active_color_scale, separators=(",", ":"))
    colorbar_ramp_css = _colorscale_css_stops(active_color_scale)
    year_of_interest_json = json.dumps(year_of_interest)
    show_fsp_background_json = json.dumps(show_fsp_background)
    show_color_tab_json = json.dumps(show_color_tab)
    # Use explicit defaults when provided; fall back to auto_color_min/max
    init_color_min = default_color_min if default_color_min is not None else auto_color_min
    init_color_max = default_color_max if default_color_max is not None else auto_color_max
    init_color_min_json = json.dumps(init_color_min)
    init_color_max_json = json.dumps(init_color_max)
    # Derive input unit label: empty for FSP (0-1), "psi" for pressure
    color_unit = "" if show_fsp_background else " PSI"
    color_tab_desc = (
        "Adjust the FSP range to control the gradient background coloring. Min and max default to 0 and 1."
        if show_fsp_background
        else "Adjust the deterministic slip-pressure range to dynamically recolor the CDF curves and legend entries."
    )
    color_tab_desc_html = html.escape(color_tab_desc)
    color_tab_label_html = html.escape(color_tab_label)
    # Pre-render conditional HTML fragments to avoid complex f-string logic
    year_toolbar_html = (
        f'<label class="toolbar-year-control">'
        f'<span class="toolbar-year-label">Year of Interest</span>'
        f'<input id="year-input" type="number" class="toolbar-year-input" '
        f'value="{int(year_of_interest)}" oninput="onYearInput()">'
        f'</label>'
    ) if year_of_interest is not None else ""
    color_tab_button_html = (
        '<button type="button" id="colors-tab-button" class="tab-button"'
        ' onclick="switchControlTab(\'colors\')">'
        + color_tab_label_html
        + "</button>"
    ) if show_color_tab else ""
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: {MODERN_PAPER_BG};
      color: {MODERN_TEXT_COLOR};
      font-family: {MODERN_FONT_FAMILY};
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }}
    .viewer {{
      height: 100%;
      min-height: 0;
      display: flex;
      flex-direction: column;
      background: {MODERN_PAPER_BG};
    }}
    .toolbar {{
      display: flex;
      align-items: center;
      gap: 12px;
      min-height: 48px;
      padding: 8px 12px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      box-sizing: border-box;
      background: {MODERN_CONTROL_BG};
      box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
    }}
    .toolbar-title {{
      flex: 1;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 700;
    }}
    .toolbar-status {{
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 13px;
      white-space: nowrap;
    }}
    .content {{
      flex: 1;
      min-height: 0;
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(260px, 320px);
      gap: 12px;
      padding: 12px;
      box-sizing: border-box;
      overflow: hidden;
    }}
    .plot-panel {{
      min-width: 0;
      min-height: 0;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 10px;
      box-shadow: {MODERN_SHADOW};
      overflow: hidden;
      background: {MODERN_PLOT_BG};
    }}
    .plot-stage {{
      width: 100%;
      height: 100%;
      min-height: 0;
    }}
    .legend-panel {{
      min-width: 0;
      min-height: 0;
      display: flex;
      flex-direction: column;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 10px;
      background: {MODERN_CONTROL_BG};
      box-shadow: {MODERN_SHADOW};
      overflow: hidden;
    }}
    .legend-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 12px 6px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      flex: 0 0 auto;
    }}
    .legend-title {{
      font-weight: 700;
    }}
    .tab-strip {{
      display: inline-flex;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .tab-button {{
      font: inherit;
      font-size: 11.5px;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 999px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_MUTED_TEXT_COLOR};
      padding: 4px 10px;
      cursor: pointer;
    }}
    .tab-button.is-active {{
      background: rgba(37, 99, 235, 0.10);
      color: {MODERN_TEXT_COLOR};
      border-color: rgba(37, 99, 235, 0.28);
    }}
    .panel-body {{
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    .tab-panel {{
      display: none;
      flex: 1 1 auto;
      min-height: 0;
      overflow: hidden;
    }}
    .tab-panel.is-active {{
      display: flex;
      flex-direction: column;
    }}
    .control-section {{
      padding: 8px 12px;
      flex: 1 1 auto;
      min-height: 0;
      overflow: auto;
    }}
    .control-title {{
      margin: 0 0 4px;
      font-weight: 700;
      font-size: 12.5px;
    }}
    .legend-all {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      color: {MODERN_MUTED_TEXT_COLOR};
    }}
    .fault-tools {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 12px 6px;
      flex: 0 0 auto;
    }}
    .legend-note {{
      padding: 0 12px 6px;
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 11.5px;
      line-height: 1.4;
    }}
    .range-row {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin-top: 6px;
    }}
    .range-field {{
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 11.5px;
      color: {MODERN_MUTED_TEXT_COLOR};
    }}
    .range-field input {{
      width: 100%;
      min-width: 0;
      box-sizing: border-box;
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 6px 8px;
    }}
    .colorbar {{
      margin-top: 6px;
    }}
    .colorbar-ramp {{
      height: 8px;
      border-radius: 999px;
      border: 1px solid rgba(15, 23, 42, 0.12);
      background: linear-gradient(90deg, {colorbar_ramp_css});
    }}
    .colorbar-values {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      margin-top: 4px;
      font-size: 11px;
      color: {MODERN_MUTED_TEXT_COLOR};
    }}
    .control-actions {{
      display: flex;
      justify-content: flex-end;
      margin-top: 6px;
    }}
    .series-legend {{
      flex: 1;
      min-height: 0;
      overflow-y: auto;
      padding: 2px 6px 8px;
      box-sizing: border-box;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 9px 8px;
      border-radius: 8px;
      cursor: pointer;
    }}
    .legend-item:hover {{
      background: rgba(148, 163, 184, 0.12);
    }}
    .legend-item input {{
      margin: 0;
      flex: 0 0 auto;
    }}
    .legend-swatch {{
      width: 14px;
      height: 14px;
      border-radius: 999px;
      border: 1px solid rgba(15, 23, 42, 0.12);
      flex: 0 0 auto;
    }}
    .legend-label {{
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 13px;
    }}
    .legend-pressure {{
      margin-left: auto;
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 12px;
      white-space: nowrap;
    }}
    .legend-button {{
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 5px 10px;
      cursor: pointer;
    }}
    #plot {{
      width: 100%;
      height: 100%;
    }}
    .toolbar-year-control {{
      display: flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
    }}
    .toolbar-year-label {{
      font-size: 12.5px;
      color: {MODERN_MUTED_TEXT_COLOR};
      white-space: nowrap;
    }}
    .toolbar-year-input {{
      width: 80px;
      font: inherit;
      font-size: 13px;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 4px 8px;
      box-sizing: border-box;
    }}
    @media (max-width: 780px) {{
      .content {{
        grid-template-columns: 1fr;
        grid-template-rows: minmax(260px, 1fr) minmax(180px, 42%);
      }}
      .plot-panel {{
        min-height: 260px;
      }}
      .series-legend {{
        max-height: none;
      }}
    }}
    @media (max-width: 680px) {{
      .toolbar {{
        align-items: flex-start;
        flex-wrap: wrap;
      }}
      .toolbar-status {{
        width: 100%;
      }}
      .range-row {{
        grid-template-columns: 1fr;
      }}
      .legend-header {{
        align-items: flex-start;
        flex-direction: column;
      }}
    }}
{yv['css']}  </style>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <div class="viewer">
    <div class="toolbar">
      <div class="toolbar-title">{title_html}</div>{yv['toolbar']}
      {year_toolbar_html}
      <div id="selection-summary" class="toolbar-status"></div>
    </div>
    <div class="content">
      <div class="plot-panel">
        <div class="plot-stage">
          <div id="plot"></div>
        </div>
      </div>
      <aside class="legend-panel" aria-label="Fault legend and selector">
        <div class="legend-header">
          <div class="legend-title">Controls</div>
          <div class="tab-strip">
            <button type="button" id="faults-tab-button" class="tab-button is-active" onclick="switchControlTab('faults')">Fault Curves</button>
            {color_tab_button_html}
          </div>
        </div>
        <div class="panel-body">
          <section id="faults-tab" class="tab-panel is-active" aria-label="Fault Curves">
            <div class="fault-tools">
              <label class="legend-all">
                <input type="checkbox" id="legend-all" checked onchange="toggleAllFromMaster(this.checked)">
                <span>All faults</span>
              </label>
              <div style="display:flex;gap:6px;">
                <button type="button" class="legend-button" onclick="setAllSelection(true)">Show All</button>
                <button type="button" class="legend-button" onclick="setAllSelection(false)">Clear All</button>
              </div>
            </div>
            <div class="legend-note">Use the checkboxes to compare one or more faults.</div>
            <div id="series-legend" class="series-legend"></div>
          </section>
          <section id="colors-tab" class="tab-panel" aria-label="{color_tab_label_html} Color Range">
            <div class="control-section">
              <div class="control-title">{color_tab_label_html}</div>
              <div class="legend-note">{color_tab_desc_html}</div>
              <div class="colorbar">
                <div class="colorbar-ramp" aria-hidden="true"></div>
                <div class="colorbar-values"><span id="colorbar-min"></span><span id="colorbar-max"></span></div>
              </div>
              <div class="range-row">
                <label class="range-field">Min{color_unit}
                  <input id="pressure-min" type="number" step="any" oninput="handleColorRangeInput()">
                </label>
                <label class="range-field">Max{color_unit}
                  <input id="pressure-max" type="number" step="any" oninput="handleColorRangeInput()">
                </label>
              </div>
              <div class="control-actions">
                <button type="button" class="legend-button" onclick="resetColorRange()">Reset Range</button>
              </div>
            </div>
          </section>
        </div>
      </aside>
    </div>
  </div>
  <script>
{yv['data_js']}    const title = {title_json};
    const seriesPayload = {payload_json};
    const seriesIds = {series_ids_json};
    const defaultId = {default_id_json};
    const xLabel = {x_label_json};
    const yLabel = {y_label_json};
    const yRange = {y_range_json};
    const xType = {x_type_json};
    const yTickformat = {y_tickformat_json};
    const plotConfig = {config_json};
    const colorScale = {color_scale_json};
    const autoColorMin = {auto_color_min_json};
    const autoColorMax = {auto_color_max_json};
    const showFspBackground = {show_fsp_background_json};
    const showColorTab = {show_color_tab_json};
    const initColorMin = {init_color_min_json};
    const initColorMax = {init_color_max_json};
    let currentYearOfInterest = {year_of_interest_json};
    const selectedSeriesIds = new Set(seriesIds.length ? seriesIds : [defaultId]);

    function formatPressure(value) {{
      return Number.isFinite(value) ? value.toLocaleString(undefined, {{ maximumFractionDigits: 2 }}) + ' psi' : '';
    }}

    function switchControlTab(tabName) {{
      const faultsTab = document.getElementById('faults-tab');
      const colorsTab = document.getElementById('colors-tab');
      const faultsButton = document.getElementById('faults-tab-button');
      const colorsButton = document.getElementById('colors-tab-button');
      const showFaults = tabName === 'faults';
      if (faultsTab) faultsTab.classList.toggle('is-active', showFaults);
      if (colorsTab) colorsTab.classList.toggle('is-active', !showFaults);
      if (faultsButton) faultsButton.classList.toggle('is-active', showFaults);
      if (colorsButton) colorsButton.classList.toggle('is-active', !showFaults);
    }}

    function hexToRgb(hex) {{
      const cleaned = String(hex).replace('#', '');
      return [
        parseInt(cleaned.substring(0, 2), 16),
        parseInt(cleaned.substring(2, 4), 16),
        parseInt(cleaned.substring(4, 6), 16)
      ];
    }}

    function mixColor(start, end, ratio) {{
      const a = hexToRgb(start);
      const b = hexToRgb(end);
      return 'rgb(' +
        Math.round(a[0] + (b[0] - a[0]) * ratio) + ',' +
        Math.round(a[1] + (b[1] - a[1]) * ratio) + ',' +
        Math.round(a[2] + (b[2] - a[2]) * ratio) + ')';
    }}

    function initializeColorRange() {{
      const minInput = document.getElementById('pressure-min');
      const maxInput = document.getElementById('pressure-max');
      if (!minInput) return;
      // Prefer explicit initColorMin/Max, fall back to autoColorMin/Max
      const useMin = Number.isFinite(initColorMin) ? initColorMin : autoColorMin;
      const useMax = Number.isFinite(initColorMax) ? initColorMax : autoColorMax;
      minInput.value = Number.isFinite(useMin) ? Number(useMin).toFixed(showFspBackground ? 2 : 3) : '';
      maxInput.value = Number.isFinite(useMax) ? Number(useMax).toFixed(showFspBackground ? 2 : 3) : '';
      updateColorbarLabels();
    }}

    function selectedColorRange() {{
      const minInput = document.getElementById('pressure-min');
      const maxInput = document.getElementById('pressure-max');
      if (!minInput) return {{ minValue: null, maxValue: null, custom: false }};
      const minValue = Number.parseFloat(minInput.value);
      const maxValue = Number.parseFloat(maxInput.value);
      if (Number.isFinite(minValue) && Number.isFinite(maxValue) && maxValue > minValue) {{
        return {{ minValue: minValue, maxValue: maxValue, custom: true }};
      }}
      // Fall back to init defaults
      const fbMin = Number.isFinite(initColorMin) ? initColorMin : autoColorMin;
      const fbMax = Number.isFinite(initColorMax) ? initColorMax : autoColorMax;
      if (Number.isFinite(fbMin) && Number.isFinite(fbMax) && fbMax > fbMin) {{
        return {{ minValue: fbMin, maxValue: fbMax, custom: false }};
      }}
      return {{ minValue: null, maxValue: null, custom: false }};
    }}

    /** Interpolate the colorScale at a normalized 0-1 position. */
    function interpolateColorScale(scale, t) {{
      for (let i = 1; i < scale.length; i++) {{
        if (t <= scale[i][0]) {{
          const stopSpan = scale[i][0] - scale[i - 1][0] || 1;
          const ratio = (t - scale[i - 1][0]) / stopSpan;
          return mixColor(scale[i - 1][1], scale[i][1], ratio);
        }}
      }}
      return scale[scale.length - 1][1];
    }}

    function scaledColor(value) {{
      const colorRange = selectedColorRange();
      const raw = Number(value);
      if (!Number.isFinite(raw) || colorRange.minValue === null || colorRange.maxValue === null) {{
        return '#2563eb';
      }}
      const span = colorRange.maxValue - colorRange.minValue || 1;
      const normalized = Math.max(0, Math.min(1, (raw - colorRange.minValue) / span));
      return interpolateColorScale(colorScale, normalized);
    }}

    function currentSeriesColor(series) {{
      // On FSP background graphs all curves are plotted in dark so they
      // stand out against the colored background.
      if (showFspBackground) return '#1e293b';
      if (Number.isFinite(series.detSlipPressure)) {{
        return scaledColor(series.detSlipPressure);
      }}
      return series.color || '#2563eb';
    }}

    /** Build 50 thin background rect shapes spanning the y-axis gradient. */
    function buildBackgroundShapes() {{
      if (!showFspBackground) return [];
      const colorRange = selectedColorRange();
      if (colorRange.minValue === null) return [];
      const N = 50;
      const shapes = [];
      const span = colorRange.maxValue - colorRange.minValue;
      for (let i = 0; i < N; i++) {{
        const t0 = i / N;
        const t1 = (i + 1) / N;
        const y0 = colorRange.minValue + span * t0;
        const y1 = colorRange.minValue + span * t1;
        shapes.push({{
          type: 'rect',
          xref: 'paper',
          yref: 'y',
          x0: 0, x1: 1,
          y0: y0, y1: y1,
          fillcolor: interpolateColorScale(colorScale, (t0 + t1) / 2),
          opacity: 0.82,
          line: {{ width: 0 }},
          layer: 'below'
        }});
      }}
      return shapes;
    }}

    /** Build a vertical dashed line shape for the year of interest. */
    function buildYearLine() {{
      if (currentYearOfInterest === null || !Number.isFinite(currentYearOfInterest)) return [];
      return [{{
        type: 'line',
        xref: 'x',
        yref: 'paper',
        x0: currentYearOfInterest,
        x1: currentYearOfInterest,
        y0: 0,
        y1: 1,
        line: {{ color: '#16a34a', width: 2, dash: 'dot' }}
      }}];
    }}

    /** Move the year-of-interest line when the toolbar input changes. */
    function onYearInput() {{
      const val = Number.parseFloat(document.getElementById('year-input').value);
      currentYearOfInterest = Number.isFinite(val) ? val : null;
      renderSeries();
    }}

    function formatColorValue(value) {{
      if (!Number.isFinite(value)) return '';
      // FSP background mode: dimensionless 0-1 values; otherwise show "psi"
      return showFspBackground
        ? value.toLocaleString(undefined, {{ maximumFractionDigits: 2 }})
        : formatPressure(value);
    }}

    function updateColorbarLabels() {{
      const colorRange = selectedColorRange();
      const minEl = document.getElementById('colorbar-min');
      const maxEl = document.getElementById('colorbar-max');
      if (!minEl) return;
      minEl.textContent = colorRange.minValue !== null ? formatColorValue(colorRange.minValue) : '';
      maxEl.textContent = colorRange.maxValue !== null ? formatColorValue(colorRange.maxValue) : '';
    }}

    function handleColorRangeInput() {{
      updateColorbarLabels();
      refreshLegendColors();
      renderSeries();
    }}

    function resetColorRange() {{
      initializeColorRange();
      refreshLegendColors();
      renderSeries();
    }}

    function updateSummary() {{
      const summary = document.getElementById('selection-summary');
      summary.textContent = selectedSeriesIds.size + ' of ' + seriesIds.length + ' faults visible';
      const master = document.getElementById('legend-all');
      if (master) {{
        master.checked = seriesIds.length > 0 && selectedSeriesIds.size === seriesIds.length;
        master.indeterminate = selectedSeriesIds.size > 0 && selectedSeriesIds.size < seriesIds.length;
      }}
    }}

    function setAllSelection(checked) {{
      selectedSeriesIds.clear();
      if (checked) {{
        seriesIds.forEach(function(seriesId) {{
          selectedSeriesIds.add(seriesId);
        }});
      }}
      document.querySelectorAll('.series-toggle').forEach(function(input) {{
        input.checked = checked;
      }});
      updateSummary();
      renderSeries();
    }}

    function toggleAllFromMaster(checked) {{
      setAllSelection(checked);
    }}

    function toggleSeries(seriesId, checked) {{
      if (checked) {{
        selectedSeriesIds.add(seriesId);
      }} else {{
        selectedSeriesIds.delete(seriesId);
      }}
      updateSummary();
      renderSeries();
    }}

    function refreshLegendColors() {{
      document.querySelectorAll('.legend-item').forEach(function(item) {{
        const seriesId = item.getAttribute('data-series-id');
        const swatch = item.querySelector('.legend-swatch');
        const series = seriesPayload[seriesId] || {{}};
        if (swatch) {{
          swatch.style.backgroundColor = currentSeriesColor(series);
        }}
      }});
    }}

    function populateLegend() {{
      const legend = document.getElementById('series-legend');
      legend.innerHTML = '';
      seriesIds.forEach(function(seriesId) {{
        const series = seriesPayload[seriesId] || {{}};
        const label = document.createElement('label');
        label.className = 'legend-item';
        label.setAttribute('data-series-id', seriesId);

        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.className = 'series-toggle';
        checkbox.checked = selectedSeriesIds.has(seriesId);
        checkbox.addEventListener('change', function() {{
          toggleSeries(seriesId, checkbox.checked);
        }});

        const swatch = document.createElement('span');
        swatch.className = 'legend-swatch';
        swatch.style.backgroundColor = currentSeriesColor(series);

        const text = document.createElement('span');
        text.className = 'legend-label';
        text.textContent = series.label || seriesId;

        label.appendChild(checkbox);
        label.appendChild(swatch);
        label.appendChild(text);

        if (Number.isFinite(series.detSlipPressure)) {{
          const pressure = document.createElement('span');
          pressure.className = 'legend-pressure';
          pressure.textContent = formatPressure(series.detSlipPressure);
          label.appendChild(pressure);
        }}

        legend.appendChild(label);
      }});
      updateSummary();
    }}

    function renderSeries() {{
      const activeSeriesIds = seriesIds.filter(function(seriesId) {{
        return selectedSeriesIds.has(seriesId);
      }});
      const traces = activeSeriesIds.map(function(seriesId) {{
        const series = seriesPayload[seriesId] || seriesPayload[defaultId];
        return {{
          x: series.x,
          y: series.y,
          mode: series.mode || 'lines',
          type: 'scatter',
          name: series.label || seriesId,
          line: {{ width: activeSeriesIds.length > 8 ? 2.1 : 2.7, color: currentSeriesColor(series) }},
          marker: {{ size: activeSeriesIds.length > 8 ? 0 : 5.5, line: {{ width: 1, color: '#ffffff' }} }},
          hovertemplate: series.hovertemplate || '%{{x}}<br>%{{y}}<extra></extra>'
        }};
      }});
      const layout = {{
        autosize: true,
        template: 'plotly_white',
        margin: {{ l: 74, r: 34, t: 34, b: 64 }},
        font: {{ family: '{MODERN_FONT_FAMILY}', size: 12, color: '{MODERN_TEXT_COLOR}' }},
        paper_bgcolor: '{MODERN_PLOT_BG}',
        plot_bgcolor: '{MODERN_PLOT_BG}',
        showlegend: false,
        hovermode: 'closest',{yv['layout_js']}
        annotations: activeSeriesIds.length ? [] : [{{
          text: 'Select at least one fault from the legend to display its curve.',
          x: 0.5,
          y: 0.5,
          xref: 'paper',
          yref: 'paper',
          showarrow: false,
          font: {{ size: 14, color: '{MODERN_MUTED_TEXT_COLOR}' }}
        }}],
        xaxis: {{{yv_xaxis_js}
          title: {{ text: xLabel, standoff: 10, font: {{ color: '{MODERN_MUTED_TEXT_COLOR}' }} }},
          type: xType,
          showgrid: true,
          gridcolor: '{MODERN_GRID_COLOR}',
          linecolor: '{MODERN_GRID_COLOR}',
          tickcolor: '{MODERN_GRID_COLOR}',
          tickfont: {{ color: '{MODERN_AXIS_COLOR}' }},
          zeroline: false,
          automargin: true
        }},
        yaxis: {{
          title: {{ text: yLabel, standoff: 12, font: {{ color: '{MODERN_MUTED_TEXT_COLOR}' }} }},
          range: yRange || undefined,
          tickformat: yTickformat || undefined,
          showgrid: true,
          gridcolor: '{MODERN_GRID_COLOR}',
          linecolor: '{MODERN_GRID_COLOR}',
          tickcolor: '{MODERN_GRID_COLOR}',
          tickfont: {{ color: '{MODERN_AXIS_COLOR}' }},
          zeroline: false,
          automargin: true
        }},
        shapes: [...buildBackgroundShapes(), ...buildYearLine()]
      }};
      Plotly.react(document.getElementById('plot'), traces, layout, plotConfig);
    }}
{yv['functions_js']}
    initializeColorRange();
    populateLegend();
    renderSeries();
    window.addEventListener('resize', function() {{
      Plotly.Plots.resize(document.getElementById('plot'));
    }});
  </script>
</body>
</html>
"""


def _multi_curve_selector_plotly_html(
    *,
    title: str,
    series_payload: dict,
    x_label: str,
    y_label: str,
    selector_title: str,
    selector_subject_plural: str,
    selector_empty_message: str,
    preferred_plot_height: str = "clamp(360px, 54vh, 500px)",
    x_range=None,
    x_dtick=None,
    y_dtick=None,
    year_view: Optional[dict] = None,
    year_no_data_message: Optional[str] = None,
):
    """``year_no_data_message`` (year mode only) replaces an empty plot when none of the
    selected series has points in the chosen year; ``{year}`` is replaced with that year."""
    yv = _year_fragments(year_view, title=title, after_swap_js="      renderSeries();")
    yv_yaxis_js = (
        "\n          ...yearRangeOption(function(series) { return [series.y]; }, 0.05, true),"
        if year_view is not None else ""
    )
    empty_condition_js = "activeSeriesIds.length"
    empty_text_js = "selectorEmptyMessage"
    if year_view is not None and year_no_data_message:
        yv = dict(yv)
        yv["functions_js"] += (
            f"\n    const yearNoDataMessage = {json.dumps(year_no_data_message)};\n"
            "    function seriesHasPoints(seriesId) {\n"
            "      const series = seriesPayload[seriesId];\n"
            "      return !!(series && series.x && series.x.length);\n"
            "    }\n"
        )
        empty_condition_js = "activeSeriesIds.some(seriesHasPoints)"
        empty_text_js = (
            "(activeSeriesIds.length ? yearNoDataMessage.split('{year}').join(currentYear) : selectorEmptyMessage)"
        )
    title_html = yv["title_html"]
    payload_json = yv["payload_js"] or json.dumps(series_payload, separators=(",", ":"))
    title_json = json.dumps(title)
    x_label_json = json.dumps(x_label)
    y_label_json = json.dumps(y_label)
    selector_subject_plural_json = json.dumps(selector_subject_plural)
    selector_empty_message_json = json.dumps(selector_empty_message)
    config_json = json.dumps(PLOTLY_CONFIG)
    series_ids_json = json.dumps(list(series_payload.keys()))
    x_range_json = json.dumps(x_range)
    x_dtick_json = json.dumps(x_dtick)
    y_dtick_json = json.dumps(y_dtick)
    plot_height_css = preferred_plot_height
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: {MODERN_PAPER_BG};
      color: {MODERN_TEXT_COLOR};
      font-family: {MODERN_FONT_FAMILY};
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }}
    .viewer {{
      height: 100%;
      min-height: 0;
      display: flex;
      flex-direction: column;
      background: {MODERN_PAPER_BG};
    }}
    .toolbar {{
      display: flex;
      align-items: center;
      gap: 12px;
      min-height: 48px;
      padding: 8px 12px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      box-sizing: border-box;
      background: {MODERN_CONTROL_BG};
      box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
    }}
    .toolbar-title {{
      flex: 1;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 700;
    }}
    .toolbar-status {{
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 13px;
      white-space: nowrap;
    }}
    .content {{
      flex: 1;
      min-height: 0;
      display: flex;
      flex-direction: row;
      gap: 12px;
      padding: 12px;
      box-sizing: border-box;
      overflow: hidden;
    }}
    .plot-panel {{
      flex: 1 1 auto;
      min-width: 0;
      min-height: 0;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 10px;
      box-shadow: {MODERN_SHADOW};
      overflow: hidden;
      background: {MODERN_PLOT_BG};
    }}
    .plot-stage {{
      width: 100%;
      height: 100%;
      min-height: 100%;
    }}
    .selector-panel {{
      flex: 0 0 clamp(300px, 28vw, 360px);
      min-width: clamp(300px, 28vw, 360px);
      min-height: 0;
      display: flex;
      flex-direction: column;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 10px;
      background: {MODERN_CONTROL_BG};
      box-shadow: {MODERN_SHADOW};
      overflow: hidden;
    }}
    .selector-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 12px 6px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      flex: 0 0 auto;
    }}
    .selector-title {{
      font-weight: 700;
    }}
    .selector-body {{
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    .selector-tools {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 12px 6px;
      flex: 0 0 auto;
    }}
    .selector-actions {{
      display: inline-flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .selector-note {{
      padding: 0 12px 6px;
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 11.5px;
      line-height: 1.4;
      flex: 0 0 auto;
    }}
    .selector-master {{
      padding: 0 12px 6px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      flex: 0 0 auto;
    }}
    .legend-all {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      color: {MODERN_MUTED_TEXT_COLOR};
    }}
    .legend-button {{
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 5px 10px;
      cursor: pointer;
    }}
    .series-legend {{
      flex: 1;
      min-height: 0;
      overflow-y: auto;
      padding: 6px;
      box-sizing: border-box;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 9px 8px;
      border-radius: 8px;
      cursor: pointer;
    }}
    .legend-item:hover {{
      background: rgba(148, 163, 184, 0.12);
    }}
    .legend-item input {{
      margin: 0;
      flex: 0 0 auto;
    }}
    .legend-swatch {{
      width: 14px;
      height: 14px;
      border-radius: 999px;
      border: 1px solid rgba(15, 23, 42, 0.12);
      flex: 0 0 auto;
    }}
    .legend-label {{
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 13px;
      flex: 1 1 auto;
    }}
    #plot {{
      width: 100%;
      height: 100%;
    }}
    @media (max-width: 780px) {{
      .content {{
        flex-direction: column;
      }}
      .plot-stage {{
        min-height: 260px;
      }}
      .plot-panel {{
        flex: 1 1 55%;
        min-height: 260px;
        max-height: 62%;
      }}
      .selector-panel {{
        flex: 1 1 45%;
        min-height: 200px;
        min-width: 0;
        width: 100%;
      }}
      .selector-header {{
        align-items: flex-start;
        flex-direction: column;
      }}
      .selector-note {{
        padding-bottom: 4px;
      }}
      .legend-item {{
        padding: 7px 8px;
      }}
      .series-legend {{
        flex: 1 1 auto;
        min-height: 140px;
        overflow-y: auto;
        -webkit-overflow-scrolling: touch;
      }}
    }}
    @media (max-width: 680px) {{
      .toolbar {{
        align-items: flex-start;
        flex-wrap: wrap;
      }}
      .toolbar-status {{
        width: 100%;
      }}
    }}
{yv['css']}  </style>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <div class="viewer">
    <div class="toolbar">
      <div class="toolbar-title">{title_html}</div>{yv['toolbar']}
      <div id="selection-summary" class="toolbar-status"></div>
    </div>
    <div class="content">
      <div class="plot-panel">
        <div class="plot-stage">
          <div id="plot"></div>
        </div>
      </div>
      <aside class="selector-panel" aria-label="{html.escape(selector_title)}">
        <div class="selector-header">
          <div class="selector-title">{html.escape(selector_title)}</div>
        </div>
        <div class="selector-body">
          <div class="selector-tools">
            <div class="selector-actions">
              <button type="button" class="legend-button" onclick="setAllSelection(true)">Show All</button>
              <button type="button" class="legend-button" onclick="setAllSelection(false)">Hide All</button>
            </div>
          </div>
          <div class="selector-note">Use the checkboxes to compare one or more {html.escape(selector_subject_plural)}.</div>
          <div class="selector-master">
            <label class="legend-all">
              <input type="checkbox" id="legend-all" checked onchange="toggleAllFromMaster(this.checked)">
              <span>All {html.escape(selector_subject_plural)}</span>
            </label>
          </div>
          <div id="series-legend" class="series-legend"></div>
        </div>
      </aside>
    </div>
  </div>
  <script>
{yv['data_js']}    const title = {title_json};
    const seriesPayload = {payload_json};
    const seriesIds = {series_ids_json};
    const xLabel = {x_label_json};
    const yLabel = {y_label_json};
    const xRange = {x_range_json};
    const xDtick = {x_dtick_json};
    const yDtick = {y_dtick_json};
    const selectorSubjectPlural = {selector_subject_plural_json};
    const selectorEmptyMessage = {selector_empty_message_json};
    const plotConfig = {config_json};
    const selectedSeriesIds = new Set(seriesIds);

    function updateSummary() {{
      const summary = document.getElementById('selection-summary');
      summary.textContent = selectedSeriesIds.size + ' of ' + seriesIds.length + ' ' + selectorSubjectPlural + ' visible';
      const master = document.getElementById('legend-all');
      if (master) {{
        master.checked = seriesIds.length > 0 && selectedSeriesIds.size === seriesIds.length;
        master.indeterminate = selectedSeriesIds.size > 0 && selectedSeriesIds.size < seriesIds.length;
      }}
    }}

    function setAllSelection(checked) {{
      selectedSeriesIds.clear();
      if (checked) {{
        seriesIds.forEach(function(seriesId) {{
          selectedSeriesIds.add(seriesId);
        }});
      }}
      document.querySelectorAll('.series-toggle').forEach(function(input) {{
        input.checked = checked;
      }});
      updateSummary();
      renderSeries();
    }}

    function toggleAllFromMaster(checked) {{
      setAllSelection(checked);
    }}

    function toggleSeries(seriesId, checked) {{
      if (checked) {{
        selectedSeriesIds.add(seriesId);
      }} else {{
        selectedSeriesIds.delete(seriesId);
      }}
      updateSummary();
      renderSeries();
    }}

    function populateLegend() {{
      const legend = document.getElementById('series-legend');
      legend.innerHTML = '';
      seriesIds.forEach(function(seriesId) {{
        const series = seriesPayload[seriesId] || {{}};
        const label = document.createElement('label');
        label.className = 'legend-item';
        label.setAttribute('data-series-id', seriesId);

        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.className = 'series-toggle';
        checkbox.checked = selectedSeriesIds.has(seriesId);
        checkbox.addEventListener('change', function() {{
          toggleSeries(seriesId, checkbox.checked);
        }});

        const swatch = document.createElement('span');
        swatch.className = 'legend-swatch';
        swatch.style.backgroundColor = series.color || '#2563eb';

        const text = document.createElement('span');
        text.className = 'legend-label';
        text.textContent = series.label || seriesId;

        label.appendChild(checkbox);
        label.appendChild(swatch);
        label.appendChild(text);
        legend.appendChild(label);
      }});
      updateSummary();
    }}

    function renderSeries() {{
      const activeSeriesIds = seriesIds.filter(function(seriesId) {{
        return selectedSeriesIds.has(seriesId);
      }});
      const traces = activeSeriesIds.map(function(seriesId) {{
        const series = seriesPayload[seriesId] || {{}};
        return {{
          x: series.x,
          y: series.y,
          mode: series.mode || 'lines',
          type: 'scatter',
          name: series.label || seriesId,
          line: {{ width: activeSeriesIds.length > 8 ? 2.1 : 2.7, color: series.color || '#2563eb' }},
          hovertemplate: series.hovertemplate || '%{{x}}<br>%{{y}}<extra></extra>'
        }};
      }});
      const layout = {{
        autosize: true,
        template: 'plotly_white',
        margin: {{ l: 74, r: 34, t: 34, b: 64 }},
        font: {{ family: '{MODERN_FONT_FAMILY}', size: 12, color: '{MODERN_TEXT_COLOR}' }},
        paper_bgcolor: '{MODERN_PLOT_BG}',
        plot_bgcolor: '{MODERN_PLOT_BG}',
        showlegend: false,
        hovermode: 'closest',{yv['layout_js']}
        annotations: {empty_condition_js} ? [] : [{{
          text: {empty_text_js},
          x: 0.5,
          y: 0.5,
          xref: 'paper',
          yref: 'paper',
          showarrow: false,
          font: {{ size: 14, color: '{MODERN_MUTED_TEXT_COLOR}' }}
        }}],
        xaxis: {{
          title: {{ text: xLabel, standoff: 10, font: {{ color: '{MODERN_MUTED_TEXT_COLOR}' }} }},
          showgrid: true,
          gridcolor: '{MODERN_GRID_COLOR}',
          linecolor: '{MODERN_GRID_COLOR}',
          tickcolor: '{MODERN_GRID_COLOR}',
          tickfont: {{ color: '{MODERN_AXIS_COLOR}' }},
          zeroline: false,
          automargin: true,
          rangemode: 'tozero',
          ...(xRange ? {{ range: xRange }} : {{}}),
          ...(xDtick !== null ? {{ tick0: 0, dtick: xDtick }} : {{}})
        }},
        yaxis: {{{yv_yaxis_js}
          title: {{ text: yLabel, standoff: 12, font: {{ color: '{MODERN_MUTED_TEXT_COLOR}' }} }},
          showgrid: true,
          gridcolor: '{MODERN_GRID_COLOR}',
          linecolor: '{MODERN_GRID_COLOR}',
          tickcolor: '{MODERN_GRID_COLOR}',
          tickfont: {{ color: '{MODERN_AXIS_COLOR}' }},
          zeroline: false,
          automargin: true,
          rangemode: 'tozero',
          ...(yDtick !== null ? {{ tick0: 0, dtick: yDtick }} : {{}})
        }}
      }};
      Plotly.react(document.getElementById('plot'), traces, layout, plotConfig);
    }}
{yv['functions_js']}
    populateLegend();
    renderSeries();
    window.addEventListener('resize', function() {{
      Plotly.Plots.resize(document.getElementById('plot'));
    }});
  </script>
</body>
</html>
"""


def _paired_hydrology_geomechanics_cdf_html(
    *,
    title: str,
    series_payload: dict,
    default_id: str,
    year_view: Optional[dict] = None,
):
    yv = _year_fragments(year_view, title=title, after_swap_js=_YEAR_REBUILD_LEGEND_JS)
    yv_xaxis_js = (
        "\n          ...yearRangeOption(function(series) { return ["
        "series.hydrology ? series.hydrology.x : [], series.geomechanics ? series.geomechanics.x : []"
        "]; }, 0.02, false),"
        if year_view is not None else ""
    )
    # A fault with no hydrology CDF in the shown year has no FSP for that year.
    yv_format_fsp_js = (
        "\n      if (value === null || value === undefined) return 'n/a';"
        if year_view is not None else ""
    )
    title_html = yv["title_html"]
    title_json = json.dumps(title)
    payload_json = yv["payload_js"] or json.dumps(series_payload, separators=(",", ":"))
    series_ids_json = json.dumps(list(series_payload.keys()))
    default_id_json = json.dumps(default_id)
    config_json = json.dumps(PLOTLY_CONFIG)
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: {MODERN_PAPER_BG};
      color: {MODERN_TEXT_COLOR};
      font-family: {MODERN_FONT_FAMILY};
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }}
    .viewer {{
      height: 100%;
      min-height: 0;
      display: flex;
      flex-direction: column;
      background: {MODERN_PAPER_BG};
    }}
    .toolbar {{
      display: flex;
      align-items: center;
      gap: 12px;
      min-height: 48px;
      padding: 8px 12px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      box-sizing: border-box;
      background: {MODERN_CONTROL_BG};
      box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
    }}
    .toolbar-title {{
      flex: 1;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 700;
    }}
    .toolbar-status {{
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 13px;
      white-space: nowrap;
    }}
    .toolbar-controls {{
      display: flex;
      align-items: center;
      gap: 6px;
      flex: 0 0 auto;
    }}
    .ctrl-label {{
      font-size: 12px;
      color: {MODERN_MUTED_TEXT_COLOR};
      white-space: nowrap;
    }}
    .ctrl-input {{
      width: 90px;
      padding: 3px 6px;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 5px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      font-size: 12px;
    }}
    .content {{
      flex: 1;
      min-height: 0;
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(280px, 340px);
      grid-template-rows: minmax(0, 1fr);
      grid-template-areas:
        "plot selector";
      gap: 12px;
      padding: 12px;
      box-sizing: border-box;
      overflow: hidden;
    }}
    .plot-panel {{
      grid-area: plot;
      min-width: 0;
      min-height: 0;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 10px;
      box-shadow: {MODERN_SHADOW};
      overflow: hidden;
      background: {MODERN_PLOT_BG};
    }}
    .plot-stage {{
      width: 100%;
      height: 100%;
      min-height: 0;
    }}
    .selector-panel {{
      grid-area: selector;
      min-height: 0;
      display: flex;
      flex-direction: column;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 10px;
      background: {MODERN_CONTROL_BG};
      box-shadow: {MODERN_SHADOW};
      overflow: hidden;
    }}
    .selector-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 12px 6px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      flex: 0 0 auto;
    }}
    .selector-title {{
      font-weight: 700;
    }}
    .selector-actions {{
      display: inline-flex;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .sort-control {{
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 5px 8px;
      min-width: 170px;
    }}
    .legend-button {{
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 5px 10px;
      cursor: pointer;
    }}
    .selector-note {{
      padding: 8px 12px 4px;
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 11.5px;
      line-height: 1.4;
      flex: 0 0 auto;
    }}
    .series-legend {{
      flex: 1;
      min-height: 0;
      overflow-y: auto;
      padding: 2px 6px 8px;
      box-sizing: border-box;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 9px 8px;
      border-radius: 8px;
      cursor: pointer;
    }}
    .legend-item:hover {{
      background: rgba(148, 163, 184, 0.12);
    }}
    .legend-item input {{
      margin: 0;
      flex: 0 0 auto;
    }}
    .legend-swatch {{
      width: 14px;
      height: 14px;
      border-radius: 999px;
      border: 1px solid rgba(15, 23, 42, 0.12);
      background: #2563eb;
      flex: 0 0 auto;
    }}
    .legend-label {{
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 13px;
      flex: 1 1 auto;
    }}
    .legend-fsp {{
      margin-left: auto;
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 12px;
      white-space: nowrap;
    }}
    #plot {{
      width: 100%;
      height: 100%;
    }}
    @media (max-width: 780px) {{
      .content {{
        grid-template-columns: 1fr;
        grid-template-rows: minmax(260px, 1fr) auto minmax(180px, 36%);
        grid-template-areas:
          "plot"
          "summary"
          "selector";
      }}
      .plot-panel {{
        min-height: 260px;
      }}
      .series-legend {{
        max-height: none;
      }}
    }}
{yv['css']}  </style>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <div class="viewer">
    <div class="toolbar">
      <div class="toolbar-title">{title_html}</div>{yv['toolbar']}
      <div class="toolbar-controls">
        <label class="ctrl-label" for="max-delta-pp">Max Delta PP (psi):</label>
        <input type="number" id="max-delta-pp" class="ctrl-input"
               placeholder="Auto" min="0" step="100"
               onchange="applyMaxDeltaPP()">
        <button type="button" class="legend-button" onclick="resetXAxisRange()">Reset</button>
      </div>
      <div id="selection-summary" class="toolbar-status"></div>
    </div>
    <div class="content">
      <div class="plot-panel">
        <div class="plot-stage">
          <div id="plot"></div>
        </div>
      </div>
      <aside class="selector-panel" aria-label="Fault legend and selector">
        <div class="selector-header">
          <div class="selector-title">Fault Curves</div>
          <div class="selector-actions">
            <select id="sort-control" class="sort-control" onchange="handleSortChange(this.value)" aria-label="Sort faults">
              <option value="fsp">Sort by FSP</option>
              <option value="hydrologyMax">Sort by max pressure</option>
              <option value="geoMedian">Sort by P50 slip pressure</option>
              <option value="label">Sort by fault ID</option>
            </select>
            <button type="button" class="legend-button" onclick="showFocusedOnly()">Selected Only</button>
            <button type="button" class="legend-button" onclick="setAllSelection(true)">Show All</button>
            <button type="button" class="legend-button" onclick="setAllSelection(false)">Clear All</button>
          </div>
        </div>
        <div class="selector-note">Solid blue curves show hydrology pressure exceedance. Dashed curves show the Step 3 geomechanics fault-slip CDF, colored green&rarr;red by each fault's FSP.</div>
        <div id="series-legend" class="series-legend"></div>
      </aside>
    </div>
  </div>
  <script>
{yv['data_js']}    const title = {title_json};
    const seriesPayload = {payload_json};
    const seriesIds = {series_ids_json};
    const defaultId = {default_id_json};
    const plotConfig = {config_json};
    const selectedSeriesIds = new Set(defaultId ? [defaultId] : seriesIds.slice(0, 1));
    let focusedSeriesId = defaultId || (seriesIds.length ? seriesIds[0] : null);
    let currentSort = 'fsp';
    let maxDeltaPP = null;

    function updateSummary() {{
      const summary = document.getElementById('selection-summary');
      summary.textContent = selectedSeriesIds.size + ' of ' + seriesIds.length + ' faults visible';
    }}

    function formatFsp(value) {{{yv_format_fsp_js}
      return Number.isFinite(value) ? value.toFixed(2) : '0.00';
    }}

    function formatPsi(value) {{
      return Number.isFinite(value) ? value.toLocaleString(undefined, {{ maximumFractionDigits: 1 }}) + ' psi' : 'n/a';
    }}

    function applyMaxDeltaPP() {{
      const val = parseFloat(document.getElementById('max-delta-pp').value);
      maxDeltaPP = (Number.isFinite(val) && val > 0) ? val : null;
      renderSeries();
    }}

    function resetXAxisRange() {{
      maxDeltaPP = null;
      document.getElementById('max-delta-pp').value = '';
      renderSeries();
    }}

    function sortedSeriesIds() {{
      const ids = seriesIds.slice();
      ids.sort(function(a, b) {{
        const sa = seriesPayload[a] || {{}};
        const sb = seriesPayload[b] || {{}};
        const ast = sa.stats || {{}};
        const bst = sb.stats || {{}};
        if (currentSort === 'hydrologyMax') return (bst.hydrologyMax || 0) - (ast.hydrologyMax || 0);
        if (currentSort === 'geoMedian') return (ast.geomechanicsP50 || 0) - (bst.geomechanicsP50 || 0);
        if (currentSort === 'label') return String(sa.label || a).localeCompare(String(sb.label || b));
        return (sb.fsp || 0) - (sa.fsp || 0);
      }});
      return ids;
    }}

    function handleSortChange(value) {{
      currentSort = value || 'fsp';
      populateLegend();
    }}

    function setAllSelection(checked) {{
      selectedSeriesIds.clear();
      if (checked) {{
        seriesIds.forEach(function(seriesId) {{
          selectedSeriesIds.add(seriesId);
        }});
      }}
      document.querySelectorAll('.series-toggle').forEach(function(input) {{
        input.checked = checked;
      }});
      updateSummary();
      renderSeries();
    }}

    function showFocusedOnly() {{
      selectedSeriesIds.clear();
      if (focusedSeriesId) selectedSeriesIds.add(focusedSeriesId);
      document.querySelectorAll('.series-toggle').forEach(function(input) {{
        input.checked = input.getAttribute('data-series-id') === focusedSeriesId;
      }});
      updateSummary();
      renderSeries();
    }}

    function toggleSeries(seriesId, checked) {{
      if (checked) {{
        selectedSeriesIds.add(seriesId);
        focusedSeriesId = seriesId;
      }} else {{
        selectedSeriesIds.delete(seriesId);
      }}
      updateSummary();
      renderSeries();
    }}

    function populateLegend() {{
      const legend = document.getElementById('series-legend');
      legend.innerHTML = '';
      sortedSeriesIds().forEach(function(seriesId) {{
        const series = seriesPayload[seriesId] || {{}};
        const label = document.createElement('label');
        label.className = 'legend-item';
        label.setAttribute('data-series-id', seriesId);

        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.className = 'series-toggle';
        checkbox.checked = selectedSeriesIds.has(seriesId);
        checkbox.setAttribute('data-series-id', seriesId);
        checkbox.addEventListener('change', function() {{
          toggleSeries(seriesId, checkbox.checked);
        }});

        const swatch = document.createElement('span');
        swatch.className = 'legend-swatch';
        swatch.style.background = series.color || '#2563eb';

        const text = document.createElement('span');
        text.className = 'legend-label';
        text.textContent = series.label || seriesId;

        const fsp = document.createElement('span');
        fsp.className = 'legend-fsp';
        fsp.textContent = 'FSP ' + formatFsp(series.fsp);

        label.appendChild(checkbox);
        label.appendChild(swatch);
        label.appendChild(text);
        label.appendChild(fsp);
        legend.appendChild(label);
      }});
      updateSummary();
    }}

    function renderSeries() {{
      const activeSeriesIds = seriesIds.filter(function(seriesId) {{
        return selectedSeriesIds.has(seriesId);
      }});
      const traces = [];
      activeSeriesIds.forEach(function(seriesId) {{
        const series = seriesPayload[seriesId] || {{}};
        if (series.hydrology) {{
          traces.push({{
            x: series.hydrology.x,
            y: series.hydrology.y,
            mode: 'lines',
            type: 'scatter',
            name: 'Hydrology pressure exceedance - ' + (series.label || seriesId),
            line: {{ width: activeSeriesIds.length > 8 ? 2.0 : 2.7, color: '#2563eb' }},
            hovertemplate: 'Fault: ' + (series.label || seriesId) + '<br>Hydrology pressure: %{{x:,.2f}} psi<br>Exceedance probability: %{{y:.3f}}<br>FSP: ' + formatFsp(series.fsp) + '<extra></extra>'
          }});
        }}
        if (series.geomechanics) {{
          traces.push({{
            x: series.geomechanics.x,
            y: series.geomechanics.y,
            mode: 'lines',
            type: 'scatter',
            name: 'Geomechanics fault-slip CDF - ' + (series.label || seriesId),
            line: {{ width: activeSeriesIds.length > 8 ? 1.8 : 2.4, color: series.color || '#475569', dash: 'dash' }},
            hovertemplate: 'Fault: ' + (series.label || seriesId) + '<br>Geomechanics slip pressure: %{{x:,.2f}} psi<br>Slip potential: %{{y:.3f}}<br>FSP: ' + formatFsp(series.fsp) + '<extra></extra>'
          }});
        }}
      }});
      const layout = {{
        autosize: true,
        template: 'plotly_white',
        margin: {{ l: 74, r: 34, t: 34, b: 64 }},
        font: {{ family: '{MODERN_FONT_FAMILY}', size: 12, color: '{MODERN_TEXT_COLOR}' }},
        paper_bgcolor: '{MODERN_PLOT_BG}',
        plot_bgcolor: '{MODERN_PLOT_BG}',
        showlegend: false,
        hovermode: 'closest',{yv['layout_js']}
        annotations: activeSeriesIds.length ? [] : [{{
          text: 'Select at least one fault from the legend to display its curves.',
          x: 0.5,
          y: 0.5,
          xref: 'paper',
          yref: 'paper',
          showarrow: false,
          font: {{ size: 14, color: '{MODERN_MUTED_TEXT_COLOR}' }}
        }}],
        xaxis: {{{yv_xaxis_js}
          title: {{ text: 'Pore Pressure on fault (psi)', standoff: 10, font: {{ color: '{MODERN_MUTED_TEXT_COLOR}' }} }},
          showgrid: true,
          gridcolor: '{MODERN_GRID_COLOR}',
          linecolor: '{MODERN_GRID_COLOR}',
          tickcolor: '{MODERN_GRID_COLOR}',
          tickfont: {{ color: '{MODERN_AXIS_COLOR}' }},
          zeroline: false,
          automargin: true,
          ...(maxDeltaPP !== null ? {{ range: [0, maxDeltaPP] }} : {{}})
        }},
        yaxis: {{
          title: {{ text: 'Probability', standoff: 12, font: {{ color: '{MODERN_MUTED_TEXT_COLOR}' }} }},
          range: [0, 1],
          tickformat: '.2f',
          showgrid: true,
          gridcolor: '{MODERN_GRID_COLOR}',
          linecolor: '{MODERN_GRID_COLOR}',
          tickcolor: '{MODERN_GRID_COLOR}',
          tickfont: {{ color: '{MODERN_AXIS_COLOR}' }},
          zeroline: false,
          automargin: true
        }}
      }};
      Plotly.react(document.getElementById('plot'), traces, layout, plotConfig);
    }}
{yv['functions_js']}
    populateLegend();
    renderSeries();
    window.addEventListener('resize', function() {{
      Plotly.Plots.resize(document.getElementById('plot'));
    }});
  </script>
</body>
</html>
"""


def _cdf_series_entry(fault_id: str, fault_df: Optional[pd.DataFrame], *, compact: bool = False) -> dict:
    """One fault's CDF payload; ``fault_df=None`` gives an empty series (no data that year).

    ``compact`` (multi-year payloads) caps and rounds the drawn points; see _compact_curve_points.
    """
    det_slip_pressure = None
    if fault_df is None:
        x_values, y_values = [], []
    else:
        fault_df = fault_df.sort_values("slip_pressure")
        if "det_slip_pressure" in fault_df.columns:
            det_values = pd.to_numeric(fault_df["det_slip_pressure"], errors="coerce").dropna()
            if not det_values.empty:
                det_slip_pressure = round(float(det_values.iloc[0]), 6)
        if compact:
            x_values, y_values = _compact_curve_points(fault_df["slip_pressure"], fault_df["probability"])
        else:
            x_values = fault_df["slip_pressure"].round(6).tolist()
            y_values = fault_df["probability"].round(6).tolist()
    return {
        "label": str(fault_id),
        "x": x_values,
        "y": y_values,
        "mode": "lines",
        "hovertemplate": "Pressure: %{x:,.2f} psi<br>Probability: %{y:.3f}<extra></extra>",
        "detSlipPressure": det_slip_pressure,
    }


def _cdf_series_payload(graph_df: pd.DataFrame, *, compact: bool = False) -> dict:
    return {
        str(fault_id): _cdf_series_entry(str(fault_id), fault_df, compact=compact)
        for fault_id, fault_df in graph_df.groupby(graph_df["ID"].astype(str), sort=True)
    }


def _series_colors_across_years(year_payloads: dict, series_ids) -> dict:
    """Per-year series colours on one deterministic slip-pressure scale spanning all years.

    Series without a deterministic pressure keep one fixed palette colour in every year.
    """
    fallback = {series_id: SCIENTIFIC_COLORS[index % len(SCIENTIFIC_COLORS)] for index, series_id in enumerate(series_ids)}
    values = []
    for payload in year_payloads.values():
        for entry in payload.values():
            try:
                values.append(float(entry.get("detSlipPressure")))
            except (TypeError, ValueError):
                continue
    values = [value for value in values if np.isfinite(value)]
    if not values:
        return {year_key: dict(fallback) for year_key in year_payloads}
    min_value, max_value = min(values), max(values)
    span = max_value - min_value
    colors = {}
    for year_key, payload in year_payloads.items():
        colors[year_key] = {}
        for series_id in series_ids:
            value = payload.get(series_id, {}).get("detSlipPressure")
            if value is None:
                colors[year_key][series_id] = fallback[series_id]
                continue
            normalized = 0.5 if span <= 0 else (float(value) - min_value) / span
            colors[year_key][series_id] = _interpolate_colorscale(SLIP_PRESSURE_COLOR_SCALE, normalized)
    return colors


def save_cdf_artifact(
    helper,
    step_index: int,
    cdf_df: pd.DataFrame,
    *,
    artifact_key: str,
    title: str,
    pressure_label: str,
    probability_label: str,
    display_order: int,
    show_color_tab: bool = True,
    color_tab_label: str = "Pore Pressure to Slip",
    selected_year: int | None = None,
):
    """Save a per-fault CDF chart.

    With two or more distinct years in an optional ``Year`` column of ``cdf_df``, the page
    gets a year dropdown opening on ``default_year(years, selected_year)``.
    """
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        if not has_columns(cdf_df, ["ID", "slip_pressure", "probability"]):
            add_graph_warning(helper, step_index, f"{prefix} because required CDF columns are missing.")
            return None

        graph_df = _clean(cdf_df, ["slip_pressure", "probability"])
        if graph_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid CDF records were available.")
            return None

        years = years_in(cdf_df)
        year_view = None
        if len(years) < 2:
            series_payload = _cdf_series_payload(graph_df)
            for fault_id, color in _series_colors_from_payload(series_payload).items():
                series_payload[fault_id]["color"] = color
            auto_color_min, auto_color_max = _deterministic_pressure_range_from_payload(series_payload)
            default_id = next(iter(series_payload))
        else:
            initial_year = default_year(years, selected_year)
            payloads_by_year = {
                year: _cdf_series_payload(frame, compact=True)
                for year, frame in _frames_by_year(graph_df, years).items()
            }
            series_ids = sorted({series_id for payload in payloads_by_year.values() for series_id in payload})
            if not series_ids:
                add_graph_warning(helper, step_index, f"{prefix} because no valid CDF records were available.")
                return None
            year_payloads = _fill_year_payloads(
                payloads_by_year, series_ids, lambda series_id: _cdf_series_entry(series_id, None),
            )
            colors_by_year = _series_colors_across_years(year_payloads, series_ids)
            for year_key, payload in year_payloads.items():
                for series_id, entry in payload.items():
                    entry["color"] = colors_by_year[year_key][series_id]
            # Colour range spans every year so colours compare between years.
            auto_color_min, auto_color_max = _deterministic_pressure_range_from_payload({
                f"{year_key}/{series_id}": entry
                for year_key, payload in year_payloads.items()
                for series_id, entry in payload.items()
            })
            series_payload = year_payloads[str(initial_year)]
            default_id = series_ids[0]
            year_view = _year_view(
                title=title, years=years, initial_year=initial_year,
                payloads=year_payloads, selected_year=selected_year,
            )

        html_text = _single_series_plotly_html(
            title=title,
            series_payload=series_payload,
            default_id=default_id,
            x_label=pressure_label,
            y_label=probability_label,
            auto_color_min=auto_color_min,
            auto_color_max=auto_color_max,
            y_range=[0, 1],
            y_tickformat=".2f",
            show_color_tab=show_color_tab,
            color_tab_label=color_tab_label,
            year_view=year_view,
        )
        return _write_html_artifact(
            helper,
            artifact_key=artifact_key,
            title=title,
            html_text=html_text,
            caption=f"Interactive {title.lower()} generated by FSP.",
            display_order=display_order,
            preferred_height=700,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


_MISSING_FSP_COLOR = "#94a3b8"


def _paired_series_entry(
    fault_id: str, hyd_fault_df: Optional[pd.DataFrame], geo_fault_df: pd.DataFrame, *, compact: bool = False,
) -> dict:
    """One fault's paired payload; ``hyd_fault_df=None`` means no hydrology (and no FSP) that year.

    ``compact`` (multi-year payloads) caps and rounds only the drawn curves; FSP and stats
    always use the full samples.
    """
    geo_pressures = geo_fault_df["slip_pressure"].to_numpy(dtype=float)
    geo_clean = geo_pressures[np.isfinite(geo_pressures)]
    if hyd_fault_df is None:
        fsp = None
        hyd_clean = np.array([], dtype=float)
        hydrology = None
    else:
        hyd_fault_df = hyd_fault_df.sort_values("slip_pressure")
        hydro_pressures = hyd_fault_df["slip_pressure"].to_numpy(dtype=float)
        fsp = displayed_legacy_fsp(geo_pressures, hydro_pressures)
        hyd_clean = hydro_pressures[np.isfinite(hydro_pressures)]
        if compact:
            hyd_x, hyd_y = _compact_curve_points(hyd_fault_df["slip_pressure"], hyd_fault_df["probability"])
            hydrology = {"x": hyd_x, "y": hyd_y}
        else:
            hydrology = {
                "x": hyd_fault_df["slip_pressure"].round(6).tolist(),
                "y": hyd_fault_df["probability"].round(6).tolist(),
            }

    if compact:
        geo_x, geo_y = _compact_curve_points(geo_fault_df["slip_pressure"], geo_fault_df["probability"])
        geomechanics = {"x": geo_x, "y": geo_y}
    else:
        geomechanics = {
            "x": geo_fault_df["slip_pressure"].round(6).tolist(),
            "y": geo_fault_df["probability"].round(6).tolist(),
        }

    stats = {
        "hydrologyMedian": round(float(np.quantile(hyd_clean, 0.50)), 6) if len(hyd_clean) else None,
        "hydrologyP95": round(float(np.quantile(hyd_clean, 0.95)), 6) if len(hyd_clean) else None,
        "hydrologyMax": round(float(np.max(hyd_clean)), 6) if len(hyd_clean) else None,
        "geomechanicsP10": round(float(np.quantile(geo_clean, 0.10)), 6) if len(geo_clean) else None,
        "geomechanicsP50": round(float(np.quantile(geo_clean, 0.50)), 6) if len(geo_clean) else None,
        "geomechanicsP90": round(float(np.quantile(geo_clean, 0.90)), 6) if len(geo_clean) else None,
    }

    return {
        "label": str(fault_id),
        "fsp": fsp,
        # Color the geomechanics CDF curve by FSP (green=low, red=high), matching the
        # legacy MATLAB getcolor(cmapGYR, fsp, 0, 1). SLIP_PRESSURE_COLOR_SCALE runs
        # red->green over 0->1, so pass (1 - fsp) to land green at fsp=0, red at fsp=1.
        "color": _MISSING_FSP_COLOR if fsp is None else _interpolate_colorscale(SLIP_PRESSURE_COLOR_SCALE, 1.0 - fsp),
        "stats": stats,
        "hydrology": hydrology,
        "geomechanics": geomechanics,
    }


def _paired_series_payload(hyd_df: pd.DataFrame, geo_groups: dict, *, compact: bool = False) -> dict:
    """Paired payload for faults with both hydrology rows in ``hyd_df`` and a geomechanics CDF."""
    series_payload = {}
    for fault_id, hyd_fault_df in hyd_df.assign(ID=hyd_df["ID"].astype(str)).groupby("ID", sort=True):
        geo_fault_df = geo_groups.get(str(fault_id))
        if geo_fault_df is None or geo_fault_df.empty:
            continue
        series_payload[str(fault_id)] = _paired_series_entry(str(fault_id), hyd_fault_df, geo_fault_df, compact=compact)
    return series_payload


def save_probabilistic_hydrology_cdf_artifact(
    helper,
    step_index: int,
    hydrology_cdf_df: pd.DataFrame,
    geomechanics_cdf_df: pd.DataFrame,
    *,
    artifact_key: str,
    title: str,
    display_order: int,
    selected_year: int | None = None,
):
    """Save the paired hydrology-exceedance / geomechanics-CDF chart.

    Only ``hydrology_cdf_df`` may carry a ``Year`` column; with two or more distinct years the
    page gets a year dropdown and each year's FSP per fault is computed from that year's
    hydrology against the (year-independent) geomechanics CDF.
    """
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        required_columns = ["ID", "slip_pressure", "probability"]
        if not has_columns(hydrology_cdf_df, required_columns):
            add_graph_warning(helper, step_index, f"{prefix} because required hydrology CDF columns are missing.")
            return None
        if not has_columns(geomechanics_cdf_df, required_columns):
            add_graph_warning(helper, step_index, f"{prefix} because required geomechanics CDF columns are missing.")
            return None

        hyd_df = _clean(hydrology_cdf_df, ["slip_pressure", "probability"])
        geo_df = _clean(geomechanics_cdf_df, ["slip_pressure", "probability"])
        if hyd_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid hydrology CDF records were available.")
            return None
        if geo_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid geomechanics CDF records were available.")
            return None

        geo_groups = {
            str(fid): group.sort_values("slip_pressure")
            for fid, group in geo_df.assign(ID=geo_df["ID"].astype(str)).groupby("ID", sort=False)
        }

        years = years_in(hydrology_cdf_df)
        year_view = None
        if len(years) < 2:
            series_payload = _paired_series_payload(hyd_df, geo_groups)
        else:
            initial_year = default_year(years, selected_year)
            # The geomechanics CDF is year-independent; FSP is recomputed for each year's hydrology.
            payloads_by_year = {
                year: _paired_series_payload(frame, geo_groups, compact=True)
                for year, frame in _frames_by_year(hyd_df, years).items()
            }
            series_ids = sorted({series_id for payload in payloads_by_year.values() for series_id in payload})
            year_payloads = _fill_year_payloads(
                payloads_by_year, series_ids,
                lambda series_id: _paired_series_entry(series_id, None, geo_groups[series_id], compact=True),
            )
            shared_fields = {}
            for payload in year_payloads.values():
                for series_id, entry in payload.items():
                    shared_fields[series_id] = {"geomechanics": entry.pop("geomechanics")}
            series_payload = year_payloads[str(initial_year)]
            year_view = _year_view(
                title=title, years=years, initial_year=initial_year, payloads=year_payloads,
                selected_year=selected_year, shared_fields=shared_fields,
            )

        if not series_payload:
            add_graph_warning(helper, step_index, f"{prefix} because no faults had both hydrology and geomechanics CDF data.")
            return None

        default_id = max(
            series_payload,
            key=lambda fid: (
                float(series_payload[fid].get("fsp") or 0.0),
                float((series_payload[fid].get("stats") or {}).get("hydrologyMax") or 0.0),
            ),
        )

        html_text = _paired_hydrology_geomechanics_cdf_html(
            title=title,
            series_payload=series_payload,
            default_id=default_id,
            year_view=year_view,
        )
        return _write_html_artifact(
            helper,
            artifact_key=artifact_key,
            title=title,
            html_text=html_text,
            caption=f"Interactive {title.lower()} generated by FSP.",
            display_order=display_order,
            preferred_height=700,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def save_histogram_artifact(
    helper,
    step_index: int,
    histogram_df: pd.DataFrame,
    *,
    artifact_key: str,
    title: str,
    x_label: str,
    display_order: int,
):
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        if not has_columns(histogram_df, ["label", "count"]):
            add_graph_warning(helper, step_index, f"{prefix} because required histogram columns are missing.")
            return None

        graph_df = _clean(histogram_df, ["count"])
        if graph_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid histogram records were available.")
            return None

        id_col = "ID" if "ID" in graph_df.columns else "id" if "id" in graph_df.columns else None
        if id_col:
            grouped = graph_df.groupby("label", sort=False)["count"].sum().reset_index()
        else:
            grouped = graph_df

        fig = go.Figure(go.Bar(
            x=grouped["label"].astype(str),
            y=grouped["count"],
            marker={"color": "#2563eb", "line": {"color": "rgba(30, 64, 175, 0.45)", "width": 0.7}},
            hovertemplate=f"{x_label}: %{{x}}<br>Count: %{{y:,}}<extra></extra>",
        ))
        apply_scientific_layout(fig, x_title=x_label, y_title="Count")
        fig.update_layout(showlegend=False, bargap=0.16)
        return write_plotly_artifact(
            helper,
            fig,
            artifact_key,
            title,
            caption=f"Interactive {title.lower()} generated by FSP.",
            display_order=display_order,
            preferred_height=480,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def _input_histogram_specs(sample_inputs_df: pd.DataFrame):
    candidates = [
        ("vertical_stress_gradient", "S<sub>vertical</sub>", "[PSI/ft]"),
        ("min_horizontal_stress_gradient", "S<sub>hmin</sub>", "[PSI/ft]"),
        ("max_horizontal_stress_gradient", "S<sub>Hmax</sub>", "[PSI/ft]"),
        ("aphi_value", "A-Phi", ""),
        ("initial_pore_pressure_gradient", "Natural Pore Pressure", "[PSI/ft]"),
        ("strike_angle", "Strike of fault", "[Degrees]"),
        ("dip_angle", "Dip of fault", "[Degrees]"),
        ("max_stress_azimuth", "S<sub>Hmax</sub> Azimuth", "[Degrees]"),
        ("friction_coefficient", "Mu", "Coefficient of Friction"),
    ]
    return [spec for spec in candidates if spec[0] in sample_inputs_df.columns]


def _hydrology_input_histogram_specs(sample_inputs_df: pd.DataFrame):
    candidates = [
        ("aquifer_thickness", "Injection Formation Thickness", "[ft]"),
        ("porosity", "Porosity", "[%]"),
        ("permeability", "Permeability", "[mD]"),
        ("fluid_density", "Fluid Density", "[kg/m^3]"),
        ("dynamic_viscosity", "Dynamic Viscosity", "[Pa.s]"),
        ("fluid_compressibility", "Fluid Compressibility", "[Pa^-1]"),
        ("rock_compressibility", "Rock Compressibility", "[Pa^-1]"),
    ]
    return [spec for spec in candidates if spec[0] in sample_inputs_df.columns]


def _histogram_panels_for_fault(
    sample_inputs_df: pd.DataFrame,
    mc_results_df: pd.DataFrame,
    fault_id: str,
    specs
):
    sample_fault_df = sample_inputs_df
    result_fault_df = mc_results_df

    panels = []
    for column, title, unit in specs:
        if column not in sample_fault_df.columns:
            continue
        values = pd.to_numeric(sample_fault_df[column], errors="coerce").dropna()
        if not values.empty:
            panels.append({"title": title, "unit": unit, "values": values})

    if "SlipPressure" in result_fault_df.columns:
        slip_values = pd.to_numeric(result_fault_df["SlipPressure"], errors="coerce").dropna()
        if not slip_values.empty:
            panels.append({"title": f"result: pore pressure to slip for fault {fault_id}", "unit": "[PSI]", "values": slip_values})

    return panels


def _figure_json_for_hydrology_inputs(sample_inputs_df: pd.DataFrame, specs, bins: int) -> str:
    panels = []
    for column, title, unit in specs:
        values = pd.to_numeric(sample_inputs_df[column], errors="coerce").dropna()
        if not values.empty:
            panels.append({"title": title, "unit": unit, "values": values})

    if not panels:
        fig = go.Figure()
        fig.update_layout(title="No hydrology input histogram data available")
        return fig.to_json()

    cols = 4
    rows = int((len(panels) + cols - 1) / cols)
    specs_grid = [[{} for _ in range(cols)] for _ in range(rows)]
    if len(panels) % cols:
        for col in range(len(panels) % cols, cols):
            specs_grid[-1][col] = None

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[panel["title"] for panel in panels],
        specs=specs_grid,
        horizontal_spacing=0.055,
        vertical_spacing=0.24 if rows > 1 else 0.12,
    )

    for index, panel in enumerate(panels):
        row = int(index / cols) + 1
        col = (index % cols) + 1
        values = panel["values"]
        fig.add_trace(
            _prebinned_histogram_trace(values, bins),
            row=row,
            col=col,
        )
        expected_count = len(values) / float(bins) if bins > 0 else 0.0
        fig.add_hline(
            y=expected_count,
            line={"color": "#e11d48", "width": 2, "dash": "dash"},
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text=panel["unit"], row=row, col=col, automargin=True)
        fig.update_yaxes(title_text="Number of Realizations" if col == 1 else "", row=row, col=col, automargin=True)

    apply_modern_subplots_layout(fig, rows=rows)
    fig.update_layout(bargap=0)
    return fig.to_json()


def _prebinned_histogram_trace(values, bins: int) -> go.Bar:
    v = np.asarray(values, dtype=float)
    v_min, v_max = float(v.min()), float(v.max())
    hist_range = (v_min, v_max) if v_min != v_max else (v_min - 0.5, v_max + 0.5)
    counts, bin_edges = np.histogram(v, bins=bins, range=hist_range)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = float(bin_edges[1] - bin_edges[0]) if len(bin_edges) > 1 else 1.0
    return go.Bar(
        x=bin_centers.tolist(),
        y=counts.tolist(),
        width=bin_width,
        marker={"color": "#2563eb", "line": {"color": "rgba(30, 64, 175, 0.35)", "width": 0.6}},
        hovertemplate="%{x:.4g}<br>Count: %{y}<extra></extra>",
        showlegend=False,
    )


def _figure_json_for_fault(
    sample_inputs_df: pd.DataFrame,
    mc_results_df: pd.DataFrame,
    fault_id: str,
    specs,
    bins: int,
) -> str:
    panels = _histogram_panels_for_fault(sample_inputs_df, mc_results_df, fault_id, specs)

    if not panels:
        fig = go.Figure()
        fig.update_layout(title=f"No histogram data available for fault {fault_id}")
        return fig.to_json()

    cols = 5
    rows = int((len(panels) + cols - 1) / cols)
    specs_grid = [[{} for _ in range(cols)] for _ in range(rows)]
    if len(panels) % cols:
        for col in range(len(panels) % cols, cols):
            specs_grid[-1][col] = None

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[panel["title"] for panel in panels],
        specs=specs_grid,
        horizontal_spacing=0.045,
        vertical_spacing=0.20 if rows > 1 else 0.12,
    )

    for index, panel in enumerate(panels):
        row = int(index / cols) + 1
        col = (index % cols) + 1
        values = panel["values"]
        fig.add_trace(
            _prebinned_histogram_trace(values, bins),
            row=row,
            col=col,
        )
        expected_count = len(values) / float(bins) if bins > 0 else 0.0
        fig.add_hline(
            y=expected_count,
            line={"color": "#e11d48", "width": 2, "dash": "dash"},
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text=panel["unit"], row=row, col=col, automargin=True)
        fig.update_yaxes(title_text="Number of Realizations", row=row, col=col, automargin=True)

    apply_modern_subplots_layout(fig, rows=rows)
    fig.update_layout(bargap=0)
    return fig.to_json()


def _hydrology_input_distribution_histograms_html(title: str, figure_json: str, metadata_labels) -> str:
    title_json = json.dumps(title)
    figure_json = json.dumps(figure_json)
    title_html = html.escape(title)
    metadata_html = " ".join(html.escape(str(label)) for label in metadata_labels)
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: {MODERN_PAPER_BG};
      color: {MODERN_TEXT_COLOR};
      font-family: {MODERN_FONT_FAMILY};
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }}
    #plot {{
      width: 100%;
      height: 100vh;
      box-sizing: border-box;
      padding: 10px;
    }}
    .metadata {{
      display: none;
    }}
  </style>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <div class="metadata">{metadata_html}</div>
  <div id="plot"></div>
  <script>
    const title = {title_json};
    const figure = JSON.parse({figure_json});
    Plotly.react(document.getElementById('plot'), figure.data || [], figure.layout || {{}}, {json.dumps(PLOTLY_CONFIG)});
  </script>
</body>
</html>
"""


def _input_distribution_histograms_html(title: str, fault_figures: dict, default_fault: str, metadata_labels) -> str:
    title_json = json.dumps(title)
    default_fault_json = json.dumps(default_fault)
    fault_figures_json = json.dumps(fault_figures)
    title_html = html.escape(title)
    metadata_html = " ".join(html.escape(str(label)) for label in metadata_labels)
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: {MODERN_PAPER_BG};
      color: {MODERN_TEXT_COLOR};
      font-family: {MODERN_FONT_FAMILY};
      -webkit-font-smoothing: antialiased;
    }}
    body {{
      overflow: hidden;
    }}
    .compact {{
      height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      background: {MODERN_PAPER_BG};
    }}
    .compact-panel {{
      width: min(520px, calc(100% - 32px));
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 8px;
      padding: 24px;
      text-align: center;
      box-sizing: border-box;
      box-shadow: {MODERN_SHADOW};
      background: {MODERN_PLOT_BG};
    }}
    .compact-title {{
      margin: 0 0 10px 0;
      font-size: 18px;
      font-weight: 700;
    }}
    .compact-copy {{
      margin: 0;
      color: {MODERN_MUTED_TEXT_COLOR};
      line-height: 1.35;
    }}
    .viewer {{
      display: none;
      height: 100vh;
      flex-direction: column;
      background: {MODERN_PAPER_BG};
    }}
    .fault-select {{
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_CONTROL_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 9px 12px;
    }}
    .toolbar {{
      display: flex;
      align-items: center;
      gap: 12px;
      min-height: 48px;
      padding: 8px 12px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      box-sizing: border-box;
      background: {MODERN_CONTROL_BG};
      box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
    }}
    .toolbar-title {{
      flex: 1;
      font-weight: 700;
    }}
    #plot {{
      flex: 1;
      min-height: 0;
    }}
    .metadata {{
      display: none;
    }}
  </style>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <div class="metadata">{metadata_html}</div>
  <div id="compact" class="compact">
    <div class="compact-panel">
      <h1 class="compact-title">{title_html}</h1>
      <p class="compact-copy">Use the graph fullscreen button to view the per-fault input distribution histograms.</p>
    </div>
  </div>
  <div id="viewer" class="viewer" aria-hidden="true">
    <div class="toolbar">
      <div class="toolbar-title">{title_html}</div>
      <label>Fault
        <select id="fault-select" class="fault-select" onchange="renderFault(this.value)"></select>
      </label>
    </div>
    <div id="plot"></div>
  </div>
  <script>
    const title = {title_json};
    const defaultFault = {default_fault_json};
    const faultFigures = {fault_figures_json};
    let renderedFault = null;

    function populateFaultSelect(targetDocument) {{
      const select = targetDocument.getElementById('fault-select');
      select.innerHTML = '';
      Object.keys(faultFigures).forEach(function(faultId) {{
        const option = targetDocument.createElement('option');
        option.value = faultId;
        option.textContent = 'Fault ' + faultId;
        if (faultId === defaultFault) option.selected = true;
        select.appendChild(option);
      }});
    }}

    function renderInto(targetDocument, faultId) {{
      const plot = targetDocument.getElementById('plot');
      const figure = JSON.parse(faultFigures[faultId]);
      Plotly.react(plot, figure.data || [], figure.layout || {{}}, {json.dumps(PLOTLY_CONFIG)});
    }}

    function renderFault(faultId) {{
      renderedFault = faultId;
      renderInto(document, faultId);
    }}

    function isLargeEnoughForFullHistogram() {{
      return window.innerWidth >= 1100 && window.innerHeight >= 650;
    }}

    function syncViewMode() {{
      const compact = document.getElementById('compact');
      const viewer = document.getElementById('viewer');
      if (isLargeEnoughForFullHistogram()) {{
        compact.style.display = 'none';
        viewer.style.display = 'flex';
        viewer.setAttribute('aria-hidden', 'false');
        populateFaultSelect(document);
        renderFault(renderedFault || defaultFault);
      }} else {{
        viewer.style.display = 'none';
        viewer.setAttribute('aria-hidden', 'true');
        compact.style.display = 'flex';
      }}
    }}

    window.addEventListener('load', syncViewMode);
    window.addEventListener('resize', syncViewMode);
  </script>
</body>
</html>
"""


def save_hydrology_input_distribution_histograms_artifact(
    helper,
    step_index: int,
    sample_inputs_df: pd.DataFrame,
    *,
    artifact_key: str,
    title: str,
    display_order: int,
    bins: int = 20,
):
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        if sample_inputs_df is None or sample_inputs_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no sampled hydrology input records were available.")
            return None

        graph_inputs = sample_inputs_df.copy()
        specs = _hydrology_input_histogram_specs(graph_inputs)
        if not specs:
            add_graph_warning(helper, step_index, f"{prefix} because no sampled hydrology input columns were available.")
            return None

        figure_json = _figure_json_for_hydrology_inputs(graph_inputs, specs, bins)
        metadata_labels = [spec[1] for spec in specs] + ["Number of Realizations"]
        html_text = _hydrology_input_distribution_histograms_html(title, figure_json, metadata_labels)
        output_path = os.path.join(graph_artifacts_dir(helper), f"{artifact_key}.html")
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(html_text)

        remove_graph_artifact(helper, artifact_key)
        helper.saveGraphArtifact(
            key=artifact_key,
            title=title,
            renderer="html",
            path=output_path,
            contentType="text/html",
            caption=f"Interactive {title.lower()} generated by FSP.",
            displayOrder=display_order,
            preferredHeight=740,
        )
        return output_path
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def save_input_distribution_histograms_artifact(
    helper,
    step_index: int,
    sample_inputs_df: pd.DataFrame,
    mc_results_df: pd.DataFrame,
    *,
    artifact_key: str,
    title: str,
    display_order: int,
    bins: int = 20,
):
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        if not has_columns(sample_inputs_df, ["FaultID"]) or not has_columns(mc_results_df, ["FaultID", "SlipPressure"]):
            add_graph_warning(helper, step_index, f"{prefix} because required input distribution columns are missing.")
            return None

        graph_inputs = sample_inputs_df.copy()
        graph_results = mc_results_df.copy()
        graph_inputs["FaultID"] = graph_inputs["FaultID"].astype(str)
        graph_results["FaultID"] = graph_results["FaultID"].astype(str)

        specs = _input_histogram_specs(graph_inputs)
        if not specs:
            add_graph_warning(helper, step_index, f"{prefix} because no sampled input columns were available.")
            return None

        fault_ids = sorted(set(graph_inputs["FaultID"].dropna().astype(str)) & set(graph_results["FaultID"].dropna().astype(str)))
        if not fault_ids:
            add_graph_warning(helper, step_index, f"{prefix} because no fault-specific histogram data were available.")
            return None

        input_groups = {str(fid): group for fid, group in graph_inputs.groupby("FaultID", sort=False)}
        result_groups = {str(fid): group for fid, group in graph_results.groupby("FaultID", sort=False)}
        _empty_df = pd.DataFrame()
        fault_figures = {
            fault_id: _figure_json_for_fault(
                input_groups.get(fault_id, _empty_df),
                result_groups.get(fault_id, _empty_df),
                fault_id, specs, bins,
            )
            for fault_id in fault_ids
        }
        metadata_labels = []
        for fault_id in fault_ids:
            metadata_labels.append(f"Fault {fault_id}")
            metadata_labels.append(f"result: pore pressure to slip for fault {fault_id}")
        metadata_labels.extend(spec[1] for spec in specs)
        metadata_labels.append("Number of Realizations")

        html_text = _input_distribution_histograms_html(title, fault_figures, fault_ids[0], metadata_labels)
        output_path = os.path.join(graph_artifacts_dir(helper), f"{artifact_key}.html")
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(html_text)

        remove_graph_artifact(helper, artifact_key)
        helper.saveGraphArtifact(
            key=artifact_key,
            title=title,
            renderer="html",
            path=output_path,
            contentType="text/html",
            caption=f"Interactive {title.lower()} generated by FSP.",
            displayOrder=display_order,
            preferredHeight=220,
        )
        return output_path
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def _fault_sensitivity_tornado_html(
    *,
    title: str,
    fault_payload: dict,
    default_fault: str,
    x_label: str,
    color_min: float,
    color_max: float,
):
    payload_json = json.dumps(fault_payload, separators=(",", ":"))
    default_fault_json = json.dumps(default_fault)
    x_label_json = json.dumps(x_label)
    config_json = json.dumps(PLOTLY_CONFIG)
    color_scale_json = json.dumps(SLIP_PRESSURE_COLOR_SCALE, separators=(",", ":"))
    color_min_json = json.dumps(color_min)
    color_max_json = json.dumps(color_max)
    fault_options = "\n".join(
        f'<option value="{html.escape(str(fault_id))}"{" selected" if str(fault_id) == str(default_fault) else ""}>Fault {html.escape(str(fault_id))}</option>'
        for fault_id in fault_payload.keys()
    )
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    html, body {{
      width: 100%;
      height: 100%;
      margin: 0;
      background: {MODERN_PAPER_BG};
      color: {MODERN_TEXT_COLOR};
      font-family: {MODERN_FONT_FAMILY};
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }}
    .viewer {{
      height: 100%;
      min-height: 0;
      display: flex;
      flex-direction: column;
      background: {MODERN_PAPER_BG};
    }}
    .toolbar {{
      display: flex;
      align-items: center;
      justify-content: flex-start;
      gap: 12px;
      min-height: 46px;
      padding: 8px 12px;
      border-bottom: 1px solid {MODERN_BORDER_COLOR};
      box-sizing: border-box;
      background: {MODERN_CONTROL_BG};
      box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
    }}
    .fault-select {{
      min-width: 180px;
      max-width: min(100%, 520px);
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 6px 8px;
      font: inherit;
    }}
    .content {{
      flex: 1;
      min-height: 0;
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(250px, 280px);
      gap: 10px;
      padding: 10px;
      box-sizing: border-box;
      overflow: hidden;
    }}
    .plot-panel, .control-panel {{
      min-width: 0;
      min-height: 0;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 10px;
      box-shadow: {MODERN_SHADOW};
      overflow: hidden;
      background: {MODERN_PLOT_BG};
    }}
    #plot {{
      width: 100%;
      height: 100%;
    }}
    .control-panel {{
      background: {MODERN_CONTROL_BG};
      padding: 10px;
      box-sizing: border-box;
      overflow: auto;
    }}
    .control-title {{
      margin-bottom: 6px;
      font-weight: 700;
      font-size: 13px;
    }}
    .legend-note {{
      margin-bottom: 6px;
      color: {MODERN_MUTED_TEXT_COLOR};
      font-size: 11px;
      line-height: 1.3;
    }}
    .colorbar-ramp {{
      height: 9px;
      border-radius: 999px;
      border: 1px solid rgba(15, 23, 42, 0.12);
      background: linear-gradient(90deg, #800000 0%, #ff0000 8%, #ff5a00 18%, #ffc300 28%, #ffff00 35%, #ffff00 67%, #aad400 78%, #61b000 88%, #007f00 100%);
    }}
    .colorbar-values {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      margin-top: 4px;
      font-size: 11px;
      color: {MODERN_MUTED_TEXT_COLOR};
    }}
    .range-row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      margin-top: 6px;
    }}
    .range-field {{
      display: flex;
      flex-direction: column;
      gap: 3px;
      font-size: 11.5px;
      color: {MODERN_MUTED_TEXT_COLOR};
    }}
    .range-field input {{
      width: 100%;
      min-width: 0;
      box-sizing: border-box;
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 5px 7px;
    }}
    .legend-button {{
      margin-top: 6px;
      width: 100%;
      font: inherit;
      border: 1px solid {MODERN_BORDER_COLOR};
      border-radius: 6px;
      background: {MODERN_PLOT_BG};
      color: {MODERN_TEXT_COLOR};
      padding: 5px 10px;
      cursor: pointer;
    }}
    @media (max-width: 780px) {{
      .toolbar {{ align-items: flex-start; flex-wrap: wrap; }}
      .content {{ grid-template-columns: 1fr; grid-template-rows: minmax(260px, 1fr) minmax(170px, auto); }}
    }}
  </style>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <div class="viewer">
    <div class="toolbar">
      <select id="fault-select" class="fault-select" onchange="renderSelectedFault()">
        {fault_options}
      </select>
    </div>
    <div class="content">
      <div class="plot-panel"><div id="plot"></div></div>
      <aside class="control-panel" aria-label="Pore Pressure to Slip color controls">
        <div class="control-title">Pore Pressure to Slip</div>
        <div class="legend-note">Adjust the pore-pressure-to-slip range to recolor the selected fault's tornado bars.</div>
        <div class="colorbar">
          <div class="colorbar-ramp" aria-hidden="true"></div>
          <div class="colorbar-values"><span id="colorbar-min"></span><span id="colorbar-max"></span></div>
        </div>
        <div class="range-row">
          <label class="range-field">Min PSI
            <input id="pressure-min" type="number" step="any" oninput="handleColorRangeInput()">
          </label>
          <label class="range-field">Max PSI
            <input id="pressure-max" type="number" step="any" oninput="handleColorRangeInput()">
          </label>
        </div>
        <button type="button" class="legend-button" onclick="resetColorRange()">Reset Range</button>
      </aside>
    </div>
  </div>
  <script>
    const faultPayload = {payload_json};
    const defaultFault = {default_fault_json};
    const xLabel = {x_label_json};
    const plotConfig = {config_json};
    const colorScale = {color_scale_json};
    const autoColorMin = {color_min_json};
    const autoColorMax = {color_max_json};

    function formatPressure(value) {{
      return Number.isFinite(value) ? value.toLocaleString(undefined, {{ maximumFractionDigits: 2 }}) + ' psi' : '';
    }}

    function hexToRgb(hex) {{
      const cleaned = String(hex).replace('#', '');
      return [
        parseInt(cleaned.substring(0, 2), 16),
        parseInt(cleaned.substring(2, 4), 16),
        parseInt(cleaned.substring(4, 6), 16)
      ];
    }}

    function mixColor(start, end, ratio) {{
      const a = hexToRgb(start);
      const b = hexToRgb(end);
      return 'rgb(' +
        Math.round(a[0] + (b[0] - a[0]) * ratio) + ',' +
        Math.round(a[1] + (b[1] - a[1]) * ratio) + ',' +
        Math.round(a[2] + (b[2] - a[2]) * ratio) + ')';
    }}

    function selectedColorRange() {{
      const minValue = Number(document.getElementById('pressure-min').value);
      const maxValue = Number(document.getElementById('pressure-max').value);
      if (Number.isFinite(minValue) && Number.isFinite(maxValue) && maxValue > minValue) {{
        return {{ minValue, maxValue }};
      }}
      return {{ minValue: autoColorMin, maxValue: autoColorMax }};
    }}

    function scaledColor(value) {{
      const colorRange = selectedColorRange();
      const raw = Number(value);
      if (!Number.isFinite(raw) || colorRange.maxValue <= colorRange.minValue) return '#16a34a';
      const normalized = Math.max(0, Math.min(1, (raw - colorRange.minValue) / (colorRange.maxValue - colorRange.minValue)));
      for (let i = 1; i < colorScale.length; i++) {{
        const previous = colorScale[i - 1];
        const current = colorScale[i];
        if (normalized <= current[0]) {{
          const span = current[0] - previous[0] || 1;
          return mixColor(previous[1], current[1], (normalized - previous[0]) / span);
        }}
      }}
      return colorScale[colorScale.length - 1][1];
    }}

    function selectedFaultId() {{
      return document.getElementById('fault-select').value || defaultFault;
    }}

    function selectedBaselineSlipPressure() {{
      const fault = faultPayload[selectedFaultId()];
      return fault ? Number(fault.baselineSlipPressure) : NaN;
    }}

    function updateColorbarLabels() {{
      const colorRange = selectedColorRange();
      document.getElementById('colorbar-min').textContent = formatPressure(colorRange.minValue);
      document.getElementById('colorbar-max').textContent = formatPressure(colorRange.maxValue);
    }}

    function handleColorRangeInput() {{
      updateColorbarLabels();
      renderSelectedFault();
    }}

    function resetColorRange() {{
      document.getElementById('pressure-min').value = Number(autoColorMin).toFixed(3);
      document.getElementById('pressure-max').value = Number(autoColorMax).toFixed(3);
      handleColorRangeInput();
    }}

    function renderSelectedFault() {{
      const faultId = selectedFaultId();
      const fault = faultPayload[faultId] || faultPayload[defaultFault];
      if (!fault) return;
      const baselineSlipPressure = Number(fault.baselineSlipPressure);
      const barColor = scaledColor(baselineSlipPressure);
      const customdata = fault.labels.map((label, index) => [
        fault.lowSlipPressure[index],
        fault.highSlipPressure[index],
        baselineSlipPressure,
        fault.impact[index],
        fault.method[index]
      ]);
      const trace = {{
        type: 'bar',
        orientation: 'h',
        name: 'Sensitivity range',
        x: fault.rangeWidth,
        base: fault.lowSlipPressure,
        y: fault.labels,
        marker: {{ color: barColor, line: {{ color: 'rgba(15, 23, 42, 0.28)', width: 0.8 }} }},
        customdata,
        hovertemplate: 'Fault: ' + faultId + '<br>%{{y}}<br>' +
          'Low slip pressure: %{{customdata[0]:,.2f}} psi<br>' +
          'High slip pressure: %{{customdata[1]:,.2f}} psi<br>' +
          'Baseline slip pressure: %{{customdata[2]:,.2f}} psi<br>' +
          'Impact: %{{customdata[3]:+,.2f}} psi<br>' +
          'Method: %{{customdata[4]}}<extra></extra>'
      }};
      const layout = {{
        paper_bgcolor: '{MODERN_PAPER_BG}',
        plot_bgcolor: '{MODERN_PLOT_BG}',
        font: {{ family: '{MODERN_FONT_FAMILY}', color: '{MODERN_TEXT_COLOR}' }},
        margin: {{ l: 150, r: 30, t: 24, b: 58 }},
        xaxis: {{ title: xLabel, gridcolor: '{MODERN_GRID_COLOR}', zerolinecolor: '{MODERN_AXIS_COLOR}' }},
        yaxis: {{ title: '', automargin: true }},
        barmode: 'overlay',
        bargap: 0.22,
        showlegend: false,
        shapes: [{{
          type: 'line',
          xref: 'x',
          yref: 'paper',
          x0: baselineSlipPressure,
          x1: baselineSlipPressure,
          y0: 0,
          y1: 1,
          line: {{ color: '#111827', width: 1 }}
        }}]
      }};
      Plotly.react(document.getElementById('plot'), [trace], layout, plotConfig);
    }}

    resetColorRange();
  </script>
</body>
</html>
"""


def save_uncertainty_tornado_artifact(
    helper,
    step_index: int,
    tornado_df: pd.DataFrame,
    *,
    artifact_key: str,
    title: str,
    x_label: str,
    display_order: int,
):
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        if has_columns(tornado_df, [
            "FaultID",
            "label",
            "low_slip_pressure",
            "high_slip_pressure",
            "low_delta",
            "high_delta",
            "impact",
            "method",
        ]):
            graph_df = _clean(tornado_df, ["low_delta", "high_delta", "impact"])
            if graph_df.empty:
                add_graph_warning(helper, step_index, f"{prefix} because no valid tornado records were available.")
                return None

            graph_df["FaultID"] = graph_df["FaultID"].astype(str)
            graph_df["abs_impact"] = graph_df["impact"].abs()
            default_fault = (
                graph_df.groupby("FaultID")["abs_impact"].max().sort_values(ascending=False).index[0]
            )
            fault_ids = list(graph_df.groupby("FaultID", sort=True).groups.keys())
            baseline_by_fault = {}
            if "baseline_slip_pressure" in graph_df.columns:
                baseline_series = pd.to_numeric(graph_df["baseline_slip_pressure"], errors="coerce")
                graph_df = graph_df.assign(baseline_slip_pressure=baseline_series)
                baseline_by_fault = (
                    graph_df.dropna(subset=["baseline_slip_pressure"])
                    .groupby("FaultID")["baseline_slip_pressure"]
                    .first()
                    .to_dict()
                )

            fault_payload = {}
            baseline_values = []
            for fault_id in fault_ids:
                fault_df = graph_df[graph_df["FaultID"] == fault_id].sort_values("abs_impact", ascending=True)
                baseline_slip_pressure = baseline_by_fault.get(fault_id)
                if baseline_slip_pressure is None or not np.isfinite(baseline_slip_pressure):
                    baseline_slip_pressure = float(
                        ((fault_df["low_slip_pressure"] + fault_df["high_slip_pressure"]) / 2.0).median()
                    )
                baseline_values.append(float(baseline_slip_pressure))
                range_width = fault_df["high_slip_pressure"] - fault_df["low_slip_pressure"]
                fault_payload[str(fault_id)] = {
                    "labels": [str(value) for value in fault_df["label"]],
                    "lowSlipPressure": [float(value) for value in fault_df["low_slip_pressure"]],
                    "highSlipPressure": [float(value) for value in fault_df["high_slip_pressure"]],
                    "rangeWidth": [float(value) for value in range_width],
                    "impact": [float(value) for value in fault_df["impact"]],
                    "method": [str(value) for value in fault_df["method"]],
                    "baselineSlipPressure": float(baseline_slip_pressure),
                }

            color_min = min(baseline_values)
            color_max = max(baseline_values)
            if color_min == color_max:
                color_min -= 1.0
                color_max += 1.0

            html_text = _fault_sensitivity_tornado_html(
                title=title,
                fault_payload=fault_payload,
                default_fault=str(default_fault),
                x_label=x_label,
                color_min=round(float(color_min), 6),
                color_max=round(float(color_max), 6),
            )
            return _write_html_artifact(
                helper,
                artifact_key=artifact_key,
                title=title,
                html_text=html_text,
                caption=f"Interactive {title.lower()} generated by FSP.",
                display_order=display_order,
                preferred_height=600,
            )

        if not has_columns(tornado_df, ["label", "min", "max"]):
            add_graph_warning(helper, step_index, f"{prefix} because required tornado columns are missing.")
            return None

        graph_df = _clean(tornado_df, ["min", "max"])
        if graph_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid tornado records were available.")
            return None

        graph_df["span"] = (graph_df["max"] - graph_df["min"]).abs()
        graph_df = graph_df.sort_values("span", ascending=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=graph_df["max"],
            y=graph_df["label"],
            orientation="h",
            name="High",
            marker={"color": "#e11d48", "line": {"color": "rgba(159, 18, 57, 0.35)", "width": 0.6}},
            hovertemplate="%{y}<br>High: %{x:,.2f}<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            x=graph_df["min"],
            y=graph_df["label"],
            orientation="h",
            name="Low",
            marker={"color": "#2563eb", "line": {"color": "rgba(30, 64, 175, 0.35)", "width": 0.6}},
            hovertemplate="%{y}<br>Low: %{x:,.2f}<extra></extra>",
        ))
        apply_scientific_layout(fig, x_title=x_label, y_title="")
        fig.update_layout(barmode="overlay", bargap=0.22)
        fig.add_vline(x=0, line={"color": "#334155", "width": 1})
        return write_plotly_artifact(
            helper,
            fig,
            artifact_key,
            title,
            caption=f"Interactive {title.lower()} generated by FSP.",
            display_order=display_order,
            preferred_height=540,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def save_fault_sensitivity_artifact(
    helper,
    step_index: int,
    sensitivity_df: pd.DataFrame,
    *,
    artifact_key: str,
    title: str,
    display_order: int,
):
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        if not has_columns(sensitivity_df, ["FaultID", "slip_pressure", "probability"]):
            add_graph_warning(helper, step_index, f"{prefix} because required sensitivity columns are missing.")
            return None

        graph_df = _clean(sensitivity_df, ["slip_pressure", "probability"])
        if graph_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid sensitivity records were available.")
            return None

        graph_df = graph_df.sort_values("slip_pressure", ascending=True)
        fig = go.Figure(go.Bar(
            x=graph_df["slip_pressure"],
            y=graph_df["FaultID"].astype(str),
            orientation="h",
            marker={
                "color": graph_df["probability"],
                "colorscale": MODERN_HEAT_COLORSCALE,
                "showscale": True,
                "colorbar": modern_colorbar("Probability"),
            },
            customdata=graph_df["probability"],
            hovertemplate="Fault: %{y}<br>P10-P90 span: %{x:,.2f} psi<br>Probability: %{customdata:.3f}<extra></extra>",
        ))
        apply_scientific_layout(fig, x_title="P10-P90 Slip Pressure Span (psi)", y_title="Fault ID")
        return write_plotly_artifact(
            helper,
            fig,
            artifact_key,
            title,
            caption=f"Interactive {title.lower()} generated by FSP.",
            display_order=display_order,
            preferred_height=540,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def _radial_series_entry(well_id: str, well_df: Optional[pd.DataFrame], color: str, *, compact: bool = False) -> dict:
    """One well's radial curve; ``well_df=None`` gives an empty series (no data that year).

    ``compact`` (multi-year payloads) rounds distance to 0.01 km and pressure to 0.01 psi
    (and applies the YEAR_CDF_MAX_POINTS cap, which step 4's 200-point curves never hit).
    """
    if well_df is None:
        x_values, y_values = [], []
    else:
        well_df = well_df.sort_values("Distance_km")
        if compact:
            x_values, y_values = _compact_curve_points(
                well_df["Distance_km"], well_df["Pressure_psi"], x_decimals=2, y_decimals=2,
            )
        else:
            x_values = [round(float(value), 6) for value in well_df["Distance_km"]]
            y_values = [round(float(value), 6) for value in well_df["Pressure_psi"]]
    return {
        "label": f"Well {well_id}",
        "x": x_values,
        "y": y_values,
        "mode": "lines",
        "color": color,
        "hovertemplate": (
            "Well: Well "
            + str(well_id)
            + "<br>Distance: %{x:,.2f} km<br>Pressure: %{y:,.2f} psi<extra></extra>"
        ),
    }


def _radial_series_payload(graph_df: pd.DataFrame, colors: Optional[dict] = None, *, compact: bool = False) -> dict:
    """Radial payload per well; colours come from ``colors`` or the palette in well order."""
    series_payload = {}
    well_groups = list(graph_df.groupby(graph_df["ID"].astype(str), sort=True))
    for index, (well_id, well_df) in enumerate(well_groups):
        color = colors[str(well_id)] if colors is not None else SCIENTIFIC_COLORS[index % len(SCIENTIFIC_COLORS)]
        series_payload[str(well_id)] = _radial_series_entry(str(well_id), well_df, color, compact=compact)
    return series_payload


def save_radial_curves_artifact(
    helper,
    step_index: int,
    radial_df: pd.DataFrame,
    *,
    title: str = "Hydrology Radial Pressure",
    selected_year: int | None = None,
    years=None,
):
    """Save the deterministic hydrology radial-pressure chart.

    ``title`` is shown both in the Plotly heading and as the portal artifact title.
    With two or more distinct years in an optional ``Year`` column or in ``years`` (which
    also offers years without curves, e.g. before any well started injecting), the page
    gets a year dropdown opening on ``default_year(years, selected_year)``.
    """
    prefix = "Hydrology radial pressure graph was not generated"
    try:
        remove_step_messages(helper, step_index, prefix)
        if not has_columns(radial_df, ["ID", "Distance_km", "Pressure_psi"]):
            add_graph_warning(helper, step_index, f"{prefix} because required radial curve columns are missing.")
            return None

        graph_df = _clean(radial_df, ["Distance_km", "Pressure_psi"])
        if graph_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid radial curve records were available.")
            return None

        years = sorted(set(years_in(radial_df)) | {int(year) for year in (years or [])})
        year_view = None
        if len(years) < 2:
            series_payload = _radial_series_payload(graph_df)
        else:
            initial_year = default_year(years, selected_year)
            frames = _frames_by_year(graph_df, years)
            series_ids = sorted({
                str(well_id) for frame in frames.values() for well_id in frame["ID"].astype(str)
            })
            if not series_ids:
                add_graph_warning(helper, step_index, f"{prefix} because no valid radial curve records were available.")
                return None
            # One colour per well for every year (palette order of the all-year well list).
            colors = {well_id: SCIENTIFIC_COLORS[index % len(SCIENTIFIC_COLORS)] for index, well_id in enumerate(series_ids)}
            year_payloads = _fill_year_payloads(
                {year: _radial_series_payload(frame, colors, compact=True) for year, frame in frames.items()},
                series_ids,
                lambda well_id: _radial_series_entry(well_id, None, colors[well_id]),
            )
            series_payload = year_payloads[str(initial_year)]
            year_view = _year_view(
                title=title, years=years, initial_year=initial_year,
                payloads=year_payloads, selected_year=selected_year,
            )

        html_text = _multi_curve_selector_plotly_html(
            title=title,
            series_payload=series_payload,
            x_label="Distance from Injection Well (km)",
            y_label="Pressure Change (psi)",
            selector_title="Injection Wells",
            selector_subject_plural="wells",
            selector_empty_message="Select one or more injection wells from the legend to display their curves.",
            preferred_plot_height="clamp(360px, 54vh, 500px)",
            x_range=[0, 20],
            x_dtick=5,
            y_dtick=200,
            year_view=year_view,
            year_no_data_message="None of the selected wells had started injecting by Jan 1, {year}.",
        )
        return _write_html_artifact(
            helper,
            artifact_key="fsp-deterministic-hydrology-radial-pressure",
            title=title,
            html_text=html_text,
            caption="Interactive deterministic hydrology radial pressure chart generated by FSP.",
            display_order=40,
            preferred_height=800,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def save_slip_potential_artifact(helper, step_index: int, slip_df: pd.DataFrame):
    prefix = "Slip potential graph was not generated"
    try:
        remove_step_messages(helper, step_index, prefix)
        if not has_columns(slip_df, ["ID", "probability", "Pressure", "slip_pressure"]):
            add_graph_warning(helper, step_index, f"{prefix} because required slip potential columns are missing.")
            return None

        graph_df = _clean(slip_df, ["probability", "Pressure", "slip_pressure"])
        if graph_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid slip potential records were available.")
            return None

        graph_df = graph_df.sort_values("probability", ascending=False)
        fig = go.Figure(go.Bar(
            x=graph_df["ID"].astype(str),
            y=graph_df["probability"],
            marker={
                "color": graph_df["Pressure"],
                "colorscale": MODERN_HEAT_COLORSCALE,
                "showscale": True,
                "colorbar": modern_colorbar("Mean Pressure (psi)"),
            },
            customdata=graph_df[["Pressure", "slip_pressure"]],
            hovertemplate=(
                "Fault: %{x}<br>Slip probability: %{y:.3f}<br>"
                "Mean pressure: %{customdata[0]:,.2f} psi<br>Slip threshold: %{customdata[1]:,.2f} psi<extra></extra>"
            ),
        ))
        apply_scientific_layout(fig, x_title="Fault ID", y_title="Slip Probability")
        fig.update_yaxes(range=[0, 1], tickformat=".2f")
        fig.update_layout(showlegend=False)
        return write_plotly_artifact(
            helper,
            fig,
            "fsp-probabilistic-hydrology-slip-potential",
            "Slip Potential",
            caption="Interactive probabilistic hydrology slip potential chart generated by FSP.",
            display_order=53,
            preferred_height=520,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None


def save_summary_artifacts(
    helper,
    step_index: int,
    fsp_df: pd.DataFrame,
    pressure_df: pd.DataFrame,
    year_of_interest: Optional[float] = None,
    include_fsp: bool = True,
):
    """Save FSP Through Time and Pressure Through Time graph artifacts for Step 6."""
    if include_fsp:
        save_time_series_artifact(
            helper,
            step_index,
            fsp_df,
            value_column="FSP",
            artifact_key="fsp-summary-fsp-through-time",
            title="FSP Through Time",
            y_label="Fault Slip Potential",
            display_order=60,
            y_range=[0, 1],
            show_fsp_background=True,
            show_color_tab=True,
            color_tab_label="FSP Range",
            default_color_min=0.0,
            default_color_max=1.0,
            year_of_interest=year_of_interest,
        )
    save_time_series_artifact(
        helper,
        step_index,
        pressure_df,
        value_column="Pressure",
        artifact_key="fsp-summary-pressure-through-time",
        title="Pressure Through Time",
        y_label="Pressure Change (psi)",
        display_order=61,
        y_range=None,
        show_fsp_background=False,
        show_color_tab=False,
        year_of_interest=year_of_interest,
    )


def save_time_series_artifact(
    helper,
    step_index: int,
    df: pd.DataFrame,
    *,
    value_column: str,
    artifact_key: str,
    title: str,
    y_label: str,
    display_order: int,
    y_range,
    show_fsp_background: bool = False,
    show_color_tab: bool = True,
    color_tab_label: str = "Color Range",
    default_color_min: Optional[float] = None,
    default_color_max: Optional[float] = None,
    year_of_interest: Optional[float] = None,
):
    """Build and register an interactive time-series graph artifact."""
    prefix = _warn_prefix(title)
    try:
        remove_step_messages(helper, step_index, prefix)
        if not has_columns(df, ["ID", "Year", value_column]):
            add_graph_warning(helper, step_index, f"{prefix} because required time-series columns are missing.")
            return None

        graph_df = _clean(df, ["Year", value_column])
        if graph_df.empty:
            add_graph_warning(helper, step_index, f"{prefix} because no valid time-series records were available.")
            return None

        series_payload = {}
        for fault_id, fault_df in graph_df.groupby(graph_df["ID"].astype(str), sort=True):
            fault_df = fault_df.sort_values("Year")
            series_payload[str(fault_id)] = {
                "x": fault_df["Year"].astype(int).tolist(),
                "y": fault_df[value_column].round(6).tolist(),
                "mode": "lines+markers",
                "hovertemplate": f"Fault: %{{fullData.name}}<br>Year: %{{x:.0f}}<br>{y_label}: %{{y:,.3f}}<extra></extra>",
            }

        default_id = next(iter(series_payload))
        html_text = _single_series_plotly_html(
            title=title,
            series_payload=series_payload,
            default_id=default_id,
            x_label="Year",
            y_label=y_label,
            y_range=y_range,
            y_tickformat=".2f" if y_range is not None else None,
            show_fsp_background=show_fsp_background,
            show_color_tab=show_color_tab,
            color_tab_label=color_tab_label,
            default_color_min=default_color_min,
            default_color_max=default_color_max,
            year_of_interest=year_of_interest,
        )
        return _write_html_artifact(
            helper,
            artifact_key=artifact_key,
            title=title,
            html_text=html_text,
            caption=f"Interactive {title.lower()} generated by FSP.",
            display_order=display_order,
            preferred_height=740,
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{prefix}: {exc}")
        return None

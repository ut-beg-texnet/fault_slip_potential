"""Mohr diagram HTML graph artifacts."""
import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from graphs.artifacts import (
    MODERN_FONT_FAMILY,
    SLIP_PRESSURE_COLOR_SCALE,
    YEAR_COLUMN,
    add_graph_warning,
    default_year,
    has_columns,
    modern_colorbar,
    remove_step_messages,
    write_plotly_artifact,
    year_select_css,
    year_select_html,
    years_in,
)

MESSAGE_PREFIX = "Mohr diagram graph was not generated"

# Dark-theme side panel for hydrology Mohr (2+ faults). Injected via extra_head
# so it only overrides .plot-shell when the selector is present.
_MOHR_SELECTOR_HEAD = """
  <style>
    .plot-shell {
      flex-direction: row;
      align-items: stretch;
    }
    .plot-shell-content {
      order: 1;
      position: relative;
      width: auto !important;
      height: auto !important;
      flex: 1 1 auto;
      min-width: 0;
      min-height: 0;
    }
    .mohr-fault-selector {
      order: 2;
      flex: 0 0 clamp(200px, 28%, 280px);
      width: clamp(200px, 28%, 280px);
      min-width: 200px;
      max-width: 280px;
      min-height: 0;
      display: flex;
      flex-direction: column;
      box-sizing: border-box;
      border: 1px solid #475569;
      border-radius: 8px;
      background: rgba(15, 23, 42, 0.96);
      color: #f8fafc;
      overflow: hidden;
    }
    .mohr-fault-selector-header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 10px 6px;
      border-bottom: 1px solid #334155;
      flex: 0 0 auto;
    }
    .mohr-fault-selector-title {
      font-weight: 700;
      font-size: 13px;
    }
    .mohr-fault-summary {
      color: #94a3b8;
      font-size: 11px;
      white-space: nowrap;
    }
    .mohr-fault-tools {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      padding: 8px 10px 6px;
      flex: 0 0 auto;
    }
    .mohr-fault-tools button {
      font: inherit;
      font-size: 11px;
      font-weight: 600;
      color: #f8fafc;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid #64748b;
      border-radius: 6px;
      padding: 5px 9px;
      cursor: pointer;
    }
    .mohr-fault-tools button:hover {
      background: #1e2937;
    }
    .mohr-fault-filter {
      margin: 0 10px 6px;
      width: calc(100% - 20px);
      box-sizing: border-box;
      padding: 6px 8px;
      color: #f8fafc;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid #64748b;
      border-radius: 6px;
      font: inherit;
      font-size: 12px;
      flex: 0 0 auto;
    }
    .mohr-fault-master {
      display: flex;
      align-items: center;
      gap: 8px;
      margin: 0 10px 6px;
      padding-bottom: 6px;
      border-bottom: 1px solid #334155;
      font-size: 12px;
      color: #cbd5e1;
      flex: 0 0 auto;
    }
    .mohr-fault-list {
      flex: 1 1 auto;
      min-height: 0;
      overflow-y: auto;
      padding: 4px 6px 8px;
      box-sizing: border-box;
    }
    .mohr-fault-item {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 7px 6px;
      border-radius: 6px;
      cursor: pointer;
      content-visibility: auto;
      contain-intrinsic-size: 32px;
    }
    .mohr-fault-item:hover {
      background: rgba(148, 163, 184, 0.12);
    }
    .mohr-fault-item input {
      margin: 0;
      flex: 0 0 auto;
    }
    .mohr-fault-swatch {
      width: 12px;
      height: 12px;
      border-radius: 999px;
      border: 1px solid rgba(248, 250, 252, 0.35);
      flex: 0 0 auto;
    }
    .mohr-fault-label {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 12px;
      flex: 1 1 auto;
    }
    @media (max-width: 720px) {
      .plot-shell {
        flex-direction: column;
      }
      .mohr-fault-selector {
        order: 2;
        flex: 0 0 auto;
        width: 100%;
        min-width: 0;
        max-width: none;
        max-height: 38%;
        min-height: 160px;
      }
    }
  </style>
"""

_MOHR_SELECTOR_SHELL = """
    <aside class="mohr-fault-selector" aria-label="Fault legend and selector">
      <div class="mohr-fault-selector-header">
        <div class="mohr-fault-selector-title">Faults</div>
        <div id="mohr-fault-summary" class="mohr-fault-summary"></div>
      </div>
      <div class="mohr-fault-tools">
        <button type="button" id="mohr-show-all">Show All</button>
        <button type="button" id="mohr-hide-all">Hide All</button>
      </div>
      <input type="search" id="mohr-fault-filter" class="mohr-fault-filter" placeholder="Filter faults..." aria-label="Filter faults">
      <label class="mohr-fault-master">
        <input type="checkbox" id="mohr-fault-all" checked>
        <span>All faults</span>
      </label>
      <div id="mohr-fault-list" class="mohr-fault-list"></div>
    </aside>
"""


def _artifact_key_title(step_index: int, artifact_key=None, title=None, display_order=None):
    if artifact_key and title and display_order is not None:
        return artifact_key, title, display_order
    if step_index == 3:
        return (
            artifact_key or "fsp-deterministic-hydrology-mohr-diagram",
            title or "Hydrology Mohr Diagram",
            42 if display_order is None else display_order,
        )
    return (
        artifact_key or "fsp-deterministic-geomechanics-mohr-diagram",
        title or "Mohr Diagram",
        20 if display_order is None else display_order,
    )


def _clean_numeric(df: pd.DataFrame, columns):
    result = df.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.dropna(subset=columns)


def _range_upper(values, multiplier=1.08):
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return 1.0
    upper = max(clean)
    return 1.0 if upper <= 0.0 else upper * multiplier


def _hex_to_rgb(hex_color: str):
    color = str(hex_color).lstrip("#")
    return tuple(int(color[index:index + 2], 16) for index in (0, 2, 4))


def _interpolate_slip_color(value: float, cmin: float, cmax: float) -> str:
    """Map remaining ΔP onto SLIP_PRESSURE_COLOR_SCALE for selector swatches."""
    span = float(cmax) - float(cmin)
    normalized = 0.5 if span <= 0 else (float(value) - float(cmin)) / span
    normalized = max(0.0, min(1.0, normalized))
    palette = [(float(stop), _hex_to_rgb(color)) for stop, color in SLIP_PRESSURE_COLOR_SCALE]
    if normalized <= palette[0][0]:
        red, green, blue = palette[0][1]
        return f"#{red:02x}{green:02x}{blue:02x}"
    for index in range(1, len(palette)):
        stop, color = palette[index]
        previous_stop, previous_color = palette[index - 1]
        if normalized <= stop:
            ratio = 0.0 if stop == previous_stop else (normalized - previous_stop) / (stop - previous_stop)
            blended = tuple(
                int(round(previous_color[channel] + (color[channel] - previous_color[channel]) * ratio))
                for channel in range(3)
            )
            return f"#{blended[0]:02x}{blended[1]:02x}{blended[2]:02x}"
    red, green, blue = palette[-1][1]
    return f"#{red:02x}{green:02x}{blue:02x}"


def _circle_stress_labels(stress_regime: str = None):
    """Map Mohr circle IDs to the stress pair represented by that circle."""
    regime = str(stress_regime or "").strip().lower().replace("_", " ").replace("-", " ")
    if "normal" in regime:
        principal = ["sigmaV", "sigmaH", "sigmah"]
    elif "strike" in regime or "slip" in regime:
        principal = ["sigmaH", "sigmaV", "sigmah"]
    elif "reverse" in regime or "thrust" in regime:
        principal = ["sigmaH", "sigmah", "sigmaV"]
    else:
        return {
            "circle1": "Circle 1",
            "circle2": "Circle 2",
            "circle3": "Circle 3",
        }

    display = {
        "sigmaV": "σV",
        "sigmaH": "σH",
        "sigmah": "σh",
    }
    return {
        "circle1": f"{display[principal[0]]} - {display[principal[2]]}",
        "circle2": f"{display[principal[1]]} - {display[principal[2]]}",
        "circle3": f"{display[principal[0]]} - {display[principal[1]]}",
    }


def _principal_stress_x_positions(arcs_df: pd.DataFrame, stress_regime: str = None):
    """Return {label: x_position} for σh, σH, σV on the Mohr diagram x-axis.

    Derived from the circle extents rather than raw stress values so this
    works for both the geomechanics and hydrology Mohr diagrams.
    """
    regime = str(stress_regime or "").strip().lower().replace("_", " ").replace("-", " ")
    if not any(k in regime for k in ("normal", "strike", "slip", "reverse", "thrust")):
        return {}
    c1 = arcs_df[arcs_df["id"] == "circle1"]["x"]
    c2 = arcs_df[arcs_df["id"] == "circle2"]["x"]
    if c1.empty or c2.empty:
        return {}
    sigma_max = float(c1.max())   # largest effective principal stress
    sigma_min = float(c1.min())   # smallest
    sigma_mid = float(c2.max())   # middle
    if "normal" in regime:
        principal = ["sigmaV", "sigmaH", "sigmah"]
    elif "strike" in regime or "slip" in regime:
        principal = ["sigmaH", "sigmaV", "sigmah"]
    else:
        principal = ["sigmaH", "sigmah", "sigmaV"]
    display = {"sigmaV": "σV", "sigmaH": "σH", "sigmah": "σh"}
    return {
        display[principal[0]]: sigma_max,
        display[principal[1]]: sigma_mid,
        display[principal[2]]: sigma_min,
    }


def _selector_faults_payload(fault_df: pd.DataFrame, color_column: str, cmin: float, cmax: float):
    """Compact {id, color} rows for the hydrology Mohr selector list."""
    payload = []
    seen = set()
    for _, row in fault_df.iterrows():
        fault_id = str(row["id"])
        if fault_id in seen:
            continue
        seen.add(fault_id)
        payload.append({
            "id": fault_id,
            "color": _interpolate_slip_color(float(row[color_column]), cmin, cmax),
        })
    return payload


def _fault_points_payload(fault_df: pd.DataFrame, hover_text, pressures):
    """Original fault-scatter coordinates so JS can filter without N marker traces."""
    return [
        {
            "id": str(row["id"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "text": hover_text[index],
            "color": float(pressures[index]),
        }
        for index, (_, row) in enumerate(fault_df.iterrows())
    ]


def _mohr_controls_script(
    min_pressure,
    max_pressure,
    fault_trace_index,
    x_upper,
    y_upper,
    *,
    selector_faults=None,
    fault_points=None,
    year_css="",
    year_html="",
    year_script="",
):
    """PSI color-range inputs plus optional hydrology fault-selector logic.

    ``year_css`` / ``year_html`` / ``year_script`` are empty for single-year diagrams,
    which leaves the output byte-identical to the pre-year-dropdown version.
    """
    selector_json = json.dumps(selector_faults or [], separators=(",", ":"))
    points_json = json.dumps(fault_points or [], separators=(",", ":"))
    has_selector_js = "true" if selector_faults else "false"
    return f"""
  <style>
    .plot-shell-content {{
      position: relative;
    }}
    .mohr-controls {{
      position: absolute;
      left: 88px;
      right: 16px;
      bottom: 10px;
      z-index: 10;
      display: flex;
      justify-content: flex-end;
      gap: 8px;
      color: #f8fafc;
      font-size: 12px;
      line-height: 1;
      pointer-events: none;
    }}
    .mohr-controls label {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      white-space: nowrap;
      pointer-events: auto;
    }}
    .mohr-controls input {{
      width: 82px;
      box-sizing: border-box;
      padding: 5px 7px;
      color: #f8fafc;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid #64748b;
      border-radius: 6px;
      font-size: 12px;
    }}{year_css}
  </style>
  <div class="mohr-controls" aria-label="Delta PP to slip PSI color range">
    {year_html}<label>Min PSI <input id="mohr-min-psi" type="number" step="any" value="{min_pressure}"></label>
    <label>Max PSI <input id="mohr-max-psi" type="number" step="any" value="{max_pressure}"></label>
  </div>
  <script>
    (function () {{
      const originalMin = {min_pressure};
      const originalMax = {max_pressure};
      const faultTraceIndex = {fault_trace_index};
      const dataXUpper = {x_upper};
      const dataYUpper = {y_upper};
      const hasSelector = {has_selector_js};
      const faultItems = {selector_json};
      const faultPoints = {points_json};
      const knownFaultIds = new Set(faultItems.map(function (item) {{ return item.id; }}));
      const selectedFaultIds = new Set(knownFaultIds);
      const minInput = document.getElementById('mohr-min-psi');
      const maxInput = document.getElementById('mohr-max-psi');
      let aspectResizeObserver = null;

      function findPlot() {{
        return document.querySelector('.plot-shell .js-plotly-plot');
      }}

      function placeControls() {{
        const plotContent = document.querySelector('.plot-shell-content');
        const controls = document.querySelector('.mohr-controls');
        if (plotContent && controls && controls.parentElement !== plotContent) {{
          plotContent.appendChild(controls);
        }}
      }}

      function validRange(minValue, maxValue) {{
        return Number.isFinite(minValue) && Number.isFinite(maxValue) && minValue < maxValue;
      }}

      function colorRange() {{
        let minValue = Number.parseFloat(minInput.value);
        let maxValue = Number.parseFloat(maxInput.value);
        if (!validRange(minValue, maxValue)) {{
          minValue = originalMin;
          maxValue = originalMax;
          minInput.value = originalMin;
          maxInput.value = originalMax;
        }}
        return {{ minValue: minValue, maxValue: maxValue }};
      }}

      function applyRange() {{
        const range = colorRange();
        const plot = findPlot();
        if (!plot || typeof Plotly === 'undefined') return;
        Plotly.restyle(plot, {{'marker.cmin': [range.minValue], 'marker.cmax': [range.maxValue]}}, [faultTraceIndex]);
      }}

      function updateMohrAspect() {{
        const plot = findPlot();
        if (!plot || typeof Plotly === 'undefined' || !plot._fullLayout) return;
        const plotSize = plot._fullLayout._size;
        if (!plotSize || !plotSize.w || !plotSize.h || !dataXUpper || !dataYUpper) return;
        const targetAspect = dataXUpper / dataYUpper;
        const domainHeight = Math.min(1, Math.max(0.2, plotSize.w / (plotSize.h * targetAspect)));
        Plotly.relayout(plot, {{
          'xaxis.autorange': false,
          'yaxis.autorange': false,
          'xaxis.range': [0, dataXUpper],
          'yaxis.range': [0, dataYUpper],
          'yaxis.domain': [1 - domainHeight, 1]
        }});
      }}

      function initializeMohrAspect() {{
        const plot = findPlot();
        if (!plot) {{
          window.setTimeout(initializeMohrAspect, 50);
          return;
        }}
        window.setTimeout(updateMohrAspect, 0);
        if (typeof ResizeObserver !== 'undefined' && !aspectResizeObserver) {{
          aspectResizeObserver = new ResizeObserver(function () {{
            window.requestAnimationFrame(updateMohrAspect);
          }});
          aspectResizeObserver.observe(plot);
        }} else {{
          window.addEventListener('resize', updateMohrAspect);
        }}
      }}

      function traceFaultId(trace) {{
        if (!trace) return null;
        let candidate = null;
        if (trace.meta && typeof trace.meta === 'object' && trace.meta.fault_id) {{
          candidate = String(trace.meta.fault_id);
        }} else if (typeof trace.meta === 'string' && trace.meta) {{
          candidate = String(trace.meta);
        }} else if (trace.legendgroup) {{
          candidate = String(trace.legendgroup);
        }}
        if (candidate && knownFaultIds.has(candidate)) return candidate;
        return null;
      }}

      function updateSummary() {{
        const summary = document.getElementById('mohr-fault-summary');
        if (summary) {{
          summary.textContent = selectedFaultIds.size + ' of ' + faultItems.length + ' faults visible';
        }}
        const master = document.getElementById('mohr-fault-all');
        if (master) {{
          master.checked = faultItems.length > 0 && selectedFaultIds.size === faultItems.length;
          master.indeterminate = selectedFaultIds.size > 0 && selectedFaultIds.size < faultItems.length;
        }}
      }}

      function applyFaultSelection() {{
        const plot = findPlot();
        if (!plot || typeof Plotly === 'undefined') return;
        const range = colorRange();
        const circleIndices = [];
        const visibilities = [];
        (plot.data || []).forEach(function (trace, index) {{
          const faultId = traceFaultId(trace);
          if (!faultId) return;
          circleIndices.push(index);
          visibilities.push(selectedFaultIds.has(faultId));
        }});
        if (circleIndices.length) {{
          Plotly.restyle(plot, {{ visible: visibilities }}, circleIndices);
        }}
        const xs = [];
        const ys = [];
        const texts = [];
        const colors = [];
        faultPoints.forEach(function (point) {{
          if (!selectedFaultIds.has(point.id)) return;
          xs.push(point.x);
          ys.push(point.y);
          texts.push(point.text);
          colors.push(point.color);
        }});
        Plotly.restyle(plot, {{
          x: [xs],
          y: [ys],
          text: [texts],
          'marker.color': [colors],
          'marker.cmin': [range.minValue],
          'marker.cmax': [range.maxValue]
        }}, [faultTraceIndex]);
      }}

      function populateLegend() {{
        const legend = document.getElementById('mohr-fault-list');
        const filterInput = document.getElementById('mohr-fault-filter');
        if (!legend) return;
        const query = ((filterInput && filterInput.value) || '').trim().toLowerCase();
        legend.innerHTML = '';
        faultItems.forEach(function (fault) {{
          const labelText = String(fault.id);
          if (query && labelText.toLowerCase().indexOf(query) === -1) return;
          const label = document.createElement('label');
          label.className = 'mohr-fault-item';
          const checkbox = document.createElement('input');
          checkbox.type = 'checkbox';
          checkbox.checked = selectedFaultIds.has(fault.id);
          checkbox.addEventListener('change', function () {{
            if (checkbox.checked) {{
              selectedFaultIds.add(fault.id);
            }} else {{
              selectedFaultIds.delete(fault.id);
            }}
            updateSummary();
            applyFaultSelection();
          }});
          const swatch = document.createElement('span');
          swatch.className = 'mohr-fault-swatch';
          swatch.style.backgroundColor = fault.color || '#e5e7eb';
          const text = document.createElement('span');
          text.className = 'mohr-fault-label';
          text.textContent = labelText;
          label.appendChild(checkbox);
          label.appendChild(swatch);
          label.appendChild(text);
          legend.appendChild(label);
        }});
        updateSummary();
      }}

      function setAllSelection(checked) {{
        selectedFaultIds.clear();
        if (checked) {{
          faultItems.forEach(function (fault) {{
            selectedFaultIds.add(fault.id);
          }});
        }}
        populateLegend();
        applyFaultSelection();
      }}

      function initializeSelector() {{
        if (!hasSelector) return;
        const filterInput = document.getElementById('mohr-fault-filter');
        const showAll = document.getElementById('mohr-show-all');
        const hideAll = document.getElementById('mohr-hide-all');
        const master = document.getElementById('mohr-fault-all');
        if (filterInput) {{
          filterInput.addEventListener('input', populateLegend);
        }}
        if (showAll) {{
          showAll.addEventListener('click', function () {{ setAllSelection(true); }});
        }}
        if (hideAll) {{
          hideAll.addEventListener('click', function () {{ setAllSelection(false); }});
        }}
        if (master) {{
          master.addEventListener('change', function () {{
            setAllSelection(master.checked);
          }});
        }}
        populateLegend();
      }}

      placeControls();
      minInput.addEventListener('input', applyRange);
      maxInput.addEventListener('input', applyRange);
      minInput.addEventListener('change', applyRange);
      maxInput.addEventListener('change', applyRange);
      initializeSelector();
      initializeMohrAspect();{year_script}
    }})();
  </script>
"""



# ---- year dropdown (multi-year hydrology Mohr) -----------------------------------------

# Dark overrides so the shared light year_select_css() matches the Min/Max PSI inputs.
_YEAR_CONTROL_CSS = """
    .mohr-controls .year-select-label {
      color: #f8fafc;
      font-size: 12px;
      font-weight: 400;
      gap: 4px;
    }
    .mohr-controls .year-select {
      font-size: 12px;
      font-weight: 400;
      color: #f8fafc;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid #64748b;
      padding: 4px 7px;
    }
    .mohr-controls .year-select option {
      color: #f8fafc;
      background: #0f172a;
    }
"""

# Appended inside the controls IIFE, so it shares findPlot/colorRange/faultPoints/etc.
_YEAR_SCRIPT_TEMPLATE = """

      const yearPayloads = __YEAR_PAYLOADS__;
      const sharedYearPayload = __SHARED_YEAR_PAYLOAD__;
      const circleTraceIndices = __CIRCLE_TRACE_INDICES__;
      const frictionTraceIndex = __FRICTION_TRACE_INDEX__;

      function hasOwn(object, key) {
        return object !== null && typeof object === 'object' && Object.prototype.hasOwnProperty.call(object, key);
      }

      function yearPart(payload, key, fallback) {
        if (hasOwn(payload, key)) return payload[key];
        if (hasOwn(sharedYearPayload, key)) return sharedYearPayload[key];
        return fallback;
      }

      function slotPart(payload, key, slot) {
        if (hasOwn(payload, key) && hasOwn(payload[key], slot)) return payload[key][slot];
        if (hasOwn(sharedYearPayload, key) && hasOwn(sharedYearPayload[key], slot)) return sharedYearPayload[key][slot];
        return [];
      }

      // Swap one year's data into the existing traces. Fault selection, the PSI colour
      // range and the zoom (layout.uirevision) are left as the user set them.
      function setMohrYear(value) {
        const payload = yearPayloads[String(value)];
        const plot = findPlot();
        if (!payload || !plot || typeof Plotly === 'undefined' || !plot.data) return;
        faultPoints.length = 0;
        yearPart(payload, 'points', []).forEach(function (point) { faultPoints.push(point); });
        const swatches = yearPart(payload, 'colors', {});
        faultItems.forEach(function (item) {
          item.color = hasOwn(swatches, item.id) ? swatches[item.id] : null;
        });
        const range = colorRange();
        const data = plot.data.map(function (trace) { return Object.assign({}, trace); });
        circleTraceIndices.forEach(function (traceIndex, slot) {
          const trace = data[traceIndex];
          if (!trace) return;
          trace.x = slotPart(payload, 'cx', slot);
          trace.y = slotPart(payload, 'cy', slot);
          const faultId = traceFaultId(trace);
          if (hasSelector && faultId) trace.visible = selectedFaultIds.has(faultId);
        });
        if (frictionTraceIndex >= 0 && data[frictionTraceIndex]) {
          data[frictionTraceIndex].x = yearPart(payload, 'fx', []);
          data[frictionTraceIndex].y = yearPart(payload, 'fy', []);
        }
        const shown = faultPoints.filter(function (point) {
          return !hasSelector || selectedFaultIds.has(point.id);
        });
        const faultTrace = data[faultTraceIndex];
        if (faultTrace) {
          faultTrace.x = shown.map(function (point) { return point.x; });
          faultTrace.y = shown.map(function (point) { return point.y; });
          faultTrace.text = shown.map(function (point) { return point.text; });
          faultTrace.marker = Object.assign({}, faultTrace.marker, {
            color: shown.map(function (point) { return point.color; }),
            cmin: range.minValue,
            cmax: range.maxValue
          });
        }
        const layout = Object.assign({}, plot.layout, {
          annotations: yearPart(payload, 'annotations', []),
          datarevision: 'year-' + String(value)
        });
        Plotly.react(plot, data, layout);
        if (hasSelector) populateLegend();
      }

      window.setMohrYear = setMohrYear;"""


def _safe_year(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _frame_for_year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Rows for ``year``; a frame without a Year column (or rows with a blank Year) is shared."""
    if YEAR_COLUMN not in df.columns:
        return df
    years = pd.to_numeric(df[YEAR_COLUMN], errors="coerce")
    return df[(years == year) | years.isna()]


def _script_json(value) -> str:
    return json.dumps(value, separators=(",", ":")).replace("</", "<\\/")


def _rounded(values, digits=3):
    return [round(float(value), digits) for value in values]


def _circle_groups(arcs_df: pd.DataFrame) -> dict:
    """Ordered {(circle_id, fault_id or None): rows}, one Plotly trace per entry."""
    groups = {}
    circle_ids = [value for value in arcs_df["id"].astype(str).unique() if value != "friction_line"]
    for circle_id in circle_ids:
        circle_df = arcs_df[arcs_df["id"].astype(str) == circle_id]
        grouped_circles = (
            list(circle_df.groupby("fault_id", sort=False))
            if "fault_id" in circle_df.columns
            else [(None, circle_df)]
        )
        for group_key, circle_group in grouped_circles:
            # Hydrology arcs are one triad per fault; the fault id lets the selector hide/show them.
            fault_id = str(group_key) if group_key is not None and pd.notna(group_key) else None
            groups[(circle_id, fault_id)] = circle_group
    return groups


def _fault_hover_text(fault_df: pd.DataFrame, color_column: str, is_hydrology_mohr: bool) -> list:
    hover_text = (
        "Fault: " + fault_df["id"].astype(str)
        + "<br>σ: " + fault_df["x"].map("{:,.2f}".format) + " psi"
        + "<br>τ: " + fault_df["y"].map("{:,.2f}".format) + " psi"
    )
    if is_hydrology_mohr:
        hover_text = (
            hover_text
            + "<br>Hydrology ΔP applied: " + fault_df["dp"].map("{:,.2f}".format) + " PSI"
            + "<br>Remaining ΔP to slip: " + fault_df[color_column].map("{:,.2f}".format) + " PSI"
        )
    else:
        hover_text = hover_text + "<br>Delta PP to slip: " + fault_df[color_column].map("{:,.2f}".format) + " PSI"
    return hover_text.tolist()


def _mohr_year_view(arcs_df: pd.DataFrame, fault_df: pd.DataFrame, color_column: str, is_hydrology_mohr: bool) -> dict:
    """Everything drawn for one year (or for the whole diagram when there are no years)."""
    circles = _circle_groups(arcs_df)
    friction = arcs_df[arcs_df["id"].astype(str) == "friction_line"]
    all_x = []
    all_y = []
    for circle_group in circles.values():
        all_x.extend(circle_group["x"].tolist())
        all_y.extend(np.maximum(circle_group["y"].to_numpy(), 0.0).tolist())
    all_x.extend(friction["x"].tolist())
    all_y.extend(friction["y"].tolist())
    all_x.extend(fault_df["x"].tolist())
    all_y.extend(fault_df["y"].tolist())
    return {
        "arcs": arcs_df,
        "circles": circles,
        "friction": friction,
        "faults": fault_df,
        "hover": _fault_hover_text(fault_df, color_column, is_hydrology_mohr),
        "pressures": fault_df[color_column].astype(float).to_numpy(),
        "all_x": all_x,
        "all_y": all_y,
    }


def _mohr_annotations(arcs_df: pd.DataFrame, stress_regime: str, x_upper: float) -> list:
    annotations = []
    if stress_regime:
        annotations.append({
            "xref": "paper",
            "yref": "paper",
            "x": 0.01,
            "y": 0.98,
            "text": f"Stress Regime: {stress_regime}",
            "showarrow": False,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": "rgba(15, 23, 42, 0.86)",
            "bordercolor": "#64748b",
            "borderwidth": 1,
            "borderpad": 4,
            "font": {"size": 12, "color": "#f8fafc"},
        })

    for label, x_pos in _principal_stress_x_positions(arcs_df, stress_regime).items():
        if 0 <= x_pos <= x_upper * 1.05:
            annotations.append({
                "x": x_pos,
                "y": 0,
                "xref": "x",
                "yref": "y",
                "text": label,
                "showarrow": False,
                "xanchor": "center",
                "yanchor": "bottom",
                "bgcolor": "rgba(17, 24, 39, 0.88)",
                "borderpad": 3,
                "font": {"size": 13, "color": "#06b6d4", "family": MODERN_FONT_FAMILY},
            })
    return annotations


def _split_shared_year_parts(per_year: dict, slot_keys=("cx", "cy")):
    """Move parts identical in every year into one shared payload so they aren't repeated."""
    years = list(per_year)
    shared = {}
    payloads = {str(year): {} for year in years}
    for key in per_year[years[0]]:
        values = [per_year[year][key] for year in years]
        if key in slot_keys:
            shared_slots = {}
            for slot in values[0]:
                slot_values = [value[slot] for value in values]
                if all(slot_value == slot_values[0] for slot_value in slot_values[1:]):
                    shared_slots[slot] = slot_values[0]
                else:
                    for year, slot_value in zip(years, slot_values):
                        payloads[str(year)].setdefault(key, {})[slot] = slot_value
            if shared_slots:
                shared[key] = shared_slots
        elif all(value == values[0] for value in values[1:]):
            shared[key] = values[0]
        else:
            for year, value in zip(years, values):
                payloads[str(year)][key] = value
    return shared, payloads


def save_mohr_diagram_graph_artifact(
    helper,
    arcs_df: pd.DataFrame,
    slip_df: pd.DataFrame,
    fault_df: pd.DataFrame,
    *,
    step_index: int = 1,
    artifact_key: str = None,
    title: str = None,
    display_order: int = None,
    stress_regime: str = None,
    selected_year=None,
):
    """Generate a Plotly Mohr circle diagram and register it with the portal.

    ``arcs_df`` and ``fault_df`` may carry a ``Year`` column (one block per year, as
    concatenated by step 4); a frame without it is shared by every year. With two or
    more years the page gets a year dropdown, opening on ``selected_year`` when it is
    one of them, else the latest year. ``slip_df`` is not drawn (``fault_df`` carries
    the same values); it is accepted for call-site compatibility.
    """
    try:
        remove_step_messages(helper, step_index, MESSAGE_PREFIX)
        if not has_columns(arcs_df, ["id", "x", "y"]) or not has_columns(fault_df, ["id", "x", "y"]):
            add_graph_warning(helper, step_index, f"{MESSAGE_PREFIX} because required Mohr diagram columns are missing.")
            return None

        arcs_df = _clean_numeric(arcs_df, ["x", "y"])
        fault_df = _clean_numeric(fault_df, ["x", "y"])
        if arcs_df.empty or fault_df.empty:
            add_graph_warning(helper, step_index, f"{MESSAGE_PREFIX} because the Mohr diagram data is empty.")
            return None

        years = sorted(set(years_in(arcs_df)) | set(years_in(fault_df)))
        multi_year = len(years) >= 2
        if not multi_year:
            # 0 or 1 year: render exactly as before the year dropdown existed.
            if YEAR_COLUMN in arcs_df.columns:
                arcs_df = arcs_df.drop(columns=[YEAR_COLUMN])
            if YEAR_COLUMN in fault_df.columns:
                fault_df = fault_df.drop(columns=[YEAR_COLUMN])

        artifact_key, title, display_order = _artifact_key_title(step_index, artifact_key, title, display_order)
        is_hydrology_mohr = "dp" in fault_df.columns and "slip_pressure" in fault_df.columns
        color_column = "pore_pressure_slip" if "pore_pressure_slip" in fault_df.columns else None
        if color_column is None and "slip_pressure" in fault_df.columns:
            color_column = "slip_pressure"
        if color_column is None and "dp" in fault_df.columns:
            color_column = "dp"
        if color_column is None:
            fault_df["delta_pressure"] = 0.0
            color_column = "delta_pressure"
        if "dp" in fault_df.columns:
            fault_df["dp"] = pd.to_numeric(fault_df["dp"], errors="coerce").fillna(0.0)
        fault_df[color_column] = pd.to_numeric(fault_df[color_column], errors="coerce").fillna(0.0)
        pressure_colorbar_title = "Remaining ΔP to slip (PSI)" if is_hydrology_mohr else "Delta PP to slip (PSI)"
        show_fault_selector = (
            is_hydrology_mohr
            and "fault_id" in arcs_df.columns
            and fault_df["id"].astype(str).nunique() >= 2
        )

        if multi_year:
            year_keys = years
            current_year = default_year(years, _safe_year(selected_year))
            views = {
                year: _mohr_year_view(
                    _frame_for_year(arcs_df, year), _frame_for_year(fault_df, year), color_column, is_hydrology_mohr
                )
                for year in years
            }
        else:
            year_keys = [None]
            current_year = None
            views = {None: _mohr_year_view(arcs_df, fault_df, color_column, is_hydrology_mohr)}
        current = views[current_year]

        # One trace per (circle, fault) seen in any year, so switching years only swaps data.
        slots = []
        for year in year_keys:
            slots.extend(slot for slot in views[year]["circles"] if slot not in slots)

        fig = go.Figure()
        circle_labels = _circle_stress_labels(stress_regime)
        circle_trace_indices = []
        for slot in slots:
            circle_id, fault_id = slot
            circle_label = circle_labels.get(circle_id, circle_id.replace("_", " ").title())
            circle_group = current["circles"].get(slot)
            trace_kwargs = {
                "x": circle_group["x"] if circle_group is not None else [],
                "y": circle_group["y"] if circle_group is not None else [],
                "mode": "lines",
                "name": circle_label,
                "showlegend": False,
                "line": {"width": 2.2, "color": "#e5e7eb"},
                "hovertemplate": f"{circle_label}<br>σ: %{{x:,.2f}} psi<br>τ: %{{y:,.2f}} psi<extra></extra>",
            }
            if fault_id is not None:
                trace_kwargs["meta"] = {"fault_id": fault_id}
                trace_kwargs["legendgroup"] = fault_id
            circle_trace_indices.append(len(fig.data))
            fig.add_trace(go.Scatter(**trace_kwargs))

        friction_trace_index = -1
        if any(not views[year]["friction"].empty for year in year_keys):
            slip_line = current["friction"]
            friction_trace_index = len(fig.data)
            fig.add_trace(go.Scatter(
                x=slip_line["x"],
                y=slip_line["y"],
                mode="lines",
                name="Frictional Slip Line",
                line={"width": 2.2, "color": "#f43f5e"},
                hovertemplate="Frictional Slip Line<br>σ: %{x:,.2f} psi<br>τ: %{y:,.2f} psi<extra></extra>",
            ))

        # Colour range and axis extents span every year so years compare on one scale.
        all_pressures = fault_df[color_column].astype(float).to_numpy()
        cmin = 0.0
        cmax = float(np.nanmax(all_pressures)) if len(all_pressures) else 1.0
        if cmax <= cmin:
            cmax = cmin + 1.0

        pressures = current["pressures"]
        hover_text = current["hover"]
        current_faults = current["faults"]

        fig.add_trace(go.Scatter(
            x=[-1.0],
            y=[-1.0],
            mode="markers",
            name="Faults",
            marker={"size": 9, "symbol": "circle-open", "color": "#ffffff", "line": {"width": 2, "color": "#f8fafc"}},
            hoverinfo="skip",
            showlegend=True,
        ))
        fig.add_trace(go.Scatter(
            x=current_faults["x"],
            y=current_faults["y"],
            mode="markers",
            name="Faults",
            text=hover_text,
            showlegend=False,
            marker={
                "size": 9,
                "color": pressures,
                "cmin": cmin,
                "cmax": cmax,
                "colorscale": SLIP_PRESSURE_COLOR_SCALE,
                "showscale": True,
                "colorbar": modern_colorbar(pressure_colorbar_title, horizontal=True, dark=True),
                "line": {"width": 1, "color": "#111827"},
            },
            hovertemplate="%{text}<extra></extra>",
        ))
        fault_trace_index = len(fig.data) - 1

        all_x = [value for year in year_keys for value in views[year]["all_x"]]
        all_y = [value for year in year_keys for value in views[year]["all_y"]]
        x_upper = _range_upper(all_x, 1.05)
        y_upper = _range_upper(all_y, 1.08)
        x_upper = max(x_upper, y_upper * 2.8)

        fig.update_layout(
            autosize=True,
            margin={"l": 78, "r": 38, "t": 48, "b": 150},
            font={"family": MODERN_FONT_FAMILY, "color": "#f8fafc"},
            xaxis={
                "title": {"text": "σ Effective Normal Stress (psi)", "standoff": 8},
                "range": [0.0, x_upper],
                "tickformat": ",.0f",
                "separatethousands": True,
                "automargin": True,
                "showgrid": True,
                "gridcolor": "#334155",
                "linecolor": "#f8fafc",
                "tickcolor": "#f8fafc",
                "zeroline": False,
            },
            yaxis={
                "title": {"text": "τ Shear Stress (psi)", "standoff": 10},
                "range": [0.0, y_upper],
                "tickformat": ",.0f",
                "separatethousands": True,
                "automargin": True,
                "scaleanchor": "x",
                "scaleratio": 1,
                "showgrid": True,
                "gridcolor": "#334155",
                "linecolor": "#f8fafc",
                "tickcolor": "#f8fafc",
                "zeroline": False,
            },
            legend={
                "orientation": "h",
                "x": 0,
                "y": 1.03,
                "xanchor": "left",
                "yanchor": "bottom",
                "bgcolor": "rgba(15, 23, 42, 0.86)",
                "bordercolor": "#475569",
                "borderwidth": 1,
            },
            annotations=_mohr_annotations(current["arcs"], stress_regime, x_upper),
            hovermode="closest",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            hoverlabel={"bgcolor": "#111827", "bordercolor": "#64748b", "font": {"color": "#f8fafc"}},
        )

        selector_faults = (
            _selector_faults_payload(fault_df, color_column, cmin, cmax)
            if show_fault_selector
            else None
        )
        fault_points = (
            _fault_points_payload(current_faults, hover_text, pressures)
            if show_fault_selector or multi_year
            else None
        )

        year_kwargs = {}
        if multi_year:
            fig.update_layout(uirevision="mohr-year")

            def year_colors(view):
                return {
                    item["id"]: item["color"]
                    for item in _selector_faults_payload(view["faults"], color_column, cmin, cmax)
                }

            if selector_faults:
                # List every fault seen in any year; swatches show the opening year's colour.
                opening_colors = year_colors(current)
                for item in selector_faults:
                    item["color"] = opening_colors.get(item["id"])

            per_year = {}
            for year in years:
                view = views[year]
                per_year[year] = {
                    "cx": {
                        index: _rounded(view["circles"][slot]["x"]) if slot in view["circles"] else []
                        for index, slot in enumerate(slots)
                    },
                    "cy": {
                        index: _rounded(view["circles"][slot]["y"]) if slot in view["circles"] else []
                        for index, slot in enumerate(slots)
                    },
                    "fx": _rounded(view["friction"]["x"]),
                    "fy": _rounded(view["friction"]["y"]),
                    "points": _fault_points_payload(view["faults"], view["hover"], view["pressures"]),
                    "colors": year_colors(view),
                    "annotations": _mohr_annotations(view["arcs"], stress_regime, x_upper),
                }
            shared_payload, year_payloads = _split_shared_year_parts(per_year)
            year_kwargs = {
                "year_css": year_select_css() + _YEAR_CONTROL_CSS,
                "year_html": year_select_html(years, current_year, onchange="setMohrYear(this.value)") + "\n    ",
                "year_script": (
                    _YEAR_SCRIPT_TEMPLATE
                    .replace("__YEAR_PAYLOADS__", _script_json(year_payloads))
                    .replace("__SHARED_YEAR_PAYLOAD__", _script_json(shared_payload))
                    .replace("__CIRCLE_TRACE_INDICES__", _script_json(circle_trace_indices))
                    .replace("__FRICTION_TRACE_INDEX__", str(friction_trace_index))
                ),
            }

        return write_plotly_artifact(
            helper,
            fig,
            artifact_key,
            title,
            caption="Interactive Mohr diagram generated by FSP.",
            display_order=display_order,
            preferred_height=560,
            dark=True,
            extra_head=_MOHR_SELECTOR_HEAD if show_fault_selector else "",
            extra_shell_html=_MOHR_SELECTOR_SHELL if show_fault_selector else "",
            extra_body=_mohr_controls_script(
                cmin,
                cmax,
                fault_trace_index,
                x_upper,
                y_upper,
                selector_faults=selector_faults,
                fault_points=fault_points,
                **year_kwargs,
            ),
        )
    except Exception as exc:
        add_graph_warning(helper, step_index, f"{MESSAGE_PREFIX}: {exc}")
        return None

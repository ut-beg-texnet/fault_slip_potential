"""Year dropdown on the hydrology Mohr diagram graph artifact."""
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from fsp.geomechanics.mohr import mohr_diagram_hydro_data_to_d3_portal
from fsp.geomechanics.slip import analyze_fault_hydro
from fsp.models.stress import StressState
from graphs.mohr_diagram import save_mohr_diagram_graph_artifact

REFERENCE_DEPTH_FT = 11000.0
SV_PSI = 1.1 * REFERENCE_DEPTH_FT
SHMIN_PSI = 0.693 * REFERENCE_DEPTH_FT
SHMAX_PSI = 1.11 * REFERENCE_DEPTH_FT
P0_PSI = 0.43 * REFERENCE_DEPTH_FT
MAX_STRESS_AZIMUTH_DEG = 70.0
FRICTION_COEFFICIENT = 0.58

FAULT_IDS = ["A", "B", "C"]
STRIKES = [30.0, 60.0, 120.0]
DIPS = [75.0, 60.0, 85.0]
# Deterministic hydrology pressure per fault, rising year on year.
PRESSURES_BY_YEAR = {
    2024: [10.0, 40.0, 0.0],
    2025: [150.0, 400.0, 25.0],
    2026: [300.0, 900.0, 60.0],
}
ARTIFACT_KEY = "fsp-deterministic-hydrology-mohr-diagram"
UUID_PATTERN = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class _FakeHelper:
    def __init__(self, scratch_path):
        self.scratchPath = str(scratch_path)
        self.origArgsData = {
            "SessionState": {"StepState": [{"Messages": []} for _ in range(6)]},
            "GraphArtifacts": [],
        }
        self.artifacts = []

    def addMessageWithStepIndex(self, step_index, message, severity):
        self.origArgsData["SessionState"]["StepState"][step_index]["Messages"].append({
            "MessageContent": message,
            "Severity": severity,
        })

    def saveGraphArtifact(self, **kwargs):
        self.artifacts.append(kwargs)

    def messages(self, step_index=3):
        return [m["MessageContent"] for m in self.origArgsData["SessionState"]["StepState"][step_index]["Messages"]]


def _hydro_frames(pressures, fault_ids=FAULT_IDS):
    """Mohr frames exactly as step 4 builds them for one year's fault pressures."""
    index = [FAULT_IDS.index(fault_id) for fault_id in fault_ids]
    state = StressState(np.array([SV_PSI, SHMIN_PSI, SHMAX_PSI]), MAX_STRESS_AZIMUTH_DEG)
    results = [
        analyze_fault_hydro(STRIKES[i], DIPS[i], FRICTION_COEFFICIENT, state, P0_PSI, float(pressures[i]))
        for i in index
    ]
    return mohr_diagram_hydro_data_to_d3_portal(
        SHMIN_PSI, SHMAX_PSI, SV_PSI,
        [r["shear_stress"] for r in results],
        [r["normal_stress"] for r in results],
        P0_PSI,
        [float(pressures[i]) for i in index],
        [STRIKES[i] for i in index],
        FRICTION_COEFFICIENT,
        list(fault_ids),
        [r["slip_pressure"] for r in results],
    )


def _multi_year_frames(missing=None):
    """Concatenate per-year frames with a Year column; ``missing`` = {year: fault_id} to drop."""
    missing = missing or {}
    arcs, slips, faults = [], [], []
    for year, pressures in PRESSURES_BY_YEAR.items():
        fault_ids = [f for f in FAULT_IDS if f != missing.get(year)]
        arcs_df, slip_df, fault_df = _hydro_frames(pressures, fault_ids)
        for frame, bucket in ((arcs_df, arcs), (slip_df, slips), (fault_df, faults)):
            frame = frame.copy()
            frame["Year"] = year
            bucket.append(frame)
    return (pd.concat(frames, ignore_index=True) for frames in (arcs, slips, faults))


def _save(tmp_path, arcs_df, slip_df, fault_df, **kwargs):
    helper = _FakeHelper(tmp_path)
    path = save_mohr_diagram_graph_artifact(
        helper, arcs_df, slip_df, fault_df,
        step_index=3,
        artifact_key=ARTIFACT_KEY,
        title="Hydrology Mohr Diagram",
        display_order=42,
        stress_regime="Strike-Slip",
        **kwargs,
    )
    html = open(path, encoding="utf-8").read() if path else None
    return helper, path, html


def _script_json(html, name):
    match = re.search(rf"const {name} = (.*?);\n", html)
    assert match, f"{name} not found"
    return json.loads(match.group(1))


def _js_number(html, name):
    match = re.search(rf"const {name} = ([-0-9.eE+]+);", html)
    assert match, f"{name} not found"
    return float(match.group(1))


class TestSingleYearUnchanged:
    def test_one_year_column_renders_same_html_as_no_year(self, tmp_path):
        arcs_df, slip_df, fault_df = _hydro_frames(PRESSURES_BY_YEAR[2025])
        _, _, plain_html = _save(tmp_path / "plain", arcs_df, slip_df, fault_df)

        with_year = [frame.assign(Year=2025) for frame in (arcs_df, slip_df, fault_df)]
        _, _, year_html = _save(tmp_path / "year", *with_year, selected_year=2025)

        assert plain_html is not None
        assert UUID_PATTERN.sub("ID", plain_html) == UUID_PATTERN.sub("ID", year_html)
        for marker in ("year-select", "setMohrYear", "yearPayloads", "uirevision"):
            assert marker not in plain_html

    def test_geomechanics_mohr_without_year_has_no_dropdown(self, tmp_path):
        arcs_df = pd.DataFrame({
            "id": ["circle1", "circle1", "friction_line", "friction_line"],
            "x": [0.0, 10.0, 0.0, 10.0],
            "y": [0.0, 5.0, 0.0, 6.0],
        })
        fault_df = pd.DataFrame({"id": ["F1", "F2"], "x": [5.0, 6.0], "y": [2.5, 3.0], "slip_pressure": [100.0, 80.0]})
        slip_df = pd.DataFrame({"id": ["F1", "F2"], "slip_pressure": [100.0, 80.0]})
        helper = _FakeHelper(tmp_path)

        path = save_mohr_diagram_graph_artifact(helper, arcs_df, slip_df, fault_df, step_index=1, stress_regime="Normal")

        html = open(path, encoding="utf-8").read()
        assert "year-select" not in html
        assert helper.artifacts[0]["key"] == "fsp-deterministic-geomechanics-mohr-diagram"


class TestMultiYear:
    def test_dropdown_lists_every_year_and_opens_on_latest(self, tmp_path):
        helper, path, html = _save(tmp_path, *_multi_year_frames())

        assert path is not None
        assert helper.messages() == []
        assert helper.artifacts[0]["key"] == ARTIFACT_KEY
        assert re.findall(r'<option value="(\d+)"', html) == ["2024", "2025", "2026"]
        assert '<option value="2026" selected>' in html
        assert html.count(" selected>") == 1
        assert 'id="year-select"' in html
        assert "setMohrYear(this.value)" in html
        # The select lives in the existing PSI controls bar and is restyled for the dark theme.
        controls = html[html.index('<div class="mohr-controls"'):html.index('id="mohr-min-psi"')]
        assert 'id="year-select"' in controls
        assert ".mohr-controls .year-select {" in html
        assert '"uirevision":"mohr-year"' in html
        assert "Plotly.react(plot, data, layout)" in html

    def test_each_year_has_its_own_payload(self, tmp_path):
        _, _, html = _save(tmp_path, *_multi_year_frames())

        payloads = _script_json(html, "yearPayloads")
        shared = _script_json(html, "sharedYearPayload")
        assert set(payloads) == {"2024", "2025", "2026"}
        # Fault stresses and remaining slip pressure change with pressure every year.
        for year, payload in payloads.items():
            assert {point["id"] for point in payload["points"]} == set(FAULT_IDS)
            assert "cx" in payload
        assert payloads["2024"]["points"] != payloads["2026"]["points"]
        # Circle shapes (y) don't depend on pore pressure, so they're stored once.
        assert "cy" in shared and "cy" not in payloads["2024"]
        b_2024 = next(p for p in payloads["2024"]["points"] if p["id"] == "B")
        b_2026 = next(p for p in payloads["2026"]["points"] if p["id"] == "B")
        assert b_2026["color"] < b_2024["color"]

    def test_colour_range_and_axes_span_all_years(self, tmp_path):
        arcs_df, _, fault_df = _multi_year_frames()
        _, _, html = _save(tmp_path, arcs_df, None, fault_df)

        # Lowest pressure year (2024) has the largest remaining ΔP, not the opening year 2026.
        assert _js_number(html, "originalMax") == pytest.approx(fault_df["slip_pressure"].max())
        assert fault_df.loc[fault_df["Year"] == 2026, "slip_pressure"].max() < fault_df["slip_pressure"].max()
        assert _js_number(html, "dataXUpper") >= arcs_df["x"].max()
        assert _js_number(html, "dataYUpper") >= fault_df["y"].max()

    def test_selected_year_opens_that_year(self, tmp_path):
        _, _, html = _save(tmp_path, *_multi_year_frames(), selected_year=2025)

        assert '<option value="2025" selected>' in html
        assert html.count(" selected>") == 1

    @pytest.mark.parametrize("selected_year", [1999, "not-a-year"])
    def test_unknown_selected_year_opens_latest(self, tmp_path, selected_year):
        helper, path, html = _save(tmp_path, *_multi_year_frames(), selected_year=selected_year)

        assert path is not None
        assert helper.messages() == []
        assert '<option value="2026" selected>' in html

    def test_fault_missing_in_one_year_has_no_point_that_year(self, tmp_path):
        helper, path, html = _save(tmp_path, *_multi_year_frames(missing={2025: "B", 2026: "C"}))

        assert path is not None
        assert helper.messages() == []
        payloads = _script_json(html, "yearPayloads")
        assert {p["id"] for p in payloads["2024"]["points"]} == {"A", "B", "C"}
        assert {p["id"] for p in payloads["2025"]["points"]} == {"A", "C"}
        assert {p["id"] for p in payloads["2026"]["points"]} == {"A", "B"}
        # C is missing in the opening year but still listed in the selector.
        assert '"id":"C"' in html.split("const faultItems = ", 1)[1].split(";\n", 1)[0]
        assert "B" not in payloads["2025"]["colors"]

    def test_frame_without_year_is_shared_by_every_year(self, tmp_path):
        arcs_df, slip_df, fault_df = _multi_year_frames()
        shared_arcs = arcs_df[arcs_df["Year"] == 2024].drop(columns=["Year"])

        helper, path, html = _save(tmp_path, shared_arcs, slip_df, fault_df)

        assert path is not None
        assert helper.messages() == []
        shared = _script_json(html, "sharedYearPayload")
        assert {"cx", "cy", "fx", "fy", "annotations"} <= set(shared)
        assert '<option value="2026" selected>' in html

    def test_inline_scripts_are_valid_javascript(self, tmp_path):
        node = shutil.which("node")
        if node is None:
            pytest.skip("node is not available to syntax-check the inline scripts")
        _, _, html = _save(tmp_path, *_multi_year_frames(missing={2025: "B"}))

        scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S)
        assert any("setMohrYear" in script for script in scripts)
        for index, script in enumerate(scripts):
            script_path = tmp_path / f"inline_{index}.js"
            script_path.write_text(script, encoding="utf-8")
            result = subprocess.run([node, "--check", str(script_path)], capture_output=True, text=True)
            assert result.returncode == 0, result.stderr

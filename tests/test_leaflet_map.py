import csv
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from graphs.leaflet_map import (
    DETERMINISTIC_GEOMECHANICS_FIELD_LABELS,
    _apply_year_values,
    _pressure_grid_to_rgba,
    save_fault_results_map_artifact,
    save_hydrology_heatmap_fault_map_artifact,
    save_model_inputs_map_artifact,
    well_info_to_map_df,
)
from fsp.io.wells import preprocess_well_data
from graphs.hydrology_map import (
    _grid_payload,
    save_direct_hydrology_pressure_map_artifact,
)
from graphs.injection_rate import save_injection_rate_graph_artifact
from graphs.mohr_diagram import save_mohr_diagram_graph_artifact
from graphs.artifacts import FSP_COLOR_SCALE, SLIP_PRESSURE_COLOR_SCALE


class DummyHelper:
    def __init__(self, scratch_path):
        self.scratchPath = str(scratch_path)
        self.origArgsData = {
            "GraphArtifacts": [],
            "SessionState": {
                "StepState": [
                    {"Messages": []},
                ],
            },
        }

    def saveGraphArtifact(self, **artifact):
        self.origArgsData["GraphArtifacts"].append(artifact)

    def addMessageWithStepIndex(self, step_index, message_content, message_level):
        self.origArgsData["SessionState"]["StepState"][step_index]["Messages"].append({
            "MessageContent": message_content,
            "MessageLevel": message_level,
        })


def test_model_inputs_map_uses_single_html_artifact_with_embedded_payload(tmp_path):
    helper = DummyHelper(tmp_path)
    faults_df = pd.DataFrame({
        "FaultID": ["fault-row-value"],
        "Latitude(WGS84)": [31.2],
        "Longitude(WGS84)": [-100.4],
        "Strike": [45],
        "Dip": [60],
    })
    injection_df = pd.DataFrame({
        "WellID": ["well-row-value"],
        "Latitude(WGS84)": [31.1],
        "Longitude(WGS84)": [-100.2],
    })

    output_path = save_model_inputs_map_artifact(helper, 0, faults_df, injection_df)

    assert output_path is not None
    assert helper.origArgsData["GraphArtifacts"][0]["renderer"] == "html"
    assert helper.origArgsData["GraphArtifacts"][0]["contentType"] == "text/html"
    html_text = open(output_path, encoding="utf-8").read()
    assert "fault-row-value" in html_text
    assert "well-row-value" in html_text
    assert "setAllFaults(true)" in html_text
    assert "setAllWells(true)" in html_text
    assert "fault-search" in html_text
    assert "well-search" in html_text
    assert "preferCanvas: true" in html_text
    assert not (tmp_path / "graphs" / "map_data").exists()


def test_leaflet_missing_geometry_columns_adds_warning_and_keeps_valid_layers(tmp_path):
    helper = DummyHelper(tmp_path)
    faults_df = pd.DataFrame({
        "FaultID": ["fault-1"],
        "Latitude(WGS84)": [31.2],
        "Longitude(WGS84)": [-100.4],
    })
    injection_df = pd.DataFrame({
        "WellID": ["well-without-location"],
    })

    output_path = save_model_inputs_map_artifact(helper, 0, faults_df, injection_df)

    assert output_path is not None
    html_text = open(output_path, encoding="utf-8").read()
    assert "fault-1" in html_text
    assert "well-without-location" not in html_text
    messages = helper.origArgsData["SessionState"]["StepState"][0]["Messages"]
    assert len(messages) == 1
    assert "injection wells layer skipped" in messages[0]["MessageContent"]
    assert messages[0]["MessageLevel"] == 1


def test_geomechanics_map_manifest_includes_faults_wells_and_dynamic_range_controls(tmp_path):
    helper = DummyHelper(tmp_path)
    faults_df = pd.DataFrame({
        "FaultID": ["fault-row-value-1", "fault-row-value-2"],
        "wkt": ["LINESTRING (-100 31,-99.9 31.1)", "LINESTRING (-100.2 31.2,-100.1 31.3)"],
        "Latitude(WGS84)": [31.0, 31.2],
        "Longitude(WGS84)": [-100.0, -100.2],
        "Strike": [45.0, 50.0],
        "Dip": [60.0, 65.0],
        "slip_pressure": [100.0, 500.0],
        "coulomb_failure_function": [1.0, 2.0],
        "shear_capacity_utilization": [0.2, 0.4],
    })
    wells_df = pd.DataFrame({
        "WellID": ["well-row-value-1", "well-row-value-2"],
        "Latitude(WGS84)": [31.05, 31.25],
        "Longitude(WGS84)": [-100.05, -100.25],
    })

    output_path = save_fault_results_map_artifact(
        helper,
        0,
        faults_df,
        artifact_key="fsp-deterministic-geomechanics-map",
        title="Deterministic Geomechanics Map",
        caption="Leaflet map of deterministic geomechanics fault results.",
        display_order=21,
        result_fields=["slip_pressure", "coulomb_failure_function", "shear_capacity_utilization"],
        color="#7c3aed",
        value_column="slip_pressure",
        legend_title="Deterministic Pore Pressure to Slip",
        value_min_default=0.0,
        well_df=wells_df,
        field_labels=DETERMINISTIC_GEOMECHANICS_FIELD_LABELS,
    )

    assert output_path is not None
    assert helper.origArgsData["GraphArtifacts"][0]["renderer"] == "leaflet-map"
    assert helper.origArgsData["GraphArtifacts"][0]["contentType"] == "application/json"
    import json
    manifest = json.load(open(output_path, encoding="utf-8"))
    layer_keys = [layer["key"] for layer in manifest["layers"]]
    assert "fault-results" in layer_keys
    assert "fault-midpoints" in layer_keys
    assert "fault-result-1" in layer_keys
    assert "fault-midpoint-1" in layer_keys
    assert "fault-result-2" in layer_keys
    assert "fault-midpoint-2" in layer_keys
    assert "injection-wells" in layer_keys
    assert "injection-well-1" in layer_keys
    assert "injection-well-2" in layer_keys
    assert {group["key"] for group in manifest["filterControls"]["groups"]} == {"fault-results", "injection-wells"}
    fault_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-results")
    midpoint_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-midpoints")
    wells_layer = next(layer for layer in manifest["layers"] if layer["key"] == "injection-wells")
    fault_item_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-result-1")
    midpoint_item_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-midpoint-1")
    assert fault_layer["type"] == "line"
    assert fault_layer["style"]["valueColumn"] == "slip_pressure"
    assert fault_layer["style"]["legendTitle"] == "Deterministic Pore Pressure to Slip"
    assert fault_layer["style"]["minValue"] == 0.0
    assert fault_layer["style"]["maxValue"] == 500.0
    assert fault_layer["style"]["allowUserRange"] is True
    assert fault_layer["fieldLabels"]["slip_pressure"] == "Deterministic Pore Pressure to Slip"
    assert fault_layer["fieldLabels"]["coulomb_failure_function"] == "Coulomb Failure Function"
    assert "legendTitle" not in fault_item_layer["style"]
    assert "allowUserRange" not in fault_item_layer["style"]
    assert fault_item_layer["style"]["valueColumn"] == "slip_pressure"
    assert midpoint_layer["type"] == "point"
    assert midpoint_layer["filter"]["groupKey"] == "fault-results"
    assert midpoint_layer["filter"]["isAll"] is True
    assert midpoint_layer["style"]["valueColumn"] == "slip_pressure"
    assert midpoint_layer["style"]["colorScale"] == fault_layer["style"]["colorScale"]
    assert "legendTitle" not in midpoint_layer["style"]
    assert "allowUserRange" not in midpoint_layer["style"]
    assert midpoint_item_layer["filter"]["itemValue"] == fault_item_layer["filter"]["itemValue"]
    assert midpoint_item_layer["style"]["valueColumn"] == "slip_pressure"
    assert wells_layer["key"] == "injection-wells"
    assert wells_layer["type"] == "point"
    fault_layer_df = pd.read_csv(tmp_path / fault_layer["source"]["path"])
    wells_layer_df = pd.read_csv(tmp_path / wells_layer["source"]["path"])
    assert "fault-row-value-1" in set(fault_layer_df["FaultID"])
    assert "fault-row-value-2" in set(fault_layer_df["FaultID"])
    assert "well-row-value-1" in set(wells_layer_df["WellID"])
    assert "well-row-value-2" in set(wells_layer_df["WellID"])


def test_results_map_wells_layer_built_from_injection_tool_well_info(tmp_path):
    helper = DummyHelper(tmp_path)
    injection_df = pd.DataFrame({
        "API Number": ["0042301234", "0042301234", "0042305678"],
        "Surface Latitude": [31.05, 31.05, 31.25],
        "Surface Longitude": [-100.05, -100.05, -100.25],
        "Date of Injection": ["2020-01-01", "2020-02-01", "2020-01-01"],
        "Monthly Injection Volume (BBLs)": [3000.0, 3100.0, 2000.0],
    })
    well_df = well_info_to_map_df(preprocess_well_data(injection_df, "injection_tool_data"))

    assert list(well_df.columns) == ["WellID", "Latitude(WGS84)", "Longitude(WGS84)"]
    assert list(well_df["WellID"]) == ["0042301234", "0042305678"]

    faults_df = pd.DataFrame({
        "FaultID": ["fault-1"],
        "Latitude(WGS84)": [31.0],
        "Longitude(WGS84)": [-100.0],
        "summary_fsp": [0.4],
    })
    output_path = save_fault_results_map_artifact(
        helper,
        0,
        faults_df,
        artifact_key="fsp-summary-map",
        title="Summary FSP Map",
        caption="Leaflet map of summary FSP and pressure results by fault.",
        display_order=62,
        result_fields=["summary_fsp"],
        color="#059669",
        value_column="summary_fsp",
        color_scale=FSP_COLOR_SCALE,
        value_min_default=0.0,
        value_max_default=1.0,
        well_df=well_df,
    )

    manifest = json.load(open(output_path, encoding="utf-8"))
    layer_keys = [layer["key"] for layer in manifest["layers"]]
    assert {"injection-wells", "injection-well-1", "injection-well-2"} <= set(layer_keys)
    assert "injection-well-3" not in layer_keys
    wells_layer = next(layer for layer in manifest["layers"] if layer["key"] == "injection-wells")
    wells_layer_df = pd.read_csv(tmp_path / wells_layer["source"]["path"], dtype={"WellID": str})
    assert list(wells_layer_df["WellID"]) == ["0042301234", "0042305678"]
    assert manifest["initialView"]["bounds"] == [[31.0, -100.25], [31.25, -100.0]]


def test_summary_fsp_map_manifest_uses_fixed_fsp_color_range(tmp_path):
    helper = DummyHelper(tmp_path)
    faults_df = pd.DataFrame({
        "FaultID": ["fault-1", "fault-2"],
        "wkt": ["LINESTRING (-100 31,-99.9 31.1)", "LINESTRING (-100.2 31.2,-100.1 31.3)"],
        "Latitude(WGS84)": [31.0, 31.2],
        "Longitude(WGS84)": [-100.0, -100.2],
        "summary_fsp": [0.2, 0.8],
        "summary_pressure": [100.0, 500.0],
    })

    output_path = save_fault_results_map_artifact(
        helper,
        0,
        faults_df,
        artifact_key="fsp-summary-map",
        title="Summary FSP Map",
        caption="Leaflet map of summary FSP and pressure results by fault.",
        display_order=62,
        result_fields=["summary_fsp", "summary_pressure"],
        color="#059669",
        value_column="summary_fsp",
        legend_title="Summary FSP",
        color_scale=FSP_COLOR_SCALE,
        value_min_default=0.0,
        value_max_default=1.0,
        field_labels={
            "summary_fsp": "FSP 2024",
            "summary_pressure": "Pressure Change 2024",
        },
    )

    manifest = json.load(open(output_path, encoding="utf-8"))
    fault_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-results")
    assert fault_layer["style"]["valueColumn"] == "summary_fsp"
    assert fault_layer["style"]["legendTitle"] == "Summary FSP"
    assert fault_layer["style"]["colorScale"] == FSP_COLOR_SCALE
    assert fault_layer["style"]["minValue"] == 0.0
    assert fault_layer["style"]["maxValue"] == 1.0
    assert fault_layer["fieldLabels"]["summary_fsp"] == "FSP 2024"
    assert fault_layer["fieldLabels"]["summary_pressure"] == "Pressure Change 2024"
    fault_layer_df = pd.read_csv(tmp_path / fault_layer["source"]["path"])
    assert {"summary_fsp", "summary_pressure"}.issubset(fault_layer_df.columns)


def test_large_fault_segment_geomechanics_map_stays_single_leaflet_artifact(tmp_path):
    helper = DummyHelper(tmp_path)
    faults_df = pd.DataFrame({
        "FaultID": [f"DEMO_TX_TRACE_SEG_{i:03d}" for i in range(500)],
        "Latitude(WGS84)": [31.0 + (i // 25) * 0.01 for i in range(500)],
        "Longitude(WGS84)": [-104.0 + (i % 25) * 0.01 for i in range(500)],
        "Strike": [65.0 for _ in range(500)],
        "Dip": [60.0 for _ in range(500)],
        "LengthKm": [1.2 for _ in range(500)],
        "slip_pressure": [float(i) for i in range(500)],
    })

    output_path = save_fault_results_map_artifact(
        helper,
        0,
        faults_df,
        artifact_key="fsp-deterministic-geomechanics-map",
        title="Deterministic Geomechanics Map",
        caption="Leaflet map of deterministic geomechanics fault results.",
        display_order=21,
        result_fields=["slip_pressure"],
        color="#7c3aed",
        value_column="slip_pressure",
        legend_title="Deterministic Pore Pressure to Slip",
    )

    assert output_path is not None
    assert len(helper.origArgsData["GraphArtifacts"]) == 1
    assert helper.origArgsData["GraphArtifacts"][0]["renderer"] == "leaflet-map"
    assert helper.origArgsData["GraphArtifacts"][0]["key"] == "fsp-deterministic-geomechanics-map"
    import json
    manifest = json.load(open(output_path, encoding="utf-8"))
    assert "filterControls" in manifest
    fault_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-results")
    layer_df = pd.read_csv(tmp_path / fault_layer["source"]["path"])
    assert "DEMO_TX_TRACE_SEG_000" in set(layer_df["FaultID"])
    assert "DEMO_TX_TRACE_SEG_499" in set(layer_df["FaultID"])
    assert len(layer_df) == 500


def test_geomechanics_map_warns_for_missing_well_geometry_but_keeps_faults(tmp_path):
    helper = DummyHelper(tmp_path)
    faults_df = pd.DataFrame({
        "FaultID": ["fault-1"],
        "Latitude(WGS84)": [31.2],
        "Longitude(WGS84)": [-100.4],
        "Strike": [45.0],
        "Dip": [60.0],
        "LengthKm": [1.5],
        "slip_pressure": [250.0],
    })
    wells_df = pd.DataFrame({
        "WellID": ["well-without-location"],
    })

    output_path = save_fault_results_map_artifact(
        helper,
        0,
        faults_df,
        artifact_key="fsp-deterministic-geomechanics-map",
        title="Deterministic Geomechanics Map",
        caption="Leaflet map of deterministic geomechanics fault results.",
        display_order=21,
        result_fields=["slip_pressure"],
        color="#7c3aed",
        value_column="slip_pressure",
        legend_title="Deterministic Pore Pressure to Slip",
        well_df=wells_df,
    )

    assert output_path is not None
    import json
    manifest = json.load(open(output_path, encoding="utf-8"))
    assert any(layer["key"] == "fault-results" for layer in manifest["layers"])
    assert not any(layer["key"] == "injection-wells" for layer in manifest["layers"])
    messages = helper.origArgsData["SessionState"]["StepState"][0]["Messages"]
    assert len(messages) == 1
    assert "injection wells layer skipped" in messages[0]["MessageContent"]


def test_hydrology_leaflet_manifest_uses_external_heatmap_csv(tmp_path):
    helper = DummyHelper(tmp_path)
    heatmap_df = pd.DataFrame({
        "Latitude": [31.0, 31.0, 31.1, 31.1],
        "Longitude": [-100.1, -100.0, -100.1, -100.0],
        "Pressure_psi": [0.1, 25.0, 75.0, 100.0],
    })
    faults_df = pd.DataFrame({
        "FaultID": ["fault-row-value"],
        "Latitude(WGS84)": [31.0],
        "Longitude(WGS84)": [-100.0],
        "pressure_psi": [42.0],
        "year": [2026],
    })
    wells_df = pd.DataFrame({
        "WellID": ["well-1", "well-2"],
        "Latitude": [31.01, 31.02],
        "Longitude": [-100.01, -100.02],
        "StartDate": ["2020-01-01", "2021-01-01"],
        "EndDate": ["2025-12-31", "2025-12-31"],
        "MaxRate_bbl_day": [1000.0, 2000.0],
        "MeanRate_bbl_day": [800.0, 1500.0],
    })

    manifest_path = save_hydrology_heatmap_fault_map_artifact(
        helper,
        0,
        heatmap_df,
        faults_df,
        wells_df,
        artifact_key="fsp-deterministic-hydrology-map",
        title="Hydrology Pressure Map",
        caption="Leaflet heatmap of deterministic hydrology pressure with fault pressure results.",
        display_order=41,
    )

    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    heat_layer = manifest["layers"][0]
    assert heat_layer["key"] == "pressure-grid"
    assert heat_layer["type"] == "imageOverlay"
    assert heat_layer["source"]["path"].endswith("pressure-grid.png")
    assert heat_layer["source"]["contentType"] == "image/png"
    assert heat_layer["bounds"] == [[31.0, -100.1], [31.1, -100.0]]
    assert heat_layer["style"]["maxValue"] == 100.0
    assert "Leaflet.heat" not in json.dumps(manifest)
    assert "fault-row-value" not in json.dumps(manifest)
    image_path = tmp_path / heat_layer["source"]["path"]
    assert image_path.exists()
    assert image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    layer_keys = [layer["key"] for layer in manifest["layers"]]
    assert "injection-wells" in layer_keys
    assert "injection-well-1" in layer_keys
    assert "injection-well-2" in layer_keys
    assert "fault-result-1" in layer_keys
    assert {group["key"] for group in manifest["filterControls"]["groups"]} == {"fault-results", "injection-wells"}
    well_layers = {layer["key"]: layer for layer in manifest["layers"] if layer["key"].startswith("injection-well")}
    assert well_layers["injection-wells"]["visible"] is True
    assert well_layers["injection-well-1"]["visible"] is False
    assert well_layers["injection-well-2"]["visible"] is False


def test_hydrology_leaflet_manifest_converts_fault_csv_rows_to_line_wkt(tmp_path):
    helper = DummyHelper(tmp_path)
    heatmap_df = pd.DataFrame({
        "Latitude": [30.0, 30.0, 30.1, 30.1],
        "Longitude": [-97.1, -97.0, -97.1, -97.0],
        "Pressure_psi": [1.0, 2.0, 3.0, 4.0],
    })
    faults_df = pd.DataFrame({
        "FaultID": ["AUS-F01"],
        "Latitude(WGS84)": [30.2508],
        "Longitude(WGS84)": [-97.7652],
        "Strike": [32.0],
        "Dip": [58.0],
        "LengthKm": [3.2],
        "pressure_psi": [42.0],
        "year": [2025],
    })

    manifest_path = save_hydrology_heatmap_fault_map_artifact(
        helper,
        0,
        heatmap_df,
        faults_df,
        artifact_key="fsp-deterministic-hydrology-map",
        title="Hydrology Pressure Map",
        caption="Leaflet heatmap of deterministic hydrology pressure with fault pressure results.",
        display_order=41,
    )

    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    fault_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-results")
    assert fault_layer["type"] == "line"
    assert fault_layer["geometry"]["wktColumn"] == "wkt"

    fault_layer_path = tmp_path / fault_layer["source"]["path"]
    layer_df = pd.read_csv(fault_layer_path)
    assert layer_df.loc[0, "wkt"].startswith("LINESTRING")


def test_direct_hydrology_map_html_contains_well_filters_and_fault_lines(tmp_path):
    helper = DummyHelper(tmp_path)
    per_well_grid_df = pd.DataFrame({
        "WellID": ["well-1", "well-1", "well-2", "well-2"],
        "Latitude": [30.0, 30.1, 30.0, 30.1],
        "Longitude": [-97.0, -97.0, -97.0, -97.0],
        "Pressure_psi": [1.0, 3.0, 2.0, 4.0],
    })
    faults_df = pd.DataFrame({
        "FaultID": ["AUS-F01"],
        "Latitude(WGS84)": [30.05],
        "Longitude(WGS84)": [-97.02],
        "Strike": [35.0],
        "Dip": [60.0],
        "LengthKm": [2.0],
        "pressure_psi": [5.0],
        "year": [2025],
    })
    wells_df = pd.DataFrame({
        "WellID": ["well-1", "well-2"],
        "Latitude": [30.0, 30.1],
        "Longitude": [-97.0, -97.0],
    })

    output_path = save_direct_hydrology_pressure_map_artifact(
        helper,
        0,
        per_well_grid_df,
        faults_df,
        wells_df,
        artifact_key="fsp-deterministic-hydrology-map",
        title="Hydrology Pressure Map",
        caption="Interactive hydrology pressure map with selected-well pressure grid summation.",
        display_order=41,
    )

    assert output_path is not None
    assert helper.origArgsData["GraphArtifacts"][0]["renderer"] == "html"
    html_text = open(output_path, encoding="utf-8").read()
    assert "well-1" in html_text
    assert "well-2" in html_text
    assert "setAllWells(true)" in html_text
    assert "setAllFaults(true)" in html_text
    assert "setAllWellMarkers(true)" in html_text
    assert "fault-controls" in html_text
    assert "well-marker-controls" in html_text
    assert "map.attributionControl.setPrefix(false)" in html_text
    assert "basemaps.cartocdn.com/light_all" in html_text
    assert "key=cb1_2ddj_1_7e32c434ee4023f16efec68b" in html_text
    assert "tile.openstreetmap.org" not in html_text
    assert 'class="section-toggle" aria-expanded="false" aria-controls="fault-section-content"' in html_text
    assert 'class="section-toggle" aria-expanded="false" aria-controls="well-marker-section-content"' in html_text
    assert 'id="fault-section-content" class="section-content" hidden' in html_text
    assert 'id="well-marker-section-content" class="section-content" hidden' in html_text
    assert "sumSelectedGrid" in html_text
    assert "Pressure Front (PSI)" in html_text
    assert "pressure-min" in html_text
    assert "pressure-max" in html_text
    legend_start = html_text.index('<div class="legend">')
    toolbar_start = html_text.index('<div class="toolbar">')
    assert html_text.index('id="pressure-min"', legend_start) > toolbar_start
    assert html_text.index('id="pressure-max"', legend_start) > toolbar_start
    assert "backdrop-filter: blur(10px)" in html_text
    assert "Inter, Segoe UI" in html_text
    assert "selectedColorRange" in html_text
    assert "defaultMaxPressure" in html_text
    assert "autoMaxValue > 1000 ? autoMaxValue : 1000" in html_text
    assert "LINESTRING" in html_text
    assert "L.rectangle" not in html_text
    assert "Pressure evaluation grid" not in html_text


def test_direct_hydrology_map_html_shows_theis_grid_extent_when_enabled(tmp_path):
    helper = DummyHelper(tmp_path)
    per_well_grid_df = pd.DataFrame({
        "WellID": ["well-1", "well-1"],
        "Latitude": [30.0, 30.1],
        "Longitude": [-97.0, -97.0],
        "Pressure_psi": [1.0, 3.0],
    })
    faults_df = pd.DataFrame({
        "FaultID": ["AUS-F01"],
        "Latitude(WGS84)": [30.05],
        "Longitude(WGS84)": [-97.02],
        "Strike": [35.0],
        "Dip": [60.0],
        "LengthKm": [2.0],
        "pressure_psi": [5.0],
        "year": [2025],
    })
    wells_df = pd.DataFrame({
        "WellID": ["well-1"],
        "Latitude": [30.0],
        "Longitude": [-97.0],
    })

    output_path = save_direct_hydrology_pressure_map_artifact(
        helper,
        0,
        per_well_grid_df,
        faults_df,
        wells_df,
        artifact_key="fsp-deterministic-hydrology-map",
        title="Hydrology Pressure Map",
        caption="Interactive hydrology pressure map with selected-well pressure grid summation.",
        display_order=41,
        show_grid_extent=True,
    )

    assert output_path is not None
    html_text = open(output_path, encoding="utf-8").read()
    assert "L.rectangle" in html_text
    assert "color: '#000000'" in html_text
    assert "dashArray: '2, 6'" in html_text
    assert "border-top: 2px dotted #000000" in html_text
    assert "Pressure evaluation grid" in html_text
    assert "legend-extent-swatch" in html_text
    assert "gridExtentLayer.bringToFront()" in html_text


def test_direct_hydrology_grid_payload_sums_per_well_pressure():
    payload = _grid_payload(pd.DataFrame({
        "WellID": ["well-1", "well-1", "well-2", "well-2"],
        "Latitude": [30.0, 30.1, 30.0, 30.1],
        "Longitude": [-97.0, -97.0, -97.0, -97.0],
        "Pressure_psi": [1.0, 3.0, 2.0, 4.0],
    }))

    well_1 = payload["wellGrids"]["well-1"]
    well_2 = payload["wellGrids"]["well-2"]
    summed = [
        [well_1[row][col] + well_2[row][col] for col in range(len(well_1[row]))]
        for row in range(len(well_1))
    ]
    assert summed == [[3.0], [7.0]]
    assert payload["maxPressure"] == 7.0


def test_injection_rate_graph_contains_well_filter_dropdown(tmp_path):
    helper = DummyHelper(tmp_path)
    rate_df = pd.DataFrame({
        "WellID": ["well-1", "well-1", "well-2", "well-2"],
        "date": ["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-02"],
        "rate_bbl_day": [100.0, 150.0, 200.0, 250.0],
    })

    output_path = save_injection_rate_graph_artifact(helper, rate_df)

    assert output_path is not None
    html_text = open(output_path, encoding="utf-8").read()
    assert "All wells" in html_text
    assert "No wells" in html_text
    assert "Well well-1" in html_text
    assert "Well well-2" in html_text
    assert "updatemenus" in html_text
    assert "Inter, Segoe UI" in html_text
    assert "hoverlabel" in html_text


def test_mohr_diagram_labels_circles_by_stress_regime(tmp_path):
    helper = DummyHelper(tmp_path)
    arcs_df = pd.DataFrame({
        "id": ["circle1", "circle1", "circle2", "circle2", "circle3", "circle3", "friction_line", "friction_line"],
        "x": [0.0, 10.0, 2.0, 8.0, 4.0, 6.0, 0.0, 10.0],
        "y": [0.0, 5.0, 0.0, 3.0, 0.0, 1.0, 0.0, 6.0],
    })
    fault_df = pd.DataFrame({
        "id": ["fault-1"],
        "x": [5.0],
        "y": [2.5],
        "slip_pressure": [100.0],
    })
    slip_df = pd.DataFrame({"id": ["fault-1"], "slip_pressure": [100.0]})

    output_path = save_mohr_diagram_graph_artifact(
        helper,
        arcs_df,
        slip_df,
        fault_df,
        step_index=0,
        stress_regime="normal",
    )

    assert output_path is not None
    html_text = open(output_path, encoding="utf-8").read()
    assert "\\u03c3V - \\u03c3h" in html_text
    assert "\\u03c3H - \\u03c3h" in html_text
    assert "\\u03c3V - \\u03c3H" in html_text
    assert "Circle 1" not in html_text
    assert "mohr-controls" in html_text
    assert 'id="mohr-min-psi" type="number" step="any" value="0.0"' in html_text
    assert "border-radius: 6px" in html_text
    assert "mohr-fault-selector" not in html_text


def test_hydrology_mohr_hover_separates_applied_pressure_from_slip_pressure(tmp_path):
    helper = DummyHelper(tmp_path)
    arcs_df = pd.DataFrame({
        "id": ["circle1", "circle1", "friction_line", "friction_line"],
        "fault_id": ["fault-1", "fault-1", None, None],
        "x": [0.0, 10.0, 0.0, 10.0],
        "y": [0.0, 5.0, 0.0, 6.0],
    })
    fault_df = pd.DataFrame({
        "id": ["fault-1"],
        "x": [6485.0],
        "y": [620.0],
        "dp": [1770.0],
        "slip_pressure": [4200.0],
    })
    slip_df = pd.DataFrame({"id": ["fault-1"], "dp": [1770.0], "slip_pressure": [4200.0]})

    output_path = save_mohr_diagram_graph_artifact(
        helper,
        arcs_df,
        slip_df,
        fault_df,
        step_index=3,
        stress_regime="normal",
    )

    assert output_path is not None
    html_text = open(output_path, encoding="utf-8").read()
    assert "Hydrology" in html_text
    assert "applied" in html_text
    assert "Remaining" in html_text
    assert "1,770.00" in html_text
    assert "4,200.00" in html_text
    assert "Delta PP to slip: 1,770.00" not in html_text
    assert "mohr-fault-selector" not in html_text


def test_hydrology_mohr_multi_fault_includes_selector(tmp_path):
    helper = DummyHelper(tmp_path)
    helper.origArgsData["SessionState"]["StepState"] = [{"Messages": []} for _ in range(4)]
    arcs_df = pd.DataFrame({
        "id": ["circle1", "circle1", "circle1", "circle1", "friction_line", "friction_line"],
        "fault_id": ["fault-a", "fault-a", "fault-b", "fault-b", None, None],
        "x": [0.0, 10.0, 1.0, 11.0, 0.0, 10.0],
        "y": [0.0, 5.0, 0.5, 5.5, 0.0, 6.0],
    })
    fault_df = pd.DataFrame({
        "id": ["fault-a", "fault-b"],
        "x": [6485.0, 5120.0],
        "y": [620.0, 410.0],
        "dp": [1770.0, 900.0],
        "slip_pressure": [4200.0, 3100.0],
    })
    slip_df = pd.DataFrame({
        "id": ["fault-a", "fault-b"],
        "dp": [1770.0, 900.0],
        "slip_pressure": [4200.0, 3100.0],
    })

    output_path = save_mohr_diagram_graph_artifact(
        helper,
        arcs_df,
        slip_df,
        fault_df,
        step_index=3,
        stress_regime="strike-slip",
    )

    assert output_path is not None
    html_text = open(output_path, encoding="utf-8").read()
    assert "mohr-fault-selector" in html_text
    assert "Show All" in html_text
    assert "Hide All" in html_text
    assert 'id="mohr-fault-filter"' in html_text
    assert "Filter faults" in html_text
    assert "fault-a" in html_text
    assert "fault-b" in html_text
    assert '"fault_id"' in html_text or "fault_id" in html_text
    assert "legendgroup" in html_text
    assert 'id="mohr-min-psi"' in html_text
    assert "mohr-show-all" in html_text
    assert "mohr-hide-all" in html_text


def test_geomechanics_mohr_with_multiple_faults_has_no_selector(tmp_path):
    helper = DummyHelper(tmp_path)
    helper.origArgsData["SessionState"]["StepState"] = [{"Messages": []} for _ in range(2)]
    arcs_df = pd.DataFrame({
        "id": ["circle1", "circle1", "friction_line", "friction_line"],
        "x": [0.0, 10.0, 0.0, 10.0],
        "y": [0.0, 5.0, 0.0, 6.0],
    })
    fault_df = pd.DataFrame({
        "id": ["fault-1", "fault-2"],
        "x": [5.0, 6.0],
        "y": [2.5, 3.0],
        "slip_pressure": [100.0, 80.0],
    })
    slip_df = pd.DataFrame({"id": ["fault-1", "fault-2"], "slip_pressure": [100.0, 80.0]})

    output_path = save_mohr_diagram_graph_artifact(
        helper,
        arcs_df,
        slip_df,
        fault_df,
        step_index=1,
        stress_regime="normal",
    )

    assert output_path is not None
    html_text = open(output_path, encoding="utf-8").read()
    assert "mohr-fault-selector" not in html_text
    assert "Show All" not in html_text
def test_pressure_raster_masks_low_pressure_values():
    rgba, min_value, max_value = _pressure_grid_to_rgba(
        [[0.0, 0.5], [2.0, 100.0]],
        transparent_fraction=0.01,
    )

    assert min_value == 0.0
    assert max_value == 100.0
    assert rgba is not None
    # Output rows are flipped for Leaflet imageOverlay orientation.
    assert rgba[1, 0, 3] == 0
    assert rgba[1, 1, 3] == 0
    assert rgba[0, 0, 3] > 0
    assert rgba[0, 1, 3] > rgba[0, 0, 3]


def test_hydrology_step_does_not_emit_legacy_arcgis_heatmap_parameter():
    step4_path = os.path.join(os.path.dirname(__file__), "..", "src", "fsp_step4.py")

    with open(step4_path, encoding="utf-8") as step4_file:
        step4_source = step4_file.read()

    assert "hydrology_heatmap_data_arcgis" not in step4_source
    assert step4_source.count("show_grid_extent=True") == 1


def _summary_faults_df():
    return pd.DataFrame({
        "FaultID": ["fault-1", "fault-2"],
        "wkt": ["LINESTRING (-100 31,-99.9 31.1)", "LINESTRING (-100.2 31.2,-100.1 31.3)"],
        "Latitude(WGS84)": [31.0, 31.2],
        "Longitude(WGS84)": [-100.0, -100.2],
        "summary_fsp": [0.2, 0.8],
        "summary_pressure": [100.0, 500.0],
    })


def _summary_year_field_labels(year):
    return {"summary_fsp": f"FSP {year}", "summary_pressure": f"Pressure Change {year}"}


def _save_summary_map(helper, faults_df, **kwargs):
    options = dict(
        artifact_key="fsp-summary-map",
        title="Summary FSP Map",
        caption="Leaflet map of summary FSP and pressure results by fault.",
        display_order=62,
        result_fields=["summary_fsp", "summary_pressure"],
        color="#059669",
        value_column="summary_fsp",
        legend_title="Summary FSP",
        color_scale=FSP_COLOR_SCALE,
        value_min_default=0.0,
        value_max_default=1.0,
    )
    options.update(kwargs)
    return save_fault_results_map_artifact(helper, 0, faults_df, **options)


# Insertion order is deliberately unsorted; fault-2 has no FSP value for 2023.
MULTI_YEAR_VALUES = {
    "summary_fsp": {
        2025: {"fault-1": 0.3, "fault-2": 0.9},
        2023: {"fault-1": 0.1},
        2024: {"fault-1": 0.2, "fault-2": 0.5},
    },
    "summary_pressure": {
        2025: {"fault-1": 150.0, "fault-2": 900.0},
        2023: {"fault-1": 10.0, "fault-2": 50.0},
        2024: {"fault-1": 80.0, "fault-2": 400.0},
    },
}
YEAR_COLUMNS = [f"{field}_{year}" for field in ("summary_fsp", "summary_pressure") for year in (2023, 2024, 2025)]


def test_single_year_values_give_same_manifest_and_csvs_as_without_year_values(tmp_path):
    plain_dir = tmp_path / "plain"
    year_dir = tmp_path / "year"
    plain_dir.mkdir()
    year_dir.mkdir()
    plain_helper = DummyHelper(plain_dir)
    year_helper = DummyHelper(year_dir)

    plain_path = _save_summary_map(plain_helper, _summary_faults_df())
    year_path = _save_summary_map(
        year_helper,
        _summary_faults_df().assign(summary_fsp=None, summary_pressure=0.0),
        year_values={
            "summary_fsp": {2024: {"fault-1": 0.2, "fault-2": 0.8}},
            "summary_pressure": {2024: {"fault-1": 100.0, "fault-2": 500.0}},
        },
        selected_year=2024,
        year_field_labels=_summary_year_field_labels,
    )

    plain_manifest = json.load(open(plain_path, encoding="utf-8"))
    year_manifest = json.load(open(year_path, encoding="utf-8"))
    assert "valueSelector" not in year_manifest
    assert year_manifest == plain_manifest
    plain_csvs = sorted(path.name for path in (plain_dir / "graphs" / "map_data").iterdir())
    year_csvs = sorted(path.name for path in (year_dir / "graphs" / "map_data").iterdir())
    assert year_csvs == plain_csvs
    for name in plain_csvs:
        assert (year_dir / "graphs" / "map_data" / name).read_text() == (plain_dir / "graphs" / "map_data" / name).read_text()
    assert year_helper.origArgsData["SessionState"]["StepState"][0]["Messages"] == []


def test_multi_year_values_add_year_selector_and_per_year_columns(tmp_path):
    helper = DummyHelper(tmp_path)

    output_path = _save_summary_map(
        helper,
        _summary_faults_df(),
        year_values=MULTI_YEAR_VALUES,
        year_field_labels=_summary_year_field_labels,
        field_labels=_summary_year_field_labels(2025),
    )

    assert output_path is not None
    manifest = json.load(open(output_path, encoding="utf-8"))
    selector = manifest["valueSelector"]
    assert selector["version"] == 1
    assert selector["key"] == "year"
    assert selector["title"] == "Year"
    assert selector["defaultValue"] == "2025"
    assert [option["value"] for option in selector["options"]] == ["2023", "2024", "2025"]
    assert [option["label"] for option in selector["options"]] == ["2023", "2024", "2025"]
    assert selector["options"][0]["fields"] == {
        "summary_fsp": "summary_fsp_2023",
        "summary_pressure": "summary_pressure_2023",
    }
    assert selector["options"][0]["fieldLabels"] == {
        "summary_fsp": "FSP 2023",
        "summary_pressure": "Pressure Change 2023",
    }

    layers = {layer["key"]: layer for layer in manifest["layers"]}
    for key in ("fault-results", "fault-midpoints", "fault-result-1", "fault-midpoint-1", "fault-result-2", "fault-midpoint-2"):
        layer = layers[key]
        assert set(YEAR_COLUMNS) <= set(layer["propertyFields"]), key
        assert not set(YEAR_COLUMNS) & set(layer["popupFields"]), key
        assert {"summary_fsp", "summary_pressure"} <= set(layer["popupFields"]), key
        assert layer["style"]["missingColor"] == "#9ca3af", key
        assert layer["style"]["valueColumn"] == "summary_fsp", key
        csv_df = pd.read_csv(tmp_path / layer["source"]["path"])
        assert set(YEAR_COLUMNS) <= set(csv_df.columns), key

    fault_layer = layers["fault-results"]
    # FSP keeps its fixed 0-1 scale with a year selector.
    assert fault_layer["style"]["minValue"] == 0.0
    assert fault_layer["style"]["maxValue"] == 1.0
    assert fault_layer["style"]["legendTitle"] == "Summary FSP"

    # The plain column holds the default (latest) year, so an older portal still shows a valid map.
    fault_df = pd.read_csv(tmp_path / fault_layer["source"]["path"])
    assert list(fault_df["summary_fsp"]) == [0.3, 0.9]
    assert list(fault_df["summary_pressure"]) == [150.0, 900.0]
    assert list(fault_df["summary_pressure_2023"]) == [10.0, 50.0]

    # fault-2 has no 2023 FSP value: an empty CSV cell, not 0.
    with open(tmp_path / fault_layer["source"]["path"], newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert rows[0]["summary_fsp_2023"] == "0.1"
    assert rows[1]["summary_fsp_2023"] == ""
    single_fault_layer = layers["fault-result-2"]
    with open(tmp_path / single_fault_layer["source"]["path"], newline="", encoding="utf-8") as csv_file:
        single_rows = list(csv.DictReader(csv_file))
    assert single_rows[0]["FaultID"] == "fault-2"
    assert single_rows[0]["summary_fsp_2023"] == ""
    assert float(single_rows[0]["summary_fsp_2024"]) == 0.5
    assert helper.origArgsData["SessionState"]["StepState"][0]["Messages"] == []


def test_multi_year_pressure_map_uses_one_range_across_all_years(tmp_path):
    helper = DummyHelper(tmp_path)

    output_path = _save_summary_map(
        helper,
        _summary_faults_df().drop(columns=["summary_fsp"]),
        result_fields=["summary_pressure"],
        value_column="summary_pressure",
        legend_title="Summary Pressure",
        color_scale=SLIP_PRESSURE_COLOR_SCALE,
        value_min_default=None,
        value_max_default=None,
        year_values={"summary_pressure": MULTI_YEAR_VALUES["summary_pressure"]},
        selected_year=2024,
    )

    manifest = json.load(open(output_path, encoding="utf-8"))
    assert manifest["valueSelector"]["defaultValue"] == "2024"
    assert "fieldLabels" not in manifest["valueSelector"]["options"][0]
    fault_layer = next(layer for layer in manifest["layers"] if layer["key"] == "fault-results")
    assert fault_layer["style"]["minValue"] == 10.0
    assert fault_layer["style"]["maxValue"] == 900.0
    assert fault_layer["style"]["missingColor"] == "#9ca3af"
    fault_df = pd.read_csv(tmp_path / fault_layer["source"]["path"])
    assert list(fault_df["summary_pressure"]) == [80.0, 400.0]
    assert "summary_fsp_2024" not in fault_df.columns


def test_multi_year_unknown_selected_year_falls_back_to_latest_with_warning(tmp_path):
    helper = DummyHelper(tmp_path)

    output_path = _save_summary_map(helper, _summary_faults_df(), year_values=MULTI_YEAR_VALUES, selected_year=2030)

    assert output_path is not None
    manifest = json.load(open(output_path, encoding="utf-8"))
    assert manifest["valueSelector"]["defaultValue"] == "2025"
    messages = helper.origArgsData["SessionState"]["StepState"][0]["Messages"]
    assert len(messages) == 1
    assert "2030" in messages[0]["MessageContent"]
    assert messages[0]["MessageLevel"] == 1


@pytest.mark.parametrize("year_values", [
    ["summary_fsp"],
    {"summary_fsp": [0.1, 0.2]},
    {"summary_fsp": {"twenty-twenty": {"fault-1": 0.1}, 2024: {"fault-1": 0.2}}},
    {"summary_fsp": {2023: [0.1], 2024: {"fault-1": 0.2}}},
    {"summary_fsp": {2023: {"fault-1": "high"}, 2024: {"fault-1": 0.2}}},
])
def test_malformed_year_values_warn_and_return_none(tmp_path, year_values):
    helper = DummyHelper(tmp_path)

    output_path = _save_summary_map(helper, _summary_faults_df(), year_values=year_values)

    assert output_path is None
    assert helper.origArgsData["GraphArtifacts"] == []
    messages = helper.origArgsData["SessionState"]["StepState"][0]["Messages"]
    assert len(messages) == 1
    assert messages[0]["MessageContent"].startswith("Summary FSP Map map was not generated")


def test_apply_year_values_without_years_returns_frame_unchanged():
    faults_df = _summary_faults_df()

    for year_values in (None, {}, {"summary_fsp": {}}):
        df, selector, extra_columns = _apply_year_values(faults_df, "FaultID", year_values)
        assert df is faults_df
        assert selector is None
        assert extra_columns == []

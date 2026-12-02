import json
import os
import re
import shutil
import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from graphs.artifacts import YEAR_COLUMN
from graphs.hydrology_map import save_direct_hydrology_pressure_map_artifact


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

    def messages(self):
        return [m["MessageContent"] for m in self.origArgsData["SessionState"]["StepState"][0]["Messages"]]


LATS = [30.0, 30.1, 30.2]
LONS = [-97.1, -97.0]


def _grid(well_id, scale, year=None, lons=LONS):
    rows = []
    for i, lat in enumerate(LATS):
        for j, lon in enumerate(lons):
            row = {"WellID": well_id, "Latitude": lat, "Longitude": lon,
                   "Pressure_psi": scale * (1 + i + j) + 0.123456}
            if year is not None:
                row[YEAR_COLUMN] = year
            rows.append(row)
    return pd.DataFrame(rows)


def _faults(year=None, fault_ids=("F1", "F2"), pressure=5.0):
    df = pd.DataFrame({
        "FaultID": list(fault_ids),
        "Latitude(WGS84)": [30.05, 30.15][: len(fault_ids)],
        "Longitude(WGS84)": [-97.02, -97.05][: len(fault_ids)],
        "Strike": [35.0, 80.0][: len(fault_ids)],
        "Dip": [60.0, 70.0][: len(fault_ids)],
        "LengthKm": [2.0, 3.0][: len(fault_ids)],
        "pressure_psi": [pressure, pressure * 2][: len(fault_ids)],
        "year": [year or 2025] * len(fault_ids),
    })
    if year is not None:
        df[YEAR_COLUMN] = year
    return df


def _wells(year=None, well_ids=("w1", "w2")):
    df = pd.DataFrame({
        "WellID": list(well_ids),
        "Latitude": [30.0, 30.1][: len(well_ids)],
        "Longitude": [-97.0, -97.1][: len(well_ids)],
        "StartDate": ["2019-01-01", "2020-06-01"][: len(well_ids)],
        "MeanRate_bbl_day": [100.0 * (year or 1), 50.0][: len(well_ids)],
    })
    if year is not None:
        df[YEAR_COLUMN] = year
    return df


def _save(tmp_path, grid_df, fault_df, well_df, name="map", **kwargs):
    helper = DummyHelper(tmp_path / name)
    os.makedirs(helper.scratchPath, exist_ok=True)
    path = save_direct_hydrology_pressure_map_artifact(
        helper, 0, grid_df, fault_df, well_df,
        artifact_key="fsp-deterministic-hydrology-map",
        title=kwargs.pop("title", "Hydrology Pressure Map for 2022"),
        caption="Interactive hydrology pressure map with selected-well pressure grid summation.",
        display_order=41,
        show_grid_extent=True,
        **kwargs,
    )
    html_text = open(path, encoding="utf-8").read() if path else None
    return helper, path, html_text


def _multi_year_frames():
    """2020-2022 Total grids; F2 missing in 2021, w2 missing in 2020; the max is in 2020."""
    grid_df = pd.concat([
        _grid("Total", 10.0, 2020), _grid("Total", 2.0, 2021), _grid("Total", 3.0, 2022),
    ], ignore_index=True)
    fault_df = pd.concat([
        _faults(2020, pressure=1.0), _faults(2021, fault_ids=("F1",), pressure=2.0), _faults(2022, pressure=3.0),
    ], ignore_index=True)
    well_df = pd.concat([
        _wells(2020, well_ids=("w1",)), _wells(2021), _wells(2022),
    ], ignore_index=True)
    return grid_df, fault_df, well_df


def _embedded_json(html_text, name):
    match = re.search(rf"const {name} = (.*?);\n", html_text)
    assert match, name
    return json.loads(match.group(1))


def test_single_year_output_matches_frames_without_year(tmp_path):
    frames = [_grid("well-1", 1.0), _faults(), _wells()]
    _, _, plain = _save(tmp_path, *frames, name="plain")
    _, _, one_year = _save(
        tmp_path, *(df.assign(**{YEAR_COLUMN: 2022}) for df in frames), name="one-year",
    )
    _, _, external = _save(
        tmp_path, _grid("External model", 1.0), _faults(), pd.DataFrame(), name="external",
    )

    assert plain == one_year
    for html_text in (plain, external):
        assert "year-select" not in html_text
        assert "yearData" not in html_text
        assert "applyYearState" not in html_text
        assert '<div class="title-chip">Hydrology Pressure Map for 2022</div>' in html_text
        assert "selectedColorRange(maxValue)" in html_text
        assert "Object.keys(gridPayload.wellGrids || {})" in html_text


def test_multi_year_map_has_year_dropdown_and_per_year_payload(tmp_path):
    helper, path, html_text = _save(tmp_path, *_multi_year_frames())

    assert path is not None
    assert helper.messages() == []
    artifact = helper.origArgsData["GraphArtifacts"][0]
    assert artifact["key"] == "fsp-deterministic-hydrology-map"
    assert artifact["renderer"] == "html"

    assert html_text.count("<option ") == 3
    assert '<option value="2022" selected>2022</option>' in html_text
    assert 'id="year-select"' in html_text
    assert 'onchange="setYear(this.value)"' in html_text
    assert '<div class="toolbar">\n    <div class="toolbar-year">' in html_text
    assert ".year-select {" in html_text
    assert 'id="title-chip"' in html_text

    grid = _embedded_json(html_text, "gridPayload")
    assert sorted(grid["wellGridsByYear"]) == ["2020", "2021", "2022"]
    assert grid["wellGrids"] == {}
    assert grid["latitudes"] == LATS and grid["longitudes"] == LONS
    # Rounded to 0.01 psi.
    assert grid["wellGridsByYear"]["2021"]["Total"][0][0] == 2.12
    for year_grids in grid["wellGridsByYear"].values():
        for value in (v for row in year_grids["Total"] for v in row):
            assert round(value, 2) == value
    # Colour range default is the max over all years (2020 here), not the default year's.
    assert grid["maxPressure"] == pytest.approx(10.0 * 4 + 0.123456)
    assert "selectedColorRange(Math.max(maxValue, gridPayload.maxPressure || 0))" in html_text

    year_data = _embedded_json(html_text, "yearData")
    assert year_data["years"] == [2020, 2021, 2022]
    assert year_data["defaultYear"] == "2022"
    assert year_data["titleParts"] == ["Hydrology Pressure Map for ", ""]
    faults = year_data["faultPropsByYear"]
    assert sorted(faults["2020"]) == ["0", "1"]
    assert sorted(faults["2021"]) == ["0"]  # F2 has no pressure in 2021
    assert faults["2021"]["0"]["pressure_psi"] == 2.0
    assert faults["2021"]["0"]["year"] == 2021
    wells = year_data["wellPropsByYear"]
    assert sorted(wells["2020"]) == ["0"]  # w2 not active in 2020
    assert sorted(wells["2022"]) == ["0", "1"]
    assert wells["2021"]["0"]["MeanRate_bbl_day"] == 100.0 * 2021

    fault_list = _embedded_json(html_text, "faults")
    well_list = _embedded_json(html_text, "wells")
    assert [f["properties"]["FaultID"] for f in fault_list] == ["F1", "F2"]
    assert fault_list[0]["properties"]["year"] == 2022  # default year's popup
    assert [w["wellId"] for w in well_list] == ["w1", "w2"]


def test_multi_year_default_follows_selected_year(tmp_path):
    _, _, html_text = _save(tmp_path, *_multi_year_frames(), selected_year=2021, name="sel")
    assert '<option value="2021" selected>2021</option>' in html_text
    assert _embedded_json(html_text, "yearData")["defaultYear"] == "2021"

    _, _, html_text = _save(tmp_path, *_multi_year_frames(), selected_year=1999, name="unknown")
    assert '<option value="2022" selected>2022</option>' in html_text


def test_multi_year_with_shared_grid_and_real_well_grids(tmp_path):
    grid_df = pd.concat([_grid("w1", 1.0), _grid("w2", 2.0)], ignore_index=True)
    fault_df = pd.concat([_faults(2020), _faults(2021)], ignore_index=True)
    helper, path, html_text = _save(tmp_path, grid_df, fault_df, _wells(), title="Map")

    assert path is not None
    assert helper.messages() == []
    grid = _embedded_json(html_text, "gridPayload")
    assert "wellGridsByYear" not in grid
    assert sorted(grid["wellGrids"]) == ["w1", "w2"]
    year_data = _embedded_json(html_text, "yearData")
    assert year_data["wellPropsByYear"] is None
    assert year_data["titleParts"] is None
    assert html_text.count("<option ") == 2


def test_multi_year_well_grid_missing_in_a_year_does_not_raise(tmp_path):
    grid_df = pd.concat([
        _grid("w1", 1.0, 2020),
        _grid("w1", 1.0, 2021), _grid("w2", 2.0, 2021),
    ], ignore_index=True)
    helper, path, html_text = _save(tmp_path, grid_df, _faults(), _wells())

    assert path is not None
    assert helper.messages() == []
    grid = _embedded_json(html_text, "gridPayload")
    assert sorted(grid["wellGridsByYear"]["2020"]) == ["w1"]
    assert sorted(grid["wellGridsByYear"]["2021"]) == ["w1", "w2"]


def test_mismatched_grid_axes_fall_back_to_default_year(tmp_path):
    grid_df, fault_df, well_df = _multi_year_frames()
    grid_df = pd.concat([
        grid_df[grid_df[YEAR_COLUMN] != 2021],
        _grid("Total", 2.0, 2021, lons=[-97.2, -97.0]),
    ], ignore_index=True)

    helper, path, html_text = _save(tmp_path, grid_df, fault_df, well_df, name="mismatch")

    assert path is not None
    messages = helper.messages()
    assert len(messages) == 1
    assert "differ between years" in messages[0]
    assert "2022" in messages[0]
    assert "year-select" not in html_text

    only_default = [df[df[YEAR_COLUMN] == 2022] for df in (grid_df, fault_df, well_df)]
    _, _, expected = _save(tmp_path, *only_default, name="expected")
    assert html_text == expected


def test_multi_year_map_scripts_are_valid_javascript(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available to syntax-check the map scripts")
    _, _, html_text = _save(tmp_path, *_multi_year_frames())
    scripts = re.findall(r"<script>(.*?)</script>", html_text, flags=re.S)
    assert scripts
    for index, script in enumerate(scripts):
        script_path = tmp_path / f"script_{index}.js"
        script_path.write_text(script, encoding="utf-8")
        result = subprocess.run([node, "--check", str(script_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

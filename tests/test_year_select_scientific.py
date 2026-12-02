"""
Year dropdown for the multi-year scientific graph artifacts (graphs/scientific.py):
save_radial_curves_artifact, save_cdf_artifact and save_probabilistic_hydrology_cdf_artifact.
"""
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

from fsp.probabilistic_fsp import displayed_legacy_fsp
from graphs.scientific import (
    save_cdf_artifact,
    save_probabilistic_hydrology_cdf_artifact,
    save_radial_curves_artifact,
)


class _FakeHelper:
    def __init__(self, scratch_path):
        self.scratchPath = str(scratch_path)
        self.origArgsData = {"SessionState": {"StepState": [{"Messages": []}]}, "GraphArtifacts": []}
        self.artifacts = []

    def addMessageWithStepIndex(self, step_index, message, severity):
        self.origArgsData["SessionState"]["StepState"][step_index]["Messages"].append({
            "MessageContent": message,
            "Severity": severity,
        })

    def saveGraphArtifact(self, **kwargs):
        self.artifacts.append(kwargs)

    def messages(self):
        return [m["MessageContent"] for m in self.origArgsData["SessionState"]["StepState"][0]["Messages"]]


YEARS = [2024, 2025, 2026]


def _radial_df(years=YEARS):
    rows = []
    for year in years:
        scale = 1.0 + (year - years[0]) * 0.5
        for well_id, base in (("WELL_A", 50.0), ("WELL_B", 35.0)):
            for distance, factor in ((0.0, 1.0), (5.0, 0.4), (10.0, 0.1)):
                rows.append({
                    "ID": well_id, "WellID": well_id, "Distance_km": distance,
                    "Pressure_psi": base * factor * scale, "Year": year,
                })
    return pd.DataFrame(rows)


def _cdf_df(years=YEARS, with_det=True):
    rows = []
    for year in years:
        shift = (year - years[0]) * 10.0
        for fault_id, base, det in (("A", 100.0, 100.0), ("B", 200.0, 300.0)):
            for pressure, probability in ((base + shift, 1.0), (base + 50.0 + shift, 0.5), (base + 100.0 + shift, 0.0)):
                row = {"ID": fault_id, "slip_pressure": pressure, "probability": probability, "Year": year}
                if with_det:
                    row["det_slip_pressure"] = det + shift
                rows.append(row)
    return pd.DataFrame(rows)


def _geomechanics_cdf_df():
    rows = []
    for fault_id, base in (("A", 20.0), ("B", 60.0)):
        for index in range(11):
            rows.append({"ID": fault_id, "slip_pressure": base + index * 4.0, "probability": index / 10.0})
    return pd.DataFrame(rows)


def _hydrology_cdf_df(years=YEARS):
    rows = []
    for year in years:
        shift = (year - years[0]) * 15.0
        for fault_id, base in (("A", 10.0), ("B", 30.0)):
            for index in range(11):
                rows.append({
                    "ID": fault_id, "slip_pressure": base + shift + index * 3.0,
                    "probability": 1.0 - index / 10.0, "Year": year,
                })
    return pd.DataFrame(rows)


CDF_KWARGS = dict(
    artifact_key="fsp-probabilistic-hydrology-cdf",
    title="Probability of Pressure Exceedance for 2026",
    pressure_label="Pressure Change (psi)",
    probability_label="Exceedance Probability",
    display_order=50,
    show_color_tab=False,
)
PAIRED_KWARGS = dict(
    artifact_key="fsp-probabilistic-hydrology-cdf",
    title="Probability of Pressure Exceedance for 2026",
    display_order=50,
)


def _radial(helper, df, **kwargs):
    return save_radial_curves_artifact(helper, 0, df, **kwargs)


def _cdf(helper, df, **kwargs):
    return save_cdf_artifact(helper, 0, df, **{**CDF_KWARGS, **kwargs})


def _paired(helper, df, **kwargs):
    return save_probabilistic_hydrology_cdf_artifact(helper, 0, df, _geomechanics_cdf_df(), **{**PAIRED_KWARGS, **kwargs})


SAVERS = {
    "radial": (_radial, _radial_df),
    "cdf": (_cdf, _cdf_df),
    "paired": (_paired, _hydrology_cdf_df),
}


def _render(tmp_path, name, df, **kwargs):
    saver, _ = SAVERS[name]
    out_dir = tmp_path / f"{name}-{len(list(tmp_path.iterdir()))}"
    out_dir.mkdir()
    helper = _FakeHelper(out_dir)
    path = saver(helper, df, **kwargs)
    assert path is not None, helper.messages()
    assert helper.messages() == []
    with open(path, encoding="utf-8") as fh:
        return fh.read(), helper


def _js_const(html_text, name):
    match = re.search(rf"(?:const|let) {name} = (.*?);\n", html_text)
    assert match, f"{name} not found"
    return json.loads(match.group(1))


def _options(html_text):
    return re.findall(r'<option value="(\d+)"( selected)?>', html_text)


def _selected_option(html_text):
    return [value for value, selected in _options(html_text) if selected]


@pytest.mark.parametrize("name", list(SAVERS))
class TestYearSelectCommon:
    def test_single_year_html_identical_to_no_year_column(self, tmp_path, name):
        _, make_df = SAVERS[name]
        single = make_df(years=[2025])
        without_year, without_helper = _render(tmp_path, name, single.drop(columns="Year"))
        with_year, with_helper = _render(tmp_path, name, single)
        with_selected, _ = _render(tmp_path, name, single, selected_year=1999)
        assert with_year == without_year
        assert with_selected == without_year
        assert "year-select" not in with_year
        assert "yearPayloads" not in with_year
        assert with_helper.artifacts[0]["title"] == without_helper.artifacts[0]["title"]

    def test_multi_year_has_one_option_per_year_defaulting_to_max(self, tmp_path, name):
        _, make_df = SAVERS[name]
        html_text, helper = _render(tmp_path, name, make_df())
        assert [value for value, _ in _options(html_text)] == [str(year) for year in YEARS]
        assert _selected_option(html_text) == ["2026"]
        assert 'id="year-select"' in html_text
        assert 'onchange="onYearChange(this.value)"' in html_text
        assert ".year-select-label" in html_text
        assert _js_const(html_text, "currentYear") == "2026"
        assert "uirevision: 'year-select'" in html_text
        assert "function onYearChange(value)" in html_text
        assert "const seriesPayload = Object.assign({}, yearPayloads[currentYear]);" in html_text
        payloads = _js_const(html_text, "yearPayloads")
        assert sorted(payloads) == [str(year) for year in YEARS]
        series_ids = _js_const(html_text, "seriesIds")
        for year_key, payload in payloads.items():
            assert list(payload) == series_ids, year_key
        # Artifact key and portal title are unchanged by the year dropdown.
        assert helper.artifacts[0]["key"] in {
            "fsp-deterministic-hydrology-radial-pressure", "fsp-probabilistic-hydrology-cdf",
        }

    def test_selected_year_sets_default(self, tmp_path, name):
        _, make_df = SAVERS[name]
        html_text, _ = _render(tmp_path, name, make_df(), selected_year=2024)
        assert _selected_option(html_text) == ["2024"]
        assert _js_const(html_text, "currentYear") == "2024"

    def test_unknown_selected_year_falls_back_to_max(self, tmp_path, name):
        _, make_df = SAVERS[name]
        html_text, _ = _render(tmp_path, name, make_df(), selected_year=1999)
        assert _selected_option(html_text) == ["2026"]
        assert _js_const(html_text, "currentYear") == "2026"

    def test_series_missing_in_one_year_has_empty_data(self, tmp_path, name):
        _, make_df = SAVERS[name]
        df = make_df()
        df = df[~((df["ID"] == "WELL_B") | (df["ID"] == "B")) | (df["Year"] != 2025)]
        html_text, _ = _render(tmp_path, name, df)
        payloads = _js_const(html_text, "yearPayloads")
        missing_id = "WELL_B" if name == "radial" else "B"
        for year_key, payload in payloads.items():
            assert missing_id in payload, year_key
        entry = payloads["2025"][missing_id]
        if name == "paired":
            assert entry["hydrology"] is None
            assert entry["fsp"] is None
            assert payloads["2026"][missing_id]["hydrology"]["x"]
        else:
            assert entry["x"] == [] and entry["y"] == []
            assert payloads["2026"][missing_id]["x"]


def test_year_titles_replace_year_in_heading(tmp_path):
    html_text, helper = _render(tmp_path, "cdf", _cdf_df(), selected_year=2025)
    titles = _js_const(html_text, "yearTitles")
    assert titles == {str(year): f"Probability of Pressure Exceedance for {year}" for year in YEARS}
    assert '<div class="toolbar-title">Probability of Pressure Exceedance for 2025</div>' in html_text
    # The portal artifact title is what the step passed.
    assert helper.artifacts[0]["title"] == CDF_KWARGS["title"]


def test_radial_title_without_year_stays_constant(tmp_path):
    html_text, helper = _render(tmp_path, "radial", _radial_df())
    titles = _js_const(html_text, "yearTitles")
    assert set(titles.values()) == {"Hydrology Radial Pressure"}
    assert helper.artifacts[0]["title"] == "Hydrology Radial Pressure"


def test_radial_colors_stable_across_years_and_y_axis_spans_all_years(tmp_path):
    df = _radial_df()
    # WELL_A absent in 2024: colours must still follow the all-year well order.
    df = df[~((df["ID"] == "WELL_A") & (df["Year"] == 2024))]
    html_text, _ = _render(tmp_path, "radial", df)
    payloads = _js_const(html_text, "yearPayloads")
    for well_id, color in (("WELL_A", "#2563eb"), ("WELL_B", "#e11d48")):
        assert {payloads[str(year)][well_id]["color"] for year in YEARS} == {color}
    assert "...yearRangeOption(function(series) { return [series.y]; }, 0.05, true)," in html_text
    assert "range: xRange" in html_text


def test_radial_offers_requested_years_without_curves(tmp_path):
    # 2024: no well had injected yet, so it has no rows; the step still asks for it.
    df = _radial_df()
    df = df[df["Year"] != 2024]
    html_text, _ = _render(tmp_path, "radial", df, years=YEARS)
    assert [value for value, _ in _options(html_text)] == [str(year) for year in YEARS]
    payloads = _js_const(html_text, "yearPayloads")
    assert all(entry["x"] == [] for entry in payloads["2024"].values())
    assert payloads["2025"]["WELL_A"]["x"]
    assert _js_const(html_text, "yearNoDataMessage") == (
        "None of the selected wells had started injecting by Jan 1, {year}."
    )
    assert "annotations: activeSeriesIds.some(seriesHasPoints) ? [] : [{" in html_text


def test_radial_years_without_any_second_year_stays_single_year(tmp_path):
    single = _radial_df(years=[2025])
    plain, _ = _render(tmp_path, "radial", single)
    with_years, _ = _render(tmp_path, "radial", single, years=[2025])
    assert with_years == plain
    assert "yearNoDataMessage" not in plain


def test_cdf_color_range_spans_all_years(tmp_path):
    df = _cdf_df(with_det=True)
    html_text, _ = _render(tmp_path, "cdf", df, show_color_tab=True)
    det = pd.to_numeric(df["det_slip_pressure"])
    assert f"const autoColorMin = {float(det.min())}" in html_text
    assert f"const autoColorMax = {float(det.max())}" in html_text
    payloads = _js_const(html_text, "yearPayloads")
    assert payloads["2024"]["A"]["detSlipPressure"] == 100.0
    assert payloads["2026"]["A"]["detSlipPressure"] == 120.0
    # Lowest pressure across all years is red, highest is green.
    assert payloads["2024"]["A"]["color"] == "#800000"
    assert payloads["2026"]["B"]["color"] == "#007f00"


def test_paired_fsp_computed_per_year_and_geomechanics_shared(tmp_path):
    hyd = _hydrology_cdf_df()
    geo = _geomechanics_cdf_df()
    html_text, _ = _render(tmp_path, "paired", hyd)
    payloads = _js_const(html_text, "yearPayloads")
    shared = _js_const(html_text, "yearSharedFields")
    assert sorted(shared) == ["A", "B"]
    assert shared["A"]["geomechanics"]["x"] == geo[geo["ID"] == "A"]["slip_pressure"].round(6).tolist()
    for year_key, payload in payloads.items():
        assert "geomechanics" not in payload["A"]
    fsp_by_year = {}
    for year in YEARS:
        for fault_id in ("A", "B"):
            hyd_p = hyd[(hyd["ID"] == fault_id) & (hyd["Year"] == year)]["slip_pressure"].to_numpy(dtype=float)
            geo_p = geo[geo["ID"] == fault_id]["slip_pressure"].to_numpy(dtype=float)
            expected = displayed_legacy_fsp(geo_p, np.sort(hyd_p))
            assert payloads[str(year)][fault_id]["fsp"] == pytest.approx(expected)
            fsp_by_year[(year, fault_id)] = expected
    # The fixture's hydrology moves each year, so FSP really does differ between years.
    assert len({fsp_by_year[(year, "A")] for year in YEARS}) > 1
    assert "if (value === null || value === undefined) return 'n/a';" in html_text


def _inline_scripts(html_text):
    return [
        body for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>", html_text, flags=re.S)
        if "src=" not in attrs and body.strip()
    ]


@pytest.mark.parametrize("name", list(SAVERS))
def test_multi_year_inline_scripts_pass_node_syntax_check(tmp_path, name):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available; inline script syntax was not checked")
    _, make_df = SAVERS[name]
    df = make_df()
    df = df[~((df["ID"].isin(["WELL_B", "B"])) & (df["Year"] == 2025))]
    html_text, _ = _render(tmp_path, name, df)
    scripts = _inline_scripts(html_text)
    assert scripts
    for index, body in enumerate(scripts):
        script_path = tmp_path / f"{name}-inline-{index}.js"
        script_path.write_text(body, encoding="utf-8")
        result = subprocess.run([node, "--check", str(script_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


# --- Multi-year payload compaction (CDF curves capped at 200 drawn points, rounded) ---------

MC_SAMPLES = 750


def _mc_hydrology_cdf_df(years=YEARS, faults=("A", "B"), samples=MC_SAMPLES, seed=7):
    """Step-5-shaped exceedance CDFs (sorted samples, 1 - k/n) with full-precision values."""
    rng = np.random.default_rng(seed)
    frames = []
    for year_index, year in enumerate(years):
        for fault_index, fault_id in enumerate(faults):
            pressures = np.sort(rng.lognormal(np.log(40.0 + 25.0 * year_index + 10.0 * fault_index), 0.6, samples))
            frames.append(pd.DataFrame({
                "ID": fault_id,
                "slip_pressure": pressures,
                "probability": 1.0 - np.arange(1, samples + 1) / samples,
                "Year": year,
            }))
    return pd.concat(frames, ignore_index=True)


def _mc_geomechanics_cdf_df(faults=("A", "B"), samples=MC_SAMPLES, seed=11):
    rng = np.random.default_rng(seed)
    frames = []
    for fault_index, fault_id in enumerate(faults):
        pressures = np.sort(rng.normal(90.0 + 20.0 * fault_index, 30.0, samples))
        frames.append(pd.DataFrame({
            "ID": fault_id, "slip_pressure": pressures, "probability": np.arange(1, samples + 1) / samples,
        }))
    return pd.concat(frames, ignore_index=True)


def _render_paired(tmp_path, hyd, geo, **kwargs):
    out_dir = tmp_path / f"paired-mc-{len(list(tmp_path.iterdir()))}"
    out_dir.mkdir()
    helper = _FakeHelper(out_dir)
    path = save_probabilistic_hydrology_cdf_artifact(helper, 0, hyd, geo, **{**PAIRED_KWARGS, **kwargs})
    assert path is not None, helper.messages()
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _assert_compact_curve(x_values, y_values, full_x, full_y, *, y_decimals=4):
    assert 2 <= len(x_values) <= 200
    assert len(x_values) == len(y_values)
    assert x_values[0] == round(float(full_x[0]), 2) and x_values[-1] == round(float(full_x[-1]), 2)
    assert y_values[0] == round(float(full_y[0]), y_decimals) and y_values[-1] == round(float(full_y[-1]), y_decimals)
    assert all(value == round(value, 2) for value in x_values)
    assert all(value == round(value, y_decimals) for value in y_values)
    assert x_values == sorted(x_values)


def test_multi_year_cdf_payload_is_capped_with_endpoints(tmp_path):
    hyd = _mc_hydrology_cdf_df()
    html_text, _ = _render(tmp_path, "cdf", hyd)
    payloads = _js_const(html_text, "yearPayloads")
    for year in YEARS:
        for fault_id in ("A", "B"):
            full = hyd[(hyd["Year"] == year) & (hyd["ID"] == fault_id)].sort_values("slip_pressure")
            entry = payloads[str(year)][fault_id]
            assert len(entry["x"]) == 200
            _assert_compact_curve(entry["x"], entry["y"], full["slip_pressure"].to_numpy(), full["probability"].to_numpy())


def test_multi_year_paired_payload_is_capped_and_fsp_uses_full_samples(tmp_path):
    hyd = _mc_hydrology_cdf_df()
    geo = _mc_geomechanics_cdf_df()
    html_text = _render_paired(tmp_path, hyd, geo)
    payloads = _js_const(html_text, "yearPayloads")
    shared = _js_const(html_text, "yearSharedFields")
    for fault_id in ("A", "B"):
        full_geo = geo[geo["ID"] == fault_id].sort_values("slip_pressure")
        curve = shared[fault_id]["geomechanics"]
        _assert_compact_curve(curve["x"], curve["y"], full_geo["slip_pressure"].to_numpy(), full_geo["probability"].to_numpy())
    for year in YEARS:
        single_year_payload = _js_const(_render_paired(tmp_path, hyd[hyd["Year"] == year], geo), "seriesPayload")
        for fault_id in ("A", "B"):
            full_hyd = hyd[(hyd["Year"] == year) & (hyd["ID"] == fault_id)].sort_values("slip_pressure")
            full_geo = geo[geo["ID"] == fault_id]
            entry = payloads[str(year)][fault_id]
            _assert_compact_curve(
                entry["hydrology"]["x"], entry["hydrology"]["y"],
                full_hyd["slip_pressure"].to_numpy(), full_hyd["probability"].to_numpy(),
            )
            expected_fsp = displayed_legacy_fsp(
                full_geo["slip_pressure"].to_numpy(dtype=float), full_hyd["slip_pressure"].to_numpy(dtype=float),
            )
            # FSP and stats come from all 750 samples, exactly as in the uncapped single-year page.
            assert entry["fsp"] == expected_fsp
            assert entry["fsp"] == single_year_payload[fault_id]["fsp"]
            assert entry["stats"] == single_year_payload[fault_id]["stats"]


@pytest.mark.parametrize("name", ["cdf", "paired"])
def test_single_year_mc_output_is_not_compacted(tmp_path, name):
    hyd = _mc_hydrology_cdf_df(years=[2025])
    if name == "cdf":
        with_year, _ = _render(tmp_path, "cdf", hyd)
        without_year, _ = _render(tmp_path, "cdf", hyd.drop(columns="Year"))
        payload = _js_const(with_year, "seriesPayload")
        x_values = payload["A"]["x"]
    else:
        geo = _mc_geomechanics_cdf_df()
        with_year = _render_paired(tmp_path, hyd, geo)
        without_year = _render_paired(tmp_path, hyd.drop(columns="Year"), geo)
        x_values = _js_const(with_year, "seriesPayload")["A"]["hydrology"]["x"]
    assert with_year == without_year
    full = hyd[hyd["ID"] == "A"].sort_values("slip_pressure")["slip_pressure"]
    assert x_values == full.round(6).tolist()
    assert len(x_values) == MC_SAMPLES


def test_multi_year_radial_payload_is_rounded_single_year_is_not(tmp_path):
    distances = np.linspace(0.0, 20.0, 200)
    frames = [
        pd.DataFrame({
            "ID": "WELL_A", "WellID": "WELL_A", "Distance_km": distances,
            "Pressure_psi": (100.0 + 7.123456 * index) * np.exp(-distances / 4.1), "Year": year,
        })
        for index, year in enumerate(YEARS)
    ]
    radial_df = pd.concat(frames, ignore_index=True)
    html_text, _ = _render(tmp_path, "radial", radial_df)
    entry = _js_const(html_text, "yearPayloads")["2024"]["WELL_A"]
    assert len(entry["x"]) == 200
    assert entry["x"][0] == 0.0 and entry["x"][-1] == 20.0
    assert all(value == round(value, 2) for value in entry["x"] + entry["y"])

    single_html, _ = _render(tmp_path, "radial", frames[0].drop(columns="Year"))
    single_entry = _js_const(single_html, "seriesPayload")["WELL_A"]
    assert single_entry["x"] == [round(float(value), 6) for value in distances]

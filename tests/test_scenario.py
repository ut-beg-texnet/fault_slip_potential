"""Tests for the injection scenario (src/fsp/hydrology/scenario.py): year window,
evaluation dates, rate histories and pressure at faults, plus the steps that use it."""
import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from fsp.hydrology.params import calcST
from fsp.hydrology.scenario import InjectionScenario, evaluation_date, evaluation_days
from fsp.hydrology.theis import _NUMBA_AVAILABLE

STRHO = calcST(100.0, 0.1, 200.0, 1000.0, 8e-4, 9.81, 3.6e-10, 1.08e-9)
FAULT_LATS = np.array([32.41, 32.45])
FAULT_LONS = np.array([-97.15, -97.10])


def _annual(rows):
    """rows: (well_id, start_year, end_year_exclusive, bbl_per_day)."""
    return InjectionScenario(pd.DataFrame({
        "WellID": [r[0] for r in rows],
        "Latitude(WGS84)": [32.40 + 0.01 * i for i in range(len(rows))],
        "Longitude(WGS84)": [-97.14] * len(rows),
        "StartYear": [r[1] for r in rows],
        "EndYear": [r[2] for r in rows],
        "InjectionRate(bbl/day)": [r[3] for r in rows],
    }), "annual_fsp")


# ---- time conventions --------------------------------------------------------------

def test_evaluation_date_is_jan_1_of_the_year_like_matlab_pfront():
    assert evaluation_date(2024) == date(2024, 1, 1)


def test_evaluation_days_count_the_first_injection_day_as_day_1():
    well = _annual([("A", 2020, 2025, 1000.0)]).wells_at(2021)[0]
    # Jan 1 2021 is day 367; 366 whole days (2020 is a leap year) have elapsed.
    assert evaluation_days(well, 2021) == 367.0


def test_pressure_counts_the_last_day_of_the_previous_year():
    """Evaluating at Jan 1 includes Dec 31 of Y-1: the same as a Dec 31 evaluation one day later."""
    from fsp.hydrology.pressure_field import pfieldcalc_all_rates_for_distances

    scenario = _annual([("A", 2010, 2020, 1000.0)])
    well = scenario.wells_at(2015)[0]
    distances = scenario.distances_m(FAULT_LATS, FAULT_LONS, 2015)[0]
    at_jan_1 = scenario.fault_pressures(FAULT_LATS, FAULT_LONS, [2015], STRHO)[2015]
    one_day_earlier = pfieldcalc_all_rates_for_distances(
        distances, STRHO, well.days, well.rates, evaluation_days(well, 2015) - 1.0,
    )

    assert np.all(at_jan_1 > one_day_earlier)


@pytest.mark.parametrize(("requested", "selected", "message"), [
    ((2012, 2016), (2012, 2016), None),
    ((2016, 2016), (2016, 2016), None),
    ((None, None), (2010, 2018), None),
    ((2014, None), (2014, 2018), None),
    ((None, 2012), (2010, 2012), None),
    ((2001, 2014), (2010, 2014),
     "Based on your injection data, years of interest 2001–2014 are outside the supported range 2010–2018; using 2010–2014."),
    ((2016, 2060), (2016, 2018),
     "Based on your injection data, years of interest 2016–2060 are outside the supported range 2010–2018; using 2016–2018."),
    ((2060, 2060), (2018, 2018),
     "Based on your injection data, years of interest 2060 are outside the supported range 2010–2018; using 2018."),
    ((None, 2060), (2010, 2018),
     "Based on your injection data, years of interest 2010–2060 are outside the supported range 2010–2018; using 2010–2018."),
])
def test_window_clamps_the_range_to_injection_years_plus_diffusion(requested, selected, message):
    # get_date_bounds ends annual data at Dec 31 of EndYear (2015) even though EndYear is
    # exclusive for the rate history, so the window runs to 2015 + 3.
    window = _annual([("A", 2010, 2015, 1000.0)]).window(*requested)

    assert (window.min_year, window.max_year) == selected
    assert window.selected_years == list(range(selected[0], selected[1] + 1))
    assert window.year == selected[1]  # dropdowns open on the max year
    assert (window.start_year, window.end_year) == (2010, 2018)
    assert window.message == message
    assert window.years == list(range(2010, 2019))


def test_window_rejects_a_min_year_after_the_max_year():
    with pytest.raises(ValueError, match=r"minimum year of interest \(2016\) is after the maximum year of interest \(2012\)"):
        _annual([("A", 2010, 2015, 1000.0)]).window(2016, 2012)


def test_wells_at_excludes_wells_that_start_after_the_evaluation_date():
    scenario = _annual([("early", 2010, 2020, 1000.0), ("late", 2015, 2020, 1000.0)])

    assert [w.well_id for w in scenario.wells_at(2015)] == ["early"]  # "late" starts at the 2015-01-01 instant
    assert [w.well_id for w in scenario.wells_at(2016)] == ["early", "late"]


def test_wells_at_truncates_rate_histories_the_day_before_the_evaluation_instant():
    well = _annual([("A", 2010, 2020, 1000.0)]).wells_at(2013)[0]

    assert well.end_date == date(2012, 12, 31)


# ---- pressure at faults ------------------------------------------------------------

def test_a_well_that_has_not_started_adds_no_pressure():
    with_late = _annual([("early", 2010, 2020, 1000.0), ("late", 2016, 2020, 5000.0)])
    alone = _annual([("early", 2010, 2020, 1000.0)])

    p_with = with_late.fault_pressures(FAULT_LATS, FAULT_LONS, [2015, 2016, 2018], STRHO)
    p_alone = alone.fault_pressures(FAULT_LATS, FAULT_LONS, [2015, 2016, 2018], STRHO)

    assert p_with[2015].tolist() == p_alone[2015].tolist()
    assert p_with[2016].tolist() == p_alone[2016].tolist()  # starts at the 2016-01-01 instant: no time to diffuse
    assert np.all(p_with[2018] > p_alone[2018])


def test_one_long_history_gives_the_same_pressure_as_a_history_truncated_at_each_year():
    scenario = _annual([("A", 2010, 2013, 1000.0), ("B", 2011, 2020, 2500.0)])
    years = scenario.window().years

    all_years = scenario.fault_pressures(FAULT_LATS, FAULT_LONS, years, STRHO)

    for year in years:
        assert all_years[year].tolist() == scenario.fault_pressures(FAULT_LATS, FAULT_LONS, [year], STRHO)[year].tolist()


def test_pressure_near_the_well_falls_after_shut_in():
    scenario = _annual([("A", 2010, 2013, 3000.0)])  # injects 2010-2012

    near = [p[0] for p in scenario.fault_pressures(FAULT_LATS, FAULT_LONS, [2013, 2014, 2015], STRHO).values()]

    # 2013 is evaluated at 2013-01-01, the shut-in instant; afterwards the near fault drains.
    assert near[0] > near[1] > near[2]


def test_scipy_samples_equal_the_deterministic_pressure_for_each_sample():
    scenario = _annual([("A", 2010, 2013, 1000.0), ("B", 2011, 2020, 2500.0)])
    other = calcST(150.0, 0.12, 150.0, 1000.0, 8e-4, 9.81, 3.6e-10, 1.08e-9)

    samples = scenario.fault_pressure_samples(
        FAULT_LATS, FAULT_LONS, [2014, 2016], [STRHO, other], backend="scipy", n_jobs=1,
    )

    for year in (2014, 2016):
        assert samples[year].shape == (2, 2)
        assert samples[year][0].tolist() == scenario.fault_pressures(FAULT_LATS, FAULT_LONS, [year], STRHO)[year].tolist()
        assert samples[year][1].tolist() == scenario.fault_pressures(FAULT_LATS, FAULT_LONS, [year], other)[year].tolist()


@pytest.mark.skipif(not _NUMBA_AVAILABLE, reason="numba not installed")
def test_numba_and_scipy_backends_agree():
    scenario = _annual([("A", 2010, 2013, 1000.0), ("B", 2011, 2020, 2500.0)])
    samples = [calcST(h, 0.1, 200.0, 1000.0, 8e-4, 9.81, 3.6e-10, 1.08e-9) for h in (80.0, 100.0, 120.0)]

    numba = scenario.fault_pressure_samples(FAULT_LATS, FAULT_LONS, [2014, 2018], samples, backend="numba")
    scipy = scenario.fault_pressure_samples(FAULT_LATS, FAULT_LONS, [2014, 2018], samples, backend="scipy", n_jobs=1)

    for year in (2014, 2018):
        np.testing.assert_allclose(numba[year], scipy[year], rtol=1e-5)


def test_distances_override_replaces_the_haversine_geometry():
    scenario = _annual([("A", 2010, 2020, 1000.0)])
    distances = scenario.distances_m(FAULT_LATS, FAULT_LONS, 2015)

    overridden = scenario.fault_pressure_samples(
        None, None, [2015], [STRHO], backend="scipy", distances_m=distances * 2.0,
    )

    assert np.all(overridden[2015][0] < scenario.fault_pressures(FAULT_LATS, FAULT_LONS, [2015], STRHO)[2015])


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="Unknown pressure backend"):
        _annual([("A", 2010, 2020, 1000.0)]).fault_pressure_samples(
            FAULT_LATS, FAULT_LONS, [2015], [STRHO], backend="fortran",
        )


# ---- steps 4–6 agree on the years of interest ---------------------------------------

def _hydrology_session(tmp_path, min_year, max_year):
    """args.json for a hydrology run with one annual well (2010–2014) and one fault."""
    faults = tmp_path / "1.csv"
    faults.write_text(
        "FaultID,Latitude(WGS84),Longitude(WGS84),Strike,Dip\n001,32.41,-97.15,46.6,73.2\n", encoding="utf-8"
    )
    wells = tmp_path / "2.csv"
    wells.write_text(
        "WellID,Latitude(WGS84),Longitude(WGS84),StartYear,EndYear,InjectionRate(bbl/day)\n"
        "007,32.40,-97.14,2010,2015,5000\n",
        encoding="utf-8",
    )

    def param(name, value, data_type=1):
        return {"ProcessStepParameterName": name, "Value": value, "DataType": data_type}

    def year_range(suffix=""):
        return [param(f"min_year_of_interest{suffix}", min_year), param(f"max_year_of_interest{suffix}", max_year)]

    hydro = [
        param("aquifer_thickness_ft", 100), param("porosity", 0.1), param("permeability_md", 200),
        param("fluid_density", 1000), param("dynamic_viscosity", 0.0008),
        param("fluid_compressibility", 3.6e-10), param("rock_compressibility", 1.08e-9),
        *year_range(),
        param("faults", "1", 4), param("injection_wells_annual_hydrology", "2", 4),
    ]
    prob_hydro = [
        param("hydro_mc_iterations", 5), *year_range(),
        param("faults_model_inputs_output", "1", 4),
    ]
    summary = [
        *year_range("_summary"), param("faults", "1", 4),
        param("injection_wells_annual_summary", "2", 4),
    ]
    steps = [{"InputParameterStates": [], "OutputParameterStates": [], "Messages": [], "IsSkipped": i in (1, 2)}
             for i in range(6)]
    steps[3]["InputParameterStates"] = hydro
    steps[4]["InputParameterStates"] = prob_hydro
    steps[4]["OutputParameterStates"] = [param("model_run", None, 3)]
    steps[5]["InputParameterStates"] = summary
    (tmp_path / "args.json").write_text(json.dumps({
        "DatasetPaths": {"1": str(faults), "2": str(wells)},
        "SessionState": {"StepState": steps},
    }), encoding="utf-8")
    return str(tmp_path)


def _run_step(tmp_path, monkeypatch, step_module, step_index, min_year, max_year):
    import importlib

    module = importlib.import_module(step_module)
    monkeypatch.setattr(sys, "argv", [f"{step_module}.py", _hydrology_session(tmp_path, min_year, max_year)])
    try:
        module.main()
    except SystemExit:
        pass  # run_step exits 1 on failure; the result is in results.json
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    return results, results["SessionState"]["StepState"][step_index]


HYDROLOGY_STEPS = [("fsp_step4", 3), ("fsp_step5", 4), ("fsp_step6", 5)]


@pytest.mark.parametrize("step_module, step_index", HYDROLOGY_STEPS)
def test_hydrology_steps_clamp_the_years_of_interest_the_same_way(tmp_path, monkeypatch, step_module, step_index):
    results, step = _run_step(tmp_path, monkeypatch, step_module, step_index, 2016, 2060)

    assert step["Success"] is True
    assert "Based on your injection data, years of interest 2016–2060 are outside the supported range 2010–2018; using 2016–2018." in [
        m["MessageContent"] for m in step["Messages"]
    ]
    titles = [a["title"] for a in results.get("GraphArtifacts") or []]
    assert titles and not any("2060" in title for title in titles)


@pytest.mark.parametrize("step_module, step_index", HYDROLOGY_STEPS)
def test_hydrology_steps_offer_every_year_of_interest(tmp_path, monkeypatch, step_module, step_index):
    results, step = _run_step(tmp_path, monkeypatch, step_module, step_index, 2012, 2014)

    assert step["Success"] is True
    artifacts = results.get("GraphArtifacts") or []
    assert artifacts
    year_options = ['value="2012"', 'value="2013"', 'value="2014"']
    for artifact in artifacts:
        if artifact.get("renderer") == "html" and "histogram" not in artifact["key"] and "through-time" not in artifact["key"]:
            page = (tmp_path / artifact["path"]).read_text(encoding="utf-8")
            assert all(option in page for option in year_options), artifact["key"]
        if artifact.get("renderer") == "leaflet-map":
            manifest = json.loads((tmp_path / artifact["path"]).read_text(encoding="utf-8"))
            selector = manifest["valueSelector"]
            assert [o["value"] for o in selector["options"]] == ["2012", "2013", "2014"]
            assert selector["defaultValue"] == "2014"


@pytest.mark.parametrize("step_module, step_index", HYDROLOGY_STEPS)
def test_hydrology_steps_fail_when_min_year_is_after_max_year(tmp_path, monkeypatch, step_module, step_index):
    _, step = _run_step(tmp_path, monkeypatch, step_module, step_index, 2016, 2012)

    assert step["Success"] is False
    assert any(
        "minimum year of interest (2016) is after the maximum year of interest (2012)" in m["MessageContent"]
        for m in step["Messages"]
    )

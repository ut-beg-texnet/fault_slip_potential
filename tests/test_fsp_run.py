"""Tests for the step run contract (src/fsp_run.py): alias chains, typed reads, skipped
steps and the success/failure ending of a step. Each test writes a real args.json."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from TexNetWebToolGPWrappers import TexNetWebToolLaunchHelper
from fsp_run import (
    DET_GEOMECHANICS,
    DET_HYDROLOGY,
    FAULT_COLUMNS,
    LOAD_INPUTS,
    PROB_GEOMECHANICS,
    PROB_HYDROLOGY,
    SUMMARY,
    FspRun,
    run_step,
)

DATASET, FLOAT, BOOLEAN, STRING = 4, 1, 2, 3


class Session:
    """Builds an args.json for a 6-step FSP run inside tmp_path."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.steps = [
            {"InputParameterStates": [], "OutputParameterStates": [], "Messages": [], "IsSkipped": False}
            for _ in range(6)
        ]
        self.datasets = {}

    def param(self, step, name, value, data_type=STRING, output=False):
        key = "OutputParameterStates" if output else "InputParameterStates"
        self.steps[step][key].append({"ProcessStepParameterName": name, "Value": value, "DataType": data_type})
        return self

    def dataset(self, step, name, csv_text, output=False):
        dataset_id = str(100 + len(self.datasets))
        path = self.tmp_path / f"{dataset_id}.csv"
        path.write_text(csv_text, encoding="utf-8")
        self.datasets[dataset_id] = str(path)
        return self.param(step, name, dataset_id, DATASET, output)

    def skip(self, *steps):
        for step in steps:
            self.steps[step]["IsSkipped"] = True
        return self

    def write(self):
        (self.tmp_path / "args.json").write_text(json.dumps({
            "DatasetPaths": self.datasets,
            "SessionState": {"StepState": self.steps},
        }), encoding="utf-8")
        return str(self.tmp_path)

    def run(self, step):
        return FspRun(TexNetWebToolLaunchHelper(self.write()), step)


FAULTS_CSV = "FaultID,Latitude(WGS84),Longitude(WGS84),Strike,Dip\n001,32.4,-97.1,46.6,73.2\n"
ANNUAL_CSV = "WellID,Latitude(WGS84),Longitude(WGS84),StartYear,EndYear,InjectionRate(bbl/day)\n007,32.5,-97.2,2010,2020,1000\n"
MONTHLY_CSV = "WellID,Latitude(WGS84),Longitude(WGS84),Year,Month,InjectionRate(bbl/month)\nW1,32.5,-97.2,2010,1,3100\n"
CDF_CSV = "ID,slip_pressure,probability\n001,100.0,0.5\n001,200.0,1.0\n"


# ---- faults ----------------------------------------------------------------------

def test_faults_keep_zero_padded_ids_as_strings(tmp_path):
    run = Session(tmp_path).dataset(SUMMARY, "faults", FAULTS_CSV).run(SUMMARY)

    assert run.faults()["FaultID"].tolist() == ["001"]


@pytest.mark.parametrize("step", [DET_HYDROLOGY, PROB_HYDROLOGY, SUMMARY])
def test_faults_fall_back_to_the_step_1_output(tmp_path, step):
    session = Session(tmp_path).dataset(LOAD_INPUTS, "faults_model_inputs_output", FAULTS_CSV, output=True)

    assert session.run(step).faults()["FaultID"].tolist() == ["001"]


def test_faults_prefer_the_steps_own_alias(tmp_path):
    session = (
        Session(tmp_path)
        .dataset(LOAD_INPUTS, "faults_model_inputs_output", "FaultID,Latitude(WGS84),Longitude(WGS84)\nstep1,0,0\n", output=True)
        .dataset(PROB_HYDROLOGY, "faults_model_inputs_output", FAULTS_CSV)
    )

    assert session.run(PROB_HYDROLOGY).faults()["FaultID"].tolist() == ["001"]


def test_missing_faults_give_an_empty_table_with_fixed_columns(tmp_path):
    faults = Session(tmp_path).run(SUMMARY).faults()

    assert faults.empty
    assert list(faults.columns) == FAULT_COLUMNS


def test_require_faults_names_the_analysis(tmp_path):
    with pytest.raises(ValueError, match="required to run probabilistic geomechanics"):
        Session(tmp_path).run(PROB_GEOMECHANICS).require_faults("probabilistic geomechanics")


def test_skipped_steps_are_not_read_for_fallbacks(tmp_path):
    session = Session(tmp_path).dataset(PROB_GEOMECHANICS, "faults", FAULTS_CSV).skip(PROB_GEOMECHANICS)

    assert session.run(DET_HYDROLOGY).faults().empty


# ---- injection -------------------------------------------------------------------

def test_injection_reads_the_steps_own_alias_and_data_type(tmp_path):
    df, data_type = Session(tmp_path).dataset(DET_HYDROLOGY, "injection_wells_annual_hydrology", ANNUAL_CSV).run(DET_HYDROLOGY).injection()

    assert data_type == "annual_fsp"
    assert df["WellID"].tolist() == ["007"]


def test_summary_injection_falls_back_to_earlier_steps(tmp_path):
    session = Session(tmp_path).dataset(DET_HYDROLOGY, "injection_wells_monthly_hydrology", MONTHLY_CSV)

    _df, data_type = session.run(SUMMARY).injection()

    assert data_type == "monthly_fsp"


def test_injection_prefers_later_step_aliases(tmp_path):
    session = (
        Session(tmp_path)
        .dataset(LOAD_INPUTS, "injection_wells_monthly", MONTHLY_CSV)
        .dataset(PROB_HYDROLOGY, "injection_wells_annual_prob_hydro", ANNUAL_CSV)
    )

    assert session.run(PROB_HYDROLOGY).injection()[1] == "annual_fsp"


def test_missing_injection_raises_a_user_facing_error(tmp_path):
    with pytest.raises(ValueError, match="No injection wells dataset provided."):
        Session(tmp_path).run(SUMMARY).injection()


# ---- geomechanics CDF ------------------------------------------------------------

def test_geomechanics_cdf_is_read_from_the_steps_alias(tmp_path):
    cdf = Session(tmp_path).dataset(SUMMARY, "prob_geomechanics_cdf_graph_data_summary", CDF_CSV).run(SUMMARY).geomechanics_cdf()

    assert cdf["ID"].tolist() == ["001", "001"]


def test_geomechanics_cdf_is_none_when_step_3_was_skipped(tmp_path):
    session = (
        Session(tmp_path)
        .dataset(PROB_HYDROLOGY, "prob_geomechanics_cdf_graph_data_prob_hydro", CDF_CSV)
        .skip(PROB_GEOMECHANICS)
    )

    assert session.run(PROB_HYDROLOGY).geomechanics_cdf() is None


def test_geomechanics_cdf_without_probability_column_is_none(tmp_path):
    session = Session(tmp_path).dataset(SUMMARY, "prob_geomechanics_cdf_graph_data_summary", "ID,slip_pressure\n001,1\n")

    assert session.run(SUMMARY).geomechanics_cdf() is None


def test_deterministic_geomechanics_is_empty_when_step_2_was_skipped(tmp_path):
    session = (
        Session(tmp_path)
        .dataset(DET_GEOMECHANICS, "det_geomechanics_results", FAULTS_CSV, output=True)
    )
    assert session.run(PROB_GEOMECHANICS).deterministic_geomechanics()["FaultID"].tolist() == ["001"]

    session.skip(DET_GEOMECHANICS)
    assert session.run(PROB_GEOMECHANICS).deterministic_geomechanics().empty


# ---- parameters ------------------------------------------------------------------

@pytest.mark.parametrize("step, suffix", [
    (DET_HYDROLOGY, ""),
    (PROB_HYDROLOGY, ""),
    (SUMMARY, "_summary"),
])
def test_requested_year_range_reads_own_step(tmp_path, step, suffix):
    session = (
        Session(tmp_path)
        .param(step, f"min_year_of_interest{suffix}", "2025", FLOAT)
        .param(step, f"max_year_of_interest{suffix}", "2030", FLOAT)
    )
    assert session.run(step).requested_year_range() == (2025, 2030)


def test_blank_or_missing_years_are_none_never_an_earlier_steps_years(tmp_path):
    session = (
        Session(tmp_path)
        .param(DET_HYDROLOGY, "min_year_of_interest", "2020", FLOAT)
        .param(DET_HYDROLOGY, "max_year_of_interest", "2024", FLOAT)
        .param(PROB_HYDROLOGY, "min_year_of_interest", "", FLOAT)
        .param(PROB_HYDROLOGY, "max_year_of_interest", "2028", FLOAT)
    )
    assert session.run(PROB_HYDROLOGY).requested_year_range() == (None, 2028)
    assert session.run(SUMMARY).requested_year_range() == (None, None)


def test_a_fractional_year_is_rejected(tmp_path):
    session = Session(tmp_path).param(DET_HYDROLOGY, "min_year_of_interest", "2020.5", FLOAT)
    with pytest.raises(ValueError, match="not a whole year"):
        session.run(DET_HYDROLOGY).requested_year_range()


def test_model_run_is_deterministic_when_step_5_was_skipped(tmp_path):
    session = Session(tmp_path).param(SUMMARY, "model_run_summary", "1", STRING)
    assert session.run(SUMMARY).model_run() == 1

    session.skip(PROB_HYDROLOGY)
    assert session.run(SUMMARY).model_run() == 0


def test_model_run_falls_back_to_step_5_output_then_probabilistic(tmp_path):
    session = Session(tmp_path)
    assert session.run(SUMMARY).model_run() == 1

    session.param(PROB_HYDROLOGY, "model_run", "0", STRING, output=True)
    assert session.run(SUMMARY).model_run() == 0


def test_hydrology_params_combine_step_4_aquifer_and_step_5_uncertainty(tmp_path):
    session = Session(tmp_path)
    for name, value in [
        ("aquifer_thickness_ft", "100"), ("porosity", "0.1"), ("permeability_md", "200"),
        ("fluid_density", "1000"), ("dynamic_viscosity", "0.0008"),
        ("fluid_compressibility", "3.6e-10"), ("rock_compressibility", "1.08e-9"),
    ]:
        session.param(DET_HYDROLOGY, name, value, FLOAT)
    session.param(PROB_HYDROLOGY, "porosity_uncertainty", "0.02", FLOAT)
    session.param(PROB_HYDROLOGY, "hydro_mc_iterations", "20", FLOAT)

    params = session.run(SUMMARY).hydrology_params()

    assert params.aquifer_thickness == 100.0
    assert params.plus_minus["porosity"] == 0.02
    assert params.plus_minus["permeability"] == 0.0
    assert params.n_iterations == 20


def _gradient_stress_session(tmp_path):
    session = Session(tmp_path)
    for name, value in [
        ("reference_depth", "11000"), ("vertical_stress", "1.1"), ("min_horizontal_stress", "0.693"),
        ("max_horizontal_stress", "1.22"), ("pore_pressure", "0.43"), ("max_stress_azimuth", "70"),
        ("friction_coefficient", "0.58"),
    ]:
        session.param(DET_GEOMECHANICS, name, value, FLOAT)
    return session


def test_stress_setup_reads_step_2_inputs(tmp_path):
    setup = _gradient_stress_session(tmp_path).run(DET_HYDROLOGY).stress_setup()

    assert setup is not None
    inputs, model_type = setup
    assert model_type == "gradients"
    assert inputs["vertical_stress"] == 1.1


def test_stress_setup_is_none_when_step_2_was_skipped(tmp_path):
    session = _gradient_stress_session(tmp_path).skip(DET_GEOMECHANICS)

    assert session.run(DET_HYDROLOGY).stress_setup() is None


def test_stress_setup_is_none_when_inputs_are_incomplete(tmp_path):
    session = _gradient_stress_session(tmp_path).param(
        DET_GEOMECHANICS, "stress_model_type", "aphi_no_min", STRING, output=True
    )

    assert session.run(DET_HYDROLOGY).stress_setup() is None  # A-Phi model without an A-Phi value


def test_missing_aquifer_parameter_is_reported_by_name(tmp_path):
    with pytest.raises(ValueError, match="aquifer_thickness_ft"):
        Session(tmp_path).run(DET_HYDROLOGY).aquifer()


def test_extrapolate_flag_uses_first_set_step_and_never_defaults_true(tmp_path):
    session = Session(tmp_path)
    assert session.run(PROB_HYDROLOGY).extrapolate_injection_rates("monthly_fsp") is False

    # The portal sends JSON booleans for BOOLEAN parameters.
    session.param(DET_HYDROLOGY, "extrapolate_injection_rates", False, BOOLEAN)
    session.param(LOAD_INPUTS, "extrapolate_injection_rates", True, BOOLEAN)
    assert session.run(PROB_HYDROLOGY).extrapolate_injection_rates("monthly_fsp") is False

    session.param(PROB_HYDROLOGY, "extrapolate_injection_rates", True, BOOLEAN)
    assert session.run(PROB_HYDROLOGY).extrapolate_injection_rates("monthly_fsp") is True


@pytest.mark.parametrize("data_type", ["annual_fsp", "injection_tool_data"])
def test_extrapolate_flag_only_applies_to_monthly_fsp(tmp_path, data_type):
    session = Session(tmp_path).param(DET_HYDROLOGY, "extrapolate_injection_rates", True, BOOLEAN)

    assert session.run(DET_HYDROLOGY).extrapolate_injection_rates(data_type) is False


# ---- run_step --------------------------------------------------------------------

def _results(tmp_path):
    return json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))


def test_run_step_marks_success_and_writes_results(tmp_path):
    scratch = Session(tmp_path).write()

    run_step(SUMMARY, lambda run: run.warn("note"), scratch)

    step = _results(tmp_path)["SessionState"]["StepState"][SUMMARY]
    assert step["Success"] is True
    assert step["Messages"] == [{"MessageContent": "note", "MessageLevel": 1}]


def test_run_step_reports_an_error_once_and_exits_1(tmp_path):
    scratch = Session(tmp_path).write()

    def fail(_run):
        raise ValueError("bad input")

    with pytest.raises(SystemExit) as exit_info:
        run_step(SUMMARY, fail, scratch)

    assert exit_info.value.code == 1
    step = _results(tmp_path)["SessionState"]["StepState"][SUMMARY]
    assert step["Success"] is False
    assert step["Messages"] == [{"MessageContent": "bad input", "MessageLevel": 2}]


def test_step_1_reports_too_many_faults_once(tmp_path, monkeypatch):
    import fsp_step1

    rows = "".join(f"F{i},32.4,-97.1,46.6,73.2\n" for i in range(1001))
    scratch = Session(tmp_path).dataset(
        LOAD_INPUTS, "faults", "FaultID,Latitude(WGS84),Longitude(WGS84),Strike,Dip\n" + rows
    ).write()
    monkeypatch.setattr(sys, "argv", ["fsp_step1.py", scratch])

    with pytest.raises(SystemExit):
        fsp_step1.main()

    messages = _results(tmp_path)["SessionState"]["StepState"][LOAD_INPUTS]["Messages"]
    assert [m["MessageContent"] for m in messages] == [
        "Number of faults provided is greater than 1000. Please provide a smaller number of faults."
    ]

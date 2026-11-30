"""
FSP Step 1 — Model Inputs
Reads faults (CSV or shapefile) and injection wells (3 formats),
validates data, and prepares outputs for downstream steps.

Portal invocation: python fsp_step1.py <scratch_path>
Step index (0-based): 0
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from fsp.io.faults import load_faults_csv, load_faults_shapefile, generate_randomized_faults
from fsp.io.coords import latlon_to_wkt
from fsp.io.external_hydrology import is_truthy, load_external_hydrology, to_portal_columns
from fsp.io.wells import injection_rate_data_to_d3_bbl_day
from fsp_run import LOAD_INPUTS, INFO, FspRun, run_step
from graphs.injection_rate import save_injection_rate_graph_artifact
from progress import report_progress

STEP = LOAD_INPUTS

FAULT_OUTPUT_COLUMNS = [
    "FaultID",
    "Latitude(WGS84)",
    "Longitude(WGS84)",
    "Strike",
    "Dip",
    "LengthKm",
    "slip_pressure",
    "coulomb_failure_function",
    "summary_end_year",
    "summary_fsp",
    "summary_pressure",
    "prob_hydro_fsp",
]


def _get_fault_path(run: FspRun):
    """Return (path, fault_type) for the uploaded faults, or (None, None)."""
    for param, ftype in [("faults", "fsp_native"), ("FaultDataShapefile", "shapefile")]:
        path = run.dataset_path(param)
        if path is not None:
            return path, ftype
    return None, None


def _load_inputs(run: FspRun) -> None:
    # ---- Faults ----
    report_progress("Loading faults")
    randomize = run.param("randomize_faults") or False
    faults_provided = True

    if randomize:
        num_random = run.param("num_random_faults") or 10
        strike_range = run.param("random_strike_range") or {}
        dip_range = run.param("random_dip_range") or {}
        strike_min = float(strike_range.get("min") or 240.0)
        strike_max = float(strike_range.get("max") or 330.0)
        dip_min = float(dip_range.get("min") or 45.0)
        dip_max = float(dip_range.get("max") or 90.0)
        faults_df = generate_randomized_faults(int(num_random), strike_min, strike_max,
                                                dip_min, dip_max)
    else:
        fault_path, fault_type = _get_fault_path(run)
        if fault_path is None:
            faults_provided = False
            faults_df = pd.DataFrame(columns=FAULT_OUTPUT_COLUMNS)
            run.warn(
                "No fault dataset was provided. Fault-level geomechanics and fault-level pressure outputs will be skipped; injection-well pressure outputs are still available."
            )
        elif fault_type == "fsp_native":
            faults_df = load_faults_csv(fault_path)
        else:
            faults_df = load_faults_shapefile(fault_path)

    # Validate fault count
    if faults_provided and faults_df["FaultID"].nunique() > 1000:
        raise ValueError("Number of faults provided is greater than 1000. Please provide a smaller number of faults.")

    # Add WKT column
    if faults_provided and "LengthKm" in faults_df.columns:
        faults_df = latlon_to_wkt(faults_df)

    # Add placeholder columns for downstream steps
    for col in ["slip_pressure", "coulomb_failure_function", "summary_end_year",
                 "summary_fsp", "summary_pressure", "prob_hydro_fsp"]:
        if col not in faults_df.columns:
            faults_df[col] = None

    run.save_dataset("faults_model_inputs_output", faults_df)

    # ---- Injection wells ----
    if is_truthy(run.param("use_external_hydrologic_model")):
        report_progress("Loading external hydrologic model...")
        external_path = run.dataset_path("external_hydrology_model")
        if not external_path:
            raise ValueError("Use External Hydrologic Model is selected, but no external hydrologic model CSV was provided.")
        external_model = load_external_hydrology(external_path)
        run.save_dataset("external_hydrology_model_output", to_portal_columns(external_model))
        run.message(
            "Using the external deterministic hydrologic model. Injection wells and internal hydrology parameters will be ignored.",
            INFO,
        )
        return

    report_progress("Loading injection wells")
    inj_df, inj_type = run.injection()

    # Validate well count
    id_col = "API Number" if inj_type == "injection_tool_data" else "WellID"
    if inj_df[id_col].nunique() > 200:
        raise ValueError("Number of wells provided is greater than 200. Please provide a smaller number of wells.")

    # D3 injection rate data
    inj_rate_d3 = injection_rate_data_to_d3_bbl_day(inj_df, inj_type)
    # Portal CSV not needed; graph artifact covers this output.
    # run.save_dataset("injection_rate_d3_data", inj_rate_d3)
    save_injection_rate_graph_artifact(run.helper, inj_rate_d3)

    # Save raw injection wells
    if inj_type == "annual_fsp":
        run.save_dataset("injection_wells_annual_output", inj_df)
    elif inj_type == "monthly_fsp":
        run.save_dataset("injection_wells_monthly_output", inj_df)
    elif inj_type == "injection_tool_data":
        # Filtered map layer
        filtered = inj_df.drop_duplicates(subset=["API Number"])[["API Number", "Surface Latitude", "Surface Longitude"]].copy()
        filtered.rename(columns={"API Number": "UWI",
                                  "Surface Latitude": "Latitude(WGS84)",
                                  "Surface Longitude": "Longitude(WGS84)"}, inplace=True)
        run.save_dataset("injection_tool_data_filtered_map_layer", filtered)
        # Portal CSV not needed; not read by downstream steps.
        # run.save_dataset("injection_tool_data_output", inj_df)


def main():
    run_step(STEP, _load_inputs)


if __name__ == "__main__":
    main()

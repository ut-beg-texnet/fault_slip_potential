"""
FSP Step 6 — Summary / FSP
Aggregates geomechanics CDF + hydrology time series → final fault slip probability.

Portal invocation: python fsp_step6.py <scratch_path>
Step index (0-based): 5
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from datetime import date
from fsp.hydrology.scenario import InjectionScenario
from fsp.monte_carlo.hydrology_mc import run_hydrology_mc_time_series
from fsp.probabilistic_fsp import displayed_legacy_fsp
from fsp.io.external_hydrology import (
    available_years,
    external_year_message,
    pressure_rows_for_faults,
    resolve_external_year,
)
from fsp_run import SUMMARY, FspRun, is_geomechanics_cdf, run_step
from graphs.artifacts import FSP_COLOR_SCALE, SLIP_PRESSURE_COLOR_SCALE
from graphs.leaflet_map import save_fault_results_map_artifact, well_info_to_map_df
from graphs.scientific import save_summary_artifacts
from progress import report_progress

STEP = SUMMARY


def _calculate_fsp(geo_cdf_df: pd.DataFrame,
                   hydro_df: pd.DataFrame) -> pd.DataFrame:
    """Compute FSP per fault per year.

    geo_cdf_df: columns ID, slip_pressure, probability (cumulative CDF of Δp to slip)
    hydro_df: columns ID, Pressure, Year (MC sample or deterministic pressures)

    Returns DataFrame with columns: ID, Year, FSP, epoch_time
    """
    rows = []
    if not is_geomechanics_cdf(geo_cdf_df):
        return pd.DataFrame(columns=["ID", "Year", "FSP", "epoch_time"])

    geo_groups = {
        str(fid): group.sort_values("slip_pressure")
        for fid, group in geo_cdf_df.assign(ID=geo_cdf_df["ID"].astype(str)).groupby("ID", sort=False)
    }
    years = sorted(hydro_df["Year"].unique())

    for yr in years:
        yr_data = hydro_df[hydro_df["Year"] == yr]
        epoch = float((date(yr, 1, 1) - date(1970, 1, 1)).days * 86400.0 * 1000.0)

        for fid, fault_pressures_df in yr_data.groupby(yr_data["ID"].astype(str), sort=False):
            fault_geo = geo_groups.get(str(fid))
            if fault_geo is None or fault_geo.empty:
                continue

            fault_pressures = fault_pressures_df["Pressure"].values
            if len(fault_pressures) == 0:
                continue
            geo_p = fault_geo["slip_pressure"].values.astype(float)
            fsp = displayed_legacy_fsp(geo_p, fault_pressures)
            rows.append({"ID": str(fid), "Year": int(yr), "FSP": fsp, "epoch_time": epoch})

    return pd.DataFrame(rows, columns=["ID", "Year", "FSP", "epoch_time"])


def _fault_summary_for_year(
    fault_df: pd.DataFrame,
    fsp_df: pd.DataFrame,
    pressure_df: pd.DataFrame,
    year_of_interest: int,
    *,
    include_fsp: bool,
) -> pd.DataFrame:
    fault_summary = fault_df.copy()
    fault_summary["summary_fsp"] = None
    fault_summary["summary_pressure"] = 0.0

    pressure_yr = pressure_df[pressure_df["Year"] == year_of_interest]
    pressure_lookup = (
        pressure_yr.assign(ID=pressure_yr["ID"].astype(str))
        .set_index("ID")["Pressure"]
        .to_dict()
    )

    fault_ids = fault_summary["FaultID"].astype(str)
    if include_fsp:
        fsp_yr = fsp_df[fsp_df["Year"] == year_of_interest]
        fsp_lookup = fsp_yr.assign(ID=fsp_yr["ID"].astype(str)).set_index("ID")["FSP"].to_dict()
        fault_summary["summary_fsp"] = fault_ids.map(fsp_lookup).fillna(0.0).astype(float)
    fault_summary["summary_pressure"] = fault_ids.map(pressure_lookup).fillna(0.0).astype(float)
    return fault_summary


def _summary_map_configuration(has_geomechanics_cdf: bool) -> dict:
    if has_geomechanics_cdf:
        return {
            "result_fields": ["summary_fsp", "summary_pressure"],
            "title": "Summary FSP Map",
            "caption": "Leaflet map of summary FSP and pressure results by fault.",
            "value_column": "summary_fsp",
            "legend_title": "Summary FSP",
            "color_scale": FSP_COLOR_SCALE,
            "value_min_default": 0.0,
            "value_max_default": 1.0,
        }
    return {
        "result_fields": ["summary_pressure"],
        "title": "Summary Pressure Map",
        "caption": (
            "Leaflet map of summary pressure results by fault. "
            "FSP was not computed because geomechanics was skipped."
        ),
        "value_column": "summary_pressure",
        "legend_title": "Summary Pressure",
        "color_scale": SLIP_PRESSURE_COLOR_SCALE,
        "value_min_default": None,
        "value_max_default": None,
    }


def _summary_map_field_labels(year_of_interest: int) -> dict:
    """Return tooltip labels for the selected summary analysis year."""
    return {
        "summary_fsp": f"FSP {year_of_interest}",
        "summary_pressure": f"Pressure Change {year_of_interest}",
    }

def _deterministic_pressure_rows(scenario, fault_df, years, STRho) -> pd.DataFrame:
    """Deterministic pressure per fault per year (used when model_run=0), rounded to 0.01 psi."""
    fault_ids = fault_df["FaultID"].astype(str).values
    pressures = scenario.fault_pressures(
        fault_df["Latitude(WGS84)"].values.astype(float),
        fault_df["Longitude(WGS84)"].values.astype(float),
        years,
        STRho,
    )
    return pd.DataFrame([
        {"ID": fid, "Pressure": round(float(pressures[yr][fi]), 2), "Year": yr}
        for yr in years
        for fi, fid in enumerate(fault_ids)
    ])


def _run_external_summary(run: FspRun, model: pd.DataFrame, requested_year: int) -> None:
    """Build the summary from every supplied imported-pressure snapshot."""
    helper = run.helper
    fault_df = run.faults()
    if fault_df.empty:
        run.warn("No fault dataset was provided, so external summary outputs were skipped.")
        return

    year_of_interest = resolve_external_year(model, requested_year)
    year_message = external_year_message(requested_year, year_of_interest)
    if year_message:
        run.warn(year_message)
    report_progress("Interpolating imported pressure over supplied years")
    pressure_df = pressure_rows_for_faults(model, fault_df, available_years(model))
    pressure_df["epoch_time"] = pressure_df["Year"].apply(
        lambda yr: float((date(int(yr), 1, 1) - date(1970, 1, 1)).days * 86400.0 * 1000.0)
    )

    geo_cdf_df = run.geomechanics_cdf()
    has_geomechanics_cdf = geo_cdf_df is not None
    if has_geomechanics_cdf:
        report_progress("Calculating imported-pressure fault slip potential")
        fsp_df = _calculate_fsp(geo_cdf_df, pressure_df)
    else:
        run.warn("Geomechanics steps were skipped, so imported-pressure FSP values were not generated.")
        fsp_df = pd.DataFrame(columns=["ID", "Year", "FSP", "epoch_time"])

    fault_summary = _fault_summary_for_year(
        fault_df, fsp_df, pressure_df, year_of_interest, include_fsp=has_geomechanics_cdf
    )
    save_summary_artifacts(
        helper, STEP, fsp_df, pressure_df, year_of_interest=year_of_interest,
        include_fsp=has_geomechanics_cdf,
    )
    map_config = _summary_map_configuration(has_geomechanics_cdf)
    save_fault_results_map_artifact(
        helper, STEP, fault_summary, artifact_key="fsp-summary-map",
        title=map_config["title"], caption=map_config["caption"], display_order=62,
        result_fields=map_config["result_fields"], color="#059669",
        value_column=map_config["value_column"], legend_title=map_config["legend_title"],
        color_scale=map_config["color_scale"], value_min_default=map_config["value_min_default"],
        value_max_default=map_config["value_max_default"],
        field_labels=_summary_map_field_labels(year_of_interest),
    )
    run.message("External hydrologic model selected; summary uses only the supplied pressure years.")


def _summary(run: FspRun) -> None:
    helper = run.helper
    requested_year = run.requested_year()
    external_model = run.external_hydrology()
    if external_model is not None:
        _run_external_summary(run, external_model, requested_year)
        return

    model_run = run.model_run()

    # ---- Load injection wells ----
    inj_df, inj_type = run.injection()
    scenario = InjectionScenario(inj_df, inj_type, run.extrapolate_injection_rates(inj_type))
    window = scenario.window(requested_year)
    year_of_interest = window.year
    summary_map_field_labels = _summary_map_field_labels(year_of_interest)
    if window.message:
        run.warn(window.message)
    years_to_analyze = window.years

    # ---- Load fault data ----
    fault_df = run.faults()
    has_faults = not fault_df.empty

    # ---- Load optional probabilistic geomechanics CDF ----
    geo_cdf_df = run.geomechanics_cdf()
    has_geomechanics_cdf = geo_cdf_df is not None

    if not has_faults:
        run.warn("No fault dataset was provided, so summary fault pressure and FSP outputs were skipped.")
        return

    # ---- Hydrology parameters ----
    STRho = run.aquifer().st_rho()

    # ---- Run pressure time series ----
    report_progress("Calculating pressure over time")
    if model_run == 0:
        pressure_df = _deterministic_pressure_rows(scenario, fault_df, years_to_analyze, STRho)
    else:
        pressure_samples_df = run_hydrology_mc_time_series(
            run.hydrology_params(),
            scenario,
            fault_df,
            years_to_analyze,
            result_mode="raw",
        )
        pressure_df = (
            pressure_samples_df
            .groupby(["ID", "Year"], sort=False)["Pressure"]
            .mean()
            .reset_index()
        )
        pressure_df["Pressure"] = pressure_df["Pressure"].round(2)

    pressure_df["epoch_time"] = pressure_df["Year"].apply(
        lambda yr: float((date(int(yr), 1, 1) - date(1970, 1, 1)).days * 86400.0 * 1000.0)
    )

    # ---- Calculate optional FSP per fault per year ----
    if has_geomechanics_cdf:
        report_progress("Calculating fault slip potential")
        fsp_source_df = pressure_df if model_run == 0 else pressure_samples_df
        fsp_df = _calculate_fsp(geo_cdf_df, fsp_source_df)
    else:
        run.warn(
            "Geomechanics steps were skipped for this run, so FSP/slip-probability outputs were not generated. Pressure results are still available."
        )
        fsp_df = pd.DataFrame(columns=["ID", "Year", "FSP", "epoch_time"])

    # ---- Populate fault summary at year of interest ----
    fault_summary = _fault_summary_for_year(
        fault_df,
        fsp_df,
        pressure_df,
        year_of_interest,
        include_fsp=has_geomechanics_cdf,
    )

    # ---- Save outputs ----
    # Portal CSV not needed; graph artifact covers this output.
    # run.save_dataset("faults_with_summary_fsp", fault_summary)
    # run.save_dataset("pressure_through_time_results", pressure_df)
    # run.save_dataset("fsp_through_time_results", fsp_df)
    report_progress("Generating summary maps")
    save_summary_artifacts(
        helper,
        STEP,
        fsp_df,
        pressure_df,
        year_of_interest=year_of_interest,
        include_fsp=has_geomechanics_cdf,
    )
    map_config = _summary_map_configuration(has_geomechanics_cdf)
    save_fault_results_map_artifact(
        helper,
        STEP,
        fault_summary,
        artifact_key="fsp-summary-map",
        title=map_config["title"],
        caption=map_config["caption"],
        display_order=62,
        result_fields=map_config["result_fields"],
        color="#059669",
        value_column=map_config["value_column"],
        legend_title=map_config["legend_title"],
        color_scale=map_config["color_scale"],
        value_min_default=map_config["value_min_default"],
        value_max_default=map_config["value_max_default"],
        field_labels=summary_map_field_labels,
        well_df=well_info_to_map_df(scenario.well_info),
    )

    # Portal CSV not needed; graph artifact covers this output.
    # if run.has_param("year_of_interest_line"):
    #     epoch = float((date(year_of_interest, 1, 1) - date(1970, 1, 1)).days * 86400.0 * 1000.0)
    #     year_line = pd.DataFrame([{"Year": year_of_interest, "epoch_time": epoch}])
    #     run.save_dataset("year_of_interest_line", year_line)


def main():
    run_step(STEP, _summary)


if __name__ == "__main__":
    main()

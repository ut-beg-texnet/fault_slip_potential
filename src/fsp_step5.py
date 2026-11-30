"""
FSP Step 5 — Probabilistic Hydrology (Monte Carlo)
Samples aquifer parameter uncertainties to produce probabilistic pore pressure per fault.

Portal invocation: python fsp_step5.py <scratch_path>
Step index (0-based): 4
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
from datetime import date
from fsp.io.wells import (
    preprocess_well_data,
    get_date_bounds,
    normalize_wells_to_well_data,
)
from fsp.monte_carlo.hydrology_mc import run_hydrology_mc_time_series
from fsp.probabilistic_fsp import (
    displayed_legacy_fsp,
    normalize_year_of_interest,
    selected_year_message,
)
from fsp.io.external_hydrology import (
    external_year_message,
    interpolate_fault_pressures,
)
from fsp_run import PROB_HYDROLOGY, FspRun, run_step
from graphs.artifacts import FSP_COLOR_SCALE, SLIP_PRESSURE_COLOR_SCALE
from graphs.leaflet_map import save_fault_results_map_artifact, well_info_to_map_df
from graphs.scientific import (
    save_cdf_artifact,
    save_hydrology_input_distribution_histograms_artifact,
    save_probabilistic_hydrology_cdf_artifact,
)
from progress import report_progress

STEP = PROB_HYDROLOGY


def _prob_hydrology_cdf(fault_pressures: pd.Series) -> pd.DataFrame:
    """Build exceedance CDF from Monte Carlo pressure samples."""
    sorted_p = np.sort(fault_pressures.values)
    n = len(sorted_p)
    exceedance = 1.0 - np.arange(1, n + 1) / n
    return pd.DataFrame({"slip_pressure": sorted_p, "probability": exceedance})


def _geomechanics_pressure_samples_by_fault(geo_cdf_df: pd.DataFrame) -> dict:
    if geo_cdf_df is None or geo_cdf_df.empty or "ID" not in geo_cdf_df.columns:
        return {}

    clean = geo_cdf_df.assign(
        ID=geo_cdf_df["ID"].astype(str),
        slip_pressure=pd.to_numeric(geo_cdf_df["slip_pressure"], errors="coerce"),
    ).dropna(subset=["slip_pressure"])

    return {
        str(fid): np.sort(group["slip_pressure"].to_numpy(dtype=float))
        for fid, group in clean.groupby("ID", sort=False)
    }


def _combined_slip_potential_rows(fault_ids, pressure_groups: dict, geo_groups: dict, year_of_interest: int):
    rows = []
    probabilities = {}
    for fid in fault_ids:
        fid = str(fid)
        fp = np.asarray(pressure_groups.get(fid, pd.Series(dtype=float)), dtype=float)
        geo_pressures = np.asarray(geo_groups.get(fid, np.array([], dtype=float)), dtype=float)
        probability = displayed_legacy_fsp(geo_pressures, fp)
        finite_fp = fp[np.isfinite(fp)]
        mean_pressure = float(finite_fp.mean()) if len(finite_fp) else 0.0
        representative_slip_pressure = (
            float(np.mean(geo_pressures[np.isfinite(geo_pressures)]))
            if np.any(np.isfinite(geo_pressures))
            else mean_pressure
        )
        probabilities[fid] = probability
        rows.append({
            "ID": fid,
            "slip_pressure": representative_slip_pressure,
            "probability": probability,
            "Pressure": mean_pressure,
            "Year": year_of_interest,
        })
    return rows, probabilities


def _run_external_hydrology(run: FspRun, model: pd.DataFrame, requested_year: int) -> None:
    """Render deterministic imported pressures instead of Monte Carlo results."""
    helper = run.helper
    fault_df = run.faults()
    if fault_df.empty:
        run.warn("No fault dataset was provided, so external hydrology outputs were skipped.")
        return

    report_progress("Interpolating imported pressure at faults")
    year_of_interest, pressures = interpolate_fault_pressures(
        model, requested_year, fault_df["Latitude(WGS84)"], fault_df["Longitude(WGS84)"]
    )
    # Uncovered centroids are 0 additional psi (same as Step 4 / summary).
    pressures = np.where(np.isfinite(pressures), pressures, 0.0)
    year_message = external_year_message(requested_year, year_of_interest)
    if year_message:
        run.warn(year_message)

    cdf_df = pd.concat([
        pd.DataFrame({
            "ID": [str(fid), str(fid)],
            "slip_pressure": [float(pressure), float(pressure)],
            "probability": [1.0, 0.0],
        })
        for fid, pressure in zip(fault_df["FaultID"], pressures)
    ], ignore_index=True)
    geo_cdf_df = run.geomechanics_cdf()
    if geo_cdf_df is not None:
        save_probabilistic_hydrology_cdf_artifact(
            helper, STEP, cdf_df, geo_cdf_df,
            artifact_key="fsp-probabilistic-hydrology-cdf",
            title=f"Probability of Pressure Exceedance for {year_of_interest}", display_order=50,
        )
    else:
        save_cdf_artifact(
            helper, STEP, cdf_df, artifact_key="fsp-probabilistic-hydrology-cdf",
            title=f"Probability of Pressure Exceedance for {year_of_interest}",
            pressure_label="Pressure Change (psi)", probability_label="Exceedance Probability",
            display_order=50, show_color_tab=False,
        )

    faults_with_fsp = fault_df.copy()
    pressure_groups = {str(fid): pd.Series([float(p)]) for fid, p in zip(fault_df["FaultID"], pressures)}
    if geo_cdf_df is not None:
        geo_groups = _geomechanics_pressure_samples_by_fault(geo_cdf_df)
        _, probabilities = _combined_slip_potential_rows(
            faults_with_fsp["FaultID"].astype(str), pressure_groups, geo_groups, year_of_interest
        )
        faults_with_fsp["prob_hydro_fsp"] = faults_with_fsp["FaultID"].astype(str).map(probabilities).fillna(0.0)
        result_fields, value_column = ["prob_hydro_fsp"], "prob_hydro_fsp"
        map_title = f"Imported Hydrology FSP Map for {year_of_interest}"
        map_caption, legend_title, color_scale = "Fault slip probability using imported pressure.", "Imported Hydrology FSP", FSP_COLOR_SCALE
        value_min, value_max = 0.0, 1.0
    else:
        run.warn("Geomechanics steps were skipped, so imported-pressure FSP values were not generated.")
        faults_with_fsp["prob_hydro_pressure"] = pressures
        result_fields, value_column = ["prob_hydro_pressure"], "prob_hydro_pressure"
        map_title = f"Imported Hydrology Pressure Map for {year_of_interest}"
        map_caption, legend_title, color_scale = "Fault pressures interpolated from the external hydrologic model.", "Imported Pressure (psi)", SLIP_PRESSURE_COLOR_SCALE
        value_min, value_max = None, None
    save_fault_results_map_artifact(
        helper, STEP, faults_with_fsp, artifact_key="fsp-probabilistic-hydrology-map",
        title=map_title, caption=map_caption, display_order=54, result_fields=result_fields,
        color="#be123c", value_column=value_column, legend_title=legend_title,
        color_scale=color_scale, value_min_default=value_min, value_max_default=value_max,
    )
    run.message("External hydrologic model selected; Monte Carlo hydrology was skipped.")


def _probabilistic_hydrology(run: FspRun) -> None:
    helper = run.helper
    requested_year = run.requested_year()
    external_model = run.external_hydrology()
    if external_model is not None:
        _run_external_hydrology(run, external_model, requested_year)
        run.set_output("model_run", 0)
        return

    # ---- Aquifer parameters (step 4) with uncertainties (this step) ----
    hydro_params = run.hydrology_params()
    hydro_model_type = str(run.param("hydro_model_type") or "probabilistic").lower()
    model_run = 0 if "det" in hydro_model_type else 1
    run.set_output("model_run", model_run)

    # ---- Load faults ----
    fault_df = run.faults()
    has_faults = not fault_df.empty

    # ---- Load injection wells ----
    report_progress("Loading wells and faults")
    inj_df, inj_type = run.injection()

    inj_start_date, inj_end_date = get_date_bounds(inj_df)
    year_of_interest, start_year, end_year = normalize_year_of_interest(
        requested_year, inj_start_date, inj_end_date
    )
    year_message = selected_year_message(requested_year, year_of_interest, start_year, end_year)
    if year_message:
        run.warn(year_message)
    years_to_analyze = list(range(start_year, end_year + 1))

    # Pre-process wells (keep raw data for per-year cutoff)
    well_info = preprocess_well_data(inj_df, inj_type)

    cutoff_date = date(year_of_interest - 1, 12, 31)
    extrapolate_injection_rates = run.extrapolate_injection_rates(inj_type)
    well_data_list = normalize_wells_to_well_data(
        well_info, inj_type, cutoff_date,
        extrapolate_injection_rates=extrapolate_injection_rates,
    )

    # ---- Run MC ----
    raw_hydro_results_enabled = run.has_param("prob_hydrology_results")
    report_progress("Running Monte Carlo pressure simulations")
    mc_results, hydro_sample_inputs = run_hydrology_mc_time_series(
        hydro_params, well_data_list, fault_df, years_to_analyze,
        return_sample_inputs=True,
        result_mode="raw" if raw_hydro_results_enabled else "year_samples",
        sample_year=year_of_interest,
    )

    # Portal CSV not needed; graph artifact covers this output.
    # if raw_hydro_results_enabled:
    #     run.save_dataset("prob_hydrology_results", mc_results)
    # if run.has_param("prob_hydrology_sample_inputs"):
    #     run.save_dataset("prob_hydrology_sample_inputs", hydro_sample_inputs)

    geo_cdf_df = run.geomechanics_cdf()
    has_geomechanics_cdf = geo_cdf_df is not None

    save_hydrology_input_distribution_histograms_artifact(
        helper,
        STEP,
        hydro_sample_inputs,
        artifact_key="fsp-probabilistic-hydrology-histogram",
        title=f"Probabilistic Hydrology Histogram for {year_of_interest}",
        display_order=51,
    )

    # ---- Build per-fault CDF data for year of interest ----
    yr_data = mc_results[mc_results["Year"] == year_of_interest] if year_of_interest in mc_results["Year"].values else mc_results
    if has_faults:
        report_progress("Building exceedance curves")
        cdf_rows = []
        for fid, fault_pressures in yr_data.groupby(yr_data["ID"].astype(str), sort=False)["Pressure"]:
            fp = pd.to_numeric(fault_pressures, errors="coerce").dropna()
            cdf = _prob_hydrology_cdf(fp)
            cdf.insert(0, "ID", str(fid))
            cdf_rows.append(cdf)

        if cdf_rows:
            cdf_df = pd.concat(cdf_rows, ignore_index=True)
            # Portal CSV not needed; graph artifact covers this output.
            # run.save_dataset("prob_hydrology_cdf_graph_data", cdf_df)
            if has_geomechanics_cdf:
                save_probabilistic_hydrology_cdf_artifact(
                    helper,
                    STEP,
                    cdf_df,
                    geo_cdf_df,
                    artifact_key="fsp-probabilistic-hydrology-cdf",
                    title=f"Probability of Pressure Exceedance for {year_of_interest}",
                    display_order=50,
                )
            else:
                save_cdf_artifact(
                    helper,
                    STEP,
                    cdf_df,
                    artifact_key="fsp-probabilistic-hydrology-cdf",
                    title=f"Probability of Pressure Exceedance for {year_of_interest}",
                    pressure_label="Pressure Change (psi)",
                    probability_label="Exceedance Probability",
                    display_order=50,
                    show_color_tab=False,
                )

        report_progress("Calculating fault results")
        faults_with_fsp = fault_df.copy()
        pressure_groups = {
            str(fid): pd.to_numeric(group["Pressure"], errors="coerce").dropna().astype(float)
            for fid, group in yr_data.groupby(yr_data["ID"].astype(str), sort=False)
        }
        if has_geomechanics_cdf:
            faults_with_fsp["prob_hydro_fsp"] = 0.0
            geo_groups = _geomechanics_pressure_samples_by_fault(geo_cdf_df)
            _, probabilities = _combined_slip_potential_rows(
                faults_with_fsp["FaultID"].astype(str),
                pressure_groups,
                geo_groups,
                year_of_interest,
            )
            faults_with_fsp["prob_hydro_fsp"] = (
                faults_with_fsp["FaultID"].astype(str).map(probabilities).fillna(0.0)
            )
            result_fields = ["prob_hydro_fsp"]
            map_title = f"Probabilistic Hydrology FSP Map for {year_of_interest}"
            map_caption = "Leaflet map of probabilistic hydrology fault slip probability results."
            value_column = "prob_hydro_fsp"
            legend_title = "Probabilistic Hydrology FSP"
            # Color faults green (FSP 0) -> red (FSP 1) on a fixed 0-1 scale, matching the
            # probabilistic-hydrology CDF graph and the legacy MATLAB stoplight scheme.
            map_color_scale = FSP_COLOR_SCALE
            map_value_min = 0.0
            map_value_max = 1.0
        else:
            run.warn(
                "Geomechanics steps were skipped for this run, so probabilistic hydrology FSP values were not generated. Pressure results are still available."
            )
            pressure_lookup = {
                fid: float(values.mean()) if len(values) else None
                for fid, values in pressure_groups.items()
            }
            faults_with_fsp["prob_hydro_fsp"] = None
            faults_with_fsp["prob_hydro_pressure"] = faults_with_fsp["FaultID"].astype(str).map(pressure_lookup)
            result_fields = ["prob_hydro_pressure"]
            map_title = f"Probabilistic Hydrology Pressure Map for {year_of_interest}"
            map_caption = "Leaflet map of probabilistic hydrology pressure results. FSP was not computed because geomechanics was skipped."
            value_column = "prob_hydro_pressure"
            legend_title = "Mean Probabilistic Hydrology Pressure"
            map_color_scale = SLIP_PRESSURE_COLOR_SCALE
            map_value_min = None
            map_value_max = None

        # Portal CSV not needed; graph artifact covers this output.
        # run.save_dataset("faults_with_prob_hydro_fsp", faults_with_fsp)
        # run.save_dataset("slip_potential_results", pd.DataFrame(slip_rows))
        save_fault_results_map_artifact(
            helper,
            STEP,
            faults_with_fsp,
            artifact_key="fsp-probabilistic-hydrology-map",
            title=map_title,
            caption=map_caption,
            display_order=54,
            result_fields=result_fields,
            color="#be123c",
            value_column=value_column,
            legend_title=legend_title,
            color_scale=map_color_scale,
            value_min_default=map_value_min,
            value_max_default=map_value_max,
            well_df=well_info_to_map_df(well_info),
        )
    else:
        run.warn(
            "No fault dataset was provided, so probabilistic hydrology fault pressure and FSP outputs were skipped. Hydrology input distribution outputs are still available."
        )


def main():
    run_step(STEP, _probabilistic_hydrology)


if __name__ == "__main__":
    main()

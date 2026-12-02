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
from fsp.hydrology.scenario import InjectionScenario
from fsp.monte_carlo.hydrology_mc import run_hydrology_mc_time_series
from fsp.probabilistic_fsp import displayed_legacy_fsp
from fsp.io.external_hydrology import (
    interpolate_fault_pressures,
    resolve_external_years,
)
from fsp_run import PROB_HYDROLOGY, FspRun, run_step
from graphs.artifacts import FSP_COLOR_SCALE, SLIP_PRESSURE_COLOR_SCALE, title_for_years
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


def _pressure_groups(fault_ids, matrix: np.ndarray) -> dict:
    """{FaultID: pressure samples} from one year's (n_sims, n_faults) matrix (columns in fault order).

    Rows sharing a FaultID pool their samples, as grouping raw rows by ID always did.
    """
    groups: dict = {}
    for column, fid in enumerate(fault_ids):
        values = np.asarray(matrix[:, column], dtype=float)
        values = values[np.isfinite(values)]
        groups[fid] = np.concatenate([groups[fid], values]) if fid in groups else values
    return groups


def _cdf_rows(pressure_groups: dict, year: int) -> list:
    rows = []
    for fid, values in pressure_groups.items():
        cdf = _prob_hydrology_cdf(pd.Series(values, dtype=float))
        cdf.insert(0, "ID", str(fid))
        cdf["Year"] = int(year)
        rows.append(cdf)
    return rows


def _save_cdf(run: FspRun, cdf_df: pd.DataFrame, geo_cdf_df, years, selected_year: int) -> None:
    title = title_for_years("Probability of Pressure Exceedance", years)
    if geo_cdf_df is not None:
        save_probabilistic_hydrology_cdf_artifact(
            run.helper, STEP, cdf_df, geo_cdf_df,
            artifact_key="fsp-probabilistic-hydrology-cdf",
            title=title, display_order=50, selected_year=selected_year,
        )
    else:
        save_cdf_artifact(
            run.helper, STEP, cdf_df, artifact_key="fsp-probabilistic-hydrology-cdf",
            title=title, pressure_label="Pressure Change (psi)", probability_label="Exceedance Probability",
            display_order=50, show_color_tab=False, selected_year=selected_year,
        )


def _fault_result_values(fault_df, pressure_groups_by_year: dict, geo_cdf_df):
    """Per-year map values: ({field: {year: {FaultID: value}}}, value field)."""
    fault_ids = fault_df["FaultID"].astype(str)
    if geo_cdf_df is not None:
        geo_groups = _geomechanics_pressure_samples_by_fault(geo_cdf_df)
        values = {}
        for year, groups in pressure_groups_by_year.items():
            _, probabilities = _combined_slip_potential_rows(fault_ids, groups, geo_groups, year)
            values[year] = {fid: float(probabilities.get(fid, 0.0)) for fid in fault_ids}
        return {"prob_hydro_fsp": values}, "prob_hydro_fsp"
    values = {
        year: {
            fid: (float(np.mean(groups[fid])) if fid in groups and len(groups[fid]) else None)
            for fid in fault_ids
        }
        for year, groups in pressure_groups_by_year.items()
    }
    return {"prob_hydro_pressure": values}, "prob_hydro_pressure"


def _save_fault_results_map(run: FspRun, fault_df, year_values: dict, field: str, selected_year: int,
                            *, imported: bool, well_df=None) -> None:
    years = sorted(next(iter(year_values.values())))
    faults_with_fsp = fault_df.copy()
    default_values = year_values[field][selected_year]
    faults_with_fsp[field] = faults_with_fsp["FaultID"].astype(str).map(default_values)
    if field == "prob_hydro_fsp":
        faults_with_fsp[field] = faults_with_fsp[field].fillna(0.0)
        kind = "FSP"
        caption = (
            "Fault slip probability using imported pressure." if imported
            else "Leaflet map of probabilistic hydrology fault slip probability results."
        )
        legend_title = "Imported Hydrology FSP" if imported else "Probabilistic Hydrology FSP"
        # Color faults green (FSP 0) -> red (FSP 1) on a fixed 0-1 scale, matching the
        # probabilistic-hydrology CDF graph and the legacy MATLAB stoplight scheme.
        color_scale, value_min, value_max = FSP_COLOR_SCALE, 0.0, 1.0
    else:
        kind = "Pressure"
        caption = (
            "Fault pressures interpolated from the external hydrologic model." if imported
            else "Leaflet map of probabilistic hydrology pressure results. FSP was not computed because geomechanics was skipped."
        )
        legend_title = "Imported Pressure (psi)" if imported else "Mean Probabilistic Hydrology Pressure"
        color_scale, value_min, value_max = SLIP_PRESSURE_COLOR_SCALE, None, None
        if not imported:
            faults_with_fsp["prob_hydro_fsp"] = None
    prefix = "Imported Hydrology" if imported else "Probabilistic Hydrology"
    # Portal CSV not needed; graph artifact covers this output.
    # run.save_dataset("faults_with_prob_hydro_fsp", faults_with_fsp)
    save_fault_results_map_artifact(
        run.helper, STEP, faults_with_fsp, artifact_key="fsp-probabilistic-hydrology-map",
        title=title_for_years(f"{prefix} {kind} Map", years), caption=caption, display_order=54,
        result_fields=[field], color="#be123c", value_column=field, legend_title=legend_title,
        color_scale=color_scale, value_min_default=value_min, value_max_default=value_max,
        well_df=well_df, year_values=year_values, selected_year=selected_year,
    )


def _run_external_hydrology(run: FspRun, model: pd.DataFrame, requested_min, requested_max) -> None:
    """Render deterministic imported pressures instead of Monte Carlo results."""
    fault_df = run.faults()
    if fault_df.empty:
        run.warn("No fault dataset was provided, so external hydrology outputs were skipped.")
        return

    years, year_message = resolve_external_years(model, requested_min, requested_max)
    if year_message:
        run.warn(year_message)
    selected_year = years[-1]

    report_progress("Interpolating imported pressure at faults")
    fault_ids = fault_df["FaultID"].astype(str).tolist()
    pressure_groups_by_year = {}
    cdf_frames = []
    for year in years:
        _, pressures = interpolate_fault_pressures(
            model, year, fault_df["Latitude(WGS84)"], fault_df["Longitude(WGS84)"]
        )
        # Uncovered centroids are 0 additional psi (same as Step 4 / summary).
        pressures = np.where(np.isfinite(pressures), pressures, 0.0)
        pressure_groups_by_year[year] = _pressure_groups(fault_ids, np.asarray(pressures, dtype=float)[None, :])
        cdf_frames.append(pd.DataFrame({
            "ID": np.repeat(fault_ids, 2),
            "slip_pressure": np.repeat(pressures.astype(float), 2),
            "probability": np.tile([1.0, 0.0], len(fault_ids)),
            "Year": year,
        }))

    geo_cdf_df = run.geomechanics_cdf()
    _save_cdf(run, pd.concat(cdf_frames, ignore_index=True), geo_cdf_df, years, selected_year)

    if geo_cdf_df is None:
        run.warn("Geomechanics steps were skipped, so imported-pressure FSP values were not generated.")
    year_values, field = _fault_result_values(fault_df, pressure_groups_by_year, geo_cdf_df)
    _save_fault_results_map(run, fault_df, year_values, field, selected_year, imported=True)
    run.message("External hydrologic model selected; Monte Carlo hydrology was skipped.")


def _probabilistic_hydrology(run: FspRun) -> None:
    helper = run.helper
    requested_min, requested_max = run.requested_year_range()
    external_model = run.external_hydrology()
    if external_model is not None:
        _run_external_hydrology(run, external_model, requested_min, requested_max)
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
    scenario = InjectionScenario(inj_df, inj_type, run.extrapolate_injection_rates(inj_type))
    window = scenario.window(requested_min, requested_max)
    if window.message:
        run.warn(window.message)
    years = window.selected_years

    # ---- Run MC for every year of interest ----
    report_progress(f"Running Monte Carlo pressure simulations for {len(years)} year(s)")

    def mc_progress(year, index, total):
        if total > 1:
            report_progress(f"Monte Carlo pressure for {year} ({index + 1}/{total})")

    year_matrices, hydro_sample_inputs = run_hydrology_mc_time_series(
        hydro_params, scenario, fault_df, years,
        return_sample_inputs=True, result_mode="year_matrix", progress=mc_progress,
    )
    # Portal CSV not needed; graph artifact covers this output.
    # if run.has_param("prob_hydrology_sample_inputs"):
    #     run.save_dataset("prob_hydrology_sample_inputs", hydro_sample_inputs)

    geo_cdf_df = run.geomechanics_cdf()

    # The sampled aquifer inputs are the same for every year.
    save_hydrology_input_distribution_histograms_artifact(
        helper,
        STEP,
        hydro_sample_inputs,
        artifact_key="fsp-probabilistic-hydrology-histogram",
        title="Probabilistic Hydrology Histogram",
        display_order=51,
    )

    if not has_faults:
        run.warn(
            "No fault dataset was provided, so probabilistic hydrology fault pressure and FSP outputs were skipped. Hydrology input distribution outputs are still available."
        )
        return

    # ---- Per-fault exceedance CDFs for each year ----
    report_progress("Building exceedance curves")
    fault_ids = fault_df["FaultID"].astype(str).tolist()
    pressure_groups_by_year = {year: _pressure_groups(fault_ids, year_matrices[year]) for year in years}
    cdf_rows = [row for year in years for row in _cdf_rows(pressure_groups_by_year[year], year)]
    if cdf_rows:
        # Portal CSV not needed; graph artifact covers this output.
        # run.save_dataset("prob_hydrology_cdf_graph_data", cdf_df)
        _save_cdf(run, pd.concat(cdf_rows, ignore_index=True), geo_cdf_df, years, window.year)

    # ---- Per-fault FSP (or mean pressure) for each year ----
    report_progress("Calculating fault results")
    if geo_cdf_df is None:
        run.warn(
            "Geomechanics steps were skipped for this run, so probabilistic hydrology FSP values were not generated. Pressure results are still available."
        )
    year_values, field = _fault_result_values(fault_df, pressure_groups_by_year, geo_cdf_df)
    _save_fault_results_map(
        run, fault_df, year_values, field, window.year,
        imported=False, well_df=well_info_to_map_df(scenario.well_info),
    )


def main():
    run_step(STEP, _probabilistic_hydrology)


if __name__ == "__main__":
    main()

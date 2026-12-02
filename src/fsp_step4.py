"""
FSP Step 4 — Deterministic Hydrology
Calculates pore pressure field and fault pressures using Theis radial flow.

Portal invocation: python fsp_step4.py <scratch_path>
Step index (0-based): 3
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from fsp.hydrology.pressure_field import pfieldcalc_all_rates_for_distances
from fsp.hydrology.scenario import InjectionScenario, evaluation_days
from fsp.hydrology.theis import pressureScenario_Rall
from fsp.io.coords import create_projected_spatial_grid, haversine_distance, reformat_pressure_grid_to_heatmap
from fsp.io.external_hydrology import (
    interpolate_fault_pressures,
    interpolated_grid,
    resolve_external_years,
)
from fsp.geomechanics.stress import calculate_absolute_stresses, stress_regime_label
from fsp.geomechanics.slip import analyze_fault_hydro
from fsp.geomechanics.mohr import mohr_diagram_hydro_data_to_d3_portal
from fsp_run import DET_HYDROLOGY, FspRun, run_step
from graphs.artifacts import title_for_years
from graphs.hydrology_map import save_direct_hydrology_pressure_map_artifact
from graphs.mohr_diagram import save_mohr_diagram_graph_artifact
from graphs.scientific import save_radial_curves_artifact
from progress import report_progress

STEP = DET_HYDROLOGY
SKIPPED_GEOMECHANICS_TERMINAL_MESSAGE = (
    "Geomechanics steps have been skipped, so this is the last step of FSP for this run"
)


def _mohr_stress_regime(stress_inputs: dict, stress_model_type: str) -> str:
    """MATLAB setstressregtext.m: A-Phi bins APhi; gradients rank Sv."""
    if stress_model_type in ("aphi_model", "aphi_no_min", "aphi_min"):
        return stress_regime_label(aphi=float(stress_inputs["aphi_value"]))
    return stress_regime_label(
        float(stress_inputs["vertical_stress"]),
        float(stress_inputs["min_horizontal_stress"]),
        float(stress_inputs["max_horizontal_stress"]),
    )


def _add_hydrology_run_message(run: FspRun, has_faults: bool, geomechanics_steps_skipped: bool) -> None:
    if geomechanics_steps_skipped:
        run.warn(SKIPPED_GEOMECHANICS_TERMINAL_MESSAGE)
    elif not has_faults:
        run.warn(
            "No fault dataset was provided, so deterministic hydrology fault pressure outputs were skipped. Pressure grid and well-based outputs are still available."
        )


def _compute_well_grid_p(wd, grid_lats_flat, grid_lons_flat, grid_shape, STRho, year):
    """Compute one well's pressure grid contribution for ``year``.

    Defined at module level so joblib (loky backend) can serialise it via cloudpickle.
    References module-level imports ``haversine_distance`` and
    ``pfieldcalc_all_rates_for_distances`` which cloudpickle captures automatically.
    """
    eval_days = evaluation_days(wd, year)
    dist_m = haversine_distance(grid_lats_flat, grid_lons_flat, wd.latitude, wd.longitude) * 1000.0
    return pfieldcalc_all_rates_for_distances(dist_m, STRho, wd.days, wd.rates, eval_days).reshape(grid_shape)


def _hydro_mohr_frames(fault_df, pressures, stress_inputs, stress_model_type):
    """(arcs, slip, faults) Mohr frames and per-fault results for one pressure array."""
    friction = float(stress_inputs["friction_coefficient"])
    stress_state, p0 = calculate_absolute_stresses(stress_inputs, friction, stress_model_type)
    sV, sh, sH = stress_state.principal_stresses
    results = [
        analyze_fault_hydro(float(row["Strike"]), float(row["Dip"]), friction, stress_state, p0, float(pressure))
        for (_, row), pressure in zip(fault_df.iterrows(), pressures)
    ]
    frames = mohr_diagram_hydro_data_to_d3_portal(
        float(sh), float(sH), float(sV),
        [result["shear_stress"] for result in results],
        [result["normal_stress"] for result in results],
        p0, list(np.asarray(pressures, dtype=float)), list(fault_df["Strike"].astype(float)), friction,
        list(fault_df["FaultID"].astype(str)), [result["slip_pressure"] for result in results],
    )
    return frames, results


def _save_hydro_mohr_overlay(run: FspRun, fault_df, pressures_by_year: dict, selected_year: int) -> bool:
    """The hydrology Mohr diagram with one overlay per year of interest; False without stress setup."""
    if not {"Strike", "Dip", "FaultID"}.issubset(fault_df.columns):
        return False
    setup = run.stress_setup()
    if setup is None:
        return False
    stress_inputs, stress_model_type = setup
    per_year = {
        year: _hydro_mohr_frames(fault_df, pressures, stress_inputs, stress_model_type)[0]
        for year, pressures in pressures_by_year.items()
    }
    arcs_df, slip_df, faults_mohr_df = (
        pd.concat([frames[i].assign(Year=year) for year, frames in per_year.items()], ignore_index=True)
        for i in range(3)
    )
    # Portal CSV not needed; graph artifact covers this output.
    # run.save_dataset("arcsDF_hydro", arcs_df)
    # run.save_dataset("slipDF_hydro", slip_df)
    # run.save_dataset("faultsDF_hydro", faults_mohr_df)
    save_mohr_diagram_graph_artifact(
        run.helper, arcs_df, slip_df, faults_mohr_df, step_index=STEP,
        artifact_key="fsp-deterministic-hydrology-mohr-diagram",
        title=title_for_years("Hydrology Mohr Diagram", pressures_by_year),
        display_order=42, stress_regime=_mohr_stress_regime(stress_inputs, stress_model_type),
        selected_year=selected_year,
    )
    return True


def _fault_results_by_year(fault_df, pressures_by_year: dict) -> pd.DataFrame:
    """Fault rows with pressure_psi for each year (lower-case ``year`` kept for the map popups)."""
    frames = []
    for year, pressures in pressures_by_year.items():
        frame = fault_df.copy()
        frame["pressure_psi"] = pressures
        frame["year"] = year
        frame["Year"] = year
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else fault_df.copy()


def _external_deterministic_hydrology(run: FspRun, external_model) -> None:
    requested_min, requested_max = run.requested_year_range()
    fault_df = run.faults()
    if fault_df.empty:
        run.warn("No fault dataset was provided, so imported pressure results were skipped.")
        return
    years, year_message = resolve_external_years(external_model, requested_min, requested_max)
    if year_message:
        run.warn(year_message)
    selected_year = years[-1]

    report_progress("Interpolating external hydrologic model at faults")
    pressures_by_year = {}
    for year in years:
        _, dp_raw = interpolate_fault_pressures(
            external_model, year,
            fault_df["Latitude(WGS84)"].to_numpy(dtype=float),
            fault_df["Longitude(WGS84)"].to_numpy(dtype=float),
        )
        # Uncovered centroids are 0 additional psi so they stay on the map and Mohr.
        pressures_by_year[year] = np.where(np.isfinite(dp_raw), dp_raw, 0.0)

    grid_df = pd.concat(
        [interpolated_grid(external_model, year).assign(Year=year) for year in years], ignore_index=True,
    )
    save_direct_hydrology_pressure_map_artifact(
        run.helper, STEP, grid_df, _fault_results_by_year(fault_df, pressures_by_year),
        pd.DataFrame(), artifact_key="fsp-deterministic-hydrology-map",
        title=title_for_years("Imported Hydrology Pressure Map", years),
        caption="Interpolated external hydrologic-model pressure change.", display_order=41,
        selected_year=selected_year,
    )
    _save_hydro_mohr_overlay(run, fault_df, pressures_by_year, selected_year)
    run.message("External deterministic hydrologic model used; Theis and radial-flow calculations were skipped.")


def _well_summary_rows(wells, year: int) -> list:
    return [
        {
            "WellID": wd.well_id,
            "Latitude": float(wd.latitude),
            "Longitude": float(wd.longitude),
            "StartDate": wd.start_date.isoformat(),
            "EndDate": wd.end_date.isoformat(),
            "MaxRate_bbl_day": float(np.max(wd.rates)) if len(wd.rates) else 0.0,
            "MeanRate_bbl_day": float(np.mean(wd.rates)) if len(wd.rates) else 0.0,
            "Year": year,
        }
        for wd in wells
        if len(wd.days) > 0
    ]


def _radial_rows(wells, year: int, STRho, r_km: np.ndarray) -> list:
    r_m = r_km * 1000.0
    rows = []
    for wd in wells:
        if len(wd.days) == 0:
            continue
        p_radial = pressureScenario_Rall(wd.rates, wd.days, r_m, STRho, evaluation_days(wd, year)).astype(float)
        rows.append(pd.DataFrame({
            "ID": wd.well_id,
            "WellID": wd.well_id,
            "Distance_km": r_km,
            "Pressure_psi": p_radial,
            "distance_km": r_km,
            "pressure_psi": p_radial,
            "Year": year,
        }))
    return rows


def _deterministic_hydrology(run: FspRun) -> None:
    helper = run.helper
    external_model = run.external_hydrology()
    if external_model is not None:
        _external_deterministic_hydrology(run, external_model)
        return

    # ---- Aquifer parameters ----
    STRho = run.aquifer().st_rho()

    # ---- Load faults ----
    fault_df = run.faults()
    has_faults = not fault_df.empty
    geomechanics_steps_skipped = run.geomechanics_skipped()
    _add_hydrology_run_message(run, has_faults, geomechanics_steps_skipped)

    # ---- Load injection wells ----
    report_progress("Loading wells and faults")
    inj_df, inj_type = run.injection()
    scenario = InjectionScenario(inj_df, inj_type, run.extrapolate_injection_rates(inj_type))
    window = scenario.window(*run.requested_year_range())
    if window.message:
        run.warn(window.message)
    years = window.selected_years
    wells_by_year = {year: scenario.wells_at(year) for year in years}

    # ---- Compute pressure at each fault, for every year of interest ----
    if has_faults:
        fault_lats = fault_df["Latitude(WGS84)"].values.astype(float)
        fault_lons = fault_df["Longitude(WGS84)"].values.astype(float)
        report_progress("Calculating pressure at faults")
        pressures_by_year = scenario.fault_pressures(fault_lats, fault_lons, years, STRho)
    else:
        fault_lats = np.array([], dtype=float)
        fault_lons = np.array([], dtype=float)
        pressures_by_year = {year: np.array([], dtype=float) for year in years}

    # ---- Pressure grid (raster overlay): one extent for every year ----
    report_progress(f"Building pressure grids for {len(years)} year(s)")
    extent_wells = wells_by_year[window.max_year]
    well_lats = np.array([wd.latitude for wd in extent_wells], dtype=float)
    well_lons = np.array([wd.longitude for wd in extent_wells], dtype=float)
    grid_lats = np.concatenate([fault_lats, well_lats]) if len(well_lats) else fault_lats
    grid_lons = np.concatenate([fault_lons, well_lons]) if len(well_lons) else fault_lons
    lat_grid, lon_grid, _ = create_projected_spatial_grid(
        grid_lats,
        grid_lons,
        n=150,
        margin_fraction=0.5,
        min_margin_km=2.0,
    )

    per_well_grids_enabled = run.has_param("hydrology_pressure_grids_by_well")
    grid_shape = lat_grid.shape
    grid_lats_flat = lat_grid.ravel()
    grid_lons_flat = lon_grid.ravel()
    jobs = [(year, wd) for year in years for wd in wells_by_year[year] if len(wd.days) > 0]
    job_grids = Parallel(n_jobs=-1, backend="loky")(
        delayed(_compute_well_grid_p)(wd, grid_lats_flat, grid_lons_flat, grid_shape, STRho, year)
        for year, wd in jobs
    )
    grids_by_year = {year: [] for year in years}
    for (year, wd), grid_p in zip(jobs, job_grids):
        grids_by_year[year].append((wd, grid_p))

    grid_frames = []
    for year in years:
        if per_well_grids_enabled:
            for wd, grid_p in grids_by_year[year]:
                well_grid_df = reformat_pressure_grid_to_heatmap(lat_grid, lon_grid, grid_p)
                well_grid_df.insert(0, "WellID", wd.well_id)
                well_grid_df["Year"] = year
                grid_frames.append(well_grid_df)
        else:
            # Sum each well's clipped contribution (matches per-well np.maximum before accumulation)
            well_grids = [np.maximum(grid_p, 0.0) for _, grid_p in grids_by_year[year]]
            total_grid = np.maximum(np.sum(well_grids, axis=0) if well_grids else np.zeros_like(lat_grid), 0.0)
            total_df = reformat_pressure_grid_to_heatmap(lat_grid, lon_grid, total_grid)
            total_df.insert(0, "WellID", "Total")
            total_df["Year"] = year
            grid_frames.append(total_df)
    per_well_grid_df = pd.concat(grid_frames, ignore_index=True) if grid_frames else pd.DataFrame()
    # Portal CSV not needed; graph artifact covers this output.
    # if per_well_grids_enabled:
    #     run.save_dataset("hydrology_pressure_grids_by_well", per_well_grid_df)

    well_summary_df = pd.DataFrame(
        [row for year in years for row in _well_summary_rows(wells_by_year[year], year)]
    )

    # ---- Radial curves (pressure vs distance for each well) ----
    report_progress("Generating maps and diagrams")
    r_km = np.linspace(0.1, 20.0, 200)
    radial_dfs = [frame for year in years for frame in _radial_rows(wells_by_year[year], year, STRho, r_km)]
    radial_df = pd.concat(radial_dfs, ignore_index=True) if radial_dfs else pd.DataFrame()
    # Portal CSV not needed; graph artifact covers this output.
    # run.save_dataset("radial_curves_data", radial_df)
    save_radial_curves_artifact(
        helper, STEP, radial_df,
        title=title_for_years("Hydrology Radial Pressure", years),
        selected_year=window.year,
        years=years,
    )

    # ---- Deterministic hydrology results per fault ----
    hydro_result_df = _fault_results_by_year(fault_df, pressures_by_year)
    # Portal CSV not needed; graph artifact covers this output.
    # run.save_dataset("deterministic_hydrology_results", hydro_result_df)
    save_direct_hydrology_pressure_map_artifact(
        helper,
        STEP,
        per_well_grid_df,
        hydro_result_df,
        well_summary_df,
        artifact_key="fsp-deterministic-hydrology-map",
        title=title_for_years("Hydrology Pressure Map", years),
        caption="Interactive hydrology pressure map with selected-well pressure grid summation.",
        display_order=41,
        show_grid_extent=True,
        selected_year=window.year,
    )

    # ---- Optional updated Mohr diagram with hydro pressure ----
    if not has_faults:
        return
    if _save_hydro_mohr_overlay(run, fault_df, pressures_by_year, window.year):
        # Portal CSV not needed; graph artifact covers this output (per year: slip pressure,
        # Coulomb failure function and shear capacity utilization from _hydro_mohr_frames).
        # run.save_dataset("faults_with_det_hydro_pp", ...)
        return
    if not geomechanics_steps_skipped:
        run.warn(
            "Geomechanics steps were skipped for this run, so hydrology Mohr/slip overlays were not generated. Pressure results are still available."
        )


def main():
    run_step(STEP, _deterministic_hydrology)


if __name__ == "__main__":
    main()

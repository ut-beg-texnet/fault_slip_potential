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
from datetime import date
from joblib import Parallel, delayed
from fsp.hydrology.pressure_field import (
    pfieldcalc_all_rates_for_distances,
    well_fault_distances_m,
)
from fsp.hydrology.theis import pressureScenario_Rall
from fsp.io.coords import create_projected_spatial_grid, haversine_distance, reformat_pressure_grid_to_heatmap
from fsp.io.external_hydrology import (
    external_year_message,
    interpolate_fault_pressures,
    interpolated_grid,
)

from fsp.io.wells import preprocess_well_data, normalize_wells_to_well_data
from fsp.geomechanics.stress import calculate_absolute_stresses, stress_regime_label
from fsp.geomechanics.slip import analyze_fault_hydro
from fsp.geomechanics.mohr import mohr_diagram_hydro_data_to_d3_portal
from fsp_run import DET_HYDROLOGY, FspRun, run_step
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


def _compute_well_grid_p(wd, grid_lats_flat, grid_lons_flat, grid_shape, STRho, cutoff_date):
    """Compute the pressure grid contribution for a single well.

    Defined at module level so joblib (loky backend) can serialise it via cloudpickle.
    References module-level imports ``haversine_distance`` and
    ``pfieldcalc_all_rates_for_distances`` which cloudpickle captures automatically.
    """
    eval_days = float((cutoff_date - wd.start_date).days + 1)
    dist_m = haversine_distance(grid_lats_flat, grid_lons_flat, wd.latitude, wd.longitude) * 1000.0
    return pfieldcalc_all_rates_for_distances(dist_m, STRho, wd.days, wd.rates, eval_days).reshape(grid_shape)


def _save_imported_pressure_mohr_overlay(run: FspRun, fault_df, pressures, year_of_interest: int) -> None:
    """Reuse the hydrology Mohr overlay for deterministic imported pressures."""
    if not {"Strike", "Dip", "FaultID"}.issubset(fault_df.columns):
        return
    setup = run.stress_setup()
    if setup is None:
        return
    stress_inputs, stress_model_type = setup
    friction = float(stress_inputs["friction_coefficient"])
    stress_state, p0 = calculate_absolute_stresses(stress_inputs, friction, stress_model_type)
    sV, sh, sH = stress_state.principal_stresses
    results = [
        analyze_fault_hydro(float(row["Strike"]), float(row["Dip"]), friction, stress_state, p0, float(pressure))
        for (_, row), pressure in zip(fault_df.iterrows(), pressures)
    ]
    regime = _mohr_stress_regime(stress_inputs, stress_model_type)
    arcs_df, slip_df, fault_df_mohr = mohr_diagram_hydro_data_to_d3_portal(
        float(sh), float(sH), float(sV),
        [result["shear_stress"] for result in results],
        [result["normal_stress"] for result in results],
        p0, list(np.asarray(pressures, dtype=float)), list(fault_df["Strike"].astype(float)), friction,
        list(fault_df["FaultID"].astype(str)), [result["slip_pressure"] for result in results],
    )
    save_mohr_diagram_graph_artifact(
        run.helper, arcs_df, slip_df, fault_df_mohr, step_index=STEP,
        artifact_key="fsp-deterministic-hydrology-mohr-diagram",
        title=f"Hydrology Mohr Diagram for {year_of_interest}", display_order=42, stress_regime=regime,
    )


def _deterministic_hydrology(run: FspRun) -> None:
    helper = run.helper
    external_model = run.external_hydrology()
    if external_model is not None:
        requested_year = run.requested_year()
        fault_df = run.faults()
        if fault_df.empty:
            run.warn("No fault dataset was provided, so imported pressure results were skipped.")
            return
        report_progress("Interpolating external hydrologic model at faults")
        year_of_interest, dp_raw = interpolate_fault_pressures(
            external_model, requested_year,
            fault_df["Latitude(WGS84)"].to_numpy(dtype=float),
            fault_df["Longitude(WGS84)"].to_numpy(dtype=float),
        )
        # Uncovered centroids are 0 additional psi so they stay on the map and Mohr.
        dp_faults = np.where(np.isfinite(dp_raw), dp_raw, 0.0)
        year_message = external_year_message(requested_year, year_of_interest)
        if year_message:
            run.warn(year_message)
        hydro_result_df = fault_df.copy()
        hydro_result_df["pressure_psi"] = dp_faults
        hydro_result_df["year"] = year_of_interest
        save_direct_hydrology_pressure_map_artifact(
            helper, STEP, interpolated_grid(external_model, year_of_interest), hydro_result_df,
            pd.DataFrame(), artifact_key="fsp-deterministic-hydrology-map",
            title=f"Imported Hydrology Pressure Map for {year_of_interest}",
            caption="Interpolated external hydrologic-model pressure change.", display_order=41,
        )
        _save_imported_pressure_mohr_overlay(run, fault_df, dp_faults, year_of_interest)
        run.message("External deterministic hydrologic model used; Theis and radial-flow calculations were skipped.")
        return

    # ---- Aquifer parameters ----
    STRho = run.aquifer().st_rho()
    year_of_interest = run.requested_year()

    # ---- Load faults ----
    fault_df = run.faults()
    has_faults = not fault_df.empty
    geomechanics_steps_skipped = run.geomechanics_skipped()
    _add_hydrology_run_message(run, has_faults, geomechanics_steps_skipped)

    # ---- Load injection wells ----
    report_progress("Loading wells and faults")
    inj_df, inj_type = run.injection()

    cutoff_date = date(year_of_interest - 1, 12, 31)

    well_info = preprocess_well_data(inj_df, inj_type)
    extrapolate_injection_rates = run.extrapolate_injection_rates(inj_type)
    well_data_list = normalize_wells_to_well_data(
        well_info, inj_type, cutoff_date,
        extrapolate_injection_rates=extrapolate_injection_rates,
    )

    # ---- Compute pressure at each fault ----
    if has_faults:
        fault_lats = fault_df["Latitude(WGS84)"].values.astype(float)
        fault_lons = fault_df["Longitude(WGS84)"].values.astype(float)
        fault_ids = fault_df["FaultID"].astype(str).values
    else:
        fault_lats = np.array([], dtype=float)
        fault_lons = np.array([], dtype=float)
        fault_ids = np.array([], dtype=str)

    if has_faults:
        report_progress("Calculating pressure at faults")
        fault_distance_m = well_fault_distances_m(well_data_list, fault_lats, fault_lons)
        active_fault_wells = [(wi, wd) for wi, wd in enumerate(well_data_list) if len(wd.days) > 0]
        per_well_fault_p = Parallel(n_jobs=-1, backend="loky")(
            delayed(pfieldcalc_all_rates_for_distances)(
                fault_distance_m[wi], STRho, wd.days, wd.rates,
                float((cutoff_date - wd.start_date).days + 1)
            )
            for wi, wd in active_fault_wells
        )
        dp_faults = np.maximum(
            np.sum(per_well_fault_p, axis=0) if per_well_fault_p else np.zeros(len(fault_df), dtype=float),
            0.0,
        )
    else:
        dp_faults = np.array([], dtype=float)

    # ---- Pressure grid (raster overlay) ----
    report_progress("Building pressure grid")
    well_lats = np.array([wd.latitude for wd in well_data_list], dtype=float)
    well_lons = np.array([wd.longitude for wd in well_data_list], dtype=float)
    grid_lats = np.concatenate([fault_lats, well_lats]) if len(well_lats) else fault_lats
    grid_lons = np.concatenate([fault_lons, well_lons]) if len(well_lons) else fault_lons
    lat_grid, lon_grid, _ = create_projected_spatial_grid(
        grid_lats,
        grid_lons,
        n=150,
        margin_fraction=0.5,
        min_margin_km=2.0,
    )

    per_well_grid_rows = []
    per_well_grids_enabled = run.has_param("hydrology_pressure_grids_by_well")
    grid_shape = lat_grid.shape
    grid_lats_flat = lat_grid.ravel()
    grid_lons_flat = lon_grid.ravel()
    active_grid_wells = [wd for wd in well_data_list if len(wd.days) > 0]
    per_well_grid_pressures = Parallel(n_jobs=-1, backend="loky")(
        delayed(_compute_well_grid_p)(wd, grid_lats_flat, grid_lons_flat, grid_shape, STRho, cutoff_date)
        for wd in active_grid_wells
    )
    # Sum each well's clipped contribution (matches original per-well np.maximum before accumulation)
    total_grid = np.maximum(
        np.sum([np.maximum(gp, 0.0) for gp in per_well_grid_pressures], axis=0)
        if per_well_grid_pressures else np.zeros_like(lat_grid),
        0.0,
    )
    if per_well_grids_enabled:
        for wd, grid_p in zip(active_grid_wells, per_well_grid_pressures):
            well_grid_df = reformat_pressure_grid_to_heatmap(lat_grid, lon_grid, grid_p)
            well_grid_df.insert(0, "WellID", wd.well_id)
            per_well_grid_rows.append(well_grid_df)

    heatmap_df = reformat_pressure_grid_to_heatmap(lat_grid, lon_grid, total_grid)
    if per_well_grids_enabled:
        per_well_grid_df = (
            pd.concat(per_well_grid_rows, ignore_index=True)
            if per_well_grid_rows else pd.DataFrame()
        )
        # Portal CSV not needed; graph artifact covers this output.
        # helper.saveDataFrameAsParameterWithStepIndexAndParamName(STEP, "hydrology_pressure_grids_by_well", per_well_grid_df)
    else:
        per_well_grid_df = heatmap_df.copy()
        per_well_grid_df.insert(0, "WellID", "Total")

    well_rows = []
    for wd in well_data_list:
        if len(wd.days) == 0:
            continue
        well_rows.append({
            "WellID": wd.well_id,
            "Latitude": float(wd.latitude),
            "Longitude": float(wd.longitude),
            "StartDate": wd.start_date.isoformat(),
            "EndDate": wd.end_date.isoformat(),
            "MaxRate_bbl_day": float(np.max(wd.rates)) if len(wd.rates) else 0.0,
            "MeanRate_bbl_day": float(np.mean(wd.rates)) if len(wd.rates) else 0.0,
        })
    well_summary_df = pd.DataFrame(well_rows)

    # ---- Radial curves (pressure vs distance for each well) ----
    report_progress("Generating maps and diagrams")
    r_km = np.linspace(0.1, 20.0, 200)
    r_m = r_km * 1000.0
    radial_dfs = []
    for wd in well_data_list:
        if len(wd.days) == 0:
            continue
        eval_days = float((cutoff_date - wd.start_date).days + 1)
        p_radial = pressureScenario_Rall(wd.rates, wd.days, r_m, STRho, eval_days).astype(float)
        radial_dfs.append(pd.DataFrame({
            "ID": wd.well_id,
            "WellID": wd.well_id,
            "Distance_km": r_km,
            "Pressure_psi": p_radial,
            "distance_km": r_km,
            "pressure_psi": p_radial,
        }))
    radial_df = pd.concat(radial_dfs, ignore_index=True) if radial_dfs else pd.DataFrame()
    # Portal CSV not needed; graph artifact covers this output.
    # helper.saveDataFrameAsParameterWithStepIndexAndParamName(STEP, "radial_curves_data", radial_df)
    save_radial_curves_artifact(
        helper, STEP, radial_df,
        title=f"Hydrology Radial Pressure for {year_of_interest}",
    )

    # ---- Deterministic hydrology results per fault ----
    hydro_result_df = fault_df.copy()
    hydro_result_df["pressure_psi"] = dp_faults
    hydro_result_df["year"] = year_of_interest
    # Portal CSV not needed; graph artifact covers this output.
    # helper.saveDataFrameAsParameterWithStepIndexAndParamName(STEP, "deterministic_hydrology_results", hydro_result_df)
    save_direct_hydrology_pressure_map_artifact(
        helper,
        STEP,
        per_well_grid_df,
        hydro_result_df,
        well_summary_df,
        artifact_key="fsp-deterministic-hydrology-map",
        title=f"Hydrology Pressure Map for {year_of_interest}",
        caption="Interactive hydrology pressure map with selected-well pressure grid summation.",
        display_order=41,
        show_grid_extent=True,
    )

    # ---- Optional updated Mohr diagram with hydro pressure ----
    setup = run.stress_setup()
    if has_faults and setup is not None:
        stress_inputs, stress_model_type = setup
        friction = float(stress_inputs["friction_coefficient"])
        stress_state, p0 = calculate_absolute_stresses(stress_inputs, friction, stress_model_type)
        sV, sh, sH = stress_state.principal_stresses

        hydro_res_list = []
        for i, row in fault_df.iterrows():
            res = analyze_fault_hydro(
                float(row["Strike"]), float(row["Dip"]), friction,
                stress_state, p0, float(dp_faults[i])
            )
            hydro_res_list.append(res)

        tau_eff = [r["shear_stress"] for r in hydro_res_list]
        sigma_eff = [r["normal_stress"] for r in hydro_res_list]
        strikes = list(fault_df["Strike"].astype(float))

        hydro_regime = _mohr_stress_regime(stress_inputs, stress_model_type)

        remaining_slip_pressures = [r["slip_pressure"] for r in hydro_res_list]
        arcs_df, slip_df, fault_df_mohr = mohr_diagram_hydro_data_to_d3_portal(
            float(sh), float(sH), float(sV),
            tau_eff, sigma_eff,
            p0, dp_faults.tolist(), strikes, friction,
            list(fault_ids), remaining_slip_pressures,
        )
        # Portal CSV not needed; graph artifact covers this output.
        # helper.saveDataFrameAsParameterWithStepIndexAndParamName(STEP, "arcsDF_hydro", arcs_df)
        # helper.saveDataFrameAsParameterWithStepIndexAndParamName(STEP, "slipDF_hydro", slip_df)
        # helper.saveDataFrameAsParameterWithStepIndexAndParamName(STEP, "faultsDF_hydro", fault_df_mohr)
        save_mohr_diagram_graph_artifact(
            helper,
            arcs_df,
            slip_df,
            fault_df_mohr,
            step_index=STEP,
            artifact_key="fsp-deterministic-hydrology-mohr-diagram",
            title=f"Hydrology Mohr Diagram for {year_of_interest}",
            display_order=42,
            stress_regime=hydro_regime,
        )

        faults_with_pp = fault_df.copy()
        faults_with_pp["det_hydro_pressure_psi"] = dp_faults
        faults_with_pp["pressure_psi"] = dp_faults
        faults_with_pp["pore_pressure_slip_det_hydro"] = [
            round(float(r.get("slip_pressure", 0.0)), 3) for r in hydro_res_list
        ]
        faults_with_pp["coulomb_failure_function_det_hydro"] = [
            round(float(r.get("coulomb_failure_function", 0.0)), 3) for r in hydro_res_list
        ]
        faults_with_pp["shear_capacity_utilization_det_hydro"] = [
            round(float(r.get("shear_capacity_utilization", 0.0)), 3) for r in hydro_res_list
        ]
        # Portal CSV not needed; graph artifact covers this output.
        # helper.saveDataFrameAsParameterWithStepIndexAndParamName(STEP, "faults_with_det_hydro_pp", faults_with_pp)
    elif not has_faults:
        pass
    elif not geomechanics_steps_skipped:
        run.warn(
            "Geomechanics steps were skipped for this run, so hydrology Mohr/slip overlays were not generated. Pressure results are still available."
        )


def main():
    run_step(STEP, _deterministic_hydrology)


if __name__ == "__main__":
    main()

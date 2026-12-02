"""
Monte Carlo hydrology simulation.

Samples the aquifer parameters (uniformly within each ± uncertainty), turns every sample
into (S, T, rho) and asks the injection scenario for the pressure at every fault, year and
sample. The scenario (``fsp.hydrology.scenario``) owns the year conventions and the Theis
kernels; see ``InjectionScenario.fault_pressure_samples`` for the numba and scipy backends.

With numba installed, all simulations for a given (well, year) are evaluated in one
threaded numba kernel call. Measured on ``tests/benchmark_hydrology_scale.py``, this took
~33 s for 750 sims where the previous joblib/loky pool over one scipy simulation per task
took 312.8 s; values agree to ~1e-7 relative and are identical after the pipeline's
2-decimal rounding. Without numba the scipy kernel runs per simulation through joblib.
"""
import numpy as np
import pandas as pd

from ..hydrology.params import calcST


def run_hydrology_mc_time_series(hydro_params, scenario,
                                  fault_df: pd.DataFrame,
                                  years_to_analyze,
                                  n_jobs: int = -1,
                                  return_sample_inputs: bool = False,
                                  result_mode: str = "raw",
                                  progress=None):
    """Monte Carlo hydrology time series.

    Parameters
    ----------
    hydro_params : HydrologyParams
    scenario : fsp.hydrology.scenario.InjectionScenario
    fault_df : DataFrame with Latitude(WGS84), Longitude(WGS84), FaultID
    years_to_analyze : iterable of int

    result_mode:
        "raw" returns one row per SimulationID/Fault/Year.
        "mean" returns mean pressure per Fault/Year without materializing raw rows.
        "year_matrix" returns {year: (n_sims, n_faults) pressure array} (columns in
        fault_df order) without materializing raw rows.

    progress, when given, is called as progress(year, index, n_years) as each year's
    pressures are computed (see InjectionScenario.fault_pressure_samples).

    If return_sample_inputs is true, also returns sampled hydrology inputs by SimulationID.
    """
    n_sims = hydro_params.n_iterations
    pm = hydro_params.plus_minus
    years = list(years_to_analyze)

    def _unc(key):
        return float(pm.get(key, 0.0))

    def _samp(base, delta, lo=None, hi=None):
        lo_v = max(base - delta, lo) if lo is not None else base - delta
        hi_v = min(base + delta, hi) if hi is not None else base + delta
        if lo_v >= hi_v:
            return np.full(n_sims, base)
        return np.random.uniform(lo_v, hi_v, n_sims)

    h_samples = _samp(hydro_params.aquifer_thickness, _unc("aquifer_thickness"), lo=0.001)
    phi_samples = _samp(hydro_params.porosity, _unc("porosity"), lo=0.001, hi=0.999)
    kap_samples = _samp(hydro_params.permeability, _unc("permeability"), lo=1e-6)
    rho_samples = _samp(hydro_params.fluid_density, _unc("fluid_density"), lo=1.0)
    mu_samples = _samp(hydro_params.dynamic_viscosity, _unc("dynamic_viscosity"), lo=1e-6)
    beta_samples = _samp(hydro_params.fluid_compressibility, _unc("fluid_compressibility"), lo=0.0)
    alphav_samples = _samp(hydro_params.rock_compressibility, _unc("rock_compressibility"), lo=0.0)

    fault_lats = fault_df["Latitude(WGS84)"].values.astype(float)
    fault_lons = fault_df["Longitude(WGS84)"].values.astype(float)
    fault_ids = fault_df["FaultID"].astype(str).values

    # Pre-compute STRho for all simulations
    STRho_list = [
        calcST(h_samples[i], phi_samples[i], kap_samples[i],
               rho_samples[i], mu_samples[i], 9.81,
               beta_samples[i], alphav_samples[i])
        for i in range(n_sims)
    ]

    n_faults = len(fault_ids)
    mode = str(result_mode or "raw").lower()

    if mode not in ("raw", "mean", "year_matrix"):
        raise ValueError(f"Unknown result_mode {result_mode!r}.")
    years_to_emit = years

    # year -> (n_sims, n_faults) pressure array, one row per simulation
    year_matrix = scenario.fault_pressure_samples(
        fault_lats, fault_lons, years, STRho_list, n_jobs=n_jobs, progress=progress,
    )

    if mode == "year_matrix":
        results_df = {
            int(yr): np.asarray(year_matrix.get(yr, np.zeros((n_sims, n_faults))), dtype=float)
            for yr in years
        }
    elif mode == "mean":
        # Accumulate per-year mean pressures across all simulations
        year_pressures = {
            yr: year_matrix[yr].mean(axis=0)
            for yr in years if yr in year_matrix
        }

        valid_years = sorted(year_pressures.keys())
        n_years = len(valid_years)
        if n_years > 0:
            pressure_2d = np.column_stack([year_pressures[yr] for yr in valid_years])  # (n_faults, n_years)
            results_df = pd.DataFrame({
                "ID": np.tile(fault_ids, n_years),
                "Pressure": pressure_2d.T.ravel(),
                "Year": np.repeat(valid_years, n_faults),
            })
        else:
            results_df = pd.DataFrame(columns=["ID", "Pressure", "Year"])

    else:
        n_years = len(years_to_emit)
        # Stack into a 3D array: (n_sims, n_years, n_faults)
        pressure_3d = np.zeros((n_sims, n_years, n_faults), dtype=float)
        for yi, yr in enumerate(years_to_emit):
            mat = year_matrix.get(yr)
            if mat is not None:
                pressure_3d[:, yi, :] = mat

        # Build column arrays via broadcasting
        results_df = pd.DataFrame({
            "SimulationID": np.repeat(np.arange(1, n_sims + 1), n_years * n_faults),
            "ID": np.tile(np.tile(fault_ids, n_years), n_sims),
            "Pressure": pressure_3d.ravel(),
            "Year": np.tile(np.repeat(years_to_emit, n_faults), n_sims),
        })

    if return_sample_inputs:
        sample_inputs_df = pd.DataFrame({
            "SimulationID": np.arange(1, n_sims + 1),
            "aquifer_thickness": h_samples,
            "porosity": phi_samples,
            "permeability": kap_samples,
            "fluid_density": rho_samples,
            "dynamic_viscosity": mu_samples,
            "fluid_compressibility": beta_samples,
            "rock_compressibility": alphav_samples,
        })
        return results_df, sample_inputs_df
    return results_df

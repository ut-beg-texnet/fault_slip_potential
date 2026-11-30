"""Injection scenario: the injection history of every well, and the pressure it puts on faults.

This module owns the hydrology time conventions so step scripts don't repeat them:

* **Year of interest.** A requested year is clamped to the injection window: from the
  first injection year to the last injection year plus ``DIFFUSION_YEARS``
  (:meth:`InjectionScenario.window`).
* **Evaluation date.** Pressure "for year Y" is pressure at Dec 31 of year Y-1
  (:func:`evaluation_date`). Each well is evaluated ``(evaluation date - first injection
  date) + 1`` days after it started (:func:`evaluation_days`).
* **Rate histories.** Histories are built through the evaluation date of the last year
  asked for, so a well that shuts in before a later year keeps diffusing instead of
  injecting at its last rate. The Theis kernels ignore rate steps at or after the
  evaluation time, so one history serves every earlier year exactly.

Pressure at faults comes from Theis superposition: each well's contribution is clipped at
0 psi before the wells are summed, and the sum is clipped at 0 again. The deterministic
path always uses the scipy kernel. Monte Carlo samples use the numba kernel when numba is
installed and the scipy kernel otherwise; both are reachable through ``backend``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..io.wells import ProcessedWellData, get_date_bounds, normalize_wells_to_well_data, preprocess_well_data
from .pressure_field import pfieldcalc_all_rates_for_distances, well_fault_distances_m
from .theis import _NUMBA_AVAILABLE, theis_accumulate_all_sims

if _NUMBA_AVAILABLE:
    import numba

DIFFUSION_YEARS = 3


def evaluation_date(year: int) -> date:
    """Pressure "for year Y" is pressure at Dec 31 of the previous year."""
    return date(int(year) - 1, 12, 31)


def evaluation_days(well: ProcessedWellData, year: int) -> float:
    """Days from a well's first injection day to the evaluation date of ``year`` (day 1 = first day)."""
    return float((evaluation_date(year) - well.start_date).days + 1)


def normalize_year_of_interest(
    requested_year: int,
    injection_start_date: date,
    injection_end_date: date,
    diffusion_years: int = DIFFUSION_YEARS,
) -> tuple[int, int, int]:
    """Clamp a selected year to the injection and diffusion model window."""
    start_year = injection_start_date.year
    end_year = injection_end_date.year + diffusion_years
    effective_year = min(max(int(requested_year), start_year), end_year)
    return effective_year, start_year, end_year


def selected_year_message(requested_year: int, effective_year: int, start_year: int, end_year: int) -> str | None:
    """Describe a selected-year adjustment for the portal, when one occurred."""
    if requested_year == effective_year:
        return None
    return (
        f"Year of interest {requested_year} is outside the supported range "
        f"{start_year}–{end_year}; using {effective_year}."
    )


@dataclass(frozen=True)
class YearWindow:
    """The year of interest after clamping, and the years a time series covers."""

    requested_year: int
    year: int
    start_year: int
    end_year: int

    @property
    def years(self) -> list[int]:
        return list(range(self.start_year, self.end_year + 1))

    @property
    def message(self) -> str | None:
        """A user-facing note when the requested year was clamped, else None."""
        return selected_year_message(self.requested_year, self.year, self.start_year, self.end_year)


class InjectionScenario:
    """The injection wells of one run, ready to be evaluated at any year.

    Built from an injection table as loaded by ``fsp.io.wells.load_injection_wells``
    (``annual_fsp``, ``monthly_fsp`` or ``injection_tool_data``).
    """

    def __init__(self, injection_df: pd.DataFrame, data_type: str, extrapolate_injection_rates: bool = False):
        self.data_type = data_type
        self.extrapolate_injection_rates = bool(extrapolate_injection_rates) and data_type == "monthly_fsp"
        self.start_date, self.end_date = get_date_bounds(injection_df)
        self.well_info = preprocess_well_data(injection_df, data_type)
        self._wells_by_year: dict[int, list[ProcessedWellData]] = {}

    # ---- time ------------------------------------------------------------------------
    def window(self, requested_year: int) -> YearWindow:
        year, start_year, end_year = normalize_year_of_interest(requested_year, self.start_date, self.end_date)
        return YearWindow(int(requested_year), year, start_year, end_year)

    def wells_at(self, year: int) -> list[ProcessedWellData]:
        """Wells that started injecting by ``year``'s evaluation date, with rate histories up to it."""
        year = int(year)
        if year not in self._wells_by_year:
            self._wells_by_year[year] = normalize_wells_to_well_data(
                self.well_info, self.data_type, evaluation_date(year),
                extrapolate_injection_rates=self.extrapolate_injection_rates,
            )
        return self._wells_by_year[year]

    def distances_m(self, fault_lats, fault_lons, through_year: int) -> np.ndarray:
        """(n_wells, n_faults) well-to-fault distances for ``wells_at(through_year)``."""
        return well_fault_distances_m(self.wells_at(through_year), fault_lats, fault_lons)

    # ---- pressure at faults ------------------------------------------------------------
    def fault_pressures(self, fault_lats, fault_lons, years, st_rho) -> dict[int, np.ndarray]:
        """Deterministic pressure change (psi) at each fault, for each year: {year: (n_faults,)}."""
        years = [int(y) for y in years]
        distances = self.distances_m(fault_lats, fault_lons, max(years))
        wells = self.wells_at(max(years))
        return {year: self._scipy_pressure(wells, distances, year, st_rho) for year in years}

    def fault_pressure_samples(
        self,
        fault_lats,
        fault_lons,
        years,
        st_rho_samples,
        *,
        backend: str = "auto",
        n_jobs: int = -1,
        distances_m: np.ndarray | None = None,
    ) -> dict[int, np.ndarray]:
        """Pressure change (psi) at each fault for each (S, T, rho) sample: {year: (n_samples, n_faults)}.

        ``backend`` is "numba", "scipy" or "auto" (numba when installed). ``distances_m``
        replaces the haversine distances; it must be aligned with ``wells_at(max(years))``
        (the MATLAB regression passes MATLAB's own distances).
        """
        years = [int(y) for y in years]
        wells = self.wells_at(max(years))
        distances = self.distances_m(fault_lats, fault_lons, max(years)) if distances_m is None else distances_m
        if backend == "auto":
            backend = "numba" if _NUMBA_AVAILABLE else "scipy"
        if backend == "numba":
            if not _NUMBA_AVAILABLE:
                raise RuntimeError("The numba backend was requested but numba is not installed.")
            return self._numba_pressure_samples(wells, distances, years, st_rho_samples, n_jobs)
        if backend != "scipy":
            raise ValueError(f"Unknown pressure backend {backend!r}.")
        return self._scipy_pressure_samples(wells, distances, years, st_rho_samples, n_jobs)

    # ---- kernels -----------------------------------------------------------------------
    @staticmethod
    def _active(wells, year):
        """(well index, well, evaluation days) for wells injecting by ``year``'s evaluation date."""
        cutoff = evaluation_date(year)
        for index, well in enumerate(wells):
            if well.start_date > cutoff or len(well.days) == 0:
                continue
            yield index, well, evaluation_days(well, year)

    @classmethod
    def _scipy_pressure(cls, wells, distances, year, st_rho) -> np.ndarray:
        total = np.zeros(distances.shape[1], dtype=float)
        for index, well, eval_days in cls._active(wells, year):
            total += pfieldcalc_all_rates_for_distances(distances[index], st_rho, well.days, well.rates, eval_days)
        return np.maximum(total, 0.0)

    @classmethod
    def _scipy_pressure_samples(cls, wells, distances, years, st_rho_samples, n_jobs) -> dict[int, np.ndarray]:
        def one_sample(st_rho):
            return [cls._scipy_pressure(wells, distances, year, st_rho) for year in years]

        if n_jobs == 1 or len(st_rho_samples) <= 1:
            per_sample = [one_sample(st_rho) for st_rho in st_rho_samples]
        else:
            per_sample = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(one_sample)(st_rho) for st_rho in st_rho_samples
            )
        n_faults = distances.shape[1]
        return {
            year: (np.vstack([sample[i] for sample in per_sample]) if per_sample
                   else np.zeros((0, n_faults), dtype=float))
            for i, year in enumerate(years)
        }

    @classmethod
    def _numba_pressure_samples(cls, wells, distances, years, st_rho_samples, n_jobs) -> dict[int, np.ndarray]:
        """All samples per (well, year) in one threaded numba kernel call."""
        if n_jobs and n_jobs > 0:
            numba.set_num_threads(min(n_jobs, numba.config.NUMBA_NUM_THREADS))
        a_s = np.array([S / (4.0 * T) for S, T, _rho in st_rho_samples], dtype=float)
        b_s = np.array([(rho * 9.81 / 6894.76) / (4.0 * np.pi * T) for _S, T, rho in st_rho_samples], dtype=float)
        results = {}
        for year in years:
            out = np.zeros((len(st_rho_samples), distances.shape[1]), dtype=float)
            for index, well, eval_days in cls._active(wells, year):
                theis_accumulate_all_sims(distances[index], well.days, well.rates, eval_days, a_s, b_s, out)
            results[year] = out
        return results

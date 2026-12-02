"""Injection scenario: the injection history of every well, and the pressure it puts on faults.

This module owns the hydrology time conventions so step scripts don't repeat them:

* **Years of interest.** A requested (min, max) range is clamped to the injection window:
  from the first injection year to the last injection year plus ``DIFFUSION_YEARS``. A blank
  end is the window's edge, and min > max is an error (:meth:`InjectionScenario.window`).
* **Evaluation instant.** Pressure "for year Y" is pressure at Jan 1 00:00 of year Y
  (:func:`evaluation_date`), as in MATLAB ``pfront.m``: every day of injection up to and
  including Dec 31 of Y-1 counts. Rate histories use day 1 = first injection day, i.e.
  day ``d`` starts ``d - 1`` days after first injection, so the evaluation instant is day
  ``(evaluation date - first injection date) + 1`` (:func:`evaluation_days`).
* **Rate histories.** Histories run through the last day before the evaluation instant
  (:func:`last_history_day`) of the last year asked for, so a well that shuts in before a
  later year keeps diffusing instead of injecting at its last rate. The Theis kernels
  ignore rate steps at or after the evaluation time, so one history serves every earlier
  year exactly.

Pressure at faults comes from Theis superposition: each well's contribution is clipped at
0 psi before the wells are summed, and the sum is clipped at 0 again. The deterministic
path always uses the scipy kernel. Monte Carlo samples use the numba kernel when numba is
installed and the scipy kernel otherwise; both are reachable through ``backend``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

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
    """Pressure "for year Y" is pressure at Jan 1 00:00 of year Y (MATLAB ``pfront.m``)."""
    return date(int(year), 1, 1)


def last_history_day(year: int) -> date:
    """The last injection day that counts toward pressure "for year Y": Dec 31 of Y-1."""
    return evaluation_date(year) - timedelta(days=1)


def evaluation_days(well: ProcessedWellData, year: int) -> float:
    """The evaluation instant of ``year`` on a well's day axis (day 1 = first injection day).

    Elapsed time since first injection is this minus 1, i.e. whole days up to Jan 1 of ``year``.
    """
    return float((evaluation_date(year) - well.start_date).days + 1)


def _clamp(year: int, start_year: int, end_year: int) -> int:
    return min(max(int(year), start_year), end_year)


def _year_span(first: int, last: int) -> str:
    return str(first) if first == last else f"{first}–{last}"


@dataclass(frozen=True)
class YearWindow:
    """The years of interest after clamping, and the years a time series covers.

    ``selected_years`` (``min_year``..``max_year``) are the years a step precomputes for its
    year dropdowns; ``years`` is the whole injection-plus-diffusion window
    (``start_year``..``end_year``). ``year`` is the year a dropdown shows first: ``max_year``.
    """

    requested_min: int | None
    requested_max: int | None
    min_year: int
    max_year: int
    start_year: int
    end_year: int

    @property
    def year(self) -> int:
        return self.max_year

    @property
    def selected_years(self) -> list[int]:
        return list(range(self.min_year, self.max_year + 1))

    @property
    def years(self) -> list[int]:
        return list(range(self.start_year, self.end_year + 1))

    @property
    def message(self) -> str | None:
        """A user-facing note when a requested year was clamped, else None."""
        clamped_min = self.requested_min is not None and self.requested_min != self.min_year
        clamped_max = self.requested_max is not None and self.requested_max != self.max_year
        if not (clamped_min or clamped_max):
            return None
        requested = _year_span(
            self.requested_min if self.requested_min is not None else self.min_year,
            self.requested_max if self.requested_max is not None else self.max_year,
        )
        return (
            f"Based on your injection data, years of interest {requested} are outside the supported range "
            f"{self.start_year}–{self.end_year}; using {_year_span(self.min_year, self.max_year)}."
        )


def year_window(
    requested_min: int | None,
    requested_max: int | None,
    injection_start_date: date,
    injection_end_date: date,
    diffusion_years: int = DIFFUSION_YEARS,
) -> YearWindow:
    """Resolve a requested (min, max) range against the injection-plus-diffusion window.

    A blank (None) end is the window's edge. Each end is then clamped into the window.
    Raises ValueError when both ends are given and min > max.
    """
    if requested_min is not None and requested_max is not None and int(requested_min) > int(requested_max):
        raise ValueError(
            f"The minimum year of interest ({int(requested_min)}) is after the maximum year of interest "
            f"({int(requested_max)})."
        )
    start_year = injection_start_date.year
    end_year = injection_end_date.year + diffusion_years
    min_year = start_year if requested_min is None else _clamp(requested_min, start_year, end_year)
    max_year = end_year if requested_max is None else _clamp(requested_max, start_year, end_year)
    return YearWindow(
        None if requested_min is None else int(requested_min),
        None if requested_max is None else int(requested_max),
        min_year, max_year, start_year, end_year,
    )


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
    def window(self, requested_min: int | None = None, requested_max: int | None = None) -> YearWindow:
        """The years of interest for a requested (min, max) range; see :func:`year_window`."""
        return year_window(requested_min, requested_max, self.start_date, self.end_date)

    def wells_at(self, year: int) -> list[ProcessedWellData]:
        """Wells that injected before ``year``'s evaluation instant, with rate histories up to it."""
        year = int(year)
        if year not in self._wells_by_year:
            self._wells_by_year[year] = normalize_wells_to_well_data(
                self.well_info, self.data_type, last_history_day(year),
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
        progress: Callable[[int, int, int], None] | None = None,
    ) -> dict[int, np.ndarray]:
        """Pressure change (psi) at each fault for each (S, T, rho) sample: {year: (n_samples, n_faults)}.

        ``backend`` is "numba", "scipy" or "auto" (numba when installed). ``distances_m``
        replaces the haversine distances; it must be aligned with ``wells_at(max(years))``
        (the MATLAB regression passes MATLAB's own distances). ``progress(year, index,
        n_years)`` is called before each year with the numba backend, and once before
        all years with scipy (which computes every year per sample).
        """
        years = [int(y) for y in years]
        wells = self.wells_at(max(years))
        distances = self.distances_m(fault_lats, fault_lons, max(years)) if distances_m is None else distances_m
        if backend == "auto":
            backend = "numba" if _NUMBA_AVAILABLE else "scipy"
        if backend == "numba":
            if not _NUMBA_AVAILABLE:
                raise RuntimeError("The numba backend was requested but numba is not installed.")
            return self._numba_pressure_samples(wells, distances, years, st_rho_samples, n_jobs, progress)
        if backend != "scipy":
            raise ValueError(f"Unknown pressure backend {backend!r}.")
        if progress is not None and years:
            progress(years[0], 0, len(years))
        return self._scipy_pressure_samples(wells, distances, years, st_rho_samples, n_jobs)

    # ---- kernels -----------------------------------------------------------------------
    @staticmethod
    def _active(wells, year):
        """(well index, well, evaluation days) for wells that injected before ``year``'s evaluation instant."""
        cutoff = last_history_day(year)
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
    def _numba_pressure_samples(cls, wells, distances, years, st_rho_samples, n_jobs, progress=None) -> dict[int, np.ndarray]:
        """All samples per (well, year) in one threaded numba kernel call."""
        if n_jobs and n_jobs > 0:
            numba.set_num_threads(min(n_jobs, numba.config.NUMBA_NUM_THREADS))
        a_s = np.array([S / (4.0 * T) for S, T, _rho in st_rho_samples], dtype=float)
        b_s = np.array([(rho * 9.81 / 6894.76) / (4.0 * np.pi * T) for _S, T, rho in st_rho_samples], dtype=float)
        results = {}
        for index, year in enumerate(years):
            if progress is not None:
                progress(year, index, len(years))
            out = np.zeros((len(st_rho_samples), distances.shape[1]), dtype=float)
            for index, well, eval_days in cls._active(wells, year):
                theis_accumulate_all_sims(distances[index], well.days, well.rates, eval_days, a_s, b_s, out)
            results[year] = out
        return results

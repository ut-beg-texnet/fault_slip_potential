"""The contract between FSP steps: what each step reads from the portal, and how a step ends.

Each portal step (``fsp_step1.py`` … ``fsp_step6.py``) runs as its own process with an
``args.json`` holding the state of every step. Steps never read each other's files
directly. They read parameters and datasets by step index and parameter name, and the
portal gives the same dataset a different parameter name (an alias) in each step.

This module owns that contract so step scripts don't have to:

* the step indexes,
* every alias chain (own step's names first, then earlier steps' names),
* typed reads (fault IDs stay strings, empty fault frames have fixed columns),
* the "a skipped step's outputs are never read" rule,
* the success/failure ending of a step (:func:`run_step`).

Step scripts call ``run_step(STEP, body)`` and use the :class:`FspRun` handed to ``body``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import pandas as pd

from TexNetWebToolGPWrappers import TexNetWebToolLaunchHelper
from fsp.hydrology.params import calcST
from fsp.io.external_hydrology import load_external_hydrology_from_step1
from fsp.io.wells import coerce_extrapolate_injection_rates, load_injection_wells
from fsp.models.hydrology import HydrologyParams

# 0-based step indexes; the portal UI shows them as steps 1–6.
LOAD_INPUTS = 0
DET_GEOMECHANICS = 1
PROB_GEOMECHANICS = 2
DET_HYDROLOGY = 3
PROB_HYDROLOGY = 4
SUMMARY = 5

INFO, WARNING, ERROR = 0, 1, 2

FAULT_COLUMNS = ["FaultID", "Latitude(WGS84)", "Longitude(WGS84)", "Strike", "Dip"]
GEOMECHANICS_CDF_COLUMNS = ("ID", "slip_pressure", "probability")

# Portal parameter names of each shared dataset, per step that reads or writes it.
_FAULT_ALIASES = {
    LOAD_INPUTS: ("faults_model_inputs_output",),  # written by step 1
    DET_GEOMECHANICS: ("faults_model_inputs_output",),
    PROB_GEOMECHANICS: ("faults",),
    DET_HYDROLOGY: ("faults",),
    PROB_HYDROLOGY: ("faults_model_inputs_output", "faults"),
    SUMMARY: ("faults",),
}
_INJECTION_ALIASES = {
    LOAD_INPUTS: ("injection_wells_annual", "injection_wells_monthly", "injection_tool_data"),
    DET_HYDROLOGY: (
        "injection_wells_annual_hydrology", "injection_wells_monthly_hydrology", "injection_tool_data_hydrology",
        "injection_wells_annual", "injection_wells_monthly", "injection_tool_data",
    ),
    PROB_HYDROLOGY: (
        "injection_wells_annual_prob_hydro", "injection_wells_monthly_prob_hydro", "injection_tool_data_prob_hydro",
    ),
    SUMMARY: ("injection_wells_annual_summary", "injection_wells_monthly_summary", "injection_tool_data_summary"),
}
_GEOMECHANICS_CDF_ALIASES = {
    PROB_GEOMECHANICS: ("prob_geomechanics_cdf_graph_data",),  # written by step 3
    PROB_HYDROLOGY: ("prob_geomechanics_cdf_graph_data_prob_hydro",),
    SUMMARY: ("prob_geomechanics_cdf_graph_data_summary",),
}
# Each hydrology step's own (min, max) year-of-interest range; there is no fallback to
# other steps' years.
_YEAR_RANGE_PARAMS = {
    DET_HYDROLOGY: ("min_year_of_interest", "max_year_of_interest"),
    PROB_HYDROLOGY: ("min_year_of_interest", "max_year_of_interest"),
    SUMMARY: ("min_year_of_interest_summary", "max_year_of_interest_summary"),
}
_STRESS_INPUT_NAMES = (
    "reference_depth", "vertical_stress", "min_horizontal_stress", "max_horizontal_stress",
    "pore_pressure", "max_stress_azimuth", "aphi_value", "friction_coefficient",
)
_HYDROLOGY_UNCERTAINTY_NAMES = {
    "aquifer_thickness": "aquifer_thickness_uncertainty",
    "porosity": "porosity_uncertainty",
    "permeability": "permeability_uncertainty",
    "fluid_density": "fluid_density_uncertainty",
    "dynamic_viscosity": "dynamic_viscosity_uncertainty",
    "fluid_compressibility": "fluid_compressibility_uncertainty",
    "rock_compressibility": "rock_compressibility_uncertainty",
}


def injection_data_type(param_name: str) -> str:
    """The injection data format implied by a portal parameter name."""
    if "annual" in param_name:
        return "annual_fsp"
    if "monthly" in param_name:
        return "monthly_fsp"
    return "injection_tool_data"


def _optional_year(value) -> int | None:
    """A portal year value as an int; None when blank. Rejects non-whole numbers."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Year of interest {value!r} is not a year.") from None
    if not number.is_integer():
        raise ValueError(f"Year of interest {value!r} is not a whole year.")
    return int(number)


def is_geomechanics_cdf(df: pd.DataFrame | None) -> bool:
    """True when ``df`` holds the step 3 geomechanics CDF (ID, slip_pressure, probability)."""
    return df is not None and not df.empty and set(GEOMECHANICS_CDF_COLUMNS).issubset(df.columns)


@dataclass(frozen=True)
class AquiferInputs:
    """Step 4 aquifer parameters, in portal units (thickness in feet, porosity a fraction)."""

    thickness_ft: float
    porosity: float
    permeability_md: float
    fluid_density: float
    dynamic_viscosity: float
    fluid_compressibility: float
    rock_compressibility: float

    def st_rho(self) -> tuple[float, float, float]:
        """(storativity, transmissivity, fluid density) for the Theis solution."""
        return calcST(
            self.thickness_ft, self.porosity, self.permeability_md, self.fluid_density,
            self.dynamic_viscosity, 9.81, self.fluid_compressibility, self.rock_compressibility,
        )


class FspRun:
    """One step's view of a portal run."""

    def __init__(self, helper: TexNetWebToolLaunchHelper, step: int):
        self.helper = helper
        self.step = step

    # ---- generic access ------------------------------------------------------------
    def param(self, name: str, step: int | None = None):
        """A parameter value from this step (or ``step``); None when unset."""
        return self.helper.getParameterValueWithStepIndexAndParamName(self.step if step is None else step, name)

    def has_param(self, name: str) -> bool:
        """Whether this step declares ``name`` at all (set or not)."""
        return self.helper.getParameterStateWithStepIndexAndParamName(self.step, name) is not None

    def dataset_path(self, name: str, step: int | None = None) -> str | None:
        """A dataset path from this step (or ``step``); None when absent."""
        return self.helper.getOptionalDatasetFilePathWithStepIndexAndParamName(
            self.step if step is None else step, name
        ) or None

    def is_skipped(self, step: int) -> bool:
        return self.helper.isStepSkipped(step)

    def geomechanics_skipped(self) -> bool:
        """Both geomechanics steps were skipped (hydrology-only run)."""
        return self.is_skipped(DET_GEOMECHANICS) and self.is_skipped(PROB_GEOMECHANICS)

    def message(self, text: str, level: int = INFO) -> None:
        self.helper.addMessageWithStepIndex(self.step, text, level)

    def warn(self, text: str) -> None:
        self.message(text, WARNING)

    def set_output(self, name: str, value) -> None:
        self.helper.setParamValueWithStepIndexAndParamName(self.step, name, value)

    def save_dataset(self, name: str, df: pd.DataFrame) -> None:
        self.helper.saveDataFrameAsParameterWithStepIndexAndParamName(self.step, name, df)

    def _lookup_order(self, aliases: dict) -> list[tuple[int, str]]:
        """This step's names first, then earlier steps' names; skipped earlier steps are ignored."""
        order = []
        for step in sorted((s for s in aliases if s <= self.step), reverse=True):
            if step != self.step and self.is_skipped(step):
                continue
            order.extend((step, name) for name in aliases[step])
        return order

    def _first_dataset(self, aliases: dict) -> tuple[str, str] | None:
        """(path, parameter name) of the first dataset found."""
        for step, name in self._lookup_order(aliases):
            path = self.dataset_path(name, step)
            if path:
                return path, name
        return None

    # ---- shared datasets -----------------------------------------------------------
    def faults(self) -> pd.DataFrame:
        """The step 1 fault table with string FaultIDs; an empty table with FAULT_COLUMNS when absent."""
        found = self._first_dataset(_FAULT_ALIASES)
        if found is None:
            return pd.DataFrame(columns=FAULT_COLUMNS)
        return pd.read_csv(found[0], dtype={"FaultID": str})

    def require_faults(self, analysis: str) -> pd.DataFrame:
        """:meth:`faults`, raising a user-facing error when there are none."""
        faults = self.faults()
        if faults.empty:
            raise ValueError(
                f"A fault dataset is required to run {analysis}. Skip this step for injection-pressure-only runs."
            )
        return faults

    def injection(self) -> tuple[pd.DataFrame, str]:
        """(injection table, data type) from the first injection dataset found."""
        found = self._first_dataset(_INJECTION_ALIASES)
        if found is None:
            raise ValueError("No injection wells dataset provided.")
        path, name = found
        data_type = injection_data_type(name)
        return load_injection_wells(path, data_type), data_type

    def deterministic_geomechanics(self) -> pd.DataFrame:
        """Step 2 per-fault results with string FaultIDs; empty when step 2 was skipped or it's absent."""
        if self.is_skipped(DET_GEOMECHANICS):
            return pd.DataFrame()
        path = self.dataset_path("det_geomechanics_results", DET_GEOMECHANICS)
        return pd.read_csv(path, dtype={"FaultID": str, "ID": str}) if path else pd.DataFrame()

    def geomechanics_cdf(self) -> pd.DataFrame | None:
        """The step 3 geomechanics CDF with string IDs, or None when step 3 was skipped or it's absent."""
        if self.is_skipped(PROB_GEOMECHANICS):
            return None
        found = self._first_dataset(_GEOMECHANICS_CDF_ALIASES)
        if found is None:
            return None
        df = pd.read_csv(found[0], dtype={"ID": str})
        return df if is_geomechanics_cdf(df) else None

    def external_hydrology(self) -> pd.DataFrame | None:
        """The step 1 external hydrologic model, or None when external mode is off."""
        return load_external_hydrology_from_step1(self.helper, LOAD_INPUTS)

    # ---- shared parameters ---------------------------------------------------------
    def requested_year_range(self) -> tuple[int | None, int | None]:
        """This step's (min, max) years of interest as entered, not yet clamped; None when blank.

        ``InjectionScenario.window`` turns a blank end into the edge of the injection window.
        A blank year never falls back to another step's years.
        """
        return tuple(_optional_year(self.param(name)) for name in _YEAR_RANGE_PARAMS[self.step])

    def stress_inputs(self) -> dict:
        """Step 2 stress inputs, keyed by portal parameter name."""
        return {name: self.param(name, DET_GEOMECHANICS) for name in _STRESS_INPUT_NAMES}

    def stress_model_type(self) -> str:
        """The stress model variant step 2 recorded."""
        return str(self.param("stress_model_type", DET_GEOMECHANICS) or "gradients")

    def stress_setup(self) -> tuple[dict, str] | None:
        """(stress inputs, model type) for geomechanics overlays in later steps.

        None when step 2 was skipped or its inputs are incomplete for the model type.
        """
        if self.is_skipped(DET_GEOMECHANICS):
            return None
        inputs, model_type = self.stress_inputs(), self.stress_model_type()
        required = ["reference_depth", "vertical_stress", "pore_pressure", "max_stress_azimuth", "friction_coefficient"]
        required += (["min_horizontal_stress", "max_horizontal_stress"]
                     if model_type in ("gradients", "all_gradients") else ["aphi_value"])
        if any(inputs.get(name) is None for name in required):
            return None
        return inputs, model_type

    def aquifer(self) -> AquiferInputs:
        def value(name):
            raw = self.param(name, DET_HYDROLOGY)
            if raw is None:
                raise ValueError(f"Hydrology parameter '{name}' is missing.")
            return float(raw)

        return AquiferInputs(
            thickness_ft=value("aquifer_thickness_ft"),
            porosity=value("porosity"),
            permeability_md=value("permeability_md"),
            fluid_density=value("fluid_density"),
            dynamic_viscosity=value("dynamic_viscosity"),
            fluid_compressibility=value("fluid_compressibility"),
            rock_compressibility=value("rock_compressibility"),
        )

    def hydrology_params(self) -> HydrologyParams:
        """Step 4 aquifer parameters with step 5 uncertainties and Monte Carlo iterations."""
        aquifer = self.aquifer()

        def uncertainty(name):
            value = self.param(name, PROB_HYDROLOGY)
            return float(value) if value is not None else 0.0

        return HydrologyParams(
            aquifer_thickness=aquifer.thickness_ft,
            porosity=aquifer.porosity,
            permeability=aquifer.permeability_md,
            fluid_density=aquifer.fluid_density,
            dynamic_viscosity=aquifer.dynamic_viscosity,
            fluid_compressibility=aquifer.fluid_compressibility,
            rock_compressibility=aquifer.rock_compressibility,
            plus_minus={key: uncertainty(name) for key, name in _HYDROLOGY_UNCERTAINTY_NAMES.items()},
            n_iterations=int(self.param("hydro_mc_iterations", PROB_HYDROLOGY) or 750),
        )

    def model_run(self) -> int:
        """1 when step 5 ran probabilistic hydrology, 0 for deterministic (or when step 5 was skipped)."""
        if self.is_skipped(PROB_HYDROLOGY):
            return 0
        value = self.param("model_run_summary")
        if value is None:
            value = self.param("model_run", PROB_HYDROLOGY)
        return 1 if value is None else int(value)

    def extrapolate_injection_rates(self, data_type: str) -> bool:
        """The monthly-data "extrapolate injection rates" flag: this step, then step 4, then step 1.

        Only monthly_fsp data uses it, and it never defaults to true.
        """
        if data_type != "monthly_fsp":
            return False
        for step in dict.fromkeys((self.step, DET_HYDROLOGY, LOAD_INPUTS)):
            value = self.param("extrapolate_injection_rates", step)
            if value is not None:
                return coerce_extrapolate_injection_rates(value)
        return False


def run_step(step: int, body, scratch_path: str | None = None) -> None:
    """Run ``body(FspRun)`` as portal step ``step`` and write results.json.

    ``body`` returns normally for success (including early, partial-output exits) and
    raises to fail the step: the exception text becomes the step's one user-visible
    error, success is set to False and the process exits with status 1.
    """
    helper = TexNetWebToolLaunchHelper(scratch_path if scratch_path is not None else sys.argv[1])
    try:
        body(FspRun(helper, step))
    except Exception as exc:
        helper.addMessageWithStepIndex(step, str(exc), ERROR)
        helper.setSuccessForStepIndex(step, False)
        helper.writeResultsFile()
        sys.exit(1)
    helper.setSuccessForStepIndex(step, True)
    helper.writeResultsFile()

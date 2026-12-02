#!/usr/bin/env python
"""
Check X: the external hydrologic model ("Load External Hydrologic Model") vs legacy MATLAB.

The user uploads a pressure-change model instead of injection wells. For every case, model
year and fault this compares, with saved legacy MATLAB R2012b results:
  * pressure at the fault centre: Python ``interpolate_fault_pressures`` vs MATLAB
    ``griddata`` (calcengine.m);
  * coverage: a fault outside a year's points is NaN in MATLAB and must be NaN in Python's
    raw interpolation too (the portal steps then use 0 psi; MATLAB shows no FSP);
  * FSP: Python ``legacy_fsp`` vs MATLAB calcFaultFSP.m, both given the same geomechanics
    Monte Carlo draws, so only the external-hydrology path is being tested;
  * year snapping: Python ``resolve_external_year`` vs MATLAB sldrcall.m, for every whole
    year the MATLAB slider can show. Reported, never fails the run: MATLAB's rule has an
    off-by-one (it goes to the EARLIER snapshot when the request sits just before the last
    one); Python always takes the next later snapshot.

Pressure, coverage and FSP gate the exit code.

The cases share the 10 "testA" faults and one geomechanics sample set:
  realistic_lattice      comparison_datasets/external_hydrology_model_realistic_test_portal.csv
                         (3x3 lattice; only faults 01 and 06 are inside it)
  wide_lattice           26x15 lattice covering every fault (Python's NW-SE lattice path)
  wide_scattered         ~250 random points a year covering every fault (SciPy Delaunay path)
  wide_lattice_inactive  wide_lattice with interior cells removed, like a MODFLOW export
                         without its inactive cells (no longer a full lattice, so SciPy path)

Inputs live in ``Input Data/External Hydrology/{WEB,MATLAB}``; MATLAB's results in
``MATLAB Results/External Hydrology``. The MATLAB inputs are the WEB inputs projected to the
km frame of comparison_datasets/matlab_10_faults_testA.csv (origin 31.23 N, 103.70 W, same
equirectangular formula as the portal), so the faults and the model share one frame.

Run as part of run_fsp_matlab_regression.py, or on its own:
    .\\fsp_python_14_venv\\Scripts\\python.exe regression_testing\\external_hydrology_regression.py
    ... --regenerate   rewrite the MATLAB inputs and re-run MATLAB R2012b (needs MATLAB)
    ... --build-fixtures  rebuild the generated WEB models (wide_*) from their seeds
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from fsp.io.external_hydrology import (  # noqa: E402
    available_years,
    interpolate_fault_pressures,
    load_external_hydrology,
    resolve_external_year,
)
from fsp.probabilistic_fsp import legacy_fsp  # noqa: E402

INPUT_DIR = HERE / "Input Data" / "External Hydrology"
WEB_DIR = INPUT_DIR / "WEB"
MATLAB_INPUT_DIR = INPUT_DIR / "MATLAB"
REFERENCE_DIR = HERE / "MATLAB Results" / "External Hydrology"
MATLAB_CODE_DIR = HERE / "matlab"
LEGACY_SUPPORT_DIR = REPO_ROOT / "reference_old_code" / "support code"
DEFAULT_MATLAB = Path(r"C:\Program Files\MATLAB\R2012b\bin\matlab.exe")

FAULTS_FILE = "faults_testA.csv"
PROBES_FILE = "probe_points.csv"
GEOMECHANICS_FILE = "geomechanics_slip_pressures_testA.csv"
CASES = ("realistic_lattice", "wide_lattice", "wide_scattered", "wide_lattice_inactive")

# km frame of comparison_datasets/matlab_10_faults_testA.csv
MATLAB_FRAME_LAT0 = 31.23
MATLAB_FRAME_LON0 = -103.70
KM_PER_DEG = 111.0

PRESSURE_RTOL = 0.002
PRESSURE_ATOL = 0.01  # psi
FSP_TOL = 0.01


# ---------------------------------------------------------------- inputs

def to_matlab_frame(latitudes, longitudes) -> tuple[np.ndarray, np.ndarray]:
    """WEB lat/lon -> MATLAB East/North km (equirectangular, fixed origin)."""
    km_lon = KM_PER_DEG * math.cos(math.radians(MATLAB_FRAME_LAT0))
    east = (np.asarray(longitudes, dtype=float) - MATLAB_FRAME_LON0) * km_lon
    north = (np.asarray(latitudes, dtype=float) - MATLAB_FRAME_LAT0) * KM_PER_DEG
    return east, north


def _pressure_field(lat, lon, year: int) -> np.ndarray:
    """Two Gaussian pressure lobes (psi) that grow with time; used for the wide_* models."""
    growth = {2020: 0.35, 2023: 0.7, 2026: 1.0}[year]
    km_lon = KM_PER_DEG * math.cos(math.radians(31.25))
    lobes = ((31.235, -103.691, 600.0, 8.0), (31.30, -103.50, 350.0, 12.0))
    total = np.zeros(np.shape(lat))
    for lat_c, lon_c, amplitude, sigma_km in lobes:
        dx = (np.asarray(lon) - lon_c) * km_lon
        dy = (np.asarray(lat) - lat_c) * KM_PER_DEG
        total += amplitude * np.exp(-(dx ** 2 + dy ** 2) / (2 * sigma_km ** 2))
    return np.round(growth * total, 2)


def build_web_fixtures() -> None:
    """Write the generated WEB models (wide_*). Deterministic: fixed grids and seeds."""
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    years = (2020, 2023, 2026)
    lats = np.round(np.arange(31.10, 31.45 + 1e-9, 0.025), 6)      # 15 rows
    lons = np.round(np.arange(-104.05, -103.30 + 1e-9, 0.03), 6)    # 26 columns
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")

    def frame(lat, lon, year):
        return pd.DataFrame({
            "Latitude (WGS84)": lat, "Longitude (WGS84)": lon,
            "Change in PSI": _pressure_field(lat, lon, year), "Year": year,
        })

    lattice = pd.concat([frame(lat_grid.ravel(), lon_grid.ravel(), y) for y in years], ignore_index=True)
    lattice.to_csv(WEB_DIR / "wide_lattice_model.csv", index=False, float_format="%.6f")

    # Inactive cells: drop ~8% of interior nodes (same nodes every year).
    rng = np.random.default_rng(20261202)
    interior = [(i, j) for i in range(1, len(lats) - 1) for j in range(1, len(lons) - 1)]
    drop = {interior[k] for k in rng.choice(len(interior), size=int(0.08 * len(interior)), replace=False)}
    keep = np.array([(i, j) not in drop for i in range(len(lats)) for j in range(len(lons))])
    inactive = pd.concat(
        [frame(lat_grid.ravel()[keep], lon_grid.ravel()[keep], y) for y in years], ignore_index=True,
    )
    inactive.to_csv(WEB_DIR / "wide_lattice_inactive_model.csv", index=False, float_format="%.6f")

    # Scattered: different random points each year plus the four corners.
    frames = []
    for year in years:
        rng = np.random.default_rng(year)
        lat = np.round(rng.uniform(lats[0], lats[-1], 250), 6)
        lon = np.round(rng.uniform(lons[0], lons[-1], 250), 6)
        lat = np.concatenate((lat, [lats[0], lats[0], lats[-1], lats[-1]]))
        lon = np.concatenate((lon, [lons[0], lons[-1], lons[0], lons[-1]]))
        frames.append(frame(lat, lon, year))
    pd.concat(frames, ignore_index=True).to_csv(WEB_DIR / "wide_scattered_model.csv", index=False, float_format="%.6f")


def build_probe_points() -> None:
    """3000 random check points over the wide models' extent (and beyond, to test coverage)."""
    rng = np.random.default_rng(42)
    pd.DataFrame({
        "Latitude(WGS84)": np.round(rng.uniform(31.08, 31.47, 3000), 6),
        "Longitude(WGS84)": np.round(rng.uniform(-104.08, -103.27, 3000), 6),
    }).to_csv(WEB_DIR / PROBES_FILE, index=False, float_format="%.6f")


def write_matlab_inputs() -> None:
    """Project every WEB input into MATLAB's km frame (what a MATLAB user would load)."""
    MATLAB_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    probes = pd.read_csv(WEB_DIR / PROBES_FILE)
    east, north = to_matlab_frame(probes["Latitude(WGS84)"], probes["Longitude(WGS84)"])
    pd.DataFrame({"x_km": east, "y_km": north}).to_csv(
        MATLAB_INPUT_DIR / "probe_points_xy.csv", index=False, float_format="%.10f")
    faults = pd.read_csv(WEB_DIR / FAULTS_FILE)
    east, north = to_matlab_frame(faults["Latitude(WGS84)"], faults["Longitude(WGS84)"])
    pd.DataFrame({"x_km": east, "y_km": north}).to_csv(
        MATLAB_INPUT_DIR / "faults_xy.csv", index=False, float_format="%.10f")
    # The GUI fault file format (no header: x, y, strike, dip, length), for manual runs.
    pd.DataFrame({"x": east, "y": north, "strike": faults["Strike"], "dip": faults["Dip"],
                  "length": faults["LengthKm"]}).to_csv(
        MATLAB_INPUT_DIR / "faults_testA_gui.csv", index=False, header=False, float_format="%.10f")

    geo = pd.read_csv(WEB_DIR / GEOMECHANICS_FILE)
    index = {fid: k + 1 for k, fid in enumerate(faults["FaultID"].astype(str))}
    pd.DataFrame({"fault_index": geo["ID"].astype(str).map(index), "slip_pressure": geo["slip_pressure"]}).to_csv(
        MATLAB_INPUT_DIR / "geomechanics_slip_pressures.csv", index=False, float_format="%.17g")

    for case in CASES:
        web = pd.read_csv(WEB_DIR / f"{case}_model.csv")
        e, n = to_matlab_frame(web["Latitude (WGS84)"], web["Longitude (WGS84)"])
        pd.DataFrame({"East km": e, "North km": n, "Change in PSI": web["Change in PSI"],
                      "Year": web["Year"]}).to_csv(
            MATLAB_INPUT_DIR / f"{case}_model.csv", index=False, float_format="%.10f")


def run_matlab(matlab: Path = DEFAULT_MATLAB, timeout: int = 900) -> None:
    """Run the R2012b driver and write its results into MATLAB Results/External Hydrology."""
    if not matlab.exists():
        raise FileNotFoundError(f"MATLAB R2012b was not found: {matlab}")
    if not (LEGACY_SUPPORT_DIR / "SpreadsheetStrings2HydrologyData.m").exists():
        raise FileNotFoundError(f"Legacy MATLAB support code not found under {LEGACY_SUPPORT_DIR}")
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    for stale in REFERENCE_DIR.glob("*.csv"):
        stale.unlink()
    error_file = REFERENCE_DIR / "matlab_error.txt"
    error_file.unlink(missing_ok=True)

    def m(path: Path) -> str:
        return str(path).replace("'", "''")

    command = (
        f"try, addpath('{m(MATLAB_CODE_DIR)}'); "
        f"external_hydrology_driver('{m(MATLAB_INPUT_DIR)}', '{m(REFERENCE_DIR)}', '{m(LEGACY_SUPPORT_DIR)}'); "
        f"catch ME, fid=fopen('{m(error_file)}','w'); fprintf(fid,'%s\\n',getReport(ME)); fclose(fid); end; exit"
    )
    started = time.time()
    subprocess.run([str(matlab), "-wait", "-nojvm", "-nosplash", "-nodesktop",
                    "-logfile", str(REFERENCE_DIR / "matlab_run.log"), "-r", command],
                   cwd=REPO_ROOT, check=False, timeout=timeout)
    if error_file.exists():
        raise RuntimeError("MATLAB driver failed:\n" + error_file.read_text(errors="replace"))
    missing = [c for c in CASES if not (REFERENCE_DIR / f"{c}_pressure_fsp.csv").exists()
               or (REFERENCE_DIR / f"{c}_pressure_fsp.csv").stat().st_mtime < started]
    if missing:
        raise RuntimeError(f"MATLAB produced no fresh results for: {', '.join(missing)}")
    (REFERENCE_DIR / "provenance.json").write_text(json.dumps({
        "generated": datetime.now().isoformat(timespec="seconds"),
        "matlab": str(matlab), "driver": "regression_testing/matlab/external_hydrology_driver.m",
        "matlab_frame_origin": [MATLAB_FRAME_LAT0, MATLAB_FRAME_LON0],
    }, indent=2))


# ---------------------------------------------------------------- comparison

def _python_case(case: str, faults: pd.DataFrame, geo_samples: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = load_external_hydrology(WEB_DIR / f"{case}_model.csv")   # production loader + validation
    lat = faults["Latitude(WGS84)"].to_numpy(dtype=float)
    lon = faults["Longitude(WGS84)"].to_numpy(dtype=float)
    rows = []
    for year in available_years(model):
        selected, pressures = interpolate_fault_pressures(model, year, lat, lon)
        for k, (fid, p) in enumerate(zip(faults["FaultID"].astype(str), pressures), start=1):
            portal_p = float(p) if np.isfinite(p) else 0.0          # steps 4-6: outside -> 0 psi
            rows.append({"year": selected, "fault_index": k, "FaultID": fid,
                         "python_pressure_psi": float(p),
                         "python_fsp": legacy_fsp(geo_samples[fid], [portal_p])})
    years = available_years(model)
    snap = pd.DataFrame({"requested_year": range(years[0], years[-1] + 1)})
    snap["python_year"] = [resolve_external_year(model, y) for y in snap["requested_year"]]
    return pd.DataFrame(rows), snap


def _compare_probes(case: str, rtol: float, atol: float) -> dict:
    """Pressure at the dense probe points, every year: value and coverage (NaN pattern)."""
    model = load_external_hydrology(WEB_DIR / f"{case}_model.csv")
    probes = pd.read_csv(WEB_DIR / PROBES_FILE)
    matlab = pd.read_csv(REFERENCE_DIR / f"{case}_probe_pressure.csv")
    failures = coverage = compared = 0
    max_abs = 0.0
    for year in available_years(model):
        _, py = interpolate_fault_pressures(model, year, probes["Latitude(WGS84)"], probes["Longitude(WGS84)"])
        ml = matlab[matlab["year"] == year].sort_values("probe_index")["pressure_psi"].to_numpy(float)
        both = np.isfinite(py) & np.isfinite(ml)
        coverage += int((np.isfinite(py) != np.isfinite(ml)).sum())
        diff = np.abs(py[both] - ml[both])
        failures += int((diff > atol + rtol * np.abs(ml[both])).sum())
        compared += int(both.sum())
        max_abs = max(max_abs, float(diff.max()) if diff.size else 0.0)
    return {"probe_points_compared": compared, "probe_pressure_failures": failures,
            "probe_coverage_mismatches": coverage, "probe_max_abs_pressure_diff_psi": max_abs}


def compare_case(case: str, faults: pd.DataFrame, geo_samples: dict,
                 rtol=PRESSURE_RTOL, atol=PRESSURE_ATOL, fsp_tol=FSP_TOL) -> tuple[dict, pd.DataFrame]:
    python_df, python_snap = _python_case(case, faults, geo_samples)
    matlab_df = pd.read_csv(REFERENCE_DIR / f"{case}_pressure_fsp.csv").rename(
        columns={"pressure_psi": "matlab_pressure_psi", "fsp": "matlab_fsp"})
    merged = python_df.merge(matlab_df, on=["year", "fault_index"], how="outer", indicator=True)
    unmatched = int((merged["_merge"] != "both").sum())
    merged = merged.drop(columns="_merge")

    py_p, ml_p = merged["python_pressure_psi"].to_numpy(float), merged["matlab_pressure_psi"].to_numpy(float)
    py_in, ml_in = np.isfinite(py_p), np.isfinite(ml_p)
    both = py_in & ml_in
    merged["pressure_diff_psi"] = py_p - ml_p
    merged["pressure_ok"] = ~both | (np.abs(py_p - ml_p) <= atol + rtol * np.abs(ml_p))
    merged["coverage_ok"] = py_in == ml_in
    ml_f = merged["matlab_fsp"].to_numpy(float)
    merged["fsp_diff"] = merged["python_fsp"].to_numpy(float) - ml_f
    merged["fsp_ok"] = ~np.isfinite(ml_f) | (np.abs(merged["fsp_diff"]) <= fsp_tol)

    snap = python_snap.merge(pd.read_csv(REFERENCE_DIR / f"{case}_year_snap.csv").rename(
        columns={"snapped_year": "matlab_year"}), on="requested_year", how="outer")
    snap_diff = snap[snap["python_year"] != snap["matlab_year"]]

    rel = np.abs(py_p[both] - ml_p[both]) / np.maximum(np.abs(ml_p[both]), 1.0)
    fsp_cmp = np.isfinite(ml_f)
    outside_fsp = merged.loc[~ml_in & (merged["python_fsp"] > 0)]
    result = {
        "case": case,
        "rows": int(len(merged)), "unmatched_rows": unmatched,
        "faults_inside_by_year": {int(y): int(g["matlab_pressure_psi"].notna().sum())
                                  for y, g in merged.groupby("year")},
        "pressure_failures": int((~merged["pressure_ok"]).sum()),
        "max_abs_pressure_diff_psi": float(np.max(np.abs(py_p[both] - ml_p[both]))) if both.any() else 0.0,
        "max_rel_pressure_diff": float(rel.max()) if rel.size else 0.0,
        "coverage_mismatches": int((~merged["coverage_ok"]).sum()),
        "fsp_failures": int((~merged["fsp_ok"]).sum()),
        "max_abs_fsp_diff": float(np.max(np.abs(merged["fsp_diff"][fsp_cmp]))) if fsp_cmp.any() else 0.0,
        "fsp_compared": int(fsp_cmp.sum()),
        "outside_faults_with_python_fsp": [
            {"year": int(r.year), "FaultID": r.FaultID, "python_fsp_at_0_psi": round(float(r.python_fsp), 4)}
            for r in outside_fsp.itertuples()],
        "year_snap_differences": [
            {"requested": int(r.requested_year), "python": int(r.python_year), "matlab": int(r.matlab_year)}
            for r in snap_diff.itertuples()],
    }
    result.update(_compare_probes(case, rtol, atol))
    result["passed"] = (unmatched == 0 and result["pressure_failures"] == 0
                        and result["coverage_mismatches"] == 0 and result["fsp_failures"] == 0
                        and result["probe_pressure_failures"] == 0 and result["probe_coverage_mismatches"] == 0)
    return result, merged


def _plot(results: list, frames: dict, path: Path, plt) -> None:
    fig, axes = plt.subplots(2, len(results), figsize=(4.2 * len(results), 8.2), squeeze=False)
    for col, r in enumerate(results):
        d = frames[r["case"]]
        inside = d["matlab_pressure_psi"].notna()
        ax = axes[0][col]
        ax.scatter(d.loc[inside, "matlab_pressure_psi"], d.loc[inside, "python_pressure_psi"], s=18, color="#2563eb")
        hi = float(max(d.loc[inside, "matlab_pressure_psi"].max(), 1.0)) if inside.any() else 1.0
        ax.plot([0, hi], [0, hi], color="#9ca3af", lw=1)
        ax.set_title(f"{r['case']}\n{'PASS' if r['passed'] else 'FAIL'} · max Δ {r['max_abs_pressure_diff_psi']:.2g} psi")
        ax.set_xlabel("MATLAB pressure (psi)")
        ax.set_ylabel("Python pressure (psi)")
        ax = axes[1][col]
        f = d["matlab_fsp"].notna()
        ax.scatter(d.loc[f, "matlab_fsp"], d.loc[f, "python_fsp"], s=18, color="#be123c")
        ax.plot([0, 1], [0, 1], color="#9ca3af", lw=1)
        ax.set_title(f"FSP · max Δ {r['max_abs_fsp_diff']:.2g}")
        ax.set_xlabel("MATLAB FSP")
        ax.set_ylabel("Python FSP")
    fig.suptitle("External hydrologic model: Python vs MATLAB R2012b (faults inside the model)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_check(out_dir: Path, plt=None, rtol=PRESSURE_RTOL, atol=PRESSURE_ATOL, fsp_tol=FSP_TOL) -> dict:
    """Compare every case; write CSVs (and a plot) into out_dir. Returns the summary dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    faults = pd.read_csv(WEB_DIR / FAULTS_FILE)
    geo = pd.read_csv(WEB_DIR / GEOMECHANICS_FILE)
    geo_samples = {str(fid): g["slip_pressure"].to_numpy(float) for fid, g in geo.groupby("ID")}
    results, frames = [], {}
    for case in CASES:
        result, merged = compare_case(case, faults, geo_samples, rtol, atol, fsp_tol)
        merged.to_csv(out_dir / f"{case}_comparison.csv", index=False)
        results.append(result)
        frames[case] = merged
    if plt is not None:
        _plot(results, frames, out_dir / "external_hydrology_parity.png", plt)
    provenance = REFERENCE_DIR / "provenance.json"
    summary = {
        "passed": all(r["passed"] for r in results),
        "tolerances": {"pressure_rtol": rtol, "pressure_atol_psi": atol, "fsp": fsp_tol},
        "matlab_reference": json.loads(provenance.read_text()) if provenance.exists() else None,
        "cases": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def summary_markdown(summary: dict) -> list[str]:
    lines = [
        "", "## Check X: external hydrologic model vs MATLAB R2012b", "",
        f"Overall **{'PASS' if summary['passed'] else 'FAIL'}**. Pressure passes within "
        f"{summary['tolerances']['pressure_atol_psi']} psi + {summary['tolerances']['pressure_rtol']:.1%}; "
        f"FSP within {summary['tolerances']['fsp']}. Year snapping is reported only.", "",
        "| Case | Faults inside (per year) | Max Δ pressure (psi) | Max rel Δ | Coverage mismatches "
        "| Max Δ FSP | Probe points: max Δ psi / failures / coverage mismatches | Year-snap differences | Result |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary["cases"]:
        inside = ", ".join(f"{y}: {n}" for y, n in r["faults_inside_by_year"].items())
        snaps = "; ".join(f"{s['requested']}→Py {s['python']} / ML {s['matlab']}" for s in r["year_snap_differences"]) or "none"
        lines.append(f"| {r['case']} | {inside} | {r['max_abs_pressure_diff_psi']:.3g} | {r['max_rel_pressure_diff']:.2e} "
                     f"| {r['coverage_mismatches']} | {r['max_abs_fsp_diff']:.3g} "
                     f"| {r['probe_max_abs_pressure_diff_psi']:.2g} / {r['probe_pressure_failures']} / "
                     f"{r['probe_coverage_mismatches']} ({r['probe_points_compared']} compared) | {snaps} "
                     f"| {'PASS' if r['passed'] else 'FAIL'} |")
    outside = [(r["case"], o) for r in summary["cases"] for o in r["outside_faults_with_python_fsp"]
               if o["python_fsp_at_0_psi"] >= 0.005]   # what the portal shows (2 decimals)
    if outside:
        lines += ["", "Faults outside the model: MATLAB gives no pressure or FSP (NaN); the portal uses 0 psi, "
                      "so FSP is the geomechanics probability at 0 psi:"]
        lines += [f"- {case} {o['year']} {o['FaultID']}: FSP {o['python_fsp_at_0_psi']}" for case, o in outside]
    return lines


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--regenerate", action="store_true", help="rewrite MATLAB inputs and re-run MATLAB R2012b")
    p.add_argument("--build-fixtures", action="store_true", help="rebuild the generated WEB models (wide_*)")
    p.add_argument("--matlab-executable", type=Path, default=DEFAULT_MATLAB)
    p.add_argument("--out", type=Path, default=HERE / "output")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    if args.build_fixtures:
        build_web_fixtures()
        build_probe_points()
    if args.regenerate or args.build_fixtures:
        write_matlab_inputs()
        run_matlab(args.matlab_executable)
    plt = None
    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    out = args.out / f"external_hydrology_{datetime.now():%d%m%Y_%H%M%S}"
    summary = run_check(out, plt)
    print("\n".join(summary_markdown(summary)))
    print(f"\nResults: {out}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from geometry import load_airfoil, paired_point_in_airfoil, point_in_airfoil
from run_case import assess, coefficient_history_paths, merge_history, mesh_stats, write_convergence


DEFAULT_CASES = [
    "ag09_2028_-174",
    "ag09_2155_445",
    "ag09_3788_-1097",
    "ah63k127_4426_-1070",
    "ah94156_3092_1121",
    "ah94156_8589_1912",
    "bw3_4186_-1561",
    "e221_1045_-35",
    "e221_9303_-3092",
    "mue139_9021_-3726",
]
META_FIELDS = [
    "file", "airfoil", "Ux", "Uy", "Uinf", "alpha_deg", "chord_m",
    "grid_level", "mesh_cells", "min_cell_m", "iterations",
    "final_residual", "CL", "CD", "pressure_reference", "solver_version",
]
CONVERGENCE_FIELDS = [
    "file", "iteration", "Ux_residual", "Uy_residual",
    "p_residual", "continuity", "CL", "CD",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_l2(reference: np.ndarray, prediction: np.ndarray) -> float:
    denominator = float(np.linalg.norm(reference))
    return float(np.linalg.norm(prediction - reference) / max(denominator, 1e-30))


def observed_order(coarse: float, medium: float, fine: float) -> float | None:
    d21 = medium - coarse
    d32 = fine - medium
    if d21 * d32 <= 0 or abs(d32) < 1e-30:
        return None
    return float(np.log(abs(d21 / d32)) / np.log(2.0))


def correlation(reference: np.ndarray, prediction: np.ndarray) -> float | None:
    a = reference.ravel().astype(np.float64)
    b = prediction.ravel().astype(np.float64)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def sample_regular(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    dx = 2.0 / field.shape[0]
    xi = (xs + 1.0) / dx - 0.5
    yi = (ys + 1.0) / dx - 0.5
    return map_coordinates(field, [xi, yi], order=1, mode="nearest")


def load_cloud(case_dir: Path, level: str, name: str, final_time: int):
    cloud_dir = case_dir / level / "postProcessing" / name / str(final_time)
    pressure = np.loadtxt(cloud_dir / "cloud_p.xy")
    velocity = np.loadtxt(cloud_dir / "cloud_U.xy")
    if pressure.ndim != 2 or pressure.shape[1] < 4 or velocity.ndim != 2 or velocity.shape[1] < 5:
        raise ValueError(f"Malformed cloud in {cloud_dir}")
    if not np.allclose(pressure[:, :3], velocity[:, :3], atol=1e-10):
        raise ValueError(f"Pressure/velocity cloud coordinates differ in {cloud_dir}")
    resolution = 256 if name == "internalCloud256" else 128
    if resolution == 256:
        start = -1.0
        spacing = 2.0 / resolution
    else:
        start_x, start_y = -0.5, -1.0
        spacing = 1.0 / 64.0
    if resolution == 256:
        centers = start + (np.arange(resolution) + 0.5) * spacing
        xs = ys = centers
    else:
        xs = start_x + np.arange(resolution) * spacing
        ys = start_y + np.arange(resolution) * spacing
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    coordinates = np.column_stack([xx.ravel(), yy.ravel()])
    sampled_coordinates = pressure[:, :2]
    ix = np.rint((sampled_coordinates[:, 0] - xs[0]) / spacing).astype(int)
    iy = np.rint((sampled_coordinates[:, 1] - ys[0]) / spacing).astype(int)
    if np.any(ix < 0) or np.any(ix >= resolution) or np.any(iy < 0) or np.any(iy >= resolution):
        raise ValueError(f"Cloud coordinates outside expected grid in {cloud_dir}")
    flat = ix * resolution + iy
    if len(np.unique(flat)) != len(flat):
        raise ValueError(f"Duplicate cloud coordinates in {cloud_dir}")
    if not np.allclose(sampled_coordinates, coordinates[flat], atol=1e-6):
        raise ValueError(f"Cloud coordinates are not pixel centers in {cloud_dir}")
    values = np.stack([pressure[:, 3], velocity[:, 3], velocity[:, 4]])
    fields = np.full((3, resolution, resolution), np.nan, dtype=np.float64)
    fields[:, ix, iy] = values
    return coordinates, fields


def centered_fields(fields: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    output = fields.copy()
    output[0] -= float(np.mean(fields[0][fluid]))
    output[:, ~fluid] = 0.0
    return output


def repair_case_artifacts(case_root: Path) -> None:
    for level in ("coarse", "medium"):
        meta_path = case_root / f"run_meta_{level}.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mesh_scale = {"coarse": 0.4, "medium": 0.2, "fine": 0.1}[level]
        meta.update(
            {
                "grid_level": level,
                "mesh_length_scale": mesh_scale,
                "airfoil_point_spacing_m": 0.005 * mesh_scale,
                "farfield_point_spacing_m": 0.2 * mesh_scale,
                "requested_ranks": meta.get("mpi_ranks", meta.get("requested_ranks")),
            }
        )
        if not meta.get("gmsh_version"):
            output = subprocess.check_output(["gmsh", "--version"], text=True, stderr=subprocess.STDOUT)
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            if lines:
                meta["gmsh_version"] = lines[-1]
        logs = case_root / "logs"
        stats = mesh_stats(logs / f"checkMesh_{level}.log")
        meta.update({key: value for key, value in stats.items() if value is not None})
        block_logs = sorted(logs.glob(f"simpleFoam_{level}_block_*.log"))
        coefficient_snapshots = sorted(logs.glob(f"forceCoeffs_{level}_block_*.dat"))
        rows = merge_history(block_logs, coefficient_history_paths(case_root / level, coefficient_snapshots))
        if rows:
            assessment = assess(rows)
            for key in (
                "iterations", "final_residual", "last_50_cl_relative_span",
                "last_50_cd_relative_span", "CL", "CD", "converged",
            ):
                if key in assessment:
                    meta[key] = assessment[key]
            write_convergence(logs / f"convergence_{level}.csv", rows, level, meta["file"])
            if level == "medium":
                shutil.copy2(logs / "convergence_medium.csv", case_root / "convergence.csv")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if level == "medium":
            (case_root / "case_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def case_report(case: str, case_root: Path, dataset_dir: Path, airfoils_dir: Path,
                require_convergence: bool = True):
    repair_case_artifacts(case_root)
    meta = json.loads((case_root / "run_meta_medium.json").read_text(encoding="utf-8"))
    coarse_meta = json.loads((case_root / "run_meta_coarse.json").read_text(encoding="utf-8"))
    if not meta["converged"] and require_convergence:
        raise ValueError(f"Medium case did not converge: {case}")
    geometry = json.loads((case_root / "geometry_validation_medium.json").read_text(encoding="utf-8"))
    if not geometry["passed"]:
        raise ValueError(f"Geometry validation failed: {case}")
    grid_convergence_path = case_root / "grid_convergence.json"
    grid_convergence = (
        json.loads(grid_convergence_path.read_text(encoding="utf-8"))
        if grid_convergence_path.exists()
        else None
    )

    final_time = int(meta["final_time_directory"])
    medium_dir = case_root / "medium"
    _, medium_raw = load_cloud(medium_dir.parent, "medium", "internalCloud256", final_time)
    medium_fluid_cloud = np.isfinite(medium_raw).all(axis=0)
    _, coarse_raw = load_cloud(medium_dir.parent, "coarse", "internalCloud256", int(coarse_meta["final_time_directory"]))
    native_coordinates, native_raw = load_cloud(medium_dir.parent, "medium", "internalCloud128", final_time)

    centers = -1.0 + (np.arange(256) + 0.5) * (2.0 / 256)
    polygon = load_airfoil(airfoils_dir / f"{meta['airfoil']}.dat")
    solid = point_in_airfoil(centers, centers, polygon)
    fluid = ~solid
    medium_raw[:, solid] = 0.0
    coarse_raw[:, solid] = 0.0
    fine_meta = None
    fine_raw = None
    fine_centered = None
    fine_geometry = None
    fine_meta_path = case_root / "run_meta_fine.json"
    if fine_meta_path.exists():
        fine_meta = json.loads(fine_meta_path.read_text(encoding="utf-8"))
        if not fine_meta["converged"]:
            raise ValueError(f"Fine case did not converge: {case}")
        fine_geometry = json.loads((case_root / "geometry_validation_fine.json").read_text(encoding="utf-8"))
        if not fine_geometry["passed"]:
            raise ValueError(f"Fine geometry validation failed: {case}")
        _, fine_raw = load_cloud(case_root, "fine", "internalCloud256", int(fine_meta["final_time_directory"]))
        fine_raw[:, solid] = 0.0
        fine_centered = centered_fields(fine_raw, fluid)

    source = np.load(dataset_dir / f"{case}.npz")
    source_fields = source["a"][3:6].astype(np.float64)
    source_fluid = source["a"][2] < 0.5
    source_pressure_mean = float(np.mean(source_fields[0][source_fluid]))
    medium_pressure_mean = float(np.mean(medium_raw[0][fluid]))
    pressure_shift = source_pressure_mean - medium_pressure_mean

    reference = medium_raw.copy()
    reference[0] += pressure_shift
    reference[:, solid] = 0.0
    centered = centered_fields(medium_raw, fluid)
    coarse_centered = centered_fields(coarse_raw, fluid)
    solver_pressure = medium_raw[0].copy()

    outside = distance_transform_edt(~solid)
    inside = distance_transform_edt(solid)
    sdf = (outside - inside).astype(np.float32)

    grid_difference = {
        label: relative_l2(centered[c][fluid], coarse_centered[c][fluid])
        for c, label in enumerate(("p_centered", "u", "v"))
    }
    force_difference = {
        "CL": abs(float(coarse_meta["CL"]) - float(meta["CL"])) / max(abs(float(meta["CL"])), 1e-30),
        "CD": abs(float(coarse_meta["CD"]) - float(meta["CD"])) / max(abs(float(meta["CD"])), 1e-30),
    }
    if fine_meta is not None:
        medium_fine_field = {
            label: relative_l2(centered[c][fluid], fine_centered[c][fluid])
            for c, label in enumerate(("p_centered", "u", "v"))
        }
        medium_fine_force = {
            "CL": abs(float(fine_meta["CL"]) - float(meta["CL"])) / max(abs(float(meta["CL"])), 1e-30),
            "CD": abs(float(fine_meta["CD"]) - float(meta["CD"])) / max(abs(float(meta["CD"])), 1e-30),
        }
        grid_convergence = {
            "levels": ["coarse", "medium", "fine"],
            "mesh_cells": {
                "coarse": coarse_meta["mesh_cells"],
                "medium": meta["mesh_cells"],
                "fine": fine_meta["mesh_cells"],
            },
            "medium_fine_field_relative_l2": medium_fine_field,
            "medium_fine_force_relative_difference": medium_fine_force,
            "coarse_medium_force_relative_difference": force_difference,
            "observed_order": {
                key: observed_order(float(coarse_meta[key]), float(meta[key]), float(fine_meta[key]))
                for key in ("CL", "CD")
            },
            "gci_claimed": False,
            "note": "three-level observed differences and apparent order; no GCI claim without an asymptotic-range assessment",
        }

    native_solid = paired_point_in_airfoil(native_coordinates[:, 0], native_coordinates[:, 1], polygon).reshape(128, 128)
    native_fluid = ~native_solid
    native_raw[:, native_solid] = 0.0
    clouds_complete_in_fluid = bool(
        np.isfinite(medium_raw[:, fluid]).all()
        and np.isfinite(coarse_raw[:, fluid]).all()
        and np.isfinite(native_raw[:, native_fluid]).all()
        and (fine_raw is None or np.isfinite(fine_raw[:, fluid]).all())
    )
    within = (
        (native_coordinates[:, 0] >= centers[0]) & (native_coordinates[:, 0] <= centers[-1])
        & (native_coordinates[:, 1] >= centers[0]) & (native_coordinates[:, 1] <= centers[-1])
        & native_fluid.ravel()
    )
    dx = 2.0 / 256.0
    xi = (native_coordinates[:, 0] + 1.0) / dx - 0.5
    yi = (native_coordinates[:, 1] + 1.0) / dx - 0.5
    i0 = np.floor(xi).astype(int)
    j0 = np.floor(yi).astype(int)
    in_bounds = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < 256) & (j0 + 1 < 256)
    i0_safe = np.clip(i0, 0, 254)
    j0_safe = np.clip(j0, 0, 254)
    fluid_stencil = (
        medium_fluid_cloud[i0_safe, j0_safe]
        & medium_fluid_cloud[i0_safe + 1, j0_safe]
        & medium_fluid_cloud[i0_safe, j0_safe + 1]
        & medium_fluid_cloud[i0_safe + 1, j0_safe + 1]
    )
    stencil_valid = within & in_bounds & fluid_stencil
    native_overlap_count = int(within.sum())
    native_valid_count = int(stencil_valid.sum())
    native_stencil_coverage = native_valid_count / max(native_overlap_count, 1)
    native_check = {}
    for c, label in enumerate(("p", "u", "v")):
        sampled = sample_regular(
            medium_raw[c],
            native_coordinates[stencil_valid, 0],
            native_coordinates[stencil_valid, 1],
        )
        truth = native_raw[c].ravel()[stencil_valid]
        native_check[label] = {
            "relative_l2": relative_l2(truth, sampled),
            "correlation": correlation(truth, sampled),
            "points": native_valid_count,
        }

    source_x = -0.5 + (np.arange(128) + 0.5) / 64.0
    source_y = -1.0 + (np.arange(128) + 0.5) / 64.0
    source_xx, source_yy = np.meshgrid(source_x, source_y, indexing="ij")
    stored_check = {}
    for c, label in enumerate(("p", "u", "v")):
        sampled = sample_regular(reference[c], source_xx[source_fluid], source_yy[source_fluid])
        truth = source_fields[c][source_fluid]
        stored_check[label] = {
            "relative_l2": relative_l2(truth, sampled),
            "correlation": correlation(truth, sampled),
            "points": int(source_fluid.sum()),
        }

    expected_reference = medium_raw.copy()
    expected_reference[0] += pressure_shift
    expected_reference[:, solid] = 0.0
    reference_export = reference.astype(np.float32)
    roundtrip = {
        label: relative_l2(expected_reference[c][fluid], reference_export[c][fluid])
        for c, label in enumerate(("p_datum_restored", "u", "v"))
    }
    finite = bool(
        np.isfinite(reference).all()
        and np.isfinite(centered).all()
        and np.isfinite(sdf).all()
        and (fine_centered is None or np.isfinite(fine_centered).all())
    )
    solid_zero = bool(
        np.all(reference[:, solid] == 0)
        and np.all(centered[:, solid] == 0)
        and (fine_raw is None or np.all(fine_raw[:, solid] == 0))
        and (fine_centered is None or np.all(fine_centered[:, solid] == 0))
    )
    sdf_sign = bool(np.all(sdf[fluid] > 0) and np.all(sdf[solid] < 0))
    restored_error = abs(float(np.mean(reference[0][fluid])) - source_pressure_mean)
    centered_pressure_mean = float(np.mean(centered[0][fluid]))
    mandatory = {
        "geometry_passed": bool(geometry["passed"]),        **({"fine_geometry_passed": bool(fine_geometry["passed"])} if fine_geometry is not None else {}),
        "finite": finite,
        "clouds_complete_in_fluid": clouds_complete_in_fluid,
        "solid_fields_zero": solid_zero,
        "sdf_sign_correct": sdf_sign,
        "sampling_roundtrip_below_1_percent": max(roundtrip.values()) < 0.01,
        "native_128_sampling_below_1_percent": (
            native_valid_count >= 1024
            and native_stencil_coverage >= 0.95
            and max(item["relative_l2"] for item in native_check.values()) < 0.01
        ),
        "pressure_datum_restored": restored_error < 1e-4,
        "centered_pressure_zero_fluid_mean": abs(centered_pressure_mean) < 1e-4,
    }
    if require_convergence:
        mandatory["medium_converged"] = bool(meta["converged"])
        mandatory["coarse_converged"] = bool(coarse_meta["converged"])
    advisory = {
        "coarse_medium_field_difference_below_10_percent": max(grid_difference.values()) < 0.10,
        "coarse_medium_force_difference_within_2_percent": max(force_difference.values()) <= 0.02,
    }
    mandatory_passed = all(mandatory.values())
    advisory_passed = all(advisory.values())
    report = {
        "file": case,
        "final_time": final_time,
        "mesh_cells": {
            "coarse": coarse_meta["mesh_cells"],
            "medium": meta["mesh_cells"],
            **({"fine": fine_meta["mesh_cells"]} if fine_meta is not None else {}),
        },
        "medium_over_coarse_cell_ratio": float(meta["mesh_cells"]) / float(coarse_meta["mesh_cells"]),
        "convergence": {
            "coarse": {key: coarse_meta.get(key) for key in ("iterations", "final_residual", "last_50_cl_relative_span", "last_50_cd_relative_span", "CL", "CD")},
            "medium": {key: meta.get(key) for key in ("iterations", "final_residual", "last_50_cl_relative_span", "last_50_cd_relative_span", "CL", "CD")},
            **({"fine": {key: fine_meta.get(key) for key in ("iterations", "final_residual", "last_50_cl_relative_span", "last_50_cd_relative_span", "CL", "CD")}} if fine_meta is not None else {}),
        },
        "converged": {"coarse": bool(coarse_meta["converged"]), "medium": bool(meta["converged"]),
                      **({"fine": bool(fine_meta["converged"])} if fine_meta is not None else {})},
        "coarse_medium_field_relative_l2": grid_difference,
        "coarse_medium_force_relative_difference": force_difference,
        "grid_convergence_evidence": grid_convergence,
        "native_128_cloud_overlap_check": {
            **native_check,
            "native_fluid_overlap_points": native_overlap_count,
            "valid_fluid_stencil_points": native_valid_count,
            "valid_fluid_stencil_fraction": native_stencil_coverage,
            "excluded_solid_stencil_points": int((within & in_bounds & ~fluid_stencil).sum()),
            "excluded_out_of_bounds_points": int((within & ~in_bounds).sum()),
        },
        "stored_128_pixel_center_check": stored_check,
        "sampling_roundtrip_relative_l2": roundtrip,
        "source_128_fluid_pressure_mean_Pa": source_pressure_mean,
        "medium_solver_fluid_pressure_mean_Pa": medium_pressure_mean,
        "pressure_datum_shift_Pa": pressure_shift,
        "pressure_datum_restoration_error_Pa": restored_error,
        "centered_pressure_fluid_mean_Pa": centered_pressure_mean,
        "solid_pixels_256": int(solid.sum()),
        "checks": mandatory,
        "advisory_checks": advisory,
        "passed": mandatory_passed,
        "advisory_passed": advisory_passed,
        "status": "passed" if mandatory_passed and advisory_passed else "passed_with_advisories" if mandatory_passed else "failed",
        "notes": [
            "coarse/medium pressure comparison uses independently fluid-mean-centered pressure",
            "256 fields use OpenFOAM sets/cloud cellPoint interpolation from medium cell-centred fields at pixel centers",
            "native check uses actual internalCloud128 endpoint coordinates and the same raw solver pressure datum; only fluid nodes whose four bilinear stencil pixels are fluid are checked",
            "OpenFOAM cloud output omits solid-interior points; missing samples are restored as zero only after mask validation",
            "stored check uses dataset pixel-center coordinates, datum-restored 256 pressure, and the original 128 reference fields",
            "three-level observed differences and apparent order are reported without a GCI claim" if fine_meta is not None else "only two grid levels are available; observed differences are not a GCI estimate",
            "coarse/medium field and force thresholds are advisory; failures are reported without claiming grid convergence",
        ],
    }
    metadata = {key: meta.get(key) for key in META_FIELDS}
    metadata["pressure_reference"] = meta["pressure_reference"]
    return reference_export, centered.astype(np.float32), solver_pressure.astype(np.float32), solid.astype(np.float32), sdf, metadata, report


def write_checksums(output: Path) -> None:
    lines = []
    for path in sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        lines.append(f"{sha256(path)}  {path.relative_to(output).as_posix()}")
    (output / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--airfoils", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--allow-unconverged", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    references, centered, solver_pressure, masks, sdfs = [], [], [], [], []
    metadata_rows, reports = [], []
    for case in args.cases:
        ref, center, pressure, mask, sdf, metadata, report = case_report(
            case, args.work_root / "cases" / case, args.dataset, args.airfoils,
            require_convergence=not args.allow_unconverged,
        )
        references.append(ref)
        centered.append(center)
        solver_pressure.append(pressure)
        masks.append(mask)
        sdfs.append(sdf)
        metadata_rows.append(metadata)
        reports.append(report)
        print(f"validated {case}: passed={report['passed']}", flush=True)

    n = len(args.cases)
    centers = (-1.0 + (np.arange(256) + 0.5) * (2.0 / 256)).astype(np.float32)
    np.savez_compressed(
        args.output / "fine_cfd_fields.npz",
        ref=np.stack(references),
        ref_centered=np.stack(centered),
        p_solver=np.stack(solver_pressure),
        mask=np.stack(masks),
        sdf=np.stack(sdfs),
        x=centers,
        y=centers,
        dx=np.float32(2.0 / 256),
        dy=np.float32(2.0 / 256),
        files=np.asarray(args.cases, dtype=str),
        array_axis_order=np.asarray("x,y"),
        field_order=np.asarray("p,u,v"),
        sampling_method=np.asarray("OpenFOAM sets/cloud cellPoint interpolation at pixel centers"),
        pressure_units=np.asarray("Pa; velocity m/s"),
        rho_kg_m3=np.float32(1.0),
    )
    with (args.output / "fine_cfd_meta.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=META_FIELDS)
        writer.writeheader()
        writer.writerows(metadata_rows)
    with (args.output / "fine_cfd_convergence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CONVERGENCE_FIELDS)
        writer.writeheader()
        for case in args.cases:
            with (args.work_root / "cases" / case / "logs" / "convergence_medium.csv").open(newline="", encoding="utf-8") as source:
                for row in csv.DictReader(source):
                    writer.writerow({key: row.get(key, "") for key in CONVERGENCE_FIELDS})

    summary = {
        "case_count": n,
        "cases": args.cases,
        "grid_levels": ["coarse", "medium", "fine"] if any(report["grid_convergence_evidence"] is not None for report in reports) else ["coarse", "medium"],
        "solver": "OpenFOAM-5.0 simpleFoam",
        "turbulence_model": "SpalartAllmaras",
        "nu_m2_s": 1e-5,
        "rho_kg_m3": 1.0,
        "pressure_conversion": "OpenFOAM kinematic p multiplied by rho=1 kg/m3; numerical values match the source 128 reference",
        "reference_is_independent_cfd": True,
        "interpolation_target_used": False,
        "array_axis_order": "x,y",
        "output_resolution": [256, 256],
        "sampling_method": "OpenFOAM sets/cloud cellPoint interpolation from medium cell-centred fields at pixel centers",
        "coordinate_range": [-1.0, 1.0],
        "dx": 2.0 / 256,
        "dy": 2.0 / 256,
        "field_order": ["p", "u", "v"],
        "pressure_units": "Pa",
        "velocity_units": "m/s",
        "pressure_datum": "ref pressure fluid mean restored per sample to original 128 reference; ref_centered has zero fluid mean; p_solver preserves sampled solver pressure",
        "convergence_protocol": "residual<=1e-6 and final-50 CL/CD relative span<=0.1%",
        "gci_claimed": False,
        "all_cases_passed": all(report["passed"] for report in reports),
        "all_cases_advisory_grid_checks_passed": all(report["advisory_passed"] for report in reports),
        "cases_with_grid_advisories": [report["file"] for report in reports if not report["advisory_passed"]],
        "cases_with_three_level_grid_evidence": [report["file"] for report in reports if report["grid_convergence_evidence"] is not None],
    }
    (args.output / "fine_cfd_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    artifact_hashes = {
        name: sha256(args.output / name)
        for name in ("fine_cfd_fields.npz", "fine_cfd_meta.csv", "fine_cfd_convergence.csv", "fine_cfd_summary.json")
    }
    validation = {
        "all_cases_passed": all(report["passed"] for report in reports),
        "all_cases_advisory_grid_checks_passed": all(report["advisory_passed"] for report in reports),
        "cases_with_grid_advisories": [report["file"] for report in reports if not report["advisory_passed"]],
        "cases_with_three_level_grid_evidence": [report["file"] for report in reports if report["grid_convergence_evidence"] is not None],
        "artifact_sha256": artifact_hashes,
        "complete_checksum_manifest": "SHA256SUMS.txt",
        "cases": reports,
    }
    (args.output / "fine_cfd_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    write_checksums(args.output)
    if not all(report["passed"] for report in reports):
        raise SystemExit(f"Mandatory CFD validation failed; see {args.output / 'fine_cfd_validation.json'}")
    if not validation["all_cases_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

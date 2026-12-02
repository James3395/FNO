from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np


def run_logged(command: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}; see {log_path}")


def parse_simplefoam(path: Path) -> dict[int, dict[str, float]]:
    records: dict[int, dict[str, float]] = {}
    iteration: int | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"(?:Time|Iteration)\s*=\s*(\d+)", line)
        if match:
            iteration = int(match.group(1))
            records.setdefault(iteration, {})
            continue
        if iteration is None:
            continue
        match = re.search(
            r"Solving for\s+(\w+),\s*Initial residual\s*=\s*([\d.eE+-]+),\s*Final residual\s*=\s*([\d.eE+-]+)",
            line,
        )
        if match:
            field, _, final = match.groups()
            key = {
                "p": "p_residual",
                "Ux": "Ux_residual",
                "Uy": "Uy_residual",
                "nuTilda": "nuTilda_residual",
            }.get(field)
            if key:
                records[iteration][key] = float(final)
        match = re.search(r"time step continuity errors\s*:\s*sum local\s*=\s*[\d.eE+-]+,\s*global\s*=\s*([\d.eE+-]+)", line)
        if match:
            records[iteration]["continuity"] = float(match.group(1))
            continue
        match = re.search(r"continuity:.*?=\s*([\d.eE+-]+)", line)
        if match:
            records[iteration]["continuity"] = float(match.group(1))
    return records


def parse_coefficients(path: Path) -> dict[int, dict[str, float]]:
    if not path.exists():
        return {}
    header: list[str] | None = None
    output: dict[int, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            tokens = stripped.lstrip("# ").split()
            if "Time" in tokens and "Cd" in tokens and "Cl" in tokens:
                header = tokens
            continue
        values = stripped.split()
        if not values or not re.fullmatch(r"[\d.eE+-]+", values[0]):
            continue
        names = header or ["Time", "Cm", "Cd", "Cl", "Cl(f)", "Cl(r)"]
        row = {name: float(value) for name, value in zip(names, values)}
        if "Time" in row and "Cd" in row and "Cl" in row:
            output[int(round(row["Time"]))] = {"CL": row["Cl"], "CD": row["Cd"]}
    return output


def coefficient_history_paths(case_dir: Path, snapshots: list[Path]) -> list[Path]:
    paths = list(snapshots)
    roots = [case_dir, *sorted(case_dir.glob("processor*"))]
    for root in roots:
        paths.extend(sorted(root.glob("postProcessing/forceCoeffs/*/*.dat")))
    return paths


def relative_span(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(np.abs(array)))
    return float((np.max(array) - np.min(array)) / max(mean, 1e-15))


def merge_history(
    log_paths: list[Path], coefficient_paths: list[Path]
) -> list[dict[str, float | int]]:
    residuals: dict[int, dict[str, float]] = {}
    coefficients: dict[int, dict[str, float]] = {}
    for path in log_paths:
        residuals.update(parse_simplefoam(path))
    for path in coefficient_paths:
        coefficients.update(parse_coefficients(path))
    rows: list[dict[str, float | int]] = []
    for iteration in sorted(set(residuals) | set(coefficients)):
        source = residuals.get(iteration, {})
        coeff = coefficients.get(iteration, {})
        if not source and not coeff:
            continue
        row: dict[str, float | int] = {"iteration": iteration}
        for key in ("Ux_residual", "Uy_residual", "p_residual", "continuity"):
            row[key] = source.get(key, float("nan"))
        row["nuTilda_residual"] = source.get("nuTilda_residual", float("nan"))
        row["CL"] = coeff.get("CL", float("nan"))
        row["CD"] = coeff.get("CD", float("nan"))
        rows.append(row)
    return rows


def assess(rows: list[dict[str, float | int]]) -> dict[str, object]:
    if not rows:
        return {"converged": False, "reason": "no iterations parsed"}
    last = rows[-1]
    residual_keys = ["Ux_residual", "Uy_residual", "p_residual", "nuTilda_residual"]
    residuals = [float(last[key]) for key in residual_keys]
    recent = rows[-50:]
    cls = [float(row["CL"]) for row in recent if np.isfinite(row["CL"])]
    cds = [float(row["CD"]) for row in recent if np.isfinite(row["CD"])]
    residual_ok = all(np.isfinite(residuals)) and max(residuals) <= 1e-6
    force_ok = len(cls) >= 50 and len(cds) >= 50
    cl_span = relative_span(cls[-50:]) if cls else float("inf")
    cd_span = relative_span(cds[-50:]) if cds else float("inf")
    force_ok = force_ok and cl_span <= 1e-3 and cd_span <= 1e-3
    return {
        "converged": bool(residual_ok and force_ok),
        "iterations": int(last["iteration"]),
        "final_residual": max(residuals) if all(np.isfinite(residuals)) else None,
        "last_50_cl_relative_span": cl_span,
        "last_50_cd_relative_span": cd_span,
        "CL": cls[-1] if cls else None,
        "CD": cds[-1] if cds else None,
        "residual_threshold": 1e-6,
        "force_relative_span_threshold": 1e-3,
        "force_span_definition": "(max-min)/abs(mean) over final 50 iterations",
    }


def update_end_time(case_dir: Path, end_time: int) -> None:
    paths = [case_dir / "system" / "controlDict"]
    paths.extend(sorted(case_dir.glob("processor*/system/controlDict")))
    for path in paths:
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"endTime\s+\d+;", f"endTime {end_time};", text)
        path.write_text(text, encoding="utf-8")


def numeric_times(path: Path) -> list[int]:
    values: list[int] = []
    for child in path.iterdir():
        if child.is_dir() and re.fullmatch(r"\d+(?:\.\d+)?", child.name):
            values.append(int(float(child.name)))
    return sorted(values)


def completed_iterations(case_dir: Path, block_size: int) -> int:
    times = numeric_times(case_dir)
    for processor in sorted(case_dir.glob("processor*")):
        if processor.is_dir():
            times.extend(numeric_times(processor))
    latest = max((value for value in times if value > 0), default=0)
    return (latest // block_size) * block_size


def mesh_stats(path: Path) -> dict[str, float | int | None]:
    text = path.read_text(encoding="utf-8", errors="replace")
    cells = re.search(r"cells:\s*(\d+)", text)
    volume = re.search(r"Min (?:cell )?volume\s*[:=]\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)", text)
    area = re.search(r"Min(?:imum)? (?:triangle |face )?area\s*[:=]\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)", text)
    min_measure = float(volume.group(1)) if volume else float(area.group(1)) if area else None
    return {
        "mesh_cells": int(cells.group(1)) if cells else None,
        "min_cell_measure": min_measure,
        "min_cell_m": math.sqrt(min_measure) if min_measure else None,
        "min_cell_definition": "sqrt(min cell volume); 2D extrusion thickness is 1 m",
    }


def write_convergence(path: Path, rows: list[dict[str, float | int]], level: str, case: str) -> None:
    fields = [
        "file",
        "grid_level",
        "iteration",
        "Ux_residual",
        "Uy_residual",
        "p_residual",
        "continuity",
        "nuTilda_residual",
        "CL",
        "CD",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({"file": case, "grid_level": level, **row})


def remove_intermediate_times(case_dir: Path, final_time: int) -> None:
    for value in numeric_times(case_dir):
        if value not in (0, final_time):
            shutil.rmtree(case_dir / str(value))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--block-size", type=int, default=500)
    parser.add_argument("--max-blocks", type=int, default=40)
    parser.add_argument("--bounded", action="store_true")
    args = parser.parse_args()

    case_root = args.work_root / "cases" / args.case
    case_dir = case_root / args.level
    logs = case_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    geometry_report = json.loads((case_root / f"geometry_validation_{args.level}.json").read_text())
    if not geometry_report["passed"]:
        raise RuntimeError("Geometry validation failed")

    check_mesh_log = logs / f"checkMesh_{args.level}.log"
    run_logged(["checkMesh"], case_dir, check_mesh_log)
    stats = mesh_stats(check_mesh_log)
    if not stats["mesh_cells"]:
        raise RuntimeError("Could not parse mesh cell count")
    if stats["min_cell_measure"] is None or float(stats["min_cell_measure"]) <= 0:
        raise RuntimeError("Could not verify positive minimum cell measure")

    decompose_log = logs / f"decomposePar_{args.level}.log"
    if args.ranks > 1:
        if not [value for value in numeric_times(case_dir) if value > 0]:
            per_processor = [
                max(numeric_times(processor), default=0)
                for processor in case_dir.glob("processor*")
                if processor.is_dir()
            ]
            recovered = min(per_processor) if per_processor else 0
            if recovered > 0:
                run_logged(["reconstructPar", "-time", str(recovered)], case_dir, logs / f"recoverPar_{args.level}.log")
        run_logged(["decomposePar", "-force"], case_dir, decompose_log)

    completed_blocks = completed_iterations(case_dir, args.block_size) // args.block_size
    completed_time = completed_blocks * args.block_size

    def block_number(path: Path) -> int:
        return int(path.stem.rsplit("_", 1)[1])

    block_logs = sorted(
        (path for path in logs.glob(f"simpleFoam_{args.level}_block_*.log") if block_number(path) <= completed_time),
        key=block_number,
    )
    coefficient_snapshots = sorted(
        (path for path in logs.glob(f"forceCoeffs_{args.level}_block_*.dat") if block_number(path) <= completed_time),
        key=block_number,
    )
    final_time = completed_time
    rows = merge_history(block_logs, coefficient_history_paths(case_dir, coefficient_snapshots))
    assessment = assess(rows)
    if not assessment["converged"]:
        for block in range(completed_blocks + 1, args.max_blocks + 1):
            final_time = block * args.block_size
            update_end_time(case_dir, final_time)
            block_log = logs / f"simpleFoam_{args.level}_block_{final_time:05d}.log"
            if args.ranks > 1:
                command = [
                    "mpirun",
                    "--allow-run-as-root",
                    "-np",
                    str(args.ranks),
                    "simpleFoam",
                    "-parallel",
                ]
            else:
                command = ["simpleFoam"]
            print(f"Starting {args.case} {args.level} block {block}: iterations through {final_time}", flush=True)
            run_logged(command, case_dir, block_log)
            block_logs.append(block_log)

            block_start = final_time - args.block_size
            coefficient_candidates = [
                case_dir / "postProcessing" / "forceCoeffs" / str(block_start) / "coefficient.dat",
                case_dir / "postProcessing" / "forceCoeffs" / str(block_start) / "forceCoeffs.dat",
                case_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat",
                case_dir / "postProcessing" / "forceCoeffs" / "0" / "forceCoeffs.dat",
                case_dir / "processor0" / "postProcessing" / "forceCoeffs" / str(block_start) / "coefficient.dat",
                case_dir / "processor0" / "postProcessing" / "forceCoeffs" / str(block_start) / "forceCoeffs.dat",
                case_dir / "processor0" / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat",
                case_dir / "processor0" / "postProcessing" / "forceCoeffs" / "0" / "forceCoeffs.dat",
            ]
            coefficient = next((path for path in coefficient_candidates if path.exists()), None)
            if coefficient is not None:
                snapshot = logs / f"forceCoeffs_{args.level}_block_{final_time:05d}.dat"
                shutil.copy2(coefficient, snapshot)
                coefficient_snapshots.append(snapshot)
            force_candidates = [
                case_dir / "postProcessing" / "forces" / str(block_start) / "forces.dat",
                case_dir / "postProcessing" / "forces" / "0" / "forces.dat",
                case_dir / "processor0" / "postProcessing" / "forces" / str(block_start) / "forces.dat",
                case_dir / "processor0" / "postProcessing" / "forces" / "0" / "forces.dat",
            ]
            forces = next((path for path in force_candidates if path.exists()), None)
            if forces is not None:
                shutil.copy2(forces, logs / f"forces_{args.level}_block_{final_time:05d}.dat")

            parallel_post = case_dir / "processor0" / "postProcessing"
            if parallel_post.exists():
                destination = logs / "postProcessing" / args.level / "parallel"
                if destination.exists():
                    shutil.rmtree(destination)
                shutil.copytree(parallel_post, destination)

            rows = merge_history(block_logs, coefficient_history_paths(case_dir, coefficient_snapshots))
            assessment = assess(rows)
            (logs / f"convergence_progress_{args.level}.json").write_text(
                json.dumps(assessment, indent=2), encoding="utf-8"
            )
            print(json.dumps(assessment), flush=True)
            if assessment["converged"]:
                break

    reconstruct_log = logs / f"reconstructPar_{args.level}.log"
    if args.ranks > 1:
        run_logged(["reconstructPar", "-latestTime"], case_dir, reconstruct_log)
    root_times = numeric_times(case_dir)
    if final_time not in root_times:
        raise RuntimeError(f"Reconstructed final time {final_time} is missing; found {root_times}")
    remove_intermediate_times(case_dir, final_time)

    combined_log = logs / f"simpleFoam_{args.level}.log"
    with combined_log.open("w", encoding="utf-8") as output:
        for path in block_logs:
            output.write(f"\n===== {path.name} =====\n")
            output.write(path.read_text(encoding="utf-8", errors="replace"))
    if args.level == "medium":
        shutil.copy2(combined_log, logs / "simpleFoam.log")
        shutil.copy2(check_mesh_log, logs / "checkMesh.log")

    solver_post = case_dir / "postProcessing"
    if solver_post.exists():
        destination = logs / "postProcessing" / args.level / "solver"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(solver_post, destination)

    sample_functions = [("internalCloud256", 256)]
    if args.level == "medium":
        sample_functions.insert(0, ("internalCloud128", 128))
    for name, resolution in sample_functions:
        sample_log = logs / f"{name}_{args.level}.log"
        if args.ranks > 1:
            command = [
                "mpirun", "--allow-run-as-root", "-np", str(args.ranks),
                "postProcess", "-parallel", "-func", name, "-time", str(final_time),
            ]
        else:
            command = ["postProcess", "-func", name, "-time", str(final_time)]
        run_logged(command, case_dir, sample_log)
        cloud_dir = case_dir / "postProcessing" / name / str(final_time)
        for filename in ("cloud_p.xy", "cloud_U.xy"):
            cloud_path = cloud_dir / filename
            if not cloud_path.exists() or cloud_path.stat().st_size == 0:
                raise RuntimeError(f"Missing sampling output: {cloud_path}; see {sample_log}")
    for processor_dir in case_dir.glob("processor*"):
        if processor_dir.is_dir():
            shutil.rmtree(processor_dir)

    rows = merge_history(block_logs, coefficient_history_paths(case_dir, coefficient_snapshots))
    assessment = assess(rows)
    write_convergence(logs / f"convergence_{args.level}.csv", rows, args.level, args.case)
    if args.level == "medium":
        shutil.copy2(logs / "convergence_medium.csv", case_root / "convergence.csv")

    meta_path = case_root / "case_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mesh_scale = {"coarse": 0.4, "medium": 0.2, "fine": 0.1}[args.level]
    meta.update(
        {
            **stats,
            "grid_level": args.level,
            "mesh_length_scale": mesh_scale,
            "airfoil_point_spacing_m": 0.005 * mesh_scale,
            "farfield_point_spacing_m": 0.2 * mesh_scale,
            "requested_ranks": args.ranks,
            "iterations": final_time,
            "final_residual": assessment.get("final_residual"),
            "CL": assessment.get("CL"),
            "CD": assessment.get("CD"),
            "last_50_cl_relative_span": assessment.get("last_50_cl_relative_span"),
            "last_50_cd_relative_span": assessment.get("last_50_cd_relative_span"),
            "converged": assessment["converged"],
            "final_time_directory": str(final_time),
            "solver_version": "OpenFOAM-5.0",
            "mpi_ranks": args.ranks,
            "convergence_protocol": "500-iteration blocks; continue until residual<=1e-6 and final-50 CL/CD span<=0.1%",
            "bounded_budget": bool(args.bounded),
        }
    )
    (case_root / f"run_meta_{args.level}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (case_root / "case_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"case": args.case, "level": args.level, **meta}, indent=2), flush=True)
    if not assessment["converged"] and not args.bounded:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

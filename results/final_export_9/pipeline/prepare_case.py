from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

LEVEL_SCALE = {"coarse": 0.4, "medium": 0.2, "fine": 0.1}
SOURCE_COMMIT = "1fd9822aa32bea7c9c83e60e613fd86fd34f9f93"


def parse_case(stem: str) -> tuple[str, float, float]:
    airfoil, ux, uy = stem.rsplit("_", 2)
    return airfoil, float(ux) / 100.0, float(uy) / 100.0


def run_logged(command: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}; see {log_path}")


def installed_gmsh_version() -> str:
    output = subprocess.check_output(["gmsh", "--version"], text=True, stderr=subprocess.STDOUT)
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("gmsh --version returned no version")
    return lines[-1]


def rewrite_boundary(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    output: list[str] = []
    in_front_back = False
    in_aerofoil = False
    for line in lines:
        if "front" in line or "back" in line:
            in_front_back = True
        elif "aerofoil" in line:
            in_aerofoil = True
        if in_front_back and "type" in line:
            line = line.replace("patch", "empty")
            in_front_back = False
        if in_aerofoil and "type" in line:
            line = line.replace("patch", "wall")
            in_aerofoil = False
        output.append(line)
    path.write_text("".join(output), encoding="utf-8")


def make_cloud(resolution: int, native: bool) -> str:
    if native:
        xs = -0.5 + (np.arange(128, dtype=np.float64) + 0.5) / 64.0
        ys = -1.0 + (np.arange(128, dtype=np.float64) + 0.5) / 64.0
    else:
        dx = 2.0 / resolution
        xs = -1.0 + (np.arange(resolution, dtype=np.float64) + 0.5) * dx
        ys = xs.copy()
    points = [f"({x:.10f} {y:.10f} 0.5)" for x in xs for y in ys]
    return (
        'type sets;\nlibs ("libsampling.so");\nfields (p U);\n'
        'interpolationScheme cellPoint;\nsetFormat raw;\n'
        'executeControl writeTime;\nwriteControl writeTime;\n'
        'sets\n(\n    cloud\n    {\n'
        '        type cloud;\n        axis xyz;\n        points\n        (\n'
        + "\n".join(points)
        + "\n        );\n    }\n);\n"
    )


def prepare(args: argparse.Namespace) -> None:
    case_dir = args.work_root / "cases" / args.case / args.level
    if case_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing case: {case_dir}")
    case_dir.mkdir(parents=True)
    logs = args.work_root / "cases" / args.case / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    airfoil, ux, uy = parse_case(args.case)
    coord_path = args.airfoils / f"{airfoil}.dat"
    coords = np.loadtxt(coord_path, skiprows=1)
    if np.max(np.abs(coords[0] - coords[-1])) < 1e-6:
        coords = coords[:-1]
    shutil.copy2(coord_path, case_dir / "airfoil_coordinates.dat")

    scale = LEVEL_SCALE[args.level]
    point_lines = [
        f"Point({1000 + i}) = {{ {x:.17g}, {y:.17g}, 0.00000000, {0.005 * scale:.17g}}};"
        for i, (x, y) in enumerate(coords)
    ]
    template = (args.template / "airfoil_template.geo").read_text(encoding="utf-8")
    geo = template.replace("POINTS", "\n".join(point_lines))
    geo = "General.ExpertMode = 1;\nMesh.Algorithm = 6;\nMesh.ElementOrder = 1;\n" + geo
    geo = geo.replace("LAST_POINT_INDEX", str(1000 + len(coords) - 1))
    geo = geo.replace("edge_lc = 0.2;", f"edge_lc = {0.2 * scale:.17g};")
    (case_dir / "airfoil.geo").write_text(geo, encoding="utf-8")

    for name in ("0", "constant", "system"):
        shutil.copytree(args.template / name, case_dir / name)

    run_logged(
        ["gmsh", "airfoil.geo", "-3", "-format", "msh2", "-o", "airfoil.msh"],
        case_dir,
        logs / f"gmsh_{args.level}.log",
    )
    run_logged(["gmshToFoam", "airfoil.msh"], case_dir, logs / f"gmshToFoam_{args.level}.log")
    rewrite_boundary(case_dir / "constant" / "polyMesh" / "boundary")

    u_template = (args.template / "U_template").read_text(encoding="utf-8")
    u_text = u_template.replace("VEL_X", f"{ux:.17g}").replace("VEL_Y", f"{uy:.17g}")
    (case_dir / "0" / "U").write_text(u_text, encoding="utf-8")

    control = (args.template / "system" / "controlDict").read_text(encoding="utf-8")
    uinf = math.hypot(ux, uy)
    functions = f'''functions
{{
    forces
    {{
        type forces;
        libs ("libforces.so");
        writeControl timeStep;
        writeInterval 1;
        patches (aerofoil);
        rho rhoInf;
        rhoInf 1;
        CofR (0 0 0);
    }}
    forceCoeffs
    {{
        type forceCoeffs;
        libs ("libforces.so");
        writeControl timeStep;
        writeInterval 1;
        patches (aerofoil);
        rho rhoInf;
        rhoInf 1;
        CofR (0 0 0);
        Aref 1;
        liftDir ({-uy / uinf:.17g} {ux / uinf:.17g} 0);
        dragDir ({ux / uinf:.17g} {uy / uinf:.17g} 0);
        magUInf {uinf:.17g};
        lRef 1;
        pitchAxis (0 0 1);
    }}
}}'''
    control = re.sub(r"functions\s*\{.*?\n\}", functions, control, flags=re.S)
    control = re.sub(r"endTime\s+\d+;", "endTime 500;", control)
    control = re.sub(r"writeInterval\s+\d+;", "writeInterval 500;", control, count=1)
    (case_dir / "system" / "controlDict").write_text(control, encoding="utf-8")

    fv_solution = (args.template / "system" / "fvSolution").read_text(encoding="utf-8")
    fv_solution = re.sub(
        r"\n\s*residualControl\s*\{.*?\n\s*\}\n",
        "\n",
        fv_solution,
        flags=re.S,
    )
    (case_dir / "system" / "fvSolution").write_text(fv_solution, encoding="utf-8")

    (case_dir / "system" / "decomposeParDict").write_text(
        "FoamFile\n{\n version 2.0; format ascii; class dictionary; object decomposeParDict;\n}\n"
        f"numberOfSubdomains {args.ranks};\nmethod simple;\nn ({args.ranks} 1 1);\ndelta 0.001;\ndistributed no;\nroots ();\n",
        encoding="utf-8",
    )
    native_cloud = (args.template / "system" / "internalCloud").read_text(encoding="utf-8")
    (case_dir / "system" / "internalCloud128").write_text(native_cloud, encoding="utf-8")
    (case_dir / "system" / "internalCloud256").write_text(make_cloud(256, native=False), encoding="utf-8")

    meta = {
        "file": args.case,
        "airfoil": airfoil,
        "Ux": ux,
        "Uy": uy,
        "Uinf": uinf,
        "alpha_deg": math.degrees(math.atan2(uy, ux)),
        "chord_m": 1.0,
        "grid_level": args.level,
        "mesh_length_scale": scale,
        "airfoil_point_spacing_m": 0.005 * scale,
        "farfield_point_spacing_m": 0.2 * scale,
        "source_repository": "https://github.com/thunil/Deep-Flow-Prediction",
        "source_commit": SOURCE_COMMIT,
        "solver": "simpleFoam",
        "turbulence_model": "SpalartAllmaras",
        "nu_m2_s": 1e-5,
        "rho_kg_m3": 1.0,
        "pressure_reference": "pRefCell=0; pRefValue=0; p multiplied by rho=1 for Pa",
        "array_axis_order": "x,y",
        "coordinate_convention": "pixel centers; x,y in [-1,1] for 256 output",
        "gmsh_version": installed_gmsh_version(),
        "openfoam_version": "OpenFOAM-5.0",
        "requested_ranks": args.ranks,
    }
    (args.work_root / "cases" / args.case / "case_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(case_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--level", choices=sorted(LEVEL_SCALE), required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--airfoils", type=Path, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()

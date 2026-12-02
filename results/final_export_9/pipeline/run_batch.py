from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_case import assess, coefficient_history_paths, merge_history


DEFAULT_CASES = [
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


def logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}; see {log_path}")


def run_case(case: str, args: argparse.Namespace) -> dict[str, object]:
    case_root = args.work_root / "cases" / case
    logs = case_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status: dict[str, object] = {"case": case, "levels": {}, "passed": False}
    try:
        for level in ("coarse", "medium"):
            run_meta = case_root / f"run_meta_{level}.json"
            level_dir = case_root / level
            if not level_dir.exists():
                logged(
                    [
                        sys.executable, str(args.pipeline / "prepare_case.py"),
                        "--case", case, "--level", level,
                        "--work-root", str(args.work_root),
                        "--template", str(args.template),
                        "--airfoils", str(args.airfoils),
                        "--ranks", str(args.ranks),
                    ],
                    logs / f"batch_prepare_{level}.log",
                )
            logged(
                [
                    sys.executable, str(args.pipeline / "validate_geometry.py"),
                    "--source-npz", str(args.dataset / f"{case}.npz"),
                    "--airfoil", str(args.airfoils / f"{case.rsplit('_', 2)[0]}.dat"),
                    "--output", str(case_root / f"geometry_validation_{level}.json"),
                ],
                logs / f"batch_geometry_{level}.log",
            )
            if run_meta.exists():
                existing_meta = json.loads(run_meta.read_text(encoding="utf-8"))
                if existing_meta.get("converged"):
                    block_logs = sorted(logs.glob(f"simpleFoam_{level}_block_*.log"))
                    snapshots = sorted(logs.glob(f"forceCoeffs_{level}_block_*.dat"))
                    rows = merge_history(
                        block_logs,
                        coefficient_history_paths(level_dir, snapshots),
                    )
                    reassessed = assess(rows)
                    if not reassessed["converged"]:
                        raise RuntimeError(f"Cannot revalidate cached convergence for {case} {level}")
                    final_time = int(existing_meta["final_time_directory"])
                    sample_names = (
                        ("internalCloud256",)
                        if level == "coarse"
                        else ("internalCloud128", "internalCloud256")
                    )
                    cloud_paths = [
                        level_dir / "postProcessing" / name / str(final_time) / filename
                        for name in sample_names
                        for filename in ("cloud_p.xy", "cloud_U.xy")
                    ]
                    if all(path.exists() and path.stat().st_size > 0 for path in cloud_paths):
                        status["levels"] = {**status["levels"], level: "already_converged"}
                        continue
            logged(
                [
                    sys.executable, str(args.pipeline / "run_case.py"),
                    "--case", case, "--level", level,
                    "--work-root", str(args.work_root),
                    "--ranks", str(args.ranks),
                    "--max-blocks", str(args.max_blocks),
                ],
                logs / f"batch_run_{level}.log",
            )
            completed_meta = json.loads(run_meta.read_text(encoding="utf-8"))
            if not completed_meta.get("converged"):
                raise RuntimeError(f"{case} {level} reached the iteration limit without convergence")
            status["levels"] = {**status["levels"], level: "converged"}
        levels = status["levels"]
        status["passed"] = len(levels) == 2 and all(
            value in ("converged", "already_converged") for value in levels.values()
        )
    except Exception as error:
        status["error"] = f"{type(error).__name__}: {error}"
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--airfoils", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--max-blocks", type=int, default=40)
    parser.add_argument("--status-file", type=Path)
    args = parser.parse_args()
    if args.ranks < 1 or args.jobs < 1 or args.max_blocks < 1:
        parser.error("--ranks, --jobs, and --max-blocks must be positive")
    status_path = args.status_file or args.work_root / "batch_status.json"
    statuses: list[dict[str, object]] = [
        {"case": case, "levels": {}, "passed": False, "state": "pending"}
        for case in args.cases
    ]
    indices = {status["case"]: index for index, status in enumerate(statuses)}
    status_path.write_text(
        json.dumps(statuses, indent=2), encoding="utf-8"
    )
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(run_case, case, args): case for case in args.cases}
        for future in as_completed(futures):
            case = futures[future]
            status = future.result()
            status["state"] = "completed"
            statuses[indices[case]] = status
            status_path.write_text(
                json.dumps(statuses, indent=2), encoding="utf-8"
            )
            print(json.dumps(status), flush=True)
    if not all(status["passed"] for status in statuses):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

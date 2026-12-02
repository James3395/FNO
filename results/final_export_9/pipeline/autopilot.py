from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from export_cases import DEFAULT_CASES, write_checksums
from run_batch import DEFAULT_CASES as BATCH_CASES


def run(command: list[str], log_path: Path, cwd: Path | None = None) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(command)}\n")
        log.flush()
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=cwd)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}; see {log_path}")


def wait_for(path: Path, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--airfoils", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--persistent-output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.ranks < 1 or args.jobs < 1:
        parser.error("--ranks and --jobs must be positive")
    log_path = args.work_root / "autopilot.log"
    status_path = args.work_root / "autopilot_status.json"
    status = {"stage": "waiting_for_pilot_coarse", "passed": False}
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    try:
        pilot = "ag09_2028_-174"
        wait_for(args.work_root / "cases" / pilot / "run_meta_coarse.json", 6 * 60 * 60)
        coarse_meta = json.loads((args.work_root / "cases" / pilot / "run_meta_coarse.json").read_text(encoding="utf-8"))
        if not coarse_meta["converged"]:
            raise RuntimeError("Pilot coarse did not converge")
        status["stage"] = "pilot_medium"
        medium_meta_path = args.work_root / "cases" / pilot / "run_meta_medium.json"
        medium_ready = False
        if medium_meta_path.exists():
            medium_meta = json.loads(medium_meta_path.read_text(encoding="utf-8"))
            final_time = int(medium_meta["final_time_directory"])
            cloud_paths = [
                args.work_root / "cases" / pilot / "medium" / "postProcessing" / name / str(final_time) / filename
                for name in ("internalCloud128", "internalCloud256")
                for filename in ("cloud_p.xy", "cloud_U.xy")
            ]
            medium_ready = bool(medium_meta.get("converged")) and all(
                path.exists() and path.stat().st_size > 0 for path in cloud_paths
            )
        if medium_ready:
            status["stage"] = "pilot_export_validation"
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        if not medium_ready:
            run(
                [
                    sys.executable, str(args.pipeline / "run_case.py"),
                    "--case", pilot, "--level", "medium",
                    "--work-root", str(args.work_root), "--ranks", str(args.ranks),
                ],
                log_path,
            )
            status["stage"] = "pilot_export_validation"
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        run(
            [
                sys.executable, str(args.pipeline / "export_cases.py"),
                "--work-root", str(args.work_root),
                "--dataset", str(args.dataset),
                "--airfoils", str(args.airfoils),
                "--output", str(args.work_root / "pilot_export"),
                "--cases", pilot,
            ],
            log_path,
        )
        status["stage"] = "batch_cases"
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        run(
            [
                sys.executable, str(args.pipeline / "run_batch.py"),
                "--work-root", str(args.work_root),
                "--dataset", str(args.dataset),
                "--airfoils", str(args.airfoils),
                "--template", str(args.template),
                "--pipeline", str(args.pipeline),
                "--cases", *BATCH_CASES,
                "--ranks", str(args.ranks),
                "--jobs", str(args.jobs),
            ],
            log_path,
        )
        status["stage"] = "final_export_validation"
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        output = args.work_root / "results" / "fine_cfd"
        run(
            [
                sys.executable, str(args.pipeline / "export_cases.py"),
                "--work-root", str(args.work_root),
                "--dataset", str(args.dataset),
                "--airfoils", str(args.airfoils),
                "--output", str(output),
                "--cases", *DEFAULT_CASES,
            ],
            log_path,
        )
        for case in DEFAULT_CASES:
            shutil.copytree(args.work_root / "cases" / case, output / "cases" / case)
        write_checksums(output)
        status["stage"] = "copy_to_persistent_storage"
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        if args.persistent_output.exists():
            raise FileExistsError(f"Refusing to overwrite {args.persistent_output}")
        args.persistent_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(output, args.persistent_output)
        run(["sha256sum", "-c", "SHA256SUMS.txt"], log_path, cwd=args.persistent_output)
        status = {"stage": "complete", "passed": True, "output": str(args.persistent_output)}
    except Exception as error:
        status = {"stage": status["stage"], "passed": False, "error": f"{type(error).__name__}: {error}"}
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

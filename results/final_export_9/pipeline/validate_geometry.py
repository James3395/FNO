from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geometry import load_airfoil, point_in_airfoil


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-npz", type=Path, required=True)
    parser.add_argument("--airfoil", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    xs = -0.5 + (np.arange(128, dtype=np.float64) + 0.5) / 64.0
    ys = -1.0 + (np.arange(128, dtype=np.float64) + 0.5) / 64.0
    regenerated = point_in_airfoil(xs, ys, load_airfoil(args.airfoil))
    source = np.load(args.source_npz)["a"][2] > 0.5
    mismatch = int(np.count_nonzero(source != regenerated))
    intersection = int(np.count_nonzero(source & regenerated))
    union = int(np.count_nonzero(source | regenerated))
    report = {
        "source_file": args.source_npz.name,
        "source_solid_pixels": int(source.sum()),
        "regenerated_solid_pixels": int(regenerated.sum()),
        "mismatch_pixels": mismatch,
        "mismatch_fraction": mismatch / source.size,
        "solid_iou": intersection / union if union else 1.0,
        "tolerance_fraction": 0.005,
        "passed": mismatch / source.size <= 0.005,
        "method": "periodic cubic spline through authoritative UIUC coordinates; original 128 pixel centers",
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

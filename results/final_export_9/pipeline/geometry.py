from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline


def load_airfoil(path: Path) -> np.ndarray:
    coords = np.loadtxt(path, skiprows=1)
    if np.max(np.abs(coords[0] - coords[-1])) < 1e-6:
        coords = coords[:-1]
    return coords


def dense_spline(coords: np.ndarray, samples_per_segment: int = 12) -> np.ndarray:
    closed = np.vstack([coords, coords[0]])
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    spline = make_interp_spline(distances, closed, k=3, bc_type="periodic")
    count = len(coords) * samples_per_segment
    return spline(np.linspace(0.0, distances[-1], count, endpoint=False))


def point_in_airfoil(xs: np.ndarray, ys: np.ndarray, coords: np.ndarray) -> np.ndarray:
    polygon = dense_spline(coords)
    polygon = np.vstack([polygon, polygon[0]])
    x = xs[:, None]
    y = ys[None, :]
    inside = np.zeros((len(xs), len(ys)), dtype=bool)
    for start, end in zip(polygon[:-1], polygon[1:]):
        x0, y0 = start
        x1, y1 = end
        if y0 == y1:
            continue
        crosses = (y0 > y) != (y1 > y)
        inside ^= crosses & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return inside


def paired_point_in_airfoil(xs: np.ndarray, ys: np.ndarray, coords: np.ndarray) -> np.ndarray:
    polygon = dense_spline(coords)
    polygon = np.vstack([polygon, polygon[0]])
    x, y = np.broadcast_arrays(np.asarray(xs), np.asarray(ys))
    inside = np.zeros(x.shape, dtype=bool)
    for start, end in zip(polygon[:-1], polygon[1:]):
        x0, y0 = start
        x1, y1 = end
        if y0 == y1:
            continue
        crosses = (y0 > y) != (y1 > y)
        inside ^= crosses & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return inside

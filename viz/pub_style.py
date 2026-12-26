"""Publication-grade Matplotlib styling for GeoMSFNO.

Follows scientific-visualization guardrails:
- Okabe-Ito colorblind-safe qualitative palette with >= 3:1 contrast on white
- Perceptually uniform sequential/diverging colormaps (replaces legacy 'jet')
- Redundant visual cues (color + marker/linestyle)
- Clean typography, constrained layout, editable PDF TrueType fonts (Type 42)
- 600 DPI raster PNG + vector PDF export
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe palette (high contrast on white background)
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#1A1A1A",
    "grey": "#666666",
    "lightgrey": "#D9D9D9",
}

PALETTE_CYCLE: Tuple[str, ...] = (
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["green"],
    OKABE_ITO["purple"],
    OKABE_ITO["orange"],
    OKABE_ITO["sky"],
    OKABE_ITO["black"],
)

# Perceptually uniform colormaps (strictly replacing 'jet')
CMAP_FIELD_SEQ = "viridis"      # Velocity / magnitude fields
CMAP_FIELD_DIV = "RdBu_r"       # Signed pressure, divergence, signed error
CMAP_ERROR_MAG = "magma"        # Absolute error magnitude (|pred - true|)
SOLID_MASK_COLOR = "#D8DCE0"    # Neutral light slate for solid airfoil interior

PUB_RC: Dict[str, object] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "semibold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 9.5,
    "axes.labelweight": "normal",
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#2B2B2B",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E2E6EA",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.85,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "legend.fontsize": 8.2,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D0D7DE",
    "legend.borderpad": 0.45,
    "legend.handlelength": 1.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.0,
    "axes.prop_cycle": mpl.cycler(color=PALETTE_CYCLE),
}


@contextmanager
def pub_style(overrides: Dict[str, object] | None = None):
    """Scoped Matplotlib context for publication-ready figures."""
    rc = dict(PUB_RC)
    if overrides:
        rc.update(overrides)
    with mpl.rc_context(rc):
        yield


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.11, y: float = 1.06) -> None:
    """Add bold lowercase panel identifier '(a)', '(b)', etc."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
    )


def get_masked_cmap(name: str = CMAP_FIELD_SEQ):
    """Return colormap with explicit neutral grey for masked solid cells."""
    return mpl.colormaps[name].with_extremes(bad=SOLID_MASK_COLOR)


def save_pub_figure(
    fig: plt.Figure,
    out_paths: Iterable[Path],
    formats: Tuple[str, ...] = ("png", "pdf"),
    dpi: int = 600,
) -> None:
    """Save figure at 600 DPI PNG and vector PDF to one or more output stems."""
    for stem in out_paths:
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            target = stem.with_suffix(f".{fmt}")
            fig.savefig(target, dpi=dpi if fmt == "png" else None)
    plt.close(fig)

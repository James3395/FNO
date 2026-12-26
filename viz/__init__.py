"""可视化包。"""
from .plots import (
    plot_loss_curves,
    plot_field_comparison,
    plot_error_histograms,
    plot_condition_comparison,
    plot_ablation_bar,
    plot_error_vs_param,
    plot_parity_scatter,
    plot_parity_centered,
    plot_spatial_error_maps,
    plot_error_cdf,
    plot_grouped_box,
    plot_divergence_map,
    plot_velocity_profiles,
    plot_cp_profile,
    plot_forces_scatter,
    FIELD_LABELS,
)

__all__ = [
    "plot_loss_curves", "plot_field_comparison", "plot_error_histograms",
    "plot_condition_comparison", "plot_ablation_bar", "plot_error_vs_param",
    "plot_parity_scatter", "plot_parity_centered", "plot_spatial_error_maps",
    "plot_error_cdf", "plot_grouped_box", "plot_divergence_map",
    "plot_velocity_profiles", "plot_cp_profile", "plot_forces_scatter",
    "FIELD_LABELS",
]

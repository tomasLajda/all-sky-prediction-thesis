"""Predicted-vs-true scatter plots and error distribution histograms.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from config import cfg

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure
    from numpy.typing import NDArray

# Returns residuals and R^2 for scatter plot annotation.
def scatter_statistics(y_true: NDArray[np.floating], y_pred: NDArray[np.floating]) -> tuple[NDArray[np.float64], float]:
    y_true_float = y_true.astype(np.float64)
    errors = y_pred.astype(np.float64) - y_true_float
    ss_res = np.sum(errors**2)
    ss_tot = np.sum((y_true_float - y_true_float.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    return errors, r2

# Draws an identity-line scatter panel.
def plot_identity_scatter(
    ax: plt.Axes,
    y_true: NDArray[np.floating],
    y_pred: NDArray[np.floating],
    feature_name: str,
    horizon_label: str,
    unit: str,
    r2: float,
) -> None:
    ax.scatter(
        y_true,
        y_pred,
        s=cfg.scatter_size,
        alpha=cfg.scatter_alpha,
        color=cfg.model_color,
        edgecolors='none',
    )
    limits = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(limits, limits, color=cfg.identity_color, linestyle='--', linewidth=1.2, label='Ideal')
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect('equal', adjustable='box')

    axis_label = f'{feature_name} [{unit}]' if unit else feature_name
    ax.set_xlabel(f'True {axis_label}')
    ax.set_ylabel(f'Predicted {axis_label}')
    ax.set_title(f'{feature_name} @ {horizon_label}')
    ax.legend(loc='upper left')
    ax.text(
        0.95,
        0.05,
        f'$R^2 = {r2:.3f}$',
        transform=ax.transAxes,
        ha='right',
        va='bottom',
        fontsize=cfg.legend_size,
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.8', alpha=0.9),
    )

# Plots a scatter panel (left) and error distribution histogram (right) in one figure.
def plot_scatter_with_errors(
    y_true: NDArray[np.floating],
    y_pred: NDArray[np.floating],
    feature_name: str,
    horizon_label: str,
    unit: str = '',
    save_path: Path | None = None,
) -> Figure:
    errors, r2 = scatter_statistics(y_true, y_pred)

    fig, (ax_scatter, ax_hist) = plt.subplots(
        1, 2, figsize=(cfg.fig_width * 1.1, cfg.fig_height * 0.75)
    )

    plot_identity_scatter(ax_scatter, y_true, y_pred, feature_name, horizon_label, unit, r2)

    error_label = f'Error [{unit}]' if unit else 'Error'
    ax_hist.hist(errors, bins=cfg.hist_bins, color=cfg.model_color, edgecolor='white', linewidth=0.5)
    ax_hist.axvline(0, color=cfg.baseline_color, linestyle='--', linewidth=1.0)
    ax_hist.set_xlabel(error_label)
    ax_hist.set_ylabel('Count')
    ax_hist.set_title(f'{feature_name} Error Distribution @ {horizon_label}')
    ax_hist.text(
        0.95,
        0.95,
        f'$\\mu = {errors.mean():.2f}$\n$\\sigma = {errors.std():.2f}$',
        transform=ax_hist.transAxes,
        ha='right',
        va='top',
        fontsize=cfg.legend_size,
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.8', alpha=0.9),
    )

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig

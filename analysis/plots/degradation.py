"""Metric-vs-horizon degradation curves with persistence baseline.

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

# Plots metric vs horizon for model and persistence baseline.
def plot_degradation_curve(
    horizon_labels: list[str],
    model_scores: NDArray[np.floating],
    baseline_scores: NDArray[np.floating],
    metric_name: str,
    save_path: Path | None = None,
) -> Figure:
    x = np.arange(len(horizon_labels))
    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))

    ax.plot(
        x,
        model_scores,
        color=cfg.model_color,
        linestyle=cfg.model_linestyle,
        marker='o',
        label='Model',
    )
    ax.plot(
        x,
        baseline_scores,
        color=cfg.baseline_color,
        linestyle=cfg.baseline_linestyle,
        marker='s',
        label='Persistence',
    )

    ax.set_xticks(x)
    ax.set_xticklabels(horizon_labels)
    ax.set_xlabel('Forecast Horizon')
    ax.set_ylabel(metric_name)
    ax.set_title(f'{metric_name} Degradation over Horizon')
    ax.legend()

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return fig


# Plots aligned degradation curves for multiple models with different horizon grids.
def plot_multi_model_degradation_aligned(
    model_results: dict[str, tuple[list[int], NDArray[np.floating]]],
    baseline_results: dict[str, tuple[list[int], NDArray[np.floating]]] | None,
    metric_name: str,
    xlabel: str = 'Forecast Horizon [seconds]',
    convert_to_seconds: bool = True,
    lower_is_better: bool = True,
    title: str | None = None,
    save_path: Path | None = None,
) -> Figure:
    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))

    def to_seconds(horizons: list[int]) -> list[int]:
        if len(horizons) == 3 and max(horizons) <= 10:
            return [60 * (idx + 1) for idx in range(len(horizons))]
        return horizons

    all_x_values: list[int] = []
    non_primary_idx = 0

    for index, (name, (minutes, scores)) in enumerate(model_results.items()):
        lowered_name = name.lower()
        if 'p6' in lowered_name or 'final' in lowered_name:
            color = cfg.model_color
        else:
            color = cfg.feature_color(2 + non_primary_idx)
            non_primary_idx += 1
        x_values = to_seconds(minutes) if convert_to_seconds else minutes
        all_x_values.extend(x_values)
        ax.plot(x_values, scores, color=color, linestyle='-', marker='o', label=name)

    if baseline_results is not None:
        for name, (minutes, scores) in baseline_results.items():
            x_values = to_seconds(minutes) if convert_to_seconds else minutes
            all_x_values.extend(x_values)
            ax.plot(
                x_values,
                scores,
                color=cfg.baseline_color,
                linestyle=cfg.baseline_linestyle,
                marker='^',
                label=name,
                alpha=0.9,
            )

    if all_x_values:
        ax.set_xticks(sorted(set(all_x_values)))

    ax.set_xlabel(xlabel)
    y_label = f'{metric_name} (lower is better)' if lower_is_better else metric_name
    ax.set_ylabel(y_label)
    all_names = list(model_results.keys()) + (list(baseline_results.keys()) if baseline_results else [])
    ax.set_title(title or f'{metric_name}: ' + ' vs '.join(all_names))
    ax.legend()

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return fig

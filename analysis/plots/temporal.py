"""Temporal and sky-condition transition analysis plots.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import cfg
from plots.dataset_analysis import SKY_CONDITIONS

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure

# Plots mean metric per hour-of-day with a persistence reference.
def plot_ssim_by_hour(
    df: pd.DataFrame,
    horizon_col: str,
    persist_col: str,
    model_name: str = 'Model',
    metric_name: str = 'SSIM',
    higher_is_better: bool = True,
    horizon_label: str | None = None,
    save_path: Path | None = None,
) -> Figure:
    grouped = df.groupby('hour')[horizon_col]
    hours = sorted(grouped.groups.keys())
    means = np.array([grouped.get_group(h).mean() for h in hours])
    stds = np.array([grouped.get_group(h).std() for h in hours])
    persist_mean = df[persist_col].mean()

    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))
    ax.plot(hours, means, color=cfg.model_color, marker='o', linewidth=1.5, label='Model mean')
    ax.fill_between(hours, means - stds, means + stds, color=cfg.model_color, alpha=0.2, label='+/-1 std')
    ax.axhline(persist_mean, color=cfg.baseline_color, linestyle='--', linewidth=1.2, label=f'Persistence mean ({persist_mean:.3f})')
    ax.set_xticks(hours)
    resolved_horizon = horizon_label or (f"t+{horizon_col.split('_t')[-1]}" if '_t' in horizon_col else horizon_col)
    direction = 'higher is better' if higher_is_better else 'lower is better'
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel(f'{metric_name} ({direction})')
    ax.set_title(f'{model_name}: {metric_name} by Hour of Day ({resolved_horizon})')
    ax.legend()
    ax.grid(axis='y', alpha=cfg.grid_alpha)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig

# Annotated heatmap showing mean metric by input to target sky condition transition.
def plot_condition_transition_heatmap(
    df: pd.DataFrame,
    metric_col: str,
    save_path: Path | None = None,
) -> Figure:
    n = len(SKY_CONDITIONS)
    grid_mean = np.full((n, n), np.nan)
    grid_count = np.zeros((n, n), dtype=int)
    for i, c_in in enumerate(SKY_CONDITIONS):
        for j, c_tgt in enumerate(SKY_CONDITIONS):
            mask = (df['sky_condition'] == c_in) & (df['sky_condition_target'] == c_tgt)
            count = mask.sum()
            grid_count[i, j] = count
            if count > 0:
                grid_mean[i, j] = df.loc[mask, metric_col].mean()

    fig, ax = plt.subplots(figsize=(cfg.fig_height, cfg.fig_height))
    cmap = plt.get_cmap('RdYlGn').copy()
    cmap.set_bad(color='lightgray')
    finite = grid_mean[np.isfinite(grid_mean)]
    if finite.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = float(finite.min()), float(finite.max())
    im = ax.imshow(grid_mean, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')

    for i in range(n):
        for j in range(n):
            if not np.isnan(grid_mean[i, j]):
                ax.text(j, i, f'{grid_mean[i, j]:.3f}\n(n={grid_count[i, j]:,})',
                        ha='center', va='center', fontsize=cfg.tick_size,
                        color='black' if 0.3 < grid_mean[i, j] < 0.8 else 'white')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(SKY_CONDITIONS, rotation=30, ha='right')
    ax.set_yticklabels(SKY_CONDITIONS)
    ax.set_xlabel('Target Sky Condition')
    ax.set_ylabel('Input Sky Condition')
    ax.set_title(f'Mean {metric_col} by Condition Transition')
    fig.colorbar(im, ax=ax, label=f'Mean {metric_col}', shrink=0.85)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig

"""Sky-condition and dataset-composition analysis plots.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import cfg

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure
    from numpy.typing import NDArray

SKY_CONDITIONS = ['Clear', 'Mostly Clear', 'Partly Cloudy', 'Overcast']


# Classifies each sample into a sky-condition category by CSI value.
# Returns integer array: 0=Clear, 1=Mostly Clear, 2=Partly Cloudy, 3=Overcast.
def classify_sky_condition(csi: NDArray[np.floating]) -> NDArray[np.intp]:
    labels = np.full(len(csi), 3, dtype=np.intp)
    labels[csi >= 0.2] = 2
    labels[csi >= 0.5] = 1
    labels[csi >= 0.8] = 0
    return labels


def sky_colors() -> list[str]:
    # Clear=green, Mostly Clear=cyan, Partly Cloudy=yellow, Overcast=red
    return [cfg.feature_color(index) for index in (2, 1, 3, 4)]


# Split colors for train, val and test.
SPLIT_COLORS = [cfg.feature_colors[0], cfg.feature_colors[2], cfg.feature_colors[4]]


# Plots sky-condition breakdown per dataset split as grouped and stacked bar charts.
def plot_split_sky_condition_comparison(
    splits_csi: dict[str, NDArray[np.floating]],
    save_path: Path | None = None,
) -> Figure:
    sky_colors = sky_colors()
    split_names = list(splits_csi.keys())
    n_splits = len(split_names)
    n_conds = len(SKY_CONDITIONS)

    fractions = np.zeros((n_splits, n_conds))
    for s_idx, name in enumerate(split_names):
        labels = classify_sky_condition(splits_csi[name])
        counts = np.array([(labels == ci).sum() for ci in range(n_conds)])
        fractions[s_idx] = counts / counts.sum() * 100

    fig, (ax_group, ax_stack) = plt.subplots(1, 2, figsize=(cfg.fig_width, cfg.fig_height))

    x = np.arange(n_conds)
    bar_width = 0.7 / n_splits
    split_colors = SPLIT_COLORS[:n_splits]
    for s_idx, (name, color) in enumerate(zip(split_names, split_colors)):
        offset = (s_idx - n_splits / 2 + 0.5) * bar_width
        ax_group.bar(x + offset, fractions[s_idx], bar_width,
                     label=name.capitalize(), color=color, alpha=0.85, edgecolor='white')
    ax_group.set_xticks(x)
    ax_group.set_xticklabels(SKY_CONDITIONS, fontsize=cfg.tick_size)
    ax_group.set_ylabel('Fraction of split [%]')
    ax_group.set_title('Sky Condition per Split')
    ax_group.legend(fontsize=cfg.legend_size)

    bottoms = np.zeros(n_splits)
    for ci, (cond, color) in enumerate(zip(SKY_CONDITIONS, sky_colors)):
        vals = fractions[:, ci]
        ax_stack.bar(split_names, vals, bottom=bottoms, label=cond,
                     color=color, alpha=0.85, edgecolor='white')
        for s_idx, (val, bot) in enumerate(zip(vals, bottoms)):
            if val > 3:
                ax_stack.text(s_idx, bot + val / 2, f'{val:.1f}%',
                               ha='center', va='center', fontsize=cfg.tick_size - 1, color='white')
        bottoms += vals
    ax_stack.set_ylabel('Fraction [%]')
    ax_stack.set_ylim(0, 100)
    ax_stack.set_xticklabels([s.capitalize() for s in split_names])
    ax_stack.set_title('Sky Condition Distribution')
    ax_stack.legend(fontsize=cfg.legend_size, loc='upper right')

    fig.suptitle('Sky Condition by Dataset Split', fontsize=cfg.suptitle_size)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


# Plots violin plots of each meteorological feature per dataset split.
def plot_feature_distributions_by_split(
    splits_features: dict[str, NDArray[np.floating]],
    feature_names: list[str],
    units: list[str] | None = None,
    save_path: Path | None = None,
) -> Figure:
    if units is None:
        units = [''] * len(feature_names)

    split_names = list(splits_features.keys())
    n_features = len(feature_names)
    split_colors = SPLIT_COLORS[:len(split_names)]

    fig, axes = plt.subplots(1, n_features, figsize=(3.5 * n_features, 5))
    if n_features == 1:
        axes = [axes]

    for f_idx, (ax, fname, unit) in enumerate(zip(axes, feature_names, units)):
        rows = []
        for name, arr in splits_features.items():
            for val in arr[:, f_idx]:
                rows.append({'Split': name.capitalize(), 'value': val})
        df = pd.DataFrame(rows)
        split_order = [s.capitalize() for s in split_names]
        palette = {s.capitalize(): c for s, c in zip(split_names, split_colors)}
        sns.violinplot(
            data=df, x='Split', y='value', hue='Split', order=split_order,
            palette=palette, legend=False, inner='quartile', linewidth=0.8, ax=ax,
        )
        label = f'{fname} [{unit}]' if unit else fname
        ax.set_ylabel(label if f_idx == 0 else '')
        ax.set_xlabel('')
        ax.set_title(fname)
        ax.tick_params(axis='x', labelsize=cfg.tick_size)

    fig.suptitle('Feature Distributions by Dataset Split', fontsize=cfg.suptitle_size)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


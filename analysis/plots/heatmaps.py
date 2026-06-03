"""Absolute pixel-difference heatmaps for spatial error inspection.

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

# Plots ground truth, prediction, and diff heatmaps for all horizons.
def plot_multi_horizon_heatmaps(
    gt_images: NDArray[np.uint8],
    pred_images: NDArray[np.uint8],
    horizon_labels: list[str],
    cmap: str | None = None,
    save_path: Path | None = None,
) -> Figure:
    if cmap is None:
        cmap = cfg.heatmap_cmap

    n_horizons = len(horizon_labels)
    fig, axes = plt.subplots(3, n_horizons, figsize=(3.0 * n_horizons, 4.5))
    if n_horizons == 1:
        axes = axes[:, np.newaxis]

    row_titles = ['Ground Truth', 'Prediction', 'Difference']

    for horizon_index in range(n_horizons):
        diff = np.abs(gt_images[horizon_index].astype(np.float64) - pred_images[horizon_index].astype(np.float64))
        error_map = diff.mean(axis=-1)

        axes[0, horizon_index].imshow(gt_images[horizon_index])
        axes[0, horizon_index].set_title(horizon_labels[horizon_index], fontsize=cfg.tick_size)
        axes[0, horizon_index].axis('off')

        axes[1, horizon_index].imshow(pred_images[horizon_index])
        axes[1, horizon_index].axis('off')

        im = axes[2, horizon_index].imshow(error_map, cmap=cmap, vmin=0, vmax=255)
        axes[2, horizon_index].axis('off')

    for row_index, title in enumerate(row_titles):
        axes[row_index, 0].text(
            -0.18,
            0.5,
            title,
            transform=axes[row_index, 0].transAxes,
            rotation=90,
            va='center',
            ha='center',
            fontsize=cfg.label_size,
        )

    cax = fig.add_axes([0.075, 0.95, 0.2, 0.03])
    cbar = fig.colorbar(im, cax=cax, orientation='horizontal', label='Pixel Error')
    cbar.set_ticks([0, 255])
    cbar.set_ticklabels(['0', '255'])

    fig.suptitle('Spatial Error Across Horizons')
    fig.subplots_adjust(hspace=0.15, wspace=0.05, top=0.80)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return fig

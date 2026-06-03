"""Centralized thesis plot configuration and colorblind-friendly palette.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import matplotlib as mpl
from pydantic import BaseModel, ConfigDict

# Tol bright palette.
PALETTE = {
    'blue': '#4477AA',
    'cyan': '#66CCEE',
    'green': '#228833',
    'yellow': '#CCBB44',
    'red': '#EE6677',
    'purple': '#AA3377',
    'grey': '#BBBBAA',
}

# Publication-quality matplotlib configuration for thesis figures.
class ThesisPlotConfig(BaseModel):

    model_config = ConfigDict(frozen=True)

    # Font sizes.
    title_size: int = 14
    label_size: int = 12
    tick_size: int = 10
    legend_size: int = 10
    suptitle_size: int = 16

    # Output.
    dpi: int = 300
    fig_width: float = 10.0
    fig_height: float = 6.0
    savefig_format: str = 'pdf'

    # Semantic color mapping.
    model_color: str = PALETTE['blue']
    baseline_color: str = PALETTE['red']
    identity_color: str = PALETTE['red']
    heatmap_cmap: str = 'inferno'

    # Per-feature colors: GHI, RH, T, SZA, CSI.
    feature_colors: tuple[str, ...] = (
        PALETTE['blue'],
        PALETTE['cyan'],
        PALETTE['green'],
        PALETTE['yellow'],
        PALETTE['red'],
    )

    # Line styles.
    model_linestyle: str = '-'
    baseline_linestyle: str = '--'

    # Misc.
    grid_alpha: float = 0.3
    scatter_alpha: float = 0.35
    scatter_size: float = 8.0
    hist_bins: int = 50

    # Sets matplotlib rcParams for consistent plot styling.
    def apply(self) -> None:
        mpl.rcParams.update({
            # font
            'font.family': 'serif',
            'font.size': self.label_size,
            'axes.titlesize': self.title_size,
            'axes.labelsize': self.label_size,
            'xtick.labelsize': self.tick_size,
            'ytick.labelsize': self.tick_size,
            'legend.fontsize': self.legend_size,
            'figure.titlesize': self.suptitle_size,

            # figure
            'figure.figsize': (self.fig_width, self.fig_height),
            'figure.dpi': self.dpi,
            'savefig.dpi': self.dpi,
            'savefig.format': self.savefig_format,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1,

            # axes
            'axes.linewidth': 0.8,
            'axes.grid': True,
            'grid.alpha': self.grid_alpha,
            'grid.linewidth': 0.5,

            # legend
            'legend.frameon': True,
            'legend.framealpha': 0.9,
            'legend.edgecolor': '0.8',

            # lines
            'lines.linewidth': 1.8,
            'lines.markersize': 5,

            # images
            'image.cmap': self.heatmap_cmap,
        })

    def feature_color(self, index: int) -> str:
        """Return a color for the given feature index, cycling if needed."""
        return self.feature_colors[index % len(self.feature_colors)]

# Singleton config instance.
cfg = ThesisPlotConfig()

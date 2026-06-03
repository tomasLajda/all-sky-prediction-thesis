"""Shared table utilities for analysis notebooks.

Author: Tomas Lajda - xlajdat00.

"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import cfg


# Builds a wide DataFrame indexed by source with one column per horizon and an optional Mean column.
def to_horizon_table(
    horizon_labels: list[str],
    series_map: dict[str, np.ndarray | list[float]],
    include_mean: bool = True,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for source, values in series_map.items():
        arr = np.asarray(values, dtype=float)
        row: dict[str, float | str] = {'Source': source}
        for idx, label in enumerate(horizon_labels):
            row[label] = float(arr[idx])
        if include_mean:
            row['Mean'] = float(np.mean(arr))
        rows.append(row)
    return pd.DataFrame(rows).set_index('Source')


# Applies consistent notebook table styling with directional color gradients.
def style_metric_table(
    df: pd.DataFrame,
    caption: str,
    precision: int = 4,
    higher_is_better: list[str] | None = None,
    lower_is_better: list[str] | None = None,
    format_overrides: dict[str, str] | None = None,
) -> pd.io.formats.style.Styler:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    
    fmt = {c: f'{{:.{precision}f}}' for c in numeric_cols}
    if format_overrides:
        fmt.update(format_overrides)
    styler = df.style.format(fmt).set_caption(caption)

    higher_cols = list(higher_is_better) if higher_is_better is not None else []
    if higher_cols:
        cols = [c for c in higher_cols if c in df.columns]
        if cols:
            styler = styler.background_gradient(cmap='RdYlGn', subset=cols, axis=0)

    lower_cols = list(lower_is_better) if lower_is_better is not None else []
    if lower_cols:
        cols = [c for c in lower_cols if c in df.columns]
        if cols:
            styler = styler.background_gradient(cmap='RdYlGn_r', subset=cols, axis=0)

    return styler.set_table_styles(
        [
            {'selector': 'caption', 'props': [('font-size', f'{cfg.title_size}px'), ('font-weight', 'bold')]},
            {'selector': 'th', 'props': [('text-align', 'center'), ('font-size', f'{cfg.tick_size}px')]},
            {'selector': 'td', 'props': [('text-align', 'right'), ('font-size', f'{cfg.tick_size}px')]},
        ]
    )

# Returns integer ranking columns for selected metric columns.
def rank_table(df: pd.DataFrame, metric_cols: list[str], ascending: bool = True) -> pd.DataFrame:
    ranked = df.copy()
    for col in metric_cols:
        if col in ranked.columns:
            ranked[f'{col} rank'] = ranked[col].rank(method='min', ascending=ascending).astype(int)
    return ranked

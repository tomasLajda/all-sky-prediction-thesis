"""Shared data loaders for analysis notebooks.

Centralises CSV loading logic used across multiple notebooks to avoid duplication.
Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import yaml

from models_registry import FEATURE_TO_META_COL, METEO_FEATURES

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Loads per-channel color stats from YAML.
def load_color_stats(yaml_path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    with Path.open(yaml_path) as f:
        data = yaml.safe_load(f)
    mean = np.array([data['mean']['R'], data['mean']['G'], data['mean']['B']], dtype=np.float64)
    std  = np.array([data['std']['R'],  data['std']['G'],  data['std']['B']],  dtype=np.float64)
    return mean, std

# Loads meteo predictions into (y_true, y_pred) arrays of shape (N, K, F).
def load_meteo_predictions(
    csv_path: Path,
    n_horizons: int,
    features: list[str] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if features is None:
        features = METEO_FEATURES
    df = pd.read_csv(csv_path)
    n = len(df)
    y_true = np.zeros((n, n_horizons, len(features)), dtype=np.float64)
    y_pred = np.zeros_like(y_true)
    for k in range(n_horizons):
        for f, feat in enumerate(features):
            y_true[:, k, f] = df[f'true_t{k}_{feat}'].values
            y_pred[:, k, f] = df[f'pred_t{k}_{feat}'].values
    return y_true, y_pred

# Loads legacy single-step meteo predictions into (N, 1, F) arrays.
def load_legacy_single_step_predictions(
    csv_path: Path,
    features: list[str],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    df = pd.read_csv(csv_path)
    n = len(df)
    y_true = np.zeros((n, 1, len(features)), dtype=np.float64)
    y_pred = np.zeros_like(y_true)
    for f, feat in enumerate(features):
        y_true[:, 0, f] = df[f'true_{feat}'].values
        y_pred[:, 0, f] = df[f'pred_{feat}'].values
    return y_true, y_pred

# Loads meteo predictions for any model, handling the legacy format.
def load_all_meteo(
    model_info: dict,
    default_features: list[str] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if default_features is None:
        default_features = METEO_FEATURES
    features = model_info.get('features', default_features)
    csv_path = model_info['meteo_csv']
    if model_info.get('legacy_single_step', False):
        return load_legacy_single_step_predictions(csv_path, features)
    return load_meteo_predictions(csv_path, model_info['n_meteo_horizons'], features)

# Loads sequence meta CSV for a model, with fallback path.
def load_sequence_meta(model_info: dict) -> pd.DataFrame:
    meta_csv = model_info.get('seq_meta_csv') or (model_info['root'] / 'predictions_sequence_meta.csv')
    if not Path(meta_csv).exists():
        raise FileNotFoundError(f'Missing {meta_csv}. Run evaluate.py first.')
    return pd.read_csv(meta_csv)

# Returns last known meteo values for persistence baseline.
def load_last_meteo(meta_df: pd.DataFrame, features: list[str], n: int) -> NDArray[np.float64]:
    missing = [FEATURE_TO_META_COL[f] for f in features if FEATURE_TO_META_COL[f] not in meta_df.columns]
    if missing:
        raise ValueError(f'Missing columns in predictions_sequence_meta.csv: {missing}')
    return np.column_stack([
        meta_df[FEATURE_TO_META_COL[f]].to_numpy(dtype=np.float64)[:n]
        for f in features
    ])

# Loads image metrics CSV for a model, or None if missing.
def load_image_metrics(model_info: dict) -> pd.DataFrame | None:
    img_csv = model_info.get('img_csv')
    if img_csv is None or not Path(img_csv).exists():
        return None
    return pd.read_csv(img_csv)

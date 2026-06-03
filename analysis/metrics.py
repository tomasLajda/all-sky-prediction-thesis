"""Horizon-aware evaluation metrics for image and meteorological forecasting.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from skimage.metrics import structural_similarity


# Returns the mean over the sample axis for each forecast horizon.
def mean_over_horizon(values: NDArray[np.floating]) -> NDArray[np.float64]:
    return values.mean(axis=0)

# Mean SSIM per forecast horizon. Input shape: (N, K, H, W, C).
def ssim_per_horizon(
    y_true: NDArray[np.uint8],
    y_pred: NDArray[np.uint8],
) -> NDArray[np.float64]:
    n_samples, n_horizons = y_true.shape[:2]
    scores = np.zeros(n_horizons, dtype=np.float64)

    for k in range(n_horizons):
        horizon_scores = np.zeros(n_samples, dtype=np.float64)
        for i in range(n_samples):
            horizon_scores[i] = structural_similarity(
                y_true[i, k],
                y_pred[i, k],
                channel_axis=-1,
                data_range=255,
            )
        scores[k] = horizon_scores.mean()

    return scores

# Mean absolute error per forecast horizon. Input shape: (N, K, H, W, C).
def mae_per_horizon(
    y_true: NDArray[np.uint8],
    y_pred: NDArray[np.uint8],
) -> NDArray[np.float64]:
    diff = np.abs(y_true.astype(np.float64) - y_pred.astype(np.float64))
    return mean_over_horizon(diff)

# RMSE per forecast horizon. Input shape: (N, K, H, W, C).
def rmse_per_horizon(
    y_true: NDArray[np.uint8],
    y_pred: NDArray[np.uint8],
) -> NDArray[np.float64]:
    diff_sq = (y_true.astype(np.float64) - y_pred.astype(np.float64)) ** 2
    return np.array([np.sqrt(diff_sq[:, k].mean()) for k in range(diff_sq.shape[1])])

# Per-feature MAE at each horizon. Input: (N, K, F) arrays.
def feature_mae_per_horizon(
    y_true: NDArray[np.floating],
    y_pred: NDArray[np.floating],
    feature_names: list[str],
) -> dict[str, NDArray[np.float64]]:
    diff = np.abs(y_true.astype(np.float64) - y_pred.astype(np.float64))
    return {
        name: np.array([diff[:, k, f].mean() for k in range(diff.shape[1])])
        for f, name in enumerate(feature_names)
    }

# Per-feature RMSE at each horizon. Input: (N, K, F) arrays.
def feature_rmse_per_horizon(
    y_true: NDArray[np.floating],
    y_pred: NDArray[np.floating],
    feature_names: list[str],
) -> dict[str, NDArray[np.float64]]:
    diff_sq = (y_true.astype(np.float64) - y_pred.astype(np.float64)) ** 2
    return {
        name: np.array([
            np.sqrt(diff_sq[:, k, f].mean())
            for k in range(diff_sq.shape[1])
        ])
        for f, name in enumerate(feature_names)
    }

# Per-feature NRMSE at each horizon (RMSE divided by observed range).
def feature_nrmse_per_horizon(
    y_true: NDArray[np.floating],
    y_pred: NDArray[np.floating],
    feature_names: list[str],
) -> dict[str, NDArray[np.float64]]:
    rmse = feature_rmse_per_horizon(y_true, y_pred, feature_names)
    result: dict[str, NDArray[np.float64]] = {}

    for f, name in enumerate(feature_names):
        feat_vals = y_true[:, :, f].ravel()
        val_range = feat_vals.max() - feat_vals.min()
        if val_range == 0:
            result[name] = np.full_like(rmse[name], np.nan)
        else:
            result[name] = rmse[name] / val_range

    return result

# Repeats the last frame for all horizons as persistence baseline.
def persistence_baseline_images(
    last_frame: NDArray[np.uint8],
    n_horizons: int,
) -> NDArray[np.uint8]:
    return np.repeat(last_frame[:, np.newaxis], n_horizons, axis=1)

# Repeats the last meteo vector for all horizons as persistence baseline.
def persistence_baseline_meteo(
    last_meteo: NDArray[np.floating],
    n_horizons: int,
) -> NDArray[np.floating]:
    return np.repeat(last_meteo[:, np.newaxis], n_horizons, axis=1)

# CSI bin boundaries used for sky-condition stratification.
CSI_BINS: list[tuple[str, float, float]] = [
    ('clear', 0.8, 1.1),
    ('mostly_clear', 0.5, 0.8),
    ('partly_cloudy', 0.2, 0.5),
    ('overcast', 0.0, 0.2),
]

# Maps a CSI value to one of the four sky-condition strings.
def sky_condition_label(csi: float) -> str:
    if csi >= 0.8:
        return 'clear'
    if csi >= 0.5:
        return 'mostly_clear'
    if csi >= 0.2:
        return 'partly_cloudy'
    return 'overcast'

# Image metrics at one horizon, grouped by sky condition.
def image_metrics_per_horizon_per_condition(
    y_true: NDArray[np.uint8],
    y_pred: NDArray[np.uint8],
    csi_values: NDArray[np.floating],
    horizon_idx: int,
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for label, lo, hi in CSI_BINS:
        mask = (csi_values >= lo) & (csi_values < hi)
        if not mask.any():
            result[label] = {'ssim': float('nan'), 'mae': float('nan'), 'rmse': float('nan')}
            continue
        gt = y_true[mask, horizon_idx]
        pr = y_pred[mask, horizon_idx]
        n = gt.shape[0]
        ssim_scores = np.array([
            structural_similarity(gt[i], pr[i], channel_axis=-1, data_range=255)
            for i in range(n)
        ])
        diff = gt.astype(np.float64) - pr.astype(np.float64)
        result[label] = {
            'ssim': float(ssim_scores.mean()),
            'mae': float(np.abs(diff).mean()),
            'rmse': float(np.sqrt((diff ** 2).mean())),
        }
    return result

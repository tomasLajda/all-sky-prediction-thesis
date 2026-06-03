#!/usr/bin/env python
# coding: utf-8
# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: all_sky_eval
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Meteorological Evaluation
# Author: Tomas Lajda - xlajdat00
#
# Per-feature, per-horizon MAE/RMSE/NRMSE vs persistence baseline. Loads predictions_meteo.csv - no model run required.
#
# Sections:
# 1. Setup
# 2. Load predictions
# 3. MAE / RMSE / NRMSE tables
# 4. Scatter plots
# 5. Multi-model comparison
# 6. GHI MAE by sky condition
#
# ## 1. Setup

# %%
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from config import cfg
from loaders import load_all_meteo, load_last_meteo, load_sequence_meta
from metrics import (
    feature_mae_per_horizon,
    feature_nrmse_per_horizon,
    feature_rmse_per_horizon,
    persistence_baseline_meteo,
)
from models_registry import METEO_FEATURES, METEO_UNITS, MODELS, PRIMARY_MODEL
from paths import FIGURES_DIR, REPO_ROOT
from plots.dataset_analysis import SKY_CONDITIONS, classify_sky_condition
from plots.degradation import plot_multi_model_degradation_aligned
from plots.scatter import plot_scatter_with_errors
from table_utils import style_metric_table, to_horizon_table

cfg.apply()
print(f'Repo root: {REPO_ROOT}')
print(f'Figures dir: {FIGURES_DIR}')


# %%
for name, info in MODELS.items():
    if info.get('meteo_csv'):
        print(f'  {name}: {"found" if info["meteo_csv"].exists() else "MISSING"}')


# %% [markdown]
# ## 2. Load Meteorological Predictions
#
# Loads `predictions_meteo.csv` with columns `true_t{k}_{feat}` / `pred_t{k}_{feat}` into `(N, K, F)` arrays.

# %%
meteo_data = {}
for name, info in MODELS.items():
    if not info.get('meteo_csv') or not info['meteo_csv'].exists():
        print(f'{name}: predictions_meteo.csv not found, skipping.')
        continue
    yt, yp = load_all_meteo(info)
    features = info.get('features', METEO_FEATURES)
    meteo_data[name] = {'y_true': yt, 'y_pred': yp, 'features': features}
    print(f'{name}: {yt.shape[0]} samples, {yt.shape[1]} horizons')


# %% [markdown]
# ## 3. MAE / RMSE / NRMSE Tables
#
# Per-feature, per-horizon error metrics for the primary model vs persistence baseline.

# %%
p = meteo_data[PRIMARY_MODEL]
info = MODELS[PRIMARY_MODEL]

meta_df = load_sequence_meta(info)

n = min(len(meta_df), p['y_true'].shape[0], p['y_pred'].shape[0])
if n == 0:
    raise ValueError('No samples available after alignment with predictions_sequence_meta.csv.')

y_true_eval = p['y_true'][:n]
y_pred_eval = p['y_pred'][:n]

features_eval = info.get('features', METEO_FEATURES)
last_meteo = load_last_meteo(meta_df, features_eval, n)

mae_met = feature_mae_per_horizon(y_true_eval, y_pred_eval, METEO_FEATURES)
rmse_met = feature_rmse_per_horizon(y_true_eval, y_pred_eval, METEO_FEATURES)
nrmse_met = feature_nrmse_per_horizon(y_true_eval, y_pred_eval, METEO_FEATURES)

persist_meteo = persistence_baseline_meteo(last_meteo, info['n_meteo_horizons'])
mae_persist = feature_mae_per_horizon(y_true_eval, persist_meteo, METEO_FEATURES)
rmse_persist = feature_rmse_per_horizon(y_true_eval, persist_meteo, METEO_FEATURES)

print(f'Persistence check (MAE@first horizon per feature):')
for feat in features_eval:
    print(f'  {feat}: {mae_persist[feat][0]:.6f}')

# styled tables alongside the print output
mae_model_df  = to_horizon_table(info['meteo_horizon_labels'], {f: mae_met[f]   for f in features_eval})
mae_persist_df = to_horizon_table(info['meteo_horizon_labels'], {f: mae_persist[f] for f in features_eval})
rmse_model_df  = to_horizon_table(info['meteo_horizon_labels'], {f: rmse_met[f]  for f in features_eval})
rmse_persist_df = to_horizon_table(info['meteo_horizon_labels'], {f: rmse_persist[f] for f in features_eval})
nrmse_model_df  = to_horizon_table(info['meteo_horizon_labels'], {f: nrmse_met[f]  for f in features_eval})

display(style_metric_table(mae_model_df, caption=f'{PRIMARY_MODEL} MAE per Horizon', precision=2, lower_is_better=mae_model_df.columns))
display(style_metric_table(mae_persist_df, caption='Persistence MAE per Horizon', precision=2, lower_is_better=mae_persist_df.columns))
display(style_metric_table(rmse_model_df, caption=f'{PRIMARY_MODEL} RMSE per Horizon', precision=2, lower_is_better=rmse_model_df.columns))
display(style_metric_table(rmse_persist_df, caption='Persistence RMSE per Horizon', precision=2, lower_is_better=rmse_persist_df.columns))
display(style_metric_table(nrmse_model_df, caption=f'{PRIMARY_MODEL} NRMSE per Horizon', precision=2, lower_is_better=nrmse_model_df.columns))



# %% [markdown]
# ## 4. Scatter Plots
#
# Predicted vs actual for the primary model at first, middle, and last forecast horizons.

# %%
mi = MODELS[PRIMARY_MODEL]
d = meteo_data[PRIMARY_MODEL]
features = d.get('features', METEO_FEATURES)
tag = PRIMARY_MODEL.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '')
n_h = mi['n_meteo_horizons']
selected_horizons = sorted({0, n_h // 2, n_h - 1})
for k in selected_horizons:
    hlabel = mi['meteo_horizon_labels'][k]
    for f_idx, feat in enumerate(features):
        unit_idx = METEO_FEATURES.index(feat) if feat in METEO_FEATURES else f_idx
        fig = plot_scatter_with_errors(
            d['y_true'][:, k, f_idx], d['y_pred'][:, k, f_idx],
            feature_name=feat, horizon_label=hlabel, unit=METEO_UNITS[unit_idx],
            save_path=FIGURES_DIR / f'scatter_{tag}_{feat.lower()}_{hlabel}.pdf',
        )
        plt.show()
        plt.close(fig)


# %% [markdown]
# ## 5. Multi-Model Meteo Comparison
#
# Per-feature RMSE degradation curves for all models on a shared seconds-ahead x-axis,
# with persistence baseline where sequence metadata is available.

# %%
prepared = {}
for name, d in meteo_data.items():
    model_info = MODELS[name]
    features = d.get('features', METEO_FEATURES)
    minutes = [int(lbl.replace('t+', '')) for lbl in model_info['meteo_horizon_labels']]
    rmse_model = feature_rmse_per_horizon(d['y_true'], d['y_pred'], features)

    rmse_persist = None
    try:
        m_df = load_sequence_meta(model_info)
        n = min(len(m_df), d['y_true'].shape[0])
        if n > 0:
            last_m = load_last_meteo(m_df, features, n)
            persist_m = persistence_baseline_meteo(last_m, model_info['n_meteo_horizons'])
            rmse_persist = feature_rmse_per_horizon(d['y_true'][:n], persist_m, features)
    except (FileNotFoundError, ValueError) as exc:
        print(f'{name}: skipping persistence - {exc}')

    prepared[name] = {
        'minutes': minutes,
        'rmse_model': rmse_model,
        'rmse_persist': rmse_persist,
    }

for feat in METEO_FEATURES:
    model_results = {}
    baseline_results = {}

    for name, stats in prepared.items():
        if feat in stats['rmse_model']:
            model_results[name] = (stats['minutes'], stats['rmse_model'][feat])
        if stats['rmse_persist'] is not None and feat in stats['rmse_persist']:
            baseline_results['Persistence'] = (stats['minutes'], stats['rmse_persist'][feat])

    if not model_results:
        continue

    fig = plot_multi_model_degradation_aligned(
        model_results=model_results,
        baseline_results=baseline_results if baseline_results else None,
        metric_name=f'{feat} RMSE',
        save_path=FIGURES_DIR / f'multimodel_rmse_{feat.lower()}.pdf',
    )
    plt.show()
    plt.close(fig)

# %%
# cross-model RMSE mean summary table
cross_rows = []
for model_name, model_data in meteo_data.items():
    model_feats = model_data.get('features', METEO_FEATURES)
    rmse = feature_rmse_per_horizon(model_data['y_true'], model_data['y_pred'], model_feats)
    row = {'Model': model_name}
    for feature in model_feats:
        row[f'{feature} RMSE mean'] = float(np.mean(rmse[feature]))
    cross_rows.append(row)
cross_df = pd.DataFrame(cross_rows).set_index('Model').sort_index()
display(
    style_metric_table(
        cross_df,
        caption='Cross-Model Meteo RMSE Mean Comparison',
        precision=2,
        lower_is_better=list(cross_df.columns),
    )
)

# %% [markdown]
# ## 6. GHI MAE by Sky Condition
#
# Mean absolute error on GHI broken down by sky condition and forecast horizon.

# %%
if PRIMARY_MODEL not in meteo_data:
    print('Primary model data missing. Run section 2 first.')
else:
  p = meteo_data[PRIMARY_MODEL]
  info = MODELS[PRIMARY_MODEL]

  ghi_idx = METEO_FEATURES.index('GHI')
  csi_idx = METEO_FEATURES.index('CSI')

  csi_all = p['y_true'][:, 0, csi_idx]
  condition_labels = classify_sky_condition(csi_all)

  rows = []
  for cond_idx, cond_name in enumerate(SKY_CONDITIONS):
    mask = condition_labels == cond_idx
    row = {'Sky condition': cond_name}
    horizon_vals = []

    for h_idx, hlabel in enumerate(info['meteo_horizon_labels']):
      if np.any(mask):
        mae_val = float(np.mean(np.abs(
          p['y_true'][mask, h_idx, ghi_idx] - p['y_pred'][mask, h_idx, ghi_idx]
        )))
      else:
        mae_val = np.nan

      row[hlabel] = mae_val
      horizon_vals.append(mae_val)

    row['Mean across horizons'] = (
      float(np.nanmean(horizon_vals))
      if np.any(np.isfinite(horizon_vals))
      else np.nan
    )
    rows.append(row)

  ghi_mae_by_condition = pd.DataFrame(rows).set_index('Sky condition')

  display(
    style_metric_table(
      ghi_mae_by_condition,
      caption='GHI MAE by Sky Condition and Horizon',
      precision=2,
      lower_is_better=ghi_mae_by_condition.columns,
    )
  )


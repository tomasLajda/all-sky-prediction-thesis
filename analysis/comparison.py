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
# # Model Comparison
# Author: Tomas Lajda - xlajdat00
#
# Cross-model RMSE comparison, training history, and legacy model comparison.
#
# **Sections:**
# 1. Setup
# 2. Cross-model RMSE degradation
# 3. Training history
# 4. Training summary table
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
from metrics import feature_rmse_per_horizon, persistence_baseline_meteo
from models_registry import METEO_FEATURES, MODELS, PRIMARY_MODEL
from paths import FIGURES_DIR, REPO_ROOT
from plots.degradation import plot_multi_model_degradation_aligned
from plots.training import load_tensorboard_scalars, plot_multi_run_comparison, plot_training_curves, training_summary_table
from table_utils import style_metric_table

cfg.apply()
print(f'Repo root: {REPO_ROOT}')
print(f'Figures dir: {FIGURES_DIR}')


# %%
meteo_data = {}
for name, info in MODELS.items():
    if not info.get('meteo_csv') or not info['meteo_csv'].exists():
        print(f'{name}: CSV not found, skipping.')
        continue

    yt, yp = load_all_meteo(info)
    features = info.get('features', METEO_FEATURES)
    meteo_data[name] = {'y_true': yt, 'y_pred': yp, 'features': features}
    print(f'{name}: {yt.shape[0]} samples, {yt.shape[1]} horizons')


# %% [markdown]
# ## 2. Cross-Model RMSE Degradation
#
# Per-feature RMSE over forecast time for all models on a shared seconds-ahead x-axis,
# with persistence baseline where sequence metadata is available.


# %%
prepared = {}
for name, d in meteo_data.items():
    model_info = MODELS[name]
    minutes = [int(lbl.replace('t+', '')) for lbl in model_info['meteo_horizon_labels']]
    rmse_model = feature_rmse_per_horizon(d['y_true'], d['y_pred'], d['features'])

    rmse_persist = None
    try:
        meta_df = load_sequence_meta(model_info)
        n = min(len(meta_df), d['y_true'].shape[0])
        if n > 0:
            last_m = load_last_meteo(meta_df, d['features'], n)
            persist_m = persistence_baseline_meteo(last_m, model_info['n_meteo_horizons'])
            rmse_persist = feature_rmse_per_horizon(d['y_true'][:n], persist_m, d['features'])
    except (FileNotFoundError, ValueError) as exc:
        print(f'{name}: skipping persistence - {exc}')

    prepared[name] = {'minutes': minutes, 'rmse_model': rmse_model, 'rmse_persist': rmse_persist}

for feat in METEO_FEATURES:
    model_results = {}
    baseline_results = {}
    for name, stats in prepared.items():
        if feat in stats['rmse_model']:
            model_results[name] = (stats['minutes'], stats['rmse_model'][feat])
        if stats['rmse_persist'] is not None and feat in stats['rmse_persist']:
            baseline_results['Persistence'] = (stats['minutes'], stats['rmse_persist'][feat])

    if not model_results:
        print(f'{feat}: no data, skipping.')
        continue

    fig = plot_multi_model_degradation_aligned(
        model_results=model_results,
        baseline_results=baseline_results if baseline_results else None,
        metric_name=f'{feat} RMSE',
        save_path=FIGURES_DIR / f'comparison_rmse_{feat.lower()}.pdf',
    )
    plt.show()
    plt.close(fig)

# cross-model mean RMSE table
cross_rows = []
for name, d in meteo_data.items():
    rmse = feature_rmse_per_horizon(d['y_true'], d['y_pred'], d['features'])
    row = {'Model': name}
    for feature in d['features']:
        row[feature] = float(np.mean(rmse[feature]))
    cross_rows.append(row)

cross_df = pd.DataFrame(cross_rows).set_index('Model').sort_index()
display(
    style_metric_table(
        cross_df,
        caption='Cross-Model Mean RMSE (averaged over all horizons)',
        precision=2,
        lower_is_better=list(cross_df.columns),
    )
)


# %% [markdown]
# ## 3. Training History
#
# Loss and metric curves for the primary model, then convergence and learning-rate comparison across all models.

# %%
primary_log_dir = MODELS[PRIMARY_MODEL]['root'] / 'logs'
primary_scalars = load_tensorboard_scalars(primary_log_dir)

print(f'Train tags: {list(primary_scalars["train"].keys())}')
print(f'Val tags: {list(primary_scalars["val"].keys())}')

fig = plot_training_curves(
    primary_scalars,
    ['epoch_loss', 'epoch_img_output_loss', 'epoch_meteo_output_loss'],
    title=f'{PRIMARY_MODEL} \u2014 Loss Curves',
    save_path=FIGURES_DIR / 'training_loss_curves.pdf',
)
plt.show()

fig = plot_training_curves(
    primary_scalars,
    ['epoch_img_output_mae', 'epoch_meteo_output_rmse', 'epoch_learning_rate'],
    title=f'{PRIMARY_MODEL} \u2014 Metrics & Learning Rate',
    save_path=FIGURES_DIR / 'training_metric_curves.pdf',
)
plt.show()


# %%
all_runs = {}
for name, info in MODELS.items():
    log_dir = info['root'] / 'logs'
    if log_dir.exists():
        try:
            all_runs[name] = load_tensorboard_scalars(log_dir)
            n = len(next(iter(all_runs[name]['train'].values()))[0])
            print(f'{name}: {n} train epochs')
        except Exception as e:
            print(f'{name}: failed - {e}')
    else:
        print(f'{name}: logs not found')

for tag, title, fname in [
    ('epoch_loss', 'Total Loss', 'training_loss_comparison.pdf'),
    ('epoch_img_output_loss', 'Image Output Loss', 'training_img_loss_comparison.pdf'),
    ('epoch_meteo_output_loss', 'Meteo Output Loss', 'training_meteo_loss_comparison.pdf'),
    ('epoch_learning_rate', 'Learning Rate Evolution', 'training_learning_rate_comparison.pdf'),
]:
    runs_with_tag = {
        name: scalars
        for name, scalars in all_runs.items()
        if tag in scalars['train'] or tag in scalars.get('val', {})
    }
    if not runs_with_tag:
        print(f'No runs contain {tag}, skipping.')
        continue

    fig = plot_multi_run_comparison(
        runs_with_tag, tag, title=f'{title} (All Models)',
        save_path=FIGURES_DIR / fname,
    )
    plt.show()


# %% [markdown]
# ## 4. Training Summary Table
#
# Final-epoch loss and learning rate for each model.

# %%
if all_runs:
    summary_df = training_summary_table(all_runs)
    display(
        style_metric_table(
            summary_df,
            caption='Training Summary (final-epoch values)',
            precision=2,
            lower_is_better=[c for c in summary_df.columns if 'loss' in c],
        )
    )


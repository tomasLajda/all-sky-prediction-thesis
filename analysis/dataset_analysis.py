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
# # Dataset Split Analysis
# Author: Tomas Lajda - xlajdat00
#
# Analysis of train / val / test splits - sky conditions, feature distributions, temporal coverage.
# Also includes raw meteo dataset: correlation structure, GHI time series,
# and daily CSI vs training sequence coverage.
#
# Sections:
# 1. Setup
# 2. Raw meteo dataset
# 3. GHI time series sample
# 4. Daily CSI and sequence coverage
# 5. Split sizes and sky conditions
# 6. Feature distributions by split
# 7. Tabular summaries
#
# ## 1. Setup

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

from config import PALETTE, cfg
from models_registry import PRIMARY_MODEL_ROOT
from paths import FIGURES_DIR, REPO_ROOT
from plots.dataset_analysis import (
    SKY_CONDITIONS,
    classify_sky_condition,
    plot_feature_distributions_by_split,
    plot_split_sky_condition_comparison,
)
from table_utils import style_metric_table

cfg.apply()

DATA_DIR = PRIMARY_MODEL_ROOT / 'data'
PVAMM_CSV = REPO_ROOT / 'prediction' / 'data' / 'meteo_data' / 'PVAMM_processed.csv'

SPLIT_FEATURES = ['GHI', 'RH', 'T', 'SZA', 'CSI']
METEO_UNITS = ['W/m$^2$', '%', 'deg C', 'deg', '']

print(f'Repo root: {REPO_ROOT}')
print(f'Data dir: {DATA_DIR}')
print(f'Figures dir: {FIGURES_DIR}')
print('Imports ok.')


# %% [markdown]
# ## 2. Raw Meteo Dataset
#
# Correlation structure of the full processed meteo dataset (PVAMM_processed.csv).

# %%
df_meteo = None
if PVAMM_CSV.exists():
    df_meteo = pd.read_csv(PVAMM_CSV, parse_dates=['time'], index_col='time')
    print(f'Loaded {len(df_meteo):,} rows from {PVAMM_CSV.name}')
    display(df_meteo.describe().round(3))
else:
    print(f'PVAMM_processed.csv not found at {PVAMM_CSV}. Run prediction/src/analyse_meteo_dataset.py first.')

# %%
if df_meteo is not None:
    corr = df_meteo.corr()
    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, linewidths=0.4)
    ax.set_title('Correlation Heatmap - All Features')
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'meteo_correlation_all.pdf')
    plt.show()
    plt.close(fig)

# %%
if df_meteo is not None:
    subset = ['GHI', 'RH', 'T', 'CSI']
    corr_sub = df_meteo[subset].corr()
    fig, ax = plt.subplots(figsize=(cfg.fig_height, cfg.fig_height))
    sns.heatmap(corr_sub, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, linewidths=0.4)
    ax.set_title('Correlation Heatmap - Selected Features')
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'meteo_correlation_selected.pdf')
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## 3. GHI Time Series Sample
#
# Two-day window to inspect intra-day GHI patterns and missing-value density.

# %%
if df_meteo is not None:
    sample = df_meteo.loc['2022-04-25':'2022-04-26', 'GHI']
    fig, ax = plt.subplots(figsize=(cfg.fig_width * 1.5, cfg.fig_height))
    ax.plot(sample.index, sample.values, color=cfg.model_color, linewidth=1.2)
    ax.set_xlabel('Time')
    ax.set_ylabel('GHI (W/m$^2$)')
    ax.set_title('GHI - 25 to 26 April 2022')
    ax.grid(axis='y', alpha=cfg.grid_alpha)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'ghi_sample_timeseries.pdf')
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## 4. Daily CSI and Sequence Coverage
#
# Mean daily CSI coloured by month, overlaid with available training sequence counts per day.
# Reveals which days are underrepresented in the training set.

# %%
# Sky condition CSI thresholds matching classify_sky_condition.
SKY_BOUNDARIES = [
    ('Clear', 0.8, PALETTE['green']),
    ('Mostly Clear', 0.5, PALETTE['cyan']),
    ('Partly Cloudy', 0.2, PALETTE['yellow']),
    ('Overcast', 0.0, PALETTE['red']),
]

if df_meteo is not None:
    daily_stats = df_meteo['CSI'].resample('D').agg(['mean', 'std', 'count']).dropna()

    df_seq = pd.read_csv(DATA_DIR / 'train.csv')
    df_seq['date'] = pd.to_datetime(
        df_seq['input_t'].apply(lambda p: Path(p).stem),
        format='%Y%m%d%H%M%S',
    ).dt.normalize()
    sequence_counts = df_seq['date'].value_counts().rename('sequence_count')

    daily = daily_stats.join(sequence_counts, how='inner')
    daily['month'] = daily.index.month
    daily['sky_condition'] = pd.Categorical(
        [SKY_CONDITIONS[i] for i in classify_sky_condition(daily['mean'].values)],
        categories=SKY_CONDITIONS,
        ordered=True,
    )

    fig, ax1 = plt.subplots(figsize=(cfg.fig_width * 2, cfg.fig_height))
    scatter = ax1.scatter(daily.index, daily['mean'], c=daily['month'], cmap='tab10', s=40, zorder=3)
    for label, threshold, color in SKY_BOUNDARIES:
        ax1.axhline(threshold, color=color, linestyle='--', linewidth=1.0, alpha=0.6, label=f'{label} ({threshold})')
    ax1.set_ylabel('Mean daily CSI')
    ax1.set_xlabel('Date')
    ax1.set_title('Daily Mean CSI vs Available Training Sequences')
    ax1.legend(loc='upper left')
    ax1.grid(axis='y', alpha=cfg.grid_alpha)
    plt.colorbar(scatter, ax=ax1, label='Month')

    ax2 = ax1.twinx()
    ax2.bar(daily.index, daily['sequence_count'], width=0.8, alpha=0.25, color=cfg.model_color, label='Sequence count')
    ax2.set_ylabel('Training sequences per day')
    ax2.legend(loc='upper right')

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'daily_csi_sequence_coverage.pdf')
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## 5. Split Sizes and Sky Conditions

# %%
def load_split(csv_path: Path):
    df = pd.read_csv(csv_path)
    feat_cols = [f'input_t_{f}' for f in SPLIT_FEATURES]
    features = df[feat_cols].values.astype(float)
    stems = df['input_t'].apply(lambda p: Path(p).stem)
    timestamps = pd.to_datetime(stems, format='%Y%m%d%H%M%S')
    return features, timestamps

splits_features, splits_timestamps = {}, {}
for split in ('train', 'val', 'test'):
    feats, ts = load_split(DATA_DIR / f'{split}.csv')
    splits_features[split] = feats
    splits_timestamps[split] = ts

total = sum(len(v) for v in splits_features.values())
print(f'Split sizes (total {total:,}):')
for split, feats in splits_features.items():
    print(f'  {split:<6}: {len(feats):>6,}  ({100*len(feats)/total:.1f}%)')


# %%


rows = []
for split, feats in {**splits_features, 'overall': np.vstack(list(splits_features.values()))}.items():
    csi = feats[:, SPLIT_FEATURES.index('CSI')]
    sky_lbl = classify_sky_condition(csi)
    row = {'Split': split.capitalize(), 'N': f'{len(csi):,}'}
    for ci, cond in enumerate(SKY_CONDITIONS):
        n = (sky_lbl == ci).sum()
        row[cond] = f'{n:,} ({100*n/len(csi):.1f}%)'
    rows.append(row)

display(pd.DataFrame(rows).set_index('Split'))


# %%
splits_csi = {k: v[:, SPLIT_FEATURES.index('CSI')] for k, v in splits_features.items()}
fig = plot_split_sky_condition_comparison(
    splits_csi,
    save_path=FIGURES_DIR / 'sky_condition_by_split.pdf',
)
plt.show()


# %% [markdown]
# ## 6. Feature Distributions by Split

# %%
fig = plot_feature_distributions_by_split(
    splits_features,
    feature_names=SPLIT_FEATURES,
    units=METEO_UNITS,
    save_path=FIGURES_DIR / 'feature_distributions_by_split.pdf',
)
plt.show()


# %% [markdown]
# ## 7. Tabular Summaries
#
# Compact split, feature and temporal tables for quick comparison across train/val/test.

# %%

if not splits_features:
    print('No split data loaded. Run sections 1-2 first.')
else:
    total_samples = sum(len(v) for v in splits_features.values())

    split_rows = []
    for split, feats in splits_features.items():
        csi = feats[:, SPLIT_FEATURES.index('CSI')]
        sky_lbl = classify_sky_condition(csi)
        row = {
            'Split': split,
            'Samples': len(feats),
            'Coverage %': 100.0 * len(feats) / max(total_samples, 1),
            'CSI mean': float(np.mean(csi)),
            'CSI std': float(np.std(csi)),
        }
        for ci, cond in enumerate(SKY_CONDITIONS):
            row[f'{cond} %'] = 100.0 * float((sky_lbl == ci).mean())
        split_rows.append(row)

    split_df = pd.DataFrame(split_rows).set_index('Split').sort_index()
    ordered_cols = [
        'Samples',
        'Coverage %',
        'CSI mean',
        'CSI std',
        'Clear %',
        'Mostly Clear %',
        'Partly Cloudy %',
        'Overcast %',
    ]
    split_df = split_df[ordered_cols]
    display(
        style_metric_table(
            split_df,
            caption='Split Coverage and Sky Condition Summary',
            precision=2,
            higher_is_better=['Coverage %', 'Clear %', 'Mostly Clear %'],
            lower_is_better=['CSI std'],
        )
    )

    feature_rows = []
    for split, feats in splits_features.items():
        frame = pd.DataFrame(feats, columns=SPLIT_FEATURES)
        for feature in SPLIT_FEATURES:
            vals = frame[feature].values
            feature_rows.append(
                {
                    'Split': split,
                    'Feature': feature,
                    'Mean': float(np.mean(vals)),
                    'Std': float(np.std(vals)),
                    'P05': float(np.percentile(vals, 5)),
                    'P95': float(np.percentile(vals, 95)),
                }
            )
    feature_df = pd.DataFrame(feature_rows)
    display(
        style_metric_table(
            feature_df.set_index(['Split', 'Feature']),
            caption='Feature Distribution Summary by Split',
            precision=2,
            lower_is_better=['Std'],
        )
    )

# %%
# Per-month sample counts for each split.
MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
month_rows = []
for split, ts in splits_timestamps.items():
    counts = ts.dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    row = {'Split': split.capitalize()}
    for m, name in enumerate(MONTH_NAMES, start=1):
        row[name] = int(counts[m])
    row['Total'] = int(counts.sum())
    month_rows.append(row)

month_df = pd.DataFrame(month_rows).set_index('Split')
display(
    style_metric_table(
        month_df,
        caption='Samples per Month by Split',
        precision=0,
    )
)

# %%
# Daily CSI summary by sky condition (from section 4).
if 'daily' in dir() and daily is not None:
    cond_rows = []
    for cond in SKY_CONDITIONS:
        mask = daily['sky_condition'] == cond
        n_days = int(mask.sum())
        if n_days == 0:
            cond_rows.append({'Sky Condition': cond, 'Days': 0, 'Mean CSI': float('nan'),
                              'Std CSI': float('nan'), 'Total Sequences': 0, 'Avg Sequences/Day': float('nan')})
        else:
            cond_rows.append({
                'Sky Condition': cond,
                'Days': n_days,
                'Mean CSI': float(daily.loc[mask, 'mean'].mean()),
                'Std CSI': float(daily.loc[mask, 'mean'].std()),
                'Total Sequences': int(daily.loc[mask, 'sequence_count'].sum()),
                'Avg Sequences/Day': float(daily.loc[mask, 'sequence_count'].mean()),
            })
    daily_cond_df = pd.DataFrame(cond_rows).set_index('Sky Condition')
    display(
        style_metric_table(
            daily_cond_df,
            caption='Daily CSI Summary by Sky Condition (training days)',
            precision=2,
        )
    )



# ---
# jupyter:
#   jupytext:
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

# %%
from __future__ import annotations

import csv
import sqlite3
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from pysolar.solar import get_altitude

from config import cfg
from metrics import feature_mae_per_horizon, feature_rmse_per_horizon
from paths import ANALYSIS_DIR, FIGURES_DIR, REPO_ROOT
from plots.dataset_analysis import SKY_CONDITIONS, classify_sky_condition
from plots.temporal import plot_condition_transition_heatmap, plot_ssim_by_hour
from table_utils import style_metric_table

# %% [markdown]
# ## Config

# %%
# Days for which we have camera images (used as date filter for meteo).
RECORDING_DATES = [
    '2026-04-23',
    '2026-04-24',
    '2026-04-25',
    '2026-05-05',
    '2026-05-06',
    '2026-05-07',
]

# FIT station coordinates for SZA computation.
LAT, LON = 49.2266, 16.5968

# %% [markdown]
# ## Load weather DB

# %%
conn = sqlite3.connect('fit.db')
df_raw = pd.read_sql_query('SELECT * FROM weather_data', conn)
conn.close()

df_raw.tail()

# %% [markdown]
# ## Filter to recording dates

# %%
df_raw['time'] = pd.to_datetime(df_raw['observation_time'], utc=True)
df_raw = df_raw[['ghi', 'rh', 't', 'sza', 'csi', 'time']]
df_raw = df_raw.drop_duplicates(subset='time').reset_index(drop=True)
df_raw = df_raw.set_index('time').sort_index()

# Keep only the days that have camera footage.
date_mask = pd.Series(False, index=df_raw.index)
for d in RECORDING_DATES:
    date_mask |= df_raw.index.normalize() == pd.Timestamp(d, tz='UTC')
df_raw = df_raw[date_mask]

df_raw.describe()

# %%
df_raw.isnull().sum()

# %%
df_raw.count()

# %% [markdown]
# ## Resample to 30 s grid and recompute SZA

# %%
df = df_raw.resample('30s').asfreq()

# Compute solar altitude for every timestamp, then derive SZA.
# pysolar requires timezone-aware datetimes (already UTC from the DB load).
altitude_deg = pd.Series(
    [get_altitude(LAT, LON, t.to_pydatetime()) for t in df.index],
    index=df.index,
)
df['sza'] = (90.0 - altitude_deg).clip(0, 90)

# %% [markdown]
# ## Interpolate meteo columns

# %%
for col in ['rh', 't', 'sza', 'csi']:
    df[col] = df[col].interpolate(method='time')

# GHI cannot be interpolated linearly because it follows the solar curve.
# Reconstruct from CSI * GHI_clear using a simple cos(SZA) clear-sky model.
sza_rad = np.radians(df['sza'].clip(0, 90))
df['ghi_clear'] = np.maximum(0, 1000.0 * np.cos(sza_rad))
df['ghi'] = (df['csi'] * df['ghi_clear']).clip(lower=0)
# Night guard: SZA >= 90 means no direct sun.
df.loc[df['sza'] >= 90, 'ghi'] = 0.0

df.drop(columns='ghi_clear', inplace=True)

df.count()

# %% [markdown]
# ## Exploratory plots

# %%
corr = df.corr()
plt.figure(figsize=(12, 8))
plt.title('Correlation Heatmap')
sns.heatmap(corr, annot=True, cmap='coolwarm')

# %%
# April 23-25
fig, axes = plt.subplots(2, 1, figsize=(20, 8), sharex=True)
df.loc['2026-04-23':'2026-04-25']['rh'].plot(ax=axes[0], title='RH - Apr 23-25')
df.loc['2026-04-23':'2026-04-25']['ghi'].plot(ax=axes[1], title='GHI - Apr 23-25')
plt.tight_layout()

# %%
# May 5-7
plt.figure(figsize=(20, 8))
plt.title('FIT Dataset: GHI May 5-7')
plt.plot(df.loc['2026-05-05':'2026-05-07']["ghi"], label="Original", color='red', alpha=0.7, linewidth=2.5)

save_path = FIGURES_DIR / 'fit_ghi_may.png'
save_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(save_path)

# %% [markdown]
# ## Meteo CSV Export
#
# Saves the time-indexed meteo df as a plain CSV for use by create_manifest.py.

# %%
FIT_METEO_CSV = 'fit_meteo.csv'

meteo_export = df[['ghi', 'rh', 't', 'sza', 'csi']].copy()
meteo_export.index = meteo_export.index.tz_localize(None)
meteo_export.columns = ['GHI', 'RH', 'T', 'SZA', 'CSI']
meteo_export.index.name = 'time'
meteo_export.to_csv(FIT_METEO_CSV)
print(f'Meteo CSV saved: {FIT_METEO_CSV} ({len(meteo_export):,} rows)')

# %% [markdown]
# ## Dataset CSV Export
#
# Scans processed_dataset/ for images, aligns them with the interpolated meteo df,
# and writes a sliding-window CSV matching the train/val/test format used by the model.
# Paths in the CSV are relative to the repo root.

# %%
OUTPUT_CSV = 'fit_dataset.csv'

INPUT_OFFSETS = [-270, -240, -210, -180, -150, -120, -90, -60, -30, 0]
TARGET_OFFSETS = [30, 60, 90, 120, 150, 180]
METEO_COLS = ['GHI', 'RH', 'T', 'SZA', 'CSI']


def extract_ts(path: Path) -> pd.Timestamp | None:
    """Parse a UTC timestamp from an image filename stem (YYYYMMDDHHMMSS)."""
    ts_str = path.stem.split('_')[0]
    try:
        return pd.Timestamp(ts_str, tz='UTC')
    except Exception:
        return None


# %%
# Scan processed_dataset/ (jpg only - already preprocessed) and raw dataset/ (webp).
SCAN_DIRS = [
    'processed_dataset',
    'dataset',
]

img_map: dict[pd.Timestamp, Path] = {}
for scan_dir in SCAN_DIRS:
    for p in scan_dir.rglob('*'):
        if p.suffix.lower() not in {'.jpg', '.jpeg', '.webp'}:
            continue
        ts = extract_ts(p)
        if ts is not None and ts not in img_map:
            img_map[ts] = p.relative_to(REPO_ROOT)

print(f'Found {len(img_map):,} images from {min(img_map)} to {max(img_map)}')

# %%
# Build frame label list matching create_manifest.py convention.
frame_labels = []
for off in INPUT_OFFSETS:
    frame_labels.append('input_t' if off == 0 else f'input_t{off}')
for off in TARGET_OFFSETS:
    frame_labels.append(f'target_t+{off}')

meteo_headers = [f'{lbl}_{col}' for lbl in frame_labels for col in METEO_COLS]
header = frame_labels + meteo_headers

all_offsets = INPUT_OFFSETS + TARGET_OFFSETS
all_ts = sorted(img_map.keys())

rows_written = 0
with Path.open(OUTPUT_CSV, 'w', newline='') as fout:
    writer = csv.writer(fout)
    writer.writerow(header)

    for t_ts in all_ts:
        req_ts = [t_ts + timedelta(seconds=off) for off in all_offsets]

        # Every frame must have an image.
        if any(ts not in img_map for ts in req_ts):
            continue

        # Every frame must have meteo data (no NaN after interpolation).
        if any(ts not in df.index for ts in req_ts):
            continue
        meteo_slice = df.loc[req_ts]
        if meteo_slice.isnull().any().any():
            continue

        img_paths = [str(img_map[ts]).replace('\\', '/') for ts in req_ts]
        meteo_vals = [
            meteo_slice.loc[ts, col.lower()]
            for lbl, ts in zip(frame_labels, req_ts)
            for col in METEO_COLS
        ]
        writer.writerow(img_paths + meteo_vals)
        rows_written += 1

print(f'Wrote {rows_written:,} sequences to {OUTPUT_CSV}')

# %% [markdown]
# ## Results Analysis
#
# Evaluates model predictions on the fit dataset.
# Sections:
# - Dataset overview: sequence count and sky condition distribution
# - SSIM degradation over the forecast horizon
# - GHI MAE and RMSE over the forecast horizon
# - Full meteorological feature RMSE table
# - SSIM by hour of day
# - Condition transition heatmap and summary table
# - GHI MAE by sky condition

# %%
PREDICTIONS_DIR = ANALYSIS_DIR / 'predictions-results'
METEO_FEATURES = ['GHI', 'RH', 'T', 'SZA', 'CSI']
N_HORIZONS = 6
HORIZON_LABELS = ['t+30s', 't+60s', 't+90s', 't+120s', 't+150s', 't+180s']

meteo_csv    = PREDICTIONS_DIR / 'fit_meteo.csv'
image_csv    = PREDICTIONS_DIR / 'fit_image_metrics.csv'
seq_meta_csv = PREDICTIONS_DIR / 'fit_sequence_meta.csv'

# %%
# Load meteo predictions into (N, K, F) arrays.
df_meteo = pd.read_csv(meteo_csv)
N = len(df_meteo)

y_true = np.zeros((N, N_HORIZONS, len(METEO_FEATURES)), dtype=np.float64)
y_pred = np.zeros_like(y_true)
for k in range(N_HORIZONS):
    for f, feat in enumerate(METEO_FEATURES):
        y_true[:, k, f] = df_meteo[f'true_t{k}_{feat}'].values
        y_pred[:, k, f] = df_meteo[f'pred_t{k}_{feat}'].values

df_img = pd.read_csv(image_csv)
df_meta = pd.read_csv(seq_meta_csv) if seq_meta_csv.exists() else None

# Join meta and image metrics for temporal/condition analysis.
SNAKE_TO_LABEL = {c.lower().replace(' ', '_'): c for c in SKY_CONDITIONS}
if df_meta is not None:
    analysis_df = pd.concat([df_meta.reset_index(drop=True), df_img.reset_index(drop=True)], axis=1)
    analysis_df['sky_condition'] = analysis_df['sky_condition'].map(SNAKE_TO_LABEL)
    analysis_df['sky_condition_target'] = analysis_df['sky_condition_target'].map(SNAKE_TO_LABEL)
else:
    analysis_df = None

print(f'Sequences evaluated: {N:,}')

# %%
# Dataset overview: sequence count and sky condition distribution.
# Sky condition is classified from the current-step CSI (horizon 0).
csi_t0 = y_true[:, 0, METEO_FEATURES.index('CSI')]
sky_labels = classify_sky_condition(csi_t0)

sky_rows = []
for ci, cond in enumerate(SKY_CONDITIONS):
    n_cond = int((sky_labels == ci).sum())
    sky_rows.append({
        'Sky Condition': cond,
        'Sequences': n_cond,
        'Share %': 100.0 * n_cond / N,
    })
sky_df = pd.DataFrame(sky_rows).set_index('Sky Condition')
sky_df.loc['Total'] = [N, 100.0]

display(
    style_metric_table(
        sky_df,
        caption=f'Fit Dataset - Sequence Count and Sky Condition Distribution (N={N:,})',
        precision=2,
        format_overrides={'Sequences': '{:.0f}'},
    )
)

# %%
# SSIM degradation curve.
ssim_cols = [f'ssim_t{(k+1)*30}' for k in range(N_HORIZONS)]
persist_ssim_cols = [f'persist_ssim_t{(k+1)*30}' for k in range(N_HORIZONS)]

ssim_mean = df_img[ssim_cols].mean().values
ssim_std  = df_img[ssim_cols].std().values
persist_ssim_mean = df_img[persist_ssim_cols].mean().values

x = np.arange(N_HORIZONS)
fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))
ax.plot(x, ssim_mean, color=cfg.model_color, linestyle=cfg.model_linestyle,
        marker='o', label='Seq2Seq-P6')
ax.plot(x, persist_ssim_mean, color=cfg.baseline_color, linestyle=cfg.baseline_linestyle,
        marker='s', label='Persistence')
ax.set_xticks(x)
ax.set_xticklabels(HORIZON_LABELS)
ax.set_xlabel('Forecast Horizon [seconds]')
ax.set_ylabel('SSIM (higher is better)')
ax.set_title('SSIM Degradation over Forecast Horizon')
ax.legend()
ax.grid(axis='y', alpha=cfg.grid_alpha)
fig.tight_layout()
plt.show()
plt.close(fig)

save_path = FIGURES_DIR / 'fit_ssim_degradation.png'
save_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(save_path)

# %%
# GHI MAE and RMSE degradation curve (with persistence baselines).
ghi_idx = METEO_FEATURES.index('GHI')
ghi_mae  = feature_mae_per_horizon(y_true, y_pred, METEO_FEATURES)['GHI']
ghi_rmse = feature_rmse_per_horizon(y_true, y_pred, METEO_FEATURES)['GHI']

# Persistence: predict the last INPUT step GHI (ghi_t from sequence meta) for all future steps.
# Using y_true[:, 0] would be wrong - that is the first target (t+30s), not the input.
ghi_current = df_meta['ghi_t'].values if df_meta is not None else None
if ghi_current is None:
    raise ValueError('predictions_sequence_meta.csv required for persistence baseline (ghi_t column).')

ghi_persist_mae = np.array([
    np.abs(y_true[:, k, ghi_idx] - ghi_current).mean()
    for k in range(N_HORIZONS)
])
ghi_persist_rmse = np.array([
    np.sqrt(((y_true[:, k, ghi_idx] - ghi_current) ** 2).mean())
    for k in range(N_HORIZONS)
])

fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))
ax.plot(x, ghi_mae, color=cfg.model_color, linestyle=cfg.model_linestyle,
        marker='o', label='Seq2Seq-P6 MAE')
ax.plot(x, ghi_rmse, color=cfg.model_color, linestyle='--',
        marker='^', label='Seq2Seq-P6 RMSE')
ax.plot(x, ghi_persist_mae, color=cfg.baseline_color, linestyle=cfg.baseline_linestyle,
        marker='s', label='Persistence MAE')
ax.plot(x, ghi_persist_rmse, color=cfg.baseline_color, linestyle=':',
        marker='D', label='Persistence RMSE')
ax.set_xticks(x)
ax.set_xticklabels(HORIZON_LABELS)
ax.set_xlabel('Forecast Horizon [seconds]')
ax.set_ylabel('GHI Error (lower is better)')
ax.set_title('GHI MAE and RMSE Degradation over Forecast Horizon')
ax.legend()
ax.grid(axis='y', alpha=cfg.grid_alpha)
fig.tight_layout()
plt.show()
plt.close(fig)

save_path = FIGURES_DIR / 'fit_ghi_error_degradation.png'

save_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(save_path)

# %%
# SSIM by hour of day for t+30 and t+180.
if analysis_df is not None:
    for col, pcol, tag in [
        ('ssim_t30',  'persist_ssim_t30',  't+30'),
        ('ssim_t180', 'persist_ssim_t180', 't+180'),
    ]:
        fig = plot_ssim_by_hour(
            analysis_df, col, pcol,
            model_name='Seq2Seq-P6',
            horizon_label=tag,
        )
        plt.show()
        plt.close(fig)

save_path = FIGURES_DIR / 'fit_ssim_by_hour.png'
save_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(save_path)

# %%
# Condition transition heatmap for t+30 and t+180.
if analysis_df is not None:
    for col, tag in [('ssim_t30', 't+30'), ('ssim_t180', 't+180')]:
        fig = plot_condition_transition_heatmap(analysis_df, col)
        fig.suptitle(f'Sky Condition Transition Heatmap - SSIM {tag}', y=1.01)
        plt.show()
        plt.close(fig)

save_path = FIGURES_DIR / 'fit_condition_transition_heatmap.png'
save_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(save_path)

# %%
# SSIM summary table per horizon.
ssim_table = pd.DataFrame({
    'Horizon': HORIZON_LABELS,
    'Model SSIM': ssim_mean,
    'Std': ssim_std,
    'Persistence SSIM': persist_ssim_mean,
    'Delta': ssim_mean - persist_ssim_mean,
}).set_index('Horizon')

display(
    style_metric_table(
        ssim_table,
        caption='SSIM per Forecast Horizon',
        precision=2,
        higher_is_better=['Model SSIM', 'Persistence SSIM', 'Delta'],
        lower_is_better=['Std'],
    )
)

# %%
# GHI error summary table per horizon.
ghi_table = pd.DataFrame({
    'Horizon': HORIZON_LABELS,
    'Model MAE (W/m2)': ghi_mae,
    'Model RMSE (W/m2)': ghi_rmse,
    'Persistence MAE': ghi_persist_mae,
    'Persistence RMSE': ghi_persist_rmse,
}).set_index('Horizon')

display(
    style_metric_table(
        ghi_table,
        caption='GHI MAE and RMSE per Forecast Horizon',
        precision=2,
        lower_is_better=list(ghi_table.columns),
    )
)

# %%
# All meteorological feature RMSE table (model vs persistence mean across horizons).
# Persistence current values come from sequence meta columns: ghi_t, rh_t, temp_t, sza_t, csi_t.
META_CURRENT_COLS = {'GHI': 'ghi_t', 'RH': 'rh_t', 'T': 'temp_t', 'SZA': 'sza_t', 'CSI': 'csi_t'}
feat_rows = []
for feat in METEO_FEATURES:
    f_idx = METEO_FEATURES.index(feat)
    model_rmse_feat = feature_rmse_per_horizon(y_true, y_pred, METEO_FEATURES)[feat]
    current_vals = df_meta[META_CURRENT_COLS[feat]].values
    persist_rmse_feat = np.array([
        np.sqrt(((y_true[:, k, f_idx] - current_vals) ** 2).mean())
        for k in range(N_HORIZONS)
    ])
    row = {'Feature': feat}
    for k in range(N_HORIZONS):
        row[HORIZON_LABELS[k]] = float(model_rmse_feat[k])
    row['Mean RMSE'] = float(model_rmse_feat.mean())
    row['Persistence Mean'] = float(persist_rmse_feat.mean())
    feat_rows.append(row)

feat_rmse_df = pd.DataFrame(feat_rows).set_index('Feature')
display(
    style_metric_table(
        feat_rmse_df,
        caption='Meteorological Feature RMSE per Forecast Horizon (Seq2Seq-P6 vs Persistence)',
        precision=2,
        lower_is_better=list(feat_rmse_df.columns),
    )
)

# %%
# Condition transition summary: Count + SSIM at t+30, t+180, and mean across all horizons.
if analysis_df is not None:
    ssim_all_cols = [f'ssim_t{(k+1)*30}' for k in range(N_HORIZONS)]
    analysis_df['ssim_mean_all'] = analysis_df[ssim_all_cols].mean(axis=1)

    trans = (
        analysis_df
        .groupby(['sky_condition', 'sky_condition_target'])
        .agg(
            Count=('ssim_t30', 'count'),
            **{'SSIM t+30': ('ssim_t30', 'mean')},
            **{'SSIM t+180': ('ssim_t180', 'mean')},
            **{'Mean SSIM (avg)': ('ssim_mean_all', 'mean')},
        )
    )

    # Reindex to include all condition pairs with zero rows shown as 0.
    full_idx = pd.MultiIndex.from_product(
        [SKY_CONDITIONS, SKY_CONDITIONS],
        names=['sky_condition', 'sky_condition_target'],
    )
    trans = trans.reindex(full_idx, fill_value=0)
    display(
        style_metric_table(
            trans,
            caption='Condition Transition Summary: Mean SSIM by Input and Target Sky Condition',
            precision=4,
            higher_is_better=['SSIM t+30', 'SSIM t+180', 'Mean SSIM (avg)'],
            format_overrides={'Count': '{:.0f}'},
        )
    )

# %%
# GHI MAE broken down by sky condition.
sky_ghi_rows = []
for ci, cond in enumerate(SKY_CONDITIONS):
    mask = sky_labels == ci
    if mask.sum() == 0:
        continue
    mae_vals = np.abs(y_true[mask, :, ghi_idx] - y_pred[mask, :, ghi_idx])
    sky_ghi_rows.append({
        'Sky Condition': cond,
        'N': int(mask.sum()),
        **{f'{HORIZON_LABELS[k]}': float(mae_vals[:, k].mean()) for k in range(N_HORIZONS)},
        'Mean MAE': float(mae_vals.mean()),
    })

sky_ghi_df = pd.DataFrame(sky_ghi_rows).set_index('Sky Condition')
display(
    style_metric_table(
        sky_ghi_df,
        caption='GHI MAE (W/m2) by Sky Condition',
        precision=2,
        lower_is_better=[c for c in sky_ghi_df.columns if c != 'N'],
        format_overrides={'N': '{:.0f}'},
    )
)


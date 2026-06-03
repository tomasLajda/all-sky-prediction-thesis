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
# # Image Evaluation
# Author: Tomas Lajda - xlajdat00
#
# SSIM, MAE and RMSE vs persistence baseline for predicted sky images.
# All metrics are loaded from pre-computed CSV files.
# Exception: section 4 runs one batch through the Keras model for spatial heatmaps.
#
# Sections:
# 1. Setup
# 2. Load image metrics
# 3. Degradation curves
# 4. Spatial error heatmaps
# 5. Sea-RAFT comparison
# 6. Temporal and condition analysis
# 7. SSIM by hour of day
# 8. Condition transition analysis
#
# ## 1. Setup

# %%
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import display

import plots.temporal
from config import cfg
from loaders import load_color_stats, load_image_metrics
from models_registry import MODELS, PRIMARY_MODEL
from paths import ANALYSIS_DIR, FIGURES_DIR, REPO_ROOT
from plots.dataset_analysis import SKY_CONDITIONS, classify_sky_condition
from plots.degradation import plot_degradation_curve
from plots.heatmaps import plot_multi_horizon_heatmaps
from table_utils import style_metric_table, to_horizon_table

pred_src = str(REPO_ROOT / 'prediction' / 'src')
if pred_src not in sys.path:
    sys.path.insert(0, pred_src)
import create_sequence as cs

cfg.apply()
print(f'Repo root: {REPO_ROOT}')
print(f'Figures dir: {FIGURES_DIR}')

# %%
primary_info = MODELS[PRIMARY_MODEL]
labels = primary_info['img_horizon_labels']
offsets = [int(lbl.replace('t+', '')) for lbl in labels]


# %% [markdown]
# ## 2. Load Image Metrics
#
# Loads per-sample SSIM, MAE, RMSE and persistence columns from `predictions_image_metrics.csv`.

# %%
df_img = load_image_metrics(primary_info)
if df_img is None:
    raise FileNotFoundError(
        f'predictions_image_metrics.csv not found for {PRIMARY_MODEL}. Run evaluate.py first.'
    )

model_ssim = np.array([df_img[f'ssim_t{off}'].mean() for off in offsets])
model_mae = np.array([df_img[f'mae_t{off}'].mean() for off in offsets])
model_rmse = np.array([df_img[f'rmse_t{off}'].mean() for off in offsets])

persist_ssim_cols = [f'persist_ssim_t{off}' for off in offsets]
persist_mae_cols = [f'persist_mae_t{off}' for off in offsets]
persist_rmse_cols = [f'persist_rmse_t{off}' for off in offsets]

if all(c in df_img.columns for c in persist_ssim_cols):
    persist_ssim = np.array([df_img[c].mean() for c in persist_ssim_cols])
    persist_mae = np.array([df_img[c].mean() for c in persist_mae_cols])
    persist_rmse = np.array([df_img[c].mean() for c in persist_rmse_cols])
else:
    print('Persistence columns missing in image CSV - persistence plots will be skipped.')
    persist_ssim = persist_mae = persist_rmse = None

print(f'Loaded {len(df_img)} samples for {PRIMARY_MODEL}')
print(f'SSIM range: [{model_ssim.min():.4f}, {model_ssim.max():.4f}]')


# %% [markdown]
# ## 3. Degradation Curves
#
# Per-horizon SSIM, MAE, RMSE vs persistence baseline.

# %%
for metric_name, model_scores, baseline_scores, higher_better in [
    ('SSIM', model_ssim, persist_ssim, True),
    ('MAE (pixel)', model_mae, persist_mae, False),
    ('RMSE (pixel)', model_rmse, persist_rmse, False),
]:
    if baseline_scores is None:
        print(f'{metric_name}: persistence not available, skipping.')
        continue
    fig = plot_degradation_curve(
        horizon_labels=labels,
        model_scores=model_scores,
        baseline_scores=baseline_scores,
        metric_name=metric_name,
        save_path=FIGURES_DIR / f'degradation_{metric_name.split()[0].lower()}.pdf',
    )
    plt.show()
    plt.close(fig)

# summary table alongside degradation curves
if persist_ssim is not None:
    deg_df = to_horizon_table(
        labels,
        {
            f'{PRIMARY_MODEL} SSIM': model_ssim,
            'Persist SSIM': persist_ssim,
            f'{PRIMARY_MODEL} MAE': model_mae,
            'Persist MAE': persist_mae,
            f'{PRIMARY_MODEL} RMSE': model_rmse,
            'Persist RMSE': persist_rmse,
        },
    )
    display(
        style_metric_table(
            deg_df,
            caption=f'{PRIMARY_MODEL}: Image Metrics vs Persistence by Horizon',
            precision=2,
            higher_is_better=[c for c in deg_df.columns if 'SSIM' in c],
            lower_is_better=[c for c in deg_df.columns if 'MAE' in c or 'RMSE' in c],
        )
    )


# %% [markdown]
# ## 4. Spatial Error Heatmaps
#
# Runs one batch through the Keras model to produce per-pixel absolute-difference maps.

# %%
def unnormalize(imgs: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip(imgs * std + mean, 0, 255).astype(np.uint8)


def run_batches(pred_root, checkpoint_file, n_horizons, n_batches=1, batch_size=16):
    _, _, test_seq, _ = cs.build_sequences(
        train_csv=str(pred_root / 'data' / 'manifests' / 'PVAMM' / 'train.csv'),
        val_csv=str(pred_root / 'data' / 'manifests' / 'PVAMM' / 'val.csv'),
        test_csv=str(pred_root / 'data' / 'manifests' / 'PVAMM' / 'test.csv'),
        batch_size=batch_size,
    )
    mean_rgb, std_rgb = load_color_stats(pred_root / 'data' / 'metadata' / 'PVAMM_colors.yaml')
    model = tf.keras.models.load_model(
        pred_root / 'checkpoints' / checkpoint_file, compile=False, safe_mode=False
    )

    n_use_batches = max(1, min(int(n_batches), len(test_seq)))

    y_true_batches, y_pred_batches, last_batches = [], [], []
    for batch_idx in range(n_use_batches):
        X, y = test_seq[batch_idx]
        preds = model.predict(X, verbose=0)
        yp = preds[0] if isinstance(preds, (list, tuple)) else preds

        y_true_batches.append(unnormalize(y['img_output'], mean_rgb, std_rgb))
        y_pred_batches.append(unnormalize(yp, mean_rgb, std_rgb))
        last_batches.append(unnormalize(X['img_seq'][:, -1], mean_rgb, std_rgb))

    return (
        np.concatenate(y_true_batches, axis=0),
        np.concatenate(y_pred_batches, axis=0),
        np.concatenate(last_batches, axis=0),
        n_use_batches,
    )


N_BATCHES = 1
print(f'Running heatmap samples for n_batches={N_BATCHES}...')
y_true, y_pred, last, used_batches = run_batches(
    primary_info['prediction_root'],
    primary_info['checkpoint_file'],
    primary_info['n_img_horizons'],
    n_batches=N_BATCHES,
)
print(f'Got {len(y_true)} samples across {used_batches} batch(es).')


# %%
SAMPLE_IDX = 5
half = len(labels) // 2

fig = plot_multi_horizon_heatmaps(
    y_true[SAMPLE_IDX, :half],
    y_pred[SAMPLE_IDX, :half],
    labels[:half],
    save_path=FIGURES_DIR / f'heatmap_multi_sample{SAMPLE_IDX}_30_90.pdf',
)
plt.show()
plt.close(fig)

fig = plot_multi_horizon_heatmaps(
    y_true[SAMPLE_IDX, half:],
    y_pred[SAMPLE_IDX, half:],
    labels[half:],
    save_path=FIGURES_DIR / f'heatmap_multi_sample{SAMPLE_IDX}_120_180.pdf',
)
plt.show()
plt.close(fig)

# %% [markdown]
# ## 5. Sea-RAFT Comparison
#
# Per-horizon SSIM, MAE and RMSE for the final model vs Sea-RAFT optical flow, Seq2Seq-P3,
# and naive persistence.

# %%
of_csv = ANALYSIS_DIR / 'predictions-results' / 'optical_flow_baseline_metrics.csv'

p3_info = MODELS.get('Seq2Seq-P3', {})
seq2seq3_csv = p3_info.get('img_csv')
seq2seq3_seconds = np.array(
    [int(lbl.replace('t+', '')) for lbl in p3_info.get('img_horizon_labels', [])], dtype=int
)
seq2seq3_loaded = False

if seq2seq3_csv and seq2seq3_csv.exists():
    df_p3 = pd.read_csv(seq2seq3_csv)

    def extract_p3_metric(prefix: str) -> np.ndarray:
        n = len(seq2seq3_seconds)
        # try seconds-based columns first (t60, t120, ...), then legacy step columns (t1, t2, ...)
        for cols in [
            [f'{prefix}_t{s}' for s in seq2seq3_seconds],
            [f'{prefix}_t{i}' for i in range(1, n + 1)],
        ]:
            if all(c in df_p3.columns for c in cols):
                return np.array([df_p3[c].mean() for c in cols], dtype=float)
        raise KeyError(f'No matching columns for {prefix} in P3 CSV')

    try:
        p3_ssim = extract_p3_metric('ssim')
        p3_mae = extract_p3_metric('mae')
        p3_rmse = extract_p3_metric('rmse')
        seq2seq3_loaded = True
        print(f'Seq2Seq-P3 loaded ({len(seq2seq3_seconds)} horizons)')
    except KeyError as exc:
        print(f'Seq2Seq-P3 loaded but skipped in plots: {exc}')
else:
    print('Seq2Seq-P3 image CSV not found.')

if not of_csv.exists():
    print(f'Skipped - optical flow CSV not found: {of_csv}')
else:
    df_of = pd.read_csv(of_csv)
    of_ssim = np.array([df_of[f'ssim_t{n}'].mean() for n in offsets])
    of_mae = np.array([df_of[f'mae_t{n}'].mean() for n in offsets])
    of_rmse = np.array([df_of[f'rmse_t{n}'].mean() for n in offsets])

    x_seconds = np.array(offsets, dtype=int)
    for metric_name, m12, p3_vals, of_m, pers, ylabel in [
        ('SSIM', model_ssim, p3_ssim if seq2seq3_loaded else None, of_ssim, persist_ssim, 'SSIM (higher is better)'),
        ('MAE (pixel)', model_mae, p3_mae if seq2seq3_loaded else None, of_mae, persist_mae, 'MAE (lower is better)'),
        ('RMSE (pixel)', model_rmse, p3_rmse if seq2seq3_loaded else None, of_rmse, persist_rmse, 'RMSE (lower is better)'),
    ]:
        fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))
        ax.plot(x_seconds, m12, marker='o', label='Seq2Seq-P6-v2', color=cfg.model_color)
        if seq2seq3_loaded and p3_vals is not None:
            ax.plot(seq2seq3_seconds, p3_vals, marker='D', label='Seq2Seq-P3', color=cfg.feature_color(3))
        ax.plot(x_seconds, of_m, marker='s', label='Sea-RAFT', color=cfg.feature_color(2))
        if pers is not None:
            ax.plot(x_seconds, pers, marker='^', label='Persistence', color=cfg.baseline_color, linestyle='--')
        all_x = sorted(set(x_seconds.tolist() + seq2seq3_seconds.tolist()))
        ax.set_xticks(all_x)
        ax.set_xticklabels([f't+{v}' for v in all_x])
        ax.set_xlabel('Forecast horizon [seconds]')
        ax.set_ylabel(ylabel)
        models_in_title = ['Seq2Seq-P6-v2'] + (['Seq2Seq-P3'] if seq2seq3_loaded else []) + ['Sea-RAFT', 'Persistence']
        ax.set_title(f'Image {metric_name}: ' + ' vs '.join(models_in_title))
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f'comparison_searaft_{metric_name.split()[0].lower()}.pdf')
        plt.show()
        plt.close(fig)

    # Sea-RAFT comparison table immediately after the plots
    def fill_full_horizon(p3_vals: np.ndarray) -> np.ndarray:
        filled = np.full(len(offsets), np.nan, dtype=float)
        off_to_idx = {off: idx for idx, off in enumerate(offsets)}
        for sec, val in zip(seq2seq3_seconds.tolist(), p3_vals):
            if sec in off_to_idx:
                filled[off_to_idx[sec]] = val
        return filled

    sea_raft_rows: dict[str, np.ndarray] = {
        f'{PRIMARY_MODEL} SSIM': model_ssim,
        'Sea-RAFT SSIM': of_ssim,
    }
    if persist_ssim is not None:
        sea_raft_rows['Persist SSIM'] = persist_ssim
    sea_raft_rows[f'{PRIMARY_MODEL} MAE'] = model_mae
    sea_raft_rows['Sea-RAFT MAE'] = of_mae
    if persist_mae is not None:
        sea_raft_rows['Persist MAE'] = persist_mae
    sea_raft_rows[f'{PRIMARY_MODEL} RMSE'] = model_rmse
    sea_raft_rows['Sea-RAFT RMSE'] = of_rmse
    if persist_rmse is not None:
        sea_raft_rows['Persist RMSE'] = persist_rmse
    if seq2seq3_loaded:
        sea_raft_rows['Seq2Seq-P3 SSIM'] = fill_full_horizon(p3_ssim)
        sea_raft_rows['Seq2Seq-P3 MAE']  = fill_full_horizon(p3_mae)
        sea_raft_rows['Seq2Seq-P3 RMSE'] = fill_full_horizon(p3_rmse)

    sea_raft_df = to_horizon_table(labels, sea_raft_rows)
    display(
        style_metric_table(
            sea_raft_df,
            caption='Sea-RAFT Comparison by Horizon',
            precision=2,
            higher_is_better=[c for c in sea_raft_df.columns if 'SSIM' in c],
            lower_is_better=[c for c in sea_raft_df.columns if 'MAE' in c or 'RMSE' in c],
        )
    )


# %% [markdown]
# ## 6. Temporal and Condition Analysis
#
# Joins predictions_sequence_meta.csv with image metrics to enable temporal and sky-condition
# breakdowns. All subsequent sections depend on TEMPORAL_OK being True.

# %%
plot_ssim_by_hour = plots.temporal.plot_ssim_by_hour
plot_condition_transition_heatmap = plots.temporal.plot_condition_transition_heatmap

META_CSV = primary_info['root'] / 'predictions_sequence_meta.csv'
IMG_CSV = primary_info['img_csv'] if primary_info.get('img_csv') else primary_info['root'] / 'predictions_image_metrics.csv'

TEMPORAL_OK = False
if not META_CSV.exists():
    print(f'predictions_sequence_meta.csv not found:\n  {META_CSV}')
elif not IMG_CSV.exists():
    print(f'predictions_image_metrics.csv not found:\n  {IMG_CSV}')
else:
    meta_df = pd.read_csv(META_CSV)
    img_df = pd.read_csv(IMG_CSV)
    analysis_df = pd.concat([meta_df.reset_index(drop=True), img_df.reset_index(drop=True)], axis=1)
    TEMPORAL_OK = True
    print(f'Loaded {len(analysis_df)} samples.')
    print(f'Months: {sorted(analysis_df["month"].unique())}')
    print(f'Sky conditions: {analysis_df["sky_condition"].value_counts().to_dict()}')

# %% [markdown]
# ## 7. SSIM by Hour of Day
#
# Hour-of-day breakdown reveals dawn/dusk degradation. Monthly and seasonal SSIM tables follow.

# %%
if not TEMPORAL_OK:
    print('Skipped - run section 9 first.')
else:
    for col, pcol, tag in [
        ('ssim_t30',  'persist_ssim_t30',  't+30'),
        ('ssim_t180', 'persist_ssim_t180', 't+180'),
    ]:

        fig = plot_ssim_by_hour(
            analysis_df, col, pcol,
            model_name=PRIMARY_MODEL,
            save_path=FIGURES_DIR / f'ssim_by_hour_{tag}.pdf',
        )
        plt.show()
        plt.close(fig)


# %%
if not TEMPORAL_OK:
    print('Skipped - run section 9 first.')
else:
    hour_col = 'hour'

    horizon_offsets = [int(lbl.replace('t+', '')) for lbl in labels]
    available = []
    missing = []

    for off in horizon_offsets:
        model_col = f'ssim_t{off}'
        persist_col = f'persist_ssim_t{off}'
        if model_col in analysis_df.columns and persist_col in analysis_df.columns:
            available.append((off, model_col, persist_col))
        else:
            missing.append(off)

    if not available:
        print('No matching SSIM/persistence horizon columns found for hour table.')
    else:
        agg = {'n': (hour_col, 'size')}
        for off, model_col, persist_col in available:
            agg[f'model_t{off}'] = (model_col, 'mean')
            agg[f'persist_t{off}'] = (persist_col, 'mean')

        hour_table = (
            analysis_df.groupby(hour_col, as_index=True)
            .agg(**agg)
            .sort_index()
        )

        model_cols = []
        persist_cols = []
        delta_cols = []
        for off, _, _ in available:
            mcol = f'model_t{off}'
            pcol = f'persist_t{off}'
            dcol = f'delta_t{off}'
            hour_table[dcol] = hour_table[mcol] - hour_table[pcol]
            model_cols.append(mcol)
            persist_cols.append(pcol)
            delta_cols.append(dcol)

        hour_table['model_avg_t30_t180'] = hour_table[model_cols].mean(axis=1)
        hour_table['persist_avg_t30_t180'] = hour_table[persist_cols].mean(axis=1)
        hour_table['delta_avg_t30_t180'] = hour_table[delta_cols].mean(axis=1)

        if missing:
            print(f'Skipping missing horizons: {missing}')

        display(
            style_metric_table(
                hour_table,
                caption='SSIM by Hour (t+30..t+180): Model vs Persistence + Average',
                precision=2,
                higher_is_better=model_cols + persist_cols + delta_cols + [
                    'model_avg_t30_t180',
                    'persist_avg_t30_t180',
                    'delta_avg_t30_t180',
                ],
            )
        )



# %%
if TEMPORAL_OK:
    ssim_cols = [f'ssim_t{lbl.replace("t+", "")}' for lbl in labels if f'ssim_t{lbl.replace("t+", "")}' in analysis_df.columns]
    if ssim_cols:
        temporal_month_df = analysis_df.groupby('month', as_index=True)[ssim_cols].mean().sort_index()
        display(
            style_metric_table(
                temporal_month_df,
                caption='Monthly Mean SSIM by Horizon',
                precision=2,
                higher_is_better=temporal_month_df.columns,
            )
        )

        season_df = analysis_df.groupby('season', as_index=True)[ssim_cols].mean().sort_index()
        display(
            style_metric_table(
                season_df,
                caption='Seasonal Mean SSIM by Horizon',
                precision=2,
                higher_is_better=season_df.columns,
            )
        )


# %% [markdown]
# ## 8. Condition Transition Analysis
#
# Low-SSIM cells identify the hardest transitions.

# %%
if not TEMPORAL_OK:
    print('Skipped - run section 6 first.')
else:
    plot_specs = [('ssim_t30', 't+30'), ('ssim_t180', 't+180')]
    condition_order = [c.lower().replace(' ', '_') for c in SKY_CONDITIONS]

    def to_condition_labels(series: pd.Series) -> pd.Series:
        indices = classify_sky_condition(series.astype(float).values)
        return pd.Series([condition_order[i] for i in indices], index=series.index)

    if 'csi_t' not in analysis_df.columns:
        print('csi_t not found in analysis_df. Cannot build condition transitions.')
    else:
        input_cond = to_condition_labels(analysis_df['csi_t'])

        selected_cols = [col for col, _ in plot_specs if col in analysis_df.columns]
        if not selected_cols:
            print('No prediction SSIM columns found for the transition table.')
        elif 'csi_t30' not in analysis_df.columns:
            print('csi_t30 not found in analysis_df. Cannot build transition table.')
        else:
            table_df = analysis_df.copy()
            table_df['sky_condition'] = input_cond
            table_df['sky_condition_target'] = to_condition_labels(table_df['csi_t30'])

            grp = table_df.groupby(['sky_condition', 'sky_condition_target'], as_index=True)
            tbl = grp[selected_cols].mean()
            tbl['Count'] = grp.size()
            tbl['Mean SSIM (avg)'] = tbl[selected_cols].mean(axis=1)

            full_index = pd.MultiIndex.from_product(
                [condition_order, condition_order],
                names=['sky_condition', 'sky_condition_target'],
            )
            tbl = tbl.reindex(full_index).fillna(0)
            tbl['Count'] = tbl['Count'].astype(int)

            rename_map = {col: f'SSIM {tag}' for col, tag in plot_specs if col in selected_cols}
            tbl = tbl.rename(columns=rename_map)
            tbl.index = tbl.index.set_levels(
                [lvl.str.replace('_', ' ').str.title() for lvl in tbl.index.levels]
            )

            ssim_cols = list(rename_map.values()) + ['Mean SSIM (avg)']
            display(
                style_metric_table(
                    tbl[['Count'] + ssim_cols],
                    caption='Condition transition summary: mean SSIM by input and target sky condition',
                    precision=2,
                    higher_is_better=ssim_cols,
                    format_overrides={'Count': '{:.0f}'},
                )
            )




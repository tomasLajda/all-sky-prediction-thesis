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
# # Inference Device Benchmark
# Author: Tomas Lajda - xlajdat00
#
# Compares TFLite and Keras inference latency across deployment devices.
#
# ## Sections
# 1. Setup
# 2. Load benchmark reports
# 3. Latency distribution (violin plot)
# 4. Mean latency comparison (bar chart)
# 5. Throughput comparison
# 6. Consolidated benchmark tables

# %%
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from config import PALETTE, cfg
from paths import FIGURES_DIR
from table_utils import style_metric_table

BENCHMARK_DIR = Path('benchmark_results')
PALETTE_LIST = [PALETTE['blue'], PALETTE['green'], PALETTE['red'], PALETTE['yellow'], PALETTE['purple']]
TYPE_COLORS = {'tflite': PALETTE['blue'], 'keras': PALETTE['red']}

cfg.apply()

print(f'Benchmark dir: {BENCHMARK_DIR}')
print(f'Figures dir: {FIGURES_DIR}')


# %% [markdown]
# ## 2. Load Benchmark Reports
#
# Each JSON file written by prediction/src/benchmark_inference.py on one device is loaded here.
# The per-run latency list is unpacked into a tidy DataFrame (one row per inference pass).

# %%
# Loads all JSON reports from benchmark_dir; returns a tidy per-run DataFrame and a list of summary dicts.
def load_benchmark_reports(benchmark_dir) -> tuple[pd.DataFrame, list[dict]]:
    json_files = sorted(benchmark_dir.glob('*.json'))
    if not json_files:
        print(f'No benchmark JSON files found in {benchmark_dir}.')
        print('Run prediction/src/benchmark_inference.py on each device first.')
        return pd.DataFrame(), []

    rows = []
    summaries = []

    for jf in json_files:
        report = json.loads(jf.read_text())
        label = report['device']['label']
        model_type = report['model']['type']
        hostname = report['device'].get('hostname', '')
        platform = report['device'].get('platform', '')
        gpu_name = report['device'].get('gpu_name') or 'none'
        cpu_count = report['device'].get('cpu_count')
        ram_gb = report['device'].get('ram_gb')
        size_mb = report['model'].get('size_mb')
        res = report['results']

        for latency_ms in res['latencies_ms']:
            rows.append({
                'device': label,
                'model_type': model_type,
                'latency_ms': latency_ms,
                'hostname': hostname,
            })

        summaries.append({
            'device': label,
            'hostname': hostname,
            'platform': platform[:60],
            'cpu_count': cpu_count,
            'ram_gb': ram_gb,
            'gpu': gpu_name,
            'model_type': model_type,
            'model_size_mb': size_mb,
            'runs': report['config']['runs'],
            'mean_ms': res['mean_ms'],
            'median_ms': res['median_ms'],
            'std_ms': res['std_ms'],
            'p95_ms': res['p95_ms'],
            'p99_ms': res['p99_ms'],
            'throughput_fps': res['throughput_fps'],
            'source_file': jf.name,
        })

    df = pd.DataFrame(rows)
    print(f'Loaded {len(json_files)} report(s), {len(df)} total runs.')
    return df, summaries


df, summaries = load_benchmark_reports(BENCHMARK_DIR)
summary_df = pd.DataFrame(summaries) if summaries else pd.DataFrame()
df.head()

# %% [markdown]
# ## 3. Latency Distribution - Violin Plot
#
# Each violin shows the full per-run latency distribution for one device and model-type combination.
# Wider sections indicate more runs in that latency range.

# %%
if not df.empty:
    groups = df.groupby(['device', 'model_type'], sort=False)
    group_keys = list(groups.groups.keys())
    group_labels = [f'{d}\n({m})' for d, m in group_keys]
    group_data = [groups.get_group(k)['latency_ms'].values for k in group_keys]

    device_names = list(dict.fromkeys(d for d, _ in group_keys))
    device_color = {dev: PALETTE_LIST[i % len(PALETTE_LIST)] for i, dev in enumerate(device_names)}
    colors = [device_color[d] for d, _ in group_keys]

    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))
    parts = ax.violinplot(group_data, positions=range(len(group_keys)), showmedians=True, showextrema=True)

    for patch, color in zip(parts['bodies'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for part_name in ('cmedians', 'cmins', 'cmaxes', 'cbars'):
        if part_name in parts:
            parts[part_name].set_color('black')
            parts[part_name].set_linewidth(1.0)

    ax.set_xticks(range(len(group_keys)))
    ax.set_xticklabels(group_labels, fontsize=cfg.tick_size)
    ax.set_ylabel('Latency (ms)', fontsize=cfg.label_size)
    ax.set_title('Inference Latency Distribution per Device', fontsize=cfg.title_size)
    ax.grid(axis='y', alpha=cfg.grid_alpha)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))

    legend_patches = [mpatches.Patch(color=device_color[d], label=d) for d in device_names]
    ax.legend(handles=legend_patches, fontsize=cfg.legend_size)

    fig.tight_layout()
    out = FIGURES_DIR / 'benchmark_latency_violin.pdf'
    fig.savefig(out, dpi=cfg.dpi)
    print(f'saved: {out}')
    plt.show()

# %% [markdown]
# ## 4. Mean Latency Comparison - Bar Chart
#
# Mean latency plus minus one standard deviation per device and model type.

# %%
if not summary_df.empty:
    model_types = summary_df['model_type'].unique().tolist()
    devices = summary_df['device'].unique().tolist()

    x = np.arange(len(devices))
    bar_width = 0.8 / max(len(model_types), 1)
    offsets = np.linspace(-bar_width * (len(model_types) - 1) / 2, bar_width * (len(model_types) - 1) / 2, len(model_types))

    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))

    for i, mtype in enumerate(model_types):
        sub = summary_df[summary_df['model_type'] == mtype].set_index('device').reindex(devices)
        means = sub['mean_ms'].values.astype(float)
        stds = sub['std_ms'].values.astype(float)
        color = TYPE_COLORS.get(mtype, PALETTE_LIST[i % len(PALETTE_LIST)])
        ax.bar(
            x + offsets[i], means, bar_width * 0.9,
            yerr=stds, capsize=4,
            label=mtype, color=color, alpha=0.85,
            error_kw={'elinewidth': 1.2, 'ecolor': 'black'},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(devices, fontsize=cfg.tick_size)
    ax.set_ylabel('Mean latency (ms)', fontsize=cfg.label_size)
    ax.set_title('Mean Inference Latency per Device', fontsize=cfg.title_size)
    ax.legend(title='Model type', fontsize=cfg.legend_size)
    ax.grid(axis='y', alpha=cfg.grid_alpha)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))

    fig.tight_layout()
    out = FIGURES_DIR / 'benchmark_latency_bar.pdf'
    fig.savefig(out, dpi=cfg.dpi)
    print(f'saved: {out}')
    plt.show()


# %% [markdown]
# ## 5. Throughput Comparison
#
# Throughput in inference passes per second (fps = 1000 / mean_ms).
# Higher is better. Pi should be at or above 1 fps for real-time operation with a 30-second capture interval.

# %%
if not summary_df.empty:
    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))

    for i, mtype in enumerate(model_types):
        sub = summary_df[summary_df['model_type'] == mtype].set_index('device').reindex(devices)
        fps = sub['throughput_fps'].values.astype(float)
        color = TYPE_COLORS.get(mtype, PALETTE_LIST[i % len(PALETTE_LIST)])
        ax.bar(x + offsets[i], fps, bar_width * 0.9, label=mtype, color=color, alpha=0.85)

    ax.axhline(y=1.0, color=PALETTE['grey'], linestyle='--', linewidth=1.0, label='1 fps')

    ax.set_xticks(x)
    ax.set_xticklabels(devices, fontsize=cfg.tick_size)
    ax.set_ylabel('Inferences/s (higher is better)', fontsize=cfg.label_size)
    ax.set_title('Inference Throughput per Device', fontsize=cfg.title_size)
    ax.legend(title='Model type', fontsize=cfg.legend_size)
    ax.grid(axis='y', alpha=cfg.grid_alpha)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))

    fig.tight_layout()
    out = FIGURES_DIR / 'benchmark_throughput_bar.pdf'
    fig.savefig(out, dpi=cfg.dpi)
    print(f'saved: {out}')
    plt.show()


# %% [markdown]
# ## 6. Consolidated Benchmark Tables
#
# Ranking-oriented detail and aggregate tables for hardware selection and deployment decisions.

# %%
if summary_df.empty:
    print('No benchmark summaries loaded. Run section 2 first.')
else:
    detail_cols = [
        'device',
        'model_type',
        'mean_ms',
        'median_ms',
        'std_ms',
        'p95_ms',
        'p99_ms',
        'throughput_fps',
    ]
    detail_df = summary_df[detail_cols].copy().sort_values(['mean_ms', 'throughput_fps'], ascending=[True, False])
    detail_df['realtime_ok'] = detail_df['throughput_fps'] >= 1.0
    display(
        style_metric_table(
            detail_df.set_index(['device', 'model_type']),
            caption='Detailed Inference Benchmark Table',
            precision=2,
        )
    )

    aggregate_df = (
        summary_df.groupby('device', as_index=False)
        .agg(
            reports=('device', 'count'),
            mean_ms=('mean_ms', 'mean'),
            p95_ms=('p95_ms', 'mean'),
            throughput_fps=('throughput_fps', 'mean'),
            best_throughput_fps=('throughput_fps', 'max'),
        )
        .sort_values('mean_ms', ascending=True)
    )
    aggregate_df['realtime_all_reports'] = aggregate_df['throughput_fps'] >= 1.0
    display(
        style_metric_table(
            aggregate_df.set_index('device'),
            caption='Device-Level Aggregate Benchmark Table',
            precision=2,
        )
    )


"""Training curve visualization from TensorBoard event logs.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import cfg

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# Loads TensorBoard scalars from a model's logs/ directory.
def load_tensorboard_scalars(
    log_dir: str | Path,
    run_id: str | None = None,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log_dir = Path(log_dir)

    if run_id is None:
        runs = sorted(path.name for path in log_dir.iterdir() if path.is_dir())
        if not runs:
            raise FileNotFoundError(f'no runs found in {log_dir}')
        run_id = runs[-1]

    run_path = log_dir / run_id
    result: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {'train': {}, 'val': {}}

        # Load scalars from event files for both splits.
    for split, subdir in [('train', 'train'), ('val', 'validation')]:
        split_path = run_path / subdir
        if not split_path.exists():
            continue

        event_accumulator = EventAccumulator(str(split_path), size_guidance={'tensors': 0, 'scalars': 0})
        event_accumulator.Reload()

        # Extract tensor and scalar data into numpy arrays.
        for tag in event_accumulator.Tags().get('tensors', []):
            if not tag.startswith('epoch_'):
                continue
            events = event_accumulator.Tensors(tag)
            steps = np.array([event.step for event in events])
            values = np.array([
                np.frombuffer(event.tensor_proto.tensor_content, dtype=np.float32).item()
                if event.tensor_proto.tensor_content
                else event.tensor_proto.float_val[0]
                for event in events
            ])
            result[split][tag] = (steps, values)

        for tag in event_accumulator.Tags().get('scalars', []):
            if tag not in result[split]:
                events = event_accumulator.Scalars(tag)
                steps = np.array([event.step for event in events])
                values = np.array([event.value for event in events])
                result[split][tag] = (steps, values)

    return result

# Plots train/val curves for selected metric tags.
def plot_training_curves(
    scalars: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    metric_tags: list[str],
    title: str = 'Training History',
    save_path: Path | None = None,
) -> Figure:
    n_metrics = len(metric_tags)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(cfg.fig_width, 4 * n_metrics), squeeze=False)

    for index, tag in enumerate(metric_tags):
        ax = axes[index, 0]

        if tag in scalars['train']:
            steps, values = scalars['train'][tag]
            ax.plot(steps, values, color=cfg.model_color, linestyle='-', label='Train')

        if tag in scalars.get('val', {}):
            steps, values = scalars['val'][tag]
            ax.plot(steps, values, color=cfg.baseline_color, linestyle='--', label='Validation')

        ax.set_xlabel('Epoch')
        ax.set_ylabel(tag.replace('epoch_', '').replace('_', ' ').title())
        ax.legend()
        ax.set_title(tag)

    fig.suptitle(title)
    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return fig

# Compares a single metric across multiple training runs on one axes.
def plot_multi_run_comparison(
    runs: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]],
    metric_tag: str,
    title: str | None = None,
    save_path: Path | None = None,
) -> Figure:
    fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height))

    for index, (name, scalars) in enumerate(runs.items()):
        color = cfg.feature_color(index)

        if metric_tag in scalars['train']:
            steps, values = scalars['train'][metric_tag]
            ax.plot(steps, values, color=color, linestyle='-', label=f'{name} (train)')

        if metric_tag in scalars.get('val', {}):
            steps, values = scalars['val'][metric_tag]
            ax.plot(steps, values, color=color, linestyle='--', label=f'{name} (val)')

    ax.set_xlabel('Epoch')
    ax.set_ylabel(metric_tag.replace('epoch_', '').replace('_', ' ').title())
    ax.set_title(title or metric_tag)
    ax.legend()

    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)

    return fig

# Summary DataFrame of final-epoch scalar values across runs.
def training_summary_table(
    all_runs: dict[str, dict[str, dict[str, tuple]]],
    tags: list[str] | None = None,
) -> pd.DataFrame:
    if tags is None:
        tags = [
            'epoch_loss',
            'epoch_img_output_loss',
            'epoch_meteo_output_loss',
            'epoch_learning_rate',
        ]

    rows = []
    for name, scalars in all_runs.items():
        row: dict[str, object] = {'Model': name}
        train_steps = None
        for tag in tags:
            if tag in scalars.get('train', {}):
                steps, values = scalars['train'][tag]
                row[f'train_{tag}'] = float(values[-1])
                if train_steps is None:
                    train_steps = int(steps[-1]) + 1
            if tag in scalars.get('val', {}):
                _, values = scalars['val'][tag]
                row[f'val_{tag}'] = float(values[-1])
        row['epochs'] = train_steps
        rows.append(row)

    df = pd.DataFrame(rows).set_index('Model')
    cols = [c for c in ['epochs'] + [f'{s}_{t}' for s in ('train', 'val') for t in tags] if c in df.columns]
    return df[cols]


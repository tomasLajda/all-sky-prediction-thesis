"""Evaluate the trained model on the test split and export visual checks.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime as DateTime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from pydantic import BaseModel

from create_sequence import METEO_FEATURES, build_sequences, build_single_sequence, load_colors_yaml
from dataset_config import load_dataset_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_OFFSETS = [30, 60, 90, 120, 150, 180]
INPUT_OFFSETS = [270, 240, 210, 180, 150, 120, 90, 60, 30, 0]

SEASON_MAP = {12: 'winter', 1: 'winter', 2: 'winter',
              3: 'spring', 4: 'spring', 5: 'spring',
              6: 'summer', 7: 'summer', 8: 'summer',
              9: 'autumn', 10: 'autumn', 11: 'autumn'}

INPUT_LABELS = ['input_t-270', 'input_t-240', 'input_t-210', 'input_t-180', 'input_t-150',
                'input_t-120', 'input_t-90', 'input_t-60', 'input_t-30', 'input_t']
TARGET_LABELS = ['target_t+30', 'target_t+60', 'target_t+90', 'target_t+120', 'target_t+150', 'target_t+180']

# Evaluation configuration.
class EvalConfig(BaseModel):
    dataset: str = 'PVAMM'
    all_csv: Path | None = None
    checkpoint: Path = PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.keras'
    output_dir: Path = PROJECT_ROOT
    batch_size: int = 16
    gpu: int | None = None
    no_plots: bool = False
    num_plots: int = 0

def parse_sample_datetime(img_path: str) -> DateTime:
    # Filename stem encodes timestamp: YYYYMMDDHHmmss
    stem = Path(img_path).stem
    return DateTime.strptime(stem[:14], '%Y%m%d%H%M%S')

def sky_condition_label(csi: float) -> str:
    if csi >= 0.8:
        return 'clear'
    if csi >= 0.5:
        return 'mostly_clear'
    if csi >= 0.2:
        return 'partly_cloudy'
    return 'overcast'

# Reverts Z-score normalization to uint8 for visualization.
def unnormalize_image(img: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((img * std) + mean, 0, 255).astype(np.uint8)

# Returns (ssim, mae, rmse) between a true and predicted uint8 image.
def compute_metrics(true_img: np.ndarray, pred_img: np.ndarray) -> tuple[float, float, float]:
    ssim = tf.image.ssim(tf.convert_to_tensor(true_img), tf.convert_to_tensor(pred_img), max_val=255).numpy()
    diff = np.abs(true_img.astype(np.float32) - pred_img.astype(np.float32))
    return float(ssim), float(diff.mean()), float(np.sqrt((diff ** 2).mean()))

# Builds a metadata dict for one sample.
def build_meta_row(meta_row: pd.Series) -> dict:
    try:
        dt = parse_sample_datetime(str(meta_row['input_t']))
    except (ValueError, KeyError):
        dt = DateTime(1970, 1, 1)
    
    csi_t = float(meta_row['input_t_CSI'])
    csi_input_mean = float(np.mean([meta_row[f'{lbl}_CSI'] for lbl in INPUT_LABELS]))
    target_csi = {offset: float(meta_row[f'{lbl}_CSI']) for offset, lbl in zip(OUT_OFFSETS, TARGET_LABELS)}
    row = {
        'datetime_t': dt.strftime('%Y-%m-%d %H:%M:%S'),
        'year': dt.year, 'month': dt.month, 'day': dt.day,
        'hour': dt.hour, 'minute': dt.minute,
        'season': SEASON_MAP[dt.month],
        'ghi_t': float(meta_row['input_t_GHI']),
        'rh_t': float(meta_row['input_t_RH']),
        'temp_t': float(meta_row['input_t_T']),
        'sza_t': float(meta_row['input_t_SZA']),
        'csi_t': csi_t,
        'csi_input_mean': csi_input_mean,
        'sky_condition': sky_condition_label(csi_t),
        'csi_delta': round(target_csi[OUT_OFFSETS[0]] - csi_t, 4),
        'sky_condition_target': sky_condition_label(target_csi[OUT_OFFSETS[0]]),
        'input_t_path': str(meta_row['input_t']),
    }

    for offset, lbl in zip(OUT_OFFSETS, TARGET_LABELS):
        row[f'csi_t{offset}'] = target_csi[offset]
    return row

def save_meteo_csv(path: Path, meteo_true: np.ndarray, meteo_pred: np.ndarray, scaler) -> None:
    shape = meteo_true.shape
    true_unscaled = scaler.inverse_transform(meteo_true.reshape(-1, shape[-1])).reshape(shape)
    pred_unscaled = scaler.inverse_transform(meteo_pred.reshape(-1, shape[-1])).reshape(shape)

    with path.open('w', newline='') as fh:
        writer = csv.writer(fh)
        header = [f'true_t{i}_{f}' for i in range(shape[1]) for f in METEO_FEATURES]
        header += [f'pred_t{i}_{f}' for i in range(shape[1]) for f in METEO_FEATURES]
        writer.writerow(header)
        for true_row, pred_row in zip(true_unscaled, pred_unscaled):
            writer.writerow(true_row.flatten().tolist() + pred_row.flatten().tolist())

    print(f'Saved meteo predictions to: {path}')

def save_image_metrics_csv(path: Path, model_scores: dict, persist_scores: dict) -> None:
    keys = ['ssim', 'mae', 'rmse']
    with path.open('w', newline='') as fh:
        writer = csv.writer(fh)
        header = ([f'{k}_t{o}' for k in keys for o in OUT_OFFSETS]
                  + [f'persist_{k}_t{o}' for k in keys for o in OUT_OFFSETS])
        writer.writerow(header)
        n = len(model_scores['ssim'][OUT_OFFSETS[0]])

        for i in range(n):
            row = [model_scores[k][o][i] for k in keys for o in OUT_OFFSETS]
            row += [persist_scores[k][o][i] for k in keys for o in OUT_OFFSETS]
            writer.writerow(row)

    print(f'Saved image metrics to: {path}')

def save_plot(vis_dir: Path, sample_idx: int, x_batch, y_batch, y_pred_img, batch_item_idx: int,
               mean_rgb, std_rgb, ssim_t30: float) -> None:
    fig, axes = plt.subplots(3, 6, figsize=(20, 4.5))
    plt.suptitle(f'Multi-Step Sky Sequence Prediction #{sample_idx}', fontsize=16)

    input_slots = [0, None, -4, -3, -2, -1]
    for slot_idx, input_idx in enumerate(input_slots):
        if input_idx is None:
            axes[0, slot_idx].text(0.5, 0.5, '...', ha='center', va='center', fontsize=26, color='dimgray')
            axes[0, slot_idx].axis('off')
            continue
        offset = INPUT_OFFSETS[input_idx]
        img = unnormalize_image(x_batch['img_seq'][batch_item_idx, input_idx], mean_rgb, std_rgb)
        axes[0, slot_idx].imshow(img)
        axes[0, slot_idx].set_title(f'Input t-{offset}' if offset > 0 else 'Input t (Current)')
        axes[0, slot_idx].axis('off')

    for out_idx, offset in enumerate(OUT_OFFSETS):
        axes[1, out_idx].imshow(unnormalize_image(y_batch['img_output'][batch_item_idx, out_idx], mean_rgb, std_rgb))
        axes[1, out_idx].set_title(f'Truth t+{offset}')
        axes[1, out_idx].axis('off')
        axes[2, out_idx].imshow(unnormalize_image(y_pred_img[batch_item_idx, out_idx], mean_rgb, std_rgb))
        axes[2, out_idx].set_title(f'Prediction t+{offset}', color='red')
        axes[2, out_idx].axis('off')

    plt.tight_layout()
    plt.savefig(vis_dir / f'sequence_{sample_idx:04d}_t30ssim_{ssim_t30:.3f}.png', bbox_inches='tight')
    plt.close(fig)

# Runs evaluation on the test set.
def evaluate_visuals(config: EvalConfig) -> None:
    ds = load_dataset_config(config.dataset)

    if config.all_csv is not None:
        print(f'Loading single-manifest dataset from {config.all_csv}...')
        eval_seq, meteo_scaler = build_single_sequence(
            csv=config.all_csv, batch_size=config.batch_size,
            img_root=PROJECT_ROOT, colors_yaml=ds.colors_yaml,
        )
        eval_meta_df = pd.read_csv(config.all_csv)
    else:
        print('Loading test dataset...')
        _, _, eval_seq, meteo_scaler = build_sequences(
            train_csv=ds.manifests_dir / 'train.csv',
            val_csv=ds.manifests_dir / 'val.csv',
            test_csv=ds.manifests_dir / 'test.csv',
            batch_size=config.batch_size,
            img_root=PROJECT_ROOT, colors_yaml=ds.colors_yaml,
        )
        eval_meta_df = pd.read_csv(ds.manifests_dir / 'test.csv')

    print(f'Loading model from {config.checkpoint}...')
    model = tf.keras.models.load_model(str(config.checkpoint), compile=False, safe_mode=False)
    mean_rgb, std_rgb = load_colors_yaml(ds.colors_yaml)

    vis_dir = config.output_dir / 'test_visualizations'
    if not config.no_plots:
        vis_dir.mkdir(parents=True, exist_ok=True)
        print(f'Saving visualization plots to: {vis_dir}')

    # Persistence baseline metrics.
    def empty_scores() -> dict:
        return {k: {o: [] for o in OUT_OFFSETS} for k in ('ssim', 'mae', 'rmse')}

    model_scores, persist_scores = empty_scores(), empty_scores()
    all_meteo_true, all_meteo_pred, all_meta_rows = [], [], []
    sample_idx = 0

    for batch_idx in range(len(eval_seq)):
        print(f'Processing batch {batch_idx + 1}/{len(eval_seq)}...', end='\r')
        x_batch, y_batch = eval_seq[batch_idx]
        y_pred_img, y_pred_meteo = model.predict(x_batch, verbose=0)
        all_meteo_true.extend(y_batch['meteo_output'])
        all_meteo_pred.extend(y_pred_meteo)

        for item_idx in range(len(y_pred_img)):
            persist_frame = unnormalize_image(x_batch['img_seq'][item_idx, -1], mean_rgb, std_rgb)
            ssim_t30 = None

            for out_idx, offset in enumerate(OUT_OFFSETS):
                true_img = unnormalize_image(y_batch['img_output'][item_idx, out_idx], mean_rgb, std_rgb)
                pred_img = unnormalize_image(y_pred_img[item_idx, out_idx], mean_rgb, std_rgb)

                ssim, mae, rmse = compute_metrics(true_img, pred_img)
                p_ssim, p_mae, p_rmse = compute_metrics(true_img, persist_frame)

                model_scores['ssim'][offset].append(ssim)
                model_scores['mae'][offset].append(mae)
                model_scores['rmse'][offset].append(rmse)
                persist_scores['ssim'][offset].append(p_ssim)
                persist_scores['mae'][offset].append(p_mae)
                persist_scores['rmse'][offset].append(p_rmse)

                if offset == OUT_OFFSETS[0]:
                    ssim_t30 = ssim

            all_meta_rows.append(build_meta_row(eval_meta_df.iloc[sample_idx]))

            if not config.no_plots and (config.num_plots == 0 or sample_idx < config.num_plots):
                save_plot(vis_dir, sample_idx, x_batch, y_batch, y_pred_img, item_idx,
                           mean_rgb, std_rgb, ssim_t30)

            sample_idx += 1

    print('\nFinal Evaluation on Test Set:')
    for offset in OUT_OFFSETS:
        print(f't+{offset:3d}s - SSIM: {np.mean(model_scores["ssim"][offset]):.4f}  '
              f'MAE: {np.mean(model_scores["mae"][offset]):.2f}  '
              f'RMSE: {np.mean(model_scores["rmse"][offset]):.2f}')

    meteo_true_np = np.array(all_meteo_true)
    meteo_pred_np = np.array(all_meteo_pred)

    try:
        save_meteo_csv(config.output_dir / 'predictions_meteo.csv', meteo_true_np, meteo_pred_np, meteo_scaler)
    except Exception as exc:
        print(f'Failed to save meteo predictions: {exc}')

    try:
        save_image_metrics_csv(config.output_dir / 'predictions_image_metrics.csv', model_scores, persist_scores)
    except Exception as exc:
        print(f'Failed to save image metrics: {exc}')

    try:
        out_meta = config.output_dir / 'predictions_sequence_meta.csv'
        pd.DataFrame(all_meta_rows).to_csv(out_meta, index=False)
        print(f'Saved sequence metadata to: {out_meta}')
    except Exception as exc:
        print(f'Failed to save sequence metadata: {exc}')

    if not config.no_plots:
        print(f'Saved all visualizations to: {vis_dir}')


# Parses CLI arguments.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate or run inference with the ConvLSTM all-sky model')
    parser.add_argument('--dataset', default='PVAMM',
                        help='Dataset name (PVAMM, FIT) or path to a dataset YAML config')
    parser.add_argument('--all-csv', type=Path, default=None,
                        help='Single manifest CSV (no split). Overrides dataset train/val/test manifests.')
    parser.add_argument('--checkpoint', type=Path, default=PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.keras',
                        help='Path to the model checkpoint to load')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT,
                        help='Directory for predictions_*.csv and test_visualizations/')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--gpu', type=int, help='GPU index to use')
    parser.add_argument('--no-plots', action='store_true', help='Skip generating visualization plots')
    parser.add_argument('--num-plots', type=int, default=0, help='Number of plots to generate (0 = all)')
    return parser.parse_args()


# Limits TF to one GPU.
def configure_gpu(gpu_id: int | None) -> None:
    if gpu_id is None:
        return
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus or gpu_id >= len(gpus):
        print(f'warning: GPU {gpu_id} not found')
        return
    try:
        tf.config.set_visible_devices(gpus[gpu_id], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[gpu_id], True)
    except RuntimeError as exc:
        print(exc)

def main() -> None:
    args = parse_args()
    config = EvalConfig(**vars(args))
    if not config.checkpoint.is_absolute():
        config.checkpoint = PROJECT_ROOT / config.checkpoint
    if not config.output_dir.is_absolute():
        config.output_dir = Path.cwd() / config.output_dir
    configure_gpu(config.gpu)
    evaluate_visuals(config)

if __name__ == '__main__':
    main()

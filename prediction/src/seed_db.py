"""Populate predictions.db from the test CSV for local app testing.

Author: Tomas Lajda - xlajdat00.
"""
from __future__ import annotations

import argparse
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import pandas as pd
import tensorflow as tf
from pydantic import BaseModel

from create_sequence import COLORS_YAML, METEO_FEATURES, build_sequences, load_colors_yaml
from db_schema import CREATE_TABLE, INSERT_REPLACE, OFFSETS
from evaluate import unnormalize_image
from run_tflite import invoke_interpreter, load_scaler
from tflite_loader import Interpreter

if TYPE_CHECKING:
    import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_INDEX = {feature: idx for idx, feature in enumerate(METEO_FEATURES)}

# Database seeding config.
class SeedConfig(BaseModel):
    samples: int = 120
    test_csv: Path = PROJECT_ROOT / 'data' / 'manifests' / 'PVAMM' / 'test.csv'
    train_csv: Path = PROJECT_ROOT / 'data' / 'manifests' / 'PVAMM' / 'train.csv'
    model: Path = PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.tflite'
    scaler: Path = PROJECT_ROOT / 'checkpoints' / 'meteo_scaler.pkl'
    pred_db: Path = PROJECT_ROOT / 'predictions.db'
    reset: bool = False

# Encodes RGB image as PNG bytes for SQLite BLOB storage.
def img_to_blob(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return bytes(buf) if ok else b''

# Runs inference on N test samples and writes predictions to the database.
def run(config: SeedConfig) -> None:
    print(f'Loading TFLite model from {config.model}...')
    interpreter = Interpreter(model_path=str(config.model))
    interpreter.allocate_tensors()

    scaler = load_scaler(config.scaler, config.train_csv)

    mean_rgb, std_rgb = load_colors_yaml(COLORS_YAML)

    print(f'Loading up to {config.samples} samples from {config.test_csv}...')
    _, _, test_seq, _ = build_sequences(
        train_csv=config.train_csv,
        test_csv=config.test_csv,
        batch_size=1,
        shuffle_train=False,
    )
    n = min(config.samples, len(test_seq))
    print(f'Running inference on {n} samples...')

    con = sqlite3.connect(str(config.pred_db))
    con.execute('PRAGMA journal_mode = WAL')
    if config.reset:
        con.execute('DROP TABLE IF EXISTS predictions')
        print('Dropped existing predictions table.')
    con.execute(CREATE_TABLE)
    con.commit()

    df = pd.read_csv(config.test_csv)
    base_time = datetime.now(tz=timezone.utc)

    for i in range(n):
        X_batch, y_batch = test_seq[i]

        t0 = time.perf_counter()
        img_out, meteo_out = invoke_interpreter(interpreter, X_batch['img_seq'], X_batch['meteo_seq'])
        inference_ms = (time.perf_counter() - t0) * 1000

        if img_out is None or meteo_out is None:
            print(f'  Sample {i}: skipped (unexpected output shapes)')
            continue

        n_steps = len(OFFSETS)
        pred_imgs = [unnormalize_image(img_out[0, step_idx], mean_rgb, std_rgb) for step_idx in range(n_steps)]
        true_imgs = [unnormalize_image(y_batch['img_output'][0, step_idx], mean_rgb, std_rgb) for step_idx in range(n_steps)]
        pred_blobs = [img_to_blob(img) for img in pred_imgs]

        ssims = [
            float(
                tf.image.ssim(
                    tf.convert_to_tensor(true_imgs[step_idx]),
                    tf.convert_to_tensor(pred_imgs[step_idx]),
                    max_val=255,
                ).numpy()
            )
            for step_idx in range(n_steps)
        ]

        pred_meteo = scaler.inverse_transform(meteo_out[0])
        true_meteo_all = scaler.inverse_transform(y_batch['meteo_output'][0])
        true_meteo_ref = true_meteo_all[0]

        pred_meteo_vals = []
        for step_idx in range(n_steps):
            pred_meteo_vals.extend([
                float(pred_meteo[step_idx, FEATURE_INDEX['GHI']]),
                float(pred_meteo[step_idx, FEATURE_INDEX['RH']]),
                float(pred_meteo[step_idx, FEATURE_INDEX['T']]),
                float(pred_meteo[step_idx, FEATURE_INDEX['CSI']]),
            ])

        captured_at = (base_time - timedelta(seconds=30 * (n - 1 - i))).isoformat()

        input_img_path = None
        try:
            input_img_path = str(PROJECT_ROOT / df.iloc[i]['input_t'])
        except Exception:
            pass

        con.execute(INSERT_REPLACE, (
            captured_at, input_img_path,
            *pred_blobs,
            float(true_meteo_ref[FEATURE_INDEX['GHI']]),
            float(true_meteo_ref[FEATURE_INDEX['RH']]),
            float(true_meteo_ref[FEATURE_INDEX['T']]),
            float(true_meteo_ref[FEATURE_INDEX['CSI']]),
            *pred_meteo_vals,
            *ssims,
            inference_ms,
        ))
        con.commit()

        if (i + 1) % 10 == 0 or i == n - 1:
            print(f'  {i+1}/{n}  SSIM_t30={ssims[0]:.3f}  {inference_ms:.0f}ms')

    print(f'\nDone. {n} rows written to {config.pred_db}')
    print('Launch the app with:')
    print('  streamlit run src/app.py')

# Parses command line arguments for database seeding.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Seed predictions.db from test CSV for local Streamlit testing')
    p.add_argument('--samples', type=int, default=120)
    p.add_argument('--test-csv', type=Path, default=PROJECT_ROOT / 'data' / 'manifests' / 'PVAMM' / 'test.csv')
    p.add_argument('--train-csv', type=Path, default=PROJECT_ROOT / 'data' / 'manifests' / 'PVAMM' / 'train.csv')
    p.add_argument('--model', type=Path, default=PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.tflite')
    p.add_argument('--scaler', type=Path, default=PROJECT_ROOT / 'checkpoints' / 'meteo_scaler.pkl')
    p.add_argument('--pred-db', type=Path, default=PROJECT_ROOT / 'predictions.db')
    p.add_argument('--reset', action='store_true')
    return p.parse_args()

def main() -> None:
    config = SeedConfig(**vars(parse_args()))
    run(config)

if __name__ == '__main__':
    main()

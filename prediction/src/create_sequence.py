"""TensorFlow data pipeline for ConvLSTM all-sky image sequence training.

Manifest columns come from create_manifest.py:
- image columns: input_t-270 ... input_t, target_t+30 ... target_t+180
- meteo columns: {label}_{GHI,RH,T,SZA,CSI}

Images are normalized with x / 255.0 when no channel stats are provided.

Each sample returns:
- X = (img_seq, meteo_seq)
- y = (target_img, target_meteo)

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Constants
COLORS_YAML = PROJECT_ROOT / "data" / "metadata" / "PVAMM_colors.yaml"

# Input columns expected by the model.
IMG_COLS = [
    "input_t-270",
    "input_t-240",
    "input_t-210",
    "input_t-180",
    "input_t-150",
    "input_t-120",
    "input_t-90",
    "input_t-60",
    "input_t-30",
    "input_t",
]
TARGET_IMG_COLS = [
    "target_t+30",
    "target_t+60",
    "target_t+90",
    "target_t+120",
    "target_t+150",
    "target_t+180",
]
METEO_FEATURES = ["GHI", "RH", "T", "SZA", "CSI"]
SEQ_LEN = len(IMG_COLS)
TARGET_SEQ_LEN = len(TARGET_IMG_COLS)
N_METEO = len(METEO_FEATURES)
# Equirectangular output from preprocessing
IMG_SHAPE = (64, 256, 3)

# Per-channel stats (R, G, B) in uint8 space.
class ChannelStats(BaseModel):
    R: float
    G: float
    B: float

# Mean and std per channel, loaded from YAML.
class ColorStats(BaseModel):
    mean: ChannelStats
    std: ChannelStats

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        mean_rgb = np.array([self.mean.R, self.mean.G, self.mean.B], dtype=np.float32)
        std_rgb = np.array([self.std.R, self.std.G, self.std.B], dtype=np.float32)
        return mean_rgb, std_rgb

# Loads color stats from YAML.
def load_colors_yaml(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    with Path(path).open() as f:
        data = yaml.safe_load(f)
    return ColorStats(**data).to_arrays()

# Loads and normalizes an image. Uses Z-score if stats given, else [0, 1] scaling.
def load_image(
    path: str | Path,
    mean: np.ndarray | None = None,
    std:  np.ndarray | None = None,
) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

    if mean is not None and std is not None:
        return (img - mean) / std
    return img / 255.0

# Returns meteo column names for the given frame label.
def meteo_cols_for(label: str) -> list[str]:
    return [f"{label}_{f}" for f in METEO_FEATURES]

# Keras Sequence for batched image+meteo training data.
class AllSkySequence(tf.keras.utils.Sequence):

    def __init__(
        self,
        df: pd.DataFrame,
        batch_size: int = 8,
        meteo_scaler: StandardScaler | None = None,
        shuffle: bool = True,
        img_root: Path | None = None,
        colors_yaml: str | Path | None = COLORS_YAML,
    ):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.meteo_scaler = meteo_scaler
        self.shuffle = shuffle
        self.img_root = img_root or PROJECT_ROOT
        self.indices = np.arange(len(self.df))
        # Load channel stats for normalization.
        if colors_yaml is not None:
            self.img_mean, self.img_std = load_colors_yaml(colors_yaml)
        else:
            self.img_mean = self.img_std = None
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.df) / self.batch_size))

    def __getitem__(self, batch_idx: int):
        batch_indices = self.indices[
            batch_idx * self.batch_size : (batch_idx + 1) * self.batch_size
        ]
        rows = self.df.iloc[batch_indices]
        return self.build_batch(rows)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    # Batch construction
    def build_batch(self, rows: pd.DataFrame):
        batch_img_seq    = []
        batch_meteo_seq  = []
        batch_target_img = []
        batch_target_met = []

        for _, row in rows.iterrows():
            imgs = []
            mets = []
            for col in IMG_COLS:
                img_path = self.img_root / row[col]
                imgs.append(load_image(img_path, self.img_mean, self.img_std))

                meteo_raw = row[meteo_cols_for(col)].values.astype(np.float32)
                mets.append(meteo_raw)

            img_seq = np.stack(imgs, axis=0)
            meteo_seq = np.stack(mets, axis=0)

            t_imgs = []
            t_mets = []
            for col in TARGET_IMG_COLS:
                t_imgs.append(load_image(self.img_root / row[col], self.img_mean, self.img_std))
                t_mets.append(row[meteo_cols_for(col)].values.astype(np.float32))

            target_img = np.stack(t_imgs, axis=0)
            target_meteo = np.stack(t_mets, axis=0)

            if self.meteo_scaler is not None:
                meteo_seq = self.meteo_scaler.transform(meteo_seq)
                target_meteo = self.meteo_scaler.transform(target_meteo)

            batch_img_seq.append(img_seq)
            batch_meteo_seq.append(meteo_seq)
            batch_target_img.append(target_img)
            batch_target_met.append(target_meteo)

        img_tensor = np.stack(batch_img_seq, axis=0).astype(np.float32)
        meteo_tensor = np.stack(batch_meteo_seq, axis=0).astype(np.float32)
        target_img_tensor = np.stack(batch_target_img, axis=0).astype(np.float32)
        target_meteo_tensor = np.stack(batch_target_met, axis=0).astype(np.float32)

        X = {
            "img_seq": img_tensor,
            "meteo_seq": meteo_tensor,
        }
        y = {
            "img_output": target_img_tensor,
            "meteo_output": target_meteo_tensor,
        }
        return X, y

def load_manifest(
    csv_path: str | Path = PROJECT_ROOT / "data" / "training.csv",
) -> pd.DataFrame:
    return pd.read_csv(csv_path)


# Fits a meteo StandardScaler on the training dataframe.
def fit_meteo_scaler(df: pd.DataFrame) -> StandardScaler:
    all_labels = [*IMG_COLS, *TARGET_IMG_COLS]
    values = []
    for f in METEO_FEATURES:
        cols_for_feat = [f"{lbl}_{f}" for lbl in all_labels]
        values.append(df[cols_for_feat].values.flatten())
    X = np.column_stack(values)
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


# Builds train/val/test sequences with a shared meteo scaler.
def build_sequences(
    train_csv: str | Path = PROJECT_ROOT / "data" / "manifests" / "PVAMM" / "train.csv",
    val_csv: str | Path = PROJECT_ROOT / "data" / "manifests" / "PVAMM" / "val.csv",
    test_csv: str | Path = PROJECT_ROOT / "data" / "manifests" / "PVAMM" / "test.csv",
    batch_size: int = 8,
    shuffle_train: bool = True,
    random_state: int = 42,
    img_root: Path | None = None,
    colors_yaml: str | Path | None = COLORS_YAML,
) -> tuple[AllSkySequence, AllSkySequence, AllSkySequence, StandardScaler]:
    df_train = load_manifest(train_csv)
    df_val = load_manifest(val_csv)
    df_test = load_manifest(test_csv)

    scaler = fit_meteo_scaler(df_train)

    train_seq = AllSkySequence(df_train, batch_size, scaler, shuffle=shuffle_train, img_root=img_root, colors_yaml=colors_yaml)
    val_seq = AllSkySequence(df_val, batch_size, scaler, shuffle=False, img_root=img_root, colors_yaml=colors_yaml)
    test_seq = AllSkySequence(df_test, batch_size, scaler, shuffle=False, img_root=img_root, colors_yaml=colors_yaml)

    return train_seq, val_seq, test_seq, scaler

# Builds a sequence from a single CSV.
def build_single_sequence(
    csv: str | Path,
    batch_size: int = 8,
    img_root: Path | None = None,
    colors_yaml: str | Path | None = COLORS_YAML,
) -> tuple[AllSkySequence, StandardScaler]:
    df = load_manifest(csv)
    scaler = fit_meteo_scaler(df)
    seq = AllSkySequence(df, batch_size, scaler, shuffle=False, img_root=img_root, colors_yaml=colors_yaml)
    return seq, scaler

# Wraps an AllSkySequence in a tf.data.Dataset with prefetch.
def build_tf_dataset(
    sequence: AllSkySequence,
    prefetch: int = tf.data.AUTOTUNE,
) -> tf.data.Dataset:
    H, W, C = IMG_SHAPE

    output_signature = (
        {
            "img_seq": tf.TensorSpec(shape=(None, SEQ_LEN, H, W, C), dtype=tf.float32),
            "meteo_seq": tf.TensorSpec(shape=(None, SEQ_LEN, N_METEO),  dtype=tf.float32),
        },
        {
            "img_output": tf.TensorSpec(shape=(None, H, W, C), dtype=tf.float32),
            "meteo_output": tf.TensorSpec(shape=(None, N_METEO), dtype=tf.float32),
        },
    )

    ds = tf.data.Dataset.from_generator(
        lambda: iter(sequence),
        output_signature=output_signature,
    )
    return ds.prefetch(prefetch)

# Manual smoke test
if __name__ == '__main__':
    print('Loading manifest...')
    train_seq, val_seq, test_seq, scaler = build_sequences(batch_size=4)

    print(f'Train batches: {len(train_seq)}')
    print(f'Val batches: {len(val_seq)}')
    print(f'Test batches: {len(test_seq)}')

    X_dict, y_dict = train_seq[0]
    img_seq = X_dict['img_seq']
    meteo_seq = X_dict['meteo_seq']
    t_img = y_dict['img_output']
    t_met = y_dict['meteo_output']

    mean, std = load_colors_yaml(COLORS_YAML)
    print(f'Image normalisation - mean (R,G,B): {mean}  std: {std}')
    print('\nBatch shapes:')
    print(f'  img_seq: {img_seq.shape}  dtype={img_seq.dtype}  range=[{img_seq.min():.2f}, {img_seq.max():.2f}]')
    print(
        f'  meteo_seq: {meteo_seq.shape}  dtype={meteo_seq.dtype}  '
        f'range=[{meteo_seq.min():.2f}, {meteo_seq.max():.2f}]'
    )
    print(f'  target_img: {t_img.shape}  dtype={t_img.dtype}')
    print(f'  target_met: {t_met.shape}  dtype={t_met.dtype}')

    print('\nBuilding tf.data.Dataset...')
    ds = build_tf_dataset(train_seq)
    for batch in ds.take(1):
        X_batch, Y_batch = batch
        print(f'  tf dataset img_seq shape: {X_batch["img_seq"].shape}')
        print(f'  tf dataset meteo shape: {X_batch["meteo_seq"].shape}')
    print('Done')

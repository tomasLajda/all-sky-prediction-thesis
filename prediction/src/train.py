"""Train the ConvLSTM model for all-sky image and meteo prediction.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import tensorflow as tf
from pydantic import BaseModel
from tensorflow.keras import Model, layers

from create_sequence import IMG_SHAPE, N_METEO, SEQ_LEN, build_sequences
from dataset_config import load_dataset_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Training configuration.
class TrainConfig(BaseModel):
    dataset: str = 'PVAMM'
    checkpoint_dir: Path = PROJECT_ROOT / 'checkpoints'
    epochs: int = 30
    batch_size: int = 4
    log_dir: Path | None = None
    gpu: int | None = None

# Builds the ConvLSTM encoder-decoder model.
# Input: img_seq (B,T,H,W,C) and meteo_seq (B,T,N_METEO)
# Output: img_output (B,6,H,W,C) and meteo_output (B,6,N).
def build_model(
    seq_len: int = SEQ_LEN,
    img_shape: tuple[int, int, int] = IMG_SHAPE,
    n_meteo: int = N_METEO,
    future_steps: int = 6,
) -> Model:
    height, width, channels = img_shape

    # Visual encoder 1
    # unroll=True is required for TFLite export.
    img_input = layers.Input(shape=(seq_len, height, width, channels), name='img_seq')

    encoder_1 = layers.ConvLSTM2D(
        filters=32, kernel_size=5, padding='same',
        return_sequences=True, unroll=True, name='convlstm_1',
    )(img_input)
    encoder_1 = layers.BatchNormalization()(encoder_1)
    pool_1 = layers.TimeDistributed(layers.MaxPooling2D(pool_size=(2, 2)))(encoder_1)
    pool_1 = layers.SpatialDropout3D(0.3)(pool_1)

    # Visual encoder 2
    encoder_2 = layers.ConvLSTM2D(
        filters=64, kernel_size=3, padding='same',
        return_sequences=True, unroll=True, name='convlstm_2',
    )(pool_1)
    encoder_2 = layers.BatchNormalization()(encoder_2)
    pool_2 = layers.TimeDistributed(layers.MaxPooling2D(pool_size=(2, 2)))(encoder_2)
    pool_2 = layers.SpatialDropout3D(0.3)(pool_2)

    # Bottleneck
    convlstm_3 = layers.ConvLSTM2D(
        filters=128, kernel_size=3, padding='same',
        return_sequences=False, unroll=True, name='convlstm_bottleneck',
    )(pool_2)
    bottleneck = layers.BatchNormalization()(convlstm_3)
    bottleneck = layers.Dropout(0.3)(bottleneck)

    # Meteo branch
    meteo_input = layers.Input(shape=(seq_len, n_meteo), name='meteo_seq')
    meteo_branch = layers.LSTM(32, return_sequences=False, unroll=True, name='meteo_lstm')(meteo_input)
    meteo_branch = layers.Dropout(0.3)(meteo_branch)
    meteo_branch = layers.Dense(128, activation='relu', name='meteo_dense')(meteo_branch)
    meteo_branch = layers.Dropout(0.3)(meteo_branch)

    # Fuse meteo into bottleneck
    bottleneck_height, bottleneck_width = height // 4, width // 4
    meteo_spatial = layers.RepeatVector(bottleneck_height * bottleneck_width)(meteo_branch)
    meteo_spatial = layers.Reshape((bottleneck_height, bottleneck_width, 128))(meteo_spatial)
    encoded = layers.Concatenate()([bottleneck, meteo_spatial])

    x = layers.RepeatVector(future_steps)(layers.Flatten()(encoded))
    x = layers.Reshape((future_steps, bottleneck_height, bottleneck_width, 256))(x)

    # Decoder up-block 1
    x = layers.TimeDistributed(layers.UpSampling2D(size=(2, 2)))(x)
    # Skip connection from encoder_2
    skip_2 = layers.Lambda(lambda t: t[:, -1, :, :, :])(encoder_2)
    skip_2_seq = layers.RepeatVector(future_steps)(layers.Flatten()(skip_2))
    skip_2_seq = layers.Reshape((future_steps, bottleneck_height * 2, bottleneck_width * 2, 64))(skip_2_seq)
    x = layers.Concatenate()([x, skip_2_seq])
    x = layers.SpatialDropout3D(0.3)(x)
    x = layers.ConvLSTM2D(
        filters=64, kernel_size=3, padding='same',
        return_sequences=True, unroll=True, name='dec_convlstm_1',
    )(x)
    x = layers.BatchNormalization()(x)

    # Decoder up-block 2
    x = layers.TimeDistributed(layers.UpSampling2D(size=(2, 2)))(x)
    # Skip connection from encoder_1
    skip_1 = layers.Lambda(lambda t: t[:, -1, :, :, :])(encoder_1)
    skip_1_seq = layers.RepeatVector(future_steps)(layers.Flatten()(skip_1))
    skip_1_seq = layers.Reshape((future_steps, height, width, 32))(skip_1_seq)
    x = layers.Concatenate()([x, skip_1_seq])
    x = layers.SpatialDropout3D(0.3)(x)
    x = layers.ConvLSTM2D(
        filters=32, kernel_size=3, padding='same',
        return_sequences=True, unroll=True, name='dec_convlstm_2',
    )(x)
    x = layers.BatchNormalization()(x)

    img_out = layers.TimeDistributed(
        layers.Conv2D(channels, 1, padding='same', activation='linear'), name='img_output',
    )(x)

    # Meteo output
    visual_flat = layers.GlobalAveragePooling2D(name='visual_flat')(bottleneck)
    meteo_fused = layers.Concatenate(name='meteo_fusion')([visual_flat, meteo_branch])
    meteo_fused = layers.Dropout(0.3)(meteo_fused)
    meteo_seq = layers.RepeatVector(future_steps)(meteo_fused)
    meteo_out = layers.LSTM(
        n_meteo, return_sequences=True, unroll=True, activation='linear', name='meteo_output',
    )(meteo_seq)

    return Model(inputs=[img_input, meteo_input], outputs=[img_out, meteo_out])

# Trains the model and saves best.keras and final.keras.
def train(config: TrainConfig) -> None:
    ds = load_dataset_config(config.dataset)
    train_csv = ds.manifests_dir / 'train.csv'
    val_csv = ds.manifests_dir / 'val.csv'
    test_csv = ds.manifests_dir / 'test.csv'
    train_seq, val_seq, test_seq, _scaler = build_sequences(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        batch_size=config.batch_size,
        shuffle_train=True,
        img_root=PROJECT_ROOT,
        colors_yaml=ds.colors_yaml,
    )
    print(f'Train batches: {len(train_seq)}  Val: {len(val_seq)}  Test: {len(test_seq)}')

    model = build_model()
    model.summary()

    def smooth_l1_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        # Smooth L1 blends MSE for small errors and MAE for large ones.
        diff = tf.abs(y_true - y_pred)
        return tf.reduce_mean(tf.where(diff < 1.0, 0.5 * tf.square(diff), diff - 0.5))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002),
        loss={'img_output': smooth_l1_loss, 'meteo_output': 'mse'},
        loss_weights={'img_output': 0.8, 'meteo_output': 0.2},
        metrics={
            'img_output': [
                tf.keras.metrics.MeanAbsoluteError(name='mae'),
                tf.keras.metrics.MeanSquaredError(name='mse'),
            ],
            'meteo_output': [
                tf.keras.metrics.RootMeanSquaredError(name='rmse'),
                tf.keras.metrics.MeanAbsoluteError(name='mae'),
            ],
        },
    )

    checkpoint_dir = config.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if config.log_dir is not None:
        log_dir = config.log_dir
    else:
        run_id = datetime.now().strftime('%Y%m%d-%H%M%S')
        log_dir = PROJECT_ROOT / 'logs' / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f'TensorBoard log dir: {log_dir}')

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_dir / 'best.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        # tf.keras.callbacks.ReduceLROnPlateau(
        #     monitor='val_loss',
        #     factor=0.5,
        #     patience=5,
        #     min_lr=1e-6,
        #     verbose=1,
        # ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1,
            update_freq='epoch',
            profile_batch='2,10',
        ),
    ]

    model.fit(train_seq, validation_data=val_seq, epochs=config.epochs, callbacks=callbacks)

    print('\nEvaluating on test set')
    results = model.evaluate(test_seq, return_dict=True)
    for key, value in results.items():
        print(f'  {key}: {value:.4f}')

    out_path = config.checkpoint_dir / 'final.keras'
    model.save(out_path)
    print(f'\nModel saved to {out_path}')
    print(f'TensorBoard command: tensorboard --logdir {log_dir} --port 6006')

# Parses CLI arguments.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train ConvLSTM all-sky predictor')
    parser.add_argument('--dataset', default='PVAMM',
                        help='Dataset name (PVAMM, FIT) or path to a dataset YAML config')
    parser.add_argument('--checkpoint-dir', type=Path, default=PROJECT_ROOT / 'checkpoints',
                        help='Directory to save best.keras and final.keras')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--log-dir', type=Path, default=None)
    parser.add_argument('--gpu', type=int, help='The GPU ID to use for training')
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
    config = TrainConfig(**vars(args))
    configure_gpu(config.gpu)
    train(config)

if __name__ == '__main__':
    main()

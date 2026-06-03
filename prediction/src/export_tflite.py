"""Export the trained Keras model to TFLite for edge deployment.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import tensorflow as tf
from pydantic import BaseModel

from train import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Validated config for TFLite export parsed from CLI arguments.
class ExportConfig(BaseModel):

    model_path: Path = PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.keras'
    output_path: Path = PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.tflite'
    train_csv: Path = PROJECT_ROOT / 'data' / 'manifests' / 'PVAMM' / 'train.csv'
    no_optimize: bool = False

# Loads model weights onto the architecture, optionally quantizes, and writes a .tflite file.
# Also fits and saves the meteo scaler pickle if train_csv is provided.
def convert_to_tflite(
    model_path: Path,
    output_path: Path,
    train_csv: Path | None = None,
    optimize: bool = True,
) -> None:
    print(f'Loading Keras architecture and adding weights from {model_path}.')

    model = build_model()
    model.load_weights(model_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if optimize:
        print('Enabling optimizations')
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    print('Configuring supported ops to include Select TF Ops.')
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]

    print('Converting model to TFLite format')
    tflite_model = converter.convert()

    print(f'Saving TFLite model to {output_path}')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as file_handle:
        file_handle.write(tflite_model)

    if train_csv is not None and train_csv.exists():
        from create_sequence import fit_meteo_scaler, load_manifest

        print(f'Fitting meteo scaler on {train_csv} ...')
        scaler = fit_meteo_scaler(load_manifest(train_csv))
        scaler_path = output_path.parent / 'meteo_scaler.pkl'
        with scaler_path.open('wb') as file_handle:
            pickle.dump(scaler, file_handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f'Saved meteo scaler to {scaler_path}')
    elif train_csv is not None:
        print(f'warning: --train-csv {train_csv} not found, skipping scaler export')

    print('Successfully exported')

# Parses the TFLite export command line arguments.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Convert trained Keras model to TFLite format')
    parser.add_argument(
        '--model-path',
        type=Path,
        required=True,
        help='Path to the trained .keras model',
    )
    parser.add_argument(
        '--output-path',
        type=Path,
        required=True,
        help='Path to save the resulting .tflite model',
    )
    parser.add_argument(
        '--train-csv',
        type=Path,
        required=False,
        help='Training manifest CSV used to fit and export the meteo scaler',
    )
    parser.add_argument('--no-optimize', action='store_true', help='Disable default TFLite optimizations')
    return parser.parse_args()

def main() -> None:
    config = ExportConfig(**vars(parse_args()))
    convert_to_tflite(
        config.model_path,
        config.output_path,
        train_csv=config.train_csv,
        optimize=not config.no_optimize,
    )

if __name__ == '__main__':
    main()

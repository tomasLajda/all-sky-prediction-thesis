"""Run a single TFLite inference pass.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from tflite_loader import Interpreter

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# TFLite run config.
class RunConfig(BaseModel):
    model_path: Path = PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.tflite'


# Loads scaler from pkl, fits from train_csv if missing, or returns None.
def load_scaler(scaler_path: Path, train_csv: Path | None = None):
    if scaler_path.exists():
        with scaler_path.open('rb') as fh:
            scaler = pickle.load(fh)
        print(f'Loaded scaler from {scaler_path}')
        return scaler
    if train_csv is not None:
        print(f'No scaler at {scaler_path}, fitting from {train_csv}...')
        from create_sequence import fit_meteo_scaler, load_manifest
        return fit_meteo_scaler(load_manifest(train_csv))
    print(f'warning: no scaler at {scaler_path}, raw values will be used')
    return None


# Runs one interpreter invoke. Returns (img_output, meteo_output), either may be None.
def invoke_interpreter(
    interpreter: Interpreter,
    img_seq: np.ndarray,
    meteo_seq: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    for detail in interpreter.get_input_details():
        if len(detail['shape']) == 5:
            interpreter.set_tensor(detail['index'], img_seq.astype(detail['dtype']))
        elif len(detail['shape']) == 3:
            interpreter.set_tensor(detail['index'], meteo_seq.astype(detail['dtype']))
    interpreter.invoke()
    img_output = meteo_output = None
    for detail in interpreter.get_output_details():
        tensor = interpreter.get_tensor(detail['index'])
        if tensor.ndim == 5:
            img_output = tensor
        elif tensor.ndim == 3:
            meteo_output = tensor
    return img_output, meteo_output


# Runs a dummy inference pass and prints tensor info and timing.
def run_tflite_inference(model_path: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    print(f'Loading TFLite model from {model_path}...')
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print('Input tensors:')
    for detail in input_details:
        print(f'  {detail["name"]}  shape={detail["shape"]}  dtype={detail["dtype"]}')
        dummy = np.zeros(detail['shape'], dtype=detail['dtype'])
        interpreter.set_tensor(detail['index'], dummy)

    print('Running TFLite invoke...')
    start_time = time.perf_counter()
    interpreter.invoke()
    inference_ms = (time.perf_counter() - start_time) * 1000
    print(f'Inference complete in {inference_ms:.1f} ms\n')

    img_output = meteo_output = None
    print('Output tensors:')
    for detail in output_details:
        tensor = interpreter.get_tensor(detail['index'])
        print(f'  {detail["name"]}  shape={tensor.shape}  dtype={tensor.dtype}')
        if tensor.ndim == 5:
            img_output = tensor
        elif tensor.ndim == 3:
            meteo_output = tensor

    return img_output, meteo_output


# Parses the model path from CLI arguments.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=Path, default=PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.tflite')
    return parser.parse_args()


def main() -> None:
    config = RunConfig(**vars(parse_args()))
    run_tflite_inference(config.model_path)


if __name__ == '__main__':
    main()

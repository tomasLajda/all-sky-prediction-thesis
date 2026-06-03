"""Standalone inference benchmark - measures per-device latency for TFLite and Keras models.

Runs N timed inference passes with synthetic inputs and writes a structured JSON report.
Run this script on each target device then analyse the collected JSONs with analysis/inference_benchmark.ipynb.

Author: Tomas Lajda - xlajdat00.
"""
from __future__ import annotations

import argparse
import functools
import os
import platform
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pydantic import BaseModel


# Hardware and software details for the device running the benchmark.
class DeviceInfo(BaseModel):
    label: str
    hostname: str
    platform: str
    python: str
    cpu_count: int | None
    ram_gb: float | None
    gpu_name: str | None
    tf_devices: list[str]


# Shape metadata for a single model input tensor.
class InputShape(BaseModel):
    name: str
    shape: list[int | None]
    dtype: str


# Identifies the benchmarked model.
class ModelInfo(BaseModel):
    type: str
    path: str
    size_mb: float
    input_shapes: list[InputShape]
    gpu: int | None


# Run configuration used for this benchmark.
class BenchmarkConfig(BaseModel):
    runs: int
    warmup: int

# Latency statistics from the timed passes.
class BenchmarkResults(BaseModel):
    latencies_ms: list[float]
    mean_ms: float
    median_ms: float
    std_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    throughput_fps: float

# Top-level benchmark report written to JSON.
class BenchmarkReport(BaseModel):
    device: DeviceInfo
    model: ModelInfo
    config: BenchmarkConfig
    results: BenchmarkResults
    timestamp: str

# Restricts TensorFlow to a single GPU.
def configure_gpu(gpu_id: int | None) -> None:
    if gpu_id is None:
        return
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus or gpu_id >= len(gpus):
        print(f'Warning: GPU {gpu_id} not found (available: {len(gpus)})')
        return
    try:
        tf.config.set_visible_devices(gpus[gpu_id], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[gpu_id], True)
    except RuntimeError as exc:
        print(exc)

def collect_device_info(label: str, gpu_id: int | None = None) -> DeviceInfo:
    ram_gb = None
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except ImportError:
        pass

    tf_devices: list[str] = []
    gpu_name: str | None = None
    try:
        import tensorflow as tf
        physical = tf.config.list_physical_devices()
        tf_devices = [d.name for d in physical]
        gpus = [d for d in physical if d.device_type == 'GPU']
        if gpus:
            gpu_name = gpus[gpu_id].name if gpu_id is not None and gpu_id < len(gpus) else gpus[0].name
    except Exception:
        pass

    return DeviceInfo(
        label=label,
        hostname=socket.gethostname(),
        platform=platform.platform(),
        python=platform.python_version(),
        cpu_count=os.cpu_count(),
        ram_gb=ram_gb,
        gpu_name=gpu_name,
        tf_devices=tf_devices,
    )

# Model loading
def load_tflite(model_path: Path):
    from tflite_loader import Interpreter

    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter

def tflite_input_shapes(interpreter) -> list[InputShape]:
    details = interpreter.get_input_details()
    return [InputShape(name=d['name'], shape=d['shape'].tolist(), dtype=str(d['dtype'])) for d in details]

def make_tflite_inputs(interpreter) -> list[np.ndarray]:
    inputs = []
    for d in interpreter.get_input_details():
        arr = np.random.rand(*d['shape']).astype(d['dtype'])
        if arr.ndim >= 4:
            arr = np.clip(arr, 0.0, 1.0)
        inputs.append(arr)
    return inputs

def run_tflite_pass(interpreter, inputs: list[np.ndarray]) -> None:
    for detail, arr in zip(interpreter.get_input_details(), inputs):
        interpreter.set_tensor(detail['index'], arr)
    interpreter.invoke()

def load_keras(model_path: Path):
    import tensorflow as tf
    # safe_mode=False needed for Lambda layers used in skip connections.
    return tf.keras.models.load_model(str(model_path), compile=False, safe_mode=False)

# Thin wrapper around a TF SavedModel for use in the benchmark.
class _SavedModelWrapper:

    def __init__(self, path: str):
        import tensorflow as tf
        loaded = tf.saved_model.load(path)
        self._infer = loaded.signatures['serving_default']
        self._input_specs = dict(self._infer.structured_input_signature[1])
        self._input_names = list(self._input_specs.keys())
        self.input_shape = [tuple(spec.shape.as_list()) for spec in self._input_specs.values()]
        self.inputs = [type('_Inp', (), {'name': n})() for n in self._input_names]

    def __call__(self, inputs, training=False):
        result = self._infer(**dict(zip(self._input_names, inputs)))
        return list(result.values())

def keras_input_shapes(model) -> list[InputShape]:
    raw = model.input_shape
    if isinstance(raw, tuple):
        raw = [raw]
    shapes = []
    for i, shape_tuple in enumerate(raw):
        name = model.inputs[i].name if hasattr(model, 'inputs') else f'input_{i}'
        shapes.append(InputShape(name=name, shape=list(shape_tuple), dtype='float32'))
    return shapes

def make_keras_inputs(model) -> list:
    import tensorflow as tf
    raw = model.input_shape
    if isinstance(raw, tuple):
        raw = [raw]
    inputs = []
    for shape_tuple in raw:
        shape = [d if d is not None else 1 for d in shape_tuple]
        arr = np.random.rand(*shape).astype(np.float32)
        if arr.ndim >= 4:
            arr = np.clip(arr, 0.0, 1.0)
        inputs.append(tf.constant(arr))
    return inputs

def run_keras_pass(model, inputs) -> None:
    outputs = model(inputs, training=False)
    # .numpy() blocks until the GPU kernel finishes, ensuring accurate timing.
    out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    out.numpy()

def compute_stats(latencies_ms: list[float]) -> BenchmarkResults:
    arr = np.array(latencies_ms, dtype=np.float64)
    return BenchmarkResults(
        latencies_ms=latencies_ms,
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.median(arr)),
        std_ms=float(np.std(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        throughput_fps=float(1000.0 / np.mean(arr)),
    )

def model_size_mb(model_path: Path) -> float:
    if model_path.is_dir():
        total = sum(f.stat().st_size for f in model_path.rglob('*') if f.is_file())
    else:
        total = model_path.stat().st_size
    return round(total / (1024 ** 2), 3)

# Runs N timed inference passes, collects latency stats, and writes a JSON report.
# Takes model_path, model_type ('tflite'|'keras'), runs, warmup, device_label, output_dir.
# Returns the path to the written JSON report file.
def run_benchmark(
    model_path: Path,
    model_type: str,
    runs: int,
    warmup: int,
    device_label: str,
    output_dir: Path,
    gpu_id: int | None = None,
) -> Path:
    print(f'loading {model_type} model from {model_path} ...')

    if model_type == 'tflite':
        model = load_tflite(model_path)
        input_shapes = tflite_input_shapes(model)
        make_inputs = functools.partial(make_tflite_inputs, model)
        run_pass = functools.partial(run_tflite_pass, model)
    else:
        model = _SavedModelWrapper(str(model_path)) if model_path.is_dir() else load_keras(model_path)
        input_shapes = keras_input_shapes(model)
        make_inputs = functools.partial(make_keras_inputs, model)
        run_pass = functools.partial(run_keras_pass, model)
        if gpu_id is not None:
            print(f'  GPU        : {gpu_id}')

    size_mb = model_size_mb(model_path)

    print(f'warmup ({warmup} passes) ...')
    for _ in range(warmup):
        run_pass(make_inputs())

    print(f'benchmark ({runs} passes) ...')
    latencies_ms: list[float] = []
    for i in range(runs):
        inputs = make_inputs()
        t0 = time.perf_counter()
        run_pass(inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if (i + 1) % 10 == 0 or (i + 1) == runs:
            print(f'  run {i + 1}/{runs}: {latencies_ms[-1]:.1f} ms')

    stats = compute_stats(latencies_ms)
    device_info = collect_device_info(device_label, gpu_id)

    report = BenchmarkReport(
        device=device_info,
        model=ModelInfo(
            type=model_type,
            path=str(model_path),
            size_mb=size_mb,
            input_shapes=input_shapes,
            gpu=gpu_id,
        ),
        config=BenchmarkConfig(runs=runs, warmup=warmup),
        results=stats,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    out_path = output_dir / f'{device_label}_{model_type}_{ts_slug}.json'
    out_path.write_text(report.model_dump_json(indent=2))

    print()
    print('Benchmark Summary')
    print(f'  device     : {device_label} ({device_info.hostname})')
    print(f'  model      : {model_type}  ({size_mb} MB)')
    print(f'  runs       : {runs} (warmup {warmup})')
    print(f'  mean       : {stats.mean_ms:.2f} ms')
    print(f'  median     : {stats.median_ms:.2f} ms')
    print(f'  std        : {stats.std_ms:.2f} ms')
    print(f'  p95        : {stats.p95_ms:.2f} ms')
    print(f'  p99        : {stats.p99_ms:.2f} ms')
    print(f'  throughput : {stats.throughput_fps:.3f} fps')
    print(f'  report     : {out_path}')

    return out_path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark TFLite or Keras model inference latency on this device.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--model-path', type=Path, required=True, help='Path to .tflite or .keras model file, or SavedModel directory.')
    parser.add_argument('--model-type', choices=['tflite', 'keras'], default='tflite', help='Model format to load.')
    parser.add_argument('--runs', type=int, default=100, help='Number of timed inference passes.')
    parser.add_argument('--warmup', type=int, default=5, help='Warmup passes before timing starts.')
    parser.add_argument('--device-label', type=str, default='unknown', help='Short label for this device.')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(__file__).resolve() / 'benchmark_results',
        help='Directory where the JSON report is written.',
    )
    parser.add_argument('--gpu', type=int, default=None, help='GPU index (0-based).')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f'model not found: {args.model_path}')
    
    configure_gpu(args.gpu)
    run_benchmark(
        model_path=args.model_path,
        model_type=args.model_type,
        runs=args.runs,
        warmup=args.warmup,
        device_label=args.device_label,
        output_dir=args.output_dir,
        gpu_id=args.gpu,
    )

if __name__ == '__main__':
    main()

# Analysis Workspace

Author: Tomáš Lajda - xlajdat00.

This folder contains the evaluation and comparison tooling used for the thesis evaluation. It is organized around shared helpers, runnable analysis scripts, and Jupytext notebooks for producing figures, tables, and benchmark summaries.

## What is here

| File or folder | Purpose |
| --- | --- |
| `config.py` | Central matplotlib style settings and thesis color palette. |
| `paths.py` | Resolves `analysis/`, the repository root, and the shared `figures/` output directory. |
| `models_registry.py` | Single source of truth for model names, checkpoint roots, forecast horizons, feature sets, and CSV paths. |
| `loaders.py` | CSV and metadata loaders for meteo predictions, image metrics, sequence metadata, and persistence inputs. |
| `metrics.py` | Horizon-aware metrics such as SSIM, MAE, RMSE, NRMSE, persistence baselines, and sky-condition stratification. |
| `table_utils.py` | Helpers for building styled horizon tables and ranking summaries. |
| `optical_flow_baseline.py` | SEA-RAFT optical-flow baseline for image forecasting comparison. |
| `meteo_evaluation.py` | Meteo-only evaluation notebook/script for MAE, RMSE, NRMSE, scatter plots, and model comparison. |
| `image_evaluation.py` | Image-quality evaluation notebook/script for SSIM, MAE, RMSE, heatmaps, and baseline comparison. |
| `comparison.py` | Cross-model comparison notebook covering degradation curves and training history. |
| `dataset_analysis.py` | Dataset split analysis, feature distributions, CSI coverage, and raw meteo EDA. |
| `inference_benchmark.py` | Inference latency and throughput benchmarking across devices and model runtimes. |
| `plots/` | Plotting helpers used by the notebooks and scripts. |
| `predictions-results/` | Centralised store of all model prediction CSVs (`predictions_meteo.csv`, `predictions_image_metrics.csv`, `predictions_sequence_meta.csv`) renamed with a model prefix (`seq2seq_p6_v2_meteo.csv`). Also holds the optical-flow baseline output and FIT dataset results. All notebooks load from here via `models_registry.py`. |
| `benchmark_results/` | JSON benchmark reports consumed by `inference_benchmark.py`. |
| `figures/` | Generated plots exported by the analysis scripts. |

## Main workflow

1. Load model metadata from `models_registry.py`.
2. Read prediction CSVs and sequence metadata with `loaders.py`.
3. Compute horizon-aware metrics from `metrics.py`.
4. Format tables with `table_utils.py` and render plots through `plots/`.
5. Save figures into `analysis/figures/` and summary CSVs into `analysis/predictions-results/`.

## Typical entry points

Run the Jupytext notebooks as Python scripts or open the matching `.ipynb` files in Jupyter.
They are connected by Jupytext Sync.

```bash
python analysis/meteo_evaluation.py
python analysis/image_evaluation.py
python analysis/comparison.py
python analysis/dataset_analysis.py
python analysis/inference_benchmark.py
python analysis/optical_flow_baseline.py --test-csv <path/to/test.csv>
```

### Inference benchmark

Measures per-device latency and writes a JSON report for comparison across devices.

#### Environment setup

```bash
conda env create -f prediction/environment.yml
conda activate allsky
```

#### Benchmark script

```bash
python benchmark_inference.py --model ../checkpoints/best.tflite --runs 50
```

## Notes

- `analysis/paths.py` adds the folder to `sys.path`, so these modules are intended to be imported from inside `analysis/`.
- All prediction CSVs are stored in `analysis/predictions-results/` with descriptive names. The registry in `models_registry.py` maps each model to its CSV paths - do not reference individual model folders directly.
- `optical_flow_baseline.py` requires a local SEA-RAFT checkout in `analysis/sea-raft/`.
- `inference_benchmark.py` expects JSON benchmark reports in `analysis/benchmark_results/`.

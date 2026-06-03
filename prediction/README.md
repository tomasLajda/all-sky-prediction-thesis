# prediction/

Production inference service and training pipeline for the all-sky ConvLSTM model.
The pipeline runs from raw fisheye images and weather data through preprocessing,
manifest building, training, evaluation, TFLite export, and live edge inference.

Author: Tomas Lajda - xlajdat00

## Directory layout

```text
prediction/
  src/                  Python source files
  data/
    dataset/            Raw fisheye image archives (per station)
    processed_dataset/  Preprocessed equirectangular images (output of process_dataset.py)
    manifests/          Manifest CSVs linking image sequences to meteo rows
      PVAMM/            train.csv, val.csv, test.csv
      FIT/              all.csv
    datasets/           Dataset YAML profiles (PVAMM.yaml, FIT.yaml)
    meteo_data/         Meteorological CSVs (one per station)
    metadata/           Camera YAML files, color stats, train/val/test split definitions
    masks/              Circular fisheye masks (one per station)
  checkpoints/          Saved Keras and TFLite models
  logs/                 TensorBoard training logs
  test_visualizations/  Evaluation output plots
  environment.yml       Conda environment definition
  pyproject.toml        Ruff linter configuration
```

## Environment setup

```bash
conda env create -f prediction/environment.yml
conda activate allsky
```

All commands below assume the working directory is `prediction/src/` unless noted.


## Data pipeline

The pipeline has seven sequential steps. Steps 1-3 are needed only once per dataset.

### Step 1 - Download raw archives (PVAMM only)

```bash
python download_dataset.py
```

Downloads day-by-day zip archives from eye2sky.de for the date range defined at
the top of the script. Edit `START_DATE`, `END_DATE`, and `SELECTED_SITES` before running.

### Step 2 - Extract archives (PVAMM only)

```bash
python prepare_dataset.py
```

Extracts the downloaded zip files and flattens the PVAMM station subdirectory
into a consistent `{year}/{MM}/{DD}/{HH}/` layout required by process_dataset.py.

### Step 3 - Preprocess images

Applies the fisheye-to-equirectangular projection, applies the circular mask,
rotates for north alignment, and optionally filters clear-sky frames.
Output images are 256x64 px JPEG saved to `data/processed_dataset/{DATASET}/`.

```bash
python process_dataset.py --dataset PVAMM
python process_dataset.py --dataset FIT
python process_dataset.py --dataset FIT --year 2026   # limit to one year
```

### Step 4 - Compute color statistics (PVAMM only, run once)

Samples processed images and writes per-channel mean/std to `data/metadata/PVAMM_colors.yaml`.
Used by the training pipeline for Z-score image normalization.

```bash
python average_dataset_colors.py
```

### Step 5 - Convert meteo data (PVAMM only, run once)

Converts the PVAMM NetCDF meteo file to a flat CSV expected by create_manifest.py.

```bash
python convert_meteo.py
```

For FIT, the meteo CSV is produced by `analysis/dataset_fit_analysis.py`
and must be placed at `data/meteo_data/FIT.csv`.

### Step 6 - Build manifests

Scans the processed dataset, aligns each image sequence to meteo rows (floored
to the nearest minute), and writes one CSV row per valid 10+6-frame window.

```bash
# Split mode (train/val/test) - uses split_yaml from the dataset profile
python create_manifest.py --dataset PVAMM

# Single-file mode (no split) - FIT has no split_yaml so all.csv is written
python create_manifest.py --dataset FIT
```

Each manifest row contains paths to 10 input frames and 6 target frames plus
the corresponding meteo values (GHI, RH, T, SZA, CSI) for every frame.
Image paths are relative to `prediction/` so they are portable across machines.

### Step 7 - Train

```bash
python train.py --dataset PVAMM --epochs 60 --batch-size 4
python train.py --dataset PVAMM --epochs 60 --batch-size 4 --gpu 0
```

Saves `checkpoints/best.keras` (lowest val loss) and `checkpoints/final.keras`.
TensorBoard logs go to `logs/{timestamp}/`.

```bash
tensorboard --logdir ../logs/
```

## Evaluation

Runs the full test set through the trained model and writes three output files to
`--output-dir` (defaults to `prediction/`):

- `predictions_meteo.csv` - true vs predicted meteo values per sample
- `predictions_image_metrics.csv` - per-sample SSIM, MAE, RMSE for each horizon
- `predictions_sequence_meta.csv` - datetime, sky condition, CSI metadata per sample

```bash
# From prediction/src/ - output lands in prediction/test_visualizations/
python evaluate.py --dataset PVAMM --checkpoint ../checkpoints/best.keras

# Limit plot count
python evaluate.py --dataset PVAMM --no-plots
python evaluate.py --dataset PVAMM --num-plots 100

# Evaluate on a single custom manifest (no train/val split needed)
python evaluate.py --dataset FIT --all-csv ../data/manifests/FIT/all.csv
```

## Dataset config system

Each station is described by a YAML profile in `data/datasets/`.
All path fields are relative to `prediction/` and are resolved automatically.

```yaml
# data/datasets/PVAMM.yaml (example)
name: PVAMM
raw_dataset_dir: data/dataset/PVAMM
processed_dataset_dir: data/processed_dataset/PVAMM
manifests_dir: data/manifests/PVAMM
meteo_csv: data/meteo_data/PVAMM_processed.csv
colors_yaml: data/metadata/PVAMM_colors.yaml
station_yaml: data/metadata/PVAMM_station.yaml
mask: data/masks/PVAMM_mask.png
split_yaml: data/metadata/PVAMM_test_val_days.yaml
north_offset: 180
mirror: true
flip: false
crop_bottom_part: true
skip_clear_sky: true
```

To add a new station, create `data/datasets/{NAME}.yaml` and pass `--dataset NAME`
to any script. The `split_yaml` field is optional: if absent, a single `all.csv`
is written instead of train/val/test splits.

## TFLite export and edge inference

### Export

Converts the trained Keras model to a quantized TFLite file for Raspberry Pi deployment.
Also fits and saves `meteo_scaler.pkl` alongside the model.

```bash
python export_tflite.py \
  --model-path  ../checkpoints/seq2seq_p6_v2.keras \
  --output-path ../checkpoints/seq2seq_p6_v2.tflite \
  --train-csv   ../data/manifests/PVAMM/train.csv
```

### Quick inference test

Runs one inference pass with synthetic inputs to verify the model loads correctly.

```bash
python run_tflite.py
python run_tflite.py --model-path ../checkpoints/seq2seq_p6_v2.tflite
```

## Live inference daemon and dashboard

The daemon runs continuously on the Raspberry Pi, reading new photos from
`allsky-capture-service` and weather data from its SQLite database, running
TFLite inference every poll interval, and storing results in `predictions.db`.

Camera parameters, color statistics, station YAML, and mask are loaded from the
dataset config selected with `--dataset`.

```bash
python inference_daemon.py --dataset FIT

python inference_daemon.py \
  --dataset       FIT \
  --photo-dir     /home/pi/allsky-photos \
  --weather-db    /home/pi/allsky-capture-service/weather_data.db \
  --model         ../checkpoints/seq2seq_p6_v2.tflite \
  --scaler        ../checkpoints/meteo_scaler.pkl \
  --pred-db       ../predictions.db \
  --poll-interval 10
```

| Argument | Default | Description |
| ---------- | --------- | ------------- |
| `--dataset` | `FIT` | Dataset profile - controls preprocessor, colors, station yaml |
| `--photo-dir` | `/home/pi/allsky-photos` | Directory tree of captured `.webp` files |
| `--weather-db` | `/home/pi/allsky-capture-service/weather_data.db` | SQLite DB written by allsky-capture-service |
| `--model` | `checkpoints/seq2seq_p6_v2.tflite` | TFLite model file |
| `--scaler` | `checkpoints/meteo_scaler.pkl` | Fitted meteo scaler from export step |
| `--pred-db` | `predictions.db` | Output SQLite database read by the dashboard |
| `--poll-interval` | `10` | Seconds between inference cycles |

The Streamlit dashboard reads `predictions.db` and auto-refreshes every 30 seconds.

```bash
streamlit run app.py -- --pred-db ../predictions.db --window 120
```

To populate the database from the test CSV for local testing without a Pi:

```bash
python seed_db.py --samples 200
```

## Model architecture summary

Seq2Seq multi-modal ConvLSTM with a U-Net-style skip-connected decoder.

| Component | Details |
| ----------- | --------- |
| Input frames | 10 images at t-270s, t-240s, ..., t (30s spacing) |
| Input meteo | 10 x [GHI, RH, T, SZA, CSI] aligned to input frames |
| Image encoder | 2-stage ConvLSTM2D + MaxPooling, 32 and 64 filters |
| Bottleneck | ConvLSTM2D, 128 filters, return_sequences=False |
| Meteo branch | LSTM(32) + Dense(128), fused into bottleneck spatially |
| Decoder | 2-stage ConvLSTM2D + UpSampling with skip connections from encoder |
| Output images | 6 frames at t+30s, t+60s, ..., t+180s (64x256x3) |
| Output meteo | 6 x [GHI, RH, T, SZA, CSI] |
| Image loss | Smooth L1 (weight 0.8) |
| Meteo loss | MSE (weight 0.2) |

## Source file reference

| File | Purpose |
| ------ | --------- |
| `dataset_config.py` | DatasetConfig Pydantic model and YAML loader |
| `preprocessing.py` | AllSkyPreprocessor: fisheye to equirectangular projection |
| `process_dataset.py` | Batch preprocessing of the raw image tree |
| `average_dataset_colors.py` | Compute per-channel mean/std for Z-score normalization |
| `convert_meteo.py` | Convert PVAMM NetCDF to CSV |
| `create_manifest.py` | Build sequence manifests from processed images and meteo |
| `create_sequence.py` | TensorFlow data pipeline (AllSkySequence, build_sequences) |
| `train.py` | Model definition and training loop |
| `evaluate.py` | Full test set evaluation with SSIM, MAE, RMSE, plots |
| `export_tflite.py` | Export Keras model to quantized TFLite |
| `run_tflite.py` | Single-sample TFLite inference demo |
| `inference_daemon.py` | Continuous on-device inference loop (Pi) |
| `app.py` | Streamlit live prediction dashboard |
| `db_schema.py` | Shared SQLite schema and forecast horizon constants |
| `seed_db.py` | Populate predictions.db from test CSV for local testing |
| `tflite_loader.py` | TFLite interpreter import with tflite_runtime fallback |
| `download_dataset.py` | Download PVAMM archives from eye2sky.de |
| `prepare_dataset.py` | Extract and flatten downloaded zip archives |

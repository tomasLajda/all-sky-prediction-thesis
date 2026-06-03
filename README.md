# All-Sky Sun Disk and Cloud Forecasting Forecasting

Author: Tomas Lajda - xlajdat00

This repository contains the full implementation of a bachelor thesis system for short-term sun disk and cloud forecasting from all-sky camera station. A Raspberry Pi captures fisheye photos and weather observations every 30 seconds. Those recordings feed a model that predicts the next six frames of sky images and the corresponding meteorological values simultaneously. The trained model is exported to TFLite and deployed back on the Pi for live inference.

## Repository Overview

| Component | Directory | Key files | Purpose |
| ----------- | ----------- | ----------- | --------- |
| Pi data collection | `allsky-capture-service/` | `index.ts`, `.env` | Captures photos and weather, backs up to Google Drive |
| Pi system monitor | `allsky-log-service/` | `monitor.py`, `monitor-receiver.py` | Sends CPU / memory / temperature stats over HTTP |
| ML pipeline | `prediction/` | `src/`, `data/`, `environment.yml` | Preprocessing, training, evaluation, TFLite export, live inference |
| Evaluation and analysis | `analysis/` | `*.py`, `*.ipynb` | Cross-model comparison, metrics, benchmarks, thesis figures |

Active training and evaluation use the scripts in `prediction/`.

---

## Prerequisites

### Development machine

| Requirement | Notes |
| ------------- | ------- |
| conda or miniforge | Environment manager for the Python stack |
| CUDA-capable GPU | Optional. CPU training works but is slow. |
| Python 3.10 | Specified in `prediction/environment.yml` |
| Git | For cloning the SEA-RAFT baseline (analysis only) |

### Raspberry Pi

| Requirement | Notes |
| ------------- | ------- |
| Raspberry Pi OS 64-bit | Server edition is sufficient |
| Bun runtime | [Bun installation](https://bun.sh/install) |
| rpicam-jpeg | Ships with Raspberry Pi OS |
| ffmpeg | `sudo apt-get install -y ffmpeg` |
| rclone | `sudo apt-get install -y rclone` |
| Python 3.10 + conda | For inference daemon and dashboard |

## A. allsky-capture-service - Pi Data Collection

The service runs three concurrent loops inside a single Bun process.

| Loop | Interval | What it does |
| ------ | ---------- | -------------- |
| Weather | 50 s | Fetches current observation from Weather Underground, writes to `weather_data.db` |
| Photo | 30 s | Captures a fisheye frame with `rpicam-jpeg`, square-crops and converts to WebP, saves under `/home/pi/allsky-photos/YYYY/MM/DD/HH/` |
| Daily backup | Midnight | `rclone move` photos to Google Drive, `rclone copy` database backup to Google Drive |

Photos are only captured when the sun elevation is above 0 degrees. Meteorological features (GHI, RH, T, SZA, CSI) are computed inline from each Weather Underground observation using the same formula as `pysolar`, so the resulting columns match the training data exactly.

### A.1 Prerequisites

```bash
# On the Pi
sudo apt-get update
sudo apt-get install -y ffmpeg rclone

curl -fsSL https://bun.sh/install | bash
source ~/.bashrc
```

### A.2 Install dependencies

```bash
cd allsky-capture-service
bun install
```

### A.3 Configure credentials

Create a `.env` file in `allsky-capture-service/`:

```dotenv
WUNDERGROUND_STATION_ID=your_station_id
WUNDERGROUND_API_KEY=your_api_key

# Optional - override default FIT BUT coordinates
LATITUDE=49.2266
LONGITUDE=16.5968
```

### A.4 Configure Google Drive backup

See [allsky-capture-service/SETUP_BACKUP.md](allsky-capture-service/SETUP_BACKUP.md) for the full rclone walkthrough. The short version:

```bash
rclone config
# Name: allsky
# Storage: Google Drive
# Scope: Full access
# Auto config: n (headless Pi)

# Create remote folders
rclone mkdir allsky:allsky-photos
rclone mkdir allsky:allsky-db
```

### A.5 Run in development

```bash
cd allsky-capture-service
bun run index.ts
```

### A.6 Deploy as a systemd service

See [allsky-capture-service/SETUP_SERVICE.md](allsky-capture-service/SETUP_SERVICE.md) for the full walkthrough.

```bash
sudo cp allsky-capture-service/weather-receiver.service /etc/systemd/system/allsky.service
sudo systemctl daemon-reload
sudo systemctl enable --now allsky.service

# Verify
sudo systemctl status allsky.service
sudo journalctl -u allsky.service -f
```

### A.7 Calibration mode

To capture frames on press and upload directly to `allsky:calibration/` (used when physically aligning the camera):

```bash
cd allsky-capture-service
bun run calibration.ts
# Press Enter to trigger a manual capture, Esc to exit
```

### A.8 Database schema

```sql
CREATE TABLE weather_data (
  id               INTEGER PRIMARY KEY AUTOINCREMENT,
  observation_time TEXT NOT NULL UNIQUE,
  ghi              REAL,
  rh               REAL,
  t                REAL,
  sza              REAL,
  csi              REAL,
  wind_speed       REAL,
  wind_gust        REAL,
  wind_dir         INTEGER,
  pressure         REAL,
  dew_pt           REAL,
  heat_index       REAL,
  precip_rate      REAL,
  precip_total     REAL,
  uv               REAL,
  created_at       DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

Example query:

```bash
sqlite3 weather_data.db \
  "SELECT observation_time, ghi, t, rh FROM weather_data ORDER BY created_at DESC LIMIT 5"
```

### A.9 Google Drive folder layout

```text
allsky:/
  allsky-photos/
    YYYY/MM/DD/HH/
      YYYYMMDDHHMMSS.webp
  allsky-db/
    weather_data_YYYY-MM-DD.db
```

---

## B. allsky-log-service - Pi System Monitor

`monitor.py` runs on the Pi and sends a JSON payload every 30 seconds to a network receiver via HTTP POST. `monitor-receiver.py` runs on any machine that can be reached from the Pi and prints incoming stats to stdout, optionally appending them to a JSONL file.

### B.1 Prerequisites

```bash
# On the Pi
pip install psutil vcgencmd
```

### B.2 Run the monitor on the Pi

```bash
python allsky-log-service/monitor.py \
  --host <receiver-ip> \
  --port 6767 \
  --interval 30
```

| Argument | Default | Description |
| ---------- | --------- | ------------- |
| `--host` | required | IP or hostname of the receiver |
| `--port` | `5050` | Receiver port |
| `--interval` | `30` | Seconds between sends |

### B.3 Run the receiver on the development machine

```bash
python allsky-log-service/monitor-receiver.py \
  --port 6767 \
  --log allsky-log-service/stats.jsonl
```

### B.4 Deploy the monitor as a systemd service

```bash
# Edit ExecStart paths in allsky-log-service/allsky-monitor.service first
sudo cp allsky-log-service/allsky-monitor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now allsky-monitor.service
sudo journalctl -u allsky-monitor.service -f
```

### B.5 JSON fields

| Field | Unit | Description |
| ------- | ------ | ------------- |
| `timestamp` | ISO 8601 | Time of collection |
| `hostname` | - | Pi hostname |
| `cpu_percent` | % | CPU utilisation |
| `cpu_temp_c` | °C | SoC temperature from `vcgencmd` |
| `arm_clock_mhz` | MHz | ARM core clock from `vcgencmd` |
| `throttled` | bool | Whether the Pi is currently throttled |
| `memory_used_mb` / `memory_total_mb` / `memory_percent` | MB / % | RAM usage |
| `disk_used_gb` / `disk_total_gb` / `disk_percent` | GB / % | Root partition usage |
| `uptime_hours` | h | Hours since last boot |

## C. prediction - Machine Learning Pipeline

All commands below assume the working directory is `prediction/src/` unless noted otherwise.

### C.0 Set up the Python environment

```bash
conda env create -f prediction/environment.yml
conda activate allsky
```

The environment includes TensorFlow 2.16, OpenCV, Pysolar, scikit-learn, and Streamlit. For Apple Silicon, edit `environment.yml` and uncomment the `tensorflow-macos` block before creating the environment.

---

### C.1 Download the dataset

`download_dataset.py` downloads daily ZIP archives from the Eye2Sky / PVAMM portal. The date range and site are configured as constants at the top of the file - edit them before running.

```bash
# Edit SITES, START_DATE, END_DATE at the top of download_dataset.py
python prediction/src/download_dataset.py
```

Downloaded archives are written to `prediction/data/dataset/PVAMM/YYYY/MM/DD/`.

### C.2 Extract archives

`prepare_dataset.py` unpacks the daily ZIP files into a flat per-day layout. The target year is hardcoded near the top of the file.

```bash
# Edit the year constant at the top of prepare_dataset.py
python prediction/src/prepare_dataset.py
```

### C.3 Convert meteorological data

The PVAMM station ships weather data as NetCDF. Convert it to CSV before building manifests.

```bash
# Expects prediction/data/meteo_data/PVAMM.nc
# Writes  prediction/data/meteo_data/PVAMM.csv
python prediction/src/convert_meteo.py
```

For the FIT station the meteo data is already a CSV (`prediction/data/meteo_data/FIT.csv`), so this step is not required.

### C.4 Preprocess images

Converts raw fisheye images to 64 × 256 equirectangular format, applies the circular mask, filters unusable frames (night, heavy lens obstruction), and optionally skips clear-sky sequences.

```bash
cd prediction/src

# Process all years for PVAMM
python process_dataset.py --dataset PVAMM

# Process a single year for FIT
python process_dataset.py --dataset FIT --year 2026
```

Output is written to the `processed_dataset_dir` defined in the dataset YAML profile (see [C.15 Dataset configuration](#c15-dataset-configuration)).

### C.5 Compute color statistics

Samples every 25th processed image and writes per-channel mean and standard deviation to a YAML file used during training for Z-score normalisation. Only needs to run once per station.

```bash
# Paths are hardcoded to PVAMM inside the script - edit if using FIT
python prediction/src/average_dataset_colors.py
```

Output: `prediction/data/metadata/PVAMM_colors.yaml`

### C.6 Build sequence manifests

Scans the processed image directory, groups frames into overlapping 10+6 sequences, aligns each sequence to the meteorological CSV, and writes train / validation / test CSVs.

```bash
python prediction/src/create_manifest.py --dataset PVAMM
# or
python prediction/src/create_manifest.py --dataset FIT
```

Output for PVAMM: `prediction/data/manifests/PVAMM/train.csv`, `val.csv`, `test.csv`  
Output for FIT (no split defined): `prediction/data/manifests/FIT/all.csv`

### C.7 Train the model

```bash
python prediction/src/train.py \
  --dataset PVAMM \
  --epochs 50 \
  --batch-size 24 \
  --gpu 0
```

| Argument | Default | Description |
| ---------- | --------- | ------------- |
| `--dataset` | `PVAMM` | Dataset profile name |
| `--epochs` | `30` | Number of training epochs |
| `--batch-size` | `4` | Batch size |
| `--gpu` | CPU | GPU index to use |
| `--checkpoint-dir` | `checkpoints/` | Where to save `best.keras` and `final.keras` |
| `--log-dir` | auto | TensorBoard log directory |

### C.8 Monitor training

```bash
tensorboard --logdir prediction/logs/
```

Open `http://localhost:6006` in a browser.

### C.9 Evaluate on the test set

```bash
python prediction/src/evaluate.py \
  --dataset PVAMM \
  --checkpoint prediction/checkpoints/best.keras
```

| Argument | Default | Description |
| ---------- | --------- | ------------- |
| `--dataset` | `PVAMM` | Dataset profile name |
| `--checkpoint` | `checkpoints/best.keras` | Path to `.keras` checkpoint |
| `--all-csv` | - | Override: use a single manifest CSV instead of `test.csv` |
| `--no-plots` | off | Skip generating visualisation images |

Outputs are written to `prediction/test_visualizations/` (frame grids) and `prediction/predictions_meteo.csv` / `prediction/predictions_image_metrics.csv`.

### C.10 Export to TFLite

```bash
python prediction/src/export_tflite.py \
  --model-path  prediction/checkpoints/seq2seq_p6_v2.keras \
  --output-path prediction/checkpoints/seq2seq_p6_v2.tflite \
  --train-csv   prediction/data/manifests/PVAMM/train.csv
```

The `--train-csv` argument is used to fit and serialise a `meteo_scaler.pkl` alongside the TFLite model. Both files are required for inference.

### C.11 Test TFLite inference locally

```bash
python prediction/src/run_tflite.py
python prediction/src/run_tflite.py --model-path prediction/checkpoints/seq2seq_p6_v2.tflite
```

Runs one inference pass with synthetic inputs and prints output shapes and timing. No test data required.

### C.12 Deploy to Raspberry Pi

Copy the following files to the Pi:

```text
prediction/checkpoints/seq2seq_p6_v2.tflite
prediction/checkpoints/meteo_scaler.pkl
prediction/data/datasets/FIT.yaml
prediction/data/metadata/FIT_station.yaml
prediction/data/metadata/PVAMM_colors.yaml
prediction/data/masks/FIT_mask.png
prediction/environment.yml
prediction/src/
prediction/allsky-daemon.service
prediction/allsky-app.service
```

Set up the conda environment on the Pi:

```bash
sudo apt-get install -y python3 python3-pip libopencv-dev
conda env create -f prediction/environment.yml
conda activate allsky
```

Edit the service files to match your Pi's paths, then install:

```bash
sudo cp prediction/allsky-daemon.service /etc/systemd/system/
sudo cp prediction/allsky-app.service    /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now allsky-daemon.service
sudo systemctl enable --now allsky-app.service
```

Key arguments for `allsky-daemon.service`:

| Argument | Default | Change if |
| ---------- | --------- | ----------- |
| `--dataset` | `FIT` | Using a different station (e.g. `PVAMM`) |
| `--photo-dir` | `/home/pi/allsky-photos` | Capture service writes photos elsewhere |
| `--weather-db` | `/home/pi/allsky-capture-service/weather_data.db` | Database is in a different path |
| `--poll-interval` | `10` s | Need to reduce CPU load |

Camera lat/lon and all preprocessor settings (north offset, mirror, mask) are read automatically from `prediction/data/datasets/{DATASET}.yaml`. No manual lat/lon flags are required.

Verify all three services are running:

```bash
sudo systemctl status allsky.service allsky-daemon.service allsky-app.service
sudo journalctl -u allsky-daemon.service -f
```

### C.13 Live dashboard

The Streamlit dashboard reads `predictions.db` written by the inference daemon and auto-refreshes every 30 seconds.

```bash
# On the Pi or forwarded to your machine via SSH tunnel
cd prediction/src
streamlit run app.py -- --pred-db ../predictions.db
```

Open `http://localhost:8501` in a browser. The `--window` argument (default 120 minutes) controls how much history is displayed.

To populate a local database with synthetic test data without running the full Pi stack:

```bash
python prediction/src/seed_db.py
```

### C.14 Dataset configuration

Each station is described by a YAML profile in `prediction/data/datasets/`. The profile bundles all paths and camera parameters. Scripts select a profile with `--dataset PVAMM` or `--dataset FIT`.

| Field | Description |
| ------- | ------------- |
| `raw_dataset_dir` | Where raw fisheye archives are stored |
| `processed_dataset_dir` | Output directory for preprocessed images |
| `manifests_dir` | Output directory for manifest CSVs |
| `meteo_csv` | Path to the meteorological CSV |
| `colors_yaml` | Path to the per-channel colour statistics YAML |
| `station_yaml` | Path to camera position and orientation metadata |
| `mask` | Optional circular mask PNG |
| `split_yaml` | YAML defining train / val / test day splits. If `null`, a single `all.csv` is produced |
| `north_offset` | Camera rotation offset in degrees (0 = image top points north) |
| `mirror` | Horizontal flip |
| `flip` | Vertical flip |
| `crop_bottom_part` | Crop the ground-facing lower strip |
| `skip_clear_sky` | Filter clear-sky sequences during preprocessing |

To add a new station, create `prediction/data/datasets/MYSTATION.yaml` following the PVAMM or FIT template, then run the pipeline with `--dataset MYSTATION`.

## D. analysis - Evaluation and Comparison

The `analysis/` directory contains shared helpers and five Jupytext-synced notebook/script pairs. Each `.py` file has a matching `.ipynb` that can be opened in Jupyter; both are kept in sync by Jupytext.

### D.1 Environment setup

The analysis notebooks use the same `allsky` conda environment as the prediction pipeline. Activate it before running.

```bash
conda activate allsky
```

Some notebooks also require `scikit-image` and `seaborn`, which are included in `prediction/environment.yml`.

### D.2 Shared helpers

| File | Purpose |
| ------ | --------- |
| `config.py` | Matplotlib style, 300 DPI PDF output, colorblind-safe palette |
| `paths.py` | Resolves `ANALYSIS_DIR`, `REPO_ROOT`, `FIGURES_DIR` |
| `models_registry.py` | Single source of truth for model names, checkpoint paths, horizon labels |
| `loaders.py` | CSV and YAML loaders for predictions, color statistics, and sequence metadata |
| `metrics.py` | SSIM, MAE, RMSE, NRMSE, and persistence baseline implementations |
| `table_utils.py` | Builds and styles horizon tables for notebook display |

### D.3 Notebooks

Run from the repository root. All figures are saved to `analysis/figures/` as PDF files.

```bash
# Meteorological evaluation: MAE / RMSE / NRMSE per feature per horizon, scatter plots, multi-model comparison
python analysis/meteo_evaluation.py

# Image quality evaluation: SSIM / MAE / RMSE degradation curves and spatial heatmaps
python analysis/image_evaluation.py

# Cross-model comparison: RMSE degradation curves and training history
python analysis/comparison.py

# Dataset analysis: train / val / test splits, CSI coverage, GHI time series, feature distributions
python analysis/dataset_analysis.py

# Inference benchmark: latency across devices (reads JSON from analysis/benchmark_results/)
python analysis/inference_benchmark.py
```

Section 4 of `image_evaluation.py` loads the full Keras model to generate spatial error heatmaps. The other sections load only pre-computed CSV files and do not require a GPU.

### D.4 Optical flow baseline

The `optical_flow_baseline.py` script measures how well a pure optical flow warp (SEA-RAFT) predicts future sky images, providing a comparison baseline for the ConvLSTM model.

Setup:

```bash
git clone https://github.com/princeton-vl/SEA-RAFT analysis/sea-raft
pip install torch torchvision
```

The baseline was evaluated at 256 × 1024 resolution. Produce a processed dataset at that resolution by editing `process_dataset.py` to output `256 × 1024` images and pointing the script at a separate output directory.

```bash
python analysis/optical_flow_baseline.py \
  --test-csv prediction/data/manifests/PVAMM/test.csv
```

### D.5 Benchmark inference and benchmark workflow

Use inference conda on different machines:
`conda env create -f analysis/environment-benchmark.yml && conda activate allsky-benchmark`

Run on each target device to produce a JSON report.

```bash
python analysis/benchmark_inference.py \
  --model prediction/checkpoints/best.tflite \
  --runs 50
```

1. Run `prediction/src/benchmark_inference.py` on each target device (Raspberry Pi, laptop, GPU server).
2. Copy the resulting JSON report files into `analysis/benchmark_results/`.
3. Open `analysis/inference_benchmark.py` (or `inference_benchmark.ipynb`) to generate the latency comparison table and plot.

## Model Evolution

Twelve model iterations were developed over the course of the thesis. The intermediate snapshots (`all-sky-1-model/` through `all-sky-12-model/`) are not included in this repository - only the final production pipeline in `prediction/` is kept. The table below summarises the progression for reference.

| Generation | Registry name | Input | Output | Key change |
| ----------- | -------------- | ----- | ------ | ------------ |
| 1 - 5 | - | 1 frame | 1 step | Early single-step prototypes |
| 6 - 7 | Seq2Seq-P1 | 5 frames | 1 step (t+60 s) | First seq2seq architecture, 4 meteo features |
| 8 - 9 | Seq2Seq-P3 | 10 frames | 3 steps (t+60/120/180 s) | 5 meteo features, image metrics added |
| 10 | Seq2Seq-P6-v1 | 10 frames | 6 steps (t+30...t+180 s) | Extended to 6 output horizons |
| 11 | - | 10 frames | 6 steps | Experimental variant, not registered |
| 12 | **Seq2Seq-P6-v2** | 10 frames | **6 steps** | **Final thesis model** - fixed LR=2e-4, patience=5, no LR schedule |

All evaluation results reported in the thesis use the final model (Seq2Seq-P6-v2), whose checkpoint is at `prediction/checkpoints/seq2seq_p6_v2.keras` / `seq2seq_p6_v2.tflite`.

## Reference

| Stage | Command |
| ------- | --------- |
| Create environment | `conda env create -f prediction/environment.yml && conda activate allsky` |
| Download dataset | Edit constants in `download_dataset.py`, then `python prediction/src/download_dataset.py` |
| Extract archives | Edit year in `prepare_dataset.py`, then `python prediction/src/prepare_dataset.py` |
| Convert meteo (PVAMM) | `python prediction/src/convert_meteo.py` |
| Preprocess images | `python prediction/src/process_dataset.py --dataset PVAMM` |
| Compute color stats | `python prediction/src/average_dataset_colors.py` |
| Build manifests | `python prediction/src/create_manifest.py --dataset PVAMM` |
| Train | `python prediction/src/train.py --dataset PVAMM --epochs 60 --batch-size 4 --gpu 0` |
| TensorBoard | `tensorboard --logdir prediction/logs/` |
| Evaluate | `python prediction/src/evaluate.py --dataset PVAMM` |
| Export TFLite | `python prediction/src/export_tflite.py --train-csv prediction/data/manifests/PVAMM/train.csv` |
| Test TFLite | `python prediction/src/run_tflite.py` |
| Benchmark (per device) | `python prediction/src/benchmark_inference.py --model prediction/checkpoints/best.tflite --runs 50` |
| Streamlit dashboard | `cd prediction/src && streamlit run app.py -- --pred-db ../predictions.db` |
| Meteo evaluation | `python analysis/meteo_evaluation.py` |
| Image evaluation | `python analysis/image_evaluation.py` |
| Cross-model comparison | `python analysis/comparison.py` |
| Dataset analysis | `python analysis/dataset_analysis.py` |
| Inference benchmark notebook | `python analysis/inference_benchmark.py` |
| Optical flow baseline | `python analysis/optical_flow_baseline.py --test-csv prediction/data/manifests/PVAMM/test.csv` |
| Pi monitor | `python allsky-log-service/monitor.py --host <ip> --port 6767 --interval 30` |
| Pi monitor receiver | `python allsky-log-service/monitor-receiver.py --port 6767 --log stats.jsonl` |
| Capture service (dev) | `cd allsky-capture-service && bun run index.ts` |
| Calibration capture | `cd allsky-capture-service && bun run calibration.ts` |

**Last updated:** May 11 2026

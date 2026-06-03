# All-Sky Prediction Stack - Raspberry Pi Setup

Author: Tomáš Lajda - xlajdat00.

Covers the **inference daemon** and **Streamlit dashboard** that run alongside
the existing `pi-service`. After this setup three services will be active on the Pi:

| Service | File | What it does |
| --- | --- | --- |
| `allsky.service` | `pi-service/weather-receiver.service` | Captures weather + photos, writes `weather_data.db` |
| `allsky-daemon.service` | `prediction/allsky-daemon.service` | Runs TFLite inference every 10 s, writes `predictions.db` |
| `allsky-app.service` | `prediction/allsky-app.service` | Serves the Streamlit dashboard on port 8501 |

## Prerequisites

### 1. OS and Python

Tested on Raspberry Pi OS 64-bit (Raspberry Pi OS - Server version x86). Tested on Python 3.10.12.

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-pip libopencv-dev
```

### 2. Create the Python conda environment

The daemon and app use a shared conda environment so both resolve modules from
the same `prediction/src/` directory.

```bash
conda env create -f prediction/environment.yml
conda activate allsky
```

## Required model checkpoints for inference deamon

You need `<model>.tflite` and `meteo_scaler.pkl` from the training machine.

## Configure the service files

Both service files are in `prediction/`. Edit them before installing:

### allsky-daemon.service

Key fields to adjust:

| Argument | Default | Change if |
| --- | --- | --- |
| `--photo-dir` | `/home/pi/all-sky-photos` | pi-service writes photos somewhere else |
| `--weather-db` | `/home/pi/pi-service/weather_data.db` | pi-service lives in a different path |
| `--lat` / `--lon` | 49.2266 / 16.5968 (Brno) | Camera is at a different location |
| `--poll-interval` | 10 s | Increase to reduce CPU load |
| `--metadata-yaml` | (unset) | Add path if you copied metadata.yaml |
| `--mask-path` | (unset) | Add path if you copied mask.png |

### allsky-app.service

| Argument | Default | Change if |
| --- | --- | --- |
| `--server.address` | `0.0.0.0` | Restrict to LAN interface only |
| `--server.port` | `8501` | Port is already in use |
| `--window` | `120` minutes | You want a longer history window |

## Install and enable services

```bash
# Inference daemon
sudo cp /home/pi/prediction/allsky-daemon.service /etc/systemd/system/
# Dashboard
sudo cp /home/pi/prediction/allsky-app.service /etc/systemd/system/

sudo systemctl daemon-reload
sudo systemctl enable --now allsky-daemon.service
sudo systemctl enable --now allsky-app.service
```

## Verify

```bash
# Check all three services are active
sudo systemctl status allsky.service allsky-daemon.service allsky-app.service

# Follow daemon logs live
sudo journalctl -u allsky-daemon.service -f

# Follow app logs live
sudo journalctl -u allsky-app.service -f
```

## Managing the services

```bash
sudo systemctl stop    allsky-daemon.service
sudo systemctl start   allsky-daemon.service
sudo systemctl restart allsky-daemon.service

sudo systemctl stop    allsky-app.service
sudo systemctl start   allsky-app.service
sudo systemctl restart allsky-app.service
```

### Disable permanently

```bash
sudo systemctl stop    allsky-daemon.service allsky-app.service
sudo systemctl disable allsky-daemon.service allsky-app.service
```

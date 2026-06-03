"""Inference daemon for all-sky predictions.

Runs on the Raspberry Pi alongside allsky-capture-service.
Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from pydantic import BaseModel

from create_sequence import IMG_SHAPE, METEO_FEATURES, load_colors_yaml
from dataset_config import load_dataset_config
from db_schema import CREATE_TABLE, INSERT_IGNORE, OFFSETS
from evaluate import unnormalize_image
from run_tflite import invoke_interpreter, load_scaler
from tflite_loader import Interpreter

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Photos from allsky-capture-service are named YYYYMMDDHHMMSS.webp.
PHOTO_SUFFIX = '.webp'
SEQ_LEN = 10

# Daemon runtime config.
class DaemonConfig(BaseModel):
    dataset: str = 'FIT'
    photo_dir: Path = Path('/home/pi/allsky-photos')
    weather_db: Path = Path('/home/pi/allsky-capture-service/weather_data.db')
    model: Path = PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.tflite'
    scaler: Path = PROJECT_ROOT / 'checkpoints' / 'meteo_scaler.pkl'
    pred_db: Path = PROJECT_ROOT / 'predictions.db'
    poll_interval: int = 10

# One meteo observation in METEO_FEATURES order.
class MeteoRecord(BaseModel):
    ghi: float
    rh: float
    t: float
    sza: float
    csi: float

    def to_array(self) -> np.ndarray:
        return np.array([self.ghi, self.rh, self.t, self.sza, self.csi], dtype=np.float32)


# Parses UTC timestamp from a photo filename (YYYYMMDDHHMMSS).
def parse_photo_ts(path: Path) -> datetime | None:
    try:
        return datetime.strptime(path.stem, '%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
    except ValueError:
        return None

# Returns the closest weather row for the given timestamp, or None if the table is empty.
def fetch_weather(timestamp: datetime, weather_con: sqlite3.Connection, lat: float, lon: float) -> MeteoRecord | None:
    row = weather_con.execute(
        'SELECT ghi, rh, t, sza, csi FROM weather_data '
        'ORDER BY ABS(JULIANDAY(observation_time) - JULIANDAY(?)) LIMIT 1',
        (timestamp.isoformat(),),
    ).fetchone()

    if row is None:
        return None

    ghi, rh, t, sza, csi = row
    if ghi is not None and sza is not None:
        return MeteoRecord(ghi=float(ghi), rh=float(rh), t=float(t), sza=float(sza), csi=float(csi))
        
    return solar_fallback(timestamp, lat, lon)

# Computes SZA and GHI from pysolar when no DB row is available.
def solar_fallback(timestamp: datetime, lat: float, lon: float) -> MeteoRecord:
    try:
        from pysolar.radiation import get_radiation_direct
        from pysolar.solar import get_altitude
        elev = get_altitude(lat, lon, timestamp)
        sza = max(0.0, 90.0 - elev)
        clear_sky = get_radiation_direct(timestamp, elev) if elev > 0 else 0.0
        ghi = clear_sky
        csi = (ghi / clear_sky) if clear_sky > 1.0 else 0.0

    except Exception:
        sza, ghi, csi = 90.0, 0.0, 0.0
    print(f'solar fallback for {timestamp}: GHI={ghi:.1f} SZA={sza:.1f} CSI={csi:.3f}')
    return MeteoRecord(ghi=ghi, rh=50.0, t=15.0, sza=sza, csi=csi)

# Loads and preprocesses one photo.
def load_image(image_path: Path, preprocessor) -> np.ndarray | None:
    H, W, _ = IMG_SHAPE
    if preprocessor is not None:
        img = preprocessor.process(image_path)

        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        raw = cv2.imread(str(image_path))

        if raw is None:
            return None
        img = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), (W, H))

    img_f = img.astype(np.float32)
    mean = img_f.reshape(-1, 3).mean(axis=0)
    std = img_f.reshape(-1, 3).std(axis=0) + 1e-6
    return (img_f - mean) / std

# Encodes RGB image as PNG bytes for DB storage.
def img_to_blob(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return bytes(buf) if ok else b''

def process_cycle(photo_dir, weather_con, pred_con, interpreter, scaler, color_mean, color_std, preprocessor, lat, lon):
    all_photos = sorted(photo_dir.rglob(f'*{PHOTO_SUFFIX}'))
    if len(all_photos) < SEQ_LEN:
        print(f'not enough photos yet ({len(all_photos)}/{SEQ_LEN})')
        return

    latest = all_photos[-SEQ_LEN:]
    capture_ts = parse_photo_ts(latest[-1])
    if capture_ts is None:
        return

    captured_at = capture_ts.isoformat()
    if pred_con.execute('SELECT 1 FROM predictions WHERE captured_at = ?', (captured_at,)).fetchone():
        return

    print(f'processing {captured_at}')

    imgs, mets = [], []
    for photo in latest:
        photo_ts = parse_photo_ts(photo)

        if photo_ts is None:
            print(f'warning: cannot parse timestamp from {photo.name}, skipping cycle')
            return
        img = load_image(photo, preprocessor)

        if img is None:
            print(f'warning: could not load {photo.name}, skipping cycle')
            return
        meteo = fetch_weather(photo_ts, weather_con, lat, lon)

        if meteo is None:
            print(f'warning: weather_data table empty, using solar fallback for {photo_ts}')
            meteo = solar_fallback(photo_ts, lat, lon)
        imgs.append(img)
        mets.append(meteo.to_array())

    img_seq = np.stack(imgs)[np.newaxis].astype(np.float32) # (1, T, H, W, C)
    meteo_raw = np.stack(mets) # (T, 5)
    meteo_seq = scaler.transform(meteo_raw).astype(np.float32)[np.newaxis] if scaler else meteo_raw[np.newaxis].astype(np.float32)

    t0 = time.perf_counter()
    img_out, meteo_out = invoke_interpreter(interpreter, img_seq, meteo_seq)
    inference_ms = (time.perf_counter() - t0) * 1000

    if img_out is None or meteo_out is None:
        print('error: unexpected output shapes from TFLite, skipping')
        return

    pred_imgs = [unnormalize_image(img_out[0, i], color_mean, color_std) for i in range(len(OFFSETS))]
    pred_blobs = [img_to_blob(img) for img in pred_imgs]
    pred_meteo = scaler.inverse_transform(meteo_out[0]) if scaler else meteo_out[0] # (num_offsets, 5)
    true_meteo = scaler.inverse_transform(meteo_raw[-1:]) if scaler else meteo_raw[-1:] # (1, 5)

    feat = METEO_FEATURES
    pred_meteo_vals = []
    for i in range(len(OFFSETS)):
        pred_meteo_vals.extend([
            float(pred_meteo[i, feat.index('GHI')]),
            float(pred_meteo[i, feat.index('RH')]),
            float(pred_meteo[i, feat.index('T')]),
            float(pred_meteo[i, feat.index('CSI')]),
        ])

    # INSERT OR IGNORE keeps the table append-only.
    pred_con.execute(INSERT_IGNORE, (
        captured_at, str(latest[-1]),
        *pred_blobs,
        float(true_meteo[0, feat.index('GHI')]),
        float(true_meteo[0, feat.index('RH')]),
        float(true_meteo[0, feat.index('T')]),
        float(true_meteo[0, feat.index('CSI')]),
        *pred_meteo_vals,
        None, None, None, None, None, None,
        inference_ms,
    ))
    pred_con.commit()
    print(f'saved {captured_at}  {inference_ms:.0f} ms')


def run(config: DaemonConfig) -> None:
    ds = load_dataset_config(config.dataset)

    interpreter = Interpreter(model_path=str(config.model))
    interpreter.allocate_tensors()
    print(f'loaded model from {config.model}')

    scaler = load_scaler(config.scaler)
    color_mean, color_std = load_colors_yaml(ds.colors_yaml)

    with ds.station_yaml.open() as f:
        station = yaml.safe_load(f)
    lat = float(station['latitude'])
    lon = float(station['longitude'])

    preprocessor = None
    if ds.station_yaml.exists():
        from preprocessing import AllSkyPreprocessor, PreprocessorConfig
        preprocessor = AllSkyPreprocessor(PreprocessorConfig(
            metadata_path=ds.station_yaml,
            mask_path=ds.mask,
            camera_north_offset=ds.north_offset,
            mirror=ds.mirror,
            flip=ds.flip,
            crop_bottom_part=ds.crop_bottom_part,
            skip_clear_sky=ds.skip_clear_sky,
            output_size=(256, 64),
            min_sun_elevation=0,
        ))
        print(f'preprocessor ready (dataset={config.dataset}, north_offset={ds.north_offset})')
    else:
        print(f'warning: station yaml not found, falling back to direct resize to {IMG_SHAPE[:2]}')

    weather_con = sqlite3.connect(str(config.weather_db), check_same_thread=False)
    pred_con = sqlite3.connect(str(config.pred_db), check_same_thread=False)
    pred_con.execute('PRAGMA journal_mode = WAL')
    pred_con.execute(CREATE_TABLE)
    pred_con.commit()

    print(f'watching {config.photo_dir}, polling every {config.poll_interval}s')
    while True:
        try:
            process_cycle(
                config.photo_dir, weather_con, pred_con,
                interpreter, scaler, color_mean, color_std,
                preprocessor, lat, lon,
            )
        except Exception as exc:
            print(f'error in inference cycle: {exc}')
        time.sleep(config.poll_interval)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='All-Sky inference daemon')
    p.add_argument('--dataset',       default='FIT',
                   help='Dataset config name (FIT, PVAMM) - sets preprocessor, colors, station yaml')
    p.add_argument('--photo-dir',     type=Path, default=Path('/home/pi/allsky-photos'))
    p.add_argument('--weather-db',    type=Path, default=Path('/home/pi/allsky-capture-service/weather_data.db'))
    p.add_argument('--model',         type=Path, default=PROJECT_ROOT / 'checkpoints' / 'seq2seq_p6_v2.tflite')
    p.add_argument('--scaler',        type=Path, default=PROJECT_ROOT / 'checkpoints' / 'meteo_scaler.pkl')
    p.add_argument('--pred-db',       type=Path, default=PROJECT_ROOT / 'predictions.db')
    p.add_argument('--poll-interval', type=int,  default=10)
    return p.parse_args()

if __name__ == '__main__':
    run(DaemonConfig(**vars(parse_args())))

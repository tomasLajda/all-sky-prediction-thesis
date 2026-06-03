"""Create training manifest CSV files for ConvLSTM training.

The script scans the processed dataset directory for image sequences and writes
train, validation, and test manifests with matching meteo rows.
Dataset paths and settings come from a DatasetConfig YAML (see --dataset).

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from dataset_config import DatasetConfig, load_dataset_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Frame offsets in seconds relative to t.
INPUT_OFFSETS = [-270, -240, -210, -180, -150, -120, -90, -60, -30, 0]
TARGET_OFFSETS = [30, 60, 90, 120, 150, 180]

# One row of meteorological data aligned to a frame timestamp.
class MeteoEntry(BaseModel):

    GHI: float
    RH: float
    T: float
    SZA: float
    CSI: float

# Extracts a datetime from a filename like 20220401045730.jpg.
# Supports YYYYMMDDHHMMSS and YYYYMMDDHHMM formats with optional _suffix.
def extract_timestamp(filepath: Path) -> datetime:
    stem = filepath.stem
    ts_str = stem.split('_')[0]

    if len(ts_str) == 14:
        return datetime.strptime(ts_str, '%Y%m%d%H%M%S')
    elif len(ts_str) == 12:
        return datetime.strptime(ts_str, '%Y%m%d%H%M')
    else:
        raise ValueError(f'Unrecognised timestamp format in filename: {filepath.name}')


# Recursively collects all .jpg/.webp images from dataset_root 
# and returns them sorted chronologically as (path, timestamp) pairs.
def scan_images(dataset_root: Path) -> list[tuple[Path, datetime]]:
    images = []
    extensions = {'.jpg', '.webp', '.jpeg'}

    for img_path in dataset_root.rglob('*'):
        if img_path.suffix.lower() not in extensions:
            continue
        try:
            ts = extract_timestamp(img_path)
            images.append((img_path, ts))
        except ValueError as e:
            print(f'  warning: skipping {img_path.name} - {e}')

    images.sort(key=lambda x: x[1])
    return images


# Loads the meteo CSV into a dict keyed by datetime for O(1) lookups.
# Takes path to CSV with columns: time, GHI, RH, T, SZA, CSI.
# Returns (meteo_dict, column_names_list).
def load_meteo(meteo_csv: Path) -> tuple[dict[datetime, MeteoEntry], list[str]]:
    if not meteo_csv.exists():
        print(f'error: meteo CSV not found: {meteo_csv}')
        sys.exit(1)

    df = pd.read_csv(meteo_csv, index_col='time', parse_dates=True)
    meteo_cols = list(df.columns)

    meteo = {
        ts.to_pydatetime().replace(tzinfo=None): MeteoEntry(**row.to_dict())
        for ts, row in df.iterrows()
    }
    print(f'Meteo records loaded: {len(meteo)} (columns: {meteo_cols})')
    return meteo, meteo_cols


# Loads validation and test day sets from a YAML-like text file (one date per line).
# Returns (val_days, test_days) as sets of 'YYYY-MM-DD' strings.
def load_splits(yaml_path: Path) -> tuple[set[str], set[str]]:
    val_days: set[str] = set()
    test_days: set[str] = set()
    if not yaml_path.exists():
        return val_days, test_days

    current_split = None
    with yaml_path.open('r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('val:'):
                current_split = 'val'
                continue
            elif line.startswith('test:'):
                current_split = 'test'
                continue

            date_str = line.lstrip('- ')
            if current_split == 'val':
                val_days.add(date_str)
            elif current_split == 'test':
                test_days.add(date_str)

    return val_days, test_days


# Builds and writes sequence manifest CSVs from a DatasetConfig.
# Writes a single all.csv without split_yaml, or train/val/test.csv with it.
# Image paths in the CSV are relative to PROJECT_ROOT.
def create_manifest(ds: DatasetConfig) -> None:
    dataset_root = ds.processed_dataset_dir
    if not dataset_root.exists():
        print(f'error: dataset directory not found: {dataset_root}')
        sys.exit(1)

    ds.manifests_dir.mkdir(parents=True, exist_ok=True)

    print(f'Scanning: {dataset_root}')
    images = scan_images(dataset_root)
    total_images = len(images)
    print(f'Total images found: {total_images}')

    window_size = len(INPUT_OFFSETS) + len(TARGET_OFFSETS)
    if total_images < window_size:
        print(f'error: not enough images ({total_images}) for a window of {window_size}')
        sys.exit(1)

    meteo, meteo_cols = load_meteo(ds.meteo_csv)

    split_mode = ds.split_yaml is not None
    if split_mode:
        val_days, test_days = load_splits(ds.split_yaml)
        print(f'Loaded {len(val_days)} val days and {len(test_days)} test days.')
    else:
        val_days = test_days = set()

    # Build CSV header: image paths + meteo columns per frame.
    frame_labels = []
    for offset in INPUT_OFFSETS:
        frame_labels.append('input_t' if offset == 0 else f'input_t{offset}')
    for offset in TARGET_OFFSETS:
        frame_labels.append(f'target_t+{offset}')

    meteo_headers = [f'{label}_{col}' for label in frame_labels for col in meteo_cols]
    header = frame_labels + meteo_headers

    if split_mode:
        train_path = ds.manifests_dir / 'train.csv'
        val_path = ds.manifests_dir / 'val.csv'
        test_path = ds.manifests_dir / 'test.csv'
        f_train = train_path.open('w', newline='')
        f_val = val_path.open('w', newline='')
        f_test = test_path.open('w', newline='')
        writer_train = csv.writer(f_train)
        writer_val = csv.writer(f_val)
        writer_test = csv.writer(f_test)
        writer_train.writerow(header)
        writer_val.writerow(header)
        writer_test.writerow(header)
        f_all = writer_all = None
    else:
        all_path = ds.manifests_dir / 'all.csv'
        f_all = all_path.open('w', newline='')
        writer_all = csv.writer(f_all)
        writer_all.writerow(header)
        f_train = f_val = f_test = None
        writer_train = writer_val = writer_test = None

    train_seqs = val_seqs = test_seqs = discarded_meteo = 0
    img_dict = {ts: path for path, ts in images}
    all_ts = [ts for _path, ts in images]

    try:
        for t_ts in all_ts:
            req_ts = [t_ts + timedelta(seconds=o) for o in INPUT_OFFSETS]
            req_ts += [t_ts + timedelta(seconds=o) for o in TARGET_OFFSETS]

            if not all(ts in img_dict for ts in req_ts):
                continue

            window_paths = [img_dict[ts] for ts in req_ts]
            target_ts = t_ts + timedelta(seconds=TARGET_OFFSETS[0])
            day_str = target_ts.strftime('%Y-%m-%d')

            # Meteo is at 1-minute resolution; floor each image timestamp to the minute.
            meteo_rows = []
            meteo_missing = False
            for ts in req_ts:
                meteo_ts = ts.replace(second=0, microsecond=0)
                if meteo_ts not in meteo:
                    meteo_missing = True
                    break
                meteo_rows.append(meteo[meteo_ts])

            if meteo_missing:
                discarded_meteo += 1
                continue

            # Image paths relative to PROJECT_ROOT
            rel_paths = [str(path.relative_to(PROJECT_ROOT)) for path in window_paths]
            meteo_values = [getattr(row, col) for row in meteo_rows for col in meteo_cols]
            row_data = rel_paths + meteo_values

            if writer_all is not None:
                writer_all.writerow(row_data)
                train_seqs += 1
            elif day_str in val_days:
                writer_val.writerow(row_data)
                val_seqs += 1
            elif day_str in test_days:
                writer_test.writerow(row_data)
                test_seqs += 1
            else:
                writer_train.writerow(row_data)
                train_seqs += 1

    finally:
        for f in [f_all, f_train, f_val, f_test]:
            if f:
                f.close()

    if not split_mode:
        print(f'Total sequences:       {train_seqs}')
        print(f'Discarded (meteo):     {discarded_meteo}')
        print(f'Manifest saved to:     {ds.manifests_dir / "all.csv"}')
    else:
        print(f'Valid train sequences: {train_seqs}')
        print(f'Valid val sequences:   {val_seqs}')
        print(f'Valid test sequences:  {test_seqs}')
        print(f'Discarded (meteo):     {discarded_meteo}')
        print(f'Manifests saved to:    {ds.manifests_dir}')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Create manifest CSVs for ConvLSTM training or inference')
    parser.add_argument('--dataset', default='PVAMM',
                        help='Dataset name or path to a dataset YAML config')
    args = parser.parse_args()

    ds = load_dataset_config(args.dataset)
    create_manifest(ds)

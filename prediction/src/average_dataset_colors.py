"""Compute channel-wise color statistics for the processed sky dataset.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
import yaml
from tqdm import tqdm

from preprocessing import AllSkyPreprocessor, PreprocessorConfig


# Scans every Nth image, accumulates per-channel pixel sums, and saves mean/std to YAML.
# Takes the processed dataset directory and a sampling step.
def process_dataset(data_dir: str | Path, step: int = 25) -> None:
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f'error: directory {data_path} does not exist')
        return

    print(f'Scanning for images in {data_path}...')

    image_files = []
    for extension in ('*.jpg', '*.jpeg', '*.png', '*.webp'):
        image_files.extend(data_path.rglob(extension))

    image_files.sort()
    total_files = len(image_files)
    print(f'Found {total_files} total images.')

    if total_files == 0:
        return

    selected_files = image_files[::step]
    print(f'Processing every {step}th image. Total to process: {len(selected_files)}')

    mask_path = data_path.parent / 'masks' / 'PVAMM_mask.png'
    metadata_path = data_path.parent / 'metadata' / 'PVAMM_station.yaml'

    preprocessor = AllSkyPreprocessor(
        PreprocessorConfig(
            metadata_path=metadata_path,
            mask_path=mask_path,
            camera_north_offset=180,
            lens_fov=180,
            sun_mask_radius=150,
            output_size=None,
            mirror=True,
            crop_bottom_part=False,
            min_sun_elevation=10,
        )
    )

    mask = cv.imread(str(mask_path), cv.IMREAD_GRAYSCALE)
    mask = preprocessor.create_equirectangular_mask(mask)

    sum_r = sum_g = sum_b = 0.0
    sq_sum_r = sq_sum_g = sq_sum_b = 0.0
    total_pixels = 0

    for img_path in tqdm(selected_files, desc='Processing'):
        try:
            img = preprocessor.process(str(img_path))
            if img is None:
                print(f'warning: could not load or skipped {img_path.name}')
                continue

            timestamp = preprocessor.extract_timestamp(str(img_path))
            sun_mask = preprocessor.create_equirectangular_mask(
                preprocessor.cached_input_shape,
                timestamp=timestamp,
            )

            if img.shape[:2] != mask.shape[:2]:
                mask = cv.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv.INTER_NEAREST)
            if img.shape[:2] != sun_mask.shape[:2]:
                sun_mask = cv.resize(sun_mask, (img.shape[1], img.shape[0]), interpolation=cv.INTER_NEAREST)

            valid_locs = (mask == 1) & (sun_mask == 1)
            valid_pixels = img[valid_locs]
            if valid_pixels.size == 0:
                continue

            r = valid_pixels[:, 0].astype(np.float64)
            g = valid_pixels[:, 1].astype(np.float64)
            b = valid_pixels[:, 2].astype(np.float64)

            total_pixels += r.size
            sum_r += r.sum()
            sum_g += g.sum()
            sum_b += b.sum()
            sq_sum_r += (r**2).sum()
            sq_sum_g += (g**2).sum()
            sq_sum_b += (b**2).sum()

        except Exception as exc:
            print(f'Error processing {img_path.name}: {exc}')

    if total_pixels == 0:
        print('No valid pixels processed.')
        return

    mean_r = sum_r / total_pixels
    mean_g = sum_g / total_pixels
    mean_b = sum_b / total_pixels

    std_r = np.sqrt((sq_sum_r / total_pixels) - (mean_r**2))
    std_g = np.sqrt((sq_sum_g / total_pixels) - (mean_g**2))
    std_b = np.sqrt((sq_sum_b / total_pixels) - (mean_b**2))

    print('-' * 30)
    print(f'True Sky Statistics (over {total_pixels} pixels)')
    print(f'Mean R: {mean_r:.4f}, Std R: {std_r:.4f}')
    print(f'Mean G: {mean_g:.4f}, Std G: {std_g:.4f}')
    print(f'Mean B: {mean_b:.4f}, Std B: {std_b:.4f}')
    print('-' * 30)

    output_data = {
        'mean': {'R': float(mean_r), 'G': float(mean_g), 'B': float(mean_b)},
        'std': {'R': float(std_r), 'G': float(std_g), 'B': float(std_b)},
    }

    output_path = data_path.parent / 'metadata' / 'PVAMM_colors.yaml'
    try:
        with output_path.open('w') as file_handle:
            yaml.dump(output_data, file_handle, default_flow_style=False)
        print(f'Saved statistics to {output_path}')
    except Exception as exc:
        print(f'Failed to save YAML file: {exc}')


if __name__ == '__main__':
    dataset_dir = Path(__file__).resolve().parents[1] / 'data' / 'dataset'
    process_dataset(dataset_dir, step=100)

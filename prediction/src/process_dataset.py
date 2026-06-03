"""Preprocess the raw dataset tree into the normalized training layout.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2 as cv

from dataset_config import load_dataset_config
from preprocessing import AllSkyPreprocessor, PreprocessorConfig


# Preprocesses all images found under input_path and writes accepted frames to output_path.
# Optionally limits processing to a single year subdirectory.
def process_dataset(
    input_path: Path,
    output_path: Path,
    preprocessor: AllSkyPreprocessor,
    year: int | None = None,
) -> None:
    if not input_path.exists():
        print(f'error: input directory {input_path} does not exist')
        raise SystemExit(1)

    # Support optional year subdirectory (dataset/FIT/2026/) or flat month layout.
    year_dirs = []
    if year is not None:
        year_dir = input_path / str(year)
        if year_dir.exists():
            year_dirs = [year_dir]
        else:
            print(f'error: year directory {year_dir} does not exist')
            raise SystemExit(1)
    else:
        year_dirs = sorted(d for d in input_path.iterdir() if d.is_dir() and d.name.isdigit())
        if not year_dirs:
            year_dirs = [input_path]

    total_processed = 0
    total_saved = 0
    total_skipped = 0
    total_errors = 0
    start_time = time.time()

    for year_dir in year_dirs:
        for month_dir in sorted(year_dir.iterdir()):
            if not month_dir.is_dir():
                continue
            for day_dir in sorted(month_dir.iterdir()):
                if not day_dir.is_dir():
                    continue
                for hour_dir in sorted(day_dir.iterdir()):
                    if not hour_dir.is_dir():
                        continue

                    out_dir = output_path / month_dir.name / day_dir.name / hour_dir.name
                    out_dir.mkdir(parents=True, exist_ok=True)

                    image_paths = sorted([*hour_dir.glob('*.jpg'), *hour_dir.glob('*.webp')])

                    for img_path in image_paths:
                        total_processed += 1

                        try:
                            result = preprocessor.process(str(img_path))
                            if result is None:
                                total_skipped += 1
                                continue

                            out_path = out_dir / (img_path.stem + '.jpg')
                            output_bgr = cv.cvtColor(result, cv.COLOR_RGB2BGR)
                            cv.imwrite(str(out_path), output_bgr)
                            total_saved += 1

                        except Exception as exc:
                            total_errors += 1
                            print(f'  Error processing {img_path.name}: {exc}')

                        if total_processed % 500 == 0:
                            elapsed = time.time() - start_time
                            print(
                                f'  Processed {total_processed} | Saved {total_saved} | '
                                f'Skipped {total_skipped} | Errors {total_errors} | {elapsed:.1f}s'
                            )

    elapsed = time.time() - start_time
    print('\n' + '=' * 60)
    print(f'  Total processed: {total_processed}')
    print(f'  Total saved:     {total_saved}')
    print(f'  Total skipped:   {total_skipped}')
    print(f'  Total errors:    {total_errors}')
    print(f'  Time elapsed:    {elapsed:.1f}s')
    print(f'  Output directory: {output_path}')
    print('=' * 60)

# Entry point: builds a preprocessor from the dataset config and calls process_dataset.
def main() -> None:
    parser = argparse.ArgumentParser(description='Preprocess raw all-sky dataset images')
    parser.add_argument('--dataset', default='FIT',
                        help='Dataset name (PVAMM, FIT) or path to a dataset YAML config')
    parser.add_argument('--year', type=int, default=None,
                        help='Limit processing to a specific year subdirectory (default: all years)')
    args = parser.parse_args()

    ds = load_dataset_config(args.dataset)

    preprocessor = AllSkyPreprocessor(
        PreprocessorConfig(
            metadata_path=ds.station_yaml,
            mask_path=ds.mask,
            camera_north_offset=ds.north_offset,
            lens_fov=180,
            sun_mask_radius=150,
            skip_clear_sky=ds.skip_clear_sky,
            mirror=ds.mirror,
            flip=ds.flip,
            crop_bottom_part=ds.crop_bottom_part,
        )
    )
    process_dataset(
        input_path=ds.raw_dataset_dir,
        output_path=ds.processed_dataset_dir,
        preprocessor=preprocessor,
        year=args.year,
    )


if __name__ == '__main__':
    main()

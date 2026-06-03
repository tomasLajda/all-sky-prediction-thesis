"""Extract day archives and flatten embedded hour folders.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path


# Extracts all ZIP archives under data_root/year/ and flattens the nested PVAMM/HH/
# subdirectories into the day folder so the preprocessing scripts see a consistent layout.
# Takes the data root directory and a year integer.
def extract_daily_zips(data_root: str | Path, year: int) -> None:
    year_path = Path(data_root) / str(year)

    if not year_path.exists():
        print(f'error: directory {year_path} does not exist')
        return

    print(f'Scanning for zip files in {year_path}...')

    zip_count = 0

    for month_dir in sorted(year_path.iterdir()):
        if not month_dir.is_dir():
            continue

        for day_dir in sorted(month_dir.iterdir()):
            if not day_dir.is_dir():
                continue

            for file_path in day_dir.glob('*.zip'):
                zip_count += 1
                try:
                    print(f'[{zip_count}] Extracting {file_path.name} into {day_dir}')

                    with zipfile.ZipFile(file_path, 'r') as zip_ref:
                        zip_ref.extractall(day_dir)

                    print(' - Extracted')

                    station_dir = day_dir / 'PVAMM'
                    if station_dir.exists() and station_dir.is_dir():
                        print('Processing PVAMM folder')

                        for root, dirs, _files in os.walk(station_dir, topdown=False):
                            for name in dirs:
                                # Hour directories are 2-digit strings 00-24.
                                if name.isdigit() and len(name) == 2 and 0 <= int(name) <= 24:
                                    source_path = Path(root) / name
                                    target_path = day_dir / name

                                    if not target_path.exists():
                                        shutil.move(str(source_path), str(day_dir))
                                    else:
                                        print(f'        Merging {name}...')
                                        for item in source_path.iterdir():
                                            dst_item = target_path / item.name
                                            if not dst_item.exists():
                                                shutil.move(str(item), str(target_path))
                                        try:
                                            source_path.rmdir()
                                        except OSError:
                                            pass

                        shutil.rmtree(station_dir)
                        print('Moved hour folders and removed parent.')

                except zipfile.BadZipFile:
                    print(f'    error: {file_path.name} is a bad zip file')
                except Exception as exc:
                    print(f'    error processing {file_path.name}: {exc}')

    if zip_count == 0:
        print('No zip files found.')
    else:
        print(f'Finished processing {zip_count} zip files.')

def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / 'data'
    extract_daily_zips(data_dir, 2022)

if __name__ == '__main__':
    main()

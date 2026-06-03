"""Convert the PVAMM NetCDF meteo dataset into a CSV file.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from pathlib import Path

import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / 'data' / 'meteo_data'
NC_PATH = DATA_ROOT / 'PVAMM.nc'
CSV_PATH = DATA_ROOT / 'PVAMM.csv'


# Loads the NetCDF file or raises a detailed error listing files found in the directory.
def load_dataset(path: Path) -> xr.Dataset:
    if path.exists():
        return xr.open_dataset(path)

    if DATA_ROOT.is_dir():
        files = [entry.name for entry in DATA_ROOT.iterdir()]
        raise FileNotFoundError(f'Dataset not found at {path}. Files in {DATA_ROOT}: {files}')

    raise FileNotFoundError(f'Dataset not found at {path}. Directory {DATA_ROOT} does not exist.')


def main() -> None:
    with load_dataset(NC_PATH) as dataset:
        print('Dataset structure')
        print(dataset)

        df = dataset.to_dataframe()

    if 'time' not in df.columns and hasattr(df.index, 'names') and 'time' in df.index.names:
        df = df.reset_index()

    try:
        df.to_csv(CSV_PATH, index=False)
        print(f'\nSaved CSV to {CSV_PATH}')
    except Exception as exc:
        print(f'Failed to write CSV to {CSV_PATH}: {exc}')


if __name__ == '__main__':
    main()

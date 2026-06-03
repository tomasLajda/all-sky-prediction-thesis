"""Download all-sky eye2sky dataset archives for a date range.

Author: German Aerospace Center (DLR)

Adjusted by: Tomas Lajda - xlajdat00

Downloaded from: https://eye2sky.de/data/data_download/
"""

from __future__ import annotations

import urllib.error
import urllib.request
import warnings
from datetime import datetime, timedelta
from pathlib import Path

START_DATE = datetime.strptime('2022-03-31', '%Y-%m-%d')
END_DATE = datetime.strptime('2022-04-02', '%Y-%m-%d')

ALL_SITES = [
    'AURIC',
    'BARSE',
    'BAZWI',
    'DOERP',
    'EMSTE',
    'ESENS',
    'ESREF',
    'LEEER',
    'OLBFE',
    'OLCLO',
    'OLDLR',
    'OLDON',
    'OLEMS',
    'OLETZ',
    'OLFLE',
    'OLHOL',
    'OLJET',
    'OLMAR',
    'OLTIR',
    'OLTWE',
    'OLUOL',
    'PAPEN',
    'PVAMM',
    'PVNOR',
    'PVRAS',
    'SOEGE',
    'VAREL',
    'WESTE',
    'WITTM',
]

SITES = ['PVAMM']
BASE_URL = 'https://eye2sky.de/data/asi/imgs'
DATE_DIR_TEMPLATE = '{dt:%Y/%m/%d}'

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / 'data'

# Returns every date in [start_date, end_date) as a list.
def iter_dates(start_date: datetime, end_date: datetime) -> list[datetime]:
    day_count = (end_date - start_date).days
    return [start_date + timedelta(days=day) for day in range(day_count)]

# Downloads one ZIP archive for a given site and date.
def download_archive(date: datetime, site: str) -> None:
    url = f"{BASE_URL}/{date:%Y/%m/%d}/ASI_{date:%Y%m%d}_{site}.zip"
    print(f'Downloading images for Station_ID {site} and date {date:%Y-%m-%d} from {url}')

    try:
        with urllib.request.urlopen(url) as response:
            zip_bytes = response.read()
    except urllib.error.HTTPError as exc:
        if 'not found' in str(exc).lower():
            warnings.warn(f'File {url} was not found.')
            return
        raise

    output_path = DATA_ROOT / date.strftime('%Y/%m/%d') / f'ASI_{date:%Y%m%d}_{site}.zip'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(zip_bytes)

def main() -> None:
    sites = SITES if isinstance(SITES, list) else [SITES]
    for date in iter_dates(START_DATE, END_DATE):
        for site in sites:
            download_archive(date, site)

if __name__ == '__main__':
    main()

"""Per-dataset configuration loader for the all-sky pipeline.

DatasetConfig bundles every station-specific path and preprocessor setting so
switching between datasets requires only a single --dataset flag in each script.
Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / 'data' / 'datasets'

# Per-dataset settings for the pipeline.
class DatasetConfig(BaseModel):

    name: str

    # Directories (relative to PROJECT_ROOT or absolute)
    raw_dataset_dir: Path
    processed_dataset_dir: Path
    manifests_dir: Path

    # Source files
    meteo_csv: Path
    colors_yaml: Path
    station_yaml: Path
    mask: Optional[Path] = None
    split_yaml: Optional[Path] = None

    # Preprocessor settings
    north_offset: int = 0
    mirror: bool = False
    flip: bool = False
    crop_bottom_part: bool = True
    skip_clear_sky: bool = True

    model_config = {'arbitrary_types_allowed': True}

    @field_validator(
        'raw_dataset_dir', 'processed_dataset_dir', 'manifests_dir',
        'meteo_csv', 'colors_yaml', 'station_yaml',
        mode='before',
    )
    @classmethod
    def resolve_path(cls, v: object) -> Path:
        # Resolve relative paths from YAML against PROJECT_ROOT.
        p = Path(str(v))
        return PROJECT_ROOT / p if not p.is_absolute() else p

    @field_validator('mask', 'split_yaml', mode='before')
    @classmethod
    def resolve_optional_path(cls, v: object) -> Path | None:
        if v is None:
            return None
        p = Path(str(v))
        return PROJECT_ROOT / p if not p.is_absolute() else p


# Loads a DatasetConfig by name or YAML path. Exits if not found.
def load_dataset_config(name_or_path: str | Path) -> DatasetConfig:
    path = Path(name_or_path)
    if not path.suffix:
        path = DATASETS_DIR / f'{name_or_path}.yaml'

    if not path.exists():
        print(f'error: dataset config not found: {path}', file=sys.stderr)
        print(f'Available configs: {[p.stem for p in DATASETS_DIR.glob("*.yaml")]}', file=sys.stderr)
        sys.exit(1)

    with path.open() as f:
        data = yaml.safe_load(f)
    return DatasetConfig(**data)

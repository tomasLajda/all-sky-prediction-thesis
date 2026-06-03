"""Shared model registry for all analysis notebooks.

Single source of truth for model paths, horizon definitions, and feature lists.
Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

from paths import ANALYSIS_DIR, REPO_ROOT

METEO_FEATURES: list[str] = ['GHI', 'RH', 'T', 'SZA', 'CSI']
LEGACY_METEO_FEATURES: list[str] = ['GHI', 'RH', 'T', 'CSI']
METEO_UNITS: list[str] = ['W/m$^2$', '%', '\u00b0C', '\u00b0', '']

# Centralised prediction csv folder.
PREDICTIONS_DIR = ANALYSIS_DIR / 'predictions-results'

# Model registry. Keys used across notebooks:
# - root               - model folder path
# - meteo_csv          - predictions_meteo.csv path
# - img_csv            - predictions_image_metrics.csv path (optional)
# - seq_meta_csv       - predictions_sequence_meta.csv path (optional)
# - n_meteo_horizons   - number of meteo forecast horizons
# - meteo_horizon_labels - horizon labels
# - n_img_horizons     - number of image forecast horizons (optional)
# - img_horizon_labels - image horizon labels
# - features           - meteo feature names used by this model
# - legacy_single_step - True if meteo CSV uses legacy column format
MODELS: dict[str, dict] = {
    'Seq2Seq-P1': {
        'root': REPO_ROOT / 'all-sky-6-model',
        'meteo_csv': PREDICTIONS_DIR / 'seq2seq_p1_meteo.csv',
        'n_meteo_horizons': 1,
        'meteo_horizon_labels': ['t+60'],
        'features': LEGACY_METEO_FEATURES,
        'legacy_single_step': True,
    },
    'Seq2Seq-P3': {
        'root': REPO_ROOT / 'all-sky-9-model',
        'meteo_csv': PREDICTIONS_DIR / 'seq2seq_p3_meteo.csv',
        'img_csv': PREDICTIONS_DIR / 'seq2seq_p3_image_metrics.csv',
        'n_meteo_horizons': 3,
        'meteo_horizon_labels': ['t+60', 't+120', 't+180'],
        'n_img_horizons': 3,
        'img_horizon_labels': ['t+60', 't+120', 't+180'],
        'features': METEO_FEATURES,
    },
    'Seq2Seq-P6-v1': {
        'root': REPO_ROOT / 'all-sky-10-model',
        'meteo_csv': PREDICTIONS_DIR / 'seq2seq_p6_v1_meteo.csv',
        'img_csv': PREDICTIONS_DIR / 'seq2seq_p6_v1_image_metrics.csv',
        'n_meteo_horizons': 6,
        'meteo_horizon_labels': ['t+30', 't+60', 't+90', 't+120', 't+150', 't+180'],
        'n_img_horizons': 6,
        'img_horizon_labels': ['t+30', 't+60', 't+90', 't+120', 't+150', 't+180'],
        'features': METEO_FEATURES,
    },
    'Seq2Seq-P6-v2': {
        'root': REPO_ROOT / 'all-sky-12-model',
        'prediction_root': REPO_ROOT / 'prediction',
        'checkpoint_file': 'seq2seq_p6_v2.keras',
        'meteo_csv': PREDICTIONS_DIR / 'seq2seq_p6_v2_meteo.csv',
        'img_csv': PREDICTIONS_DIR / 'seq2seq_p6_v2_image_metrics.csv',
        'seq_meta_csv': PREDICTIONS_DIR / 'seq2seq_p6_v2_sequence_meta.csv',
        'n_meteo_horizons': 6,
        'meteo_horizon_labels': ['t+30', 't+60', 't+90', 't+120', 't+150', 't+180'],
        'n_img_horizons': 6,
        'img_horizon_labels': ['t+30', 't+60', 't+90', 't+120', 't+150', 't+180'],
        'features': METEO_FEATURES,
    },
}

PRIMARY_MODEL: str = 'Seq2Seq-P6-v2'

# Convenience reference used by dataset_analysis notebook.
PRIMARY_MODEL_ROOT = MODELS[PRIMARY_MODEL]['root']

# Feature to column mapping used when joining predictions_sequence_meta.csv.
FEATURE_TO_META_COL: dict[str, str] = {
    'GHI': 'ghi_t',
    'RH': 'rh_t',
    'T': 'temp_t',
    'SZA': 'sza_t',
    'CSI': 'csi_t',
}

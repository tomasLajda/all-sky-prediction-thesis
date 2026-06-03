"""Shared predictions database schema and forecast horizon metadata.

All constants that describe the predictions table or the six forecast
horizons live here so inference_daemon, seed_db, and app stay in sync.
Author: Tomas Lajda - xlajdat00.
"""
from __future__ import annotations

# Forecast horizons in seconds.
OFFSETS = [30, 60, 90, 120, 150, 180]

# Short keys used in SQL column names.
STEP_KEYS = ['t30', 't60', 't90', 't120', 't150', 't180']

# Display labels for the Streamlit UI.
STEPS = ['t+30s', 't+60s', 't+90s', 't+120s', 't+150s', 't+180s']

# SQL column names for the predicted image blobs.
BLOB_COLS = [
    'pred_img_t30', 'pred_img_t60', 'pred_img_t90',
    'pred_img_t120', 'pred_img_t150', 'pred_img_t180',
]

# SQL column names for the SSIM scores.
SSIM_COLS = [
    'ssim_t30', 'ssim_t60', 'ssim_t90',
    'ssim_t120', 'ssim_t150', 'ssim_t180',
]

# Create the shared predictions table used by the daemon, seeder, and dashboard.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at    TEXT NOT NULL UNIQUE,
    input_img_path TEXT,
    pred_img_t30   BLOB, pred_img_t60  BLOB, pred_img_t90  BLOB,
    pred_img_t120  BLOB, pred_img_t150 BLOB, pred_img_t180 BLOB,
    true_GHI  REAL, true_RH  REAL, true_T  REAL, true_CSI  REAL,
    pred_t30_GHI  REAL, pred_t30_RH  REAL, pred_t30_T  REAL, pred_t30_CSI  REAL,
    pred_t60_GHI  REAL, pred_t60_RH  REAL, pred_t60_T  REAL, pred_t60_CSI  REAL,
    pred_t90_GHI  REAL, pred_t90_RH  REAL, pred_t90_T  REAL, pred_t90_CSI  REAL,
    pred_t120_GHI REAL, pred_t120_RH REAL, pred_t120_T REAL, pred_t120_CSI REAL,
    pred_t150_GHI REAL, pred_t150_RH REAL, pred_t150_T REAL, pred_t150_CSI REAL,
    pred_t180_GHI REAL, pred_t180_RH REAL, pred_t180_T REAL, pred_t180_CSI REAL,
    ssim_t30   REAL, ssim_t60  REAL, ssim_t90  REAL,
    ssim_t120  REAL, ssim_t150 REAL, ssim_t180 REAL,
    inference_ms  REAL,
    created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
)
"""

# Insert a prediction row only if this capture has not been stored yet.
INSERT_IGNORE = """
INSERT OR IGNORE INTO predictions (
    captured_at, input_img_path,
    pred_img_t30, pred_img_t60, pred_img_t90, pred_img_t120, pred_img_t150, pred_img_t180,
    true_GHI, true_RH, true_T, true_CSI,
    pred_t30_GHI,  pred_t30_RH,  pred_t30_T,  pred_t30_CSI,
    pred_t60_GHI,  pred_t60_RH,  pred_t60_T,  pred_t60_CSI,
    pred_t90_GHI,  pred_t90_RH,  pred_t90_T,  pred_t90_CSI,
    pred_t120_GHI, pred_t120_RH, pred_t120_T, pred_t120_CSI,
    pred_t150_GHI, pred_t150_RH, pred_t150_T, pred_t150_CSI,
    pred_t180_GHI, pred_t180_RH, pred_t180_T, pred_t180_CSI,
    ssim_t30, ssim_t60, ssim_t90, ssim_t120, ssim_t150, ssim_t180,
    inference_ms
) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""

# Insert or replace a seeded prediction row so repeated seeding stays deterministic.
INSERT_REPLACE = """
INSERT OR REPLACE INTO predictions (
    captured_at, input_img_path,
    pred_img_t30, pred_img_t60, pred_img_t90, pred_img_t120, pred_img_t150, pred_img_t180,
    true_GHI, true_RH, true_T, true_CSI,
    pred_t30_GHI,  pred_t30_RH,  pred_t30_T,  pred_t30_CSI,
    pred_t60_GHI,  pred_t60_RH,  pred_t60_T,  pred_t60_CSI,
    pred_t90_GHI,  pred_t90_RH,  pred_t90_T,  pred_t90_CSI,
    pred_t120_GHI, pred_t120_RH, pred_t120_T, pred_t120_CSI,
    pred_t150_GHI, pred_t150_RH, pred_t150_T, pred_t150_CSI,
    pred_t180_GHI, pred_t180_RH, pred_t180_T, pred_t180_CSI,
    ssim_t30, ssim_t60, ssim_t90, ssim_t120, ssim_t150, ssim_t180,
    inference_ms
) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""

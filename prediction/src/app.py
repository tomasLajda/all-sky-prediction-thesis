"""Streamlit dashboard for all-sky live predictions.

Reads predictions.db written by inference_daemon.py or seed_db.py.
Author: Tomas Lajda - xlajdat00.
"""
from __future__ import annotations

import argparse
import sqlite3
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from pydantic import BaseModel
from streamlit_autorefresh import st_autorefresh

from db_schema import BLOB_COLS, OFFSETS, SSIM_COLS, STEP_KEYS, STEPS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Validated config for the Streamlit dashboard.
class AppConfig(BaseModel):

    pred_db: Path = PROJECT_ROOT / 'predictions.db'
    window: int = 120  # minutes of history to show in charts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--pred-db', type=Path, default=PROJECT_ROOT / 'predictions.db')
    p.add_argument('--window',  type=int,  default=120, help='Minutes of history to show in charts')
    args, _ = p.parse_known_args()
    return args


args = parse_args()
config = AppConfig(**vars(args))

st.set_page_config(page_title='All-Sky Predictions', layout='wide', initial_sidebar_state='collapsed')
st_autorefresh(interval=30_000, key='autorefresh')


@st.cache_resource
def get_con(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(str(path), check_same_thread=False)


@st.cache_data(ttl=25)
def load_predictions(_con: sqlite3.Connection, window_min: int) -> pd.DataFrame:
    blob_select = ', '.join(BLOB_COLS)
    ssim_select = ', '.join(SSIM_COLS)
    pred_meteo_cols = ', '.join(
        f'pred_{key}_{m}' for key in STEP_KEYS for m in ('GHI', 'RH', 'T', 'CSI')
    )
    # Read only rows inside the requested history window for the live charts.
    query = f"""
        SELECT captured_at, input_img_path,
               {blob_select},
               true_GHI, true_RH, true_T, true_CSI,
               {pred_meteo_cols},
               {ssim_select},
               inference_ms
        FROM   predictions
        WHERE  datetime(captured_at) >= datetime('now', '-{window_min} minutes')
        ORDER  BY captured_at ASC
    """
    df = pd.read_sql(query, _con, parse_dates=['captured_at'])
    # Expects naive timestamps for the time axis.
    df['captured_at'] = df['captured_at'].dt.tz_convert(None)
    return df


def make_meteo_chart(df: pd.DataFrame, metric: str, units: str, step: str | None) -> None:
    # True values stay at capture time while predictions move to their target time.
    ts = df['captured_at']
    chart = pd.DataFrame({'true': df[f'true_{metric}'].values}, index=ts)
    pairs = list(zip(STEP_KEYS, STEPS, OFFSETS))
    if step is not None:
        pairs = [(k, s, o) for k, s, o in pairs if s == step]
    for key, label, offset in pairs:
        target_ts = ts + pd.Timedelta(seconds=offset)
        pred = pd.Series(df[f'pred_{key}_{metric}'].values, index=target_ts, name=label)
        chart = chart.join(pred, how='outer')
    chart.index.name = 'time'
    st.markdown(f'**{metric}  ({units})**')
    st.line_chart(chart)


if not config.pred_db.exists():
    st.warning(
        f'**predictions.db** not found at `{config.pred_db}`.\n\n'
        'Run the seeder or start the daemon first:\n'
        '```bash\npython src/seed_db.py --reset\n```'
    )
    st.stop()

con = get_con(config.pred_db)
df = load_predictions(con, config.window)

st.title('All-Sky - Live Prediction Viewer')

if df.empty:
    st.info(
        f'No predictions in the last {config.window} minutes.\n'
        'Make sure `inference_daemon.py` is running and the photo directory has at least 10 frames.'
    )
    st.stop()

last = df.iloc[-1]

# Headline metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric('Last capture', pd.Timestamp(last['captured_at']).strftime('%H:%M:%S'))
c2.metric('SSIM t+30s', f"{last['ssim_t30']:.3f}" if pd.notna(last['ssim_t30']) else 'N/A')
c3.metric('Inference', f"{last['inference_ms']:.0f} ms" if pd.notna(last['inference_ms']) else 'N/A')
c4.metric('Samples (window)', len(df))

st.divider()

# Current photo full width, then 6 predicted frames in a 3 by 3 grid
st.subheader('Sky images (latest)')

st.markdown('**Current sky (input_t)**')
input_path = last['input_img_path']
if input_path and Path(input_path).exists():
    try:
        st.image(Image.open(input_path), use_container_width=True)
    except Exception as err:
        st.caption(f'Could not open photo: {err}')
else:
    st.caption('Current photo not available on this machine.')

st.markdown('**Predicted frames**')
for row_start in [0, 3]:
    row_cols = st.columns(3)
    for j, col in enumerate(row_cols):
        idx = row_start + j
        with col:
            blob = last[BLOB_COLS[idx]]
            st.markdown(f'**{STEPS[idx]}**')
            if blob is not None:
                try:
                    st.image(BytesIO(bytes(blob)), use_container_width=True)
                except Exception as err:
                    st.caption(f'Decode error: {err}')
            else:
                st.caption('No image.')

st.divider()

st.subheader(f'Predicted vs actual - last {config.window} min')

horizon = st.selectbox('Forecast horizon', ['All', *STEPS], label_visibility='collapsed')
selected_step = None if horizon == 'All' else horizon

left, right = st.columns(2)
with left:
    make_meteo_chart(df, 'GHI', 'W/m2', selected_step)
    make_meteo_chart(df, 'T', 'deg C', selected_step)
with right:
    make_meteo_chart(df, 'CSI', '', selected_step)
    make_meteo_chart(df, 'RH', '%', selected_step)

# SSIM per step over time
st.divider()
st.subheader('SSIM per step over time')
if selected_step:
    ssim_show = [SSIM_COLS[STEPS.index(selected_step)]]
    ssim_labels = [selected_step]
else:
    ssim_show, ssim_labels = SSIM_COLS, STEPS
ssim_df = df.set_index('captured_at')[ssim_show].rename(columns=dict(zip(ssim_show, ssim_labels)))
st.line_chart(ssim_df)

# Raw data expander
with st.expander('Raw prediction data'):
    display_cols = ['captured_at', 'true_GHI', 'pred_t30_GHI', 'true_T', 'pred_t30_T',
                    'true_RH', 'pred_t30_RH', 'true_CSI', 'pred_t30_CSI',
                    'ssim_t30', 'ssim_t180', 'inference_ms']
    st.dataframe(df[display_cols].sort_values('captured_at', ascending=False), use_container_width=True)


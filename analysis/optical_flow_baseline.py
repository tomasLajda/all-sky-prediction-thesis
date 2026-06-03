"""Optical flow warp baseline using SEA-RAFT for visual prediction comparison.

Author: Tomas Lajda - xlajdat00.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel
from skimage.metrics import structural_similarity
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
SEA_RAFT = HERE / 'sea-raft'

# Clone SEA-RAFT into analysis/sea-raft before running this script.
# git clone https://github.com/princeton-vl/SEA-RAFT analysis/sea-raft
sys.path.insert(0, str(SEA_RAFT))
sys.path.insert(0, str(SEA_RAFT / 'core'))

HORIZONS = [30, 60, 90, 120, 150, 180]
IMG_H, IMG_W = 256, 1024
# SEA-RAFT operates at bigger resolution (1024x256), 
# It was also tried on 256x64 but the results were much worse, as the model expect higher resolution images.
# It's required to process the dataset with the 1024x256 resolution using prediction/process_dataset.py script.

DEFAULT_DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')

# Validated config for the optical flow warp baseline parsed from CLI arguments.
class BaselineConfig(BaseModel):

    test_csv: Path
    img_root: Path | None = None
    output: Path | None = None
    cfg_path: Path = SEA_RAFT / 'config/eval/spring-M.json'
    url: str = 'MemorySlices/Tartan-C-T-TSKH-spring540x960-M'
    iters: int = 0
    dataset_dir: str = 'processed_dataset_sea_raft'
    device: str = DEFAULT_DEVICE

def build_model_args(cfg_path: Path, url: str, iters: int) -> argparse.Namespace:
    with Path.open(cfg_path) as f:
        data = json.load(f)
    args = argparse.Namespace(**data)
    args.url = url
    # Keep the explicit CLI override if one was provided.
    args.iters = iters if iters > 0 else args.iters
    return args

def load_uint8(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f'Cannot load image: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def to_tensor(img: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

def estimate_flow(model: torch.nn.Module, img1: np.ndarray, img2: np.ndarray,
                   iters: int, device: torch.device) -> np.ndarray:
    t1 = to_tensor(img1, device)
    t2 = to_tensor(img2, device)

    with torch.no_grad():
        output = model(t1, t2, iters=iters, test_mode=True)

    # Flow shape: (2, H, W), pixel displacements at native resolution.
    return output['flow'][-1][0].cpu().numpy()

def warp_frame(frame: np.ndarray, flow: np.ndarray, k: int) -> np.ndarray:
    H, W = frame.shape[:2]

    # Backward warp each output pixel from the displaced source location.
    gx = np.arange(W, dtype=np.float32)
    gy = np.arange(H, dtype=np.float32)
    map_x, map_y = np.meshgrid(gx, gy)
    map_x = (map_x - flow[0] * k).astype(np.float32)
    map_y = (map_y - flow[1] * k).astype(np.float32)

    return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def compute_metrics(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    ssim = structural_similarity(gt, pred, channel_axis=-1, data_range=255)
    diff = gt.astype(np.float64) - pred.astype(np.float64)
    mae = float(np.abs(diff).mean())
    rmse = float(np.sqrt((diff ** 2).mean()))
    return float(ssim), mae, rmse

def main() -> None:
    parser = argparse.ArgumentParser(description='SEA-RAFT optical flow warp baseline.')
    parser.add_argument('--test-csv', required=True, type=Path)
    parser.add_argument('--img-root', type=Path, default=None,
                        help='Root for image paths in the CSV. Defaults to parent of the CSV parent dir.')
    parser.add_argument('--output', type=Path, default=None,
                        help='Output CSV path. Defaults to analysis/optical_flow_baseline_metrics.csv.')
    parser.add_argument('--cfg', dest='cfg_path', type=Path, default=SEA_RAFT / 'config/eval/spring-M.json')
    parser.add_argument('--url', type=str, default='MemorySlices/Tartan-C-T-TSKH-spring540x960-M',
                        help='HuggingFace model URL.')
    parser.add_argument('--iters', type=int, default=0,
                        help='Override SEA-RAFT refinement iterations (0 = use config default).')
    parser.add_argument('--dataset-dir', type=str, default='processed_dataset_sea_raft',
                        help='Dataset subfolder name to substitute for processed_dataset in CSV paths.')
    parser.add_argument('--device', type=str, default=DEFAULT_DEVICE)
    config = BaselineConfig(**vars(parser.parse_args()))

    img_root = config.img_root or config.test_csv.parent.parent
    out_path = config.output or HERE / 'predictions-results' / 'optical_flow_baseline_metrics.csv'
    device = torch.device(config.device)

    print(f'Device: {device}')
    print(f'Test CSV: {config.test_csv}')
    print(f'Img root: {img_root}')
    print(f'Dataset dir: {config.dataset_dir}')

    from raft import RAFT

    model_args = build_model_args(config.cfg_path, config.url, config.iters)
    print(f'Loading SEA-RAFT from HuggingFace: {config.url}')
    model = RAFT.from_pretrained(config.url, args=model_args)
    model = model.to(device).eval()

    df = pd.read_csv(config.test_csv)
    target_cols = [f'target_t+{h}' for h in HORIZONS]
    rows: list[dict[str, float]] = []

    def resolve(csv_path: str) -> Path:
        # Redirect processed_dataset to the Sea-RAFT dataset directory.
        return img_root / csv_path.replace('processed_dataset/', f'{config.dataset_dir}/')

    for _, row in tqdm(df.iterrows(), total=len(df), desc='Sequences'):
        frame_prev = load_uint8(resolve(row['input_t-30']))
        frame_curr = load_uint8(resolve(row['input_t']))

        flow = estimate_flow(model, frame_prev, frame_curr, model_args.iters, device)

        sample_row: dict[str, float] = {}
        # Evaluate each horizon.
        for h, col in zip(HORIZONS, target_cols):
            k = h // 30
            warped = warp_frame(frame_curr, flow, k)
            gt = load_uint8(resolve(row[col]))
            ssim, mae, rmse = compute_metrics(gt, warped)
            sample_row[f'ssim_t{h}'] = ssim
            sample_row[f'mae_t{h}'] = mae
            sample_row[f'rmse_t{h}'] = rmse

        rows.append(sample_row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(f'\nSaved {len(out_df)} rows -> {out_path}')

    print('\nMean metrics per horizon:')
    print(f'{"Horizon":>8} {"SSIM":>8} {"MAE":>8} {"RMSE":>8}')
    for h in HORIZONS:
        print(
            f't+{h:3d}s'
            f'{out_df[f"ssim_t{h}"].mean():8.4f}  '
            f'{out_df[f"mae_t{h}"].mean():8.2f}  '
            f'{out_df[f"rmse_t{h}"].mean():8.2f}'
        )

if __name__ == '__main__':
    main()

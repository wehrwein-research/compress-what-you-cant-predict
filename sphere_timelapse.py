#!/usr/bin/env python3
"""Render a 60s timelapse from a sphere prior checkpoint.

Sweeps a year-long range of timestamps through the prior + decoder and writes
the decoded frames to an mp4. Timestamps are seconds since the dataset epoch
(2020-01-01 UTC, see preprocessing/configs/rane_52wks.toml).

Usage:
    uv run sphere_timelapse.py --checkpoint path/to/model_state_dict.pth \
                               --config path/to/model_config.toml
"""

import argparse
from datetime import datetime

import cv2
import toml
import torch
from tqdm import tqdm

from models.sphere import SpherePriorTrainer

DATASET_EPOCH = datetime(2020, 1, 1)
RANE_TRAIN_START = datetime(2021, 6, 30, 16, 0, 0)
ONE_YEAR = 31_536_000


def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='path to model_state_dict.pth')
    p.add_argument('--config', required=True, help='path to model_config.toml')
    p.add_argument('--output', default='timelapse.mp4')
    p.add_argument('--duration', type=float, default=60.0, help='video length, seconds')
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--start', default=RANE_TRAIN_START.isoformat(), help='ISO datetime of first frame')
    p.add_argument('--span_seconds', type=int, default=ONE_YEAR, help='wallclock seconds to sweep')
    p.add_argument('--batch_size', type=int, default=16)
    args = p.parse_args()

    device = pick_device()
    config = toml.load(args.config)
    model = SpherePriorTrainer.from_config(config).to(device).eval()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'loaded {sum(p.numel() for p in model.parameters()):,} params on {device}')
    if missing:
        print(f'  missing {len(missing)} keys (e.g. {missing[:3]})')
    if unexpected:
        print(f'  unexpected {len(unexpected)} keys (e.g. {unexpected[:3]})')

    start_offset = int((datetime.fromisoformat(args.start) - DATASET_EPOCH).total_seconds())
    n_frames = int(round(args.duration * args.fps))
    times = torch.linspace(start_offset, start_offset + args.span_seconds, n_frames, device=device).long()

    h, w = config['vitae_tokenizer']['img_chw'][1:]
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (w, h))
    assert writer.isOpened(), f'failed to open {args.output} for writing'

    for i in tqdm(range(0, n_frames, args.batch_size), desc='rendering'):
        batch = times[i : i + args.batch_size]
        imgs = model.prior_only(batch)
        imgs = ((imgs + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
        for img in imgs:
            writer.write(cv2.cvtColor(img.transpose(1, 2, 0), cv2.COLOR_RGB2BGR))
    writer.release()
    print(f'wrote {n_frames} frames to {args.output}')


if __name__ == '__main__':
    main()

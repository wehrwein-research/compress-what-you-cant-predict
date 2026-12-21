#!/usr/bin/env python3
"""Real vs prior-generated frame pairs, one daytime example per dataset.

Picks the brightest clip in a split (a daytime proxy), reads one real frame from
it, and generates the prior's prediction at that same timestamp. Writes the two
images plus a side-by-side pair and a metadata json.

    uv run evaluation/dataset_photos.py --dataset bridge_52wks \
        -a bridge_sphere_prior_v2_20260526T114241:latest -o results/dataset-photos
"""

import os
import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import toml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.sphere import SpherePriorTrainer
from training.checkpoints import resolve_checkpoint

TIMESCALE_DATA = Path(os.environ.get('TIMESCALE_DATA', 'data/timescale'))
DATASET_EPOCH = datetime(2020, 1, 1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def resolve_dataset(dataset):
    p = Path(dataset)
    return p if p.is_dir() else TIMESCALE_DATA / dataset


def clip_dirs(split_dir):
    clips = sorted((d for d in split_dir.iterdir() if d.is_dir()), key=lambda d: int(d.name))
    assert clips, f'no clips in {split_dir}'
    return clips


def read_frame(clip_dir, idx, W=256, H=256):
    jpegs = sorted(Path(clip_dir).glob('*.jpeg'), key=lambda p: int(p.stem))
    assert jpegs, f'no jpegs in {clip_dir}'
    bgr = cv2.imread(str(jpegs[min(idx, len(jpegs) - 1)]))
    return cv2.resize(bgr, (W, H))


def pick_daytime_clip(clips, frame_idx, hour_lo, hour_hi):
    """Brightest clip whose local-ish hour falls in [hour_lo, hour_hi)."""
    candidates = []
    for c in clips:
        hour = (DATASET_EPOCH + timedelta(seconds=int(c.name))).hour
        if hour_lo <= hour < hour_hi:
            candidates.append(c)
    if not candidates:
        candidates = clips
    scored = [(cv2.cvtColor(read_frame(c, frame_idx), cv2.COLOR_BGR2GRAY).mean(), c) for c in candidates]
    scored.sort(reverse=True, key=lambda s: s[0])
    return scored[0][1], scored[0][0]


def load_model(artifact):
    checkpoint, config_path = resolve_checkpoint(artifact)
    config = toml.load(config_path)
    model = SpherePriorTrainer.from_config(config).to(device).eval()
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt.get('model', ckpt), strict=False)
    return model


def generate(model, t_seconds):
    t = torch.tensor([t_seconds], device=device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        img = model.prior_only(t)[0]
    rgb = ((img.float() + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy().transpose(1, 2, 0)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--artifact', '-a', required=True)
    p.add_argument('--split', default='test_within')
    p.add_argument('--output', '-o', default='results/dataset-photos', type=Path)
    p.add_argument('--frame', type=int, default=0, help='frame index within the clip')
    p.add_argument('--fps', type=float, default=30.0)
    p.add_argument('--clip', default=None, help='force a clip name (seconds offset)')
    p.add_argument('--hour_lo', type=int, default=9)
    p.add_argument('--hour_hi', type=int, default=17)
    args = p.parse_args()
    torch.manual_seed(42)

    split_dir = resolve_dataset(args.dataset) / args.split
    clips = clip_dirs(split_dir)
    if args.clip:
        clip = split_dir / args.clip
        brightness = cv2.cvtColor(read_frame(clip, args.frame), cv2.COLOR_BGR2GRAY).mean()
    else:
        clip, brightness = pick_daytime_clip(clips, args.frame, args.hour_lo, args.hour_hi)

    t_seconds = float(clip.name) + args.frame / args.fps
    stamp = DATASET_EPOCH + timedelta(seconds=t_seconds)
    print(f'{args.dataset}: clip {clip.name} frame {args.frame} -> {stamp} (mean luma {brightness:.1f})')

    real = read_frame(clip, args.frame)
    model = load_model(args.artifact)
    gen = generate(model, t_seconds)

    psnr = 10 * np.log10(255.0**2 / max(((real.astype(np.float64) - gen) ** 2).mean(), 1e-9))
    print(f'  prior PSNR vs real: {psnr:.2f} dB')

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f'{args.dataset}_real.png'), real)
    cv2.imwrite(str(out / f'{args.dataset}_gen.png'), gen)
    cv2.imwrite(str(out / f'{args.dataset}_pair.png'), np.hstack([real, gen]))
    (out / f'{args.dataset}_meta.json').write_text(
        json.dumps(
            {
                'dataset': args.dataset,
                'split': args.split,
                'artifact': args.artifact,
                'clip': clip.name,
                'frame': args.frame,
                't_seconds': t_seconds,
                'datetime': stamp.isoformat(),
                'mean_luma': round(float(brightness), 2),
                'psnr': round(float(psnr), 2),
            },
            indent=2,
        )
        + '\n'
    )
    print(f'  wrote {out}/{args.dataset}_{{real,gen,pair}}.png')


if __name__ == '__main__':
    main()

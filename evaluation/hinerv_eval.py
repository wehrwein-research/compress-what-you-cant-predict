#!/usr/bin/env python3
"""Baseline-comparable metrics for saved per-clip HiNeRV runs.

Loads every clip checkpoint saved by the hinerv experiment, quantizes the
weights (the honest coded rate), decodes the whole clip, and scores it with the
same pipeline as the codec baselines (YUV-weighted PSNR, luma SSIM/MS-SSIM,
optional VMAF). Each run (= one channel width) becomes one RD point; all runs
land in a single plot_rd result JSON.

    uv run evaluation/hinerv_eval.py --dataset rane_52wks --split test_within \
        --runs rane52_hinerv_c64_<ts> rane52_hinerv_c128_<ts> --vmaf
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (
    CLUSTER_FFMPEG,
    MetricAccumulator,
    _resolve_dataset,
    clip_metrics,
    compute_vmaf,
    device,
    read_clip,
    resolve_output,
    write_results,
)
from models.hinerv import HiNeRV, quantize


def decode_rgb(model, lo, hi):
    """Decode frames [lo, hi) as (n, H, W, 3) uint8 RGB, matching read_clip."""
    idx = torch.arange(lo, hi, device=device)
    with torch.no_grad():
        recon = model(frame_idx=idx)[0]
    return (recon.clamp(0, 1) * 255).round().byte().permute(1, 2, 3, 0).cpu().numpy()


def eval_ckpt(ckpt_path, clip_dir, args, work_dir):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    t, h, w = ckpt['thw']
    model = HiNeRV.from_config({'hinerv': ckpt['hinerv']}, t, h, w)
    state, bits = quantize(ckpt['model'], args.quant_bits)
    model.load_state_dict(state)
    model = model.to(device).eval()

    orig = read_clip(clip_dir)[:t]
    assert orig.shape[0] == t, f'{clip_dir}: {orig.shape[0]} frames, expected {t}'
    oh, ow = orig.shape[1:3]
    top, left = (oh - h) // 2, (ow - w) // 2
    orig = orig[:, top : top + h, left : left + w]

    acc = MetricAccumulator(args.metric_batch_size)
    chunks = []
    for lo in range(0, t, args.decode_batch):
        recon = decode_rgb(model, lo, min(lo + args.decode_batch, t))
        for j in range(recon.shape[0]):
            acc.add(recon[j], orig[lo + j])
        if args.vmaf:
            chunks.append(recon)
    metrics = acc.compute()
    if args.vmaf:
        vmaf = compute_vmaf(CLUSTER_FFMPEG, orig, np.concatenate(chunks), work_dir)
        metrics['vmaf'] = round(vmaf, 4)
    return clip_metrics(bits / (t * h * w), metrics, t, bits / 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', nargs='+', required=True, help='run names under $CHECKPOINT_LOCATION')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--split', default='test_within')
    ap.add_argument('--quant_bits', type=int, default=6)
    ap.add_argument('--decode_batch', type=int, default=32)
    ap.add_argument('--metric_batch_size', type=int, default=256)
    ap.add_argument('--vmaf', action='store_true')
    ap.add_argument('--output', '-o', default=None)
    args = ap.parse_args()

    ckpt_root = Path(os.environ['CHECKPOINT_LOCATION'])
    split_dir = _resolve_dataset(args.dataset) / args.split
    work_dir = Path(tempfile.mkdtemp(prefix='hinerv_eval_'))
    points = []
    for run in args.runs:
        ckpts = sorted((ckpt_root / run / 'clips').glob('*.pth'), key=lambda p: int(p.stem))
        assert ckpts, f'no checkpoints under {ckpt_root / run}/clips'
        channels = torch.load(ckpts[0], map_location='cpu', weights_only=True)['hinerv']['channels']
        clips = {}
        for ck in tqdm(ckpts, desc=f'{run} (c{channels})'):
            clips[ck.stem] = eval_ckpt(ck, split_dir / ck.stem, args, work_dir)
        points.append({'config': {'channels': channels}, 'clips': clips})
        avg = lambda k: sum(c[k] for c in clips.values()) / len(clips)  # noqa: E731
        print(
            f'  c{channels}: {avg("psnr"):.2f} dB @ {avg("bpp"):.4f} bpp'
            f'  ssim={avg("ssim"):.4f}  msssim={avg("msssim"):.4f}'
        )
    out = args.output or resolve_output(args, 'hinerv')
    write_results(out, 'hinerv', Path(args.dataset).name, args.split, points)


if __name__ == '__main__':
    main()

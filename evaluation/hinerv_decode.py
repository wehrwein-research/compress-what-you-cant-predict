"""Decode frames from a saved per-clip HiNeRV checkpoint (CPU-friendly).

Verifies a trained model end-to-end: rebuilds HiNeRV from the checkpoint's own
config, decodes the requested frames, and writes them as PNGs. With --clip_dir
it also writes original|recon side-by-sides and prints per-frame PSNR.

Usage:
    uv run evaluation/hinerv_decode.py --ckpt <.../clips/<ts>.pth> \
        [--frames 0,500,999] [--clip_dir <dataset>/test_within/<ts>] [--out recon/]
"""

import argparse
import math
import sys
from pathlib import Path

import torch
from torchvision.io import read_image, write_png

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.hinerv import HiNeRV, quantize
from training.experiments.hinerv import crop_to_multiple


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--frames', default='0,500,999', help='comma-separated frame indices')
    p.add_argument('--clip_dir', default=None, help='original clip dir for comparison')
    p.add_argument('--quant_bits', type=int, default=0, help='quantize weights before decoding (0 = off)')
    p.add_argument('--out', default='recon')
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    t, h, w = ckpt['thw']
    model = HiNeRV.from_config({'hinerv': ckpt['hinerv']}, t, h, w)
    state = ckpt['model']
    if args.quant_bits:
        state, bits = quantize(state, args.quant_bits)
        print(f'quantized to {args.quant_bits} bits: {bits / (t * h * w):.4f} bpp')
    model.load_state_dict(state)
    model.eval()
    print(f'clip ts={ckpt["ts"]}  (t={t}, {h}x{w})  {sum(p.numel() for p in model.parameters()):,} params')

    idx = torch.tensor([int(i) for i in args.frames.split(',')])
    assert (idx < t).all(), f'frame indices must be < {t}'
    with torch.no_grad():
        recon = model(frame_idx=idx)  # (1, 3, len(idx), h, w) in [0, 1]

    scales = [tuple(s) for s in ckpt['hinerv']['scales']]
    sh, sw = math.prod(s[0] for s in scales), math.prod(s[1] for s in scales)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for j, fi in enumerate(idx.tolist()):
        img = (recon[0, :, j].clamp(0, 1) * 255).round().byte()
        if args.clip_dir:
            orig = crop_to_multiple(read_image(str(Path(args.clip_dir) / f'{fi}.jpeg')), sh, sw)
            mse = (orig.float() / 255 - recon[0, :, j]).square().mean().item()
            print(f'frame {fi}: psnr={-10 * math.log10(max(mse, 1e-10)):.2f} dB')
            img = torch.cat([orig, img], dim=-1)
        write_png(img, str(out / f'{fi}.png'))
    print(f'wrote {len(idx)} frames to {out}/')


if __name__ == '__main__':
    main()

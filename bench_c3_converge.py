"""Measure how many optimization steps a single GoP actually needs.

Overfits one real GoP with the exact phase-1 schedule from compress_clip
(cosine LR + temp anneal), logging round-quantized PSNR/bpp along the way,
then reports where the curve plateaus — i.e. how many of the 10000 steps
actually buy quality.

    uv run bench_c3_converge.py                          # defaults to a madriver_52wks clip
    uv run bench_c3_converge.py --frames 64 --steps 10000
    uv run bench_c3_converge.py --gops 16 --frames 64 --steps 4000   # whole clip, batched
    uv run bench_c3_converge.py --clip_idx 3 --data_dir data/timescale/<dataset>/test_within

The b GoPs are spaced evenly across the clip (last window flush to the end), so
any --gops works: >= ceil(clip_len/frames) fully covers it (windows overlap),
fewer leaves gaps. No padding — every GoP is --frames real frames.

Note: LR/temp anneal is cosine over --steps, so the knee is reported for
this horizon. Re-run with a shorter --steps to confirm a tighter schedule
reaches the same quality faster.
"""

import argparse
import math
import tomllib

import torch

from models.c3 import C3
from my_datasets.clip_dataset import ClipDataset
from training.common import get_amp_context


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config_file', default='training/configs/c3.toml')
    p.add_argument(
        '--data_dir',
        default='data/timescale/madriver_52wks/test_within',
        help='a test_within directory',
    )
    p.add_argument('--clip_idx', type=int, default=0)
    p.add_argument('--frames', type=int, default=64, help='frames per GoP')
    p.add_argument('--gops', type=int, default=1, help='GoPs from the clip, batched into one fit')
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--log_every', type=int, default=100)
    args = p.parse_args()

    assert torch.cuda.is_available(), 'needs a GPU'
    device = torch.device('cuda')
    with open(args.config_file, 'rb') as f:
        config = tomllib.load(f)
    ctx, scaler, amp_dtype = get_amp_context(config)

    images, ts = ClipDataset(args.data_dir)[args.clip_idx]  # (T, C, H, W) uint8
    b, t = args.gops, args.frames
    n = images.shape[0]
    assert t <= n, f'GoP of {t} frames exceeds clip length {n}'
    # Space b GoPs evenly across the clip, last window flush to the end, so every
    # GoP is t *real* frames (no padding to mask) and the whole clip is covered.
    # b*t > n just means neighbouring GoPs overlap a little; b*t < n leaves gaps.
    stride = (n - t) / max(b - 1, 1)
    starts = [round(i * stride) for i in range(b)]
    target = torch.stack([images[s : s + t] for s in starts])  # (b, t, C, H, W)
    target = target.to(device, torch.float32).permute(0, 2, 1, 3, 4).contiguous() / 255.0
    _, _, _, h, w = target.shape
    print(f'gpu={torch.cuda.get_device_name()}  amp={amp_dtype}')
    print(f'clip {args.clip_idx} (ts={ts})  target=({b},3,{t},{h},{w})  starts {starts[0]}..{starts[-1]}')

    model = C3.from_config(config, t, h, w, b).to(device)
    rd_w = config['hp']['rd_weight']
    clip_norm = config['hp']['grad_clip']
    lr1 = config['phase1']['lr']
    t0, t1 = config['phase1']['temp_start'], config['phase1']['temp_end']
    opt = torch.optim.Adam(model.parameters(), lr=lr1)

    n = args.steps
    history = []
    for step in range(n):
        frac = step / max(n - 1, 1)
        cos = 0.5 * (1 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg['lr'] = lr1 * cos
        temp = t1 + (t0 - t1) * cos

        opt.zero_grad()
        with ctx:
            _, mse, bpp = model(target, 'noise', temp)
            loss = mse + rd_w * bpp
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(opt)
        scaler.update()

        if step % args.log_every == 0 or step == n - 1:
            with torch.no_grad(), ctx:
                _, mse_r, bpp_r = model(target, 'round')
            psnr = -10 * math.log10(max(mse_r.item(), 1e-10))
            rd_loss = mse_r.item() + rd_w * bpp_r.item()
            history.append((step, psnr, bpp_r.item(), rd_loss))
            print(f'  step {step:6d}  psnr={psnr:6.2f} dB  bpp={bpp_r.item():.4f}  rd_loss={rd_loss:.3e}')

    # convergence is judged on the RD loss (the actual objective), not PSNR:
    # PSNR plateaus early while bpp keeps falling, so PSNR alone reads as
    # "converged" long before the rate term has settled. Reference = best loss.
    best = min(rd for *_, rd in history)
    final_psnr = history[-1][1]
    print(f'\n--- convergence (best RD loss = {best:.3e}, final PSNR = {final_psnr:.2f} dB) ---')
    for tol in (0.05, 0.02, 0.01):
        hit = next((s for s, _, _, rd in history if rd <= best * (1 + tol)), n)
        print(f'  within {100 * tol:.0f}% of best RD loss by step {hit:6d}  ({100 * hit / n:.0f}% of budget)')


if __name__ == '__main__':
    main()

"""C3 phase-1 learning-rate sweep.

For each candidate LR, overfit a batched set of GoPs from each of several clips
at a fixed step budget, then report final round-quantized RD loss / PSNR / bpp
(averaged over clips). Tells us which LR converges best at, e.g., 5k steps —
the lever that bends the quality/compute Pareto.

Trials run sequentially on one GPU. Config drives everything via [sweep]:

    ./dispatch.sh --h100 -g 1 -c 8 c3_lr_sweep --config_file training/configs/c3_lr_sweep.toml

Split the [sweep].lrs list across several dispatched jobs to parallelize.
"""

import math
import time

import torch

from models.c3 import C3
from my_datasets.clip_dataset import ClipDataset
from training.common import get_amp_context, setup_run
from training.logger import DebugLogger, WandbLogger


def run(program_args, config):
    setup_run(program_args, config)
    main(program_args, config)


def build_target(images, b, t, device):
    """Tile b evenly-spaced GoPs of t real frames from one clip -> (b, C, t, H, W)."""
    n = images.shape[0]
    assert t <= n, f'GoP of {t} frames exceeds clip length {n}'
    stride = (n - t) / max(b - 1, 1)
    starts = [round(i * stride) for i in range(b)]
    x = torch.stack([images[s : s + t] for s in starts])  # (b, t, C, H, W)
    return x.to(device, torch.float32).permute(0, 2, 1, 3, 4).contiguous() / 255.0


def fit(target, config, lr, steps, log_every, device, ctx, scaler, b, seed, tag):
    """One phase-1 fit (cosine LR + temp anneal) at peak LR. Returns final metrics.

    Seed is fixed per clip so every LR trial on a clip starts from identical init
    and replays the same quantization noise -- the only variable across LRs is lr.
    """
    torch.manual_seed(seed)
    _, _, t, h, w = target.shape
    model = C3.from_config(config, t, h, w, b).to(device)
    rd_w = config['hp']['rd_weight']
    clip_norm = config['hp']['grad_clip']
    t0, t1 = config['phase1']['temp_start'], config['phase1']['temp_end']
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    psnr = bpp = rd = float('nan')
    for step in range(steps):
        frac = step / max(steps - 1, 1)
        cos = 0.5 * (1 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg['lr'] = lr * cos
        temp = t1 + (t0 - t1) * cos

        opt.zero_grad()
        with ctx:
            _, mse, bpp_train = model(target, 'noise', temp)
            loss = mse + rd_w * bpp_train
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(opt)
        scaler.update()

        if log_every and (step % log_every == 0 or step == steps - 1):
            with torch.no_grad(), ctx:
                _, mse_r, bpp_r = model(target, 'round')
            psnr = -10 * math.log10(max(mse_r.item(), 1e-10))
            bpp, rd = bpp_r.item(), mse_r.item() + rd_w * bpp_r.item()
            print(f'    {tag} step {step:5d}  psnr={psnr:6.2f}  bpp={bpp:.4f}  rd_loss={rd:.3e}', flush=True)

    return {'psnr': psnr, 'bpp': bpp, 'rd_loss': rd}


def main(program_args, config):
    import training.common as tc

    s = config['sweep']
    lrs, clip_idxs = s['lrs'], s['clip_idxs']
    b, t, steps = s['gops'], s['frames'], s['steps']
    log_every = s.get('log_every', 1000)

    ctx, scaler, amp_dtype = get_amp_context(config)
    Logger = DebugLogger if program_args.offline else WandbLogger
    logger = Logger(project='c3-lr-sweep', name=program_args.name, config=config, device=tc.device)
    print(f'device={tc.device}  amp={amp_dtype}  {len(lrs)} LRs x {len(clip_idxs)} clips @ {steps} steps')

    ds = ClipDataset(config['data']['dir'])
    targets = [(idx, build_target(ds[idx][0], b, t, tc.device)) for idx in clip_idxs]

    results = {}
    for lr in lrs:
        per_clip = []
        for idx, target in targets:
            t0 = time.monotonic()
            tag = f'lr={lr:.1e} clip={idx}'
            r = fit(target, config, lr, steps, log_every, tc.device, ctx, scaler, b, idx, tag)
            mins = (time.monotonic() - t0) / 60
            per_clip.append(r)
            logger.log('trial', {'lr': lr, 'clip': idx, **r})
            print(f'  DONE lr={lr:.2e} clip={idx}  rd_loss={r["rd_loss"]:.3e}  ({mins:.0f} min)', flush=True)
        results[lr] = per_clip

    rows = []
    for lr in lrs:
        rd = [r['rd_loss'] for r in results[lr]]
        ps = [r['psnr'] for r in results[lr]]
        bp = [r['bpp'] for r in results[lr]]
        rows.append((sum(rd) / len(rd), lr, sum(ps) / len(ps), sum(bp) / len(bp)))
    rows.sort()

    print('\n=== LR sweep summary (mean over clips, best first) ===')
    for mean_rd, lr, mp, mb in rows:
        print(f'  lr={lr:.2e}  rd_loss={mean_rd:.3e}  psnr={mp:6.2f} dB  bpp={mb:.4f}')
    best_rd, best_lr, _, _ = rows[0]
    print(f'\nbest lr = {best_lr:.2e}  (mean rd_loss = {best_rd:.3e})')
    logger.log('summary', {'best_lr': best_lr, 'best_rd_loss': best_rd})

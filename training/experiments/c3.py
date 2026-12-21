"""C3 per-clip video compression experiment.

Iterates over video clips from a dataset, overfitting a fresh C3 model
to each clip. Reports per-clip and aggregate rate-distortion metrics.

Usage:
    uv run driver.py c3 --config_file training/configs/c3.toml --offline

Set [data] dir in the config to a test_within directory:
    data/timescale/<dataset>/test_within/
"""

import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import torch
from tqdm import tqdm
from torchvision.utils import make_grid

from evaluation.common import CLUSTER_FFMPEG, TIMESCALE_RESULTS, MetricAccumulator, compute_vmaf
from models.c3 import C3
from my_datasets.clip_dataset import create_dataloader
from training.common import get_amp_context, setup_run
from training.logger import DebugLogger, WandbLogger

# VMAF needs an ffmpeg built with libvmaf; skip it gracefully when absent (off-cluster).
FFMPEG = shutil.which(CLUSTER_FFMPEG)
if FFMPEG:
    # CLUSTER_FFMPEG is dynamically linked against libvvenc and libvmaf; put their
    # .so dirs on the loader path so compute_vmaf's subprocess can run it. The codec
    # eval jobs do the same in run_eval.sh; c3 runs via job.sh, so we set it here.
    _FFMPEG_LIBS = os.environ.get('FFMPEG_LIB_DIRS', '')
    os.environ['LD_LIBRARY_PATH'] = _FFMPEG_LIBS + ':' + os.environ.get('LD_LIBRARY_PATH', '')


def write_result(dataset, split, rd_weight, clips):
    """Stage this run's single RD point under c3_sweep/, keyed by rd_weight.

    A C3 run is a single rate point (one rd_weight); a curve is several runs at
    different rd_weights. Parallel sweep jobs must not share an output path, so
    each writes c3_sweep/<dataset>_<split>_c3_rd<w>.json. evaluation/c3_merge.py
    later collapses the staging files into the single <dataset>_<split>_c3.json
    that plot_rd.py discovers as one 'c3' curve. total_bpp already amortizes the
    shared network's weight cost over every GoP, so model_bytes stays 0.
    """
    point = {'config': {'rd_weight': rd_weight}, 'clips': clips}
    result = {'method': 'c3', 'dataset': dataset, 'test': split, 'model_bytes': 0, 'points': [point]}
    path = TIMESCALE_RESULTS / 'c3_sweep' / f'{dataset}_{split}_c3_rd{rd_weight}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved c3 results to {path}')


def run(program_args, config):
    setup_run(program_args, config)
    main(0, program_args, config)


def clip_to_gops(target, b, t):
    """Tile b evenly-spaced t-frame GoPs from a clip (1, C, T, H, W) -> (b, C, t, H, W).

    Windows are spaced across the clip with the last flush to the end, so every GoP
    is t real frames (no padding) and the whole clip is covered. GoP 0 starts at
    frame 0. b*t > T just means neighbours overlap; b*t < T leaves gaps.
    """
    n = target.shape[2]
    assert t <= n, f'GoP of {t} frames exceeds clip length {n}'
    stride = (n - t) / max(b - 1, 1)
    starts = [round(i * stride) for i in range(b)]
    return torch.cat([target[:, :, s : s + t] for s in starts], dim=0)


def _to_u8(frame):
    """(C, H, W) float in [0, 1] -> (H, W, C) uint8, as MetricAccumulator expects."""
    return (frame.permute(1, 2, 0) * 255).round().clamp(0, 255).byte().cpu().numpy()


def clip_metrics(recon, target):
    """psnr/ssim/msssim (+vmaf when ffmpeg is present) over recon vs target GoPs.

    Reuses the shared codec-eval stack so c3's numbers match the baselines exactly:
    PSNR is the 6:1:1 luma/chroma YUV average, SSIM/MS-SSIM are luma-only, and VMAF
    is scored by the same libvmaf ffmpeg the baselines use.
    """
    acc = MetricAccumulator()
    recon_frames, orig_frames = [], []
    b, _, t, _, _ = recon.shape
    for bi in range(b):
        for ti in range(t):
            r, o = _to_u8(recon[bi, :, ti]), _to_u8(target[bi, :, ti])
            acc.add(r, o)
            recon_frames.append(r)
            orig_frames.append(o)
    metrics = acc.compute()
    if FFMPEG and recon_frames:
        with tempfile.TemporaryDirectory(prefix='vmaf_') as tmp:
            metrics['vmaf'] = round(compute_vmaf(FFMPEG, orig_frames, recon_frames, Path(tmp)), 4)
    return metrics


def compress_clip(target, config, device, ctx, scaler):
    """Overfit a fresh C3 to one clip, fitting b GoPs under one shared network."""
    g = config.get('gop', {})
    b, frames = g.get('gops', 1), g.get('frames', target.shape[2])
    gops = clip_to_gops(target, b, frames)
    _, _, t, h, w = gops.shape
    model = C3.from_config(config, t, h, w, b).to(device)
    rd_w = config['hp']['rd_weight']
    clip_norm = config['hp']['grad_clip']

    # phase 1 — noise quantization, cosine LR + temp anneal
    n1 = config['hp']['phase1_steps']
    lr1 = config['phase1']['lr']
    t0, t1 = config['phase1']['temp_start'], config['phase1']['temp_end']
    opt = torch.optim.Adam(model.parameters(), lr=lr1)

    for step in range(n1):
        frac = step / max(n1 - 1, 1)
        cos = 0.5 * (1 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg['lr'] = lr1 * cos
        temp = t1 + (t0 - t1) * cos

        opt.zero_grad()
        with ctx:
            _, mse, bpp = model(gops, 'noise', temp)
            loss = mse + rd_w * bpp
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(opt)
        scaler.update()

    # phase 2 — STE refinement, adaptive LR decay on plateau
    lr2 = config['phase2']['lr']
    opt = torch.optim.Adam(model.parameters(), lr=lr2)
    best, wait = float('inf'), 0

    for step in range(config['hp']['phase2_steps']):
        opt.zero_grad()
        with ctx:
            _, mse, bpp = model(gops, 'ste', t1)
            loss = mse + rd_w * bpp
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(opt)
        scaler.update()

        val = loss.item()
        if val < best - 1e-7:
            best, wait = val, 0
        else:
            wait += 1
            if wait >= config['phase2']['patience']:
                lr2 *= config['phase2']['lr_decay']
                if lr2 < config['phase2']['min_lr']:
                    break
                for pg in opt.param_groups:
                    pg['lr'] = lr2
                wait = 0

    # final eval — hard rounding
    with torch.no_grad(), ctx:
        recon, mse, bpp = model(gops, 'round')
        # the synthesis+entropy network is sent once and shared across all b GoPs,
        # so its bit cost amortizes over b*n_pixels, not n_pixels.
        w_bpp = model.weight_rate() / (model.b * model.n_pixels)
    total_bpp = bpp + w_bpp
    metrics = clip_metrics(recon.float(), gops.float())
    n_latent = sum(p.numel() for p in model.latents.parameters())
    return {
        'recon': recon,
        'mse': mse.item(),
        'bpp': bpp.item(),
        'weight_bpp': w_bpp.item(),
        'total_bpp': total_bpp.item(),
        'n_frames': b * t,
        'n_latent_params': n_latent,
        **metrics,
    }


def main(rank, program_args, config):
    import training.common as tc

    LOG_RATE = config['hp']['logging_rate']
    IMG_RATE = config['hp']['img_logging_rate']
    N = config['hp']['num_clips']

    if not program_args.offline:
        logger = WandbLogger(
            project='c3-compression',
            name=program_args.name,
            config=config,
            device=tc.device,
        )
    else:
        logger = DebugLogger(
            project='c3-compression',
            name=program_args.name,
            config=config,
            device=tc.device,
        )

    ctx, scaler, amp_dtype = get_amp_context(config)
    print(f'device={tc.device}  amp={amp_dtype}')

    dataloader = create_dataloader(config['data']['dir'])
    psnrs, bpps = [], []
    clips_out = {}  # clip timestamp -> RD metrics, written as a plot_rd result at the end

    for i, (clip, _ts) in enumerate(tqdm(dataloader, total=N, desc='C3')):
        if i >= N:
            break
        # clip: (1, T, C, H, W) from DataLoader -> (1, C, T, H, W)
        x = clip.to(tc.device, dtype=torch.float32).permute(0, 2, 1, 3, 4) / 255.0

        r = compress_clip(x, config, tc.device, ctx, scaler)
        psnrs.append(r['psnr'])
        bpps.append(r['total_bpp'])
        clip_out = {
            'bpp': r['total_bpp'],
            'psnr': r['psnr'],
            'psnr_y': r['psnr_y'],
            'ssim': r['ssim'],
            'msssim': r['msssim'],
            'frames': r['n_frames'],
        }
        if 'vmaf' in r:
            clip_out['vmaf'] = r['vmaf']
        clips_out[str(int(_ts))] = clip_out

        logger.train_log(
            psnr=r['psnr'],
            bpp=r['bpp'],
            weight_bpp=r['weight_bpp'],
            total_bpp=r['total_bpp'],
            mse=r['mse'],
        )
        logger.iter()

        if (i + 1) % LOG_RATE == 0:
            logger.train_step()
            avg_p = sum(psnrs) / len(psnrs)
            avg_b = sum(bpps) / len(bpps)
            print(
                f'  [{i + 1}/{N}] PSNR={avg_p:.2f} dB  BPP={avg_b:.4f}'
                f'  (clip: {r["n_frames"]} frames,'
                f' {r["n_latent_params"]:,} latent params)'
            )

        if i % IMG_RATE == 0 and logger.is_primary:
            gt = r['recon'].shape[2]  # GoP length; GoP 0 aligns with clip frames 0..gt-1
            idxs = [0, gt // 2, gt - 1]
            # (3 frames, C, H, W) for orig and recon
            orig = x[0, :, idxs].permute(1, 0, 2, 3)
            pred = r['recon'][0, :, idxs].permute(1, 0, 2, 3)
            pairs = torch.cat([orig, pred], dim=-1)
            grid = make_grid(pairs, nrow=3, normalize=True, value_range=(0, 1))
            caption = f'clip {i} GoP0 (first/mid/last): {r["psnr"]:.1f} dB @ {r["total_bpp"]:.3f} bpp'
            logger.log_image('c3', grid, caption)

    avg_psnr = sum(psnrs) / len(psnrs)
    avg_bpp = sum(bpps) / len(bpps)
    logger.log(
        'summary',
        {'avg_psnr': avg_psnr, 'avg_bpp': avg_bpp, 'n': len(psnrs)},
    )
    print(f'\n=== C3 Video ({len(psnrs)} clips) ===')
    print(f'  PSNR: {avg_psnr:.2f} dB')
    print(f'  BPP:  {avg_bpp:.4f}')

    # c3 reads a <dataset>/<split>/ test_within dir directly, so recover both from the path
    data_dir = Path(config['data']['dir'])
    write_result(data_dir.parent.name, data_dir.name, config['hp']['rd_weight'], clips_out)

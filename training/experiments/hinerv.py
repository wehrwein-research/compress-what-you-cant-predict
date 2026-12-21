"""HiNeRV per-clip video representation experiment.

Iterates over video clips, overfitting a fresh HiNeRV to each clip with a pure
reconstruction loss (compression comes later from quantizing the weights, so
training has no rate term). Reports per-clip and aggregate PSNR / param-bpp.

Usage:
    uv run driver.py hinerv --config_file training/configs/hinerv.toml --offline

Set [data] dir in the config to a test_within directory:
    data/timescale/<dataset>/test_within/
"""

import math
import os
from pathlib import Path

import torch
from tqdm import tqdm
from torchvision.utils import make_grid

from models.hinerv import HiNeRV, qdq, quantize
from my_datasets.clip_dataset import create_dataloader
from training.common import get_amp_context, setup_run
from training.logger import DebugLogger, WandbLogger


def run(program_args, config):
    setup_run(program_args, config)
    main(0, program_args, config)


def crop_to_multiple(x, mh, mw):
    """Center-crop the H, W of (1, C, T, H, W) to multiples of (mh, mw)."""
    h, w = x.shape[-2:]
    nh, nw = h - h % mh, w - w % mw
    top, left = (h - nh) // 2, (w - nw) // 2
    return x[..., top : top + nh, left : left + nw]


def eval_clip(model, target, fb, ctx, keep=()):
    """Streamed full-clip MSE in `fb`-frame chunks, never materializing the full
    reconstruction. Returns (mse, previews) where previews maps each frame index
    in `keep` to an original|recon side-by-side."""
    t = target.shape[2]
    sse, previews = 0.0, {}
    with torch.no_grad(), ctx:
        for lo in range(0, t, fb):
            idx = torch.arange(lo, min(lo + fb, t), device=target.device)
            recon, _ = model(target[:, :, idx], frame_idx=idx)
            sse += (recon.float() - target[:, :, idx]).square().sum().item()
            for j, fi in enumerate(idx.tolist()):
                if fi in keep:
                    previews[fi] = torch.cat([target[0, :, fi], recon[0, :, j].float()], dim=-1)
    return sse / target.numel(), previews


def psnr(mse):
    return -10 * math.log10(max(mse, 1e-10))


def compress_clip(target, config, device, ctx, scaler):
    """Overfit a fresh HiNeRV to one clip and return its reconstruction metrics.

    Trains on `frame_batch` randomly sampled frames per step (the whole clip at
    once doesn't fit in memory), then runs a Quant-Noise fine-tune (HiNeRV's
    QAT: each step a random `quant_noise` fraction of every tensor sees its
    `quant_bits`-quantized value in the forward pass and gets no gradient — no
    STE — so the remaining fp entries learn to absorb the quantization error).
    Reports two RD points: fp weights at the `bits_per_param` proxy rate, and
    quantized weights at their empirical entropy rate (psnr_q / bpp_q — the
    honest codec numbers)."""
    scales = [tuple(s) for s in config['hinerv']['scales']]
    sh, sw = math.prod(s[0] for s in scales), math.prod(s[1] for s in scales)

    target = target[:, :, : config['hp']['frames']]
    target = crop_to_multiple(target, sh, sw)
    _, _, t, h, w = target.shape

    model = HiNeRV.from_config(config, t, h, w).to(device)
    hp = config['hp']
    lr, fb = hp['lr'], hp['frame_batch']
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def train(steps, lr0, noise=0.0):
        for step in range(steps):
            frac = step / max(steps - 1, 1)
            for pg in opt.param_groups:
                pg['lr'] = lr0 * 0.5 * (1 + math.cos(math.pi * frac))

            stash = []
            if noise:
                for w_ in model.parameters():
                    mask = torch.rand_like(w_) < noise
                    stash.append((w_, w_.data, mask))
                    w_.data = torch.where(mask, qdq(w_.data, hp['quant_bits'])[0], w_.data)

            idx = torch.randint(0, t, (fb,), device=device)
            opt.zero_grad()
            with ctx:
                _, mse = model(target[:, :, idx], frame_idx=idx)
            scaler.scale(mse).backward()
            scaler.unscale_(opt)
            for w_, fp, mask in stash:
                w_.data = fp
                w_.grad[mask] = 0
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp['grad_clip'])
            scaler.step(opt)
            scaler.update()

    train(hp['steps'], lr)
    train(hp['qat_steps'], 0.1 * lr, hp['quant_noise'])

    state = {k: v.cpu() for k, v in model.state_dict().items()}
    mse, _ = eval_clip(model, target, fb, ctx)

    qstate, qbits = quantize(model.state_dict(), hp['quant_bits'])
    model.load_state_dict(qstate)
    keep = (0, t // 2, t - 1)
    mse_q, previews = eval_clip(model, target, fb, ctx, keep)

    return {
        'previews': [previews[fi].cpu() for fi in keep],
        'state': state,
        'thw': (t, h, w),
        'mse': mse,
        'psnr': psnr(mse),
        'bpp': model.param_bpp(hp['bits_per_param']),
        'psnr_q': psnr(mse_q),
        'bpp_q': qbits / (t * h * w),
        'n_frames': t,
        'n_params': sum(p.numel() for p in model.parameters()),
    }


def main(rank, program_args, config):
    import training.common as tc

    LOG_RATE = config['hp']['logging_rate']
    IMG_RATE = config['hp']['img_logging_rate']
    N = config['hp']['num_clips']

    Logger = DebugLogger if program_args.offline else WandbLogger
    logger = Logger(
        project='hinerv-compression',
        name=program_args.name,
        config=config,
        device=tc.device,
    )

    ctx, scaler, amp_dtype = get_amp_context(config)
    print(f'device={tc.device}  amp={amp_dtype}')

    ckpt_dir = None
    if os.environ.get('CHECKPOINT_LOCATION'):
        ckpt_dir = Path(os.environ['CHECKPOINT_LOCATION']) / program_args.name / 'clips'
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataloader = create_dataloader(config['data']['dir'])
    psnrs, bpps, psnrs_q, bpps_q = [], [], [], []

    for i, (clip, ts) in enumerate(tqdm(dataloader, total=N, desc='HiNeRV')):
        if i >= N:
            break
        # clip: (1, T, C, H, W) from DataLoader -> (1, C, T, H, W)
        x = clip.to(tc.device, dtype=torch.float32).permute(0, 2, 1, 3, 4) / 255.0

        r = compress_clip(x, config, tc.device, ctx, scaler)
        psnrs.append(r['psnr'])
        bpps.append(r['bpp'])
        psnrs_q.append(r['psnr_q'])
        bpps_q.append(r['bpp_q'])

        if ckpt_dir is not None:
            ckpt = {'ts': int(ts), 'thw': r['thw'], 'hinerv': config['hinerv'], 'model': r['state']}
            torch.save(ckpt, ckpt_dir / f'{int(ts)}.pth')

        logger.train_log(psnr=r['psnr'], bpp=r['bpp'], mse=r['mse'], psnr_q=r['psnr_q'], bpp_q=r['bpp_q'])
        logger.iter()

        if (i + 1) % LOG_RATE == 0:
            logger.train_step()
            avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
            print(
                f'  [{i + 1}/{N}] PSNR={avg(psnrs):.2f} dB  BPP={avg(bpps):.4f}'
                f'  |  quant: PSNR={avg(psnrs_q):.2f} dB  BPP={avg(bpps_q):.4f}'
                f'  (clip: {r["n_frames"]} frames, {r["n_params"]:,} params)'
            )

        if i % IMG_RATE == 0 and logger.is_primary:
            grid = make_grid(r['previews'], nrow=3, normalize=True, value_range=(0, 1))
            caption = f'clip {i} (first/mid/last, quantized): {r["psnr_q"]:.1f} dB @ {r["bpp_q"]:.3f} bpp'
            logger.log_image('hinerv', grid, caption)

    avg = lambda xs: sum(xs) / len(xs)  # noqa: E731
    logger.log(
        'summary',
        {
            'avg_psnr': avg(psnrs),
            'avg_bpp': avg(bpps),
            'avg_psnr_q': avg(psnrs_q),
            'avg_bpp_q': avg(bpps_q),
            'n': len(psnrs),
        },
    )
    print(f'\n=== HiNeRV Video ({len(psnrs)} clips) ===')
    print(f'  PSNR: {avg(psnrs):.2f} dB   BPP: {avg(bpps):.4f}   (fp, {config["hp"]["bits_per_param"]}-bit proxy)')
    print(f'  PSNR: {avg(psnrs_q):.2f} dB   BPP: {avg(bpps_q):.4f}   ({config["hp"]["quant_bits"]}-bit + entropy)')

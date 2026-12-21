"""Benchmark a single C3 per-clip training step.

Isolates the model step (synthetic input, no dataloader) to measure the
real per-step cost and where it goes, then extrapolates to the full run.

    uv run bench_c3.py                          # defaults: 1000x256x256, c3.toml
    uv run bench_c3.py --frames 64              # try a smaller GoP
    uv run bench_c3.py --frames 64 --gops 16    # 16 GoPs batched per step
    uv run bench_c3.py --compile                # measure torch.compile speedup
    uv run bench_c3.py --steps 30 --warmup 5
"""

import argparse
import math
import tomllib

import torch

from models.c3 import C3
from training.common import get_amp_context


def cuda_time(fn, iters):
    """Median ms per call of fn, timed with CUDA events."""
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config_file', default='training/configs/c3.toml')
    p.add_argument('--frames', type=int, default=1000, help='frames per GoP')
    p.add_argument('--gops', type=int, default=1, help='GoPs batched per step')
    p.add_argument('--height', type=int, default=256)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--clip_frames', type=int, default=1000, help='frames per clip, for extrapolation')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--compile', action='store_true')
    args = p.parse_args()

    assert torch.cuda.is_available(), 'benchmark needs a GPU'
    device = torch.device('cuda')
    with open(args.config_file, 'rb') as f:
        config = tomllib.load(f)

    t, h, w, b = args.frames, args.height, args.width, args.gops
    ctx, scaler, amp_dtype = get_amp_context(config)
    print(f'gpu={torch.cuda.get_device_name()}  amp={amp_dtype}')
    print(f'target=({b},3,{t},{h},{w})  {b * 3 * t * h * w / 1e6:.0f}M target elems')

    target = torch.rand(b, 3, t, h, w, device=device)
    model = C3.from_config(config, t, h, w, b).to(device)
    if args.compile:
        model = torch.compile(model)
    opt = torch.optim.Adam(model.parameters(), lr=config['phase1']['lr'])
    rd_w = config['hp']['rd_weight']
    clip_norm = config['hp']['grad_clip']

    def full_step():
        opt.zero_grad()
        with ctx:
            _, mse, bpp = model(target, 'noise', 0.1)
            loss = mse + rd_w * bpp
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(opt)
        scaler.update()

    for _ in range(args.warmup):
        full_step()

    torch.cuda.reset_peak_memory_stats()
    step_ms = cuda_time(full_step, args.steps)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    # component breakdown (forward only, no_grad) to see where time goes
    def time_latents():
        with torch.no_grad(), ctx:
            model.latents(t, h, w, 'noise', 0.1)

    def time_synthesis():
        with torch.no_grad(), ctx:
            stacked, _ = model.latents(t, h, w, 'noise', 0.1)
            model.synthesis(stacked)

    def time_entropy():
        with torch.no_grad(), ctx:
            _, q = model.latents(t, h, w, 'noise', 0.1)
            sum(e(g) for e, g in zip(model.entropy, q))

    fwd_ms = cuda_time(lambda: time_synthesis(), args.steps)
    lat_ms = cuda_time(lambda: time_latents(), args.steps)
    ent_ms = cuda_time(lambda: time_entropy(), args.steps)

    n1 = config['hp']['phase1_steps']
    n2 = config['hp']['phase2_steps']
    n_clips = config['hp']['num_clips']
    n_steps = n1 + n2

    # honest accounting: a B-GoP step covers B*t frame-instances. To compress every
    # clip fully we must fit ceil(clip_frames/t) GoPs per clip, B at a time.
    gops_per_clip = math.ceil(args.clip_frames / t)
    total_gops = n_clips * gops_per_clip
    batched_fits = total_gops / b
    total_steps = batched_fits * n_steps
    total_hours = total_steps * step_ms / 1000 / 3600
    per_frame_ms = step_ms / (b * t)

    print(f'\n--- per-step (median of {args.steps}) ---')
    print(f'  full train step (fwd+bwd+opt): {step_ms:8.1f} ms')
    print(f'  peak GPU memory:               {peak_gb:8.2f} GB')
    print(f'  per frame-instance (B*t):      {per_frame_ms:8.3f} ms  <- efficiency metric')
    print('\n--- forward-only component breakdown (no_grad) ---')
    print(f'  latents + trilinear upsample:  {lat_ms:8.1f} ms')
    print(f'  latents + synthesis:           {fwd_ms:8.1f} ms  (synthesis ~{fwd_ms - lat_ms:.1f})')
    print(f'  latents + entropy (7 grids):   {ent_ms:8.1f} ms  (entropy ~{ent_ms - lat_ms:.1f})')
    print(f'\n--- full-run extrapolation (assumes {n_steps} steps/GoP) ---')
    print(f'  {gops_per_clip} GoPs/clip x {n_clips} clips = {total_gops} GoPs, {b} batched/fit')
    print(f'  total steps = {batched_fits:.0f} fits x {n_steps} = {total_steps:,.0f}')
    print(f'  est. wall time @ {step_ms:.0f} ms/step = {total_hours:.1f} h ({total_hours / 24:.1f} days)')


if __name__ == '__main__':
    main()

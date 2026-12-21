#!/usr/bin/env python3
"""Pull a finished C3 wandb run into a single-point plot_rd result JSON.

C3 logs only windowed averages to wandb — train_log accumulates into a
MetricTracker that train_step averages-and-resets every logging_rate clips — so
per-clip detail is already gone from the run history. What survives is the final
summary point (summary/avg_psnr, summary/avg_bpp over all clips), which is exactly
the one aggregate RD point we want. Since every clip is the same length, that mean
equals plot_rd's frame-weighted aggregate, so nothing is lost by reconstructing it
as a single synthetic clip.

Runs going forward self-record full per-clip detail (training/experiments/c3.py),
so this script is only for runs that finished before that landed.

    uv run evaluation/c3_from_wandb.py <entity>/c3-compression/<run_id> \
        --dataset rane_52wks --split test_within
"""

import argparse

from evaluation.common import TIMESCALE_RESULTS, write_results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', help='wandb run path: entity/project/run_id')
    ap.add_argument('--dataset', required=True, help='e.g. rane_52wks')
    ap.add_argument('--split', required=True, help='clip dir name, e.g. test_within')
    ap.add_argument(
        '--rd_weight', type=float, default=None, help='override; default reads hp.rd_weight from run config'
    )
    ap.add_argument('--output', '-o', default=None)
    args = ap.parse_args()

    import wandb

    run = wandb.Api().run(args.run)
    psnr = float(run.summary['summary/avg_psnr'])
    bpp = float(run.summary['summary/avg_bpp'])
    n = int(run.summary.get('summary/n', run.config['hp']['num_clips']))
    gop = run.config.get('gop', {})
    frames = n * gop.get('gops', 1) * gop.get('frames', 1)
    rd_weight = args.rd_weight if args.rd_weight is not None else run.config['hp']['rd_weight']

    clips = {f'aggregate_{n}clips': {'bpp': bpp, 'psnr': psnr, 'frames': frames}}
    point = {'config': {'rd_weight': rd_weight}, 'clips': clips}
    out = args.output or str(TIMESCALE_RESULTS / f'{args.dataset}_{args.split}_c3.json')
    write_results(out, 'c3', args.dataset, args.split, [point])
    print(f'  point: rd_weight={rd_weight}  bpp={bpp:.4f}  psnr={psnr:.2f} dB  ({n} clips)')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Pull finished HiNeRV sweep runs into plot_rd result JSONs.

Like c3_from_wandb.py, only aggregate averages survive in wandb — the hinerv
experiment logs per-clip metrics through a windowed MetricTracker, and the final
summary block holds the all-clip means. Each run (= one channel width) becomes
one RD point, grouped into one JSON per (dataset, split) parsed from the run's
[data].dir. The quantized pair (summary/avg_psnr_q, avg_bpp_q) is the honest
coded-rate point, so it lands on the RD axes; the fp bits_per_param proxy pair
is kept in the point config for reference.

These PSNRs are the training script's RGB-MSE numbers, ~3 dB BELOW the
YUV-weighted baseline-comparable metrics every other result JSON uses — for
cross-codec plots run hinerv_eval.py on the saved clip checkpoints instead.
Outputs are suffixed _hinerv_wandb with method 'hinerv_wandb' so they can never
collide or merge with hinerv_eval.py results in plot_rd discovery.

    uv run evaluation/hinerv_from_wandb.py --output_dir rd_plots/results
    uv run evaluation/hinerv_from_wandb.py --contains _disp_
"""

import argparse
from pathlib import Path

from evaluation.common import TIMESCALE_RESULTS, write_results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', required=True, help='wandb entity/project, e.g. <entity>/hinerv-compression')
    ap.add_argument('--contains', default='', help='only runs whose name contains this')
    ap.add_argument('--output_dir', default=str(TIMESCALE_RESULTS))
    args = ap.parse_args()

    import wandb

    groups = {}
    for run in wandb.Api().runs(args.project):
        s, dir_ = run.summary, run.config.get('data', {}).get('dir', '')
        if run.state != 'finished' or args.contains not in run.name or 'summary/avg_psnr_q' not in s:
            continue
        dataset, split = Path(dir_).parts[-2:]
        # runs before the rename logged the old dir name for test_within
        split = {'train_clips': 'test_within'}.get(split, split)
        n = int(s['summary/n'])
        point = {
            'config': {
                'channels': run.config['hinerv']['channels'],
                'psnr_fp_proxy': float(s['summary/avg_psnr']),
                'bpp_fp_proxy': float(s['summary/avg_bpp']),
                'run': run.name,
            },
            'clips': {
                f'aggregate_{n}clips': {
                    'bpp': float(s['summary/avg_bpp_q']),
                    'psnr': float(s['summary/avg_psnr_q']),
                    'frames': n * run.config['hp']['frames'],
                }
            },
        }
        groups.setdefault((dataset, split), []).append(point)

    assert groups, f'no finished runs matched {args.contains!r} in {args.project}'
    for (dataset, split), points in sorted(groups.items()):
        points.sort(key=lambda p: p['config']['channels'])
        out = str(Path(args.output_dir) / f'{dataset}_{split}_hinerv_wandb.json')
        write_results(out, 'hinerv_wandb', dataset, split, points)
        for p in points:
            clip = next(iter(p['clips'].values()))
            print(f'  c{p["config"]["channels"]:>3}: {clip["psnr"]:.2f} dB @ {clip["bpp"]:.4f} bpp')


if __name__ == '__main__':
    main()

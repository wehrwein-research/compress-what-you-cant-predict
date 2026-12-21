#!/usr/bin/env python3
"""
Pull sphere-dim ablation results from WandB and write results/sphere_dim_ablation.md.

Each WandB run contains both AE and prior stages logged sequentially.
The AE→prior transition is detected by the largest PSNR drop in the val history.
Train metrics (psnr/ssim/msssim) are pulled separately and split at the same step.
"""

import os
import re
from pathlib import Path
import wandb

PROJECT = os.environ.get('WANDB_PROJECT_PATH', '<entity>/timescale-diffusion')
RUN_PATTERN = re.compile(r'rane_N([3-8])_20260602T233')

VAL_METRICS = ['val/psnr', 'val/ssim', 'val/msssim']
TRN_METRICS = ['train/psnr', 'train/ssim', 'train/msssim']


def find_split_step(val_history: list[dict]) -> int:
    """Return the _step value where the AE→prior transition occurs."""
    psnrs = [row.get('val/psnr', float('nan')) for row in val_history]
    running_max = psnrs[0]
    best_drop, split_idx = 0.0, len(val_history)
    for i in range(1, len(psnrs)):
        drop = running_max - psnrs[i]
        if drop > best_drop:
            best_drop, split_idx = drop, i
        running_max = max(running_max, psnrs[i])
    # return the _step value at the split index
    return val_history[split_idx]['_step'] if split_idx < len(val_history) else float('inf')


def best(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if key in r]
    return max(vals) if vals else None


def fmt(v: float | None, decimals: int = 3) -> str:
    return f'{v:.{decimals}f}' if v is not None else '—'


def main():
    api = wandb.Api()
    runs = api.runs(PROJECT)
    ablation = {int(m.group(1)): r for r in runs if (m := RUN_PATTERN.search(r.name))}

    print(f'Found {len(ablation)} canonical runs: N = {sorted(ablation)}')

    rows = []
    for n in sorted(ablation):
        r = ablation[n]

        val_hist = r.history(keys=VAL_METRICS, pandas=False)
        split_step = find_split_step(val_hist)

        ae_val = [row for row in val_hist if row['_step'] < split_step]
        pr_val = [row for row in val_hist if row['_step'] >= split_step]

        trn_hist = r.history(keys=TRN_METRICS, pandas=False)
        ae_trn = [row for row in trn_hist if row['_step'] < split_step]
        pr_trn = [row for row in trn_hist if row['_step'] >= split_step]

        row = {'N': n}
        for m in VAL_METRICS:
            short = m.split('/')[-1]
            row[f'ae_val_{short}'] = best(ae_val, m)
            row[f'pr_val_{short}'] = best(pr_val, m)
        for m in TRN_METRICS:
            short = m.split('/')[-1]
            row[f'ae_trn_{short}'] = best(ae_trn, m)
            row[f'pr_trn_{short}'] = best(pr_trn, m)
        rows.append(row)

    lines = []
    lines.append('# Sphere Dimension Ablation')
    lines.append('')
    lines.append('**Dataset:** rane · **Metrics:** best epoch')
    lines.append('')

    # AE table
    lines.append('## Stage 1: Sphere AE (reconstruction)')
    lines.append('')
    lines.append('| N | Train PSNR  | Train SSIM  | Train MS-SSIM  | Val PSNR  | Val SSIM  | Val MS-SSIM  |')
    lines.append('|---|-------------|-------------|-----------------|-----------|-----------|---------------|')
    for row in rows:
        lines.append(
            f'| {row["N"]} '
            f'| {fmt(row["ae_trn_psnr"])} | {fmt(row["ae_trn_ssim"])} | {fmt(row["ae_trn_msssim"])} '
            f'| {fmt(row["ae_val_psnr"])} | {fmt(row["ae_val_ssim"])} | {fmt(row["ae_val_msssim"])} |'
        )

    lines.append('')

    # Prior table
    lines.append('## Stage 2: Sphere Prior (timestamp → frame)')
    lines.append('')
    lines.append('| N | Train PSNR  | Train SSIM  | Train MS-SSIM  | Val PSNR  | Val SSIM  | Val MS-SSIM  |')
    lines.append('|---|-------------|-------------|-----------------|-----------|-----------|---------------|')
    for row in rows:
        lines.append(
            f'| {row["N"]} '
            f'| {fmt(row["pr_trn_psnr"])} | {fmt(row["pr_trn_ssim"])} | {fmt(row["pr_trn_msssim"])} '
            f'| {fmt(row["pr_val_psnr"])} | {fmt(row["pr_val_ssim"])} | {fmt(row["pr_val_msssim"])} |'
        )

    lines.append('')
    lines.append(
        '**Train** = in-distribution (training window). **Val** = test\\_dispersed (long-horizon generalization).'
    )

    md = '\n'.join(lines)
    print()
    print(md)

    out = Path(__file__).parent.parent / 'results' / 'sphere_dim_ablation.md'
    out.write_text(md + '\n')
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    main()

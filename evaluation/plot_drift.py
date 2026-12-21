#!/usr/bin/env python3
"""Plot measure_drift.py output: per-clip camera shift vs time, one row per dataset.

python evaluation/plot_drift.py drift.json -o drift.png
"""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import toml

REPO = Path(__file__).resolve().parent.parent
COLORS = {'test_within': '#2a78b5', 'test_after': '#d1603d', 'test_dispersed': '#3a9e6b'}
MIN_PEAK = 0.1  # below this the phase-correlation peak is noise, not a match


def train_window(dataset):
    cfg = toml.load(REPO / 'preprocessing' / 'configs' / f'{dataset}.toml')
    files = sorted(Path(f).name for f in cfg['train']['files'])
    first = datetime.strptime(files[0][:13], '%y%m%d_%H%M%S')
    last = datetime.strptime(files[-1][:13], '%y%m%d_%H%M%S') + timedelta(hours=4)
    return datetime.fromisoformat(cfg['starting_date']), first, last


def main():
    p = argparse.ArgumentParser()
    p.add_argument('json')
    p.add_argument('--output', '-o', default='drift.png')
    args = p.parse_args()
    data = json.load(open(args.json))

    fig, axes = plt.subplots(len(data), 1, figsize=(12, 2.6 * len(data)), squeeze=False)
    for ax, (ds, d) in zip(axes[:, 0], data.items()):
        epoch, start, end = train_window(ds)
        ax.axvspan(start, end, color='#999999', alpha=0.15, lw=0)
        ax.axhline(0, color='k', lw=0.8)
        ax.grid(alpha=0.3)
        for split, rows in d['splits'].items():
            rows = [r for r in rows if r['peak'] >= MIN_PEAK]
            t = [epoch + timedelta(seconds=r['t']) for r in rows]
            ax.scatter(t, [r['dx'] for r in rows], color=COLORS[split], marker='>', s=18, label=f'{split} dx')
            ax.scatter(t, [r['dy'] for r in rows], color=COLORS[split], marker='^', s=18, alpha=0.6)
        w, h = d['frame']
        ax.set_title(f'{ds}  ({w}×{h}, shaded = training window, ▲ dy  ▶ dx)', fontsize=10, loc='left')
        ax.set_ylabel('shift (px)')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axes[0, 0].legend(fontsize=8, loc='upper left', ncol=3)
    fig.tight_layout()
    fig.savefig(args.output, dpi=110)


if __name__ == '__main__':
    main()

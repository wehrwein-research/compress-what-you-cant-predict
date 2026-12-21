#!/usr/bin/env python3
"""Pareto-frontier R-D plots.

Same axes as `plot_rd.py`'s aggregate R-D curve (BPP vs quality), but collapses
every method's points down to the cross-method Pareto frontier: a point survives
only if no other point (from any method) is both cheaper and at least as good.
Each surviving point keeps its source-method color/marker, so the single frontier
line shows which method wins at every bitrate.

Usage:
  uv run evaluation/plot_frontier.py results/*.json -o frontier_plots
  uv run evaluation/plot_frontier.py --dataset rane_52wks --split test_within
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt

from plot_rd import (
    COLORS,
    MARKERS,
    YLABEL,
    _assign_style,
    _build_rd_data,
    discover_results,
    load_results,
)


def pareto_frontier(points, metric):
    """Non-dominated points (minimize bpp, maximize metric), sorted by bpp.

    A point is dominated when some other point is no worse on both axes and
    strictly better on at least one."""
    pts = [p for p in points if p.get(metric) is not None]
    keep = [
        p
        for p in pts
        if not any(
            q is not p
            and q['bpp'] <= p['bpp']
            and q[metric] >= p[metric]
            and (q['bpp'] < p['bpp'] or q[metric] > p[metric])
            for q in pts
        )
    ]
    return sorted(keep, key=lambda p: p['bpp'])


def _flatten(agg):
    """{method: [pt]} -> [pt] with each point tagged by its source method."""
    return [{**p, 'method': m} for m, pts in agg.items() for p in pts]


def _rate_label(cfg):
    if 'qp' in cfg:
        return str(cfg['qp'])
    if 'rd_weight' in cfg:
        return f'λ{cfg["rd_weight"]:g}'
    if 'channels' in cfg:
        return f'c{cfg["channels"]}'
    return ''


def fig_frontier(agg, metric):
    pts = pareto_frontier(_flatten(agg), metric)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([p['bpp'] for p in pts], [p[metric] for p in pts], '-', color='0.6', linewidth=1.5, zorder=1)
    for p in pts:
        m = p['method']
        ax.scatter(
            p['bpp'], p[metric], color=COLORS[m], marker=MARKERS[m], s=55, edgecolors='black', linewidths=0.5, zorder=3
        )
        ax.annotate(
            _rate_label(p['config']),
            (p['bpp'], p[metric]),
            fontsize=6,
            color=COLORS[m],
            textcoords='offset points',
            xytext=(3, 4),
        )
    winners = list(dict.fromkeys(p['method'] for p in pts))
    handles = [
        plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle='', markersize=7, label=m) for m in winners
    ]
    ax.legend(handles=handles, loc='lower right', title='Frontier method')
    ax.set_xlabel('BPP')
    ax.set_ylabel(YLABEL[metric])
    ax.set_title('R-D Pareto Frontier — aggregate')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description='Pareto-frontier R-D plots')
    parser.add_argument('files', nargs='*', help='JSON result files (or use --dataset/--split)')
    parser.add_argument('--dataset', default=None)
    parser.add_argument('--split', default=None)
    parser.add_argument('--out', '-o', default=None)
    parser.add_argument('--format', default='png', choices=['pdf', 'png', 'svg'])
    args = parser.parse_args()

    if args.files:
        files = args.files
    else:
        assert args.dataset and args.split, '--dataset and --split required when no files given'
        files = discover_results(args.dataset, args.split)
    print(f'Loading {len(files)} result files: {", ".join(Path(f).name for f in files)}')

    out = args.out or (f'frontier_plots_{args.dataset}_{args.split}' if args.dataset else 'frontier_plots')
    os.makedirs(out, exist_ok=True)

    methods_raw = load_results(*files)
    methods = sorted(methods_raw.keys())
    _assign_style(methods)
    agg, _ = _build_rd_data(methods_raw)

    has_vmaf = any(p.get('vmaf') is not None for pts in agg.values() for p in pts)
    metrics = ['psnr', 'ssim', 'msssim'] + (['vmaf'] if has_vmaf else [])
    for metric in metrics:
        fig = fig_frontier(agg, metric)
        path = f'{out}/frontier_{metric}.{args.format}'
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'  {path}')


if __name__ == '__main__':
    main()

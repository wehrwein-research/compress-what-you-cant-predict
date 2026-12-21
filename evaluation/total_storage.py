#!/usr/bin/env python3
"""Total-storage analysis: bytes-on-disk = decoder model + bitstream.

Reads result JSONs (same format as plot_rd.py) that include the new
top-level `model_bytes` and per-clip `bytes` fields. Produces:

  1. A per-method × per-rate table: model_MB | bitstream_MB | total_MB | quality
  2. A "total MB vs hours of video" plot: each (method, rate) is a line
       y = model_MB + bpp * (hours * 3600 * fps * W * H) / 8 / 1e6
     Pure codecs go through the origin; neural codecs start at model_MB.
     The crossover is where amortization wins.

Per-clip `bytes` is preferred when present; otherwise we derive from
bpp * frames * W * H / 8 (assumes the W,H given on the CLI).

Usage:
  uv run evaluation/total_storage.py results/*.json \
      --hours-axis 0.1 100000 --fps 1 --width 256 --height 256 \
      --output plots/total_storage.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# matches plot_rd.py palette so colors stay consistent across figures
_PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
_MARKER_CYCLE = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']


def _style(methods):
    return (
        {m: _PALETTE[i % len(_PALETTE)] for i, m in enumerate(methods)},
        {m: _MARKER_CYCLE[i % len(_MARKER_CYCLE)] for i, m in enumerate(methods)},
    )


def _aggregate(point, width, height):
    """Frame-weighted means + total bitstream bytes across clips."""
    clips = list(point['clips'].values())
    weights = np.array([c.get('frames', 1) for c in clips], dtype=float)
    total_frames = int(weights.sum())
    w = weights / weights.sum()
    bpp = float(sum(wi * c['bpp'] for wi, c in zip(w, clips)))
    psnr = float(sum(wi * c['psnr'] for wi, c in zip(w, clips)))
    msssim = float(sum(wi * c.get('msssim', 0) for wi, c in zip(w, clips)))
    bitstream_bytes = sum(
        c['bytes'] if 'bytes' in c else int(round(c['bpp'] * c.get('frames', 1) * width * height / 8)) for c in clips
    )
    return {
        'bpp': bpp,
        'psnr': psnr,
        'msssim': msssim,
        'frames': total_frames,
        'bitstream_bytes': int(bitstream_bytes),
    }


def load(paths, width, height):
    """Returns [(method, model_bytes, [aggregated_points])]."""
    out = []
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        method = data['method']
        model_bytes = int(data.get('model_bytes', 0))
        aggs = []
        for pt in data['points']:
            a = _aggregate(pt, width, height)
            a['config'] = pt['config']
            aggs.append(a)
        out.append((method, model_bytes, aggs))
    return out


def print_table(rows):
    print(
        f'{"Method":22s} | {"QP":>4s} | {"model MB":>9s} | {"bitstream MB":>13s} | {"total MB":>10s} | {"PSNR":>6s} | {"MS-SSIM":>7s}'
    )
    print('-' * 95)
    for method, model_bytes, agg in rows:
        for a in sorted(agg, key=lambda x: x['bpp']):
            qp = a['config'].get('qp', '-')
            mb_model = model_bytes / 1e6
            mb_bs = a['bitstream_bytes'] / 1e6
            mb_total = mb_model + mb_bs
            print(
                f'{method:22s} | {str(qp):>4s} | {mb_model:9.2f} | {mb_bs:13.4f} | {mb_total:10.4f} | {a["psnr"]:6.2f} | {a["msssim"]:7.4f}'
            )


def plot_amortization(rows, hours, fps, width, height, out_path):
    """For each (method, rate-point), plot total MB as the dataset grows.

    Two regimes:
      - x = hours of video at the chosen fps and resolution
      - y = (model_bytes + bpp * pixels) / 1e6  MB

    Pure codecs (model_bytes=0) go through the origin and are linear in bpp.
    Neural codecs start at their model_MB intercept; their slope is shallower
    only if their bpp is lower. Crossover hours = model_bytes_neural / (bytes_per_hour_pure - bytes_per_hour_neural).
    """
    colors, _ = _style([m for m, _, _ in rows])
    fig, ax = plt.subplots(figsize=(8, 5))
    pixels_per_hour = hours * 3600 * fps * width * height
    pixels_per_hour = np.array(pixels_per_hour)

    # one line per (method, qp) — annotate with qp at right edge
    for method, model_bytes, agg in rows:
        for a in sorted(agg, key=lambda x: x['bpp']):
            qp = a['config'].get('qp', '?')
            bytes_per_pixel = a['bpp'] / 8
            total_bytes = model_bytes + bytes_per_pixel * pixels_per_hour
            ax.plot(
                hours,
                total_bytes / 1e6,
                color=colors[method],
                linewidth=1.4,
                label=f'{method} qp={qp}',
            )

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(f'Hours of video  ({fps} fps, {width}x{height})')
    ax.set_ylabel('Total storage (MB) = model + bitstream')
    ax.set_title('Amortization: total storage vs dataset size')
    ax.grid(True, which='both', alpha=0.25)
    ax.legend(fontsize=7, loc='upper left', ncol=2)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved plot to {out_path}')


def main():
    parser = argparse.ArgumentParser(description='Total-storage analysis (decoder + bitstream)')
    parser.add_argument('files', nargs='+', help='Result JSON files (same format as plot_rd.py)')
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--fps', type=float, default=1.0, help='Assumed playback fps for the hours-of-video axis')
    parser.add_argument('--hours-axis', type=float, nargs=2, default=[0.1, 100000.0], help='log-spaced range')
    parser.add_argument('--output', '-o', default='plots/total_storage.png')
    args = parser.parse_args()

    rows = load(args.files, args.width, args.height)
    print_table(rows)

    hours = np.logspace(np.log10(args.hours_axis[0]), np.log10(args.hours_axis[1]), 200)
    plot_amortization(rows, hours, args.fps, args.width, args.height, args.output)


if __name__ == '__main__':
    main()

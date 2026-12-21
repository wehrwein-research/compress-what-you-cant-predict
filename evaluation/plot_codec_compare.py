#!/usr/bin/env python3
"""H.264 vs H.266 codec-family comparison with a zoomed inset.

plot_rd.py draws every method on one axis, which is the right view when the
question is "which method wins". It is the wrong view for "how much does the
prior buy on each codec", because the two codec families overlap heavily at low
rate and the interesting region -- high PSNR at low bitrate, the top-left corner
-- is squeezed into a few percent of the axis.

This draws the same points with the families visually separated (H.264 dashed,
H.266 solid, one hue per prior method) and adds an inset magnifying the
top-left corner, where the curves actually separate.

Usage:
    uv run evaluation/plot_codec_compare.py --json_dir results/json -o results/plots
    uv run evaluation/plot_codec_compare.py --json_dir results/json -o out --dataset reef_8wks
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from plot_rd import METHOD_STYLE  # noqa: E402

# One hue per prior method, shared across both codec families so the eye pairs
# them; the codec is carried by linestyle/marker fill instead of by color.
HUE = {
    'baseline': METHOD_STYLE['H.266'][0],
    'residual': METHOD_STYLE['Residual Frames (RF)'][0],
    'genresid': METHOD_STYLE['Residual I-frames (RIF)'][0],
}
FAMILY = {'h264': dict(ls='--', mfc='white', lw=1.4), 'h266': dict(ls='-', mfc=None, lw=2.0)}
PRETTY = {'baseline': '', 'residual': 'Residual Frames (RF) + ', 'genresid': 'Residual I-frames (RIF) + '}
CODEC = {'h264': 'H.264', 'h266': 'H.266'}
ORDER = ['baseline', 'residual', 'genresid']


def curve(path):
    """Clip-averaged (bpp, psnr) per operating point, sorted by rate."""
    d = json.loads(path.read_text())
    pts = []
    for p in d['points']:
        c = p['clips']
        pts.append(
            (
                sum(v['bpp'] for v in c.values()) / len(c),
                sum(v['psnr'] for v in c.values()) / len(c),
            )
        )
    return np.array(sorted(pts))


def collect(json_dir, ds, split):
    """{(method, codec): curve} for whatever exists on disk for this cell."""
    out = {}
    for meth in ORDER:
        for codec in ('h264', 'h266'):
            # baseline_h264.json vs baseline_h266_slower.json, and the hybrids
            # carry a prior-name infix, so match on prefix rather than build it.
            stem = f'{ds}_{split}_{meth}_{codec}'
            hits = [p for p in json_dir.glob(f'{stem}*.json') if '_faster' not in p.name]
            if not hits:
                continue
            # Prefer the _slower h266 runs; pre-Aug-2026 untagged files are preset 0.
            hits.sort(key=lambda p: ('_slower' not in p.name, p.name))
            out[(meth, codec)] = curve(hits[0])
    return out


def zoom_box(curves, frac=0.30):
    """Top-left corner: lowest `frac` of the rate range, and the PSNR seen there.

    Anchoring on rate rather than on a fixed bpp keeps the inset meaningful
    across datasets whose absolute bitrates differ by 3x.
    """
    allb = np.concatenate([c[:, 0] for c in curves.values()])
    lo, hi = allb.min(), allb.min() + frac * (allb.max() - allb.min())
    ys = [p[1] for c in curves.values() for p in c if lo <= p[0] <= hi]
    if not ys:
        return None
    pad = 0.05 * (max(ys) - min(ys) or 1)
    return lo - 0.02 * (hi - lo), hi, min(ys) - pad, max(ys) + pad


def draw(ax, curves, markers=True):
    for (meth, codec), c in sorted(curves.items(), key=lambda kv: ORDER.index(kv[0][0])):
        f = FAMILY[codec]
        ax.plot(
            c[:, 0],
            c[:, 1],
            color=HUE[meth],
            linestyle=f['ls'],
            linewidth=f['lw'],
            marker='o' if markers else None,
            markersize=5,
            markerfacecolor=f['mfc'] or HUE[meth],
            markeredgecolor=HUE[meth],
            label=f'{PRETTY[meth]}{CODEC[codec]}',
        )


def figure(curves, title):
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    draw(ax, curves)
    ax.set_xlabel('BPP')
    ax.set_ylabel('PSNR (dB)')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', fontsize=7.5, framealpha=0.95)

    box = zoom_box(curves)
    if box:
        x0, x1, y0, y1 = box
        # Lower-right of the axes. An RD curve rises left-to-right, so the
        # high-rate/low-quality corner is empty by construction -- unlike the
        # upper-left, which looks empty but is where the curves are steepest.
        axin = ax.inset_axes([0.54, 0.07, 0.43, 0.45])
        draw(axin, curves)
        axin.set_xlim(x0, x1)
        axin.set_ylim(y0, y1)
        axin.grid(alpha=0.3)
        axin.tick_params(labelsize=7)
        axin.set_title('low-rate detail', fontsize=8)
        ax.indicate_inset_zoom(axin, edgecolor='#555555', alpha=0.8)
        # indicate_inset_zoom draws the connectors; the rectangle it adds is
        # faint, so restate it at full strength.
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='#555555', lw=1.0, ls=':'))
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json_dir', type=Path, required=True)
    p.add_argument('--output_dir', '-o', type=Path, required=True)
    p.add_argument('--dataset', default=None)
    p.add_argument('--split', default=None)
    p.add_argument('--format', default='png', choices=['png', 'pdf', 'svg'])
    args = p.parse_args()

    datasets = [args.dataset] if args.dataset else ['bridge_52wks', 'madriver_52wks', 'rane_52wks', 'reef_8wks']
    splits = [args.split] if args.split else ['test_within', 'test_after', 'test_dispersed']
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        for split in splits:
            curves = collect(args.json_dir, ds, split)
            if len(curves) < 2:
                print(f'skip {ds}/{split}: {len(curves)} curves')
                continue
            fig = figure(curves, f'{ds} — {split}')
            out = args.output_dir / f'codec_compare_{ds}_{split}.{args.format}'
            fig.savefig(out, dpi=200, bbox_inches='tight')
            plt.close(fig)
            have = ', '.join(f'{m}/{c}' for m, c in sorted(curves, key=lambda kv: ORDER.index(kv[0])))
            print(f'{out.name}  ({len(curves)} curves: {have})')


if __name__ == '__main__':
    main()

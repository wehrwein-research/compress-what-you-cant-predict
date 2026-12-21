"""Merge drift_table.py shards into one transform per video, and plot them for review.

Per video, the confident samples (enough RANSAC inliers, and a scale and rotation a fixed
camera can plausibly have) are averaged into one matrix.
A video whose samples disagree by more than MOVE_PX is marked 'moved' (the camera was
re-aimed mid-video); a video with no confident sample (night, fog, snow) borrows the
transform of the nearest confident video in time and is marked 'borrowed'.

The fixed crop box [x0, y0, x1, y1] is the largest rectangle that every warped frame
covers, so no frame has filled edges (cropping to the overlap, as in Härkönen et al.
2022). --window train computes it over the training-window videos only, which keeps
more of the frame but gives later frames that moved further replicated edges (see
align.py). --multiple m shrinks the box, evenly from both sides, until its size
divides by m (e.g. the patch size). --crop x y forces a symmetric crop instead.

Writes <dir>/transforms.json and <dir>/transforms.png.

    uv run preprocessing/drift_resolve.py <config.toml> <dir>
"""

import argparse
import math
import json
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import tomllib

MIN_INLIERS = 40
MOVE_PX = 3.0  # native pixels
MAX_SCALE_DEV = 0.02  # a fit that zooms by more than this is a bad match, not the camera
MAX_ROT_DEG = 10.0


def params(M):
    M = np.asarray(M)
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return float(M[0, 2]), float(M[1, 2]), angle, scale


def corner_shift(M, w, h):
    """How far each image corner moves under M, in native pixels."""
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64)
    return corners @ np.asarray(M).T - corners[:, :2]


def confident(s):
    if s['M'] is None or s['inliers'] < MIN_INLIERS:
        return False
    _, _, angle, scale = params(s['M'])
    return abs(scale - 1) <= MAX_SCALE_DEV and abs(angle) <= MAX_ROT_DEG


def covered_box(Ms, w, h):
    """Largest axis-aligned box inside every frame warped by Ms: [x0, y0, x1, y1]."""
    c = np.stack([corner_shift(M, w, h) for M in Ms]) + np.float64([[0, 0], [w, 0], [0, h], [w, h]])
    # corners are (top-left, top-right, bottom-left, bottom-right)
    x0 = max(0, c[:, [0, 2], 0].max())
    x1 = min(w, c[:, [1, 3], 0].min())
    y0 = max(0, c[:, [0, 1], 1].max())
    y1 = min(h, c[:, [2, 3], 1].min())
    return [math.ceil(x0), math.ceil(y0), math.floor(x1), math.floor(y1)]


def fit_multiple(lo, hi, m):
    """Shrink [lo, hi) evenly from both ends until its length divides by m."""
    extra = (hi - lo) % m
    return lo + extra // 2 + extra % 2, hi - extra // 2


def outside(M, box, w, h):
    """True if the warped frame leaves part of the box uncovered."""
    b = covered_box([M], w, h)
    return b[0] > box[0] or b[1] > box[1] or b[2] < box[2] or b[3] < box[3]


def resolve(rows, w, h):
    out = {}
    for r in rows:
        good = [s for s in r['samples'] if confident(s)]
        if not good:
            out[r['file']] = {'t': r['t'], 'status': 'borrowed', 'M': None, 'inliers': 0}
            continue
        Ms = np.stack([np.asarray(s['M']) for s in good])
        disp = np.stack([corner_shift(M, w, h) for M in Ms])
        spread = float(np.abs(disp - disp.mean(axis=0)).max()) * 2
        out[r['file']] = {
            't': r['t'],
            'status': 'moved' if spread > MOVE_PX else 'ok',
            'M': np.median(Ms, axis=0).tolist(),
            'inliers': max(s['inliers'] for s in good),
            'spread_px': spread,
        }

    known = [(v['t'], f) for f, v in out.items() if v['status'] == 'ok']
    assert known, 'no video matched the anchor'
    times = np.array([t for t, _ in known])
    for f, v in out.items():
        if v['M'] is None:
            src = known[int(np.argmin(np.abs(times - v['t'])))][1]
            v['M'] = out[src]['M']
            v['from'] = src
    return out


def train_window(config):
    files = sorted(Path(f).name for f in config['train']['files'])
    first = datetime.strptime(files[0][:13], '%y%m%d_%H%M%S')
    last = datetime.strptime(files[-1][:13], '%y%m%d_%H%M%S') + timedelta(hours=4)
    return first, last


def plot(table, rows, config, path):
    epoch = datetime.fromisoformat(config['starting_date'])
    start, end = train_window(config)
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
    labels = ['dx (px)', 'dy (px)', 'rotation (deg)', 'scale', 'best inliers']

    samples = []
    for r in rows:
        for s in r['samples']:
            if confident(s):
                samples.append((epoch + timedelta(seconds=r['t'] + s['seconds']), *params(s['M']), s['inliers']))
    t = [s[0] for s in samples]
    for i, ax in enumerate(axes[:4]):
        ax.scatter(t, [s[i + 1] for s in samples], s=3, color='#2a78b5', alpha=0.5, lw=0, label='sample')

    for status, color, mk in (('moved', '#d1603d', 'x'), ('borrowed', '#999999', '|')):
        vs = [v for v in table.values() if v['status'] == status]
        tv = [epoch + timedelta(seconds=v['t']) for v in vs]
        for i, ax in enumerate(axes[:4]):
            ax.scatter(tv, [params(v['M'])[i] for v in vs], s=14, color=color, marker=mk, label=status)

    axes[4].scatter(
        [epoch + timedelta(seconds=v['t']) for v in table.values()],
        [max(v['inliers'], 1) for v in table.values()],
        s=3,
        color='#3a9e6b',
    )
    axes[4].axhline(MIN_INLIERS, color='k', lw=0.8, ls='--')
    axes[4].set_yscale('log')

    for ax, label in zip(axes, labels):
        ax.axvspan(start, end, color='#999999', alpha=0.15, lw=0)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc='upper left', markerscale=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.suptitle(f'{Path(config["output_path"]).name}: transform onto anchor per sample (shaded = training window)')
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('dir')
    p.add_argument('--crop', type=int, nargs=2, default=None, help='force a symmetric crop: x y px per edge')
    p.add_argument('--multiple', type=int, default=1, help='shrink the box so its size divides by this')
    p.add_argument('--window', choices=('all', 'train'), default='all', help='videos the box must cover')
    args = p.parse_args()

    with open(args.config, 'rb') as f:
        config = tomllib.load(f)
    d = Path(args.dir)
    rows = [json.loads(line) for f in sorted(d.glob('shard_*.jsonl')) for line in f.open()]
    rows.sort(key=lambda r: r['t'])
    h, w = cv2.imread(str(d / 'anchor.png'), cv2.IMREAD_GRAYSCALE).shape

    table = resolve(rows, w, h)
    train = {Path(f).name for f in config['train']['files']}
    if args.crop:
        box = [args.crop[0], args.crop[1], w - args.crop[0], h - args.crop[1]]
    else:
        use = table if args.window == 'all' else [f for f in train if table[f]['status'] == 'ok']
        box = covered_box([table[f]['M'] for f in use], w, h)
    box[0], box[2] = fit_multiple(box[0], box[2], args.multiple)
    box[1], box[3] = fit_multiple(box[1], box[3], args.multiple)
    anchor = (d / 'anchor.txt').read_text().strip()
    with open(d / 'transforms.json', 'w') as f:
        json.dump({'anchor': anchor, 'size': [w, h], 'box': box, 'videos': table}, f, indent=1)
    plot(table, rows, config, d / 'transforms.png')

    status = [v['status'] for v in table.values()]
    over = [f for f, v in table.items() if outside(v['M'], box, w, h)]
    print(f'{len(table)} videos ({w}x{h}): ' + ', '.join(f'{s}={status.count(s)}' for s in ('ok', 'moved', 'borrowed')))
    print(f'box {box} -> {box[2] - box[0]}x{box[3] - box[1]}; {len(over)} videos move further and get filled edges')
    for f, v in table.items():
        if v['status'] == 'moved':
            print(f'  moved: {f}  spread={v["spread_px"]:.1f}px')


if __name__ == '__main__':
    main()

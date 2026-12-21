#!/usr/bin/env python3
"""Collapse C3 sweep staging files into one plot_rd curve.

Each C3 run writes a single rate point to
    $TIMESCALE_RESULTS/c3_sweep/<dataset>_<split>_c3_rd<weight>.json
(see training/experiments/c3.py::write_result). A full RD curve is several such
runs at different rd_weights. This concatenates them — one point per file,
sorted by rate — into
    $TIMESCALE_RESULTS/<dataset>_<split>_c3.json
which plot_rd.py discovers as a single method 'c3' with N points.

    uv run evaluation/c3_merge.py --dataset rane_52wks --split test_within
"""

import os
import argparse
import glob
import json
from pathlib import Path

TIMESCALE_RESULTS = Path(os.environ.get('TIMESCALE_RESULTS', 'results'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True, help='e.g. rane_52wks')
    ap.add_argument('--split', required=True, help='clip dir name, e.g. test_within')
    ap.add_argument('--output', '-o', default=None)
    args = ap.parse_args()

    pattern = str(TIMESCALE_RESULTS / 'c3_sweep' / f'{args.dataset}_{args.split}_c3_rd*.json')
    files = sorted(glob.glob(pattern))
    assert files, f'no c3 staging files matching {pattern}'

    points = [p for f in files for p in json.load(open(f))['points']]
    points.sort(key=lambda p: p['config']['rd_weight'])

    result = {'method': 'c3', 'dataset': args.dataset, 'test': args.split, 'model_bytes': 0, 'points': points}
    out = args.output or str(TIMESCALE_RESULTS / f'{args.dataset}_{args.split}_c3.json')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(result, f, indent=2)

    print(f'Merged {len(files)} runs -> {len(points)} RD points into {out}')
    for p in points:
        clips = p['clips'].values()
        n = len(clips)
        bpp = sum(c['bpp'] for c in clips) / n
        psnr = sum(c['psnr'] for c in clips) / n
        print(f'  rd_weight={p["config"]["rd_weight"]:<8} bpp={bpp:.4f}  psnr={psnr:.2f} dB  ({n} clips)')


if __name__ == '__main__':
    main()

"""Merge per-QP result shards into one json per method.

submit_h266_slower.sh runs each QP as its own condor job, so a sweep lands as
N single-point jsons instead of one N-point json. This stitches them back into
the shape write_results() would have produced, which is what plot_rd.py and
ablation_table.py expect.

Shards are named <canonical>_qp<N>.json; the merged file is <canonical>.json
written one directory up from the shard dir.

Usage:
    uv run evaluation/merge_qp_shards.py
    uv run evaluation/merge_qp_shards.py --shard_dir /path/to/shards -o /path/out
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from common import TIMESCALE_RESULTS

SHARD_RE = re.compile(r'^(?P<base>.+)_qp(?P<qp>\d+)\.json$')


def main():
    parser = argparse.ArgumentParser(description='Merge per-QP result shards')
    parser.add_argument('--shard_dir', type=Path, default=TIMESCALE_RESULTS / 'h266_slower_shards')
    parser.add_argument('--output_dir', '-o', type=Path, default=None)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()

    assert args.shard_dir.is_dir(), f'no such shard dir: {args.shard_dir}'
    out_dir = args.output_dir or args.shard_dir.parent

    groups = defaultdict(list)
    for path in sorted(args.shard_dir.glob('*_qp*.json')):
        m = SHARD_RE.match(path.name)
        assert m, f'unparseable shard name: {path.name}'
        groups[m['base']].append((int(m['qp']), path))

    assert groups, f'no shards found in {args.shard_dir}'

    for base, shards in sorted(groups.items()):
        shards.sort()
        merged, points = None, []
        for qp, path in shards:
            data = json.loads(path.read_text())
            # Every shard is one op point; a shard with more means the sweep was
            # not actually split and merging would silently duplicate points.
            assert len(data['points']) == 1, f'{path.name} has {len(data["points"])} points, expected 1'
            point = data['points'][0]
            assert point['config']['qp'] == qp, f'{path.name} holds QP {point["config"]["qp"]}, not {qp}'
            if merged is None:
                merged = {k: v for k, v in data.items() if k != 'points'}
            else:
                for key in ('method', 'dataset', 'test'):
                    assert data[key] == merged[key], f'{path.name} {key} mismatch: {data[key]} vs {merged[key]}'
            points.append(point)

        merged['points'] = points
        out_path = out_dir / f'{base}.json'
        qps = [p['config']['qp'] for p in points]
        print(f'{out_path.name}: {len(points)} points (QP {qps})')
        if not args.dry_run:
            out_path.write_text(json.dumps(merged, indent=2))

    if args.dry_run:
        print('\n(dry run — nothing written)')


if __name__ == '__main__':
    main()

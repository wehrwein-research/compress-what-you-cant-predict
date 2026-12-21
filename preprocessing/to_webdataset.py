#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "webdataset",
# ]
# ///
"""
Convert a directory of {timestamp}.jpeg frames into webdataset tar shards.

Reads all *.jpeg files from the input directory, sorts by timestamp,
and writes them into tar shards using webdataset's ShardWriter.
The timestamp (filename stem) is preserved as the sample __key__.

Usage:
    uv run to_webdataset.py /path/to/frames/ /path/to/shards/
    uv run to_webdataset.py /path/to/frames/ /path/to/shards/ --maxcount 50000
    uv run to_webdataset.py /path/to/frames/ /path/to/shards/ --num_shards 8
"""

import argparse
import math
import random
from pathlib import Path

import webdataset as wds


def main():
    parser = argparse.ArgumentParser(description='Convert JPEG frame directory to webdataset shards')
    parser.add_argument('input_dir', help='Directory containing {timestamp}.jpeg files')
    parser.add_argument('output_dir', help='Output directory for tar shards')
    parser.add_argument('--maxcount', type=int, default=25_000, help='Max samples per shard')
    parser.add_argument('--maxsize', type=float, default=3e9, help='Max bytes per shard')
    parser.add_argument(
        '--num_shards',
        type=int,
        default=None,
        help='Target shard count; overrides --maxcount with ceil(num_files / num_shards)',
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = list(input_dir.glob('*.jpeg'))
    assert len(files) > 0, f'No .jpeg files found in {input_dir}'
    random.Random(0).shuffle(files)
    print(f'{len(files)} frames in {input_dir}')

    maxcount = args.maxcount
    if args.num_shards is not None:
        assert args.num_shards > 0, '--num_shards must be positive'
        maxcount = math.ceil(len(files) / args.num_shards)
        print(f'num_shards={args.num_shards} -> maxcount={maxcount}')

    pattern = str(output_dir / 'shard-%06d.tar')
    with wds.ShardWriter(pattern, maxcount=maxcount, maxsize=args.maxsize) as writer:
        for i, path in enumerate(files):
            key = path.stem
            with open(path, 'rb') as f:
                jpeg_bytes = f.read()
            writer.write({'__key__': key, 'jpeg': jpeg_bytes})
            if (i + 1) % 50_000 == 0:
                print(f'  {i + 1}/{len(files)}')

    print(f'Done. Shards written to {output_dir}')


if __name__ == '__main__':
    main()

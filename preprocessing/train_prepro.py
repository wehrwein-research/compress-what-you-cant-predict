#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "opencv-python",
# ]
# ///

"""
Preprocesses training videos into labeled frames.

Reads the [train] section of a split TOML (from data_split_tool.py).
Distributes total_frames evenly across videos, extracts random frames,
saves as {seconds_offset}.jpeg at 256x256.

By default each shard job writes its frames to node-local disk, packs them in
shuffled order into WebDataset tars, and copies those to <output_path>/train_wds/
in one go, so ~1M small files never touch NFS and no separate to_webdataset.py
pass is needed. Videos are dealt to shards by stride, so every tar spans the whole
train window. --jpeg writes the old flat <output_path>/train/ dir instead.

With [train].frames_from = <an existing train/ dir>, extracts exactly that dataset's
timestamps instead of sampling new ones, so a rebuilt (e.g. aligned) dataset matches it.

Usage:
    uv run train_prepro.py <world_size> <shard> <config> [--jpeg]
"""

import argparse
import bisect
import math
import os
import random
import shutil
import tarfile
import tempfile
from functools import partial
from datetime import datetime
from pathlib import Path

import cv2
import tomllib

from align import load_aligner


def parse_video_timestamp(filename: str) -> datetime:
    base = Path(filename).stem
    return datetime.strptime(base[:13], '%y%m%d_%H%M%S')


def seconds_since(start: datetime, current: datetime) -> int:
    return int((current - start).total_seconds())


def extract_frames(
    video_path: str, n_frames: int, start_dt: datetime, output_dir: Path, align=None, offsets=None
) -> None:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count == 0 or fps == 0:
        print(f'skipping {video_path}: bad frame count or fps')
        cap.release()
        return

    video_dt = parse_video_timestamp(video_path)
    video_offset = seconds_since(start_dt, video_dt)

    if offsets is None:
        k = min(n_frames, frame_count)
        frame_indices = sorted(random.sample(range(frame_count), k))
    else:  # first frame of each listed second
        frame_indices = [min(frame_count - 1, math.ceil((o - video_offset) * fps)) for o in offsets]

    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        frame_seconds = frame_idx / fps
        total_offset = int(video_offset + frame_seconds)

        if align:
            frame = align(frame)
        cv2.imwrite(
            str(output_dir / f'{total_offset}.jpeg'),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )

    cap.release()


def write_shards(frame_dir: Path, wds_dir: Path, shard: int, maxcount: int) -> None:
    """Pack local frames into shuffled tars on local disk, then copy each out once."""
    files = sorted(frame_dir.glob('*.jpeg'))
    assert files, f'no frames extracted into {frame_dir}'
    random.Random(shard).shuffle(files)
    wds_dir.mkdir(parents=True, exist_ok=True)
    for j in range(0, len(files), maxcount):
        name = f'shard-{shard:04d}-{j // maxcount:02d}.tar'
        local = frame_dir / name
        with tarfile.open(local, 'w') as tf:
            for f in files[j : j + maxcount]:
                tf.add(f, arcname=f.name)  # <offset>.jpeg -> __key__ <offset>, field jpeg
        shutil.copyfile(local, wds_dir / f'{name}.tmp')
        os.replace(wds_dir / f'{name}.tmp', wds_dir / name)
        print(f'wrote {wds_dir / name} ({len(files[j : j + maxcount])} frames)')
    shutil.rmtree(frame_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('world_size', type=int)
    parser.add_argument('shard', type=int)
    parser.add_argument('config', type=str)
    parser.add_argument('--jpeg', action='store_true', help='write flat train/ jpegs over NFS')
    parser.add_argument('--maxcount', type=int, default=25_000, help='max samples per tar')
    args = parser.parse_args()

    with open(args.config, 'rb') as f:
        config = tomllib.load(f)

    start_dt = datetime.fromisoformat(config['starting_date'])
    video_dir = config.get('video_dir', '')
    train = config['train']
    videos = [str(Path(video_dir) / v) if video_dir else v for v in train['files']]
    n_test = config['test_dispersed']['total_clips']
    step = len(videos) / n_test
    test_vids = [videos[int(i * step)] for i in range(n_test)]
    held_out = set(test_vids)
    assert len(held_out) == n_test, 'duplicate test_within videos'

    out_root = Path(config['output_path'])
    out_root.mkdir(parents=True, exist_ok=True)
    if args.shard == 0:
        (out_root / 'test_within_vids.txt').write_text('\n'.join(test_vids) + '\n')
    n_before = len(videos)
    videos = [v for v in videos if v not in held_out]
    assert len(videos) == n_before - n_test
    total_frames = train['total_frames']

    # shard the video list by stride, so each shard covers the whole window
    shard_idx = range(args.shard, len(videos), args.world_size)

    # distribute frames evenly, remainder goes to first videos
    fpv = total_frames // len(videos)
    remainder = total_frames % len(videos)

    if args.jpeg:
        output_dir = Path(config['output_path']) / 'train'
    else:
        output_dir = Path(tempfile.mkdtemp(dir=os.environ.get('_CONDOR_SCRATCH_DIR')))
    output_dir.mkdir(parents=True, exist_ok=True)
    aligner = load_aligner(config)

    offsets = None
    if 'frames_from' in train:
        starts = [seconds_since(start_dt, parse_video_timestamp(v)) for v in videos]
        assert starts == sorted(starts), 'frames_from needs [train].files in time order'
        offsets = {v: [] for v in videos}
        for f in Path(train['frames_from']).iterdir():
            o = int(f.stem)
            i = bisect.bisect_right(starts, o) - 1
            assert i >= 0, f'{f} is before the first train video'
            offsets[videos[i]].append(o)

    for i, global_i in enumerate(shard_idx):
        video_path = videos[global_i]
        n = fpv + (1 if global_i < remainder else 0)
        if offsets is not None:
            n = len(offsets[video_path])
        print(f'[{i + 1}/{len(shard_idx)}] {video_path} ({n} frames)')
        align = aligner and partial(aligner, video_path)
        extract_frames(video_path, n, start_dt, output_dir, align, offsets[video_path] if offsets else None)

    if not args.jpeg:
        write_shards(output_dir, Path(config['output_path']) / 'train_wds', args.shard, args.maxcount)


if __name__ == '__main__':
    main()

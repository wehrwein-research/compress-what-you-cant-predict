#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "opencv-python",
#     "tomli",
# ]
# ///

"""
Extracts consecutive-frame training clips for DCVC-UF fine-tuning.

Clips come from the [train] videos of a split TOML, so they never touch
test_after / test_dispersed. The middle window each test_within clip was cut
from (see preprocessing/test_within_prepro.py) is excluded as well.

Frames are resized to 256x256 and written as JPEG q100, exactly like the
evaluation clips, and a description.json in DCVC-UF's VideoFolder format is
written alongside.

Usage:
    uv run dcvc_uf/extract_clips.py preprocessing/configs/rane_52wks.toml \
        --dst path/to/DCVC-UF/data/rane_52wks --clips 2000 --frames 129

Output:
    dst/
        description.json
        <seconds_offset>/00000.jpeg ... 00128.jpeg
"""

import argparse
import json
import random
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import cv2
import tomli

SIZE = 256


def video_offset(video_path, start_dt):
    dt = datetime.strptime(Path(video_path).stem[:13], '%y%m%d_%H%M%S')
    return int((dt - start_dt).total_seconds())


def test_within_windows(videos, total_clips, frames_per_clip):
    # mirrors test_within_prepro.py: uniformly spaced videos, clip from the middle
    n = len(videos)
    if total_clips >= n:
        selected = range(n)
    else:
        selected = [int(i * n / total_clips) for i in range(total_clips)]
    return {videos[i]: frames_per_clip for i in selected}


def extract(job):
    video_path, start_dt, frames, excluded_len, dst, seed = job
    rng = random.Random(seed)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < frames or fps == 0:
        cap.release()
        return None

    starts = range(frame_count - frames + 1)
    if excluded_len:
        lo = (frame_count - excluded_len) // 2
        hi = lo + excluded_len
        starts = [s for s in starts if s + frames <= lo or s >= hi]
    if not starts:
        cap.release()
        return None
    start = rng.choice(starts)

    name = str(int(video_offset(video_path, start_dt) + start / fps))
    clip_dir = Path(dst) / name
    clip_dir.mkdir(parents=True, exist_ok=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    n = 0
    for j in range(frames):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (SIZE, SIZE))
        cv2.imwrite(str(clip_dir / f'{j:05d}.jpeg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
        n += 1
    cap.release()
    return {'path': name, 'width': SIZE, 'height': SIZE, 'seq_length': n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('--dst', type=str, required=True)
    parser.add_argument('--clips', type=int, default=2000)
    parser.add_argument('--frames', type=int, default=129)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    with open(args.config, 'rb') as f:
        config = tomli.load(f)
    start_dt = datetime.fromisoformat(config['starting_date'])
    video_dir = config.get('video_dir', '')
    videos = [str(Path(video_dir) / v) if video_dir else v for v in config['train']['files']]
    assert videos, 'no training videos'
    excluded = test_within_windows(
        videos,
        config['test_dispersed']['total_clips'],
        config['test_dispersed']['frames_per_clip'],
    )

    # spread clips uniformly over the train window, one per video where possible
    rng = random.Random(args.seed)
    n = len(videos)
    picks = [int(i * n / args.clips) for i in range(args.clips)]
    jobs = [
        (videos[i], start_dt, args.frames, excluded.get(videos[i], 0), args.dst, rng.random())
        for i in picks
    ]

    Path(args.dst).mkdir(parents=True, exist_ok=True)
    print(f'=== {len(jobs)} clips x {args.frames} frames from {n} train videos -> {args.dst} ===')
    with Pool(args.workers) as pool:
        seqs = [s for s in pool.imap(extract, jobs) if s is not None]
    seqs = [s for s in seqs if s['seq_length'] == args.frames]
    assert seqs, 'no clips extracted'

    desc = {'seqs': seqs, 'frames': [f'{j:05d}.jpeg' for j in range(args.frames)]}
    with open(Path(args.dst) / 'description.json', 'w') as f:
        json.dump(desc, f, indent=1)
    print(f'wrote {len(seqs)} clips')


if __name__ == '__main__':
    main()

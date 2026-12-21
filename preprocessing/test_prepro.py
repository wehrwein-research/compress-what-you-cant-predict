#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "opencv-python",
# ]
# ///

"""
Preprocesses test videos into evaluation clips in two modes:

1. test_after: N clips from the test videos closest to the end of the train set
2. test_dispersed: N clips/video from M videos evenly sampled from all non-train videos

Usage:
    uv run test_prepro.py <world_size> <shard> <config>

Output structure:
    output_path/
        test_after/
            <second_offset>/
                0.jpeg, 1.jpeg, ...
        test_dispersed/
            <second_offset>/
                0.jpeg, 1.jpeg, ...
"""

import argparse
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


def extract_clip(
    cap: cv2.VideoCapture,
    clip_start: int,
    frames_per_clip: int,
    video_offset: int,
    fps: float,
    output_dir: Path,
    align=None,
) -> None:
    clip_offset = int(video_offset + clip_start / fps)
    clip_dir = output_dir / str(clip_offset)
    clip_dir.mkdir(parents=True, exist_ok=True)

    cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start)
    for j in range(frames_per_clip):
        ret, frame = cap.read()
        if not ret:
            break
        if align:
            frame = align(frame)
        cv2.imwrite(
            str(clip_dir / f'{j}.jpeg'),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )


def video_info(video_path: str, start_dt: datetime) -> tuple[cv2.VideoCapture, float, int, int] | None:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count == 0 or fps == 0:
        print(f'skipping {video_path}: bad frame count or fps')
        cap.release()
        return None
    video_dt = parse_video_timestamp(video_path)
    offset = seconds_since(start_dt, video_dt)
    return cap, fps, frame_count, offset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('world_size', type=int)
    parser.add_argument('shard', type=int)
    parser.add_argument('config', type=str)
    args = parser.parse_args()

    with open(args.config, 'rb') as f:
        config = tomllib.load(f)

    start_dt = datetime.fromisoformat(config['starting_date'])
    video_dir = config.get('video_dir', '')
    output_dir = Path(config['output_path'])
    aligner = load_aligner(config)

    def resolve(files):
        return [str(Path(video_dir) / f) if video_dir else f for f in files]

    # === test_after ===
    # N clips uniformly distributed across the test_after video list
    after = config['test_after']
    after_videos = resolve(after['files'])
    after_fpc = after['frames_per_clip']
    after_total = after['total_clips']
    after_dir = output_dir / 'test_after'

    n_after = len(after_videos)
    if n_after > 0 and after_total > 0:
        # evenly pick after_total videos from the list
        if after_total >= n_after:
            selected = list(range(n_after))
        else:
            step = n_after / after_total
            selected = [int(i * step) for i in range(after_total)]

        print(f'=== test_after ({len(selected)} clips from {n_after} videos) ===')
        for idx in selected:
            video_path = after_videos[idx]
            info = video_info(video_path, start_dt)
            if not info:
                continue
            cap, fps, frame_count, offset = info
            usable = frame_count - after_fpc
            if usable <= 0:
                cap.release()
                continue
            clip_start = usable // 2
            print(f'  {video_path}')
            extract_clip(cap, clip_start, after_fpc, offset, fps, after_dir, aligner and partial(aligner, video_path))
            cap.release()

    # === test_dispersed ===
    # N clips uniformly distributed across all non-train videos
    dispersed = config['test_dispersed']
    all_non_train = resolve(dispersed['files'])
    dispersed_fpc = dispersed['frames_per_clip']
    total_clips = dispersed['total_clips']
    dispersed_dir = output_dir / 'test_dispersed'

    n_all = len(all_non_train)
    if n_all > 0 and total_clips > 0:
        if total_clips >= n_all:
            selected = list(range(n_all))
        else:
            step = n_all / total_clips
            selected = [int(i * step) for i in range(total_clips)]

        # shard
        shard_size = len(selected) // args.world_size
        s_start = args.shard * shard_size
        s_end = s_start + shard_size if args.shard < args.world_size - 1 else len(selected)
        shard_selected = selected[s_start:s_end]

        print(f'=== test_dispersed ({len(shard_selected)} clips from {n_all} non-train videos) ===')
        for idx in shard_selected:
            video_path = all_non_train[idx]
            info = video_info(video_path, start_dt)
            if not info:
                continue
            cap, fps, frame_count, offset = info
            usable = frame_count - dispersed_fpc
            if usable <= 0:
                cap.release()
                continue
            clip_start = usable // 2
            print(f'  {video_path}')
            extract_clip(
                cap, clip_start, dispersed_fpc, offset, fps, dispersed_dir, aligner and partial(aligner, video_path)
            )
            cap.release()


if __name__ == '__main__':
    main()

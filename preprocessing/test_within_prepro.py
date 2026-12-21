#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "opencv-python",
# ]
# ///

"""
Extracts clips from training videos matching test_dispersed format.

Uses the [train] file list and [test_dispersed] clip params (total_clips,
frames_per_clip) from a split TOML. Uniformly selects videos and extracts
a clip from the middle of each.

Usage:
    uv run test_within_prepro.py <config>

Output structure:
    output_path/
        test_within/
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    args = parser.parse_args()

    with open(args.config, 'rb') as f:
        config = tomllib.load(f)

    start_dt = datetime.fromisoformat(config['starting_date'])
    video_dir = config.get('video_dir', '')
    total_clips = config['test_dispersed']['total_clips']
    frames_per_clip = config['test_dispersed']['frames_per_clip']
    output_dir = Path(config['output_path']) / 'test_within'
    aligner = load_aligner(config)

    # read the chosen held out video files made from train_prepro.py
    vid_file = Path(config['output_path']) / 'test_within_vids.txt'
    videos = vid_file.read_text().split()
    assert len(videos) == total_clips

    print(f'=== test_within ({len(videos)} train videos, {frames_per_clip} frames/clip) ===')
    for video_path in videos:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count == 0 or fps == 0:
            print(f'  skipping {video_path}: bad frame count or fps')
            cap.release()
            continue
        usable = frame_count - frames_per_clip
        if usable <= 0:
            print(f'  skipping {video_path}: too short ({frame_count} frames)')
            cap.release()
            continue
        video_dt = parse_video_timestamp(video_path)
        offset = seconds_since(start_dt, video_dt)
        clip_start = usable // 2
        print(f'  {video_path}')
        extract_clip(
            cap, clip_start, frames_per_clip, offset, fps, output_dir, aligner and partial(aligner, video_path)
        )
        cap.release()


if __name__ == '__main__':
    main()

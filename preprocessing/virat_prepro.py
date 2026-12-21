#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "opencv-python",
# ]
# ///
"""
Preprocess VIRAT videos into labeled frames for training.

Extracts frames at a configurable sample rate, resizes to 256x256,
and saves with a composite timestamp encoding a 3-level hierarchy:

  timestamp = video_id * (n_mid * n_bot) + mid_idx * n_bot + bot_idx

  - video_id: which video (top level)
  - mid_idx:  large subdivision within the video (middle level)
  - bot_idx:  small subdivision within the chunk (bottom level)

This matches the modular arithmetic the Prior model uses for bin
decomposition. Frame files are saved as {timestamp}.jpeg.

A manifest.txt is written listing all video files in order so that
video_id can be mapped back to filenames.

Usage:
  # Preprocess all videos in a directory
  python virat_prepro.py /path/to/virat/videos -o /path/to/output

  # Sample at 2fps instead of default 1fps
  python virat_prepro.py /path/to/virat/videos -o /path/to/output --sample_fps 2

  # Sharded for cluster (shard 0 of 4)
  python virat_prepro.py /path/to/virat/videos -o /path/to/output --shard 0 --world_size 4

  # Custom bin sizes
  python virat_prepro.py /path/to/virat/videos -o /path/to/output --n_mid 32 --n_bot 32
"""

import argparse
from pathlib import Path

import cv2


def extract_frames(
    video_path: str,
    video_id: int,
    output_dir: Path,
    sample_fps: float,
    n_mid: int,
    n_bot: int,
) -> int:
    """Extract frames from one video, save with composite timestamps.
    Returns number of frames saved."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0 or fps == 0:
        cap.release()
        return 0

    # Sample every N-th frame to hit target fps
    step = max(1, round(fps / sample_fps))
    sample_indices = list(range(0, total_frames, step))
    n_samples = len(sample_indices)
    slot_size = n_mid * n_bot
    saved = 0

    for i, frame_idx in enumerate(sample_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Map frame position to (mid_idx, bot_idx)
        pos = i * slot_size // n_samples  # position in [0, slot_size)
        mid_idx = pos // n_bot
        bot_idx = pos % n_bot
        timestamp = video_id * slot_size + mid_idx * n_bot + bot_idx

        frame = cv2.resize(frame, (256, 256))
        cv2.imwrite(
            str(output_dir / f'{timestamp}.jpeg'),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )
        saved += 1

    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser(description='Preprocess VIRAT videos into frames')
    parser.add_argument('video_dir', help='Directory containing .mp4 files')
    parser.add_argument('-o', '--output', required=True, help='Output directory for frames')
    parser.add_argument('--sample_fps', type=float, default=1.0, help='Frames per second to sample')
    parser.add_argument('--n_mid', type=int, default=64, help='Middle-level bin count per video')
    parser.add_argument('--n_bot', type=int, default=64, help='Bottom-level bin count per chunk')
    parser.add_argument('--shard', type=int, default=0, help='Shard index')
    parser.add_argument('--world_size', type=int, default=1, help='Total number of shards')
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect and sort all videos for deterministic ordering
    videos = sorted(video_dir.glob('*.mp4'))
    assert len(videos) > 0, f'No mp4 files found in {video_dir}'

    # Write manifest (full list, not just this shard)
    manifest_path = output_dir / 'manifest.txt'
    if args.shard == 0:
        with open(manifest_path, 'w') as f:
            for v in videos:
                f.write(f'{v.name}\n')

    # Shard
    shard_videos = videos[args.shard :: args.world_size]
    # Map each video to its global index (video_id)
    video_ids = {v.name: i for i, v in enumerate(videos)}

    slot_size = args.n_mid * args.n_bot
    print(f'{len(videos)} total videos, {len(shard_videos)} in shard {args.shard}')
    print(f'Bin structure: {len(videos)} videos x {args.n_mid} mid x {args.n_bot} bot')
    print(f'Slot size: {slot_size}, timestamp range: [0, {len(videos) * slot_size})')
    print(f'Sampling at {args.sample_fps} fps')

    total_saved = 0
    for v in shard_videos:
        vid = video_ids[v.name]
        n = extract_frames(str(v), vid, output_dir, args.sample_fps, args.n_mid, args.n_bot)
        total_saved += n
        print(f'  {v.name}: video_id={vid}, {n} frames')

    print(f'\nDone. {total_saved} frames saved to {output_dir}')


if __name__ == '__main__':
    main()

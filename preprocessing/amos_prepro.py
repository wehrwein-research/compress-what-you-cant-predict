#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# ///
"""
Preprocesses an AMOS-style dataset (pre-extracted 256x256 .jpg stills named
{seconds_since_origin}.jpg) into the TIMESCALE_DATA layout. Bypasses the
video-decoding path used by train_prepro.py / test_prepro.py.

Source: dir of zero-padded {seconds_offset}.jpg, one frame per file.
Output:
    output_path/
        train/<ts>.jpeg                # flat dir, fed to to_webdataset.py
        test_after/<ts>/0.jpeg         # one frame per timestamp dir
        test_dispersed/<ts>/0.jpeg     # one frame per timestamp dir

How the train / test_after / test_dispersed split is built
----------------------------------------------------------
The video pipeline (test_prepro.py) builds N CLIPS of M consecutive frames
each (reef/rane defaults: 50 clips x 1000 frames = 50,000 frames per split).
AMOS sources are sparse single stills (~1 frame/hour) with no consecutive
frames, so we DEGENERATE each "clip" into a single frame. The on-disk layout
is identical (<ts>/<idx>.jpeg) so the existing dataloaders work unchanged,
but each timestamp dir contains exactly one frame (0.jpeg) instead of 1000.
Default counts here are higher (500 each) to compensate, giving 500 frames
per split instead of 50,000.

1. Sort all source .jpg files by their integer timestamp (filename stem).
2. Pick a temporal cutoff at index `n * train_frac` (default 0.8).
3. train          = every frame BEFORE the cutoff (~80% of the dataset),
                    copied flat into train/{ts}.jpeg.
4. test_after     = the first `n_test_after` timestamps AFTER the cutoff
                    (default 500), each as a single-frame "clip"
                    test_after/<ts>/0.jpeg. Standard pipeline: 50 clips x
                    1000 consecutive frames from videos right after train.
                    Here: 500 single frames immediately after the cutoff.
                    Purpose: near-future generalization eval.
5. test_dispersed = `n_test_dispersed` timestamps (default 500) UNIFORMLY
                    spaced across the entire post-cutoff range, each as a
                    single-frame "clip" test_dispersed/<ts>/0.jpeg.
                    Standard pipeline: 50 clips x 1000 consecutive frames
                    from non-train videos. Here: 500 single frames evenly
                    distributed post-cutoff. Used by the training loop as
                    val (driver.py points val_data at this dir).

Usage:
    uv run preprocessing/amos_prepro.py \\
        --src data/webcam/amos/preprocessed_data/<name> \\
        --dst data/timescale/<name>
"""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True, type=Path)
    p.add_argument('--dst', required=True, type=Path)
    p.add_argument('--train_frac', type=float, default=0.8)
    p.add_argument('--n_test_after', type=int, default=500)
    p.add_argument('--n_test_dispersed', type=int, default=500)
    args = p.parse_args()

    files = sorted(args.src.glob('*.jpg'), key=lambda f: int(f.stem))
    assert files, f'no .jpg in {args.src}'
    n = len(files)
    cutoff = int(n * args.train_frac)

    train_files = files[:cutoff]
    post_files = files[cutoff:]
    assert len(post_files) >= max(args.n_test_after, args.n_test_dispersed), (
        f'post-cutoff has {len(post_files)}, need >= {max(args.n_test_after, args.n_test_dispersed)}'
    )

    test_after_files = post_files[: args.n_test_after]

    step = len(post_files) / args.n_test_dispersed
    test_dispersed_files = [post_files[int(i * step)] for i in range(args.n_test_dispersed)]

    print(
        f'total={n} cutoff={cutoff} '
        f'train={len(train_files)} test_after={len(test_after_files)} '
        f'test_dispersed={len(test_dispersed_files)}'
    )

    train_dir = args.dst / 'train'
    train_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(train_files):
        ts = int(f.stem)
        shutil.copyfile(f, train_dir / f'{ts}.jpeg')
        if (i + 1) % 5000 == 0:
            print(f'  train {i + 1}/{len(train_files)}')
    print(f'train -> {train_dir} ({len(train_files)} files)')

    test_after_dir = args.dst / 'test_after'
    for f in test_after_files:
        ts = int(f.stem)
        clip_dir = test_after_dir / str(ts)
        clip_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, clip_dir / '0.jpeg')
    print(f'test_after -> {test_after_dir} ({len(test_after_files)} clips)')

    test_dispersed_dir = args.dst / 'test_dispersed'
    for f in test_dispersed_files:
        ts = int(f.stem)
        clip_dir = test_dispersed_dir / str(ts)
        clip_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, clip_dir / '0.jpeg')
    print(f'test_dispersed -> {test_dispersed_dir} ({len(test_dispersed_files)} clips)')


if __name__ == '__main__':
    main()

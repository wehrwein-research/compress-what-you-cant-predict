"""Per-video camera alignment against a training-window anchor.

For every video in a preprocessing config, sample a few frames (start, middle, end),
match SIFT features against an anchor image and fit a partial affine (shift, rotation,
uniform scale) with RANSAC. The fitted matrix maps the video's pixels onto the anchor,
so it is exactly the warp to apply before resizing. Everything is in native resolution.

One JSON line per video goes to <out_dir>/shard_<k>.jsonl; drift_resolve.py merges the
shards, picks one transform per video and plots the table for review.

--masks <file.toml> keeps burnt-in overlays (timestamps, logos, weather boxes) out of the
fit; they never move, so matching on them pulls every fit towards the identity:
    ignore = [[x0, y0, x1, y1], ...]  # native pixels

Each anchor keypoint keeps only its best match: repeated texture (rows of identical
windows) otherwise lets RANSAC accept a degenerate fit that squashes many matches onto
one point.

    uv run preprocessing/drift_table.py <world_size> <shard> <config.toml> <out_dir> [--masks f]
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tomllib

SAMPLES = [0.05, 0.5, 0.95]  # where in each video to measure, as a fraction of its length
ANCHOR_FRAMES = 9  # median over this many frames of the anchor video removes traffic and boats
RATIO = 0.8  # Lowe's ratio test
FEATURES = 10_000
RANSAC_PX = 3.0


def parse_video_timestamp(name):
    return datetime.strptime(Path(name).name[:13], '%y%m%d_%H%M%S')


def all_videos(config):
    names = set(config['train']['files'])
    for split in ('test_after', 'test_dispersed'):
        names |= set(config.get(split, {}).get('files', []))
    return sorted(names, key=parse_video_timestamp)


def pick_anchor(config):
    """The training video starting closest to noon, nearest the middle of the training window."""
    train = sorted(config['train']['files'], key=parse_video_timestamp)
    t0, t1 = parse_video_timestamp(train[0]), parse_video_timestamp(train[-1])
    mid = t0 + (t1 - t0) / 2
    return min(train, key=lambda f: (abs(parse_video_timestamp(f).hour - 12), abs(parse_video_timestamp(f) - mid)))


def read_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if ok else None


def anchor_image(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = [read_frame(cap, int(i)) for i in np.linspace(0, n - 1, ANCHOR_FRAMES + 2)[1:-1]]
    cap.release()
    frames = [f for f in frames if f is not None]
    assert frames, f'could not read anchor {path}'
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def ignore_mask(shape, boxes):
    m = np.full(shape, 255, np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = 0
    return m


class Matcher:
    def __init__(self, anchor, ignore=()):
        self.sift = cv2.SIFT_create(nfeatures=FEATURES)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.mask = ignore_mask(anchor.shape, ignore)
        self.kp, self.des = self.sift.detectAndCompute(self.clahe.apply(anchor), self.mask)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def fit(self, gray):
        """Partial affine mapping gray onto the anchor, and how well it is supported."""
        assert gray.shape == self.mask.shape, f'{gray.shape} vs anchor {self.mask.shape}'
        kp, des = self.sift.detectAndCompute(self.clahe.apply(gray), self.mask)
        if des is None or len(kp) < 10:
            return None, 0, 0
        pairs = self.bf.knnMatch(des, self.des, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < RATIO * n.distance]
        best = {}
        for m in good:
            if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
                best[m.trainIdx] = m
        good = list(best.values())
        if len(good) < 10:
            return None, len(good), 0
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = np.float32([self.kp[m.trainIdx].pt for m in good])
        M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
        if M is None:
            return None, len(good), 0
        return M, len(good), int(mask.sum())


def measure(path, matcher):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    samples = []
    for frac in SAMPLES:
        idx = int(frac * (n - 1))
        gray = read_frame(cap, idx) if n > 0 else None
        if gray is None:
            continue
        M, matches, inliers = matcher.fit(gray)
        samples.append(
            {
                'frame': idx,
                'seconds': idx / fps,
                'luma': float(gray.mean()),
                'matches': matches,
                'inliers': inliers,
                'M': None if M is None else M.tolist(),
            }
        )
    cap.release()
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument('world_size', type=int)
    p.add_argument('shard', type=int)
    p.add_argument('config')
    p.add_argument('out_dir')
    p.add_argument('--masks', default=None, help='toml with ignore boxes in native pixels')
    args = p.parse_args()

    with open(args.config, 'rb') as f:
        config = tomllib.load(f)
    video_dir = Path(config.get('video_dir', ''))  # files may be full paths instead
    start_dt = datetime.fromisoformat(config['starting_date'])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    anchor = pick_anchor(config)
    anchor_img = anchor_image(str(video_dir / anchor))
    if args.shard == 0:
        cv2.imwrite(str(out_dir / 'anchor.png'), anchor_img)
        if args.masks:
            (out_dir / 'masks.toml').write_text(Path(args.masks).read_text())
        (out_dir / 'anchor.txt').write_text(Path(anchor).name + '\n')
    masks = {}
    if args.masks:
        with open(args.masks, 'rb') as f:
            masks = tomllib.load(f)
    matcher = Matcher(anchor_img, masks.get('ignore', ()))

    videos = all_videos(config)[args.shard :: args.world_size]
    with open(out_dir / f'shard_{args.shard}.jsonl', 'w') as out:
        for i, name in enumerate(videos):
            t = (parse_video_timestamp(name) - start_dt).total_seconds()
            row = {'file': Path(name).name, 't': int(t), 'samples': measure(str(video_dir / name), matcher)}
            out.write(json.dumps(row) + '\n')
            out.flush()
            best = max((s['inliers'] for s in row['samples']), default=0)
            print(f'[{i + 1}/{len(videos)}] {name}  best inliers={best}', flush=True)


if __name__ == '__main__':
    main()

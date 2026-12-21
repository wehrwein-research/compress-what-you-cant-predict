"""Camera drift per split vs a training-window reference.

Two guards against false positives: only daylight clips are compared (a night clip
against a day reference correlates on lit windows, not on the scene), and the
correlation runs on gradient magnitude rather than luma, so a change in lighting
does not read as a change in pose.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get('TIMESCALE_DATA', 'data/timescale'))
SPLITS = ['test_within', 'test_after', 'test_dispersed']
FRAMES = [0, 200, 400, 600, 800]
DAY_LUMA = 60.0  # below this the scene is night-lit and its structure is not comparable


def background(clip):
    stack = []
    for i in FRAMES:
        f = clip / f'{i}.jpeg'
        if f.exists():
            stack.append(np.asarray(Image.open(f).convert('L'), dtype=np.float32))
    return np.median(np.stack(stack), axis=0) if stack else None


def structure(a):
    """Gradient magnitude, contrast-normalised: what the scene looks like, not how lit."""
    gy, gx = np.gradient(a)
    g = np.hypot(gx, gy)
    return (g - g.mean()) / (g.std() + 1e-6)


def phase_shift(ref, img, win):
    A = np.fft.rfft2(ref * win)
    B = np.fft.rfft2(img * win)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-9
    r = np.fft.irfft2(R, s=ref.shape)
    dy, dx = np.unravel_index(np.argmax(r), r.shape)
    h, w = ref.shape
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return float(dx), float(dy), float(r.max())


out = {}
for ds in sys.argv[1:]:
    day = {}
    for split in SPLITS:
        d = ROOT / ds / split
        if not d.is_dir():
            continue
        clips = sorted((c for c in d.iterdir() if c.is_dir()), key=lambda c: int(c.name))
        rows = []
        for c in clips:
            b = background(c)
            if b is not None:
                rows.append({'t': int(c.name), 'luma': float(b.mean()), 'bg': b})
        kept = [r for r in rows if r['luma'] >= DAY_LUMA]
        day[split] = kept
        print(f'{ds} {split}: {len(kept)}/{len(rows)} daylight clips', file=sys.stderr)

    ref = np.median(np.stack([structure(r['bg']) for r in day['test_within']]), axis=0)
    h, w = ref.shape
    win = np.outer(np.hanning(h), np.hanning(w))

    out[ds] = {'frame': [w, h], 'splits': {}}
    for split, rows in day.items():
        res = []
        for r in rows:
            dx, dy, peak = phase_shift(ref, structure(r['bg']), win)
            res.append(
                {'t': r['t'], 'dx': dx, 'dy': dy, 'peak': peak, 'mag': float(np.hypot(dx, dy)), 'luma': r['luma']}
            )
        out[ds]['splits'][split] = res

print(json.dumps(out))

# Runs on the head node without a checkout (cv2's libGL is missing there):
#
#   ssh cluster '<repo>/.venv/bin/python - bridge_52wks madriver_52wks' \
#       < evaluation/measure_drift.py > drift.json

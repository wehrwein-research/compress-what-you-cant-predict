"""Warp native-resolution frames onto a dataset's anchor before they are resized.

A split TOML opts in with `transforms = "<path to drift_resolve.py transforms.json>"`;
without it, load_aligner returns None and extraction is unchanged. The fixed crop box
from the table is applied to every frame, so the framing is identical across the dataset.
Frames that moved more than the crop allows get replicated edges.
"""

import json
from pathlib import Path

import cv2
import numpy as np


class Aligner:
    def __init__(self, path):
        with open(path) as f:
            table = json.load(f)
        self.M = {name: np.float32(v['M']) for name, v in table['videos'].items()}
        self.w, self.h = table['size']
        if 'box' in table:  # [x0, y0, x1, y1], cut per edge
            self.box = tuple(table['box'])
        else:  # older tables: the same crop from every edge
            cx, cy = table['crop']
            self.box = (cx, cy, self.w - cx, self.h - cy)

    def __call__(self, video_path, frame):
        assert frame.shape[1::-1] == (self.w, self.h), f'{video_path}: {frame.shape} vs {self.w}x{self.h}'
        M = self.M[Path(video_path).name]
        frame = cv2.warpAffine(frame, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = self.box
        return frame[y0:y1, x0:x1]


def load_aligner(config):
    return Aligner(config['transforms']) if 'transforms' in config else None

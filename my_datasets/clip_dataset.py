"""Clip dataset: loads frame sequences from test_within directories.

Expected layout:
    root/
        <second_offset>/
            0.jpeg, 1.jpeg, ...
        <second_offset>/
            0.jpeg, 1.jpeg, ...
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image


class ClipDataset(Dataset):
    """Loads video clips from dir/<timestamp>/{0,1,...}.jpeg layout."""

    def __init__(self, root: str):
        self.clips = sorted(
            [d for d in Path(root).iterdir() if d.is_dir()],
            key=lambda d: int(d.name),
        )
        assert len(self.clips) > 0, f'no clip directories in {root}'

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        clip_dir = self.clips[idx]
        frames = sorted(clip_dir.glob('*.jpeg'), key=lambda p: int(p.stem))
        images = torch.stack([read_image(str(f)) for f in frames])
        timestamp = int(clip_dir.name)
        return images, timestamp


def create_dataloader(dir: str, batch_size: int = 1, **_):
    return DataLoader(
        ClipDataset(dir),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

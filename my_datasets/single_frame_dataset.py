import os
import tarfile
from functools import partial
from pathlib import Path

import torch
import webdataset as wds
from torch.utils.data import DataLoader, Dataset
from torchvision.io import decode_jpeg, read_image
from torchvision.transforms.v2.functional import resize

CACHE_FILE = '.sample_count'


def count_samples(dir: str) -> int:
    root = Path(dir)
    cache = root / CACHE_FILE
    if cache.exists():
        return int(cache.read_text().strip())
    shards = sorted(root.glob('*.tar'))
    if shards:
        total = 0
        for s in shards:
            with tarfile.open(s) as tf:
                total += sum(1 for m in tf if m.name.endswith('.jpeg'))
    else:
        total = sum(1 for _ in root.rglob('*.jpeg'))
    cache.write_text(str(total))
    return total


def has_jpeg(sample):
    return len(sample.get('jpeg', b'')) > 0


def fit(image, size):
    """Resize a (C, H, W) uint8 frame to size=(H, W); frames already that size pass through."""
    if size is None or tuple(image.shape[1:]) == tuple(size):
        return image
    return resize(image, list(size), antialias=True)


def decode_sample(sample, size=None):
    jpeg_bytes = sample['jpeg']
    if isinstance(jpeg_bytes, str):
        jpeg_bytes = jpeg_bytes.encode()
    image = decode_jpeg(torch.frombuffer(bytearray(jpeg_bytes), dtype=torch.uint8))
    timestamp = int(float(sample['__key__']))
    return fit(image, size), timestamp


def collate(batch):
    return torch.stack([x[0] for x in batch]), torch.tensor([x[1] for x in batch])


class FrameDataset(Dataset):
    """Loads frames from dir/<timestamp_dir>/<index>.jpeg layout."""

    def __init__(self, dir: str, size=None):
        self.size = size
        self.samples = []
        root = Path(dir)
        for ts_dir in sorted(root.iterdir()):
            if not ts_dir.is_dir():
                continue
            timestamp = int(ts_dir.name)
            for f in sorted(ts_dir.glob('*.jpeg')):
                self.samples.append((f, timestamp))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, timestamp = self.samples[idx]
        return fit(read_image(str(path)), self.size), timestamp


def create_dataloader(dir: str, batch_size: int, rank: int = 0, size=None):
    """size=(H, W) resizes every frame to the model resolution; None keeps frames as stored."""
    shards = sorted(str(p) for p in Path(dir).glob('*.tar'))
    if shards:
        cache_dir = os.environ.get('DATA_CACHE')
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
        dataset = (
            wds.WebDataset(
                shards,
                shardshuffle=len(shards),
                cache_dir=cache_dir,
                nodesplitter=wds.split_by_node,
                verbose=True,
                handler=wds.warn_and_continue,
            )
            .shuffle(10_000)
            .select(has_jpeg)
            .map(partial(decode_sample, size=size))
        )
        return wds.WebLoader(dataset, batch_size=batch_size, num_workers=min(4, len(shards)), collate_fn=collate)
    return DataLoader(
        FrameDataset(dir, size),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate,
        pin_memory=True,
    )

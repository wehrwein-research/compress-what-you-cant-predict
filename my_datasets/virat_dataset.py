"""VIRAT frame dataset with 3-level temporal binning (webdataset format).

Loads frames from webdataset tar shards. Each sample's __key__ encodes
a 3-level hierarchy:

  timestamp = video_id * (n_mid * n_bot) + mid_idx * n_bot + bot_idx

The dataset returns (image, timestamp) matching the interface used by
the existing training code. The Prior model decomposes the timestamp
into bins via modular arithmetic using bin_frames:

  bin_frames = [n_videos * n_mid * n_bot, n_mid * n_bot, n_bot, 1]

  Level 0 (video):  timestamp // (n_mid * n_bot)
  Level 1 (middle): (timestamp % (n_mid * n_bot)) // n_bot
  Level 2 (bottom): timestamp % n_bot
"""

from my_datasets.single_frame_dataset import has_jpeg

import os
from pathlib import Path

import torch
import webdataset as wds
from torchvision.io import decode_jpeg


def decode_sample(sample):
    jpeg_bytes = sample['jpeg']
    if isinstance(jpeg_bytes, str):
        jpeg_bytes = jpeg_bytes.encode()
    image = decode_jpeg(torch.frombuffer(bytearray(jpeg_bytes), dtype=torch.uint8))
    timestamp = int(sample['__key__'])
    return image, timestamp


def collate(batch):
    return (
        torch.stack([x[0] for x in batch]),
        torch.tensor([x[1] for x in batch]),
    )


def create_dataloader(frame_dir: str, batch_size: int, rank: int = 0) -> wds.WebLoader:
    shards = sorted(str(p) for p in Path(frame_dir).glob('*.tar'))
    assert len(shards) > 0, f'No .tar shards found in {frame_dir}'
    cache_dir = os.environ.get('DATA_CACHE')
    dataset = (
        wds.WebDataset(
            shards,
            shardshuffle=True,
            cache_dir=cache_dir,
            nodesplitter=wds.split_by_node,
            verbose=True,
            handler=wds.warn_and_continue,
        )
        .shuffle(10_000)
        .select(has_jpeg)
        .map(decode_sample)
    )
    return wds.WebLoader(dataset, batch_size=batch_size, num_workers=4, collate_fn=collate)


def bin_frames_for_config(n_videos: int, n_mid: int = 64, n_bot: int = 64) -> list[int]:
    """Compute bin_frames for the Prior model config.

    Returns [total, slot_size, n_bot, 1] matching the Prior's
    modular arithmetic decomposition.

    Usage in config:
      [prior]
      bin_sizes = [n_videos, n_mid, n_bot]
      bin_frames = bin_frames_for_config(n_videos, n_mid, n_bot)
    """
    slot = n_mid * n_bot
    return [n_videos * slot, slot, n_bot, 1]

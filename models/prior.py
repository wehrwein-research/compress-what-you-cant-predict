import torch
import torch.nn as nn
from torch import Tensor

from models.common import init_param


class Prior(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        bin_sizes: list[int] | None = None,
        bin_frames: list[int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        _bin_sizes = torch.as_tensor(bin_sizes or [4, 365, 24])
        _bin_frames = torch.as_tensor(bin_frames or [126_144_000, 31_536_000, 86_400, 3_600])
        numlvls = _bin_sizes.shape[0]
        maxbins = _bin_sizes.max() + 1

        self.embeddings = init_param(numlvls, maxbins, embed_dim)
        self.register_buffer('bin_sizes', _bin_sizes)
        self.register_buffer('bin_frames', _bin_frames)
        self.maxbins = maxbins

    def div(self, t, slow, fast):
        rem = torch.remainder(t, self.bin_frames[slow])
        idx = torch.div(rem, self.bin_frames[fast], rounding_mode='floor')
        return self.embeddings[slow, idx]

    def interpolate(self, t, slow, fast):
        rem = torch.remainder(t, self.bin_frames[slow])
        bin_idx = torch.div(rem, self.bin_frames[fast], rounding_mode='floor').to(dtype=torch.long)
        fast_rem = torch.remainder(rem, self.bin_frames[fast])
        scalar = (fast_rem / self.bin_frames[fast].to(dtype=torch.bfloat16)).view(-1, 1)
        lower = self.embeddings[slow, bin_idx]
        upper = self.embeddings[slow, (bin_idx + 1) % self.bin_sizes[slow]]
        return (1 - scalar) * lower + scalar * upper

    def embed(self, timestamp: Tensor) -> Tensor:
        t0 = self.interpolate(timestamp, 0, 1)
        t1 = self.interpolate(timestamp, 1, 2)
        t2 = self.interpolate(timestamp, 2, 3)
        return torch.stack([t0, t1, t2], dim=1)

    def forward(self, t: Tensor) -> Tensor:
        return self.embed(t)

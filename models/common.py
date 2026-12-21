import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


def SDPA(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    out = F.scaled_dot_product_attention(q, k, v, scale=scale)
    return rearrange(out, 'b h s v -> b s (h v)')


def precompute_rope_freqs(head_dim: int, max_seq: int = 4096) -> Tensor:
    assert head_dim % 2 == 0
    theta = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(max_seq).float(), theta)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: Tensor, freqs: Tensor) -> Tensor:
    assert x.shape[2] <= freqs.shape[0], f'sequence length {x.shape[2]} exceeds RoPE table {freqs.shape[0]}'
    x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    out = torch.view_as_real(x_c * freqs[: x.shape[2]]).flatten(3)
    return out.type_as(x)


def make_sinusoidal_pos_emb(num_tokens: int, dim: int) -> Tensor:
    assert dim % 2 == 0
    pos = torch.arange(num_tokens, dtype=torch.float32)
    i = torch.arange(dim // 2, dtype=torch.float32)
    angles = pos[:, None] / (10000.0 ** (2 * i[None, :] / dim))
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def sinusoidal_timestep_embedding(t: Tensor, dim: int) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([args.cos(), args.sin()], dim=-1)


def init_param(*shape) -> nn.Parameter:
    u = torch.zeros(*shape)
    if len(list(shape)) > 1:
        torch.nn.init.xavier_normal_(u)
    else:
        torch.nn.init.normal_(u)
    return nn.Parameter(u)


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight

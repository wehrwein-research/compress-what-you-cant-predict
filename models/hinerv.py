"""HiNeRV — hierarchical neural representation for video.

Fits a single clip by decoding a learned multi-resolution feature grid through a
stack of upsampling + ConvNeXt stages, injecting a parameter-efficient
temporal-local grid encoding at every scale. Compression comes afterwards from
quantizing + entropy-coding the weights; training is pure reconstruction.

Reference: Kwan et al., "HiNeRV: Video Compression with Hierarchical
Encoding-based Neural Representation", NeurIPS 2023.
https://arxiv.org/abs/2306.09818  /  https://github.com/hmkx/HiNeRV

Tensors are channels-last (N, T, H, W, C) internally so the blocks are plain
linears over the last axis; we convert to/from the repo's (N, C, T, H, W) at the
boundaries. Instead of HiNeRV's spatial patch tiling, `forward(frame_idx=...)`
decodes an arbitrary subset of frames — everything after the encodings is
per-frame, so training samples a few frames per step and eval streams chunks.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(c):
    """LayerNorm over the channel axis, no learnable affine (HiNeRV default)."""
    return nn.LayerNorm(c, elementwise_affine=False, eps=1e-6)


def grid(*shape, init=1e-3):
    return nn.Parameter(torch.empty(shape).uniform_(-init, init))


def qdq(v, bits):
    """Quantize-dequantize: symmetric uniform with a per-tensor scale.
    Returns (dequantized values, integer symbols)."""
    qmax = 2 ** (bits - 1) - 1
    scale = v.abs().max().clamp(min=1e-12) / qmax
    q = (v / scale).round().clamp(-qmax, qmax)
    return q * scale, q


def quantize(state, bits=8):
    """Quantize a state dict. Returns the dequantized weights and the coded
    size in bits — empirical Shannon entropy of each tensor's quantized
    symbols, plus one fp32 scale per tensor."""
    out, total_bits = {}, 0.0
    for k, v in state.items():
        out[k], q = qdq(v, bits)
        _, counts = q.unique(return_counts=True)
        p = counts.float() / q.numel()
        total_bits += -(p * p.log2()).sum().item() * q.numel() + 32
    return out, total_bits


# ---- encodings ------------------------------------------------------------


class HierarchicalEncoding(nn.Module):
    """Base feature grid: `levels` grids at geometrically shrinking resolutions,
    each trilinearly upsampled to the base size and concatenated over channels.
    The grids' temporal axis (`base_t`) is far shorter than the clip and gets
    stretched to `t` frames by the interpolation — the grid is the biggest thing
    stored, so this is where the rate savings come from."""

    def __init__(self, base_size, channels, levels=2, base_t=150, init=1e-3):
        super().__init__()
        self.base_size = base_size
        _, h0, w0 = base_size
        self.grids = nn.ParameterList(
            grid(1, channels, max(base_t >> i, 1), max(h0 >> i, 1), max(w0 >> i, 1), init=init) for i in range(levels)
        )
        self.out_channels = channels * levels

    def forward(self, frame_idx=None):
        ups = [F.interpolate(g, self.base_size, mode='trilinear', align_corners=False) for g in self.grids]
        x = torch.cat(ups, dim=1).permute(0, 2, 3, 4, 1)  # NCTHW -> NTHWC
        return x if frame_idx is None else x[:, frame_idx]


class TemporalLocalEncoding(nn.Module):
    """HiNeRV's per-stage encoding. A multi-level *temporal* grid emits a small
    (sh x sw) spatial pattern for each frame; that pattern is tiled across the
    upsampled feature map. Factorizing (T, H, W) into time x local-cell keeps the
    encoding tiny while still injecting fresh high-frequency detail at each scale.

    The encoding for output voxel (t, y, x) is pattern(t)[y % sh, x % sw], which
    is exactly what tiling an (sh, sw) block across the pre-upsample grid yields.
    """

    def __init__(self, t_size, scale, channels, out_channels, levels=3, init=1e-3):
        super().__init__()
        self.t_size, self.channels = t_size, channels
        self.sh, self.sw = scale
        self.grids = nn.ParameterList(
            grid(max(t_size >> i, 1), self.sh * self.sw * channels, init=init) for i in range(levels)
        )
        self.linear = nn.Linear(channels * levels, out_channels)

    def forward(self, h_in, w_in, frame_idx=None):
        feats = []
        for g in self.grids:
            g = F.interpolate(g.t()[None], self.t_size, mode='linear', align_corners=False)
            feats.append(g[0].t().view(self.t_size, self.sh * self.sw, self.channels))
        x = torch.cat(feats, dim=-1)
        if frame_idx is not None:
            x = x[frame_idx]
        t, c = x.shape[0], self.linear.out_features
        x = self.linear(x).view(t, self.sh, self.sw, c)
        x = x[:, None, :, None, :, :].expand(t, h_in, self.sh, w_in, self.sw, c)
        return x.reshape(1, t, h_in * self.sh, w_in * self.sw, c)


# ---- layers ---------------------------------------------------------------


def _frames_in(x):
    """(N, T, H, W, C) -> (N*T, C, H, W) for per-frame 2D convs."""
    n, t, h, w, c = x.shape
    return x.reshape(n * t, h, w, c).permute(0, 3, 1, 2), (n, t)


def _frames_out(x, nt):
    n, t = nt
    return x.permute(0, 2, 3, 1).reshape(n, t, *x.shape[2:], x.shape[1])


class Upsampler(nn.Module):
    """LayerNorm + spatial trilinear upsampling by `scale` (channels-last)."""

    def __init__(self, channels, scale):
        super().__init__()
        self.norm = norm(channels)
        self.sh, self.sw = scale

    def forward(self, x):
        n, t, h, w, c = x.shape
        x = self.norm(x).permute(0, 4, 1, 2, 3)
        x = F.interpolate(x, (t, h * self.sh, w * self.sw), mode='trilinear', align_corners=False)
        return x.permute(0, 2, 3, 4, 1)


class Block(nn.Module):
    """ConvNeXt-style block (kernel > 1) or pointwise MLP (kernel == 1), with a
    pre-norm inverted bottleneck and a residual when in/out channels match."""

    def __init__(self, c_in, c_out, hidden, kernel):
        super().__init__()
        self.dwconv = nn.Conv2d(c_in, c_in, kernel, padding='same', groups=c_in, bias=False) if kernel > 1 else None
        self.norm = norm(c_in)
        self.fc1 = nn.Linear(c_in, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, c_out, bias=False)
        self.residual = c_in == c_out

    def forward(self, x):
        y = x
        if self.dwconv is not None:
            f, nt = _frames_in(x)
            y = _frames_out(self.dwconv(f), nt)
        y = self.fc2(F.gelu(self.fc1(self.norm(y))))
        return x + y if self.residual else y


# ---- full model -----------------------------------------------------------


class HiNeRV(nn.Module):
    """Single-clip HiNeRV. `forward()` regenerates the whole clip from the grids."""

    def __init__(
        self,
        t,
        h,
        w,
        channels=128,
        grid_channels=2,
        enc_channels=4,
        base_t=150,
        base_levels=2,
        enc_levels=3,
        scales=((4, 4), (2, 2), (2, 2), (2, 2)),
        depths=(3, 3, 3, 1),
        exps=(4, 4, 4, 1),
        kernels=(3, 3, 3, 3),
        channels_reduce=2.0,
        channels_min=16,
        grid_init=1e-3,
    ):
        super().__init__()
        assert len(scales) == len(depths) == len(exps) == len(kernels)
        sh, sw = (math.prod(s[0] for s in scales), math.prod(s[1] for s in scales))
        assert h % sh == 0 and w % sw == 0, f'({h},{w}) not divisible by spatial upsampling ({sh},{sw})'
        self.t, self.h, self.w = t, h, w

        base_size = (t, h // sh, w // sw)
        self.encoding = HierarchicalEncoding(base_size, grid_channels, base_levels, base_t, init=grid_init)
        self.stem = nn.Linear(self.encoding.out_channels, channels)

        self.stages = nn.ModuleList()
        c_in = channels
        for i, scale in enumerate(scales):
            c_out = channels if i == 0 else max(int(c_in / channels_reduce), channels_min)
            hidden = int(c_out * exps[i])
            blocks = nn.ModuleList(
                Block(c_in if j == 0 else c_out, c_out, hidden, kernels[i]) for j in range(depths[i])
            )
            stage = nn.ModuleDict(
                {
                    'up': Upsampler(c_in, scale),
                    'enc': TemporalLocalEncoding(t, scale, enc_channels, c_in, enc_levels, init=grid_init),
                    'blocks': blocks,
                }
            )
            self.stages.append(stage)
            c_in = c_out

        self.head = nn.Linear(c_in, 3)

    def forward(self, target=None, frame_idx=None):
        x = self.stem(self.encoding(frame_idx))
        for s in self.stages:
            h_in, w_in = x.shape[2], x.shape[3]
            x = s['up'](x) + s['enc'](h_in, w_in, frame_idx)
            for block in s['blocks']:
                x = block(x)
        recon = self.head(x).sigmoid().permute(0, 4, 1, 2, 3)  # NTHW3 -> N3THW
        if target is None:
            return recon
        return recon, (recon - target).square().mean()

    def param_bpp(self, bits_per_param=16):
        """Crude rate proxy: storing every weight at `bits_per_param` bits,
        amortized over the pixels of the clip (before quantization/entropy)."""
        n = sum(p.numel() for p in self.parameters())
        return n * bits_per_param / (self.t * self.h * self.w)

    @classmethod
    def from_config(cls, config, t, h, w):
        c = config['hinerv']
        return cls(
            t=t,
            h=h,
            w=w,
            channels=c['channels'],
            grid_channels=c['grid_channels'],
            enc_channels=c['enc_channels'],
            base_t=c['base_t'],
            base_levels=c['base_levels'],
            enc_levels=c['enc_levels'],
            scales=[tuple(s) for s in c['scales']],
            depths=tuple(c['depths']),
            exps=tuple(c['exps']),
            kernels=tuple(c['kernels']),
            channels_reduce=c.get('channels_reduce', 2.0),
            channels_min=c.get('channels_min', 16),
            grid_init=c.get('grid_init', 1e-3),
        )

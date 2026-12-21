"""C3 neural video compression — per-clip overfitting codec.

Hierarchical 3D latent grids decoded through a compact synthesis network,
with rate estimated by a 3D autoregressive entropy model.

Reference: Kim et al., "C3: High-performance and Low-complexity Neural
Compression from a Single Image or Video", CVPR 2024.
https://github.com/google-deepmind/c3_neural_compression
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- quantization --------------------------------------------------------


def soft_round(x, temp):
    """Differentiable rounding: identity-ish at high temp, hard at low."""
    if temp < 1e-8:
        return x.round()
    floor = x.floor()
    return floor + torch.sigmoid((x - floor - 0.5) / temp)


def ste(x, temp):
    """Forward = round(soft_round(x)), backward through soft_round."""
    sr = soft_round(x, temp)
    return sr + (sr.round() - sr).detach()


# ---- entropy math ---------------------------------------------------------


def _laplace_cdf(z):
    return 0.5 + 0.5 * z.sign() * (1 - (-z.abs()).exp())


def integrated_laplace_log_prob(x, loc, log_scale):
    """log P(x-0.5 < X < x+0.5) for X ~ Laplace(loc, exp(log_scale))."""
    s = log_scale.exp().clamp(min=1e-6)
    return (_laplace_cdf((x + 0.5 - loc) / s) - _laplace_cdf((x - 0.5 - loc) / s)).clamp(min=1e-10).log()


# ---- layers ---------------------------------------------------------------


class CausalConv3d(nn.Module):
    """Conv3d with (t, y, x) raster-scan causal mask."""

    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.pad = k // 2
        self.weight = nn.Parameter(torch.empty(c_out, c_in, k, k, k))
        self.bias = nn.Parameter(torch.zeros(c_out))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # raster-scan: (t,y,x) < (center,center,center) is visible
        mask = torch.zeros(1, 1, k, k, k)
        c = k // 2
        for t in range(k):
            for y in range(k):
                for x in range(k):
                    if (t, y, x) < (c, c, c):
                        mask[0, 0, t, y, x] = 1
        self.register_buffer('mask', mask)

    def forward(self, x):
        return F.conv3d(x, self.weight * self.mask, self.bias, padding=self.pad)


# ---- model components -----------------------------------------------------


class LatentGrids(nn.Module):
    """Hierarchical 3D grids at decreasing spatiotemporal resolutions."""

    def __init__(self, t, h, w, n=7, q_step=0.3, gain_exp=1.0, b=1):
        super().__init__()
        self.n, self.q_step = n, q_step
        gains = [2.0 ** (i * gain_exp) for i in range(n)]
        self.register_buffer('gains', torch.tensor(gains))
        self.grids = nn.ParameterList(
            [nn.Parameter(torch.randn(b, 1, max(t >> i, 1), max(h >> i, 1), max(w >> i, 1)) * 0.01) for i in range(n)]
        )

    def forward(self, t, h, w, mode='noise', temp=1.0):
        stacked, q_grids = [], []
        for i, grid in enumerate(self.grids):
            z = grid * self.gains[i] / self.q_step
            if mode == 'noise':
                z = soft_round(z, temp) + (torch.rand_like(z) - 0.5)
            elif mode == 'ste':
                z = ste(z, temp)
            elif mode == 'round':
                z = z.round()
            q_grids.append(z)
            up = F.interpolate(z * self.q_step, (t, h, w), mode='trilinear', align_corners=False)
            stacked.append(up)
        return torch.cat(stacked, dim=1), q_grids


class Synthesis(nn.Module):
    """Compact 3D CNN: 1x1x1 MLP backbone + zero-init residual 3x3x3 convs."""

    def __init__(self, c_in, hidden=(18, 18), n_res=2, c_out=3):
        super().__init__()
        dims = [c_in, *hidden, c_out]
        self.mlp = nn.ModuleList([nn.Conv3d(a, b, 1) for a, b in zip(dims, dims[1:])])
        self.res = nn.ModuleList()
        for _ in range(n_res):
            conv = nn.Conv3d(c_out, c_out, 3, padding=1, padding_mode='replicate')
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
            self.res.append(conv)

    def forward(self, x):
        for i, layer in enumerate(self.mlp):
            x = F.gelu(layer(x)) if i < len(self.mlp) - 1 else layer(x)
        for conv in self.res:
            x = x + F.gelu(conv(x))
        return x.clamp(0, 1)


class Entropy(nn.Module):
    """3D autoregressive entropy: causal conv -> 1x1x1 MLP -> Laplace."""

    def __init__(self, hidden=(18, 18), ctx=3):
        super().__init__()
        self.causal = CausalConv3d(1, hidden[0], ctx)
        layers = []
        for a, b in zip(hidden[:-1], hidden[1:]):
            layers += [nn.Conv3d(a, b, 1), nn.GELU()]
        layers.append(nn.Conv3d(hidden[-1], 2, 1))
        self.mlp = nn.Sequential(*layers)
        self.mlp[-1].bias.data[1] = 3.0

    def forward(self, grid):
        """Rate in bits for one quantized 3D grid (1, 1, T, H, W)."""
        h = F.gelu(self.causal(grid))
        params = self.mlp(h)
        loc, log_s = params[:, 0:1], params[:, 1:2].clamp(-8, 8)
        bits = -integrated_laplace_log_prob(grid, loc, log_s) / math.log(2)
        return bits.clamp(max=16).sum()


# ---- full model -----------------------------------------------------------


class C3(nn.Module):
    """C3 per-clip video compression: 3D latent grids + synthesis + entropy."""

    def __init__(self, t, h, w, n_grids=7, hidden=(18, 18), n_res=2, ctx=3, q_step=0.3, gain_exp=1.0, b=1):
        super().__init__()
        self.t, self.h, self.w, self.b = t, h, w, b
        self.n_pixels = t * h * w
        self.latents = LatentGrids(t, h, w, n_grids, q_step, gain_exp, b)
        self.synthesis = Synthesis(n_grids, hidden, n_res)
        self.entropy = nn.ModuleList([Entropy(hidden, ctx) for _ in range(n_grids)])

    def forward(self, target, mode='noise', temp=1.0):
        """target: (B, 3, T, H, W) in [0, 1]. Returns (recon, mse, per-GoP bpp)."""
        stacked, q_grids = self.latents(self.t, self.h, self.w, mode, temp)
        recon = self.synthesis(stacked)
        mse = (recon - target).square().mean()
        rate = sum(e(g) for e, g in zip(self.entropy, q_grids))
        return recon, mse, rate / (self.b * self.n_pixels)

    def weight_rate(self):
        """Estimated bits to encode synthesis + entropy network weights."""
        bits = torch.tensor(0.0, device=next(self.parameters()).device)
        for p in [*self.synthesis.parameters(), *self.entropy.parameters()]:
            s = p.data.std().clamp(min=1e-6)
            bits = bits + ((p.data.abs() / s + (2 * s).log()).sum() / math.log(2))
        return bits

    @classmethod
    def from_config(cls, config, t, h, w, b=1):
        c = config['c3']
        return cls(
            t=t,
            h=h,
            w=w,
            n_grids=c['num_grids'],
            hidden=tuple(c['hidden_dims']),
            n_res=c['num_residual'],
            ctx=c['context_size'],
            q_step=c['q_step'],
            gain_exp=c.get('gain_exponent', 1.0),
            b=b,
        )

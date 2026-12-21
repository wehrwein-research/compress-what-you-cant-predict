import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from models.common import (
    SDPA,
    RMSNorm,
    apply_rope,
    make_sinusoidal_pos_emb,
    modulate,
    precompute_rope_freqs,
)


class Quantizer(nn.Module):
    def __init__(self, num_embeds, z_channels, beta):
        super().__init__()
        self.n_e = num_embeds
        self.e_dim = z_channels
        self.beta = beta
        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

    def forward(self, z):
        z_flat = z.reshape(-1, self.e_dim).contiguous()
        d = (
            torch.sum(z_flat**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * torch.mm(z_flat, self.embedding.weight.T)
        )
        min_enc_indices = torch.argmin(d, dim=1).unsqueeze(1)
        min_enc = torch.zeros(min_enc_indices.shape[0], self.n_e, device=z.device, dtype=z.dtype)
        min_enc.scatter_(1, min_enc_indices, 1)
        z_q = torch.matmul(min_enc, self.embedding.weight).view(z.shape)

        loss = ((z_q.detach() - z) ** 2).mean() + self.beta * ((z_q - z.detach()) ** 2).mean()
        e_mean = torch.mean(min_enc, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        z_q = z + (z_q - z).detach()
        return z_q, loss, perplexity, min_enc, min_enc_indices


class MLPMixerLayer(nn.Module):
    def __init__(self, num_tokens: int, embed_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.token_fc1 = nn.Linear(num_tokens, num_tokens * 4)
        self.token_fc2 = nn.Linear(num_tokens * 4, num_tokens)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.channel_fc1 = nn.Linear(embed_dim, embed_dim * 4)
        self.channel_fc2 = nn.Linear(embed_dim * 4, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x).transpose(1, 2)
        h = self.token_fc2(F.gelu(self.token_fc1(h))).transpose(1, 2)
        x = x + h
        h = self.norm2(x)
        h = self.channel_fc2(F.gelu(self.channel_fc1(h)))
        return x + h


class MLPMixer(nn.Module):
    def __init__(self, num_tokens: int, embed_dim: int, num_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([MLPMixerLayer(num_tokens, embed_dim) for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class ViTLayer(nn.Module):
    def __init__(self, heads: int, embed_dim: int, query_dim: int, value_dim: int, ffn_dim: int):
        super().__init__()
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.query = nn.Linear(embed_dim, query_dim * heads, bias=False)
        self.key = nn.Linear(embed_dim, query_dim * heads, bias=False)
        self.value = nn.Linear(embed_dim, value_dim * heads, bias=False)
        self.output = nn.Linear(value_dim * heads, embed_dim, bias=False)
        self.ffn_norm = RMSNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.h = heads
        self.scale = 1 / math.sqrt(query_dim)
        self.q_norm = RMSNorm(query_dim)
        self.k_norm = RMSNorm(query_dim)
        nn.init.zeros_(self.output.weight)

    def forward(self, inputs: Tensor, rope_freqs: Tensor) -> Tensor:
        attn_normed = self.attn_norm(inputs)
        q = rearrange(self.query(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        q = self.q_norm(q)
        k = rearrange(self.key(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        k = self.k_norm(k)
        v = rearrange(self.value(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        q = apply_rope(q, rope_freqs)
        k = apply_rope(k, rope_freqs)
        scores = SDPA(q, k, v, self.scale)
        attn_out = self.output(scores)
        inputs = inputs + attn_out
        h = self.ffn_norm(inputs)
        residual = self.fc2(F.silu(self.fc1(h)))
        return inputs + residual


class AdaLNViTLayer(nn.Module):
    def __init__(self, heads: int, embed_dim: int, query_dim: int, value_dim: int, ffn_dim: int, cond_dim: int):
        super().__init__()
        self.attn_norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.query = nn.Linear(embed_dim, query_dim * heads, bias=False)
        self.key = nn.Linear(embed_dim, query_dim * heads, bias=False)
        self.value = nn.Linear(embed_dim, value_dim * heads, bias=False)
        self.output = nn.Linear(value_dim * heads, embed_dim, bias=False)
        self.ffn_norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.h = heads
        self.scale = 1 / math.sqrt(query_dim)
        self.q_norm = RMSNorm(query_dim)
        self.k_norm = RMSNorm(query_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * embed_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.output.weight)

    def forward(self, inputs: Tensor, c: Tensor, rope_freqs: Tensor) -> Tensor:
        mod = self.adaLN_modulation(c)
        shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

        attn_normed = modulate(self.attn_norm(inputs), shift1, scale1)
        q = rearrange(self.query(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        q = self.q_norm(q)
        k = rearrange(self.key(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        k = self.k_norm(k)
        v = rearrange(self.value(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        q = apply_rope(q, rope_freqs)
        k = apply_rope(k, rope_freqs)
        scores = SDPA(q, k, v, self.scale)
        attn_out = self.output(scores)
        inputs = inputs + gate1.unsqueeze(1) * attn_out

        ffn_normed = modulate(self.ffn_norm(inputs), shift2, scale2)
        ffn_out = self.fc2(F.silu(self.fc1(ffn_normed)))
        return inputs + gate2.unsqueeze(1) * ffn_out


class Tokenizer(nn.Module):
    def __init__(
        self,
        img_chw: tuple[int, int, int],
        patch_size: int,
        embed_dim: int,
        bottleneck_dim: int = 128,
    ) -> None:
        super().__init__()
        _, h, w = img_chw
        assert h % patch_size == 0 and w % patch_size == 0, f'{h}x{w} not divisible by patch_size={patch_size}'
        self.grid = (h // patch_size, w // patch_size)
        num_patches = self.grid[0] * self.grid[1]
        self.num_patches = num_patches
        params = {'kernel_size': (patch_size, patch_size), 'stride': patch_size}
        self.unfold = nn.Unfold(**params)
        self.fold = nn.Fold(output_size=img_chw[1:], **params)
        patch_dim = patch_size * patch_size * img_chw[0]
        self.bottleneck = nn.Linear(patch_dim, bottleneck_dim, bias=False)
        self.to_tokens = nn.Linear(bottleneck_dim, embed_dim, bias=False)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.from_tokens = nn.Linear(embed_dim, patch_dim, bias=False)
        self.register_buffer('positional', make_sinusoidal_pos_emb(num_patches, embed_dim).unsqueeze(0))
        self.smooth = nn.Conv2d(img_chw[0], img_chw[0], 3, padding=1)

    def tokenize(self, inputs: Tensor) -> Tensor:
        patches = self.unfold(inputs)
        patches = rearrange(patches, 'b p t -> b t p')
        patches = self.bottleneck(patches)
        return self.to_tokens(patches)

    def detokenize(self, tokens: Tensor) -> Tensor:
        assert tokens.shape[1] == self.num_patches
        tokens = self.out_norm(tokens)
        patches = self.from_tokens(tokens)
        patches = rearrange(patches, 'b t e -> b e t')
        images = self.fold(patches)
        return self.smooth(images)

    def forward(self, inputs: Tensor) -> Tensor:
        tokens = self.tokenize(inputs)
        return tokens + self.positional


class Encoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        input_tokens: int,
        heads: int,
        embed_dim: int,
        query_dim: int,
        value_dim: int,
        ffn_dim: int,
        latent_dim: int | None = None,
        mix: bool = True,
        compression_factor: int | None = None,
        **_,
    ):
        super().__init__()
        if latent_dim is None:
            assert compression_factor is not None
            latent_dim = embed_dim // compression_factor
        self.layers = nn.ModuleList(
            [ViTLayer(heads, embed_dim, query_dim, value_dim, ffn_dim) for _ in range(num_layers)]
        )
        self.register_buffer('rope_freqs', precompute_rope_freqs(query_dim, max(4096, input_tokens)))
        self.mixer = MLPMixer(input_tokens, embed_dim) if mix else None
        self.bottleneck = nn.Linear(embed_dim, latent_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, self.rope_freqs)
        if self.mixer:
            h = self.mixer(h)
        return self.bottleneck(h)


class Decoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_tokens: int,
        heads: int,
        embed_dim: int,
        query_dim: int,
        value_dim: int,
        ffn_dim: int,
        latent_dim: int | None = None,
        mix: bool = True,
        cond_dim: int = 0,
        compression_factor: int | None = None,
        **_,
    ):
        if latent_dim is None:
            assert compression_factor is not None
            latent_dim = embed_dim // compression_factor
        super().__init__()
        self.layers = nn.ModuleList(
            [AdaLNViTLayer(heads, embed_dim, query_dim, value_dim, ffn_dim, cond_dim) for _ in range(num_layers)]
        )
        self.register_buffer('rope_freqs', precompute_rope_freqs(query_dim, max(4096, num_tokens)))
        self.un_bottleneck = nn.Linear(latent_dim, embed_dim, bias=False)
        self.mixer = MLPMixer(num_tokens, embed_dim) if mix else None

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        h = self.un_bottleneck(x)
        if self.mixer:
            h = self.mixer(h)
        for layer in self.layers:
            h = layer(h, c, self.rope_freqs)
        return h


class LatentSampler(nn.Module):
    def __init__(
        self,
        num_patches: int,
        noise_dim: int,
        prior_dim: int,
        latent_dim: int,
        embed_dim: int,
        heads: int,
        query_dim: int,
        value_dim: int,
        ffn_dim: int,
        num_layers: int,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.noise_project = nn.Linear(noise_dim, embed_dim, bias=False)
        self.positional = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.normal_(self.positional, std=0.02)
        self.layers = nn.ModuleList(
            [
                AdaLNViTLayer(heads, embed_dim, query_dim, value_dim, ffn_dim, cond_dim=prior_dim)
                for _ in range(num_layers)
            ]
        )
        self.register_buffer('rope_freqs', precompute_rope_freqs(query_dim))
        self.out_project = nn.Linear(embed_dim, latent_dim, bias=False)

    def forward(self, noise: Tensor, z_pooled: Tensor) -> Tensor:
        b = noise.shape[0]
        h = self.noise_project(noise).unsqueeze(1) + self.positional.expand(b, -1, -1)
        for layer in self.layers:
            h = layer(h, z_pooled, self.rope_freqs)
        return self.out_project(h)


class AE(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_tokens: int,
        heads: int,
        embed_dim: int,
        query_dim: int,
        value_dim: int,
        ffn_dim: int,
        img_chw: tuple[int, int, int],
        patch_size: int,
        compression_factor: int = 4,
    ):
        super().__init__()
        self.encoder = Encoder(
            num_layers,
            num_tokens,
            heads,
            embed_dim,
            query_dim,
            value_dim,
            ffn_dim,
            compression_factor,
        )
        self.decoder = Decoder(
            num_layers,
            num_tokens,
            heads,
            embed_dim,
            query_dim,
            value_dim,
            ffn_dim,
            compression_factor,
            cond_dim=embed_dim,
        )
        self.tokenizer = Tokenizer(img_chw, patch_size, embed_dim)
        self.embed_dim = embed_dim

    @torch.compile()
    def forward(self, x: Tensor) -> Tensor:
        b = x.shape[0]
        h = self.tokenizer(x)
        h = self.encoder(h)
        c = torch.zeros(b, self.embed_dim, device=x.device, dtype=x.dtype)
        h = self.decoder(h, c)
        return self.tokenizer.detokenize(h)

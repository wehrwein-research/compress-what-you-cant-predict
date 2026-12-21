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
    modulate,
    precompute_rope_freqs,
    sinusoidal_timestep_embedding,
)
from models.vitae import Tokenizer


class DiTBlock(nn.Module):
    def __init__(self, heads: int, embed_dim: int, query_dim: int, value_dim: int, ffn_dim: int):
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
            nn.Linear(embed_dim, 6 * embed_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, inputs: Tensor, c: Tensor, rope_freqs: Tensor) -> Tensor:
        mod = self.adaLN_modulation(c)
        shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

        attn_normed = modulate(self.attn_norm(inputs), shift1, scale1)
        q = rearrange(self.query(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        k = rearrange(self.key(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        v = rearrange(self.value(attn_normed), 'b t (h p) -> b h t p', h=self.h)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, rope_freqs)
        k = apply_rope(k, rope_freqs)
        scores = SDPA(q, k, v, self.scale)
        attn_out = self.output(scores)
        inputs = inputs + gate1.unsqueeze(1) * attn_out

        ffn_normed = modulate(self.ffn_norm(inputs), shift2, scale2)
        ffn_out = self.fc2(F.silu(self.fc1(ffn_normed)))
        return inputs + gate2.unsqueeze(1) * ffn_out


class DiT(nn.Module):
    def __init__(
        self,
        steps: int,
        num_layers: int,
        heads: int,
        embed_dim: int,
        query_dim: int,
        value_dim: int,
        ffn_dim: int,
        img_chw: tuple[int, int, int],
        patch_size: int,
        ratio: float = 0.75,
        context_dim: int | None = None,
        flow: bool = False,
        prior_dim: int | None = None,
        **kwargs,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [DiTBlock(heads, embed_dim, query_dim, value_dim, ffn_dim) for _ in range(num_layers)]
        )
        self.register_buffer('rope_freqs', precompute_rope_freqs(query_dim))

        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.SiLU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.time_dim = embed_dim

        self.steps = steps
        self.ratio = ratio
        self.flow = flow
        self.tokenizer = Tokenizer(img_chw, patch_size, embed_dim)

        self.final_norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, 2 * embed_dim, bias=True),
        )

        self.context_project = nn.Linear(context_dim, embed_dim) if context_dim else None
        self.prior_project = nn.Linear(prior_dim, embed_dim) if prior_dim is not None else None

        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def forward(
        self,
        x_t: Tensor,
        x_i_toks: Tensor | None,
        c: Tensor | None,
        steps: Tensor,
        prior_cond: Tensor | None = None,
    ) -> Tensor:
        if self.flow:
            t_emb = sinusoidal_timestep_embedding(steps, self.time_dim)
        else:
            t_emb = sinusoidal_timestep_embedding(steps.float(), self.time_dim)
        t_emb = self.time_mlp(t_emb)

        if prior_cond is not None and self.prior_project is not None:
            t_emb = t_emb + self.prior_project(prior_cond)

        toks = self.tokenizer(x_t)

        if self.context_project is not None:
            if c is not None:
                c = self.context_project(c)
            if x_i_toks is not None:
                x_i_toks = self.context_project(x_i_toks)

        if c is not None and x_i_toks is not None:
            h = torch.cat([c, x_i_toks, toks], dim=-2)
        elif c is not None:
            h = torch.cat([c, toks], dim=-2)
        elif x_i_toks is not None:
            h = torch.cat([x_i_toks, toks], dim=-2)
        else:
            h = toks

        for layer in self.layers:
            h = layer(h, t_emb, self.rope_freqs)

        offset = (c.shape[1] if c is not None else 0) + (x_i_toks.shape[1] if x_i_toks is not None else 0)
        h = h[:, offset:]

        final_mod = self.final_adaLN(t_emb)
        shift, scale = final_mod.chunk(2, dim=-1)
        h = modulate(self.final_norm(h), shift, scale)

        return self.tokenizer.detokenize(h)

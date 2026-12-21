"""
Spherical Autoencoder for timescale datasets.

Based on "Image Generation with a Sphere Encoder" (arxiv 2602.15030).
Encoder compresses spatial tokens to a tiny N-sphere (N between 3-8); decoder
expands the sphere point back into spatial tokens + AdaLN conditioning.
"""

import math
from typing import Self

import lpips as lpips_lib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.common import precompute_rope_freqs
from models.prior import Prior
from models.trainers import _patch_lpips
from models.vitae import Decoder, Encoder, Tokenizer, ViTLayer


def resolve_token_counts(config: dict) -> int:
    """
    Fill the token counts in from [vitae_tokenizer] so a config only has to say the
    resolution (img_chw) and patch_size. A count a config does set must agree.
    """
    _, h, w = config['vitae_tokenizer']['img_chw']
    p = config['vitae_tokenizer']['patch_size']
    assert h % p == 0 and w % p == 0, f'img_chw {h}x{w} not divisible by patch_size={p}'
    n = (h // p) * (w // p)
    for section, key in (
        ('vitae_encoder', 'input_tokens'),
        ('sphere_bottleneck', 'num_tokens'),
        ('vitae_decoder', 'num_tokens'),
    ):
        if section in config:
            got = config[section].setdefault(key, n)
            assert got == n, f'[{section}].{key} = {got}, but {h}x{w} at patch_size={p} is {n} tokens'
    return n


def spherify(z: Tensor) -> Tensor:
    rms = z.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
    return z / rms


def sample_sigma(b: int, device, sigma_max_deg: float = 80.0) -> Tensor:
    """σ = tan(α), α ~ U[0, sigma_max_deg]. Uniform angular perturbation on the sphere."""
    alpha = torch.rand(b, device=device) * sigma_max_deg
    return torch.tan(alpha * (math.pi / 180))


class SphericalBottleneck(nn.Module):
    """
    Global bottleneck between spatial tokens and a low-dim sphere.

    Compression: (B, T, D) -> flatten -> (optional BN) -> Linear -> spherify -> (B, N)
    Up-projection yields both decoder spatial tokens and the AdaLN signal.
      v (B, N) -> to_tokens -> (B, T*D) -> reshape (B, T, D)
      v (B, N) -> to_cond   -> (B, cond_dim)
    """

    def __init__(
        self,
        num_tokens: int,
        latent_dim: int,
        sphere_dim: int,
        cond_dim: int,
        use_bn: bool = False,
        **_,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.latent_dim = latent_dim
        self.sphere_dim = sphere_dim
        self.cond_dim = cond_dim
        flat = num_tokens * latent_dim
        self.bn = nn.BatchNorm1d(flat) if use_bn else None
        self.to_sphere = nn.Linear(flat, sphere_dim, bias=False)
        self.to_tokens = nn.Linear(sphere_dim, flat, bias=False)
        self.to_cond = nn.Linear(sphere_dim, cond_dim, bias=False)

    def normalize(self, z_flat: Tensor) -> Tensor:
        return self.bn(z_flat) if self.bn is not None else z_flat

    def to_sphere_point(self, z_flat: Tensor) -> Tensor:
        return spherify(self.to_sphere(z_flat))

    def compress(self, z_spatial: Tensor) -> Tensor:
        z_flat = z_spatial.reshape(z_spatial.shape[0], -1)
        return self.to_sphere_point(self.normalize(z_flat))

    def up_project(self, v: Tensor) -> tuple[Tensor, Tensor]:
        b = v.shape[0]
        z = self.to_tokens(v).reshape(b, self.num_tokens, self.latent_dim)
        c = self.to_cond(v)
        return z, c


class SpherePrior(nn.Module):
    """
    Prior embeddings -> transformer -> sum -> Linear -> spherify -> (B, N).

    Consumes the multi-timescale embeddings produced by `models.prior.Prior`,
    self-attends across the timescales, sums them to a single vector, then
    projects down to the N-sphere.
    """

    def __init__(
        self,
        embed_dim: int,
        num_layers: int,
        heads: int,
        query_dim: int,
        value_dim: int,
        ffn_dim: int,
        sphere_dim: int,
        **_,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [ViTLayer(heads, embed_dim, query_dim, value_dim, ffn_dim) for _ in range(num_layers)]
        )
        self.register_buffer('rope_freqs', precompute_rope_freqs(query_dim))
        self.to_sphere = nn.Linear(embed_dim, sphere_dim, bias=False)

    def forward(self, prior_embeds: Tensor) -> Tensor:
        h = prior_embeds
        for layer in self.layers:
            h = layer(h, self.rope_freqs)
        return spherify(self.to_sphere(h.sum(dim=-2)))


class SphereAETrainer(nn.Module):
    """
    Experiment 1: encoder + decoder in the spherical AE style. No prior, no flow.

    Three-loss training (eqs 7-9 of the sphere paper):
      L_pix_recon: smoothL1 + lpips, decode(v_noisy) vs x
      L_pix_con:   smoothL1 + lpips, decode(v_NOISY) vs sg(decode(v_noisy))
      L_lat_con:   1 - cos_sim(encode(decode(v_NOISY).detach()), v_clean)
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        encoder: Encoder,
        decoder: Decoder,
        bottleneck: SphericalBottleneck,
        lpips_fn: nn.Module,
        lambda_p: float = 0.1,
        w_l1_recon: float = 1.0,
        w_perc_recon: float = 1.0,
        w_l1_con: float = 1.0,
        w_perc_con: float = 1.0,
        w_lat_con: float = 1.0,
        sigma_max_deg: float = 80.0,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.decoder = decoder
        self.bottleneck = bottleneck
        self.lpips_fn = lpips_fn
        self.lpips_fn.requires_grad_(False)
        self.lambda_p = lambda_p
        self.w_l1_recon = w_l1_recon
        self.w_perc_recon = w_perc_recon
        self.w_l1_con = w_l1_con
        self.w_perc_con = w_perc_con
        self.w_lat_con = w_lat_con
        self.sigma_max_deg = sigma_max_deg

    @classmethod
    def from_config(cls, config) -> Self:
        resolve_token_counts(config)
        tokenizer = Tokenizer(**config['vitae_tokenizer'])
        encoder = Encoder(**config['vitae_encoder'])
        bottleneck = SphericalBottleneck(**config['sphere_bottleneck'])
        decoder = Decoder(**config['vitae_decoder'], cond_dim=bottleneck.cond_dim)
        lpips_fn = _patch_lpips(lpips_lib.LPIPS(net='vgg'))
        hp = config['hp']
        return cls(
            tokenizer,
            encoder,
            decoder,
            bottleneck,
            lpips_fn,
            lambda_p=hp.get('lambda_p', 0.1),
            w_l1_recon=hp.get('w_l1_recon', 1.0),
            w_perc_recon=hp.get('w_perc_recon', 1.0),
            w_l1_con=hp.get('w_l1_con', 1.0),
            w_perc_con=hp.get('w_perc_con', 1.0),
            w_lat_con=hp.get('w_lat_con', 1.0),
            sigma_max_deg=hp.get('sigma_max_deg', 80.0),
        )

    def encode_spatial(self, x: Tensor) -> Tensor:
        return self.encoder(self.tokenizer(x))

    def encode(self, x: Tensor) -> Tensor:
        return self.bottleneck.compress(self.encode_spatial(x))

    def decode(self, v: Tensor) -> Tensor:
        z, c = self.bottleneck.up_project(v)
        return self.tokenizer.detokenize(self.decoder(z, c))

    def forward(self, x: Tensor, time: Tensor | None = None) -> tuple[Tensor, Tensor, dict]:
        b = x.shape[0]
        z_flat = self.encode_spatial(x).reshape(b, -1)
        z_flat = self.bottleneck.normalize(z_flat)

        e = torch.randn_like(z_flat)
        sigma = sample_sigma(b, x.device, self.sigma_max_deg)
        sigma_sub = torch.rand(b, device=x.device) * 0.5 * sigma

        v = self.bottleneck.to_sphere_point(z_flat)
        v_noisy = self.bottleneck.to_sphere_point(z_flat + sigma_sub[:, None] * e)
        v_NOISY = self.bottleneck.to_sphere_point(z_flat + sigma[:, None] * e)

        x_noisy = self.decode(v_noisy)
        x_NOISY = self.decode(v_NOISY)

        l1_r = F.smooth_l1_loss(x_noisy, x)
        lpips_r = self.lpips_fn(x_noisy, x).mean()
        L_recon = self.w_l1_recon * l1_r + self.w_perc_recon * self.lambda_p * lpips_r

        l1_c = F.smooth_l1_loss(x_NOISY, x_noisy.detach())
        lpips_c = self.lpips_fn(x_NOISY, x_noisy.detach()).mean()
        L_con = self.w_l1_con * l1_c + self.w_perc_con * self.lambda_p * lpips_c

        v_rt = self.encode(x_NOISY.detach())
        L_lat = self.w_lat_con * (1 - F.cosine_similarity(v_rt, v, dim=-1).mean())

        total = L_recon + L_con + L_lat
        losses = {
            'loss': total,
            'l1_recon': l1_r.detach(),
            'lpips_recon': lpips_r.detach(),
            'l1_con': l1_c.detach(),
            'lpips_con': lpips_c.detach(),
            'lat_con': L_lat.detach(),
        }
        return x_noisy, x_NOISY, losses

    @torch.inference_mode()
    def reconstruct(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x)).clamp(-1, 1)

    @torch.inference_mode()
    def generate(self, b: int, device) -> Tensor:
        v = spherify(torch.randn(b, self.bottleneck.sphere_dim, device=device))
        return self.decode(v).clamp(-1, 1)


class SpherePriorTrainer(nn.Module):
    """
    Experiment 2: prior + spherical AE (no flow).

    Path: timestamp -> Prior -> SpherePrior -> v on N-sphere ->
          bottleneck.up_project -> decoder -> detokenize -> x_hat.

    Trained with reconstruction losses (smoothL1 + MSE + lpips). The tokenizer's
    image-encoding layers are frozen since we no longer encode images.
    """

    def __init__(
        self,
        prior: Prior,
        sphere_prior: SpherePrior,
        tokenizer: Tokenizer,
        decoder: Decoder,
        bottleneck: SphericalBottleneck,
        lpips_fn: nn.Module,
        lambda_p: float,
        lambda_m: float,
    ):
        super().__init__()
        self.prior = prior
        self.sphere_prior = sphere_prior
        self.tokenizer = tokenizer
        self.tokenizer.bottleneck.requires_grad_(False)
        self.tokenizer.to_tokens.requires_grad_(False)
        self.decoder = decoder
        self.bottleneck = bottleneck
        # Freeze the down-projection — we never compress in the prior trainer,
        # and DDP rejects parameters that don't receive gradients each step.
        self.bottleneck.to_sphere.requires_grad_(False)
        if self.bottleneck.bn is not None:
            self.bottleneck.bn.requires_grad_(False)
        self.lpips_fn = lpips_fn
        self.lpips_fn.requires_grad_(False)
        self.lambda_p = lambda_p
        self.lambda_m = lambda_m

    @classmethod
    def from_config(cls, config) -> Self:
        prior = Prior(**config['prior'])
        sphere_prior = SpherePrior(**config['sphere_prior'])
        resolve_token_counts(config)
        tokenizer = Tokenizer(**config['vitae_tokenizer'])
        bottleneck = SphericalBottleneck(**config['sphere_bottleneck'])
        decoder = Decoder(**config['vitae_decoder'], cond_dim=bottleneck.cond_dim)
        lpips_fn = _patch_lpips(lpips_lib.LPIPS(net='vgg'))
        return cls(
            prior,
            sphere_prior,
            tokenizer,
            decoder,
            bottleneck,
            lpips_fn,
            config['hp']['lambda_p'],
            config['hp']['lambda_m'],
        )

    def predict_v(self, time: Tensor) -> Tensor:
        return self.sphere_prior(self.prior(time))

    def decode(self, v: Tensor) -> Tensor:
        z, c = self.bottleneck.up_project(v)
        return self.tokenizer.detokenize(self.decoder(z, c))

    def forward(self, x: Tensor, time: Tensor) -> tuple[Tensor, Tensor, dict]:
        v = self.predict_v(time)
        x_hat = self.decode(v)
        l1 = F.smooth_l1_loss(x_hat, x)
        mse = (x - x_hat).square().mean()
        lpips_loss = self.lpips_fn(x_hat, x).mean()
        total = l1 + self.lambda_m * mse + self.lambda_p * lpips_loss
        losses = {
            'loss': total,
            'l1': l1.detach(),
            'mse_loss': mse.detach(),
            'lpips': lpips_loss.detach(),
        }
        return x_hat, x_hat, losses

    @torch.inference_mode()
    def prior_only(self, time: Tensor) -> Tensor:
        return self.decode(self.predict_v(time)).clamp(-1, 1)

    @torch.inference_mode()
    def inference(self, time: Tensor, N: int = 10) -> Tensor:
        return self.prior_only(time)

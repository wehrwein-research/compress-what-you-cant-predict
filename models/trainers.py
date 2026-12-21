import gc
import types
from collections import namedtuple

import lpips as lpips_lib
import torch
import torch.nn as nn
from torch import Tensor

from models.dit import DiT
from models.prior import Prior
from models.vitae import Decoder as VitDecoder
from models.vitae import Encoder as VitEncoder
from models.vitae import LatentSampler, Quantizer
from models.vitae import Tokenizer as VitTokenizer

# lpips creates a namedtuple inside forward() on every call, which has a
# generator expression that torch.compile can't trace. Pre-define it here.
_VggOutputs = namedtuple('VggOutputs', ['relu1_2', 'relu2_2', 'relu3_3', 'relu4_3', 'relu5_3'])


def _patched_vgg_forward(self, X):
    h = self.slice1(X)
    h_relu1_2 = h
    h = self.slice2(h)
    h_relu2_2 = h
    h = self.slice3(h)
    h_relu3_3 = h
    h = self.slice4(h)
    h_relu4_3 = h
    h = self.slice5(h)
    h_relu5_3 = h
    return _VggOutputs(h_relu1_2, h_relu2_2, h_relu3_3, h_relu4_3, h_relu5_3)


def _patch_lpips(lpips_fn):
    if hasattr(lpips_fn, 'net') and hasattr(lpips_fn.net, 'slice1'):
        lpips_fn.net.forward = types.MethodType(_patched_vgg_forward, lpips_fn.net)
    return lpips_fn


def heun(N, V, X_PRED, x_t):
    t = torch.zeros(x_t.shape[0], device=x_t.device)
    dt = 1 / N
    half_dt = dt / 2
    for _ in range(N - 1):
        v_1 = V(x_t, t)
        x_i = x_t + v_1 * dt
        v_2 = V(x_i, t + dt)
        x_t = x_t + half_dt * (v_1 + v_2)
        t = t + dt
    return X_PRED(x_t, t).clamp(-1, 1)


def euler(N, V, X_PRED, x_t):
    t = torch.zeros(x_t.shape[0], device=x_t.device)
    dt = 1 / N
    for _ in range(N - 1):
        x_t = x_t + V(x_t, t) * dt
        t = t + dt
    return X_PRED(x_t, t).clamp(-1, 1)


class VitAEFlowTrainer(nn.Module):
    def __init__(
        self,
        prior: Prior,
        tokenizer: VitTokenizer,
        encoder: VitEncoder,
        decoder: VitDecoder,
        flow_model: DiT,
        drop_conditioning: float,
        lpips_fn: nn.Module,
        lambda_p: float,
        lambda_m: float,
        quantizer: Quantizer | None = None,
    ):
        super().__init__()
        self.prior = prior
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.decoder = decoder
        self.flow_model = flow_model
        self.drop_conditioning = drop_conditioning
        self.ratio = self.flow_model.ratio
        self.lpips_fn = lpips_fn
        self.lpips_fn.requires_grad_(False)
        self.lambda_p = lambda_p
        self.lambda_m = lambda_m
        self.quantizer = quantizer

    @classmethod
    def from_config(cls, config) -> 'VitAEFlowTrainer':
        prior = Prior(**config['prior'])
        tokenizer = VitTokenizer(**config['vitae_tokenizer'])
        encoder = VitEncoder(**config['vitae_encoder'])
        prior_dim = config['prior']['embed_dim']
        decoder = VitDecoder(**config['vitae_decoder'], cond_dim=prior_dim)
        flow_model = DiT(**config['diffusion_decoder'], prior_dim=prior_dim)
        lpips_fn = _patch_lpips(lpips_lib.LPIPS(net='vgg'))
        quantizer = Quantizer(**config['quantizer']) if 'quantizer' in config else None
        return cls(
            prior,
            tokenizer,
            encoder,
            decoder,
            flow_model,
            config['hp'].get('drop_conditioning', 0.1),
            lpips_fn,
            config['hp']['lambda_p'],
            config['hp']['lambda_m'],
            quantizer=quantizer,
        )

    def interpolate(self, x_0: Tensor, x_1: Tensor, s: Tensor) -> Tensor:
        s = s.view(-1, 1, 1, 1)
        return s * x_1 + (1 - s) * x_0

    def _quantize(self, z_enc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self.quantizer is not None:
            z_enc, q_loss, perplexity, _, _ = self.quantizer(z_enc)
            return z_enc, q_loss, perplexity
        return z_enc, torch.tensor(0.0, device=z_enc.device), torch.tensor(0.0, device=z_enc.device)

    def forward(self, x: Tensor, time: Tensor) -> tuple[Tensor, Tensor, dict]:
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)  # (b, prior_dim)

        toks = self.tokenizer(x)
        z_enc, q_loss, perplexity = self._quantize(self.encoder(toks))
        h = self.decoder(z_enc, z_pooled)
        x_0 = self.tokenizer.detokenize(h)

        # classifier-free guidance drop
        drop_mask = torch.rand(x.shape[0], device=x.device) < self.drop_conditioning
        z_pooled = z_pooled * (~drop_mask).float().view(-1, 1)
        h = h * (~drop_mask).float().view(-1, 1, 1)

        # flow step
        t = torch.rand(x.shape[0], dtype=x.dtype, device=x.device)
        noise = torch.randn_like(x_0)
        x_t = self.ratio * noise + (1 - self.ratio) * x_0
        interp = self.interpolate(x_t, x, t)
        x_pred = self.flow_model(interp, h, None, t, prior_cond=z_pooled)

        v = (x - interp) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
        v_pred = (x_pred - interp) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
        v_loss = (v - v_pred).square().mean()

        prior_percp_loss = self.lpips_fn(x, x_0).mean()
        mse_loss = (x - x_0).square().mean()
        total = v_loss + self.lambda_p * prior_percp_loss + self.lambda_m * mse_loss + q_loss
        losses = {
            'loss': total,
            'v_loss': v_loss,
            'prior_percp_loss': prior_percp_loss,
            'mse_loss': mse_loss,
            'q_loss': q_loss,
            'perplexity': perplexity,
        }
        return x_pred, x_0, losses

    @torch.inference_mode()
    def prior_only(self, x: Tensor, time: Tensor) -> Tensor:
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)
        toks = self.tokenizer(x)
        z_enc, _, _ = self._quantize(self.encoder(toks))
        h = self.decoder(z_enc, z_pooled)
        return self.tokenizer.detokenize(h).clamp(-1, 1)

    @torch.inference_mode()
    def inference(self, x: Tensor, time: Tensor, N: int = 10) -> Tensor:
        gc.collect()
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)
        toks = self.tokenizer(x)
        z_enc, _, _ = self._quantize(self.encoder(toks))
        h = self.decoder(z_enc, z_pooled)
        x_0 = self.tokenizer.detokenize(h)
        noise = torch.randn_like(x_0)
        x_t = self.ratio * noise + (1 - self.ratio) * x_0

        def V(x_t, t):
            v = self.flow_model(x_t, h, None, t, prior_cond=z_pooled) - x_t
            return v / (1 - t).clip(0.05).view(-1, 1, 1, 1)

        def X_PRED(x_t, t):
            return self.flow_model(x_t, h, None, t, prior_cond=z_pooled)

        return heun(N, V, X_PRED, x_t)

    @torch.inference_mode()
    def cfg(self, x: Tensor, time: Tensor, cfg_scale: float = 1.0, N: int = 10) -> Tensor:
        def apply_cfg(conditioned, unconditioned) -> Tensor:
            return (1 + cfg_scale) * conditioned - cfg_scale * unconditioned

        gc.collect()
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)
        toks = self.tokenizer(x)
        z_enc, _, _ = self._quantize(self.encoder(toks))
        h = self.decoder(z_enc, z_pooled)
        x_0 = self.tokenizer.detokenize(h)
        noise = torch.randn_like(x_0)
        x_t = self.ratio * noise + (1 - self.ratio) * x_0

        def V(x_i, t):
            xpc = self.flow_model(x_i, h, None, t, prior_cond=z_pooled)
            cv = (xpc - x_i) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
            xpu = self.flow_model(x_i, torch.zeros_like(h), None, t, prior_cond=torch.zeros_like(z_pooled))
            uv = (xpu - x_i) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
            return apply_cfg(cv, uv)

        def X_PRED(x_i, t):
            return self.flow_model(x_i, h, None, t, prior_cond=z_pooled)

        return heun(N, V, X_PRED, x_t)


class PriorTrainer(nn.Module):
    """
    Flow trainer that replaces the ViT encoder with a LatentSampler.

    The LatentSampler maps the prior's unpooled z tokens to the latent space
    the decoder expects, using pooled z for AdaLN conditioning. No image
    encoder is used at inference time — generation is fully prior-driven.
    """

    def __init__(
        self,
        prior: Prior,
        tokenizer: VitTokenizer,
        latent_sampler: LatentSampler,
        decoder: VitDecoder,
        flow_model: DiT,
        drop_conditioning: float,
        lpips_fn: nn.Module,
        lambda_p: float,
        lambda_m: float,
    ):
        super().__init__()
        self.prior = prior
        self.tokenizer = tokenizer
        self.tokenizer.bottleneck.requires_grad_(False)
        self.tokenizer.to_tokens.requires_grad_(False)
        self.latent_sampler = latent_sampler
        self.decoder = decoder
        self.flow_model = flow_model
        self.drop_conditioning = drop_conditioning
        self.ratio = self.flow_model.ratio
        self.lpips_fn = lpips_fn
        self.lpips_fn.requires_grad_(False)
        self.lambda_p = lambda_p
        self.lambda_m = lambda_m

    @classmethod
    def from_config(cls, config) -> 'PriorTrainer':
        prior = Prior(**config['prior'])
        tokenizer = VitTokenizer(**config['vitae_tokenizer'])
        latent_sampler = LatentSampler(**config['latent_sampler'])
        prior_dim = config['prior']['embed_dim']
        decoder = VitDecoder(**config['vitae_decoder'], cond_dim=prior_dim)
        flow_model = DiT(**config['diffusion_decoder'], prior_dim=prior_dim)
        lpips_fn = _patch_lpips(lpips_lib.LPIPS(net='vgg'))
        return cls(
            prior,
            tokenizer,
            latent_sampler,
            decoder,
            flow_model,
            config['hp'].get('drop_conditioning', 0.1),
            lpips_fn,
            config['hp']['lambda_p'],
            config['hp']['lambda_m'],
        )

    @classmethod
    def from_vitae_trainer(
        cls,
        vitae_trainer: VitAEFlowTrainer,
        latent_sampler: LatentSampler,
        drop_conditioning: float = 0.1,
    ) -> 'PriorTrainer':
        """Initialize from a pretrained VitAEFlowTrainer, swapping encoder for latent_sampler."""
        return cls(
            vitae_trainer.prior,
            vitae_trainer.tokenizer,
            latent_sampler,
            vitae_trainer.decoder,
            vitae_trainer.flow_model,
            drop_conditioning,
            vitae_trainer.lpips_fn,
            vitae_trainer.lambda_p,
            vitae_trainer.lambda_m,
        )

    def interpolate(self, x_0: Tensor, x_1: Tensor, s: Tensor) -> Tensor:
        s = s.view(-1, 1, 1, 1)
        return s * x_1 + (1 - s) * x_0

    def forward(self, x: Tensor, time: Tensor) -> tuple[Tensor, Tensor, dict]:
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)  # (b, prior_dim)

        noise = torch.randn(x.shape[0], self.latent_sampler.noise_dim, device=x.device, dtype=x.dtype)
        z_enc = self.latent_sampler(noise, z_pooled)
        h = self.decoder(z_enc, z_pooled)
        x_0 = self.tokenizer.detokenize(h)

        # classifier-free guidance drop
        drop_mask = torch.rand(x.shape[0], device=x.device) < self.drop_conditioning
        z_pooled = z_pooled * (~drop_mask).float().view(-1, 1)
        h = h * (~drop_mask).float().view(-1, 1, 1)

        # flow step
        t = torch.rand(x.shape[0], dtype=x.dtype, device=x.device)
        noise = torch.randn_like(x_0)
        x_t = self.ratio * noise + (1 - self.ratio) * x_0
        interp = self.interpolate(x_t, x, t)
        x_pred = self.flow_model(interp, h, None, t, prior_cond=z_pooled)

        v = (x - interp) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
        v_pred = (x_pred - interp) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
        v_loss = (v - v_pred).square().mean()

        prior_percp_loss = self.lpips_fn(x, x_0).mean()
        mse_loss = (x - x_0).square().mean()
        total = v_loss + self.lambda_p * prior_percp_loss + self.lambda_m * mse_loss
        losses = {
            'loss': total,
            'v_loss': v_loss,
            'prior_percp_loss': prior_percp_loss,
            'mse_loss': mse_loss,
        }
        return x_pred, x_0, losses

    @torch.inference_mode()
    def prior_only(self, time: Tensor) -> Tensor:
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)
        noise = torch.randn(time.shape[0], self.latent_sampler.noise_dim, device=time.device, dtype=z_pooled.dtype)
        z_enc = self.latent_sampler(noise, z_pooled)
        h = self.decoder(z_enc, z_pooled)
        return self.tokenizer.detokenize(h).clamp(-1, 1)

    @torch.inference_mode()
    def inference(self, time: Tensor, N: int = 10) -> Tensor:
        gc.collect()
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)
        noise = torch.randn(time.shape[0], self.latent_sampler.noise_dim, device=time.device, dtype=z_pooled.dtype)
        z_enc = self.latent_sampler(noise, z_pooled)
        h = self.decoder(z_enc, z_pooled)
        x_0 = self.tokenizer.detokenize(h)
        x_noise = torch.randn_like(x_0)
        x_t = self.ratio * x_noise + (1 - self.ratio) * x_0

        def V(x_t, t):
            v = self.flow_model(x_t, h, None, t, prior_cond=z_pooled) - x_t
            return v / (1 - t).clip(0.05).view(-1, 1, 1, 1)

        def X_PRED(x_t, t):
            return self.flow_model(x_t, h, None, t, prior_cond=z_pooled)

        return heun(N, V, X_PRED, x_t)

    @torch.inference_mode()
    def cfg(self, time: Tensor, cfg_scale: float = 1.0, N: int = 10) -> Tensor:
        def apply_cfg(conditioned, unconditioned) -> Tensor:
            return (1 + cfg_scale) * conditioned - cfg_scale * unconditioned

        gc.collect()
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)
        noise = torch.randn(time.shape[0], self.latent_sampler.noise_dim, device=time.device, dtype=z_pooled.dtype)
        z_enc = self.latent_sampler(noise, z_pooled)
        h = self.decoder(z_enc, z_pooled)
        x_0 = self.tokenizer.detokenize(h)
        x_noise = torch.randn_like(x_0)
        x_t = self.ratio * x_noise + (1 - self.ratio) * x_0

        def V(x_i, t):
            xpc = self.flow_model(x_i, h, None, t, prior_cond=z_pooled)
            cv = (xpc - x_i) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
            xpu = self.flow_model(x_i, torch.zeros_like(h), None, t, prior_cond=torch.zeros_like(z_pooled))
            uv = (xpu - x_i) / (1 - t).clip(0.05).view(-1, 1, 1, 1)
            return apply_cfg(cv, uv)

        def X_PRED(x_i, t):
            return self.flow_model(x_i, h, None, t, prior_cond=z_pooled)

        return heun(N, V, X_PRED, x_t)

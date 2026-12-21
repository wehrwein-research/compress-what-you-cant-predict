#!/usr/bin/env python3
"""Generate I-frames for genframe_codec.py. Run this on GPU, download the .npy."""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import toml
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.prior import Prior
from models.dit import DiT
from models.vitae import Decoder as VitDecoder
from models.vitae import LatentSampler
from models.vitae import Tokenizer as VitTokenizer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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


class LocalPriorTrainer(torch.nn.Module):
    def __init__(self, prior, tokenizer, latent_sampler, decoder, flow_model):
        super().__init__()
        self.prior = prior
        self.tokenizer = tokenizer
        self.latent_sampler = latent_sampler
        self.decoder = decoder
        self.flow_model = flow_model
        self.ratio = self.flow_model.ratio

    @classmethod
    def from_config(cls, config):
        prior = Prior(**config['prior'])
        tokenizer = VitTokenizer(**config['vitae_tokenizer'])
        latent_sampler = LatentSampler(**config['latent_sampler'])
        prior_dim = config['prior']['embed_dim']
        decoder = VitDecoder(**config['vitae_decoder'], cond_dim=prior_dim)
        flow_model = DiT(**config['diffusion_decoder'], prior_dim=prior_dim)
        return cls(prior, tokenizer, latent_sampler, decoder, flow_model)

    @torch.inference_mode()
    def get_latents(self, time, noise):
        z = self.prior(time)
        z_pooled = z.sum(dim=-2)
        z_enc = self.latent_sampler(noise, z_pooled)
        h = self.decoder(z_enc, z_pooled)
        return h, z_pooled

    @torch.inference_mode()
    def inference_with_latents(self, h, z_pooled, x_noise, N=100):
        x_0 = self.tokenizer.detokenize(h)
        if x_noise.shape[0] != h.shape[0]:
            x_noise = x_noise.expand(h.shape[0], -1, -1, -1)
        x_t = self.ratio * x_noise + (1 - self.ratio) * x_0

        def V(x_t, t):
            v = self.flow_model(x_t, h, None, t, prior_cond=z_pooled) - x_t
            return v / (1 - t).clip(0.05).view(-1, 1, 1, 1)

        def X_PRED(x_t, t):
            return self.flow_model(x_t, h, None, t, prior_cond=z_pooled)

        return heun(N, V, X_PRED, x_t)


def load_checkpoint(spec):
    from training.checkpoints import resolve_checkpoint

    return resolve_checkpoint(spec)


def main():
    parser = argparse.ArgumentParser(description='Generate I-frames for genframe codec')
    parser.add_argument('video', help='Path to input video (for timestamp/fps/frame count)')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--artifact', '-a', type=str, default=None)
    parser.add_argument('--starting_date', type=str, default='2020-01-01T00:00:00')
    parser.add_argument('--output', '-o', type=str, default='iframes.npz')
    parser.add_argument('--limit_frames', type=int, default=None)
    parser.add_argument('--steps', '-n', type=int, default=100)
    parser.add_argument(
        '--sample_interval', type=float, default=60.0, help='Seconds between generated samples (default 60.0)'
    )
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--fps', type=float, default=None)
    args = parser.parse_args()
    torch.manual_seed(42)

    # Load model
    config, checkpoint = None, None
    if args.config:
        config = toml.load(args.config)
    if args.artifact:
        print(f'Loading checkpoint: {args.artifact}')
        checkpoint, config_path = load_checkpoint(args.artifact)
        if config is None:
            config = toml.load(config_path)
    elif args.checkpoint:
        checkpoint = args.checkpoint
    assert config is not None and checkpoint is not None

    print('Loading model...')
    model = LocalPriorTrainer.from_config(config)
    ckpt = torch.load(checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt, strict=False)
    model = model.to(device).eval()
    if hasattr(torch, 'compile'):
        model = torch.compile(model)

    # Video metadata (no decoding needed)
    start_dt = datetime.fromisoformat(args.starting_date)
    base = Path(args.video).stem
    video_dt = datetime.strptime(base[:13], '%y%m%d_%H%M%S')
    video_start_offset = (video_dt - start_dt).total_seconds()

    cap = cv2.VideoCapture(args.video)
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    W, H = 256, 256
    t_start = video_start_offset
    duration_secs = total_frames / fps
    sample_times = np.arange(t_start, t_start + duration_secs + args.sample_interval, args.sample_interval)
    n_samples = len(sample_times)

    print(f'{n_samples} samples to generate ({args.sample_interval} sec interval, {args.steps} steps)')
    print(f'Video: {total_frames} frames @ {fps} fps, {duration_secs:.1f} sec')

    latent_noise = torch.randn(1, model.latent_sampler.noise_dim, device=device)
    x_noise = torch.randn(1, 3, H, W, device=device)

    all_frames = np.zeros((n_samples, H, W, 3), dtype=np.uint8)

    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        for i in tqdm(range(0, n_samples, args.batch_size)):
            batch_t = sample_times[i : i + args.batch_size]
            t_tensor = torch.tensor(batch_t, device=device, dtype=torch.float32)
            b_noise = latent_noise.expand(len(batch_t), -1)

            h, z_p = model.get_latents(t_tensor, b_noise)
            Ys = model.inference_with_latents(h, z_p, x_noise, N=args.steps)

            for j in range(len(batch_t)):
                rgb = ((Ys[j].cpu().float().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                all_frames[i + j] = rgb.transpose(1, 2, 0)

    elapsed = time.perf_counter() - t0
    print(f'Generated {n_samples} frames in {elapsed:.1f}s ({n_samples / elapsed:.2f} fps)')

    np.savez_compressed(
        args.output,
        frames=all_frames,
        times=sample_times,
        sample_interval=args.sample_interval,
    )
    size_mb = os.path.getsize(args.output) / 1024 / 1024
    print(f'Saved {args.output} ({size_mb:.1f} MB)')


if __name__ == '__main__':
    main()

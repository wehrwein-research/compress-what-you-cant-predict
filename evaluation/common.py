#!/usr/bin/env python3
"""Shared evaluation infrastructure for codec comparison."""

import os
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchmetrics.image as tmi
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TIMESCALE_DATA = Path(os.environ.get('TIMESCALE_DATA', 'data/timescale'))
TIMESCALE_RESULTS = Path(os.environ.get('TIMESCALE_RESULTS', 'results'))
CLUSTER_FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')  # needs libvvenc and libvmaf
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# --- Metrics ---


def _rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    """Convert NCHW RGB [0,1] to YCbCr [0,1] (BT.601 full-range)."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.16875 * r - 0.33126 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.41869 * g - 0.08131 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


class MetricAccumulator:
    """Batched GPU-accelerated quality metrics.

    PSNR: YUV-weighted (6·Y + U + V) / 8 — JVET/MPEG standard.
    SSIM / MS-SSIM: computed on luma (Y) channel — video coding convention.
    """

    def __init__(self, batch_size=2048):
        self.psnr_y = tmi.PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.psnr_u = tmi.PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.psnr_v = tmi.PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim_m = tmi.StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.msssim_m = tmi.MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.batch_size = batch_size
        self._orig, self._recon = [], []

    def add(self, recon_rgb, orig_rgb):
        self._recon.append(recon_rgb)
        self._orig.append(orig_rgb)
        if len(self._orig) >= self.batch_size:
            self._flush()

    @torch.no_grad()
    def _flush(self):
        if not self._orig:
            return
        orig = torch.from_numpy(np.stack(self._orig)).permute(0, 3, 1, 2).float().to(device) / 255.0
        recon = torch.from_numpy(np.stack(self._recon)).permute(0, 3, 1, 2).float().to(device) / 255.0
        orig_yuv = _rgb_to_ycbcr(orig)
        recon_yuv = _rgb_to_ycbcr(recon)
        self.psnr_y.update(recon_yuv[:, 0:1], orig_yuv[:, 0:1])
        self.psnr_u.update(recon_yuv[:, 1:2], orig_yuv[:, 1:2])
        self.psnr_v.update(recon_yuv[:, 2:3], orig_yuv[:, 2:3])
        self.ssim_m.update(recon_yuv[:, 0:1], orig_yuv[:, 0:1])
        self.msssim_m.update(recon_yuv[:, 0:1], orig_yuv[:, 0:1])
        self._orig.clear()
        self._recon.clear()

    def compute(self):
        self._flush()
        py = self.psnr_y.compute().item()
        pu = self.psnr_u.compute().item()
        pv = self.psnr_v.compute().item()
        return {
            'psnr': round((6 * py + pu + pv) / 8, 4),
            'psnr_y': round(py, 4),
            'ssim': round(self.ssim_m.compute().item(), 4),
            'msssim': round(self.msssim_m.compute().item(), 4),
        }


# --- VMAF ---


def compute_vmaf(ffmpeg, orig_frames, recon_frames, work_dir):
    """Mean VMAF score for a clip. Frames are HWC uint8 numpy arrays.

    Requires FFmpeg built with --enable-libvmaf.
    """
    ref_dir = work_dir / 'vmaf_ref'
    dec_dir = work_dir / 'vmaf_dec'
    ref_dir.mkdir(exist_ok=True)
    dec_dir.mkdir(exist_ok=True)
    from PIL import Image

    for i, (orig, recon) in enumerate(zip(orig_frames, recon_frames)):
        Image.fromarray(orig).save(str(ref_dir / f'{i:05d}.png'))
        Image.fromarray(recon).save(str(dec_dir / f'{i:05d}.png'))
    vmaf_log = work_dir / 'vmaf.json'
    subprocess.run(
        [
            ffmpeg,
            '-hide_banner',
            '-loglevel',
            'error',
            '-i',
            str(ref_dir / '%05d.png'),
            '-i',
            str(dec_dir / '%05d.png'),
            '-filter_complex',
            f'[0:v][1:v]libvmaf=log_fmt=json:log_path={vmaf_log}',
            '-f',
            'null',
            '-',
        ],
        check=True,
    )
    with open(vmaf_log) as f:
        return json.load(f)['pooled_metrics']['vmaf']['mean']


# --- Video I/O ---


def read_frames(video_path, total_frames, W=256, H=256):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2RGB))
    cap.release()
    return np.array(frames)


def video_metadata(video_path):
    """Returns (fps, total_frames)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, total


# --- CLI ---


def common_args(parser):
    """Add shared CLI flags to an argparse parser."""
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        help='Preprocessed dataset root (or video dir for --virat)',
    )
    parser.add_argument(
        '--split',
        type=str,
        default=None,
        help='Split: test_dispersed, test_after, test_within',
    )
    parser.add_argument('--output', '-o', type=str, default=None)
    parser.add_argument('--limit_frames', type=int, default=None)
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--intra_period', type=int, default=32)
    parser.add_argument('--sweep_qp', type=int, nargs='+', default=None)
    parser.add_argument('--sweep_intra', type=int, nargs='+', default=None)
    parser.add_argument('--metric_batch_size', type=int, default=64)
    parser.add_argument(
        '--size',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        default=None,
        help='Resize frames to H W before coding (default: as stored on disk)',
    )


def model_args(parser):
    """Add prior-model CLI flags."""
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--artifact', '-a', type=str, default=None)
    parser.add_argument('--genframes', type=str, nargs='*', default=None)
    parser.add_argument('--steps', '-n', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--sample_interval', type=float, default=1.0)
    # VIRAT
    parser.add_argument('--virat', action='store_true')
    parser.add_argument('--n_mid', type=int, default=64)
    parser.add_argument('--n_bot', type=int, default=64)
    parser.add_argument('--sample_fps', type=float, default=1.0)
    parser.add_argument('--max_videos', type=int, default=None)


RESIDUAL_PACKINGS = {
    # name: (half-range of the packed interval, round before casting to uint8)
    'trunc': (2.0, False),  # legacy: .astype(uint8) floors, costs 6 dB and a -1px DC bias
    'round': (2.0, True),  # same range, unbiased
    'round1': (1.0, True),  # 2x finer, but clips once the prior error exceeds 1.0
}


def pack_args(parser):
    """Add the residual uint8 packing flag."""
    parser.add_argument(
        '--pack',
        choices=sorted(RESIDUAL_PACKINGS),
        default='trunc',
        help='Residual->uint8 packing (default trunc reproduces the original behavior)',
    )


def pack_residual(R, mode):
    """(3,H,W) float residual -> (H,W,3) uint8 ready for rgb_to_i420."""
    off, rnd = RESIDUAL_PACKINGS[mode]
    u8 = (R + off) * (255.0 / (2 * off))
    if rnd:
        u8 = np.round(u8)
    return u8.clip(0, 255).astype(np.uint8).transpose(1, 2, 0)


def unpack_residual(u8_rgb, mode):
    """(H,W,3) uint8 -> (3,H,W) float residual."""
    off, _ = RESIDUAL_PACKINGS[mode]
    return torch.from_numpy(u8_rgb).permute(2, 0, 1).float() / (255.0 / (2 * off)) - off


def h266_args(parser):
    """Add h266 encoder specific CLI flags."""
    parser.add_argument('--preset', '-p', type=int, default=0, help='Encoder effort level, higher is better: [0-4]')
    parser.add_argument('--ffmpeg', default=CLUSTER_FFMPEG, help='Path to FFmpeg for VMAF scoring')


def _resolve_dataset(dataset):
    """Resolve dataset name or path to a directory."""
    p = Path(dataset)
    if p.is_dir():
        return p
    resolved = TIMESCALE_DATA / dataset
    assert resolved.is_dir(), f'{dataset} not found as path or under {TIMESCALE_DATA}'
    return resolved


def discover_clips(args):
    """Resolve clip paths. Returns list of (name, path).
    For VIRAT, sets args._video_ids: name -> int."""
    dataset_dir = _resolve_dataset(args.dataset)

    if getattr(args, 'virat', False):
        all_videos = sorted(dataset_dir.glob('*.mp4'))
        assert all_videos, f'No .mp4 files in {dataset_dir}'
        args._video_ids = {v.stem: i for i, v in enumerate(all_videos)}
        if getattr(args, 'max_videos', None):
            all_videos = all_videos[: args.max_videos]
        return [(v.stem, str(v)) for v in all_videos]

    assert args.split, '--split required for preprocessed datasets'
    split_dir = dataset_dir / args.split
    assert split_dir.exists(), f'{split_dir} not found'
    clips = sorted((d for d in split_dir.iterdir() if d.is_dir()), key=lambda d: int(d.name))
    assert clips, f'no clips in {split_dir}'
    return [(d.name, str(d)) for d in clips]


def read_clip(clip_dir, limit=None, size=None):
    """Read RGB frames from a preprocessed JPEG directory. size=(H, W) resizes; None keeps them as stored."""
    jpegs = sorted(Path(clip_dir).glob('*.jpeg'), key=lambda p: int(p.stem))
    if limit:
        jpegs = jpegs[:limit]
    frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in jpegs]
    if size is not None:
        frames = [cv2.resize(f, (size[1], size[0]), interpolation=cv2.INTER_AREA) for f in frames]
    return np.array(frames)


def load_clip(args, path):
    """Load frames and determine fps for a clip. Returns (frames, fps).
    Sets args._frame_hw so prepare_prior can match the prior to the frames."""
    size = getattr(args, 'size', None)
    if getattr(args, 'virat', False):
        fps_det, total = video_metadata(path)
        fps = args.fps or fps_det
        if args.limit_frames:
            total = min(total, args.limit_frames)
        H, W = size or (256, 256)
        frames = read_frames(path, total, W=W, H=H)
    else:
        assert args.fps, '--fps required for preprocessed clips'
        frames, fps = read_clip(path, args.limit_frames, size), args.fps
    args._frame_hw = frames.shape[1:3]
    return frames, fps


def sweep_grid(args):
    """Returns list of (intra_period, qp) operating points."""
    ips = args.sweep_intra or [args.intra_period]
    qps = args.sweep_qp or [None]
    return [(ip, qp) for ip in ips for qp in qps]


# --- Output ---


def resolve_output(args, method):
    """Return output path: explicit -o or auto-generated under TIMESCALE_RESULTS."""
    if args.output:
        return args.output
    dataset = Path(args.dataset).name
    artifact = getattr(args, 'artifact', None)
    parts = [dataset, args.split, method]
    if artifact:
        parts.append(artifact.partition(':')[0])
    if getattr(args, 'pack', 'trunc') != 'trunc':
        parts.append(f'pack{args.pack}')
    if getattr(args, 'iframe_qp_offset', 0):
        parts.append(f'iqp{args.iframe_qp_offset:+d}')
    return str(TIMESCALE_RESULTS / f'{"_".join(parts)}.json')


def make_config(intra_period, qp, **extra):
    cfg = {'intra_period': intra_period}
    if qp is not None:
        cfg['qp'] = qp
    cfg.update(extra)
    return cfg


def write_results(path, method, dataset, test, points, model_bytes=0):
    result = {
        'method': method,
        'dataset': dataset,
        'test': test,
        'model_bytes': model_bytes,
        'points': points,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\nSaved {method} results to {path}')


def clip_metrics(bpp, metrics, total_frames, total_bytes=None):
    out = {'bpp': bpp, **metrics, 'frames': total_frames}
    if total_bytes is not None:
        out['bytes'] = int(total_bytes)
    return out


def model_param_bytes(model, dtype_bytes=2):
    """Deployment cost of a model's parameters in bytes. Default fp16."""
    return sum(p.numel() for p in model.parameters()) * dtype_bytes


# --- Model loading ---


def load_model(args):
    import toml
    from training.checkpoints import resolve_checkpoint

    config, checkpoint = None, None
    if args.config:
        config = toml.load(args.config)
    if args.artifact:
        print(f'Loading checkpoint: {args.artifact}')
        checkpoint, config_path = resolve_checkpoint(args.artifact)
        if config is None:
            config = toml.load(config_path)
    elif args.checkpoint:
        checkpoint = args.checkpoint
    assert config is not None and checkpoint is not None, 'Need --artifact or (--config + --checkpoint)'

    if 'sphere_prior' in config:
        from models.sphere import SpherePriorTrainer

        print('Loading sphere prior model...')
        model = SpherePriorTrainer.from_config(config)
    else:
        from genframe_codec import LocalPriorTrainer

        print('Loading prior model...')
        model = LocalPriorTrainer.from_config(config)
    ckpt = torch.load(checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt, strict=False)
    model = model.to(device).eval()
    if getattr(args, 'compile', True):
        model = torch.compile(model)
    return model


# --- Prior generation ---


def _fit(Y, hw):
    """Resize a (3, H, W) prior frame to the clip's frame size when the model ran at another resolution."""
    if hw is None or tuple(Y.shape[1:]) == tuple(hw):
        return Y
    return F.interpolate(Y[None], size=tuple(hw), mode='bicubic', antialias=True)[0].clamp(-1, 1)


def _generate_samples(model, timestamps, steps, batch_size, hw=None):
    """Run prior model at timestamps. Returns {timestamp: tensor}, resized to hw=(H, W) if given."""
    cached_Y = {}
    is_sphere = hasattr(model, 'prior_only')
    if not is_sphere:
        W, H = 256, 256
        latent_noise = torch.randn(1, model.latent_sampler.noise_dim, device=device)
        x_noise = torch.randn(1, 3, H, W, device=device)

    with (
        torch.inference_mode(),
        torch.autocast(device_type=device.type, dtype=torch.bfloat16),
    ):
        for i in tqdm(range(0, len(timestamps), batch_size), desc='  Prior', leave=False):
            batch = timestamps[i : i + batch_size]
            t = torch.tensor(batch, device=device, dtype=torch.float32)
            if is_sphere:
                Ys = model.prior_only(t)
            else:
                h, z_p = model.get_latents(t, latent_noise.expand(len(batch), -1))
                Ys = model.inference_with_latents(h, z_p, x_noise, N=steps)
            for j, ts in enumerate(batch):
                cached_Y[ts] = _fit(Ys[j].to(torch.float32), hw).cpu()
    return cached_Y


def _lerp_prior(cached_Y, sample_times, t):
    idx = np.clip(np.searchsorted(sample_times, t, side='right') - 1, 0, len(sample_times) - 2)
    t0, t1 = sample_times[idx], sample_times[idx + 1]
    s = (t - t0) / (t1 - t0) if t1 != t0 else 0.0
    return torch.lerp(cached_Y[t0], cached_Y[t1], float(s))


def _virat_timestamps(video_id, n_samples, n_mid, n_bot):
    slot = n_mid * n_bot
    return [video_id * slot + i * slot // n_samples for i in range(n_samples)]


def prepare_prior(model, args, clip_name, fps, total_frames, vid_idx=0):
    """Prepare prior for a clip. Returns lookup_fn(frame_idx) -> tensor [-1,1].
    clip_name is seconds-since-start for preprocessed clips, or video stem for VIRAT.
    The prior is resized to the frames load_clip last returned."""
    hw = getattr(args, '_frame_hw', None)
    if getattr(args, 'virat', False):
        video_id = args._video_ids[clip_name]
        step = max(1, round(fps / args.sample_fps))
        n_samples = (total_frames + step - 1) // step
        timestamps = _virat_timestamps(video_id, n_samples, args.n_mid, args.n_bot)
        cached_Y = _generate_samples(model, timestamps, args.steps, args.batch_size, hw)
        return lambda idx: cached_Y[timestamps[min(idx // step, len(timestamps) - 1)]]

    t_start = float(clip_name)

    if getattr(args, 'genframes', None):
        gf_path = args.genframes[min(vid_idx, len(args.genframes) - 1)]
        data = np.load(gf_path)
        sample_times = data['times']
        cached_Y = {
            t: _fit(torch.from_numpy(data['frames'][i]).permute(2, 0, 1).float() / 127.5 - 1.0, hw)
            for i, t in enumerate(sample_times)
        }
        return lambda idx: _lerp_prior(cached_Y, sample_times, t_start + idx / fps)

    # Generate samples at regular time intervals
    duration = total_frames / fps
    sample_times = np.arange(t_start, t_start + duration + args.sample_interval, args.sample_interval)
    print(f'  Generating {len(sample_times)} prior samples...')
    cached_Y = _generate_samples(model, sample_times.tolist(), args.steps, args.batch_size, hw)
    return lambda idx: _lerp_prior(cached_Y, sample_times, t_start + idx / fps)


def build_iframe_yuv(lookup_fn, total_frames, intra_period):
    """Build I-frame YUV dict keyed by iframe index."""
    from genframe_codec import tensor_to_i420

    n = (total_frames + intra_period - 1) // intra_period
    return {i: tensor_to_i420(lookup_fn(i * intra_period)) for i in range(n)}

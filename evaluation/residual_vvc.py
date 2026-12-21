#!/usr/bin/env python3
"""Residual VVC (H.266) evaluation — encode (original - prior) via libvvenc."""

import shutil
import os
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from common import (
    MetricAccumulator,
    clip_metrics,
    common_args,
    compute_vmaf,
    discover_clips,
    load_clip,
    load_model,
    make_config,
    model_args,
    prepare_prior,
    resolve_output,
    sweep_grid,
    write_results,
)

CLUSTER_FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')  # needs libvvenc and libvmaf


def encode_residuals(ffmpeg, residuals, qp, intra_period, work_dir, preset, fps):
    """Pipe rgb24 residuals into ffmpeg+libvvenc; return bitstream path."""
    H, W = residuals[0].shape[:2]
    bitstream = work_dir / 'resid.mp4'
    # Random-access encoding with hierarchical B-frames (libvvenc default), matching
    # the baseline vvc.py configuration. See evaluation/vvc.py for rationale.
    p = subprocess.Popen(
        [
            ffmpeg,
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-f',
            'rawvideo',
            '-pix_fmt',
            'rgb24',
            '-s',
            f'{W}x{H}',
            '-r',
            str(fps),
            '-i',
            'pipe:0',
            '-c:v',
            'libvvenc',
            '-qp',
            str(qp),
            '-qpa',
            '0',
            '-preset',
            preset,
            '-vvenc-params',
            f'intraperiod={intra_period}:threads=8',
            str(bitstream),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for r in residuals:
            p.stdin.write(r.tobytes())
        p.stdin.close()
    except BrokenPipeError:
        pass
    _, stderr = p.communicate()
    assert p.returncode == 0, f'libvvenc encode failed:\n{stderr.decode()}'
    return bitstream


def decode_residuals(ffmpeg, bitstream, W, H):
    """Pipe rgb24 frames out of ffmpeg; return (N, H, W, 3) uint8 array.

    Force full-range (pc) YUV->RGB: the residuals are coded full-range, but
    ffmpeg defaults to limited/TV range on decode and expands tv->full, which
    corrupts the recovered residuals. See vvc.py::ffmpeg_decode.
    """
    out = subprocess.run(
        [
            ffmpeg,
            '-hide_banner',
            '-loglevel',
            'error',
            '-i',
            str(bitstream),
            '-vf',
            'scale=in_range=pc:out_range=pc',
            '-pix_fmt',
            'rgb24',
            '-f',
            'rawvideo',
            'pipe:1',
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(out.stdout, dtype=np.uint8).reshape(-1, H, W, 3)


def run(ffmpeg, orig_frames, lookup_fn, fps, intra_period, work_dir, preset, mbs=128, qp=None):
    H, W = orig_frames.shape[1], orig_frames.shape[2]
    n = len(orig_frames)

    residuals = []
    for idx in range(n):
        Y = lookup_fn(idx)
        X_f32 = torch.from_numpy(orig_frames[idx]).permute(2, 0, 1).float() / 127.5 - 1.0
        R = X_f32 - Y
        r_u8 = ((R.numpy() + 2) * 63.75).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
        residuals.append(r_u8)

    bitstream = encode_residuals(ffmpeg, residuals, qp, intra_period, work_dir, preset, fps)
    bs_bytes = bitstream.stat().st_size

    recon_resid = decode_residuals(ffmpeg, bitstream, W, H)
    if len(recon_resid) != n:
        print(f'    WARNING: expected {n} recon frames, got {len(recon_resid)}')
        n = min(n, len(recon_resid))

    acc = MetricAccumulator(mbs)
    recon_list = []
    for idx in range(n):
        Y = lookup_fn(idx)
        R_hat = torch.from_numpy(recon_resid[idx]).permute(2, 0, 1).float() / 63.75 - 2.0
        X_recon = ((Y + R_hat).clamp(-1, 1) + 1) * 127.5
        recon = X_recon.numpy().clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
        acc.add(recon, orig_frames[idx])
        recon_list.append(recon)

    bpp = (bs_bytes * 8) / (n * W * H)
    result = clip_metrics(bpp, acc.compute(), n)
    with tempfile.TemporaryDirectory(prefix='vmaf_') as vmaf_dir:
        result['vmaf'] = round(compute_vmaf(ffmpeg, orig_frames[:n], recon_list, Path(vmaf_dir)), 4)
    return result


def main():
    parser = argparse.ArgumentParser(description='Residual VVC (H.266) evaluation')
    common_args(parser)
    model_args(parser)
    parser.set_defaults(sweep_qp=[22, 27, 32, 37, 42], intra_period=32)
    parser.add_argument('--ffmpeg', default=CLUSTER_FFMPEG, help='Path to FFmpeg binary with libvvenc')
    parser.add_argument('--preset', default='slower', choices=['faster', 'fast', 'medium', 'slow', 'slower'])
    args = parser.parse_args()

    ffmpeg = args.ffmpeg
    assert shutil.which(ffmpeg), f'FFmpeg not found at {ffmpeg}'
    check = subprocess.run([ffmpeg, '-hide_banner', '-codecs'], capture_output=True, text=True)
    assert 'libvvenc' in check.stdout, f'FFmpeg at {ffmpeg} was not built with libvvenc'

    torch.manual_seed(42)
    clips = discover_clips(args)
    model = None if getattr(args, 'genframes', None) else load_model(args)
    op_points = sweep_grid(args)
    points = {op: {} for op in op_points}

    for vid_idx, (name, path) in enumerate(clips):
        orig, fps = load_clip(args, path)
        total = len(orig)
        print(f'\n# Clip {vid_idx + 1}/{len(clips)}: {name}')

        lookup_fn = prepare_prior(model, args, name, fps, total, vid_idx)

        for ip, qp in op_points:
            with tempfile.TemporaryDirectory(prefix='resid_vvc_') as tmpdir:
                result = run(
                    ffmpeg,
                    orig,
                    lookup_fn,
                    fps,
                    ip,
                    Path(tmpdir),
                    args.preset,
                    args.metric_batch_size,
                    qp,
                )
            points[(ip, qp)][name] = result
            qs = f' QP={qp}' if qp is not None else ''
            vmaf_str = f'  VMAF={result["vmaf"]:.2f}' if 'vmaf' in result else ''
            print(
                f'  GOP={ip}{qs}: BPP={result["bpp"]:.4f}  PSNR={result["psnr"]:.2f}  SSIM={result["ssim"]:.4f}{vmaf_str}'
            )

    json_points = [{'config': make_config(ip, qp), 'clips': c} for (ip, qp), c in points.items()]
    output = resolve_output(args, 'residual_vvc')
    write_results(output, 'residual_vvc', Path(args.dataset).name, args.split, json_points)


if __name__ == '__main__':
    main()

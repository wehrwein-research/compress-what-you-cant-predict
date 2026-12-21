#!/usr/bin/env python3
"""VVC baseline encoder using FFmpeg + libvvenc for rate-distortion evaluation.

Encodes test clips at multiple QP values, computes YUV-weighted PSNR / luma
SSIM / luma MS-SSIM per clip, and outputs a JSON consumable by plot_rd.py.

Supports both intra-only (--intra_period 1) and inter-prediction modes.
Each clip is a subdirectory of .jpeg frames under the split directory.

Requires: FFmpeg built with --enable-libvvenc (VVenC).

FFmpeg setup:
  Point $FFMPEG at an FFmpeg built with libvvenc and libvmaf (default: `ffmpeg`
  on PATH). LD_LIBRARY_PATH for libvvenc is set by
  evaluation/run_eval.sh (sourced from .env or injected by the shell wrapper).

Default config follows docs/baselines.md: random-access encoding with
hierarchical B-frames (libvvenc default), intra period 32, preset 'slower'
(highest-quality VVenC preset, approximates VTM CTC compression efficiency).
VVenC's low-delay mode is not used because libvvenc requires intraperiod=-1
(single IDR only) for LD, which is too restrictive for our use case.

Usage:
  # Via dispatch:
  ./evaluation/dispatch_eval.sh vvc \
      --dataset rane_52wks --split test_after \
      --sweep_qp 22 27 32 37 42

  # Direct:
  uv run python evaluation/vvc.py --dataset rane_8wks --split test_after \\
      --sweep_qp 22 27 32 37 42

  # Intra-only:
  uv run python evaluation/vvc.py --dataset rane_8wks --split test_after \\
      --intra_period 1 --sweep_qp 22 27 32 37 42
"""

import shutil
import os
import argparse
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from common import (
    MetricAccumulator,
    common_args,
    compute_vmaf,
    discover_clips,
    resolve_output,
    write_results,
)

CLUSTER_FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')  # needs libvvenc and libvmaf

# Clip encodes are independent and CPU-bound, so we run them concurrently.
# subprocess.run releases the GIL, so threads (not processes) suffice.
# MAX_WORKERS * ENCODE_THREADS should match request_cpus in submit_baselines.sh.
# Smoke-test threads=4 vs 8 on the cluster to pick the best worker/thread split.
MAX_WORKERS = 8
ENCODE_THREADS = 4


# ---------------------------------------------------------------------------
# FFmpeg + libvvenc encode/decode
# ---------------------------------------------------------------------------


def ffmpeg_encode(ffmpeg, frame_paths, qp, intra_period, work_dir, preset='slower'):
    """Encode JPEG frames with libvvenc. Returns (bitstream_path, encode_seconds)."""
    concat_file = work_dir / 'concat.txt'
    with open(concat_file, 'w') as f:
        for p in frame_paths:
            f.write(f"file '{p}'\n")

    bitstream = work_dir / 'bitstream.mp4'
    t0 = time.time()
    # Random-access encoding with hierarchical B-frames (libvvenc default). Intra refresh
    # every `intra_period` frames (IDR). qpa=0 disables perceptual optimization for fair PSNR.
    # threads=ENCODE_THREADS so MAX_WORKERS concurrent encodes fit request_cpus. We do not use
    # libvvenc's low-delay mode because it requires intraperiod=-1 (single IDR only).
    subprocess.run(
        [
            ffmpeg,
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-f',
            'concat',
            '-safe',
            '0',
            '-i',
            str(concat_file),
            '-c:v',
            'libvvenc',
            '-qp',
            str(qp),
            '-qpa',
            '0',
            '-preset',
            preset,
            '-vvenc-params',
            f'intraperiod={intra_period}:threads={ENCODE_THREADS}',
            str(bitstream),
        ],
        check=True,
    )
    return bitstream, time.time() - t0


def ffmpeg_decode(ffmpeg, bitstream, width, height):
    """Decode bitstream to RGB frames via pipe. Returns list of HWC uint8 arrays.

    Source JPEGs are full-range (yuvj420p/PC) and libvvenc codes those full-range
    values, but ffmpeg's default YUV->RGB assumes limited/TV range and expands
    tv->full, capping PSNR-Y around ~28 dB regardless of QP. Force full-range
    interpretation so recon matches the full-range reference frames.
    """
    result = subprocess.run(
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
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, height, width, 3)
    return list(frames)


# ---------------------------------------------------------------------------
# Clip evaluation
# ---------------------------------------------------------------------------


def evaluate_clip(
    ffmpeg, clip_name, frame_paths, qp, intra_period, work_dir, width, height, preset, mbs, do_vmaf=False
):
    """Encode one clip at a given QP and return its metrics dict."""
    n = len(frame_paths)
    orig_frames = [np.array(Image.open(f).convert('RGB')) for f in frame_paths]

    bitstream, encode_time = ffmpeg_encode(ffmpeg, frame_paths, qp, intra_period, work_dir, preset)
    bs_bytes = bitstream.stat().st_size
    recon_frames = ffmpeg_decode(ffmpeg, bitstream, width, height)

    if len(recon_frames) != n:
        print(f'    WARNING: expected {n} recon frames, got {len(recon_frames)}')
        n = min(n, len(recon_frames))
        orig_frames = orig_frames[:n]
        recon_frames = recon_frames[:n]

    bpp = (bs_bytes * 8) / (n * width * height)
    acc = MetricAccumulator(mbs)
    for recon, orig in zip(recon_frames, orig_frames):
        acc.add(recon, orig)
    metrics = acc.compute()

    vmaf_score = None
    if do_vmaf:
        vmaf_score = compute_vmaf(ffmpeg, orig_frames, recon_frames, work_dir)
        metrics['vmaf'] = round(vmaf_score, 4)

    vmaf_str = f'  VMAF={vmaf_score:.2f}' if vmaf_score is not None else ''
    print(
        f'    bpp={bpp:.4f}  PSNR-YUV={metrics["psnr"]:.2f}  PSNR-Y={metrics["psnr_y"]:.2f}  '
        f'MS-SSIM={metrics["msssim"]:.4f}{vmaf_str}  time={encode_time:.1f}s'
    )
    return {'bpp': round(bpp, 6), **metrics, 'frames': n, 'bytes': int(bs_bytes)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description='VVC (libvvenc) baseline R-D evaluation')
    common_args(parser)
    parser.set_defaults(sweep_qp=[22, 27, 32, 37, 42], intra_period=32)
    parser.add_argument('--ffmpeg', default=CLUSTER_FFMPEG, help='Path to FFmpeg binary with libvvenc and libvmaf')
    parser.add_argument('--preset', default='slower', choices=['faster', 'fast', 'medium', 'slow', 'slower'])
    args = parser.parse_args()

    ffmpeg = args.ffmpeg
    print(f'Checking FFmpeg at {ffmpeg}...', flush=True)
    assert shutil.which(ffmpeg), f'FFmpeg not found at {ffmpeg}'
    check = subprocess.run([ffmpeg, '-hide_banner', '-codecs'], capture_output=True, text=True)
    assert 'libvvenc' in check.stdout, f'FFmpeg at {ffmpeg} was not built with libvvenc'
    print('FFmpeg OK.', flush=True)

    print('Discovering clips...', flush=True)
    clips = discover_clips(args)

    first_frame = next(Path(clips[0][1]).iterdir())
    with Image.open(first_frame) as img:
        width, height = img.size
    dataset_name = Path(args.dataset).name
    test_name = args.split
    mode = 'intra' if args.intra_period == 1 else f'inter-ip{args.intra_period}'
    method_name = 'vvc_intra' if args.intra_period == 1 else f'vvc_ip{args.intra_period}'

    print(f'FFmpeg:  {ffmpeg}')
    print(f'Dataset: {dataset_name} / {test_name}')
    print(f'Clips: {len(clips)} ({width}x{height})')
    print(f'Mode: {mode}, Preset: {args.preset}, QPs: {args.sweep_qp}\n')

    print(f'Parallelism: {MAX_WORKERS} workers x {ENCODE_THREADS} threads/encode\n')

    points = []
    for qp in args.sweep_qp:
        print(f'=== QP={qp} ===')
        clip_results = {}
        with tempfile.TemporaryDirectory(prefix='vvc_') as tmpdir:
            work_root = Path(tmpdir)

            def run_clip(item):
                clip_idx, (clip_name, clip_path) = item
                frame_paths = sorted(Path(clip_path).glob('*.jpeg'), key=lambda p: int(p.stem))
                if args.limit_frames:
                    frame_paths = frame_paths[: args.limit_frames]
                print(f'  Clip {clip_idx + 1}/{len(clips)}: {clip_name} ({len(frame_paths)} frames)', flush=True)
                clip_work = work_root / f'clip{clip_idx}'
                clip_work.mkdir(parents=True, exist_ok=True)
                res = evaluate_clip(
                    ffmpeg,
                    clip_name,
                    frame_paths,
                    qp,
                    args.intra_period,
                    clip_work,
                    width,
                    height,
                    args.preset,
                    args.metric_batch_size,
                    do_vmaf=True,
                )
                return clip_name, res

            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = [ex.submit(run_clip, item) for item in enumerate(clips)]
                for fut in as_completed(futures):
                    clip_name, res = fut.result()
                    clip_results[clip_name] = res

        avg_bpp = np.mean([c['bpp'] for c in clip_results.values()])
        avg_psnr = np.mean([c['psnr'] for c in clip_results.values()])
        print(f'  Avg: bpp={avg_bpp:.4f}  PSNR-YUV={avg_psnr:.2f}\n')
        points.append({'config': {'qp': qp, 'intra_period': args.intra_period}, 'clips': clip_results})

    output = resolve_output(args, method_name)
    write_results(output, method_name, dataset_name, test_name, points, model_bytes=0)


if __name__ == '__main__':
    main()

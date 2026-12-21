#!/usr/bin/env python3
"""DCVC-FM baseline — SOTA neural video codec (CVPR 2024).

Wraps Microsoft's DCVC-FM repo. Symlinks .jpeg clips into DCVC-FM's expected
PNG layout, generates the dataset config JSON, and runs test_video.py.

PSNR is YUV-weighted (6·Y + U + V) / 8, matching vvc.py and baseline_h264.py,
via a patch to DCVC-FM's test_helper.py get_distortion function.

Setup: bash baselines/setup_dcvc.sh <install-dir>

Usage:
  # Via dispatch (recommended):
  (run on 4/17 - 32 intra to match vvc)
  ./evaluation/dispatch_eval.sh dcvc \
    --dataset rane_52wks --split test_after \
    --dcvc-dir ${DCVC_DIR} \
    --q-indexes 10 25 40 55 --float16 --workers 8 --intra_period 32

  # Direct:
  uv run python evaluation/dcvc.py --dataset rane_52wks --split test_after \\
      --dcvc-dir path/to/DCVC-FM --q-indexes 10 25 40 55 --intra_period 32

  # Intra-only:
  uv run python evaluation/dcvc.py --dataset rane_8wks --split test_after \\
      --dcvc-dir path/to/DCVC-FM --force-intra --q-indexes 10 25 40 55
"""

import os
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from common import (
    common_args,
    discover_clips,
    resolve_output,
    write_results,
)

CLUSTER_FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')  # needs libvvenc and libvmaf


def _ckpt_param_bytes(path, dtype_bytes=2):
    """fp16 deployment size of a torch checkpoint — matches common.model_param_bytes."""
    import torch

    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict):
        for k in ('state_dict', 'model', 'net'):
            if k in ckpt and isinstance(ckpt[k], dict):
                ckpt = ckpt[k]
                break
    return sum(t.numel() for t in ckpt.values() if torch.is_tensor(t)) * dtype_bytes


# ---------------------------------------------------------------------------
# DCVC-FM workspace preparation
# ---------------------------------------------------------------------------


def prepare_workspace(clips, work_dir, dataset_name, width, height, intra_period):
    """Create symlinked PNG directory and dataset config JSON for DCVC-FM.

    DCVC-FM expects:
      root_path/base_path/sequence_name/im00001.png, im00002.png, ...
    and a JSON config describing each sequence's resolution and frame count.
    """
    dataset_dir = work_dir / dataset_name
    dataset_dir.mkdir()

    sequences = {}
    for clip_name, frame_paths in clips:
        clip_dir = dataset_dir / clip_name
        clip_dir.mkdir()

        for i, frame_path in enumerate(frame_paths, start=1):
            symlink = clip_dir / f'im{i:05d}.png'
            symlink.symlink_to(Path(frame_path).resolve())

        n = len(frame_paths)
        sequences[clip_name] = {
            'width': width,
            'height': height,
            'frames': n,
            'intra_period': intra_period if intra_period > 0 else n,
        }

    config = {
        'root_path': str(work_dir),
        'test_classes': {
            dataset_name: {
                'test': 1,
                'base_path': dataset_name,
                'src_type': 'png',
                'sequences': sequences,
            }
        },
    }

    config_path = work_dir / 'dataset_config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    return config_path


# ---------------------------------------------------------------------------
# Parse DCVC-FM output
# ---------------------------------------------------------------------------


def compute_results(output_path, dataset_name, clip_names, q_indexes, width, height):
    """Read DCVC-FM's output JSON for bpp, YUV-weighted PSNR, MS-SSIM, and VMAF.

    PSNR is weighted YUV (6·Y + U + V) / 8 via our patch to test_helper.py.
    """
    with open(output_path) as f:
        raw = json.load(f)

    ds = raw[dataset_name]
    points = []

    for rate_idx, q_idx in enumerate(q_indexes):
        key = f'{rate_idx:03d}'
        clip_results = {}

        for clip_name in clip_names:
            r = ds[clip_name][key]
            bpp = r['ave_all_frame_bpp']
            psnr = r['ave_all_frame_psnr']
            msssim = r.get('ave_all_frame_msssim_y', r['ave_all_frame_msssim'])
            vmaf = r.get('vmaf')
            n = r.get('i_frame_num', 0) + r.get('p_frame_num', 0)
            bytes_total = int(round(bpp * n * width * height / 8))

            vmaf_str = f'  VMAF={vmaf:.2f}' if vmaf is not None else ''
            print(f'    {clip_name}: bpp={bpp:.4f}  PSNR-YUV={psnr:.2f}  MS-SSIM={msssim:.4f}{vmaf_str}')

            ssim = r.get('ave_all_frame_ssim')
            entry = {
                'bpp': round(bpp, 6),
                'psnr': round(psnr, 4),
                'ssim': round(ssim, 4) if ssim is not None else 0.0,
                'msssim': round(msssim, 4),
                'frames': n,
                'bytes': bytes_total,
            }
            if vmaf is not None:
                entry['vmaf'] = round(vmaf, 4)
            clip_results[clip_name] = entry

        points.append(
            {
                'config': {'qp': q_idx},
                'clips': clip_results,
            }
        )

    return points


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description='DCVC-FM baseline R-D evaluation')
    common_args(parser)
    parser.add_argument('--dcvc-dir', required=True, help='Path to DCVC-FM repo (contains test_video.py)')
    parser.add_argument('--model-i', default=None, help='I-frame model checkpoint')
    parser.add_argument('--model-p', default=None, help='P-frame model checkpoint')
    parser.add_argument('--rate-num', type=int, default=4, help='Number of rate points (2-64)')
    parser.add_argument(
        '--q-indexes',
        type=int,
        nargs='+',
        default=None,
        help='Quality indexes (0-63, lower=higher quality). Recommended: 10 25 40 55',
    )
    parser.add_argument('--force-intra', action='store_true', help='All-intra mode')
    parser.add_argument('--float16', action='store_true', help='Run in fp16 (faster on 2080 Ti)')
    parser.add_argument('--workers', type=int, default=1, help='Parallel workers for DCVC-FM')
    parser.add_argument('--ffmpeg', default=CLUSTER_FFMPEG, help='FFmpeg binary with libvvenc and libvmaf')
    args = parser.parse_args()

    dcvc_dir = Path(args.dcvc_dir)
    assert (dcvc_dir / 'test_video.py').exists(), f'test_video.py not found in {dcvc_dir}'

    model_i = args.model_i or str(dcvc_dir / 'checkpoints' / 'cvpr2024_image.pth.tar')
    model_p = args.model_p or str(dcvc_dir / 'checkpoints' / 'cvpr2024_video.pth.tar')
    assert Path(model_i).exists(), f'I-frame model not found: {model_i}'
    assert Path(model_p).exists(), f'P-frame model not found: {model_p}'

    dcvc_python = dcvc_dir / '.venv' / 'bin' / 'python'
    assert dcvc_python.exists(), f'DCVC-FM venv not found at {dcvc_python}. Run baselines/setup_dcvc.sh first.'

    clips_meta = discover_clips(args)

    # Build (clip_name, [frame_paths]) list for workspace prep
    clips = []
    for clip_name, clip_path in clips_meta:
        frame_paths = sorted(Path(clip_path).glob('*.jpeg'), key=lambda p: int(p.stem))
        if args.limit_frames:
            frame_paths = frame_paths[: args.limit_frames]
        clips.append((clip_name, frame_paths))

    total_frames = sum(len(fps) for _, fps in clips)

    from PIL import Image

    with Image.open(clips[0][1][0]) as img:
        width, height = img.size

    dataset_name = Path(args.dataset).name
    test_name = args.split
    intra_period = -1 if args.force_intra else args.intra_period
    mode = 'intra' if args.force_intra else f'inter-ip{args.intra_period}'
    method_name = 'dcvc_fm_intra' if args.force_intra else f'dcvc_fm_ip{args.intra_period}'

    print(f'DCVC-FM: {dcvc_dir}')
    print(f'Dataset: {dataset_name} / {test_name}')
    print(f'Clips: {len(clips)}, Total frames: {total_frames} ({width}x{height})')
    print(f'Mode: {mode}, Rate points: {args.rate_num}\n')

    with tempfile.TemporaryDirectory(prefix='dcvc_') as tmpdir:
        work_dir = Path(tmpdir)
        config_path = prepare_workspace(clips, work_dir, dataset_name, width, height, intra_period)
        output_json = work_dir / 'dcvc_output.json'

        cmd = [
            str(dcvc_python),
            'test_video.py',
            '--model_path_i',
            model_i,
            '--model_path_p',
            model_p,
            '--rate_num',
            str(len(args.q_indexes) if args.q_indexes else args.rate_num),
            '--test_config',
            str(config_path),
            '--cuda',
            '1',
            '--worker',
            str(args.workers),
            '--write_stream',
            '1',
            '--calc_ssim',
            '1',
            '--stream_path',
            str(work_dir / 'bitstreams'),
            '--output_path',
            str(output_json),
        ]

        if args.float16:
            cmd += ['--float16', '1']
        cmd += ['--vmaf_ffmpeg', args.ffmpeg]
        if args.force_intra:
            cmd += ['--force_intra', '1']
        if args.intra_period > 0:
            cmd += ['--force_intra_period', str(args.intra_period)]
        if args.q_indexes:
            cmd += ['--q_indexes_i'] + [str(q) for q in args.q_indexes]
            cmd += ['--q_indexes_p'] + [str(q) for q in args.q_indexes]

        print(f'Running: {" ".join(cmd)}\n')
        subprocess.run(cmd, cwd=str(dcvc_dir), check=True)

        if args.q_indexes:
            resolved_q_indexes = args.q_indexes
        else:
            step = 63 / max(args.rate_num - 1, 1)
            resolved_q_indexes = [round(i * step) for i in range(args.rate_num)]

        clip_names = [name for name, _ in clips]
        points = compute_results(output_json, dataset_name, clip_names, resolved_q_indexes, width, height)

    for point in points:
        avg_bpp = np.mean([c['bpp'] for c in point['clips'].values()])
        avg_psnr = np.mean([c['psnr'] for c in point['clips'].values()])
        avg_msssim = np.mean([c['msssim'] for c in point['clips'].values()])
        print(f'  q={point["config"]["qp"]}: bpp={avg_bpp:.4f}  PSNR-YUV={avg_psnr:.2f}  MS-SSIM={avg_msssim:.4f}')

    model_bytes = _ckpt_param_bytes(model_i) + _ckpt_param_bytes(model_p)
    print(f'Model bytes (fp16 deployment cost, I+P nets): {model_bytes / 1e6:.1f} MB')

    output = resolve_output(args, method_name)
    write_results(output, method_name, dataset_name, test_name, points, model_bytes=model_bytes)


if __name__ == '__main__':
    main()

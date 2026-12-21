#!/usr/bin/env python3
"""Genframe H.266 evaluation — generated I-frames replace real ones (free at decoder)."""

import shutil
from pathlib import Path
import argparse
import tempfile

import cv2
import torch

from common import (
    MetricAccumulator,
    clip_metrics,
    common_args,
    compute_vmaf,
    h266_args,
    discover_clips,
    load_clip,
    make_config,
    resolve_output,
    sweep_grid,
    write_results,
    build_iframe_yuv,
    load_model,
    model_args,
    prepare_prior,
)
from genframe_codec import (
    OpenH266Decoder,
    OpenH266Encoder,
    load_vvenc,
    load_vvdec,
    rgb_to_i420,
)


def run(lib_vvenc, lib_vvdec, orig_frames, lookup_fn, fps, intra_period, mbs=128, qp=None, preset=0, ffmpeg=None):
    W, H = orig_frames.shape[2], orig_frames.shape[1]
    n = len(orig_frames)
    iframe_yuv = build_iframe_yuv(lookup_fn, n, intra_period)
    encoder = OpenH266Encoder(lib_vvenc, W, H, fps=fps, intra_period=intra_period, qp=qp, preset=preset)
    max_nal_size = encoder.max_nal_size

    bs_list = []
    total_bs = 0
    for idx in range(n):
        gop_idx = idx // intra_period
        is_generated = idx % intra_period == 0 and gop_idx > 0
        if is_generated:
            encoder.set_external_iframe()
            yuv = iframe_yuv[gop_idx]
        else:
            yuv = rgb_to_i420(orig_frames[idx])
        bs, ftype, size = encoder.encode_frame(yuv, timestamp=int(idx * 1000 / fps), frame=idx)
        if size > 0:
            bs_list.append(bs)
            total_bs += size
    finished = False
    while not finished:
        bs, ftype, size, finished = encoder.finalize()
        if size > 0:
            bs_list.append(bs)
            total_bs += size
    encoder.destroy()

    decoder = OpenH266Decoder(lib_vvdec, max_nal_size)
    acc = MetricAccumulator(mbs)
    recon_list, orig_list = [], []
    chunk_idx = 0
    dec_idx = 0

    for idx in range(n):
        gop_idx = idx // intra_period
        is_generated = idx % intra_period == 0 and gop_idx > 0
        if is_generated:
            decoder.inject_iframe(iframe_yuv[gop_idx], W, H)
            yuv_2d = iframe_yuv[gop_idx].reshape(H * 3 // 2, W)
            recon = cv2.cvtColor(yuv_2d, cv2.COLOR_YUV2RGB_I420)
        else:
            recon, ok = decoder.decode_frame(bs_list[chunk_idx])
            chunk_idx += 1
            if not ok:
                continue
        acc.add(recon, orig_frames[dec_idx])
        recon_list.append(recon)
        orig_list.append(orig_frames[dec_idx])
        dec_idx += 1

    while True:
        recon, ok = decoder.flush()
        if not ok:
            break

        acc.add(recon, orig_frames[dec_idx])
        recon_list.append(recon)
        orig_list.append(orig_frames[dec_idx])
        dec_idx += 1

    decoder.destroy()
    bpp = (total_bs * 8) / (n * W * H)
    result = clip_metrics(bpp, acc.compute(), n, total_bytes=total_bs)
    if ffmpeg and recon_list:
        with tempfile.TemporaryDirectory(prefix='vmaf_') as tmpdir:
            result['vmaf'] = round(compute_vmaf(ffmpeg, orig_list, recon_list, Path(tmpdir)), 4)
    return result


def main():
    parser = argparse.ArgumentParser(description='Genframe H.266 evaluation')
    common_args(parser)
    model_args(parser)
    h266_args(parser)
    args = parser.parse_args()

    torch.manual_seed(42)
    videos = discover_clips(args)
    lib_vvenc = load_vvenc()
    lib_vvdec = load_vvdec()
    ffmpeg = shutil.which(args.ffmpeg)
    model = None if getattr(args, 'genframes', None) else load_model(args)
    op_points = sweep_grid(args)
    points = {op: {} for op in op_points}

    for vid_idx, (name, path) in enumerate(videos):
        orig, fps = load_clip(args, path)
        total = len(orig)
        print(f'\n# Clip {vid_idx + 1}/{len(videos)}: {name}')

        lookup_fn = prepare_prior(model, args, name, fps, total, vid_idx)

        for ip, qp in op_points:
            result = run(
                lib_vvenc, lib_vvdec, orig, lookup_fn, fps, ip, args.metric_batch_size, qp, args.preset, ffmpeg=ffmpeg
            )
            points[(ip, qp)][name] = result
            qs = f' QP={qp}' if qp is not None else ''
            vmaf_str = f'  VMAF={result["vmaf"]:.2f}' if 'vmaf' in result else ''
            print(
                f'  GOP={ip}{qs}: BPP={result["bpp"]:.4f}  PSNR={result["psnr"]:.2f}  SSIM={result["ssim"]:.4f}{vmaf_str}'
            )

    json_points = [{'config': make_config(ip, qp), 'clips': clips} for (ip, qp), clips in points.items()]
    output = resolve_output(args, 'genframe_h266')
    write_results(output, 'genframe_h266', Path(args.dataset).name, args.split, json_points)


if __name__ == '__main__':
    main()

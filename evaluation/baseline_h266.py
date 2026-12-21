#!/usr/bin/env python3
"""Baseline H.266 evaluation — standard encode/decode, no generative model."""

import shutil
import argparse
import tempfile
from pathlib import Path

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
)
from genframe_codec import (
    OpenH266Decoder,
    OpenH266Encoder,
    load_vvenc,
    load_vvdec,
    rgb_to_i420,
)


def run(vvenc_lib, vvdec_lib, orig_frames, fps, intra_period, mbs=128, qp=None, preset=0, ffmpeg=None):
    W, H = orig_frames.shape[2], orig_frames.shape[1]
    n = len(orig_frames)
    encoder = OpenH266Encoder(vvenc_lib, W, H, fps=fps, intra_period=intra_period, qp=qp, preset=preset)
    max_nal_size = encoder.max_nal_size

    bs_chunks, total_bs = {}, 0
    cur_idx = 0
    for idx in range(n):
        bs, ftype, payload_size = encoder.encode_frame(
            rgb_to_i420(orig_frames[idx]), timestamp=int(idx * 1000 / fps), frame=idx
        )
        if payload_size > 0:
            bs_chunks[cur_idx] = bs
            total_bs += payload_size
            cur_idx += 1
    finished = False
    while not finished:
        bs, ftype, payload_size, finished = encoder.finalize()
        if payload_size > 0:
            bs_chunks[cur_idx] = bs
            total_bs += payload_size
            cur_idx += 1
    encoder.destroy()
    del encoder

    decoder = OpenH266Decoder(vvdec_lib, max_nal_size)
    acc = MetricAccumulator(mbs)
    recon_list, orig_list = [], []
    dec_idx = 0
    for idx in range(n):
        recon, ok = decoder.decode_frame(bs_chunks[idx])

        if ok:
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

    # decoder.destroy()
    del decoder

    bpp = (total_bs * 8) / (n * W * H)
    result = clip_metrics(bpp, acc.compute(), n, total_bytes=total_bs)
    if ffmpeg and recon_list:
        with tempfile.TemporaryDirectory(prefix='vmaf_') as tmpdir:
            result['vmaf'] = round(compute_vmaf(ffmpeg, orig_list, recon_list, Path(tmpdir)), 4)
    return result


def main():
    parser = argparse.ArgumentParser(description='Baseline H.266 evaluation')
    common_args(parser)
    h266_args(parser)
    args = parser.parse_args()

    torch.manual_seed(42)
    clips = discover_clips(args)
    ffmpeg = shutil.which(args.ffmpeg)
    op_points = sweep_grid(args)
    points = {op: {} for op in op_points}

    for vid_idx, (name, path) in enumerate(clips):
        orig, fps = load_clip(args, path)
        print(f'\n# Video {vid_idx + 1}/{len(clips)}: {name}')

        for ip, qp in op_points:
            vvenc_lib = load_vvenc()
            vvdec_lib = load_vvdec()
            result = run(vvenc_lib, vvdec_lib, orig, fps, ip, args.metric_batch_size, qp, args.preset, ffmpeg=ffmpeg)
            points[(ip, qp)][name] = result
            qs = f' QP={qp}' if qp is not None else ''
            vmaf_str = f'  VMAF={result["vmaf"]:.2f}' if 'vmaf' in result else ''
            print(
                f'  GOP={ip}{qs}: BPP={result["bpp"]:.4f}  PSNR={result["psnr"]:.2f}  SSIM={result["ssim"]:.4f}{vmaf_str}'
            )

    json_points = [{'config': make_config(ip, qp), 'clips': clips} for (ip, qp), clips in points.items()]
    output = resolve_output(args, 'baseline_h266')
    write_results(output, 'baseline_h266', Path(args.dataset).name, args.split, json_points)


if __name__ == '__main__':
    main()

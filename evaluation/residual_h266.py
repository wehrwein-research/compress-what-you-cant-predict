#!/usr/bin/env python3
"""Residual H.266 evaluation — encode (original - prior) via H.266."""

import shutil
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from common import (
    MetricAccumulator,
    clip_metrics,
    common_args,
    compute_vmaf,
    h266_args,
    discover_clips,
    load_clip,
    load_model,
    make_config,
    model_args,
    pack_args,
    pack_residual,
    prepare_prior,
    resolve_output,
    sweep_grid,
    unpack_residual,
    write_results,
)
from genframe_codec import (
    OpenH266Decoder,
    OpenH266Encoder,
    load_vvenc,
    load_vvdec,
    rgb_to_i420,
)


def run(
    lib_vvenc,
    lib_vvdec,
    orig_frames,
    lookup_fn,
    fps,
    intra_period,
    mbs=128,
    qp=None,
    preset=0,
    ffmpeg=None,
    pack='trunc',
):
    W, H = orig_frames.shape[2], orig_frames.shape[1]
    n = len(orig_frames)
    encoder = OpenH266Encoder(lib_vvenc, W, H, fps=fps, intra_period=intra_period, qp=qp, preset=preset)
    max_nal_size = encoder.max_nal_size

    bs_chunks, total_bs = {}, 0
    cur_idx = 0
    for idx in range(n):
        Y = lookup_fn(idx)
        X_f32 = torch.from_numpy(orig_frames[idx]).permute(2, 0, 1).float() / 127.5 - 1.0
        R = X_f32 - Y
        r_uint8 = pack_residual(R.numpy(), pack)
        bs, _, payload_size = encoder.encode_frame(rgb_to_i420(r_uint8), timestamp=int(idx * 1000 / fps))
        if payload_size > 0:
            bs_chunks[cur_idx] = bs
            total_bs += payload_size
            cur_idx += 1
    finished = False
    while not finished:
        bs, _, payload_size, finished = encoder.finalize()
        if payload_size > 0:
            bs_chunks[cur_idx] = bs
            total_bs += payload_size
            cur_idx += 1

    encoder.destroy()

    decoder = OpenH266Decoder(lib_vvdec, max_nal_size)
    acc = MetricAccumulator(mbs)
    recon_list, orig_list = [], []
    dec_idx = 0
    for idx in range(n):
        recon_resid, ok = decoder.decode_frame(bs_chunks[idx])
        if not ok:
            continue
        Y = lookup_fn(dec_idx)
        R_hat = unpack_residual(recon_resid, pack)
        X_recon = ((Y + R_hat).clamp(-1, 1) + 1) * 127.5
        recon = X_recon.numpy().clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
        acc.add(recon, orig_frames[dec_idx])
        recon_list.append(recon)
        orig_list.append(orig_frames[dec_idx])
        dec_idx += 1
    while True:
        recon, ok = decoder.flush()
        if not ok:
            break
        Y = lookup_fn(dec_idx)
        R_hat = unpack_residual(recon, pack)
        X_recon = ((Y + R_hat).clamp(-1, 1) + 1) * 127.5
        recon = X_recon.numpy().clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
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
    parser = argparse.ArgumentParser(description='Residual H.266 evaluation')
    common_args(parser)
    model_args(parser)
    h266_args(parser)
    pack_args(parser)
    args = parser.parse_args()

    torch.manual_seed(42)
    clips = discover_clips(args)
    lib_vvenc = load_vvenc()
    lib_vvdec = load_vvdec()
    ffmpeg = shutil.which(args.ffmpeg)
    model = None if getattr(args, 'genframes', None) else load_model(args)
    op_points = sweep_grid(args)
    points = {op: {} for op in op_points}

    for vid_idx, (name, path) in enumerate(clips):
        orig, fps = load_clip(args, path)
        total = len(orig)
        print(f'\n# Clip {vid_idx + 1}/{len(clips)}: {name}')

        lookup_fn = prepare_prior(model, args, name, fps, total, vid_idx)

        for ip, qp in op_points:
            result = run(
                lib_vvenc,
                lib_vvdec,
                orig,
                lookup_fn,
                fps,
                ip,
                args.metric_batch_size,
                qp,
                args.preset,
                ffmpeg=ffmpeg,
                pack=args.pack,
            )
            points[(ip, qp)][name] = result
            qs = f' QP={qp}' if qp is not None else ''
            vmaf_str = f'  VMAF={result["vmaf"]:.2f}' if 'vmaf' in result else ''
            print(
                f'  GOP={ip}{qs}: BPP={result["bpp"]:.4f}  PSNR={result["psnr"]:.2f}  SSIM={result["ssim"]:.4f}{vmaf_str}'
            )

    json_points = [{'config': make_config(ip, qp, pack=args.pack), 'clips': c} for (ip, qp), c in points.items()]
    output = resolve_output(args, 'residual_h266')
    write_results(output, 'residual_h266', Path(args.dataset).name, args.split, json_points)


if __name__ == '__main__':
    main()

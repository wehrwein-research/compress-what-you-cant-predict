#!/usr/bin/env python3
"""GenResid H.264 evaluation — generated I-frames + compressed residual correction."""

import shutil
import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from common import (
    CLUSTER_FFMPEG,
    MetricAccumulator,
    clip_metrics,
    common_args,
    compute_vmaf,
    discover_clips,
    load_clip,
    load_model,
    make_config,
    model_args,
    model_param_bytes,
    prepare_prior,
    resolve_output,
    sweep_grid,
    write_results,
)
from genframe_codec import (
    OpenH264Decoder,
    OpenH264Encoder,
    load_openh264,
    rgb_to_i420,
    tensor_to_i420,
)


def run(lib, orig_frames, lookup_fn, fps, intra_period, mbs=128, qp=None, ffmpeg=None):
    W, H = orig_frames.shape[2], orig_frames.shape[1]
    n = len(orig_frames)
    n_iframes = (n + intra_period - 1) // intra_period

    # Compress/decompress residuals at GOP boundaries to build corrected I-frames
    res_enc = OpenH264Encoder(lib, W, H, fps=1.0, intra_period=1, qp=qp)
    res_dec = OpenH264Decoder(lib)
    iframe_yuv = {}
    residual_bs = 0

    for i in range(1, n_iframes):
        frame_idx = i * intra_period
        if frame_idx >= n:
            break
        Y_gen = lookup_fn(frame_idx)
        X_f32 = torch.from_numpy(orig_frames[frame_idx]).permute(2, 0, 1).float() / 127.5 - 1.0
        R = X_f32 - Y_gen
        r_uint8 = ((R.numpy() + 2) * 63.75).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)

        bs, _, _ = res_enc.encode_frame(rgb_to_i420(r_uint8), timestamp=i)
        residual_bs += len(bs)

        r_hat_rgb, ok = res_dec.decode_frame(bs)
        assert ok, f'Failed to decode residual {i}'
        R_hat = torch.from_numpy(r_hat_rgb).permute(2, 0, 1).float() / 63.75 - 2.0
        iframe_yuv[i] = tensor_to_i420((Y_gen + R_hat).clamp(-1, 1))

    res_enc.destroy()
    res_dec.destroy()

    # Main H.264 encode with corrected I-frames as reference
    encoder = OpenH264Encoder(lib, W, H, fps=fps, intra_period=intra_period, qp=qp)
    bs_chunks, total_bs = {}, 0

    for idx in range(n):
        iframe_idx = idx // intra_period
        if idx % intra_period == 0 and iframe_idx in iframe_yuv:
            encoder.set_external_iframe()
            encoder.force_idr()
            yuv = iframe_yuv[iframe_idx]
        else:
            yuv = rgb_to_i420(orig_frames[idx])
        bs, ftype, _ = encoder.encode_frame(yuv, timestamp=int(idx * 1000 / fps))
        bs_chunks[idx] = bs
        total_bs += len(bs)
    encoder.destroy()
    total_bs += residual_bs

    # Decode + quality
    decoder = OpenH264Decoder(lib)
    acc = MetricAccumulator(mbs)
    recon_list, orig_list = [], []
    for idx in range(n):
        iframe_idx = idx // intra_period
        if idx % intra_period == 0 and iframe_idx in iframe_yuv:
            decoder.inject_iframe(iframe_yuv[iframe_idx], W, H)
            yuv_2d = iframe_yuv[iframe_idx].reshape(H * 3 // 2, W)
            recon = cv2.cvtColor(yuv_2d, cv2.COLOR_YUV2RGB_I420)
        else:
            recon, ok = decoder.decode_frame(bs_chunks[idx])
            if not ok:
                continue
        acc.add(recon, orig_frames[idx])
        recon_list.append(recon)
        orig_list.append(orig_frames[idx])
    decoder.destroy()

    bpp = (total_bs * 8) / (n * W * H)
    result = clip_metrics(bpp, acc.compute(), n, total_bytes=total_bs)
    if ffmpeg and recon_list:
        with tempfile.TemporaryDirectory(prefix='vmaf_') as tmpdir:
            result['vmaf'] = round(compute_vmaf(ffmpeg, orig_list, recon_list, Path(tmpdir)), 4)
    return result


def main():
    parser = argparse.ArgumentParser(description='GenResid H.264 evaluation')
    common_args(parser)
    model_args(parser)
    parser.add_argument('--ffmpeg', default=CLUSTER_FFMPEG, help='Path to FFmpeg for VMAF scoring')
    args = parser.parse_args()

    torch.manual_seed(42)
    clips = discover_clips(args)
    lib = load_openh264()
    ffmpeg = shutil.which(args.ffmpeg)
    model = None if getattr(args, 'genframes', None) else load_model(args)
    model_bytes = model_param_bytes(model) if model is not None else 0
    if model is not None:
        print(f'Model bytes (fp16 deployment cost): {model_bytes / 1e6:.1f} MB')
    op_points = sweep_grid(args)
    points = {op: {} for op in op_points}

    for vid_idx, (name, path) in enumerate(clips):
        orig, fps = load_clip(args, path)
        total = len(orig)
        print(f'\n# Clip {vid_idx + 1}/{len(clips)}: {name}')

        lookup_fn = prepare_prior(model, args, name, fps, total, vid_idx)

        for ip, qp in op_points:
            result = run(lib, orig, lookup_fn, fps, ip, args.metric_batch_size, qp, ffmpeg=ffmpeg)
            points[(ip, qp)][name] = result
            qs = f' QP={qp}' if qp is not None else ''
            vmaf_str = f'  VMAF={result["vmaf"]:.2f}' if 'vmaf' in result else ''
            print(
                f'  GOP={ip}{qs}: BPP={result["bpp"]:.4f}  PSNR={result["psnr"]:.2f}  SSIM={result["ssim"]:.4f}{vmaf_str}'
            )

    json_points = [{'config': make_config(ip, qp), 'clips': c} for (ip, qp), c in points.items()]
    output = resolve_output(args, 'genresid_h264')
    write_results(output, 'genresid_h264', Path(args.dataset).name, args.split, json_points, model_bytes=model_bytes)


if __name__ == '__main__':
    main()

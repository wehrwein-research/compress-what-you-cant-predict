#!/usr/bin/env python3
"""GenResid H.266 evaluation — generated I-frames + compressed residual correction."""

import shutil
import argparse
import tempfile
from pathlib import Path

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
    tensor_to_i420,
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
    iframe_qp_offset=0,
    poc0idr=True,
):
    W, H = orig_frames.shape[2], orig_frames.shape[1]
    n = len(orig_frames)
    n_iframes = (n + intra_period - 1) // intra_period

    # Compress/decompress residuals at GOP boundaries to build corrected I-frames.
    # The correction residual is packed into a 2x-attenuated uint8 range, so at the same QP
    # the injected I-frame lands coarser than the P-frames that reference it; a negative
    # iframe_qp_offset buys that back.
    res_qp = qp if qp is None else min(max(qp + iframe_qp_offset, 0), 63)
    res_enc = OpenH266Encoder(lib_vvenc, W, H, fps=1.0, intra_period=1, qp=res_qp, preset=preset)
    res_dec = OpenH266Decoder(lib_vvdec, res_enc.max_nal_size)
    iframe_yuv = {}
    residual_bs = 0

    bs_chunks = []
    # GOP index of each residual in submit order. The residual encoder is all-intra
    # (intra_period=1), so the decoder emits in the same order and this maps each
    # decoded residual back to the GOP it corrects.
    submitted_gops = []

    # poc0idr replaces frame 0 too: the stream then starts from injected frames.
    for i in range(0 if poc0idr else 1, n_iframes):
        frame_idx = i * intra_period
        if frame_idx >= n:
            break
        Y_gen = lookup_fn(frame_idx)
        X_f32 = torch.from_numpy(orig_frames[frame_idx]).permute(2, 0, 1).float() / 127.5 - 1.0
        R = X_f32 - Y_gen
        r_uint8 = pack_residual(R.numpy(), pack)

        bs, _, size = res_enc.encode_frame(rgb_to_i420(r_uint8), timestamp=i)
        submitted_gops.append(i)

        if size > 0:
            bs_chunks.append(bs)
            residual_bs += len(bs)

    finished = False
    while not finished:
        bs, _, size, finished = res_enc.finalize()

        if size > 0:
            bs_chunks.append(bs)
            residual_bs += len(bs)

    res_enc.destroy()

    def store_corrected_iframe(r_hat_rgb, dec_idx):
        """Rebuild GOP dec_idx's I-frame from its own prior plus the decoded residual."""
        assert dec_idx < len(submitted_gops), 'decoder emitted more residuals than were sent'
        gop_idx = submitted_gops[dec_idx]
        R_hat = unpack_residual(r_hat_rgb, pack)
        Y_gen = lookup_fn(gop_idx * intra_period)
        iframe_yuv[gop_idx] = tensor_to_i420((Y_gen + R_hat).clamp(-1, 1))

    dec_idx = 0
    for bs in bs_chunks:
        r_hat_rgb, ok = res_dec.decode_frame(bs)
        if not ok:
            continue
        store_corrected_iframe(r_hat_rgb, dec_idx)
        dec_idx += 1
    while True:
        r_hat_rgb, ok = res_dec.flush()
        if not ok:
            break
        store_corrected_iframe(r_hat_rgb, dec_idx)
        dec_idx += 1

    res_dec.destroy()

    # Main H.266 encode with corrected I-frames as reference. vvenc's default GOP puts
    # its I-frames at intra_period - 1, 2 * intra_period - 1, ..., so the frames
    # injected below land on B-frames and every I-frame is still coded; poc0idr moves
    # the I-frames onto the injection points (needs the external-I-frame vvenc/vvdec fixes).
    encoder = OpenH266Encoder(
        lib_vvenc, W, H, fps=fps, intra_period=intra_period, qp=qp, preset=preset, poc0idr=poc0idr
    )
    max_nal_size = encoder.max_nal_size
    bs_chunks, chunk_pocs, total_bs = [], [], 0

    for idx in range(n):
        iframe_idx = idx // intra_period
        if idx % intra_period == 0 and iframe_idx in iframe_yuv:
            encoder.set_external_iframe()
            yuv = iframe_yuv[iframe_idx]
        else:
            yuv = rgb_to_i420(orig_frames[idx])
        bs, _, size = encoder.encode_frame(yuv, timestamp=int(idx * 1000 / fps))
        if size > 0:
            bs_chunks.append(bs)
            chunk_pocs.append(encoder.access_unit_ptr.contents.poc)
            total_bs += len(bs)
    finished = False
    while not finished:
        bs, _, size, finished = encoder.finalize()
        if size > 0:
            bs_chunks.append(bs)
            chunk_pocs.append(encoder.access_unit_ptr.contents.poc)
            total_bs += len(bs)
    encoder.destroy()
    total_bs += residual_bs

    # Decode + quality
    decoder = OpenH266Decoder(lib_vvdec, max_nal_size)
    acc = MetricAccumulator(mbs)
    recon_list, orig_list = [], []
    dec_idx = 0
    chunk_idx = 0
    pending = sorted(iframe_yuv)
    for bs, poc in zip(bs_chunks, chunk_pocs) if poc0idr else ():
        # Coding order is 0, [32], 16, 8, ..., 31, [64], 48, ...: inject each I-frame
        # before the first chunk of the GOP that references it. vvdec fills the
        # missing reference from it and outputs it in display order with the rest.
        while pending and poc > (pending[0] - 1) * intra_period:
            gop = pending.pop(0)
            decoder.inject_iframe(iframe_yuv[gop], W, H, poc=gop * intra_period)
        recon, ok = decoder.decode_frame(bs)
        if ok:
            acc.add(recon, orig_frames[dec_idx])
            recon_list.append(recon)
            orig_list.append(orig_frames[dec_idx])
            dec_idx += 1
    for idx in range(n) if not poc0idr else ():
        iframe_idx = idx // intra_period
        if idx % intra_period == 0 and iframe_idx in iframe_yuv:
            decoder.inject_iframe(iframe_yuv[iframe_idx], W, H)
            yuv_2d = iframe_yuv[iframe_idx].reshape(H * 3 // 2, W)
            recon = cv2.cvtColor(yuv_2d, cv2.COLOR_YUV2RGB_I420)
        else:
            recon, ok = decoder.decode_frame(bs_chunks[chunk_idx])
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
    assert not pending or not poc0idr, f'I-frames {pending} never injected'
    assert dec_idx == n or not poc0idr, f'decoded {dec_idx} of {n} frames'

    bpp = (total_bs * 8) / (n * W * H)
    result = clip_metrics(bpp, acc.compute(), n, total_bytes=total_bs)
    if ffmpeg and recon_list:
        with tempfile.TemporaryDirectory(prefix='vmaf_') as tmpdir:
            result['vmaf'] = round(compute_vmaf(ffmpeg, orig_list, recon_list, Path(tmpdir)), 4)
    return result


def main():
    parser = argparse.ArgumentParser(description='GenResid H.266 evaluation')
    common_args(parser)
    model_args(parser)
    h266_args(parser)
    pack_args(parser)
    parser.add_argument(
        '--iframe_qp_offset',
        type=int,
        default=0,
        help='QP offset for the correction residual (negative = finer injected I-frames)',
    )
    # On by default: without it vvenc still codes its own I-frames and the injected
    # corrected frames replace nothing, so genresid costs about the same as plain H.266.
    # The paper's genresid results all use it. --no-poc0idr only for ablations.
    parser.add_argument(
        '--poc0idr',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='I-frames at 0, ip, 2ip, ... so the injected frames replace them',
    )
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
                iframe_qp_offset=args.iframe_qp_offset,
                poc0idr=args.poc0idr,
            )
            points[(ip, qp)][name] = result
            qs = f' QP={qp}' if qp is not None else ''
            vmaf_str = f'  VMAF={result["vmaf"]:.2f}' if 'vmaf' in result else ''
            print(
                f'  GOP={ip}{qs}: BPP={result["bpp"]:.4f}  PSNR={result["psnr"]:.2f}  SSIM={result["ssim"]:.4f}{vmaf_str}'
            )

    json_points = [
        {
            'config': make_config(
                ip,
                qp,
                pack=args.pack,
                iframe_qp_offset=args.iframe_qp_offset,
                **({'poc0idr': True} if args.poc0idr else {}),
            ),
            'clips': c,
        }
        for (ip, qp), c in points.items()
    ]
    output = resolve_output(args, 'genresid_h266')
    write_results(output, 'genresid_h266', Path(args.dataset).name, args.split, json_points)


if __name__ == '__main__':
    main()

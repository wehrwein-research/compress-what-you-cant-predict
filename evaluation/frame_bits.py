#!/usr/bin/env python3
"""Per-frame bit breakdown for H.266, Residual Frames (RF) and Residual I-frames (RIF).

Mirrors baseline_h266 / residual_h266 / genresid_h266, but attributes every access
unit to its display frame via the encoder's POC, and matches every decoded picture
back to its original via the decoder's POC, so each frame gets its own bits, slice
type, temporal layer and PSNR. RIF's correction residual (its own all-intra stream)
is attributed to the frame it is injected at.

vvenc's default random-access GOP puts the first IDR at POC 31 (frames 0-30 are its
leading RADL pictures) and CRAs at 63, 95, ...; POC equals the display index. RIF as
in genresid_h266 injects at idx % intra_period == 0, i.e. on the layer-5 B-frames
right after each I-frame, so the I-frames themselves are still coded. --poc0idr moves
every method's I-frames to 0, 32, 64, ... so RIF's injections replace them. Each frame
also carries vvenc's own luma PSNR (enc_psnr_y).

  uv run python evaluation/frame_bits.py --dataset madriver_52wks --split test_within \\
      -a madriver_sphere_prior:latest --limit_frames 97 --sweep_qp 32 42 47 -p 4 \\
      -o results/frame_bits/madriver_test_within.json
"""

import argparse
import ctypes
import faulthandler
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from common import (
    _rgb_to_ycbcr,
    common_args,
    discover_clips,
    h266_args,
    load_clip,
    load_model,
    model_args,
    pack_args,
    pack_residual,
    prepare_prior,
    unpack_residual,
)
from genframe_codec import (
    OpenH266Decoder,
    OpenH266Encoder,
    load_vvdec,
    load_vvenc,
    rgb_to_i420,
    tensor_to_i420,
)

SLICE = {0: 'B', 1: 'P', 2: 'I'}


class PocDecoder(OpenH266Decoder):
    """OpenH266Decoder that also reports the POC of each picture it outputs."""

    def process_frame(self, frame):
        attrs = frame.contents.picAttributes
        self.last_poc = attrs.contents.poc if attrs else None
        return super().process_frame(frame)


def frame_psnr(recon, orig):
    """(YUV-weighted (6Y + U + V) / 8 PSNR, luma PSNR) of one frame, as in MetricAccumulator."""
    x = torch.from_numpy(np.stack([recon, orig])).permute(0, 3, 1, 2).float() / 255.0
    yuv = _rgb_to_ycbcr(x)
    mse = ((yuv[0] - yuv[1]) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    p = (-10 * torch.log10(mse)).tolist()
    return (6 * p[0] + p[1] + p[2]) / 8, p[0]


def encode(lib, W, H, fps, intra_period, qp, preset, yuvs, external=(), poc0idr=False):
    """Encode yuvs; returns (chunks in coding order, {poc: au info})."""
    enc = OpenH266Encoder(lib, W, H, fps=fps, intra_period=intra_period, qp=qp, preset=preset, poc0idr=poc0idr)
    au = enc.access_unit_ptr.contents
    # infoString is an inline char array in vvenc.h (the ctypes struct has it as a
    # pointer), so read it straight from the struct's memory.
    info_addr = ctypes.addressof(au) + type(au).infoString.offset
    chunks, info = [], {}

    def take(bs, size):
        if size == 0:
            return
        assert au.poc not in info, f'two access units for POC {au.poc}'
        s = ctypes.string_at(info_addr, 256).split(b'\0')[0].decode()
        nal, y = re.search(r'\(\s*(\w+),', s), re.search(r'\[Y\s+([\d.]+) dB', s)
        info[au.poc] = {
            'bytes': size,
            'slice': SLICE.get(au.sliceType, str(au.sliceType)),
            'layer': au.temporalLayer,
            'nal': nal and nal.group(1),
            'enc_psnr_y': y and float(y.group(1)),
        }
        chunks.append(bs)

    for idx, yuv in enumerate(yuvs):
        if idx in external:
            enc.set_external_iframe()
        bs, _, size = enc.encode_frame(yuv, timestamp=int(idx * 1000 / fps))
        take(bs, size)
    finished = False
    while not finished:
        bs, _, size, finished = enc.finalize()
        take(bs, size)
    max_nal = enc.max_nal_size
    enc.destroy()
    return chunks, info, max_nal


def decode(lib, max_nal, chunks, inject=None):
    """Decode chunks; returns ({poc: rgb}, [rgb in output order]). inject maps a
    chunk index to an I420 frame injected before that chunk is decoded, the same
    interleaving genresid_h266 uses."""
    dec = PocDecoder(lib, max_nal)
    by_poc, seq = {}, []

    def take(rgb, ok):
        if ok:
            assert dec.last_poc not in by_poc, f'decoder emitted POC {dec.last_poc} twice'
            by_poc[dec.last_poc] = rgb
            seq.append(rgb)
        return ok

    inject = inject or {}
    assert all(i <= len(chunks) for i in inject), 'inject past the end of the stream'
    for i in range(len(chunks) + 1):
        for yuv, poc in inject.get(i, []):
            dec.inject_iframe(yuv, yuv.shape[1], yuv.shape[0] * 2 // 3, poc=poc)
            seq.append(i420_to_rgb(yuv))
        if i < len(chunks):
            take(*dec.decode_frame(chunks[i]))
    while take(*dec.flush()):
        pass
    dec.destroy()
    return by_poc, seq


def i420_to_rgb(yuv):
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)


def run_h266(libs, orig, fps, ip, qp, preset, poc0idr):
    H, W = orig.shape[1:3]
    yuvs = [rgb_to_i420(f) for f in orig]
    chunks, info, max_nal = encode(libs[0], W, H, fps, ip, qp, preset, yuvs, poc0idr=poc0idr)
    by_poc, _ = decode(libs[1], max_nal, chunks)
    return frames_out(orig, info, by_poc)


def run_rf(libs, orig, lookup_fn, fps, ip, qp, preset, pack, poc0idr):
    H, W = orig.shape[1:3]
    Ys = [lookup_fn(i) for i in range(len(orig))]
    res = []
    for i, f in enumerate(orig):
        X = torch.from_numpy(f).permute(2, 0, 1).float() / 127.5 - 1.0
        res.append(rgb_to_i420(pack_residual((X - Ys[i]).numpy(), pack)))
    chunks, info, max_nal = encode(libs[0], W, H, fps, ip, qp, preset, res, poc0idr=poc0idr)
    by_poc, _ = decode(libs[1], max_nal, chunks)
    recon = {}
    for p, r in by_poc.items():
        R_hat = unpack_residual(r, pack)
        recon[p] = (((Ys[p] + R_hat).clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).numpy().astype(np.uint8)
    return frames_out(orig, info, recon)


def run_rif(libs, orig, lookup_fn, fps, ip, qp, preset, pack, poc0idr):
    H, W = orig.shape[1:3]
    n = len(orig)
    # poc0idr replaces frame 0 too, as genresid_h266 --poc0idr does.
    gops = list(range(0 if poc0idr else ip, n, ip))

    # Correction residuals at GOP starts (all-intra, so coding order == submit order).
    res_yuvs = []
    for f in gops:
        X = torch.from_numpy(orig[f]).permute(2, 0, 1).float() / 127.5 - 1.0
        res_yuvs.append(rgb_to_i420(pack_residual((X - lookup_fn(f)).numpy(), pack)))
    r_chunks, r_info, r_nal = encode(libs[0], W, H, 1.0, 1, qp, preset, res_yuvs)
    assert sorted(r_info) == list(range(len(gops))), f'residual POCs {sorted(r_info)}'
    r_by_poc, _ = decode(libs[1], r_nal, r_chunks)
    iframe = {}
    for k, f in enumerate(gops):
        Y = (lookup_fn(f) + unpack_residual(r_by_poc[k], pack)).clamp(-1, 1)
        iframe[f] = tensor_to_i420(Y)

    yuvs = [iframe[i] if i in iframe else rgb_to_i420(f) for i, f in enumerate(orig)]
    chunks, info, max_nal = encode(libs[0], W, H, fps, ip, qp, preset, yuvs, external=set(gops), poc0idr=poc0idr)

    # Inject each frame before the first chunk that can reference it. vvdec fills a
    # missing reference from the injected frame, at whatever POC is missing.
    coded = list(info)
    inject = {}
    for f in gops:
        if poc0idr:
            # Coding order 0, [32], 16, 8, ..., 31, [64], 48, ...: f's GOP is the
            # frames after the previous I-frame.
            at = next((c for c, p in enumerate(coded) if p > f - ip), len(coded))
        else:
            # The default GOP codes f with its I-frame (f - 1); genresid_h266's
            # display-order walk lands on the same chunk, asserted below.
            at = next((c for c, p in enumerate(coded) if p // ip >= f // ip), len(coded))
        # The patched vvdec matches an injected frame to its POC; -1 (stock GOP) fills
        # whatever is missing next, as before.
        inject.setdefault(at, []).append((iframe[f], f if poc0idr else -1))
    if not poc0idr:
        walk, ci = {}, 0
        for i in range(n):
            if i in iframe:
                walk.setdefault(ci, []).append(i)
            else:
                ci += 1
        assert sorted(walk) == sorted(inject), f'injection points {sorted(walk)} vs {sorted(inject)}'
    by_poc, seq = decode(libs[1], max_nal, chunks, inject)

    recon = dict(by_poc)
    injected_out = sorted(set(gops) & set(by_poc))
    for f in gops:
        recon.setdefault(f, i420_to_rgb(iframe[f]))
    out = frames_out(orig, info, recon)
    for k, f in enumerate(gops):
        out[f]['resid_bytes'] = r_info[k]['bytes']
        out[f]['injected'] = True
    # PSNR under genresid_h266's pairing (k-th output vs k-th original), to check it.
    seq_psnr = [frame_psnr(r, orig[k])[0] for k, r in enumerate(seq[:n])]
    diag = {
        'main_chunks': len(chunks),
        'decoder_outputs': len(by_poc),
        'seq_outputs': len(seq),
        'injected_pocs_emitted_by_decoder': injected_out,
        'seq_pair_psnr_mean': float(np.mean(seq_psnr)),
    }
    return out, diag


def frames_out(orig, info, recon):
    """Per-frame records in display order."""
    out = []
    for i in range(len(orig)):
        a = info.get(i, {'bytes': 0, 'slice': '-', 'layer': -1, 'nal': None, 'enc_psnr_y': None})
        psnr, psnr_y = frame_psnr(recon[i], orig[i])
        out.append({**a, 'psnr': psnr, 'psnr_y': psnr_y})
    return out


def main():
    parser = argparse.ArgumentParser(description='Per-frame bit breakdown (H.266 / RF / RIF)')
    common_args(parser)
    model_args(parser)
    h266_args(parser)
    pack_args(parser)
    parser.add_argument('--poc0idr', action='store_true', help='I-frames at 0, 32, 64 so RIF replaces them')
    parser.add_argument('--clips', nargs='+', default=None, help='clip names (seconds offsets); default all')
    args = parser.parse_args()
    assert args.output, '-o required'

    faulthandler.enable()
    faulthandler.dump_traceback_later(300, repeat=True)
    torch.manual_seed(42)
    clips = discover_clips(args)
    if args.clips:
        clips = [c for c in clips if c[0] in set(args.clips)]
        assert len(clips) == len(args.clips), 'unknown clip name'
    model = load_model(args)
    out_path = Path(args.output)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for ci, (name, path) in enumerate(clips):
        orig, fps = load_clip(args, path)
        H, W = orig.shape[1:3]
        print(f'\n# Clip {ci + 1}/{len(clips)}: {name}')
        lookup_fn = prepare_prior(model, args, name, fps, len(orig), ci)
        for qp in args.sweep_qp:
            key = f'{name}/{qp}'
            if key in results:
                continue
            libs = (load_vvenc(), load_vvdec())
            ip, pre = args.intra_period, args.preset
            print('  h266', flush=True)
            h266 = run_h266(libs, orig, fps, ip, qp, pre, args.poc0idr)
            print('  rf', flush=True)
            rf = run_rf(libs, orig, lookup_fn, fps, ip, qp, pre, args.pack, args.poc0idr)
            print('  rif', flush=True)
            rif, diag = run_rif(libs, orig, lookup_fn, fps, ip, qp, pre, args.pack, args.poc0idr)
            results[key] = {
                'clip': name,
                'qp': qp,
                'W': W,
                'H': H,
                'h266': h266,
                'rf': rf,
                'rif': rif,
                'rif_diag': diag,
                'poc0idr': args.poc0idr,
            }
            for m in ('h266', 'rf', 'rif'):
                fr = results[key][m]
                bits = sum(8 * (f['bytes'] + f.get('resid_bytes', 0)) for f in fr)
                print(
                    f'  QP={qp} {m:11s} bpp={bits / (len(fr) * W * H):.4f}  psnr={np.mean([f["psnr"] for f in fr]):.2f}'
                )
            print(f'  rif diag: {diag}', flush=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results))


if __name__ == '__main__':
    main()

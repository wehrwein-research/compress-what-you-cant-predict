#!/usr/bin/env python3
"""List (QP, raw MB, compressed MB, ratio, PSNR) per method from result JSONs.

Just file size before vs after — no model bytes.
At a target PSNR, also reports interpolated compressed MB at matched quality
and prints a boxed summary table.

Usage:
    uv run evaluation/list_qps.py results/rane_52wks_test_dispersed_*.json
    uv run evaluation/list_qps.py results/rane_52wks_test_dispersed_*.json --target-psnr 30
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np


def aggregate(point, width, height):
    """Frame-weighted bpp/PSNR/MS-SSIM and total bytes (raw + compressed)."""
    clips = list(point['clips'].values())
    w_arr = np.array([c.get('frames', 1) for c in clips], dtype=float)
    total_frames = int(w_arr.sum())
    w = w_arr / w_arr.sum()
    bpp = float(sum(wi * c['bpp'] for wi, c in zip(w, clips)))
    psnr = float(sum(wi * c['psnr'] for wi, c in zip(w, clips)))
    ms = float(sum(wi * c.get('msssim', 0) for wi, c in zip(w, clips)))
    compressed_bytes = sum(
        c['bytes'] if 'bytes' in c
        else int(round(c['bpp'] * c.get('frames', 1) * width * height / 8))
        for c in clips
    )
    raw_bytes = total_frames * width * height * 3
    return {
        'bpp': bpp,
        'psnr': psnr,
        'msssim': ms,
        'frames': total_frames,
        'compressed_bytes': int(compressed_bytes),
        'raw_bytes': int(raw_bytes),
    }


def pretty_label(method, filename):
    """Map method+filename to a short human label."""
    aliases = {
        'baseline_h264': 'baseline H.264',
        'vvc_ip32': 'VVC',
        'vvc_ip30': 'VVC',
        'dcvc_fm_ip32': 'DCVC-FM',
        'dcvc_fm_ip30': 'DCVC-FM',
    }
    if method in aliases:
        return aliases[method]
    # genframe/genresid/residual variants — tag the model size
    tag = ''
    if 'sphere_prior' in filename or 'sphere' in filename:
        tag = ' (sphere)'
    elif '_small' in filename:
        tag = ' (small)'
    elif '_med' in filename or '_medium' in filename:
        tag = ' (med)'
    return f'{method}{tag}'


def boxed_table(headers, rows):
    """Render a unicode-boxed table. headers: list[str]. rows: list[list[str]]."""
    cols = len(headers)
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def line(left, mid, right, fill='─'):
        parts = [fill * (w + 2) for w in widths]
        return left + mid.join(parts) + right

    def row(cells, aligns):
        out = []
        for cell, w, a in zip(cells, widths, aligns):
            if a == '<':
                out.append(' ' + cell.ljust(w) + ' ')
            elif a == '>':
                out.append(' ' + cell.rjust(w) + ' ')
            else:
                out.append(' ' + cell.center(w) + ' ')
        return '│' + '│'.join(out) + '│'

    aligns_header = ['^'] * cols
    aligns_body = ['<', '<', '<', '>'][:cols] + ['<'] * max(0, cols - 4)

    lines = [
        line('┌', '┬', '┐'),
        row(headers, aligns_header),
        line('├', '┼', '┤'),
    ]
    for i, r in enumerate(rows):
        lines.append(row(r, aligns_body))
        if i < len(rows) - 1:
            lines.append(line('├', '┼', '┤'))
    lines.append(line('└', '┴', '┘'))
    return '\n'.join(lines)


def fmt_delta(comp_mb, baseline_mb):
    if baseline_mb is None or comp_mb == baseline_mb:
        return '—'
    pct = (comp_mb - baseline_mb) / baseline_mb * 100
    if pct < 0:
        # use real minus sign for nicer typography
        return f'{pct:+.0f}%'.replace('-', '−')
    return f'{pct:+.0f}% (worse)'


def main():
    # CLI: pass any number of result JSON files (one per method/run).
    # --target-psnr enables the matched-quality summary table at the bottom.
    # --width/--height set the resolution used to compute raw bytes; must
    #   match the resolution the eval was run at, or every ratio is wrong.
    # --baseline picks which method's compressed size is the reference for
    #   the "vs baseline" delta column (default: baseline_h264).
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--target-psnr', type=float, default=None)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--height', type=int, default=256)
    p.add_argument('--baseline', default='baseline_h264',
                   help='Method name to use as the "vs baseline" reference.')
    args = p.parse_args()

    # Header for the per-file detail block. One line per (file, QP) below.
    print(f'{"file":60s} {"qp":>5s} {"raw MB":>8s} {"comp MB":>8s} {"ratio":>6s} {"psnr":>6s} {"msssim":>7s}')
    print('-' * 110)

    # matched: collected interpolated points at args.target_psnr, one per file.
    # raw_mb_global: raw size in MB; same across files since they share clips.
    matched = []
    raw_mb_global = None

    # ---- Pass 1: per-file detail rows + per-file matched-quality lookup ----
    for f in sorted(args.files):
        # Each JSON corresponds to one (method, run). data['points'] holds
        # the QP sweep; each point holds per-clip {bpp, psnr, msssim, frames, ...}.
        data = json.loads(Path(f).read_text())
        method = data.get('method', Path(f).stem)
        label = pretty_label(method, Path(f).stem)

        # Build a row per QP: (qp, bpp, psnr, msssim, raw_MB, comp_MB, ratio).
        # aggregate() frame-weights metrics across clips and sums bytes.
        rows = []
        raw_mb = None
        for pt in data['points']:
            qp = pt['config'].get('qp', '?')
            a = aggregate(pt, args.width, args.height)
            raw_mb = a['raw_bytes'] / 1e6
            comp_mb = a['compressed_bytes'] / 1e6
            ratio = a['raw_bytes'] / a['compressed_bytes'] if a['compressed_bytes'] else 0
            rows.append((qp, a['bpp'], a['psnr'], a['msssim'], raw_mb, comp_mb, ratio))
        # Sort by bpp so the printed sweep reads low → high rate.
        rows.sort(key=lambda r: r[1])
        name = Path(f).stem
        if raw_mb is not None:
            raw_mb_global = raw_mb
        for qp, bpp, psnr, ms, rmb, cmb, ratio in rows:
            print(f'{name:60s} {str(qp):>5s} {rmb:8.1f} {cmb:8.2f} {ratio:5.0f}x {psnr:6.2f} {ms:7.4f}')

        # Matched-quality lookup: interpolate (qp, bpp) at the target PSNR
        # using the file's own RD curve. Skipped if the target PSNR falls
        # outside the sweep's PSNR range (no extrapolation — that would lie).
        if args.target_psnr is not None and len(rows) >= 2:
            psnrs = np.array([r[2] for r in rows])
            qps = np.array([float(r[0]) if r[0] != '?' else np.nan for r in rows])
            bpps = np.array([r[1] for r in rows])
            order = np.argsort(psnrs)  # np.interp needs monotonic x
            t = args.target_psnr
            if psnrs[order[0]] <= t <= psnrs[order[-1]]:
                qp_t = float(np.interp(t, psnrs[order], qps[order]))
                bpp_t = float(np.interp(t, psnrs[order], bpps[order]))
                # Recompute compressed bytes from the interpolated bpp.
                # total_pixels = raw_bytes / 3 (RGB888), kept symbolic via raw_mb.
                total_pixels = rows[0][4] * 1e6 / 3
                comp_bytes_t = bpp_t * total_pixels / 8
                comp_mb_t = comp_bytes_t / 1e6
                ratio_t = (rows[0][4] * 1e6) / comp_bytes_t if comp_bytes_t else 0
                print(
                    f'  -> @PSNR={t}: qp~{qp_t:.2f}  bpp~{bpp_t:.4f}  '
                    f'comp={comp_mb_t:.2f}MB (raw={rows[0][4]:.1f}MB, ratio={ratio_t:.0f}x)'
                )
                matched.append({
                    'label': label,
                    'method': method,
                    'qp': qp_t,
                    'bpp': bpp_t,
                    'raw_mb': rows[0][4],
                    'comp_mb': comp_mb_t,
                    'ratio': ratio_t,
                })
            else:
                # Out-of-range methods (e.g. weak models that can't reach the target)
                # are reported but excluded from the summary table — there's
                # no honest matched-quality number to put there.
                print(f'  -> @PSNR={t}: out of range [{psnrs.min():.2f}, {psnrs.max():.2f}]')
        print()

    # ---- Pass 2: print boxed matched-quality summary ----
    if matched:
        # Anchor for the "vs baseline" delta column. None → delta column shows '—'.
        base_mb = None
        for m in matched:
            if m['method'] == args.baseline:
                base_mb = m['comp_mb']
                break

        # Best (smallest) compressed size first.
        matched.sort(key=lambda m: m['comp_mb'])

        print(f'\nMatched-quality summary @ PSNR = {args.target_psnr} ({args.width}x{args.height})\n')

        headers = ['Rank', 'Method', 'Size', f'vs {pretty_label(args.baseline, args.baseline)}']
        rows_out = []
        # Lead with the raw uncompressed size as the 1× anchor — gives readers
        # a "before" number to compare every compressed row against.
        if raw_mb_global is not None:
            raw_gb = raw_mb_global / 1000
            raw_str = f'{raw_gb:.2f} GB (1×)' if raw_gb >= 1 else f'{raw_mb_global:.1f} MB (1×)'
            rows_out.append(['—', 'Raw video (uncompressed)', raw_str, '—'])
        for rank, m in enumerate(matched, 1):
            comp_str = f'{m["comp_mb"]:.2f} MB ({m["ratio"]:.0f}×)'
            delta_str = fmt_delta(m['comp_mb'], base_mb)
            rows_out.append([str(rank), m['label'], comp_str, delta_str])

        print(boxed_table(headers, rows_out))


if __name__ == '__main__':
    main()

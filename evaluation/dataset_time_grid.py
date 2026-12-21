#!/usr/bin/env python3
"""One dataset, N frames spread across its span and across the day.

Columns walk the dataset's full time range *and* a range of local hours; rows are
the real frame, the prior's sample at that timestamp, and the amplified absolute
residual between them.

Panels come from `dataset_photos.py`, run once per column with `--clip` forcing
the timestamp and `-o <dir>/col<i>` (that part needs the cluster's GPU and data);
this composes the columns it finds into the figure:

    uv run evaluation/dataset_time_grid.py -d results/madriver-timegrid
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageChops, ImageDraw

from latex_figure import save_panels, write_grid
from make_dataset_photo_figure import centered, font, residual

ROWS = [('real', 'Real'), ('gen', 'Predicted'), ('resid', 'Residual')]

PAD = 3
HEADER_H = 22
LABEL_W = 39
CAPTION_H = 11
BAR_H = 13
HEAD_PT = 9
LABEL_PT = 9
CAP_PT = 7
BAR_PT = 6


def error(real, gen):
    """Per-pixel absolute error as a float array, same grayscale as `residual`."""
    return np.asarray(ImageChops.difference(real, gen).convert('L'), dtype=np.float32)


def signed(real, gen, gain):
    """Signed luma error, mid-gray = 0 — the same convention as `pack_residual`."""

    def lum(im):
        return np.asarray(im.convert('L'), dtype=np.float32)

    d = (lum(real) - lum(gen)) * gain + 128.0
    return Image.fromarray(d.clip(0, 255).astype(np.uint8)).convert('RGB')


def heat(real, gen, vmax, cmap):
    """Absolute error on a shared 0..vmax scale, colormapped for print."""
    e = np.clip(error(real, gen) / vmax, 0, 1)
    return Image.fromarray((colormaps[cmap](e)[..., :3] * 255).astype(np.uint8))


def columns(root):
    """Every col<i>/ under `root`, in column order, as (meta, real, gen)."""
    cols = sorted((d for d in root.glob('col*') if d.is_dir()), key=lambda d: int(d.name[3:]))
    assert cols, f'no col*/ dirs in {root}'
    out = []
    for d in cols:
        meta = json.loads(next(d.glob('*_meta.json')).read_text())
        real = Image.open(d / f'{meta["dataset"]}_real.png').convert('RGB')
        gen = Image.open(d / f'{meta["dataset"]}_gen.png').convert('RGB')
        out.append((meta, real, gen))
    return out


def write_latex(out, cols, imgs, args, vmax=None):
    """Bare panels + a .tex that redraws every label in the document's own font."""
    named = {f'{row}{ci}': imgs[ci, row] for ci in range(len(cols)) for row, _ in ROWS}
    if args.resid_style == 'heat':
        ramp = np.tile(np.linspace(0, 1, 512), (24, 1))
        named['colorbar'] = Image.fromarray((colormaps[args.cmap](ramp)[..., :3] * 255).astype(np.uint8))
    paths = save_panels(out, named)

    headers, captions = [], []
    for ci, (meta, _, _) in enumerate(cols):
        stamp = datetime.fromisoformat(meta['datetime']) + timedelta(hours=args.clock_offset)
        headers.append((f'{stamp:%b %-d %Y}', f'{stamp:%H:%M}'))
        captions.append(f'{meta["psnr"]:.1f} dB')

    w, h = imgs[0, 'real'].size
    tex = write_grid(
        out.with_suffix('.tex'),
        [[paths[f'{row}{ci}'] for ci in range(len(cols))] for row, _ in ROWS],
        aspect=h / w,
        row_labels=[label for _, label in ROWS],
        rotate_labels=args.rotate_labels,
        scale=args.panel_scale,
        body_text=args.body_text,
        headers=headers,
        captions=[captions] if args.captions else None,
        script='evaluation/dataset_time_grid.py --latex',
    )
    if args.resid_style == 'heat':
        append_colorbar(tex, paths['colorbar'], len(cols), vmax)
    print(f'Saved {tex} and {out.stem}_panels/ ({len(named)} panels)')


def append_colorbar(tex, path, ncols, vmax):
    """Re-open the emitted tabular to add the shared error scale under the grid."""
    body = tex.read_text().replace(
        '\\end{tabular}',
        f'\\multicolumn{{{ncols}}}{{c}}{{\\includegraphics[width=\\dimexpr{ncols}\\tsgridW+'
        f'{2 * ncols - 2}\\tsgridS\\relax,height=1.2ex]{{\\tsPanelPath {path.name}}}}} \\\\\n'
        f'\\multicolumn{{{ncols}}}{{c}}{{\\tsCaption{{0\\hfill absolute error (8-bit levels)'
        f'\\hfill {vmax:.0f}}}}} \\\\\n\\end{{tabular}}',
    )
    tex.write_text(body)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-d', '--dir', default='results/madriver-timegrid', type=Path)
    p.add_argument('-o', '--output', default=None, type=Path)
    p.add_argument('--scale', type=int, default=2, help='upscale factor for print')
    p.add_argument(
        '--resid_gain', type=float, default=3.0, help='gray/signed styles: error gain (signed defaults to 1)'
    )
    p.add_argument('--resid_style', choices=('gray', 'signed', 'heat'), default='gray')
    p.add_argument('--cmap', default='inferno', help='heat style only: matplotlib colormap')
    p.add_argument(
        '--resid_max',
        type=float,
        default=None,
        help='heat style only: top of the shared error scale (default: pooled 99th percentile)',
    )
    p.add_argument('--captions', action='store_true', help='print the prior PSNR under each column')
    p.add_argument(
        '--latex',
        action='store_true',
        help='also write bare panels + a .tex that typesets the labels in the paper font',
    )
    p.add_argument(
        '--rotate_labels',
        action='store_true',
        help='latex mode: set row labels on their side, freeing width for a one-column figure',
    )
    p.add_argument(
        '--panel_scale',
        type=float,
        default=1.0,
        help='latex mode: shrink the grid below full line width (1.0 fills the line)',
    )
    p.add_argument(
        '--body_text',
        action='store_true',
        help="latex mode: set labels at the paper's body size and colour, not small grey",
    )
    p.add_argument(
        '--clock_offset',
        type=float,
        default=0.0,
        help='hours the true local clock runs ahead of the dataset stamp (madriver: 3)',
    )
    args = p.parse_args()

    cols = columns(args.dir)
    if args.resid_style == 'signed' and '--resid_gain' not in sys.argv:
        args.resid_gain = 1.0
    vmax = args.resid_max
    if args.resid_style == 'heat' and vmax is None:
        pooled = np.concatenate([error(real, gen).ravel() for _, real, gen in cols])
        vmax = float(np.ceil(np.percentile(pooled, 99) / 5) * 5)
        print(f'shared error scale 0..{vmax:.0f} (pooled 99th percentile)')

    imgs = {}
    for ci, (_, real, gen) in enumerate(cols):
        imgs[ci, 'real'], imgs[ci, 'gen'] = real, gen
        style = args.resid_style
        imgs[ci, 'resid'] = (
            heat(real, gen, vmax, args.cmap)
            if style == 'heat'
            else signed(real, gen, args.resid_gain)
            if style == 'signed'
            else residual(real, gen, args.resid_gain)
        )

    s = args.scale
    cw, ch = (v * s for v in imgs[0, 'real'].size)
    pad, header_h = PAD * s, HEADER_H * s
    cap_h = CAPTION_H * s if args.captions else 0
    f_head, f_label, f_cap = font(HEAD_PT * s, bold=True), font(LABEL_PT * s, bold=True), font(CAP_PT * s)

    ruler = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    widest = max(ruler.textlength(label, font=f_label) for _, label in ROWS)
    label_w = max(LABEL_W * s, int(widest) + 2 * pad)
    bar_h = BAR_H * s if args.resid_style == 'heat' else 0
    total_w = label_w + len(cols) * (cw + pad) + pad
    total_h = header_h + len(ROWS) * (ch + pad) + pad + cap_h + bar_h

    canvas = Image.new('RGB', (total_w, total_h), 'white')
    draw = ImageDraw.Draw(canvas)
    for ci, (meta, _, _) in enumerate(cols):
        x = label_w + ci * (cw + pad)
        stamp = datetime.fromisoformat(meta['datetime']) + timedelta(hours=args.clock_offset)
        centered(draw, f'{stamp:%b %-d %Y}', x, 0, cw, header_h // 2, f_head, (20, 20, 20))
        centered(draw, f'{stamp:%H:%M}', x, header_h // 2, cw, header_h // 2, f_head, (90, 90, 90))
        for ri, (row, _) in enumerate(ROWS):
            canvas.paste(imgs[ci, row].resize((cw, ch), Image.LANCZOS), (x, header_h + ri * (ch + pad)))
        if args.captions:
            y = header_h + len(ROWS) * (ch + pad)
            centered(draw, f'{meta["psnr"]:.1f} dB', x, y, cw, cap_h, f_cap, (90, 90, 90))
    for ri, (_, label) in enumerate(ROWS):
        centered(draw, label, 0, header_h + ri * (ch + pad), label_w, ch, f_label, (20, 20, 20))

    if args.resid_style == 'heat':
        bw = len(cols) * (cw + pad) - pad
        y = header_h + len(ROWS) * (ch + pad) + cap_h
        ramp = np.tile(np.linspace(0, 1, bw), (max(2, bar_h // 3), 1))
        canvas.paste(Image.fromarray((colormaps[args.cmap](ramp)[..., :3] * 255).astype(np.uint8)), (label_w, y))
        f_bar = font(BAR_PT * s)
        ty = y + max(2, bar_h // 3) + pad // 2
        draw.text((label_w, ty), '0', font=f_bar, fill=(60, 60, 60))
        centered(draw, 'absolute error (8-bit levels)', label_w, ty, bw, bar_h // 3, f_bar, (60, 60, 60))
        r = draw.textlength(f'{vmax:.0f}', font=f_bar)
        draw.text((label_w + bw - r, ty), f'{vmax:.0f}', font=f_bar, fill=(60, 60, 60))

    out = args.output or args.dir / f'{cols[0][0]["dataset"]}_time_grid.png'
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.latex:
        write_latex(out, cols, imgs, args, vmax)

    canvas.save(out, dpi=(300, 300))
    canvas.save(out.with_suffix('.pdf'), 'PDF', resolution=300.0)
    print(f'Saved {out} and {out.with_suffix(".pdf")}  ({canvas.width}x{canvas.height})')


if __name__ == '__main__':
    main()

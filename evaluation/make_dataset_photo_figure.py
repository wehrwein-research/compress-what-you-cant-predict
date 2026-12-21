#!/usr/bin/env python3
"""Stitch the per-dataset real/generated pairs into one paper figure.

Datasets across columns; real frame on top, prior sample below, and the
amplified absolute residual between them on the bottom row.

    uv run evaluation/make_dataset_photo_figure.py -d results/dataset-photos
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

DATASETS = [
    ('bridge_52wks', 'Bridge'),
    ('madriver_52wks', 'MadRiver'),
    ('rane_52wks', 'Rane'),
    ('reef_8wks', 'Reef'),
]
ROWS = [('real', 'Real'), ('gen', 'Ours'), ('resid', 'Residual')]

# Chrome sizes are per unit of --scale, so text keeps its proportion to the panels.
PAD = 3
HEADER_H = 17
LABEL_W = 39  # floor; widened if a row label needs more
CAPTION_H = 11
HEAD_PT = 10
LABEL_PT = 9
CAP_PT = 6


def residual(real, gen, gain):
    """Per-pixel absolute error between the two panels, amplified for print."""
    diff = ImageChops.difference(real, gen).convert('L')
    return diff.point(lambda v: min(255, int(v * gain))).convert('RGB')


def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    path = Path('/usr/share/fonts/truetype/dejavu') / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def centered(draw, text, x, y, w, h, fnt, fill):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    draw.text(
        (x + (w - (bbox[2] - bbox[0])) // 2 - bbox[0], y + (h - (bbox[3] - bbox[1])) // 2 - bbox[1]),
        text,
        font=fnt,
        fill=fill,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-d', '--dir', default='results/dataset-photos', type=Path)
    p.add_argument('-o', '--output', default=None, type=Path)
    p.add_argument('--scale', type=int, default=2, help='upscale factor for print')
    p.add_argument('--captions', action='store_true', help='print the timestamp under each column')
    p.add_argument('--resid_gain', type=float, default=3.0, help='brightness gain on the residual row')
    args = p.parse_args()

    present = [(k, label) for k, label in DATASETS if (args.dir / f'{k}_real.png').exists()]
    assert present, f'no *_real.png in {args.dir}'

    imgs = {
        (k, row): Image.open(args.dir / f'{k}_{row}.png').convert('RGB')
        for k, _ in present
        for row, _ in ROWS
        if row != 'resid'
    }
    for k, _ in present:
        imgs[k, 'resid'] = residual(imgs[k, 'real'], imgs[k, 'gen'], args.resid_gain)
    meta = {
        k: json.loads((args.dir / f'{k}_meta.json').read_text())
        for k, _ in present
        if (args.dir / f'{k}_meta.json').exists()
    }

    s = args.scale
    cw, ch = imgs[present[0][0], 'real'].size
    cw, ch = cw * s, ch * s
    pad, header_h = PAD * s, HEADER_H * s
    cap_h = CAPTION_H * s if args.captions else 0

    f_head, f_label, f_cap = font(HEAD_PT * s, bold=True), font(LABEL_PT * s, bold=True), font(CAP_PT * s)
    ruler = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    widest = max(ruler.textlength(label, font=f_label) for _, label in ROWS)
    label_w = max(LABEL_W * s, int(widest) + 2 * pad)

    total_w = label_w + len(present) * (cw + pad) + pad
    total_h = header_h + len(ROWS) * (ch + pad) + pad + cap_h

    canvas = Image.new('RGB', (total_w, total_h), 'white')
    draw = ImageDraw.Draw(canvas)

    for ci, (k, label) in enumerate(present):
        x = label_w + ci * (cw + pad)
        centered(draw, label, x, 0, cw, header_h, f_head, (20, 20, 20))
        for ri, (row, _) in enumerate(ROWS):
            y = header_h + ri * (ch + pad)
            canvas.paste(imgs[k, row].resize((cw, ch), Image.LANCZOS), (x, y))
        if args.captions and k in meta:
            y = header_h + len(ROWS) * (ch + pad)
            centered(draw, meta[k]['datetime'].replace('T', '  '), x, y, cw, cap_h, f_cap, (90, 90, 90))

    for ri, (_, label) in enumerate(ROWS):
        y = header_h + ri * (ch + pad)
        centered(draw, label, 0, y, label_w, ch, f_label, (20, 20, 20))

    out = args.output or args.dir / 'dataset_photos.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, dpi=(300, 300))
    canvas.save(out.with_suffix('.pdf'), 'PDF', resolution=300.0)
    print(f'Saved {out} and {out.with_suffix(".pdf")}  ({canvas.width}x{canvas.height})')


if __name__ == '__main__':
    main()

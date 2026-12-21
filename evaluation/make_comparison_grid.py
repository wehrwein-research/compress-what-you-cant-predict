#!/usr/bin/env python3
"""Stitch test_dispersed vs test_within plots into a side-by-side comparison grid."""

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROWS = [
    ('bd_metrics', 'BD Metrics'),
    ('rd_psnr', 'RD — PSNR'),
    ('rd_ssim', 'RD — SSIM'),
    ('rd_msssim', 'RD — MS-SSIM'),
    ('rd_vmaf', 'RD — VMAF'),
]
COLS = [
    ('test_dispersed', 'Test Dispersed'),
    ('test_within', 'Test Within'),
]

HEADER_H = 48
TITLE_H = 64
ROW_LABEL_W = 0  # row labels embedded in header only
PAD = 8


def load(path: Path) -> Image.Image:
    img = Image.open(path).convert('RGBA')
    # Convert to white background
    bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
    bg.paste(img, mask=img.split()[3])
    return bg.convert('RGB')


def make_header(text: str, w: int, h: int, font) -> Image.Image:
    img = Image.new('RGB', (w, h), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((w - tw) // 2, (h - th) // 2), text, fill=(30, 30, 30), font=font)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plots_dir', default='results/plots', type=Path)
    parser.add_argument('--dataset', default='rane_52wks')
    parser.add_argument('--title', default=None, help='Title shown at top of page (default: --dataset value)')
    parser.add_argument('-o', '--output', default='results/plots/rane_52wks_comparison.png', type=Path)
    args = parser.parse_args()

    title = args.title or args.dataset

    try:
        font_title = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 32)
        font_large = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
    except OSError:
        font_title = ImageFont.load_default()
        font_large = font_title

    # Load all images, determine uniform cell size per row
    cells = {}
    for row_key, _ in ROWS:
        row_imgs = []
        for col_key, _ in COLS:
            p = args.plots_dir / f'{args.dataset}_{col_key}' / f'{row_key}.png'
            row_imgs.append(load(p))
        cells[row_key] = row_imgs

    # Uniform cell width = max width across all images
    all_imgs = [img for imgs in cells.values() for img in imgs]
    cell_w = max(img.width for img in all_imgs)

    # Build column headers
    col_header_h = HEADER_H
    col_w = cell_w + PAD * 2

    # Total canvas width: 2 image cols
    total_w = len(COLS) * col_w + PAD

    # Build rows
    row_images = []
    for row_key, row_label in ROWS:
        imgs = cells[row_key]
        # Row height must account for images scaled up to cell_w, not their original size.
        scaled_heights = [int(img.height * (cell_w / img.width)) for img in imgs]
        row_h = max(scaled_heights) + PAD * 2
        row_canvas = Image.new('RGB', (total_w, row_h), (255, 255, 255))

        for ci, img in enumerate(imgs):
            # Scale to cell_w preserving aspect
            scale = cell_w / img.width
            new_h = int(img.height * scale)
            img_scaled = img.resize((cell_w, new_h), Image.LANCZOS)
            x = ci * col_w + PAD
            y = PAD
            row_canvas.paste(img_scaled, (x, y))

        row_images.append(row_canvas)

    # Column header row
    header_row = Image.new('RGB', (total_w, col_header_h), (50, 80, 120))
    draw = ImageDraw.Draw(header_row)
    for ci, (_, col_label) in enumerate(COLS):
        x = ci * col_w
        bbox = draw.textbbox((0, 0), col_label, font=font_large)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((x + (col_w - tw) // 2, (col_header_h - th) // 2), col_label, fill=(255, 255, 255), font=font_large)

    # Title bar (dataset name), spans full width, above column headers
    title_row = Image.new('RGB', (total_w, TITLE_H), (255, 255, 255))
    draw = ImageDraw.Draw(title_row)
    bbox = draw.textbbox((0, 0), title, font=font_title)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((total_w - tw) // 2, (TITLE_H - th) // 2), title, fill=(20, 20, 20), font=font_title)

    total_h = TITLE_H + col_header_h + sum(r.height for r in row_images) + PAD
    canvas = Image.new('RGB', (total_w, total_h), (255, 255, 255))
    canvas.paste(title_row, (0, 0))
    canvas.paste(header_row, (0, TITLE_H))
    y = TITLE_H + col_header_h
    for row in row_images:
        canvas.paste(row, (0, y))
        y += row.height

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == '.pdf':
        canvas.save(args.output, 'PDF', resolution=150.0)
    else:
        canvas.save(args.output, dpi=(150, 150))
    print(f'Saved {args.output}  ({canvas.width}x{canvas.height})')


if __name__ == '__main__':
    main()

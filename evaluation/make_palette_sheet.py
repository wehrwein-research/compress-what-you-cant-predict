#!/usr/bin/env python3
"""One-page PDF reference for the paper's method palette.

Every figure in the paper draws its colours from `plot_rd.METHOD_STYLE`, so a
method looks the same in the RD curves, the frontier plot, the horizon bars and
the table swatches. This renders that mapping as a sheet to keep next to the
draft: the hexes, what each one is for, how the pairs hold up under the three
dichromacies, and what the set collapses to in grayscale print.

The numbers are not restated by hand -- they are computed with the same module
the dataviz skill validates palettes with (OKLab dE x100, Machado-Oliveira-
Fernandes 2009 CVD simulation at severity 1.0), so the sheet cannot drift from
what the validator reports.

Usage:
    uv run evaluation/make_palette_sheet.py -o results/plots
"""

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# The validator ships with the dataviz skill, whose install path carries a
# version and a content hash -- both of which change under us on every skill
# update. Glob for the newest one rather than pinning a path that dies silently.
_found = sorted(Path('/tmp').glob('claude-*/bundled-skills/*/*/dataviz/scripts/validate_palette.py'))
assert _found, 'dataviz skill not installed: no bundled-skills/*/dataviz/scripts/validate_palette.py'
VALIDATOR = _found[-1].parent
sys.path.insert(0, str(VALIDATOR))
from validate_palette import (  # noqa: E402
    contrast,
    deltaE,
    lin2s,
    oklch,
    relative_luminance,
    simulate,
)

SURFACE = '#fcfcfb'
INK, INK2, INK3 = '#111111', '#444444', '#777777'
RULE = '#d8d6d2'
OK, WARN, BAD = '#0072B2', '#D55E00', '#b3261e'

# (method, hex, role). The fixed categorical order: anchor first, then the two
# reference codecs, then ours. A method never moves slots.
PALETTE = [
    ('H.266', '#111111', 'anchor — the zero line every BD-rate is measured against'),
    ('DCVC-FM', '#16A34A', 'learned-codec reference (no prior over the scene)'),
    ('HiNeRV', '#5C636B', 'per-clip implicit reference — neutral by design'),
    ('Residual Frames (RF)', '#0060DF', 'ours — headline method'),
    ('Residual I-frames (RIF)', '#FC5A00', 'ours — variant'),
]
SERIES = PALETTE[1:]  # the anchor is a reference line, not a plotted series
VISIONS = [(None, 'normal'), ('protan', 'protanopia'), ('deutan', 'deuteranopia'), ('tritan', 'tritanopia')]
OLD = [
    ('DCVC-FM', '#2ca02c', 'Residual I-frames (RIF)', '#ff7f0e', 'one colour to a red-blind reader'),
    ('Residual Frames (RF)', '#d62728', 'Residual I-frames (RIF)', '#ff7f0e', 'same warm family; red reads as "error" on the winner'),
    ('HiNeRV', '#9467bd', 'Residual Frames (RF)', '#1f77b4', 'violet and blue collapse together; forced HiNeRV off a hue'),
]
FOOTER = [
    (
        'Neutrals:',
        'H.266 black and HiNeRV grey are references, not competitors, so they take the two chroma-free slots',
    ),
    ('', 'on purpose — which hands the entire hue budget to the three methods the paper argues about.'),
    ('In tables:', 'do not colour the text — none of these read at 8pt. Bold the winning number and put a small'),
    ('', '\\textcolor rule swatch beside the method name, which links the row to its curve.'),
]


def sim_hex(h, kind):
    """The hex a reader with `kind` vision effectively sees (None -> unchanged)."""
    if kind is None:
        return h
    return '#' + ''.join(f'{round(lin2s(c) * 255):02x}' for c in simulate(h, kind))


def gray_hex(h):
    y = relative_luminance(h)
    v = round((y / 12.92 if y <= 0.0031308 else 1.055 * y ** (1 / 2.4) - 0.055) * 255)
    return '#{0:02x}{0:02x}{0:02x}'.format(max(0, min(255, v)))


def swatch(ax, x, y, w, h, color, radius=0.006):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f'round,pad=0,rounding_size={radius}',
            facecolor=color,
            edgecolor='none',
            transform=ax.transAxes,
            clip_on=False,
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output_dir', '-o', type=Path, default=Path('results/plots'))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8.5, 11))
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0.07, 0.042, 0.86, 0.902])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0, 1.022, 'Method palette', fontsize=19, fontweight='bold', color=INK, transform=ax.transAxes)
    ax.text(
        0,
        0.997,
        'Timescale AE / CWYCS — one colour per method, identical in every figure and table',
        fontsize=9,
        color=INK2,
        transform=ax.transAxes,
    )

    # A single descending cursor owns the vertical layout: each section consumes
    # the space it needs and hands the rest down, so nothing can collide.
    y = [1.0]

    def take(dy):
        y[0] -= dy
        return y[0]

    def heading(text, sub):
        ax.text(0, take(0.024), text, fontsize=10.5, fontweight='bold', color=INK, transform=ax.transAxes)
        ax.text(0, take(0.017), sub, fontsize=7.4, color=INK3, transform=ax.transAxes)
        r = take(0.012)
        ax.plot([0, 1], [r, r], color=RULE, lw=0.8, transform=ax.transAxes, clip_on=False)

    def pair_row(n1, h1, n2, h2, cvd, right, right_color, verdict=None):
        r = take(0.022)
        swatch(ax, 0, r, 0.028, 0.018, h1, radius=0.004)
        swatch(ax, 0.032, r, 0.028, 0.018, h2, radius=0.004)
        ax.text(0.074, r + 0.004, f'{n1} ↔ {n2}', fontsize=8.4, color=INK, transform=ax.transAxes)
        ax.text(
            0.50,
            r + 0.004,
            f'ΔE {cvd:5.1f}',
            fontsize=8.4,
            family='monospace',
            color=right_color,
            transform=ax.transAxes,
        )
        ax.text(0.63, r + 0.004, right, fontsize=7.4, color=INK3, transform=ax.transAxes)
        if verdict:
            ax.text(
                0.87, r + 0.004, verdict[0], fontsize=8.0, fontweight='bold', color=verdict[1], transform=ax.transAxes
            )

    def note(text):
        ax.text(0, take(0.020), text, fontsize=7.2, color=INK3, transform=ax.transAxes)

    # --- the mapping itself -------------------------------------------------
    heading('The palette', 'source of truth: METHOD_STYLE in evaluation/plot_rd.py')
    for name, hexv, role in PALETTE:
        r = take(0.035)
        swatch(ax, 0, r, 0.072, 0.034, hexv)
        ax.text(0.090, r + 0.019, name, fontsize=10.5, fontweight='bold', color=INK, transform=ax.transAxes)
        ax.text(0.090, r + 0.003, role, fontsize=7.4, color=INK3, transform=ax.transAxes)
        L, C = oklch(hexv)
        ax.text(0.60, r + 0.019, hexv.upper(), fontsize=9.5, family='monospace', color=INK, transform=ax.transAxes)
        ax.text(
            0.60,
            r + 0.003,
            f'contrast {contrast(hexv, "#ffffff"):.2f}:1 on white   ·   OKLCH L {L:.2f} C {C:.2f}',
            fontsize=7.0,
            color=INK3,
            transform=ax.transAxes,
        )

    # --- how it holds up under CVD -----------------------------------------
    take(0.018)
    heading(
        'Under colour-vision deficiency',
        'Machado-Oliveira-Fernandes (2009) at severity 1.0 — each row is what that reader sees',
    )
    x0, cw, gap = 0.180, 0.150, 0.013
    lbl = take(0.024)
    for j, (name, _, _) in enumerate(PALETTE):
        ax.text(x0 + j * (cw + gap) + cw / 2, lbl, name, fontsize=7.4, color=INK2, ha='center', transform=ax.transAxes)
    for kind, label in VISIONS + [('gray', 'grayscale')]:
        r = take(0.029)
        ax.text(0, r + 0.008, label, fontsize=8.0, color=INK, transform=ax.transAxes)
        for j, (_, hexv, _) in enumerate(PALETTE):
            swatch(ax, x0 + j * (cw + gap), r, cw, 0.028, gray_hex(hexv) if kind == 'gray' else sim_hex(hexv, kind))
    note('the grayscale row is the print check: hue is gone, so marker shape has to carry identity')

    # --- pairwise separation ------------------------------------------------
    take(0.018)
    heading(
        'Pairwise separation',
        'OKLab ΔE ×100, worst of protan/deutan — ≥ 8 target, 6–8 floor (legal only with markers or labels)',
    )
    rows = sorted(
        (min(deltaE(h1, h2, 'protan'), deltaE(h1, h2, 'deutan')), n1, h1, n2, h2, deltaE(h1, h2))
        for (n1, h1, _), (n2, h2, _) in itertools.combinations(SERIES, 2)
    )
    for cvd, n1, h1, n2, h2, normal in rows:
        v = ('pass', OK) if cvd >= 8 else (('floor', WARN) if cvd >= 6 else ('fail', BAD))
        pair_row(n1, h1, n2, h2, cvd, f'({normal:.1f} normal)', INK, v)
    note(
        'Residual Frames (RF) ↔ Residual I-frames (RIF) is the pair that matters most: adjacent bars in every group, adjacent rows in every table.'
    )
    note('DCVC-FM ↔ Residual I-frames (RIF) is the tightest: green against orange is the classic red-blind collision, which is why')
    note('Residual I-frames (RIF) runs brighter than its natural weight — the extra lightness is what holds that gap open.')

    # --- what it replaces ---------------------------------------------------
    take(0.018)
    heading('What this replaces', 'the previous tab10 assignment, and why each pair had to move')
    for n1, h1, n2, h2, why in OLD:
        cvd = min(deltaE(h1, h2, 'protan'), deltaE(h1, h2, 'deutan'))
        # Red is for a number that actually fails the CVD gate. The red/orange pair
        # clears it -- what disqualifies that one is the semantics, not the metric.
        pair_row(n1, h1, n2, h2, cvd, why, BAD if cvd < 6 else INK)

    # --- footer -------------------------------------------------------------
    take(0.026)
    for lead, text in FOOTER:
        r = take(0.021)
        ax.text(0, r, lead, fontsize=7.4, fontweight='bold', color=INK, transform=ax.transAxes)
        ax.text(0.105, r, text, fontsize=7.4, color=INK2, transform=ax.transAxes)

    out = args.output_dir / 'palette.pdf'
    fig.savefig(out, facecolor=SURFACE)
    fig.savefig(out.with_suffix('.png'), dpi=150, facecolor=SURFACE)
    print(f'wrote {out} and {out.with_suffix(".png")}  (layout cursor ended at {y[0]:.3f}, must be >= 0)')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Summarise frame_bits.py output: per-frame bpp profiles and where RIF's bits go,
for the stock-GOP run (paper RIF) next to the --poc0idr run (RIF replacing I-frames).

  uv run python evaluation/frame_bits_report.py \\
      --paper results/frame_bits/madriver_test_within \\
      --poc0idr results/frame_bits/madriver_52wks_test_within_poc0idr \\
      -o results/frame_bits/madriver_report
"""

import argparse
import datetime
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

START = datetime.datetime(2020, 1, 1)  # madriver_52wks starting_date
# Night clips of madriver_52wks/test_within, labelled by eye from frame 0 (IR
# grayscale or lamp-lit dark). Clip names are UTC offsets, so the hour alone
# does not separate them.
NIGHT = {
    '53733591', '54323990', '54943188', '55562389', '56167188', '56771988', '57376792',
    '57981579', '59191189', '59795989', '60400847', '61005592', '61610390', '70063189',
    '70667989', '71272790', '71877590', '72496783', '73101591', '73706384', '82835989',
    '83440790',
}  # fmt: skip
SEASON = {12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring', 5: 'spring',
          6: 'summer', 7: 'summer', 8: 'summer', 9: 'fall', 10: 'fall', 11: 'fall'}  # fmt: skip
SEASONS = ['fall', 'winter', 'spring', 'summer']
EXAMPLES = {
    ('fall', 'night'): '56771988', ('fall', 'day'): '58596901',
    ('winter', 'night'): '61005592', ('winter', 'day'): '64648789',
    ('spring', 'night'): '71272790', ('spring', 'day'): '75520594',
    ('summer', 'night'): '82835989', ('summer', 'day'): '79178386',
}  # fmt: skip
# (key, label, color, linestyle). Colors follow plot_rd.METHOD_STYLE; the two GOP
# variants of a method share its hue and differ by line style.
METHODS = [
    ('h266', 'H.266', '#111111', '-'),
    ('h266_p0', 'H.266, I at 0/32/64', '#111111', ':'),
    ('rf', 'RF', '#0060DF', '-'),
    ('rf_p0', 'RF, I at 0/32/64', '#0060DF', ':'),
    ('rif', 'RIF (paper: injects on B-frames)', '#FC5A00', '--'),
    ('rif_p0', 'RIF (fixed: replaces I-frames)', '#FC5A00', '-'),
]
LABEL = {k: lab for k, lab, _, _ in METHODS}
PLOTTED = ['h266', 'rf', 'rif', 'rif_p0']


def label(clip):
    date = START + datetime.timedelta(seconds=int(clip))
    return SEASON[date.month], 'night' if clip in NIGHT else 'day', date


def bpp_profile(frames, W, H):
    """Per-frame bits per pixel, counting RIF's correction residual on its frame."""
    return np.array([8 * (f['bytes'] + f.get('resid_bytes', 0)) / (W * H) for f in frames])


def load(paper_dir, p0_dir):
    """{(clip, qp): {method key: frames}} merged across the two runs."""
    recs = defaultdict(dict)
    for d, suffix in ((paper_dir, ''), (p0_dir, '_p0')):
        for p in sorted(Path(d).glob('*.json')):
            for r in json.loads(p.read_text()).values():
                rec = recs[(r['clip'], r['qp'])]
                rec.update(clip=r['clip'], qp=r['qp'], W=r['W'], H=r['H'])
                for m in ('h266', 'rf', 'rif'):
                    rec[m + suffix] = r[m]
    out = [r for r in recs.values() if all(k in r for k, *_ in METHODS)]
    for r in out:
        r['season'], r['tod'], r['date'] = label(r['clip'])
    return out


def classes(frames_codec, frames_rif):
    """Disjoint frame classes: codec I-frames RIF keeps, RIF's injection slots
    (an I-frame in the fixed GOP, a B-frame in the paper GOP), everything else."""
    inj = {i for i, f in enumerate(frames_rif) if f.get('injected')}
    iframes = {i for i, f in enumerate(frames_codec) if f['slice'] == 'I'} - inj
    rest = set(range(len(frames_codec))) - inj - iframes
    return {'kept I-frames': sorted(iframes), 'injection slots': sorted(inj), 'B-frames': sorted(rest)}


def groups_of(recs, qp):
    g = defaultdict(list)
    for r in recs:
        if r['qp'] == qp:
            g[(r['season'], r['tod'])].append(r)
            g[('all', r['tod'])].append(r)
            g[('all', 'all')].append(r)
    keys = [(s, t) for s in SEASONS + ['all'] for t in ('night', 'day', 'all')]
    return [(k, g[k]) for k in keys if g.get(k)]


def summary_table(recs, qp):
    """Mean bpp and PSNR per clip, every method, per group."""
    lines = [f'QP {qp}: mean bpp / PSNR (dB) per clip, 97 frames']
    head = f'{"group":14s} {"n":>3s}'
    for k in ('h266', 'h266_p0', 'rf_p0', 'rif', 'rif_p0'):
        head += f' | {k:>15s}'
    lines.append(head + ' | rif_p0 vs h266: bits   dB')
    for (s, t), g in groups_of(recs, qp):
        row = f'{s + "/" + t:14s} {len(g):3d}'
        stats = {}
        for k in ('h266', 'h266_p0', 'rf_p0', 'rif', 'rif_p0'):
            b = np.mean([bpp_profile(r[k], r['W'], r['H']).mean() for r in g])
            p = np.mean([np.mean([f['psnr'] for f in r[k]]) for r in g])
            stats[k] = (b, p)
            row += f' | {b:.5f} {p:5.2f}'
        ratio = 100 * (stats['rif_p0'][0] / stats['h266'][0] - 1)
        row += f' |            {ratio:+5.0f}% {stats["rif_p0"][1] - stats["h266"][1]:+5.2f}'
        lines.append(row)
    return lines


def class_table(recs, qp):
    """Mean per-frame bpp by frame class, and each class's share of RIF - H.266."""
    lines = [f'QP {qp}: mean per-frame bpp by class (H.266 / RIF), and RIF - H.266 as bpp of the clip average']
    for run, h, rf in (('paper GOP', 'h266', 'rif'), ('fixed GOP', 'h266_p0', 'rif_p0')):
        lines.append(f'  {run}')
        for (s, t), g in groups_of(recs, qp):
            if s != 'all':
                continue
            cells = []
            for cls in ('kept I-frames', 'injection slots', 'B-frames'):
                hv, rv, dv = [], [], []
                for r in g:
                    idx = classes(r[h], r[rf])[cls]
                    if not idx:
                        continue
                    ph, pr = bpp_profile(r[h], r['W'], r['H'])[idx], bpp_profile(r[rf], r['W'], r['H'])[idx]
                    hv.append(ph.mean())
                    rv.append(pr.mean())
                    dv.append((pr - ph).sum() / len(r[h]))
                cells.append(
                    f'{cls}: {np.mean(hv):.4f} / {np.mean(rv):.4f} ({np.mean(dv):+.5f})' if hv else f'{cls}: -'
                )
            lines.append(f'    {s + "/" + t:10s} ' + '   '.join(cells))
    return lines


def style(ax):
    ax.grid(axis='y', color='#e5e5e5', lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot_profiles(panels, qp, out, title):
    """Per-frame bpp (log y), one panel per group or example clip."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True, sharey=True)
    for ax, (name, sel) in zip(axes.T.flat, panels):
        for k, lab, color, ls in METHODS:
            if k not in PLOTTED:
                continue
            prof = np.mean([bpp_profile(r[k], r['W'], r['H']) for r in sel], axis=0)
            ax.plot(prof, color=color, ls=ls, lw=1.4, label=lab)
        ax.set_yscale('log')
        ax.set_title(name, fontsize=9)
        style(ax)
    for ax in axes[-1]:
        ax.set_xlabel('frame (display order)')
    for ax in axes[:, 0]:
        ax.set_ylabel('bits per pixel')
    axes[0, 0].legend(fontsize=7, frameon=False, loc='upper center')
    fig.suptitle(f'Mad River test_within, QP {qp}: {title}')
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_gop(recs, qp, out):
    """Frames 24-72 averaged over all clips: bits and PSNR around the I-frames."""
    sel = [r for r in recs if r['qp'] == qp]
    lo, hi = 24, 72
    x = np.arange(lo, hi)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for k, lab, color, ls in METHODS:
        if k not in PLOTTED:
            continue
        b = np.mean([bpp_profile(r[k], r['W'], r['H'])[lo:hi] for r in sel], axis=0)
        p = np.mean([[f['psnr'] for f in r[k][lo:hi]] for r in sel], axis=0)
        a1.plot(x, b, color=color, ls=ls, lw=1.5, marker='o', ms=2.5, label=lab)
        a2.plot(x, p, color=color, ls=ls, lw=1.5, marker='o', ms=2.5, label=lab)
    for ax in (a1, a2):
        for i in (31, 63):
            ax.axvline(i, color='#999999', lw=0.8, ls='--')
        for i in (32, 64):
            ax.axvline(i, color='#999999', lw=0.8, ls=':')
        style(ax)
    a1.set_yscale('log')
    a1.set_ylabel('bits per pixel')
    a2.set_ylabel('PSNR (dB)')
    a2.set_xlabel(
        'frame   dashed: stock-GOP I-frames (31, 63)   dotted: RIF injection slots = fixed-GOP I-frames (32, 64)'
    )
    a1.legend(fontsize=8, frameon=False)
    a1.set_title(f'All {len(sel)} clips, QP {qp}')
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--paper', required=True, help='frame_bits.py output dir, stock GOP')
    p.add_argument('--poc0idr', required=True, help='frame_bits.py output dir, --poc0idr')
    p.add_argument('-o', '--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recs = load(args.paper, args.poc0idr)
    qps = sorted({r['qp'] for r in recs})
    print(f'{len({r["clip"] for r in recs})} clips, QPs {qps}')
    text = []
    for qp in qps:
        text += summary_table(recs, qp) + [''] + class_table(recs, qp) + ['']
        groups = [(f'{s} {t} (mean of {len(g)})', g) for (s, t), g in groups_of(recs, qp) if s != 'all']
        plot_profiles(groups, qp, args.out / f'profile_groups_qp{qp}.png', 'per-frame bits, mean per group')
        ex = []
        for (s, t), clip in EXAMPLES.items():
            sel = [r for r in recs if r['qp'] == qp and r['clip'] == clip]
            ex.append((f'{s} {t}: {sel[0]["date"]:%Y-%m-%d %H:%M} UTC', sel))
        plot_profiles(ex, qp, args.out / f'profile_examples_qp{qp}.png', 'per-frame bits, example clips')
        plot_gop(recs, qp, args.out / f'gop_zoom_qp{qp}.png')
    (args.out / 'summary.txt').write_text('\n'.join(text))
    print('\n'.join(text))


if __name__ == '__main__':
    main()

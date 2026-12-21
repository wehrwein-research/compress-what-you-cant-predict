#!/usr/bin/env python3
"""Generate the paper's main result tables as Markdown and LaTeX.

One table per quality metric (PSNR, VMAF, MS-SSIM, SSIM): BD-rate against the
H.266 anchor, per scene and per split. The rate axis is shared across the four;
only the quality axis the BD integral runs over changes.

Table shapes follow the convention used by the DCVC line of papers (Li et al.,
"Neural Video Compression with Feature Modulation", CVPR 2024): rows are
methods, columns are datasets, the anchor is named in the caption, and negative
BD-rate means fewer bits at equal quality.

BD-rate is the arithmetic mean over per-clip BD-rates -- the JVET/VCEG common
test conditions convention, where per-sequence BD-rates are averaged. It is not
the BD-rate of the clip-averaged curve; averaging the curves first lets a few
easy clips carry the aggregate.

The mean is not robust here the way it is on a curated 20-sequence benchmark.
Per-clip BD-rate is floored at -100% but unbounded above, and these are 50
randomly sampled clips per scene rather than hand-picked sequences, so one clip
whose curves barely overlap can dominate a cell. HiNeRV used to be the live
example: on its old four-point sweep (channels 64-280, bottoming out at 0.026
bpp) the cubic had to extrapolate off the low end of every curve, and the means
ran to 1e12. The sweep now spans channels 16-280, which nests HiNeRV's quality
range strictly inside the H.266 anchor's on every dataset, and the cells came
back to +5..+69% with mean ~ median throughout.

The check to repeat whenever a method is added: for each cell, confirm all 50
clips contribute, that mean and median agree, and that the challenger's quality
range sits inside the anchor's. A cell failing any of the three is reporting
extrapolation, not compression.

Usage:
    uv run evaluation/make_tables.py -o results/tables
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).parent))
from plot_rd import bd_rate  # noqa: E402

DATASETS = ['bridge_52wks', 'madriver_52wks', 'rane_52wks', 'reef_8wks']
SHORT = {
    'bridge_52wks': 'Bridge',
    'madriver_52wks': 'MadRiver',
    'rane_52wks': 'Rane',
    'reef_8wks': 'Reef',
}
SPLITS = ['test_within', 'test_after', 'test_dispersed']
SPLIT_SHORT = {'test_within': 'within', 'test_after': 'after', 'test_dispersed': 'disp.'}

# Quality metrics the result JSONs carry. psnr_y is deliberately absent: DCVC-FM's
# results predate evaluation/dcvc.py recording it, and it says little that the
# weighted PSNR above -- (6*Y + U + V) / 8, luma-dominated -- does not already say. SSIM and MS-SSIM live on [0, 1] and
# saturate, so BD-rate integrates them in the usual dB domain -10log10(1-x);
# PSNR and VMAF are already roughly linear in perceived quality and go in raw.
# The last two fields are the low-rate trim and the interpolant. RF's curve goes
# vertical at the bottom of the sweep -- at QP 47/52 the coded residual rounds to
# nothing, so the decoder shows the prior's own prediction and quality stops
# moving while the rate keeps falling. PSNR still spreads ~2 dB across those
# points, so the classic cubic is well conditioned there. SSIM compresses the
# same interval to 0.13 dB on madriver, the cubic through it is singular, and the
# per-clip BD-rate runs to 1e78. Dropping QP 47/52 removes the plateau but leaves
# three rate points, which a cubic cannot fit -- hence pchip on those two rows.
SSIM_NOTE = (
    'QP 47 and 52 are dropped and the fit is monotone (pchip) rather than cubic: '
    "at those rate points the coded residual vanishes and RF's curve is vertical, "
    'which a cubic cannot fit.'
)
METRICS = [
    ('psnr', 'PSNR', None, (), 'cubic'),
    ('vmaf', 'VMAF', None, (), 'cubic'),
    (
        'msssim',
        'MS-SSIM',
        'BD-rate computed on -10log10(1-MS-SSIM), the usual dB domain. ' + SSIM_NOTE,
        (47, 52),
        'pchip',
    ),
    (
        'ssim',
        'SSIM',
        'BD-rate computed on -10log10(1-SSIM), the usual dB domain. ' + SSIM_NOTE,
        (47, 52),
        'pchip',
    ),
]
DB_METRICS = {'ssim', 'msssim'}

# How each interpolant is named in a caption. The four tables do not all use the same
# fit, and the choice moves cells by several points, so the caption has to say which
# one produced its numbers rather than leaving it to the note or the code.
INTERP_LABEL = {
    'cubic': 'a cubic-polynomial fit (the classic Bjontegaard interpolant)',
    'pchip': 'a monotone piecewise-cubic (pchip) fit',
}


def quality(c, metric):
    """Quality value for one clip entry, or None when the run did not record it."""
    if metric not in c:
        return None
    v = c[metric]
    if metric in DB_METRICS:
        return -10 * np.log10(max(1 - v, 1e-6))  # floor: 1.0 is a rounding artifact
    return v


def load(json_dir, ds, sp, pat, metric='psnr', drop_qp=()):
    """{clip: [(bpp, quality), ...]} for the newest non-preset-0 file matching pat.

    `drop_qp` removes rate points by QP, for metrics where the low-rate end is
    degenerate. Learned methods carry no qp and are never filtered."""
    hits = [p for p in json_dir.glob(f'{ds}_{sp}_{pat}*.json') if '_faster' not in p.name]
    if not hits:
        return None
    hits.sort(key=lambda p: ('_slower' not in p.name, p.name))
    d = json.loads(hits[0].read_text())
    out = defaultdict(list)
    for pt in d['points']:
        if pt['config'].get('qp') in drop_qp:
            continue
        for cn, c in pt['clips'].items():
            q = quality(c, metric)
            if q is not None:
                out[cn].append((c['bpp'], q))
    return out or None


def clip_counts(json_dir, cols):
    """Sentence naming any cell whose clip count differs from the majority."""
    n = {(d, sp): len(load(json_dir, d, sp, 'baseline_h266') or {}) for d, sp in cols}
    common = max(set(n.values()), key=list(n.values()).count)
    odd = [f"{SHORT[d]}'s {SPLIT_SHORT[sp].rstrip('.')} split has {v} clips" for (d, sp), v in n.items() if v != common]
    if not odd:
        return f'All cells use {common} clips.'
    return '; '.join(odd) + f'; all other cells use {common}.'


# A global cubic through five rate points is the classic Bjontegaard fit, and it
# is fine on PSNR, where the points spread evenly. It is not fine on the
# saturating SSIM metrics: a clip can sit at 0.999 across four of its five rate
# points, and the cubic through that near-vertical cluster extrapolates to 1e13%
# BD-rate. `pchip` interpolates monotonically between the points instead of
# fitting through them, which cannot run away, and moves the well-conditioned
# PSNR cells by only a few points. It is the default for that reason; --bd cubic
# reproduces the classic fit, blown-up SSIM cells and all.
BD_MODE = 'pchip'


def bd_one(ra, qa, rb, qb):
    """BD-rate of curve b against curve a, over the quality range they share."""
    if BD_MODE == 'cubic':
        return bd_rate(ra, qa, rb, qb)
    lo, hi = max(qa.min(), qb.min()), min(qa.max(), qb.max())
    assert hi > lo, 'no overlap'

    def area(q, r):
        q, lr = zip(*sorted(zip(q, np.log10(r))))
        return PchipInterpolator(q, lr).integrate(lo, hi)

    return (10 ** ((area(qb, rb) - area(qa, ra)) / (hi - lo)) - 1) * 100


def bd_values(anchor, other, minpts=4):
    """Per-clip BD-rates of `other` against `anchor`, for clips both cover."""
    if not anchor or not other:
        return []
    vals = []
    for cn, pts in other.items():
        a, b = sorted(anchor.get(cn, [])), sorted(pts)
        if len(a) < minpts or len(b) < minpts:
            continue
        try:
            vals.append(
                bd_one(
                    np.array([x[0] for x in a]),
                    np.array([x[1] for x in a]),
                    np.array([x[0] for x in b]),
                    np.array([x[1] for x in b]),
                )
            )
        except Exception:
            pass
    return vals


def cell(anchor, other, minpts=4):
    """(mean BD-rate, wins, n) or None when nothing is comparable."""
    vals = bd_values(anchor, other, minpts)
    if not vals:
        return None
    return float(np.mean(vals)), sum(1 for v in vals if v < 0), len(vals)


def fmt_val(v):
    """Two significant figures in scientific notation once a mean runs away, so a
    pathological cell stays readable instead of eating the column width."""
    if abs(v) >= 10_000:
        return f'{v:+.1e}'
    return f'{v:+.1f}'


def fmt(c, wins=True):
    if c is None:
        return '--'
    med, w, n = c
    return f'{fmt_val(med)} ({w}/{n})' if wins else fmt_val(med)


class B(str):
    """A cell to render bold. Markdown and LaTeX spell that differently, so the
    marker rides on the value and each backend renders it its own way."""


class Doc:
    """Accumulates the same table content in both Markdown and LaTeX."""

    def __init__(self):
        self.md, self.tex = [], []

    def table(self, name, caption, header, rows, note=None, groups=None, rules=None):
        """`groups` is [(label, span)] spanning the columns after the first, drawn
        as a second header level above `header`. `rules` names the data columns
        (1-based) a vertical rule follows, for tables with no group header of
        their own; `groups` implies its own rules and overrides it."""
        self.md += [f'### {name}', '', f'*{caption}*', '']
        if groups:
            top = [header[0]] + [c for lab, span in groups for c in [lab] + [''] * (span - 1)]
            self.md.append('| ' + ' | '.join(top) + ' |')
            self.md.append('|' + '|'.join(['---'] * len(header)) + '|')
            self.md.append('| ' + ' | '.join([''] + list(header[1:])) + ' |')
        else:
            self.md.append('| ' + ' | '.join(header) + ' |')
            self.md.append('|' + '|'.join(['---'] * len(header)) + '|')
        for r in rows:
            self.md.append('| ' + ' | '.join(md_cell(x) for x in r) + ' |')
        if note:
            self.md += ['', f'> {note}']
        self.md.append('')

        self.tex += [
            r'\begin{table*}[t]',
            r'\centering',
            r'\small',
            r'\caption{' + tex_esc(caption) + '}',
            r'\label{tab:' + name.lower().replace(' ', '_') + '}',
            r'\begin{tabular}{' + colspec(header, rule_cols(header, groups, rules)) + '}',
            r'\toprule',
        ]
        if groups:
            spans = [r'\multicolumn{' + str(span) + '}{c}{' + tex_esc(lab) + '}' for lab, span in groups]
            self.tex.append(tex_esc(header[0]) + ' & ' + ' & '.join(spans) + r' \\')
            col, mids = 2, []
            for _, span in groups:
                mids.append(r'\cmidrule(lr){' + f'{col}-{col + span - 1}' + '}')
                col += span
            self.tex.append(' '.join(mids))
            self.tex.append(' & '.join([''] + boxed(header, rule_cols(header, groups, rules))) + r' \\')
        else:
            cells = boxed(header, rule_cols(header, groups, rules))
            self.tex.append(' & '.join([tex_esc(header[0])] + cells) + r' \\')
        self.tex.append(r'\midrule')
        for r in rows:
            cells = ['' if x is None else x for x in r]
            if cells[0].startswith('__'):  # section divider row
                self.tex.append(r'\multicolumn{' + str(len(header)) + '}{l}{\\emph{' + tex_esc(cells[0][2:]) + r'}} \\')
                continue
            self.tex.append(' & '.join(tex_cell(c) for c in cells) + r' \\')
        self.tex += [r'\bottomrule', r'\end{tabular}']
        if note:
            self.tex.append(r'%\vspace{2pt}\\{\footnotesize ' + tex_esc(note) + '}')
        self.tex += [r'\end{table*}', '']


def rule_cols(header, groups, rules):
    """Data columns (1-based) a vertical rule follows. Groups rule on their own
    boundaries; otherwise the caller says where. The last column never rules."""
    n = len(header) - 1
    if groups:
        cols, col = [], 0
        for _, span in groups[:-1]:
            col += span
            cols.append(col)
        return cols
    return [c for c in (rules or []) if 0 < c < n]


def colspec(header, cols):
    """`l` then one `r` per data column, with a gray rule after each of `cols`."""
    spec = ['l']
    for c in range(1, len(header)):
        spec.append('r')
        if c in cols:
            spec.append(r'!{\color{rulegray}\vrule}')
    return ''.join(spec)


def boxed(header, cols):
    """Header cells, with each entry that a rule follows set off from it."""
    cells = [tex_esc(h) for h in header[1:]]
    for c in cols:
        cells[c - 1] = r'\multicolumn{1}{r}{' + cells[c - 1] + '}'
    return cells


def tex_esc(s):
    s = str(s)
    for a, b in (('&', r'\&'), ('%', r'\%'), ('_', r'\_'), ('#', r'\#')):
        s = s.replace(a, b)
    return s


def md_cell(x):
    if x is None:
        return ''
    return f'**{x}**' if isinstance(x, B) else str(x)


def tex_cell(x):
    if x is None or x == '':
        return ''
    s = tex_esc(x)
    return r'\textbf{' + s + '}' if isinstance(x, B) else s


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json_dir', type=Path, default=Path('results/json'))
    p.add_argument('--output_dir', '-o', type=Path, default=Path('results/tables'))
    p.add_argument(
        '--bd',
        choices=['cubic', 'pchip'],
        default=None,
        help='force one interpolant everywhere on the full sweep (no QP trim); '
        'default is the per-metric settings in METRICS',
    )
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    J = args.json_dir
    doc = Doc()

    # Main results, all three splits, H.266 anchor. One block of three columns per
    # scene, so a method's whole generalization story reads across the row rather
    # than across three separate tables. One table per quality metric: the rate
    # axis is shared, only the quality axis the BD integral runs over changes.
    cols = [(d, sp) for d in DATASETS for sp in SPLITS]
    t1 = [
        ('DCVC-FM', 'dcvc_fm'),
        ('HiNeRV', 'hinerv'),
        ('Residual Frames (RF)', 'residual_h266'),
        ('Residual I-frames (RIF)', 'genresid_h266'),
    ]
    global BD_MODE
    for mi, (metric, mlabel, mnote, drop, mode) in enumerate(METRICS):
        BD_MODE = args.bd or mode
        if args.bd:
            drop, mnote = (), None
        minpts = min(4, 5 - len(drop))
        raw = {
            lab: [
                cell(
                    load(J, d, sp, 'baseline_h266', metric, drop),
                    load(J, d, sp, pat, metric, drop),
                    minpts,
                )
                for d, sp in cols
            ]
            for lab, pat in t1
        }
        # Best (most negative) per column, anchor included: it is 0.0 against itself,
        # so a column where every method loses bolds the anchor rather than nothing.
        best = []
        for j in range(len(cols)):
            vals = [(raw[lab][j][0], lab) for lab, _ in t1 if raw[lab][j]] + [(0.0, 'H.266')]
            best.append(min(vals)[1])
        # The anchor against itself is 0 by construction, written out so the table
        # states its reference rather than leaving the reader to infer it.
        rows = [['H.266'] + [B('0.0') if b == 'H.266' else '0.0' for b in best]]
        for lab, _ in t1:
            cells = [fmt(c, wins=False) for c in raw[lab]]
            cells = [B(c) if best[j] == lab else c for j, c in enumerate(cells)]
            rows.append([lab] + cells)
        note = '1000 frames per clip, intra period 32, VVenC preset slower. ' + clip_counts(J, cols)
        if mnote:
            note += ' ' + mnote
        doc.table(
            f'T1{chr(ord("a") + mi)} Main Results ({mlabel})',
            f'BD-rate (%) computed on {mlabel} against the H.266 anchor, per scene and per split, '
            f'using {INTERP_LABEL[BD_MODE]}. '
            'Negative is better, best per column in bold. Each cell is the mean over per-clip BD-rates. '
            'The three splits name how far the clips sit from the training window: within = sampled '
            'inside it, after = the videos immediately following it, dispersed = spread uniformly over '
            'all time outside it.',
            ['Method'] + [SPLIT_SHORT[sp] for _, sp in cols],
            rows,
            groups=[(SHORT[d], len(SPLITS)) for d in DATASETS],
            note=note,
        )

    md = ['# Result Tables', '', 'Generated by `evaluation/make_tables.py`.', ''] + doc.md
    (args.output_dir / 'tables.md').write_text('\n'.join(md))

    tex = [
        r'\documentclass[10pt]{article}',
        r'\usepackage[margin=0.7in,landscape]{geometry}',
        r'\usepackage{booktabs}',
        r'\usepackage{array}',  # the !{...} column separator carrying the group rules
        r'\usepackage{xcolor}',
        r'\definecolor{rulegray}{gray}{0.8}',
        r'\usepackage[T1]{fontenc}',
        # A forced-interpolant build is a comparison artifact, never the paper's
        # table, so it says so on every page rather than in a float that the
        # table* floats then jump above.
        *(
            [
                r'\usepackage{fancyhdr}',
                r'\pagestyle{fancy}',
                r'\fancyhf{}',
                r'\renewcommand{\headrulewidth}{0pt}',
                r'\fancyhead[C]{\textbf{All tables: ' + args.bd + r' interpolant, full 5-point sweep}}',
                r'\fancyfoot[C]{\thepage}',
            ]
            if args.bd
            else [r'\pagestyle{empty}']
        ),
        r'\begin{document}',
        *doc.tex,
        r'\end{document}',
    ]
    (args.output_dir / 'tables.tex').write_text('\n'.join(tex))
    print(f'wrote {args.output_dir}/tables.md and tables.tex')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Generate the paper's RD-curve figure pages as bare panels plus a LaTeX grid.

Two figure kinds come out of the same code:

  per-dataset  one page per scene; columns are the three splits, rows the four
               quality metrics. Y is shared down a row, so a method's collapse
               from in-distribution to long-horizon reads straight across.
  per-split    one page per split (within, after, dispersed); columns are the four
               scenes, rows the four metrics. Y is per-panel here: scenes differ in
               absolute quality and sharing a row across them would squash every
               curve. Same 48 panels as the per-dataset pages, grouped the other way
               -- the supplement uses these, so a reader compares scenes at a fixed
               distance from the training window rather than splits within a scene.

Panels carry data, axes and tick numbers and nothing else. Column headers, row
labels, the rate label and the caption are typeset by LaTeX in the document's own
font -- the same contract as evaluation/latex_figure.py. Tick numbers go through
LaTeX too, via matplotlib's pgf backend, so a panel has no font of its own.

Output tree is an Overleaf project fragment: copy `figures/` to the project root
and `\\input{rd_bridge}` works unmodified.

Usage:
    uv run evaluation/make_rd_figures.py -o results/rd-figures
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('pgf')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from make_tables import DATASETS, SHORT, SPLITS, load  # noqa: E402
from plot_rd import METHOD_STYLE, order_methods  # noqa: E402

# CVPR sets its body in Times, so the panels do too. mathptmx covers text and
# math from one family; without it the tick digits come back Computer Modern and
# announce themselves next to a Times caption.
matplotlib.rcParams.update(
    {
        'text.usetex': True,
        'pgf.texsystem': 'pdflatex',
        'pgf.rcfonts': False,
        'pgf.preamble': r'\usepackage{mathptmx}',
        'font.size': 9,
        'axes.linewidth': 0.5,
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'xtick.major.size': 2.2,
        'ytick.major.size': 2.2,
        'xtick.minor.size': 1.2,
        'ytick.minor.size': 1.2,
    }
)

# Result-file patterns behind each legend name. Order is DISPLAY_ORDER's: the two
# methods under argument, the anchor, then the two references.
METHODS = [
    ('Residual Frames (RF)', 'residual_h266'),
    ('Residual I-frames (RIF)', 'genresid_h266'),
    ('H.266', 'baseline_h266'),
    ('DCVC-FM', 'dcvc_fm'),
    ('HiNeRV', 'hinerv'),
]

# The DCVC-UF fine-tuning ablation (dcvc_uf/): one PSNR page, scenes across, splits
# down. `{d}` is the dataset, since each scene has its own fine-tuned checkpoint.
UF_METHODS = [
    ('Residual I-frames (RIF)', 'genresid_h266'),
    ('H.266', 'baseline_h266'),
    ('DCVC-FM', 'dcvc_fm'),
    ('DCVC-UF', 'dcvc_uf_hts_ip32'),
    ('DCVC-UF (fine-tuned)', 'dcvc_uf_hts_ft_{d}_ip32'),
]

# (json key, row label, dB domain -- applied by make_tables.load, not here). SSIM
# and MS-SSIM live on [0, 1] and saturate:
# raw, every curve sits between 0.98 and 0.999 and the panel says nothing. The BD
# tables already integrate them as -10log10(1-x), so the figure plots the axis the
# integral runs over, and RF's vanishing-residual plateau becomes visible rather
# than hidden in the fourth decimal place.
METRICS = [
    ('psnr', 'PSNR (dB)', False),
    ('vmaf', 'VMAF', False),
    ('msssim', 'MS-SSIM (dB)', True),
    ('ssim', 'SSIM (dB)', True),
]

SPLIT_HEAD = {
    'test_within': ('in-distribution', r'\texttt{test\_within}'),
    'test_after': ('just after window', r'\texttt{test\_after}'),
    'test_dispersed': ('long horizon', r'\texttt{test\_dispersed}'),
}

# Page slug for the per-split figures.
SPLIT_SLUG = {'test_within': 'within', 'test_after': 'after', 'test_dispersed': 'dispersed'}

# Panel styling tracks plot_rd's single-panel RD figures: same box frame, same grid
# weight, same linear rate axis, same colours and markers. Mark and line weight are
# plot_rd's 5.0/1.5 scaled by PANEL_SCALE, because a panel here is 2.3in wide with 9pt
# text where plot_rd is 7in wide with 10pt -- copying its absolute point sizes makes
# the marks bulge against everything else in the panel. Scaling with the type keeps
# the ink-to-text ratio plot_rd has.
#
# The one thing that stays different is the quality axis on SSIM/MS-SSIM, which is
# plotted in the -10log10(1-x) dB domain the BD tables integrate over; raw, as plot_rd
# draws it, every curve sits between 0.98 and 0.999 and a 5.6cm panel says nothing.
PANEL_SCALE = 9 / 10  # this panel's font size over plot_rd's matplotlib default
MARK, LINE = 5.0 * PANEL_SCALE, 1.5 * PANEL_SCALE

# A panel is drawn at the width LaTeX will place it at, so \includegraphics scales it
# by 1.0. Get this wrong and the whole design breaks quietly: the tick digits are
# typeset by LaTeX at 9pt to sit at the document's own size, and a panel generated
# wider than \rdW arrives shrunk, digits and all. 7in is \linewidth inside a CVPR
# figure*; --textwidth follows the venue. LABEL_W is \rdL, the rotated row-label
# gutter the tex measures for itself -- \rotatebox{90}{\small MS-SSIM (dB)} is
# 7.74pt wide in 10pt Times, plus the 2pt \rdLabelSep.
TEXTWIDTH = 7.0
# \columnwidth of the two-column WACV layout, for the one-panel main-text figure
COLUMNWIDTH = 237.13594 / 72.27
COLUMN_ASPECT = 0.8
LABEL_W = 9.74 / 72.27
ASPECT = 1.72 / 2.3
XSCALE = 'linear'
LOG_TICKS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
FRAME = True
GRID = '#B0B0B0'
AXIS = '#9A9A96'


def curve(json_dir, ds, sp, pat, metric):
    """(bpp, quality) of the mean over clips, one point per rate.

    Unweighted, unlike plot_rd's _aggregate_point, which weights by frame count.
    Every clip in every split is 1000 frames, so the two agree exactly here; the
    plain mean just does not pretend to a weighting it never applies.

    BD-rate is aggregated the other way round -- per clip, then averaged -- so this
    curve and the tables are different statistics of the same runs. The caption
    says so; do not let a reader read one off the other.
    """
    per_clip = load(json_dir, ds, sp, pat, metric)
    if not per_clip:
        return None
    # load() drops the rate identity, so rebuild the sweep by rate rank: every
    # clip carries the same rate points in the same order once sorted by bpp.
    ranked = [sorted(pts) for pts in per_clip.values()]
    n = min(len(r) for r in ranked)
    pts = [(np.mean([r[i][0] for r in ranked]), np.mean([r[i][1] for r in ranked])) for i in range(n)]
    return np.array(pts).T


def panel(ax, data, xlim, ylim, labelleft, labelbottom):
    """Draw one RD panel: one mean curve per method, recessive axes, no text of its own."""
    for name in data:
        if data[name] is None:
            continue
        x, y = data[name]
        color, marker = METHOD_STYLE[name]
        # anchor behind the contenders: it is the line every other curve is read
        # against, not a competitor for attention
        z = 2 if name == 'H.266' else 3
        ax.plot(x, y, color=color, marker=marker, markersize=MARK, linewidth=LINE, zorder=z, clip_on=False)
    ax.set_xscale(XSCALE)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    if XSCALE == 'linear':
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    else:
        # plain decimals, not 10^{-2}: bpp is read as a number, and half-decade
        # steps keep about four labelled ticks across the ~35x span of a sweep
        ticks = [t for t in LOG_TICKS if xlim[0] <= t <= xlim[1]]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f'{t:g}'.lstrip('0')))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which='major', color=GRID, alpha=0.3, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(FRAME)
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    # minor ticks read as grit at 5.6cm; the majors carry the scale on their own
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.tick_params(colors=AXIS, labelcolor='black', labelleft=labelleft, labelbottom=labelbottom, pad=1.5)


def limits(series, pad=0.06):
    vals = [v for s in series if s is not None for v in s]
    lo, hi = min(vals), max(vals)
    return lo - pad * (hi - lo), hi + pad * (hi - lo)


def logspan(series, pad=0.06):
    vals = np.log10([v for s in series if s is not None for v in s])
    lo, hi = vals.min(), vals.max()
    return 10 ** (lo - pad * (hi - lo)), 10 ** (hi + pad * (hi - lo))


def legend_strip(out, width, methods=METHODS):
    """One shared legend, its own PDF, drawn by LaTeX above the grid."""
    fig = plt.figure(figsize=(width, 0.3))
    handles = [
        plt.Line2D(
            [], [], color=METHOD_STYLE[n][0], marker=METHOD_STYLE[n][1], markersize=MARK, linewidth=LINE, label=n
        )
        for n, _ in order_and_pairs(methods)
    ]
    fig.legend(handles=handles, loc='center', ncol=len(handles), frameon=False, handlelength=1.6, columnspacing=1.4)
    fig.savefig(out, transparent=True)
    plt.close(fig)


def order_and_pairs(methods=METHODS):
    names = order_methods([n for n, _ in methods])
    return [(n, dict(methods)[n]) for n in names]


def build(json_dir, out_root, kind):
    """Render one figure kind. Returns [(tex stem, dataset dir, panel grid, headers)]."""
    figs = []
    pages = DATASETS if kind == 'per-dataset' else SPLITS
    for page in pages:
        if kind == 'per-dataset':
            cols = [(page, sp) for sp in SPLITS]
            slug, share_row_y = page.split('_')[0], True
            headers = [SPLIT_HEAD[sp] for _, sp in cols]
        else:
            cols = [(d, page) for d in DATASETS]
            slug, share_row_y = SPLIT_SLUG[page], False
            headers = [(SHORT[d], '') for d, _ in cols]

        panel_dir = out_root / 'figures' / 'rd-graphs' / slug
        panel_dir.mkdir(parents=True, exist_ok=True)

        # one pass to load, so the shared limits see every panel before any is drawn
        cell = {
            (mi, ci): {name: curve(json_dir, d, sp, pat, metric) for name, pat in METHODS}
            for mi, (metric, _, _) in enumerate(METRICS)
            for ci, (d, sp) in enumerate(cols)
        }
        # pad the rate range in whatever space the axis is drawn in
        rates = [c[0] for data in cell.values() for c in data.values() if c is not None]
        xlim = logspan(rates) if XSCALE == 'log' else limits(rates)

        # a left tick gutter on every column when y is per-panel, on the first only
        # when a row shares one scale; every panel in a page stays the same size so
        # the LaTeX grid can place them all at one width
        left = 0.135 if share_row_y else 0.20
        # the width \rdW resolves to in the document, so the panel is placed at 1:1
        panel_w = (TEXTWIDTH - LABEL_W) / len(cols)
        grid = []
        for mi, (metric, _, is_db) in enumerate(METRICS):
            row_y = limits(
                [cell[mi, ci][n][1] for ci in range(len(cols)) for n, _ in METHODS if cell[mi, ci][n] is not None]
            )
            row = []
            for ci, (d, sp) in enumerate(cols):
                fig = plt.figure(figsize=(panel_w, panel_w * ASPECT))
                ax = fig.add_axes([left, 0.175, 0.985 - left, 0.795])
                ylim = row_y if share_row_y else limits([c[1] for c in cell[mi, ci].values() if c is not None])
                panel(
                    ax,
                    cell[mi, ci],
                    xlim,
                    ylim,
                    labelleft=(ci == 0 or not share_row_y),
                    labelbottom=True,
                )
                name = f'{slug}_{sp if kind == "per-dataset" else d.split("_")[0]}_{metric}.pdf'
                fig.savefig(panel_dir / name, transparent=True)
                plt.close(fig)
                row.append(name)
            grid.append(row)
        legend_strip(panel_dir / 'legend.pdf', panel_w * len(cols))
        figs.append((f'rd_{slug}', slug, grid, headers, left, panel_w))
    return figs


def build_uf(json_dir, out_root):
    """The DCVC-UF page: PSNR only, scenes across, splits down, y per panel."""
    slug = 'uf'
    panel_dir = out_root / 'figures' / 'rd-graphs' / slug
    panel_dir.mkdir(parents=True, exist_ok=True)
    cell = {
        (sp, d): {name: curve(json_dir, d, sp, pat.format(d=d), 'psnr') for name, pat in UF_METHODS}
        for sp in SPLITS
        for d in DATASETS
    }
    rates = [c[0] for data in cell.values() for c in data.values() if c is not None]
    xlim = logspan(rates) if XSCALE == 'log' else limits(rates)
    left, panel_w = 0.20, (TEXTWIDTH - LABEL_W) / len(DATASETS)
    grid = []
    for sp in SPLITS:
        row = []
        for d in DATASETS:
            fig = plt.figure(figsize=(panel_w, panel_w * ASPECT))
            ax = fig.add_axes([left, 0.175, 0.985 - left, 0.795])
            ylim = limits([c[1] for c in cell[sp, d].values() if c is not None])
            panel(ax, cell[sp, d], xlim, ylim, labelleft=True, labelbottom=True)
            name = f'{slug}_{SPLIT_SLUG[sp]}_{d.split("_")[0]}_psnr.pdf'
            fig.savefig(panel_dir / name, transparent=True)
            plt.close(fig)
            row.append(name)
        grid.append(row)
    legend_strip(panel_dir / 'legend.pdf', panel_w * len(DATASETS), UF_METHODS)
    headers = [(SHORT[d], '') for d in DATASETS]
    rows = [SPLIT_HEAD[sp][1] for sp in SPLITS]
    return f'rd_{slug}', slug, grid, headers, left, panel_w, rows


def build_column(json_dir, out_root, ds='rane_52wks', sp='test_within', metric='psnr'):
    """The main paper's one-column RD figure: a single panel drawn at \\columnwidth.

    Unlike the grid pages this one carries its own axis labels and legend, since
    there is no surrounding tabular to typeset them; matplotlib's pgf backend
    still sets every glyph in the document's Times at the size it is printed."""
    data = {name: curve(json_dir, ds, sp, pat, metric) for name, pat in METHODS}
    rates = [c[0] for c in data.values() if c is not None]
    xlim = logspan(rates) if XSCALE == 'log' else limits(rates)
    ylim = limits([c[1] for c in data.values() if c is not None])
    # serif for the labels and legend too: the grid pages leave those to LaTeX, but
    # here matplotlib sets them, and its sans default would sit beside Times digits
    with plt.rc_context({'font.family': 'serif'}):
        fig = plt.figure(figsize=(COLUMNWIDTH, COLUMNWIDTH * COLUMN_ASPECT))
        ax = fig.add_axes([0.12, 0.15, 0.86, 0.68])
        panel(ax, data, xlim, ylim, labelleft=True, labelbottom=True)
        if XSCALE == 'linear':
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_xlabel('BPP', labelpad=1)
        ax.set_ylabel(dict((m, lab) for m, lab, _ in METRICS)[metric], labelpad=2)
        handles = [
            plt.Line2D(
                [], [], color=METHOD_STYLE[n][0], marker=METHOD_STYLE[n][1], markersize=MARK, linewidth=LINE, label=n
            )
            for n, _ in order_and_pairs()
        ]
        # above the axes rather than inside: every corner of this panel holds a curve
        ax.legend(
            handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.5,
            frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2,
        )
        out = out_root / 'figures' / 'rd-graphs' / ds.split('_')[0]
        out.mkdir(parents=True, exist_ok=True)
        name = f'{ds.split("_")[0]}_{SPLIT_SLUG[sp]}_{metric}_column_{XSCALE}.pdf'
        fig.savefig(out / name, transparent=True)
    plt.close(fig)
    return out / name


PREAMBLE = r"""%% Generated by evaluation/make_rd_figures.py -- do not edit; regenerate instead.
%% Panels live in figures/rd-graphs/{slug}/ relative to the Overleaf project root.
%%
%% Needs \usepackage{{graphicx}}. Drop it in with:
%%
%%     \begin{{figure*}}[t]\centering
%%       \input{{{stem}.tex}}
%%       \caption{{...}}\label{{fig:{stem}}}
%%     \end{{figure*}}
%%
%% Override any of these in your preamble; they are \providecommand here so yours wins.
\providecommand{{\rdPath}}{{figures/rd-graphs/}}
%% fraction of a panel's width taken by its tick gutter; headers shift right by it
%% so they centre over the plot box rather than over the whole image
\providecommand{{\rdGutter}}{{{gutter}}}
\providecommand{{\rdSep}}{{0pt}}
\providecommand{{\rdLabelSep}}{{2pt}}
\providecommand{{\rdHead}}[1]{{\small #1}}
\providecommand{{\rdSubhead}}[1]{{\scriptsize\textcolor[gray]{{0.35}}{{#1}}}}
\providecommand{{\rdRowLabel}}[1]{{\rotatebox{{90}}{{\small #1}}}}
\providecommand{{\rdRateLabel}}{{\small BPP}}
\makeatletter
\@ifundefined{{rdW}}{{\newlength{{\rdW}}\newlength{{\rdH}}\newlength{{\rdL}}\newlength{{\rdX}}}}{{}}
\makeatother
\setlength{{\rdL}}{{0pt}}
{labelmeasure}
\addtolength{{\rdL}}{{\rdLabelSep}}
%% \rdSep*{gaps}, not {gaps}\rdSep: \rdSep is a macro, so juxtaposing the count glues it
%% onto the macro's own digits and reads 0pt as {gaps}0pt. \dimexpr wants the factor
%% after the dimen, so it goes on the right.
\providecommand{{\rdPanelWidth}}{{\dimexpr(\linewidth-\rdL-\rdSep*{gaps}-0.05pt)/{cols}\relax}}
\setlength{{\rdW}}{{\rdPanelWidth}}
\setlength{{\rdH}}{{{aspect}\rdW}}%
%% The panels were drawn {panelw}in wide so \includegraphics places them at 1:1 and
%% their LaTeX-typeset tick digits keep the size they were set at. If \rdW resolves
%% to something else here, the digits are being scaled with the panel -- regenerate
%% with make_rd_figures.py --textwidth <this document's \linewidth, in inches>.
\setlength{{\rdX}}{{\dimexpr\rdW-{panelw}in\relax}}\ifdim\rdX<0pt\setlength{{\rdX}}{{-\rdX}}\fi
\ifdim\rdX>2pt\message{{^^JWARNING rd figure: panels drawn for {panelw}in but \noexpand\rdW is \the\rdW^^J}}\fi
"""


def write_tex(out_root, stem, slug, grid, headers, gutter, panel_w, rows=None):
    """Emit the \\input-able fragment that lays the panels out and draws every label."""
    cols = len(grid[0])
    rows = rows or [label for _, label, _ in METRICS]
    measure = '\n'.join(r'\settowidth{\rdX}{\rdRowLabel{%s}}\ifdim\rdX>\rdL\setlength{\rdL}{\rdX}\fi' % r for r in rows)
    lines = [
        PREAMBLE.format(
            slug=slug,
            stem=stem,
            labelmeasure=measure,
            gaps=2 * cols - 2,
            cols=cols,
            gutter=gutter,
            aspect=round(ASPECT, 6),
            panelw=f'{panel_w:.4f}',
        ).rstrip(),
        r'\begingroup',
        r'\setlength{\tabcolsep}{\rdSep}%',
        r'\renewcommand{\arraystretch}{1}%',
        # legend and rate label sit outside the tabular: a \multicolumn spanning every
        # column dumps its excess width into the last one, which pushed the right-hand
        # column out of the grid's pitch
        r'\noindent\begin{tabular}{@{}r@{\hspace{\rdLabelSep}}' + 'c' * cols + '@{}}',
    ]
    for line in (0, 1):
        style = r'\rdHead{%s}' if line == 0 else r'\rdSubhead{%s}'
        box = r'\hspace*{\rdGutter\rdW}\makebox[\dimexpr\rdW-\rdGutter\rdW\relax][c]{%s}'
        cells = [box % (style % h[line]) for h in headers]
        lines.append('& ' + ' & '.join(cells) + r' \\')
    lift = r'\raisebox{\dimexpr0.5\rdH-0.5\height\relax}{\rdRowLabel{%s}}'
    for ri, row in enumerate(grid):
        cells = [r'\includegraphics[width=\rdW]{\rdPath %s/%s}' % (slug, p) for p in row]
        lines.append((lift % rows[ri]) + ' & ' + ' & '.join(cells) + r' \\')
    lines += [
        r'\end{tabular}',
        r'\par\noindent\hspace*{\rdL}\makebox[\dimexpr\linewidth-\rdL\relax]{\rdRateLabel}',
        r'\par\vspace{1pt}\noindent\hspace*{\rdL}'
        r'\includegraphics[width=\dimexpr\linewidth-\rdL\relax]{\rdPath %s/legend.pdf}' % slug,
        r'\par\endgroup%',
    ]
    (out_root / f'{stem}.tex').write_text('\n'.join(lines) + '\n')


STANDALONE = r"""\documentclass[10pt]{article}
\usepackage[margin=0.6in,paperwidth=%s,paperheight=%s]{geometry}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{mathptmx}
\pagestyle{empty}
\begin{document}
\noindent\input{%s.tex}
\end{document}
"""


def main():
    global XSCALE, FRAME, MARK, LINE, TEXTWIDTH, LABEL_W, ASPECT
    p = argparse.ArgumentParser()
    p.add_argument('--json_dir', type=Path, default=Path('results/json'))
    p.add_argument('--output_dir', '-o', type=Path, default=Path('results/rd-figures'))
    p.add_argument('--xscale', choices=['log', 'linear'], default='linear')
    p.add_argument('--frame', action='store_true', help='full box spines, as plot_rd draws them')
    p.add_argument('--mark', type=float, default=MARK)
    p.add_argument('--line', type=float, default=LINE)
    p.add_argument(
        '--textwidth',
        type=float,
        default=TEXTWIDTH,
        help='inches the grid is placed at in the paper -- \\linewidth where the figure '
        'goes, 7.0 inside a CVPR figure*. Panels are drawn to fill it exactly, so they '
        'are placed at 1:1 and their tick digits keep the size LaTeX set them at.',
    )
    p.add_argument('--aspect', type=float, default=ASPECT, help='panel height over width')
    p.add_argument('--label_width', type=float, default=LABEL_W, help='inches of the rotated row-label gutter (\\rdL)')
    args = p.parse_args()
    XSCALE, FRAME, MARK, LINE = args.xscale, args.frame, args.mark, args.line
    TEXTWIDTH, LABEL_W, ASPECT = args.textwidth, args.label_width, args.aspect
    args.output_dir.mkdir(parents=True, exist_ok=True)

    figs = [f for kind in ('per-dataset', 'per-split') for f in build(args.json_dir, args.output_dir, kind)]
    figs = [(*f, None) for f in figs] + [build_uf(args.json_dir, args.output_dir)]
    for stem, slug, grid, headers, gutter, panel_w, rows in figs:
        write_tex(args.output_dir, stem, slug, grid, headers, gutter, panel_w, rows)
        # preview paper sized so \linewidth is exactly --textwidth: the panels then
        # sit at the size they will be in the paper, not at a preview's own scale
        margin = 0.6
        h = 2 * margin + 0.5 + len(grid) * panel_w * ASPECT + 0.75
        (args.output_dir / f'standalone_{slug}.tex').write_text(
            STANDALONE % (f'{TEXTWIDTH + 2 * margin}in', f'{h:.2f}in', stem)
        )
        print(f'wrote {args.output_dir}/{stem}.tex  ({len(grid)}x{len(grid[0])} panels @ {panel_w:.3f}in)')
    print(f'wrote {build_column(args.json_dir, args.output_dir)}')
    print('preview: cd %s && pdflatex standalone_<slug>.tex' % args.output_dir)


if __name__ == '__main__':
    main()

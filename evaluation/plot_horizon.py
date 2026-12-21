#!/usr/bin/env python3
"""BD-rate as a function of temporal generalization horizon.

The three splits are not three arbitrary test sets -- they are three distances
from the training window:

    test_within     in-distribution (sampled from the train videos)
    test_after      just past the training window
    test_dispersed  spread over all non-train time (long horizon)

Every other figure in this repo holds the split fixed and varies the method,
which cannot show the one thing the prior is actually being asked to do:
hold up as the timestamp moves away from what it memorized. This plots the
same methods across that axis.

The x axis is ordinal, not metric: the three splits are ordered but not spaced,
so each split gets its own group of bars rather than a connecting line. There is
nothing to interpolate between adjacent splits, and a bar puts the comparison
that matters -- against the zero anchor, plain H.266 -- on the reader's first
glance. Do not read a decay rate off the group-to-group step.

DCVC-FM is drawn alongside the two hybrids as a learned-codec reference. It has
no prior over these scenes, so its BD-rate is near-flat across the horizon, and
whatever slope the hybrids show is measured against that flat line rather than
against nothing.

H.266 is the anchor: as of the 2026-08-17 lab sweep every dataset has
`baseline_h266` and all three hybrids on all three splits, so the anchor is
constant across columns and matches Table 1. Pass `--codec h264` for the older
H.264-anchored version, which only covers madriver and reef.

`--over_time` drops the three-bucket view and puts every clip at its real
distance from the end of the training window, one panel per dataset. Each dot is
one clip's BD-rate vs H.266 and the line is a running median, so the decay the
bars only hint at can be read off in days. The training window comes from the
dataset's preprocessing config, so no dates are restated here. `--aligned`
overlays `<dataset>_aligned` (solid, filled) on the original (dashed, hollow)
wherever those results exist.

Usage:
    uv run evaluation/plot_horizon.py --json_dir results/json -o results/plots
    uv run evaluation/plot_horizon.py --json_dir results/json -o results/plots --over_time
    uv run evaluation/plot_horizon.py --json_dir results/json -o results/plots --over_time \
        --datasets bridge_52wks --aligned --prior bridge_52wks=bridge52_sphereprior_L2048
"""

import argparse
import json
import tomllib
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import sys

sys.path.insert(0, str(Path(__file__).parent))
# Share the scene/method vocabulary with the RD figures rather than restating it,
# so this figure names datasets, splits and methods exactly as they do.
from plot_rd import DATASET_LABEL, METHOD_STYLE, bd_rate  # noqa: E402

SPLITS = ['test_within', 'test_after', 'test_dispersed']
# Tick labels are the split's own name rather than a paraphrase, so the figure
# reads against DATASETS.md and the result JSONs without a translation step.
# (filename pattern, label). Colour comes from plot_rd.METHOD_STYLE, so a method
# looks the same in every figure in the paper; validated as a categorical set
# (all-pairs CVD dE 16.8, normal-vision 18.6). Orange sits under 3:1 on white, so
# every bar carries a visible value label rather than resting on fill alone.
# DCVC-FM's files do not depend on the anchor codec; the two hybrids' do, and
# `{codec}` is filled in from --codec.
METHODS = [
    ('dcvc_fm', 'DCVC-FM'),
    ('residual_{codec}', 'Residual Frames (RF)'),
    ('genresid_{codec}', 'Residual I-frames (RIF)'),
]

# Scene colours, used only by --group_by method, where the bars inside a group
# are datasets rather than methods. Okabe-Ito, the palette most papers reach for
# when they want conventional plot colours that survive colour-vision deficiency.
# Checked with the dataviz palette checker: lightness, chroma and normal-vision
# separation pass; the pink/green pair sits in the CVD floor band and the pink is
# just under 3:1 on white, both covered by the value label every bar carries.
DATASET_COLOR = {
    'bridge_52wks': '#0072B2',
    'madriver_52wks': '#D55E00',
    'rane_52wks': '#009E73',
    'reef_8wks': '#CC79A7',
}


CONFIG_DIR = Path(__file__).parent.parent / 'preprocessing' / 'configs'
# The over-time legend carries a variant tag on top of the method, so it uses the
# abbreviations the RD figures already define in their long names.
SHORT_LABEL = {'Residual Frames (RF)': 'RF', 'Residual I-frames (RIF)': 'RIF'}


def clips(json_dir, ds, sp, pat):
    # `{ds}_{sp}_` alone would also match `{ds}_aligned_{sp}_...`, hence the
    # split sitting right after the dataset name in the glob.
    hits = [p for p in json_dir.glob(f'{ds}_{sp}_{pat}*.json') if '_faster' not in p.name]
    if not hits:
        return None
    hits.sort(key=lambda p: ('_slower' not in p.name, p.name))
    d = json.loads(hits[0].read_text())
    out = defaultdict(list)
    for pt in d['points']:
        for cn, c in pt['clips'].items():
            out[cn].append((c['bpp'], c['psnr']))
    return out


def clip_bd(anchor, other):
    """Per-clip BD-rate of `other` vs `anchor`, {clip name: %}."""
    vals = {}
    for cn, pts in other.items():
        a, b = sorted(anchor.get(cn, [])), sorted(pts)
        if len(a) < 4 or len(b) < 4:
            continue
        try:
            vals[cn] = bd_rate(
                np.array([x[0] for x in a]),
                np.array([x[1] for x in a]),
                np.array([x[0] for x in b]),
                np.array([x[1] for x in b]),
            )
        except Exception:
            pass
    return vals


def mean_bd(anchor, other):
    vals = list(clip_bd(anchor, other).values())
    return float(np.mean(vals)) if vals else None


def train_window(ds):
    """(starting_date, first train video, last train video) from the prepro config.

    Clip directory names are seconds from `starting_date`, and the train window
    is whatever span `[train].files` covers, named <yymmdd_HHMMSS><scene>.mp4.
    """
    cfg = tomllib.loads((CONFIG_DIR / f'{ds}.toml').read_text())
    stamps = sorted(datetime.strptime(f[:13], '%y%m%d_%H%M%S') for f in cfg['train']['files'])
    return datetime.fromisoformat(cfg['starting_date']), stamps[0], stamps[-1]


# A trend line drawn across a stretch with no clips under it shows a trend that
# was never measured, so the running median ends wherever clips are further
# apart than this many days and picks up again on the other side. test_dispersed
# clips sit 20-40 days apart on the 52-week scenes, so the cut has to clear that.
GAP_DAYS = 45


def running_median(x, y, k=7):
    """Running median over days, as a list of (x, y) runs split at gaps.

    test_after packs 50 clips into about a month with several on the same day,
    and a median over k clips there zigzags between same-day neighbours. Taking
    each day's median first makes k a span of days wherever clips are dense and
    leaves the sparse test_dispersed clips untouched.
    """
    day = np.floor(x)
    days = np.unique(day)
    dx = np.array([np.median(x[day == d]) for d in days])
    dy = np.array([np.median(y[day == d]) for d in days])
    h = k // 2
    my = np.array([np.median(dy[max(0, i - h) : i + h + 1]) for i in range(len(dy))])
    cuts = np.flatnonzero(np.diff(dx) > GAP_DAYS) + 1
    # A run of one or two days is a stub, not a trend; its dots carry it alone.
    return [(a, b) for a, b in zip(np.split(dx, cuts), np.split(my, cuts)) if len(a) > 2]


def split_bands(ax, series, w0, w1):
    """Shade the span each split's clips cover; the legend names them.

    test_within is the training window itself. test_after is a contiguous run of
    videos right after it, so it gets its own band from its first to last clip.
    test_dispersed is everything else, before the window and after test_after,
    and stays unshaded; fig_over_time gives it an empty legend swatch to say so.
    """
    ax.axvspan(w0, w1, color='#888888', alpha=0.12, lw=0, zorder=0, label='test_within (training window)')
    after = np.concatenate([d[s == 'test_after'] for _, _, d, _, s in series])
    if len(after):
        ax.axvspan(after.min(), after.max(), color='#B8860B', alpha=0.13, lw=0, zorder=0, label='test_after')


def fig_over_time(args, methods):
    """One panel per dataset: per-clip BD-rate against days past the train window."""
    variants = [(ds, ds, False) for ds in args.datasets]
    if args.aligned:
        variants += [(ds, f'{ds}_aligned', True) for ds in args.datasets]
    # {dataset: [(variant is aligned, method label, days, bd, split)]}, days < 0
    # inside or before the window, 0 at the last train video.
    series = defaultdict(list)
    windows = {}
    for ds, name, aligned in variants:
        if not (CONFIG_DIR / f'{name}.toml').exists():
            continue
        origin, t0, t1 = train_window(name)
        windows.setdefault(ds, ((t0 - t1).total_seconds() / 86400, 0.0))
        for pat, label in methods:
            pat = f'{pat}_{args.prior[name]}' if name in args.prior and pat != 'dcvc_fm' else pat
            days, bds, sps = [], [], []
            for sp in SPLITS:
                anchor = clips(args.json_dir, name, sp, f'baseline_{args.codec}')
                other = clips(args.json_dir, name, sp, pat)
                if not anchor or not other:
                    continue
                for cn, bd in clip_bd(anchor, other).items():
                    t = origin.timestamp() + int(cn)
                    days.append((t - t1.timestamp()) / 86400)
                    bds.append(bd)
                    sps.append(sp)
            if days:
                series[ds].append((aligned, label, np.array(days), np.array(bds), np.array(sps)))
    assert series, f'no per-clip results under {args.json_dir} for {args.datasets}'

    # A handful of clips blow up to several hundred percent when the prior misses
    # badly; scaling to them would flatten everything else, so the axis covers the
    # 2nd-98th percentile and each panel says how many clips fell off it.
    allv = np.concatenate([b for v in series.values() for _, _, _, b, _ in v])
    lo, hi = np.percentile(allv, [2, 98])
    pad = 0.08 * (hi - lo)
    ylo, yhi = min(lo - pad, -5), max(hi + pad, 5)

    dss = [ds for ds in args.datasets if ds in series]
    ncol = min(len(dss), 2)
    nrow = -(-len(dss) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 4.0 * nrow), sharey=True, squeeze=False)
    for ax in axes.flat[len(dss) :]:
        ax.set_visible(False)
    for ax, ds in zip(axes.flat, dss):
        w0, w1 = windows[ds]
        split_bands(ax, series[ds], w0, w1)
        ax.axhline(0, color=METHOD_STYLE['H.266'][0], lw=1.1, zorder=2)
        off = 0
        for aligned, label, days, bds, _ in series[ds]:
            color, marker = METHOD_STYLE[label]
            tag = ' (aligned)' if aligned else (' (original)' if args.aligned else '')
            above, below = bds > yhi, bds < ylo
            off += int((above | below).sum())
            inside = ~(above | below)
            ax.plot(
                days[inside],
                bds[inside],
                marker,
                ls='none',
                ms=4,
                color=color,
                mfc=color if aligned or not args.aligned else 'white',
                mew=1,
                alpha=0.55,
                zorder=3,
            )
            # Off-scale clips are pinned to the edge they ran past as an arrow, so
            # they never pass for a real value sitting at the axis limit.
            for hit, y, arrow in ((above, yhi, '$\\uparrow$'), (below, ylo, '$\\downarrow$')):
                if hit.any():
                    ax.plot(
                        days[hit],
                        np.full(hit.sum(), y),
                        marker=arrow,
                        ls='none',
                        ms=7,
                        color=color,
                        alpha=0.7,
                        zorder=3,
                        clip_on=False,
                    )
            # The running median is drawn per segment (before, inside, after the
            # window) so it never smooths across the boundary it is meant to show.
            for seg in (days < w0, (days >= w0) & (days <= w1), days > w1):
                if seg.sum() < 3:
                    continue
                for x, y in running_median(days[seg], bds[seg]):
                    ax.plot(x, y, '--' if args.aligned and not aligned else '-', color=color, lw=1.5, zorder=4)
            ax.plot(
                [],
                [],
                ls='--' if args.aligned and not aligned else '-',
                marker=marker,
                ms=5,
                color=color,
                mfc=color if aligned or not args.aligned else 'white',
                lw=1.5,
                label=SHORT_LABEL.get(label, label) + tag,
            )
        ax.set_title(DATASET_LABEL.get(ds, ds), fontsize=10)
        ax.set_xlabel('days after end of training window')
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        if off:
            # Under the panel, beside the axis label: the space above it is where
            # the off-scale arrows sit.
            ax.text(
                1.0,
                -0.1,
                f'{off} clip-points off scale (\u2191 \u2193)',
                transform=ax.transAxes,
                ha='right',
                va='top',
                fontsize=7,
                color='#666666',
            )
    axes[0, 0].set_ylim(ylo, yhi)
    for ax in axes[:, 0]:
        ax.set_ylabel(
            f'BD-rate vs {"H.266" if args.codec == "h266" else "H.264"} (%)\n\u2190 better        worse \u2192'
        )
    # Every panel is dense right where a corner legend would go, so it sits in a
    # strip above the panels instead.
    fig.suptitle('Per-clip BD-rate against distance from the training window', fontsize=11)
    # The title and two legend rows take a fixed ~0.6 inch whatever the panel
    # count, so the reserved band is set in inches, not as a fraction of height.
    # Splits get one row and methods the next, so neither wraps into the other.
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / height))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    split_names = ('test_within (training window)', 'test_after')
    splits = [(h, lb) for h, lb in zip(handles, labels) if lb in split_names]
    splits.append((Patch(fc='white', ec='#AAAAAA', lw=0.8), 'test_dispersed'))
    meths = [(h, lb) for h, lb in zip(handles, labels) if lb not in split_names]
    for row, (items, ncol) in enumerate(((splits, len(splits)), (meths, min(len(meths), 3)))):
        fig.legend(
            *zip(*items),
            fontsize=8,
            loc='upper center',
            ncol=ncol,
            frameon=False,
            bbox_to_anchor=(0.5, 1 - (0.3 + 0.2 * row) / height),
        )
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json_dir', type=Path, required=True)
    p.add_argument('--output_dir', '-o', type=Path, required=True)
    p.add_argument('--datasets', nargs='*', default=['bridge_52wks', 'madriver_52wks', 'rane_52wks', 'reef_8wks'])
    p.add_argument('--codec', default='h266', choices=['h266', 'h264'])
    # Which variable becomes a panel and which becomes a bar inside each group.
    # Same numbers either way; `method` puts a method's four scenes side by side,
    # so the question "does this method decay?" is answered inside one panel.
    p.add_argument('--group_by', default='dataset', choices=['dataset', 'method'])
    p.add_argument('--format', default='png')
    p.add_argument('--over_time', action='store_true', help='per-clip BD-rate vs days past the train window')
    p.add_argument('--aligned', action='store_true', help='--over_time: overlay <dataset>_aligned results')
    # Several priors were evaluated on some scenes; without this the first file by
    # name wins. DATASET=RUN, matched as a prefix of the run name in the filename.
    p.add_argument('--prior', nargs='*', default=[], metavar='DATASET=RUN')
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.prior = dict(kv.split('=', 1) for kv in args.prior)

    methods = [(pat.format(codec=args.codec), label) for pat, label in METHODS]
    if args.over_time:
        fig = fig_over_time(args, methods)
        suffix = ('' if args.codec == 'h266' else f'_{args.codec}') + ('_aligned' if args.aligned else '')
        out = args.output_dir / f'generalization_over_time{suffix}.{args.format}'
        fig.savefig(out, dpi=200, bbox_inches='tight')
        print(f'wrote {out}')
        return
    vals = {
        (ds, label, sp): mean_bd(
            clips(args.json_dir, ds, sp, f'baseline_{args.codec}') or {},
            clips(args.json_dir, ds, sp, pat) or {},
        )
        for ds in args.datasets
        for pat, label in methods
        for sp in SPLITS
    }
    lo = min([v for v in vals.values() if v is not None], default=0)
    hi = max([v for v in vals.values() if v is not None], default=0)
    pad = 0.16 * (hi - lo)
    # Value labels sit outside the bar end, so the limits have to leave room for a
    # line of text on whichever side each extreme runs to.
    ylo, yhi = min(lo - pad, 0), max(hi + pad, 0)

    # A panel is one facet; the bars inside it are the other variable. `key` picks
    # the (dataset, method) pair out of `vals` for a given (panel, bar).
    labels = [label for _, label in methods]
    if args.group_by == 'dataset':
        panels = [(ds, DATASET_LABEL.get(ds, ds)) for ds in args.datasets]
        bars = [(label, label, METHOD_STYLE[label][0]) for label in labels]
    else:
        panels = [(label, label) for label in labels]
        bars = [(ds, DATASET_LABEL.get(ds, ds), DATASET_COLOR[ds]) for ds in args.datasets]

    def key(panel, bar, sp):
        return (panel, bar, sp) if args.group_by == 'dataset' else (bar, panel, sp)

    n = len(bars)
    width = 0.78 / n
    # Four bars per group leave less room between value labels than three do, so
    # the text steps down rather than letting neighbouring numbers touch.
    val_fs = 7 if n <= 3 else 6
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (panel, title) in zip(axes, panels):
        for j, (bar, bar_label, color) in enumerate(bars):
            off = (j - (n - 1) / 2) * width
            pts = [(i, vals[key(panel, bar, sp)]) for i, sp in enumerate(SPLITS)]
            pts = [(i, v) for i, v in pts if v is not None]
            if not pts:
                continue
            xs = [i + off for i, _ in pts]
            ys = [y for _, y in pts]
            # 2px of surface between neighbouring bars keeps the group readable
            # without a stroke that would darken the fill.
            ax.bar(xs, ys, width=width * 0.88, color=color, label=bar_label, zorder=3)
            for x, y in zip(xs, ys):
                ax.annotate(
                    f'{y:+.0f}',
                    (x, y),
                    textcoords='offset points',
                    xytext=(0, 3 if y >= 0 else -11),
                    ha='center',
                    fontsize=val_fs,
                    color='#333333',
                    zorder=4,
                )
        # The anchor itself: bars below it are the only ones that beat plain H.266.
        ax.axhline(0, color='#111111', lw=1.1, zorder=2)
        ax.set_xlim(-0.5, len(SPLITS) - 0.5)
        ax.set_xticks(range(len(SPLITS)))
        ax.set_xticklabels(SPLITS, fontsize=8, family='monospace')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, axis='y', zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=0)
        # Zero is the baseline here, so no bottom spine to compete with it, and
        # no left spine except on the one panel that carries the tick labels.
        for side in ('top', 'right', 'bottom'):
            ax.spines[side].set_visible(False)
        if ax is not axes[0]:
            ax.spines['left'].set_visible(False)
            ax.tick_params(axis='y', length=0)
    axes[0].set_ylim(ylo, yhi)
    axes[0].set_ylabel(
        f'BD-rate vs {"H.266" if args.codec == "h266" else "H.264"} (%)\n\u2190 better        worse \u2192'
    )
    axes[0].legend(fontsize=8, loc='upper left', frameon=False, ncol=1)
    fig.suptitle('Prior benefit decays with temporal distance from the training window', fontsize=11)
    fig.tight_layout()
    suffix = '' if args.codec == 'h266' else f'_{args.codec}'
    if args.group_by == 'method':
        suffix += '_by_method'
    out = args.output_dir / f'generalization_horizon{suffix}.{args.format}'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

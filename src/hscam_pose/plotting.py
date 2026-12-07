"""hscam_pose.plotting — the shared figure helpers  (the notebook's §0.4).

Colours, labels, save formats and the output folder are the notebook's choices:
its CONFIG cell passes them in with configure().
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

# ---- settings, set from the notebook by configure() ------------------------
_SETTINGS    = ('COH_COL', 'COH_LABEL', 'SAVE_FORMATS', 'PNG_DPI', 'out_dir', 'TODAY')
COH_COL      = {}                 # cohort -> colour
COH_LABEL    = {}                 # cohort -> label
SAVE_FORMATS = ('eps', 'png')     # every figure saves all of these
PNG_DPI      = 150
out_dir      = None               # where figures are written
TODAY        = None               # date stamp appended to every file name

def configure(**settings):
    """Set this module's settings from the notebook's CONFIG cell."""
    unknown = sorted(set(settings) - set(_SETTINGS))
    if unknown:
        raise TypeError(f"unknown setting(s) {unknown}; allowed: {sorted(_SETTINGS)}")
    globals().update(settings)


def lighten(c, f=0.45):
    """Opaque tint of `c` toward white. EPS-safe — unlike set_alpha()."""
    r, g, b = to_rgb(c); return (r + (1-r)*f, g + (1-g)*f, b + (1-b)*f)

def bake_alpha(c, alpha):
    """The OPAQUE colour that `c` drawn at `alpha` over white looks like.
       EPS/PostScript has no transparency: matplotlib renders alpha artists opaque in
       EPS, so a figure using alpha exports a vector file that does NOT match its PNG.
       Baking is how the two stay identical. (lighten(c, f) == bake_alpha(c, 1-f).)"""
    return tuple(x*alpha + (1-alpha) for x in to_rgb(c))

def sig_star(p):
    return 'ns' if (p is None or np.isnan(p) or p >= 0.05) else ('*' if p >= 0.01 else ('**' if p >= 0.001 else '***'))

def union_len(iv):
    """Total length of the union of (start, end) intervals."""
    iv = sorted((a, b) for a, b in iv if b > a); tot = 0.0; cs = ce = None
    for a, b in iv:
        if cs is None:   cs, ce = a, b
        elif a <= ce:    ce = max(ce, b)
        else:            tot += ce - cs; cs, ce = a, b
    return tot + (ce - cs) if cs is not None else 0.0

def despine(ax, which=('top', 'right')):
    for sp in which: ax.spines[sp].set_visible(False)
    return ax

def savefig_all(fig, stem, formats=None, dpi=None):
    """Save <out_dir>/<stem>_<TODAY>.<ext> for every format in SAVE_FORMATS."""
    for ext in (formats or SAVE_FORMATS):
        p = out_dir / f'{stem}_{TODAY}.{ext}'
        try:
            fig.savefig(p, bbox_inches='tight', **({'dpi': dpi or PNG_DPI} if ext == 'png' else {}))
            print(f"  saved: {p}")
        except Exception as e:
            print(f"  !! FAILED to save {p}: {e}")


def cohort_box(ax, data, cohorts, widths=0.6):
    """Box per cohort, opaque lighten() fill + cohort-coloured edge."""
    bp = ax.boxplot(data, positions=list(range(len(cohorts))), widths=widths,
                    showfliers=False, patch_artist=True,
                    medianprops=dict(color='black', lw=2.5), zorder=1)
    for patch, c in zip(bp['boxes'], cohorts):
        patch.set_facecolor(lighten(COH_COL[c])); patch.set_edgecolor(COH_COL[c])
    return bp


def grey_dots(ax, df, cohorts, ycol, jitter=0.10, s=24, seed=0,
              color='lightgray', alpha=0.5):
    """One neutral dot per session, drawn with a baked-opaque colour (EPS-safe)."""
    solid = bake_alpha(color, alpha)
    rng = np.random.RandomState(seed)
    for i, c in enumerate(cohorts):
        sub = df[df.cohort == c]
        ax.scatter(rng.uniform(-jitter, jitter, len(sub)) + i, sub[ycol],
                   color=solid, s=s, edgecolors='none', zorder=3)


def add_sig_bar(ax, p, hi, x0=0, x1=1, label=None):
    """Significance bracket spanning x0..x1 at height `hi`."""
    ax.plot([x0, x0, x1, x1], [hi*1.04, hi*1.09, hi*1.09, hi*1.04], lw=1.2, c='0.3')
    ax.text((x0+x1)/2, hi*1.09, label or f'{sig_star(p)}  p={p:.3g}',
            ha='center', va='bottom', fontsize=9)

def cohort_ticks(ax, cohorts, counts):
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels([f'{COH_LABEL[c]}\n(n={n})' for c, n in zip(cohorts, counts)], fontsize=11)
    ax.set_xlim(-0.6, len(cohorts) - 0.4)

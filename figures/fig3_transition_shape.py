"""Fig 3: how chaos appears as gain grows, at N = 1000 (data/fig3_per_network.csv)."""
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import components as C
import style

G_RANGE = {'Random': (0.8, 8), 'DC': (0.8, 8), 'ADL': (0, 30)}
G_TICKS = {'Random': [2, 4, 6, 8], 'DC': [2, 4, 6, 8], 'ADL': [0, 10, 20, 30]}
ROWS = [('H_per_N', r'$H/N$ ($\tau^{-1}$)'), ('D_per_N', r'$D/N$')]
RC = {'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
      'axes.titlesize': 11, 'axes.linewidth': 1.0, 'xtick.major.width': 1.0,
      'ytick.major.width': 1.0}


def column(axes, d, m):
    """Mean +/- 1 SD over networks, only at gains where no network is silent."""
    c = style.MODEL_COLORS[m]
    y = d[(d.model == m) & (d.N == 1000)]
    ok = [(g, grp) for g, grp in y.groupby('g') if not grp.silent.any()]
    g_ = np.array([g for g, _ in ok])
    for ax, (q, lab) in zip(axes, ROWS):
        v_ = np.array([grp[q].mean() for _, grp in ok])
        s_ = np.array([grp[q].std(ddof=1) for _, grp in ok])
        lo, hi = C.sd_band(q, v_, s_)
        ax.fill_between(g_, lo, hi, color=c, alpha=0.18, lw=0, zorder=1)
        ax.plot(g_, v_, color=c, lw=1.9, ls='-', zorder=3)
        ax.set_xlim(*G_RANGE[m])
        ax.set_xticks(G_TICKS[m])
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        C.outward(ax)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel('$g$')


def silent_span(axes, d):
    """Grey span over ADL gains where at least one network is silent."""
    b = d[(d.model == 'ADL') & (d.N == 1000)].groupby('g').silent.sum()
    g_on = float(b[b == 0].index.min())
    for k, ax in enumerate(axes):
        ax.axvspan(0, g_on, color='0.9', lw=0, zorder=0)
        if k == 0:
            y0, y1 = ax.get_ylim()
            ax.text(g_on / 2, y0 + 0.62 * (y1 - y0), 'silent', rotation=90, ha='center', va='center',
                    fontsize=8.5, color='black')


style.apply()
mpl.rcParams.update(RC)
d = pd.read_csv(os.path.join(C.DATA, 'fig3_per_network.csv'))
fig = plt.figure(figsize=(style.WIDTH_2COL, 3.2), layout='constrained')
gs = fig.add_gridspec(len(ROWS), 3)
cols = {}
for j, m in enumerate(style.MODEL_ORDER):
    cols[m] = [fig.add_subplot(gs[r, j]) for r in range(len(ROWS))]
    column(cols[m], d, m)
    cols[m][0].set_title(style.MODEL_NAMES[m])
for (q, lab), ax in zip(ROWS, cols['Random']):
    ax.set_ylabel(lab)
for r in range(len(ROWS)):
    row = [cols[m][r] for m in style.MODEL_ORDER]
    lo = min(a.get_ylim()[0] for a in row)
    hi = max(a.get_ylim()[1] for a in row)
    for a in row:
        a.set_ylim(lo, hi)
silent_span(cols['ADL'], d)
for ax, s in zip(cols['Random'], 'AB'):
    C.letter(ax, s, dx_pt=34)
C.save(fig, __file__)

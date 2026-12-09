"""Fig 5: what the gain does in each model, at N = 1000.

Data: Supplementary Data 1.
"""
import os

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import components as C
import style

G_MAX = {'Random': 300, 'DC': 300, 'ADL': 120}
G_TICKS = {'Random': [0, 100, 200, 300], 'DC': [0, 100, 200, 300], 'ADL': [0, 40, 80, 120]}
ROWS = [('lambda_1', r'$\lambda_1$ ($\tau^{-1}$)'), ('H_per_N', r'$H/N$ ($\tau^{-1}$)'),
        ('D_per_N', r'$D/N$')]
RC = {'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
      'axes.titlesize': 11, 'axes.linewidth': 1.0, 'xtick.major.width': 1.0,
      'ytick.major.width': 1.0}


def panel(ax, x, m, q):
    c = style.MODEL_COLORS[m]
    lo, hi = C.sd_band(q, x[f'{q}_mean'], x[f'{q}_sd'])
    ax.fill_between(x.g, lo, hi, color=c, alpha=0.18, lw=0)
    ax.plot(x.g, x[f'{q}_mean'], color=c, lw=1.8)
    ax.set_xlim(0, G_MAX[m] * 1.03)
    ax.set_xticks(G_TICKS[m])
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    C.outward(ax)


style.apply()
mpl.rcParams.update(RC)
s = pd.read_csv(os.path.join(C.DATA, 'supplementary_data1_point_statistics.csv'))
s = s[(s.N == 1000) & s.averaged]
fig = plt.figure(figsize=(style.WIDTH_2COL, 1.55 * len(ROWS) + 0.5), layout='constrained')
axes = fig.subplots(len(ROWS), 3)
for j, m in enumerate(style.MODEL_ORDER):
    x = s[s.model == m].sort_values('g').reset_index(drop=True)
    for i, (q, _) in enumerate(ROWS):
        panel(axes[i, j], x, m, q)
    axes[0, j].set_title(style.MODEL_NAMES[m])
    axes[-1, j].set_xlabel('$g$')
    for ax in axes[:-1, j]:
        ax.tick_params(labelbottom=False)
for i, (q, lab) in enumerate(ROWS):
    axes[i, 0].set_ylabel(lab)
    lo = min(a.get_ylim()[0] for a in axes[i])
    hi = max(a.get_ylim()[1] for a in axes[i])
    for a in axes[i]:
        a.set_ylim(lo if q == 'lambda_1' else max(lo, 0), hi)
for i, s_ in enumerate('ABC'):
    C.letter(axes[i, 0], s_, dx_pt=40)
C.save(fig, __file__)

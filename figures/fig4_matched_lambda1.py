"""Fig 4: the same largest exponent, different chaos.

Data: data/fig4_mean_spectra.npz and .json, Supplementary Data 1.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle

import components as C
import style

ZOOM = (0, 0.1, -1.0, 0.85)   # x0, x1, y0, y1 of the zoom panel
SIZE = (style.WIDTH_2COL, 3.3)
RC = {'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
      'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0}


def panel_spectra(ax, d, zoom=False):
    for m in style.MODEL_ORDER:
        mean, sd = d[f'{m}_mean'], d[f'{m}_sd']
        x = np.arange(1, len(mean) + 1) / len(mean)
        c = style.MODEL_COLORS[m]
        ax.fill_between(x, mean - sd, mean + sd, color=c, alpha=0.18, lw=0)
        ax.plot(x, mean, color=c, lw=1.6)
    ax.axhline(0, color='0.25', lw=0.8, zorder=0)
    ax.set_xlabel(r'$i/N$')
    ax.set_ylabel(r'$\lambda_i$ ($\tau^{-1}$)')
    if zoom:
        ax.set_xlim(ZOOM[0], ZOOM[1])
        ax.set_ylim(ZOOM[2], ZOOM[3])
        ax.set_xticks([0, 0.05, 0.1])
    else:
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
    C.outward(ax)


def panel_parametric(ax, s, q, ylabel, lam_match, top):
    """q against lambda_1 at N = 1000, on the rising branch of lambda_1 (one gain per lambda_1)."""
    a = s[(s.N == 1000) & s.averaged & (s.lambda_1_mean > 0)]
    for m in style.MODEL_ORDER:
        x = a[a.model == m].sort_values('g')
        up = x[x.g <= x.loc[x.lambda_1_mean.idxmax(), 'g']]
        ax.plot(up.lambda_1_mean, up[f'{q}_mean'], '-', color=style.MODEL_COLORS[m], lw=1.8)
    ax.axvline(lam_match, color='black', ls=(0, (3, 2)), lw=0.9, zorder=0)
    if top:
        ax.text(lam_match, 1.0, r'$\lambda_1^{\mathbf{*}}$', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=11, color='black', clip_on=False)
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel(r'$\lambda_1$ ($\tau^{-1}$)')
    ax.set_xlim(0, 1.8)   # the lambda_1 range all three models reach
    ax.set_xticks([0, 0.6, 1.2, 1.8])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    C.outward(ax)


style.apply()
mpl.rcParams.update(RC)
d = np.load(os.path.join(C.DATA, 'fig4_mean_spectra.npz'))
with open(os.path.join(C.DATA, 'fig4_mean_spectra.json')) as f:
    meta = json.load(f)
s = pd.read_csv(os.path.join(C.DATA, 'supplementary_data1_point_statistics.csv'))
# the letters are placed from a draw at this dpi
fig = plt.figure(figsize=SIZE, dpi=200, layout='constrained')
fig.get_layout_engine().set(rect=(0, 0, 1, 0.94))
axd = fig.subplot_mosaic([['D', 'S', 'Z'], ['H', 'S', 'Z']], width_ratios=[1.3, 0.9, 1.0])
ax_d, ax_h, ax_s, ax_z = axd['D'], axd['H'], axd['S'], axd['Z']
lam_match = float(np.mean([meta[m]['lambda_1_mean'] for m in style.MODEL_ORDER]))
panel_spectra(ax_s, d)
panel_spectra(ax_z, d, zoom=True)
ax_z.set_ylabel('')
ax_z.plot(0, lam_match, 'o', color='black', ms=3.5, zorder=5, clip_on=False)
label = rf'$\lambda_1 = \lambda_1^{{\mathbf{{*}}}} \approx {lam_match:.2f}$' + '\nin all three'
ax_z.annotate(label, xy=(0.002, lam_match), xytext=(0.04, 0.62), ha='left', va='center', fontsize=9,
              linespacing=1.1,
              arrowprops=dict(arrowstyle='->', color='black', lw=0.7, shrinkA=2, shrinkB=3))
x0, x1, y0, y1 = ZOOM
ax_s.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='black', lw=0.8, zorder=5))
for y in (y1, y0):
    fig.add_artist(ConnectionPatch((x1, y), (x0, y), coordsA='data', coordsB='data',
                                   axesA=ax_s, axesB=ax_z, color='0.45', lw=0.7))
panel_parametric(ax_d, s, 'D_per_N', r'$D/N$', lam_match, top=True)
panel_parametric(ax_h, s, 'H_per_N', r'$H/N$ ($\tau^{-1}$)', lam_match, top=False)
ax_d.sharex(ax_h)
fig.align_ylabels([ax_d, ax_h])
ax_s.legend(handles=[Line2D([], [], color=style.MODEL_COLORS[m], lw=2, label=m)
                     for m in style.MODEL_ORDER],
            loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=1, handlelength=1.2, frameon=False,
            fontsize=8, labelspacing=0.3, borderaxespad=0.1)
fig.canvas.draw()
for ax, letter in zip((ax_d, ax_h, ax_s), 'ABC'):
    p = ax.get_position()
    fig.text(max(p.x0 - 30 / 72 / SIZE[0], 0.012), p.y1 + 4 / 72 / SIZE[1], letter,
             ha='right', va='bottom', fontsize=12, weight='bold')
C.save(fig, __file__)

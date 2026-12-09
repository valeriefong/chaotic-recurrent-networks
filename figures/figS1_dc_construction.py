"""Fig S1: the DC construction and two alternatives, eigenvalues at g = 1 and weight norm against N.

Norms from data/figS1_dc_weight_norms.csv.
"""
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import components as C
import style
from rnn_lyapunov.models import random_W, dc_W, dc_random_selection_W, dc_zeroed_diagonal_W

N, SEED, LIM = 200, 0, 2.25
VARIANTS = {'DC': (dc_W, 'Dynamically critical'),
            'DC_random_selection': (dc_random_selection_W, 'Random selection of pairs'),
            'DC_zeroed_diagonal': (dc_zeroed_diagonal_W, 'Diagonal zeroed afterwards')}
NORM_COLORS = {'Random': style.MODEL_COLORS['Random'], 'DC': style.MODEL_COLORS['DC'],
               'DC_random_selection': '#E66100', 'DC_zeroed_diagonal': '#6b0f20'}
RC = {'font.size': 10, 'axes.labelsize': 10.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
      'axes.titlesize': 10.5, 'axes.linewidth': 1.0, 'lines.linewidth': 1.6}


def eig_panel(ax, ev, moved, first):
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color='0.6', lw=0.9, zorder=0)
    ax.axvline(1, color='0.25', ls=(0, (3, 2)), lw=1.0, zorder=0)
    ax.scatter(ev.real[~moved], ev.imag[~moved], s=14, color=style.MODEL_COLORS['Random'], lw=0)
    ax.scatter(ev.real[moved], ev.imag[moved], s=14, color=style.MODEL_COLORS['DC'], lw=0)
    ax.set_aspect('equal')
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_xticks([-2, -1, 0, 1, 2], [r'$-2$', r'$-1$', r'$0$', r'$1$', r'$2$'])
    ax.set_yticks([-2, -1, 0, 1, 2])
    C.outward(ax)
    ax.set_xlabel(r'$\mathrm{Re}\,\lambda$')
    if first:
        ax.set_ylabel(r'Im $\lambda$')
    else:
        ax.tick_params(labelleft=False)


style.apply()
mpl.rcParams.update(RC)
fig = plt.figure(figsize=(style.WIDTH_2COL, 5.2), layout='constrained')
fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
top, bottom = fig.subfigures(2, 1, height_ratios=[1.08, 0.95], hspace=0.04)

# Red: eigenvalues not found in the Random W the construction starts from.
base = np.linalg.eigvals(random_W(N, SEED))
axes = []
for k, (build, title) in enumerate(VARIANTS.values()):
    ev = np.linalg.eigvals(build(N, SEED))
    moved = np.array([np.min(np.abs(base - e)) > 1e-6 for e in ev])
    a = top.add_subplot(1, 3, k + 1)
    eig_panel(a, ev, moved, k == 0)
    a.set_title(title, fontsize=10.5)
    axes.append(a)
axes[0].text(1.12, 2.25, r'$\mathrm{Re}\,\lambda = 1$', fontsize=8.5, color='0.25', va='center')
dot = dict(marker='o', ls='none', ms=4.5, mew=0)
axes[0].legend([plt.Line2D([], [], color=style.MODEL_COLORS['Random'], **dot),
                plt.Line2D([], [], color=style.MODEL_COLORS['DC'], **dot)],
               ['unchanged from\nRandom $W$', 'moved by the\nconstruction'],
               loc='upper left', bbox_to_anchor=(-0.04, 1.04), fontsize=8, frameon=False,
               handletextpad=0.1, labelspacing=0.5, borderaxespad=0)

# ||W||_F / N^{1/2} at g = 1, mean +/- 1 SD over 10 networks per N.
nd = pd.read_csv(os.path.join(C.DATA, 'figS1_dc_weight_norms.csv'))
a = bottom.add_subplot(1, 1, 1)
labels = {'Random': 'Random', **{m: t for m, (_, t) in VARIANTS.items()}}
for m, c in NORM_COLORS.items():
    x = np.sqrt(nd[nd.model == m].set_index('N').frob2_over_N).groupby('N').agg(['mean', 'std'])
    dashed = m == 'DC_zeroed_diagonal'
    a.errorbar(x.index, x['mean'], yerr=x['std'], color=c, marker='o', ms=3.5 if dashed else 4.5,
               mew=0, capsize=2, elinewidth=0.8, lw=1.3 if dashed else 1.8,
               ls=(0, (3, 3)) if dashed else '-', zorder=4 if dashed else 3, label=labels[m])
a.set_xlim(0, 2100)
a.set_xticks([0, 500, 1000, 1500, 2000])
a.set_ylim(bottom=0)
a.set_xlabel('$N$')
a.set_ylabel(r'$\|W\|_F\,/\,N^{1/2}$')   # N^{1/2}: Arial mathtext has no radical glyph
a.text(0.015, 0.97, '$g = 1$', transform=a.transAxes, ha='left', va='top', fontsize=10)
a.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=8.5, handlelength=2.4,
         frameon=False)
C.outward(a)

C.letter(axes[0], 'A', dx_pt=34)
C.letter(a, 'B', dx_pt=34)
C.save(fig, __file__)

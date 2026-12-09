"""Fig S2: reading H and D off a Lyapunov spectrum (Random, N = 1000, g = 10).

Mean sorted spectrum over 20 networks from data/fig2_random_spectra.npz.
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import components as C
import style

G, X_MAX = 10, 0.15
H_COLOR = '#E69F00'
D_COLOR = '#009E73'   # as the D/N line of Fig 2 B


def base(ax, x, lam):
    ax.axhline(0, color='0.35', lw=0.8, zorder=1)
    ax.plot(x, lam, color='black', lw=1.6, zorder=3)
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(-0.75, 0.95)
    ax.set_xticks([0, 0.05, 0.1, 0.15])
    ax.set_xlabel(r'$i/N$')


style.apply()
mpl.rcParams.update({'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9})
lam = np.sort(np.load(os.path.join(C.DATA, 'fig2_random_spectra.npz'))[f'N1000_g{G}_mean'])[::-1]
N = len(lam)
x = np.arange(1, N + 1) / N
c = np.cumsum(lam)
j = int(np.argmax(c < 0))
D = j + c[j - 1] / abs(lam[j])   # Kaplan-Yorke
pos = lam > 0

# 5.61 in: the manuscript figure's width (7.2 x 0.78 in, rounded down to whole pixels on screen)
fig, (a, b) = plt.subplots(1, 2, figsize=(5.61, 2.5), layout='constrained', sharey=True)

# A: in these units the area above zero is H/N.
base(a, x, lam)
a.fill_between(x, lam, 0, where=pos, color=H_COLOR, alpha=0.75, lw=0, zorder=2)
a.plot(x[0], lam[0], 'o', color='black', ms=4, zorder=4)
a.annotate(r'$\lambda_1$', (x[0], lam[0]), xytext=(10, -2), textcoords='offset points',
           fontsize=11, va='center')
a.text(0.031, 0.2, r'area $= H/N$', color='#a86f00', fontsize=10.5)
a.set_ylabel(r'$\lambda_i$ ($\tau^{-1}$)')
a.set_title('Entropy rate', fontsize=11)

# B: D/N is where the area below zero has grown to equal the area above zero.
base(b, x, lam)
in_D = x <= D / N
b.fill_between(x, lam, 0, where=pos, color=H_COLOR, alpha=0.35, lw=0, zorder=2)
b.fill_between(x, lam, 0, where=in_D & ~pos, color=D_COLOR, alpha=0.35, lw=0, zorder=2)
b.plot(x[in_D], lam[in_D], color=D_COLOR, lw=2.6, zorder=4)
b.axvline(D / N, color=D_COLOR, ls=(0, (3, 2)), lw=1.2, zorder=1)
b.text(D / N + 0.004, 0.75, '$D/N$', color=D_COLOR, fontsize=11, weight='bold')
b.text(0.12, 0.2, 'green area\n= orange area', color='#00664a', fontsize=9, ha='center',
       va='center', linespacing=1.15)
b.set_title('Dimension', fontsize=11)

C.letter(a, 'A', x=-0.02, dx_pt=30, fontsize=12)
C.letter(b, 'B', x=-0.02, dx_pt=8, fontsize=12)
C.save(fig, __file__)

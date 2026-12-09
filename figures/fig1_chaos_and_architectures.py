"""Fig 1: chaos in recurrent networks, and the three architectures.

Traces from data/fig1_simulations.npz.
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch

import components as C
import style
from rnn_lyapunov.config import MODELS

N, SEED = 1000, 0
A_GAINS = [0.9, 2.0, 5.0]
A_TITLES = ['Stable', 'Chaotic', 'Strongly chaotic']
B_G = {'Random': 2.0, 'DC': 2.0, 'ADL': 7.0}
N_UNITS = 5
EXC, INH = '#E66100', '#3A3A3A'
W_SAT, NODE_R, LW_MAX, LIM, DROP = 3.0, 0.18, 2.2, 1.12, 0.3
MATRIX = {'Random': r'gW', 'DC': r'g\tilde{W}', 'ADL': r'\mu/N\,\mathbf{1}\mathbf{1}^{T} + gW'}
RC = {'font.size': 9.5, 'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
      'axes.titlesize': 10.5, 'axes.linewidth': 1.0, 'xtick.major.width': 1.0,
      'ytick.major.width': 1.0, 'lines.linewidth': 1.5}


def deep_shades(m, n, dark=0.55):
    base = np.array(to_rgb(style.MODEL_COLORS[m]))
    return [tuple(base * (1 - dark * i / max(1, n - 1))) for i in range(n)]


def graph_panel(ax, m, B):
    """Units on a ring with all connections among them; color = sign, darkness and width = |w|."""
    n = len(B)
    th = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pos = np.c_[np.cos(th), np.sin(th)]
    strength = lambda w: min(abs(w) / W_SAT, 1.0)
    style_of = lambda w: dict(lw=0.5 * LW_MAX / 2.8 + LW_MAX * strength(w) ** 1.5,
                              alpha=0.06 + 0.94 * strength(w) ** 1.5,
                              color=EXC if w > 0 else INH)
    for _, i, j in sorted((abs(B[i, j]), i, j) for i in range(n) for j in range(n)):
        if B[i, j] == 0:
            continue
        if i == j:
            u = pos[i] / np.linalg.norm(pos[i])
            ax.add_patch(Circle(pos[i] + (NODE_R + 0.07) * u, 0.11, fill=False, zorder=1,
                                clip_on=False, **style_of(B[i, i])))
        else:
            ax.add_patch(FancyArrowPatch(pos[j], pos[i], connectionstyle='arc3,rad=0.18',
                                         arrowstyle='-', shrinkA=0, shrinkB=0, capstyle='round',
                                         zorder=1, clip_on=False, **style_of(B[i, j])))
    for p in pos:
        ax.add_patch(Circle(p, NODE_R, facecolor=style.MODEL_COLORS[m], edgecolor='white',
                            lw=1.2, zorder=3, clip_on=False))
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect('equal')
    ax.axis('off')


def eig_panel(ax, m, W, g):
    ev = np.linalg.eigvals(W)
    R = 1.2 * g
    if m == 'ADL':
        out = ev[np.argmin(ev.real)]
        ev = ev[ev != out]
        ax.annotate(r'outlier $\approx \mu$', xy=(-R, 0), xytext=(-0.55 * R, 1.08 * R),
                    ha='center', va='bottom', fontsize=7,
                    arrowprops=dict(arrowstyle='->', lw=0.9, color='0.2', shrinkA=2, shrinkB=0))
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(g * np.cos(t), g * np.sin(t), color='0.6', lw=0.9, zorder=0)
    ax.scatter(ev.real, ev.imag, s=1.6, color=style.MODEL_COLORS[m], lw=0)
    ax.set_aspect('equal')
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ticks, labels = [-g, 0, g], [r'$-g$', r'$0$', r'$g$']
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    C.outward(ax)
    ax.set_xlabel(rf'Re $\lambda({MATRIX[m]})$')
    ax.set_ylabel(rf'Im $\lambda({MATRIX[m]})$')


def traces(ax, t, X, colors):
    for k, c in enumerate(colors):
        ax.plot(t, X[:, k], color=c)
    C.outward(ax)
    ax.set_xlabel(r'time ($\tau$)')
    ax.set_ylabel(r'$x_i$')


def part_a(sf, sim):
    """One Random network at three gains, from a random initial condition."""
    axes = sf.subplots(3, 1, gridspec_kw=dict(hspace=0.15))
    for ax, g, title in zip(axes, A_GAINS, A_TITLES):
        traces(ax, sim['A_t'], sim[f'A_{g:g}'], deep_shades('Random', N_UNITS))
        ax.set_title(title, fontsize=10)
    axes[0].set_xlim(0, 10)
    axes[0].set_xticks([0, 5, 10])
    lo = min(a.get_ylim()[0] for a in axes[1:])
    hi = max(a.get_ylim()[1] for a in axes[1:])
    r = max(-lo, hi)
    for ax in axes[1:]:
        ax.set_xlim(0, 40)
        ax.set_xticks([0, 20, 40])
        ax.set_ylim(-r, r)
        ax.set_yticks([-10, 0, 10])


def part_b(sf, sim):
    """Per model: 8 units of the network (weights in units of g/sqrt(N)), eigenvalues, activity."""
    axes = sf.subplots(3, 3, gridspec_kw=dict(width_ratios=[1.25, 1.0, 2.1]))
    for i, m in enumerate(style.MODEL_ORDER):
        g = B_G[m]
        W = MODELS[m](N, g, SEED).W.double().numpy()
        u = sim[f'B_{m}_units']
        graph_panel(axes[i, 0], m, W[np.ix_(u, u)] / (g / np.sqrt(N)))
        axes[i, 0].set_ylim(-LIM + DROP, LIM + DROP)
        # two lines, so the title stays clear of the eigenvalue panel
        axes[i, 0].set_title(style.MODEL_NAMES[m].replace('dependent leak', 'dependent\nleak'),
                             fontsize=10.5, pad=2, linespacing=1.0)
        eig_panel(axes[i, 1], m, W, g)
        traces(axes[i, 2], sim['B_t'], sim[f'B_{m}_x'], deep_shades(m, N_UNITS))
        axes[i, 2].set_xlim(0, 40)
        axes[i, 2].set_xticks([0, 20, 40])
    lo = min(a.get_ylim()[0] for a in axes[:, 2])
    hi = max(a.get_ylim()[1] for a in axes[:, 2])
    for ax in axes[:, 2]:
        ax.set_ylim(lo, hi)


style.apply()
mpl.rcParams.update(RC)
sim = np.load(os.path.join(C.DATA, 'fig1_simulations.npz'))
fig = plt.figure(figsize=(style.WIDTH_2COL, 4.4), layout='constrained')
sf_a, sf_b = fig.subfigures(1, 2, width_ratios=[1.2, 3.4], wspace=0.03)
part_a(sf_a, sim)
part_b(sf_b, sim)
fig.get_layout_engine().set(h_pad=0.02, hspace=0.0, rect=(0, 0, 1, 0.965))
for sf, s in [(sf_a, 'A'), (sf_b, 'B')]:
    sf.text(0.0, 0.995, s, ha='left', va='top', fontsize=13, weight='bold')
C.save(fig, __file__)

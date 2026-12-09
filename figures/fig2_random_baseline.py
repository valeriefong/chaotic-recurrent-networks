"""Fig 2: the Random network baseline.

Data: data/fig2_random_spectra.npz, fig2_random_extensive_runs.csv, Supplementary Data 1.
"""
import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import components as C
import style

FAN = [0, 0.5, 1, 1.5, 2, 3, 5, 10, 20, 50, 100, 200, 300]   # gains of the N = 1000 spectra
DOTS = [2, 10, 100, 300]                                      # gains of the N = 200 spectra
G_EXT = [5, 10, 20, 100]
ANCHORS = ((0, '#0a2472'), (2 / 12, '#2260e8'), (1, '#d81b3c'))
BLUE = style.MODEL_COLORS['Random']
GREEN = '#009E73'
EXT_COLORS = ['#0096c7', '#0466c8', '#023e8a', '#03045e']
SIZE = (style.WIDTH_2COL, 3.3)
RC = {'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
      'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0}


def to_oklch(hexc):
    rgb = np.array(mpl.colors.to_rgb(hexc))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                            [0.2119034982, 0.6806995451, 0.1073969566],
                            [0.0883024619, 0.2817188376, 0.6299787005]]) @ lin)
    L, a, b = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                        [1.9779984951, -2.4285922050, 0.4505937099],
                        [0.0259040371, 0.7827717662, -0.8086757660]]) @ lms
    return L, np.hypot(a, b), np.arctan2(b, a)


def from_oklch(L, chroma, h):
    lms = np.array([[1, 0.3963377774, 0.2158037573],
                    [1, -0.1055613458, -0.0638541728],
                    [1, -0.0894841775, -1.2914855480]]) @ np.array([L, chroma * np.cos(h),
                                                         chroma * np.sin(h)])
    lin = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                    [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]]) @ lms ** 3
    lin = np.clip(lin, 0, 1)
    return tuple(np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055))


def gain_color(g):
    """Color of gain g by its slot in FAN, blended between ANCHORS in OKLCh to stay saturated."""
    t = FAN.index(g) / (len(FAN) - 1)
    for (t0, c0), (t1, c1) in zip(ANCHORS[:-1], ANCHORS[1:]):
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            (L0, C0, h0), (L1, C1, h1) = to_oklch(c0), to_oklch(c1)
            dh = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
            return from_oklch(L0 + u * (L1 - L0), C0 + u * (C1 - C0), h0 + u * dh)


def gain_colorbar(ax):
    """One band per gain in FAN (an ordinal scale, not g), labelled at every other gain."""
    n = len(FAN)
    cmap = mpl.colors.ListedColormap([gain_color(g) for g in FAN])
    cb = plt.colorbar(mpl.cm.ScalarMappable(mpl.colors.BoundaryNorm(np.arange(n + 1), n), cmap),
                      cax=ax.inset_axes([0.07, 0.86, 0.69, 0.045]), orientation='horizontal')
    cb.set_ticks([FAN.index(g) + 0.5 for g in FAN[::2]], labels=[f'{g:g}' for g in FAN[::2]])
    cb.ax.tick_params(length=0, labelsize=6.8)
    cb.outline.set_visible(False)
    for k in range(1, n):
        cb.ax.axvline(k, color='white', lw=0.8)
    cb.ax.set_title('$g$', fontsize=6.8 + 1.5, pad=2)


def panel_spectrum(ax):
    sp = np.load(os.path.join(C.DATA, 'fig2_random_spectra.npz'))
    for g in FAN:
        lam = sp[f'N1000_g{g:g}_mean']
        x = np.arange(1, len(lam) + 1) / len(lam)
        ax.plot(x, lam, color=gain_color(g), lw=2.4 if g in DOTS else 1.7, zorder=2)
    for g in DOTS:
        lam = sp[f'N200_g{g:g}_mean']
        light = tuple(x + (1 - x) * 0.45 for x in mpl.colors.to_rgb(gain_color(g)))
        ax.plot(np.arange(1, len(lam) + 1) / len(lam), lam, ls='none', marker='o', ms=3.4, mew=0,
                color=light, zorder=1.5)
    ax.axhline(0, color='0.25', lw=0.8, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel(r'$i/N$')
    ax.set_ylabel(r'$\lambda_i$ ($\tau^{-1}$)')
    C.outward(ax)
    gain_colorbar(ax)
    ax.legend(handles=[mpl.lines.Line2D([], [], color='0.3', lw=1.6, label='1000'),
                       mpl.lines.Line2D([], [], ls='none', marker='o', ms=4, mew=0, color='0.6',
                                        label='200')],
              title='$N$', loc='upper left', bbox_to_anchor=(0.79, 1.02), handlelength=1.2,
              labelspacing=0.25, title_fontsize=9)


def panel_vs_g(ax):
    """H/N (left axis) and D/N (right axis) vs g at N = 1000, mean +/- 1 SD."""
    s = pd.read_csv(os.path.join(C.DATA, 'supplementary_data1_point_statistics.csv'))
    a = s[(s.model == 'Random') & (s.N == 1000)].sort_values('g')
    ax_d = ax.twinx()
    handles = []
    for axq, q, c, lab, leg, ticks in [
            (ax, 'H_per_N', BLUE, r'$H/N$ ($\tau^{-1}$)', '$H/N$ (left)',
             np.arange(0, 0.0201, 0.005)),
            (ax_d, 'D_per_N', GREEN, r'$D/N$', '$D/N$ (right)', np.arange(0, 0.101, 0.025))]:
        lo, hi = C.sd_band(q, a[f'{q}_mean'], a[f'{q}_sd'])
        axq.fill_between(a.g, lo, hi, color=c, alpha=0.18, lw=0)
        handles += axq.plot(a.g, a[f'{q}_mean'], color=c, lw=1.8, ls='-',
                            label=leg)
        axq.set_ylim(0, ticks[-1])
        axq.set_yticks(ticks)
        axq.set_ylabel(lab, color=c)
        axq.tick_params(axis='y', colors=c)
    for sp in ('left', 'bottom', 'top'):
        ax_d.spines[sp].set_visible(False)
    ax_d.spines['right'].set_visible(True)
    ax_d.spines['right'].set_color(GREEN)
    ax.spines['left'].set_color(BLUE)
    ax.set_xlim(0, 309)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel('$g$')
    C.outward(ax)
    ax_d.spines['right'].set_position(('outward', 4))
    ax.legend(handles=handles, loc='lower right', fontsize=8, handlelength=2.2, frameon=False)


def panel_extensive(ax_h, ax_d):
    """H and D vs N = 200-1000, mean +/- 1 SD, with least-squares lines through the means."""
    runs = pd.read_csv(os.path.join(C.DATA, 'fig2_random_extensive_runs.csv'))
    grp = runs[runs.N.between(200, 1000)].groupby(['g', 'N'])[['H', 'D']]
    m = grp.mean().reset_index()
    sd = grp.std(ddof=1).reset_index()
    for g, c in zip(G_EXT, EXT_COLORS):
        p = m[m.g == g]
        e = sd[sd.g == g]
        for ax, q in [(ax_h, 'H'), (ax_d, 'D')]:
            ax.errorbar(p.N, p[q], yerr=e[q].values, fmt='o', ms=4, color=c, mew=0, elinewidth=1.0,
                        capsize=2, zorder=3)
            k, b = np.polyfit(p.N, p[q], 1)
            n = np.array([0, 1000])
            ax.plot(n, k * n + b, color=c, lw=1.4, zorder=2, label=f'{g:g}')
    for ax in (ax_h, ax_d):
        ax.set_xlim(0, 1000 * 1.04)
        ax.set_xticks([0, 500, 1000])
        ax.set_ylim(bottom=0)
        C.outward(ax)
    ax_h.set_ylabel(r'$H$ ($\tau^{-1}$)')
    ax_d.set_ylabel(r'$D$')
    ax_h.set_xlabel('$N$')
    ax_d.set_xlabel('$N$')
    ax_d.legend(title='$g$', loc='center left', bbox_to_anchor=(1.04, 0.5), handlelength=1.4,
                labelspacing=0.3, fontsize=8, title_fontsize=8.5, borderaxespad=0)


style.apply()
mpl.rcParams.update(RC)
# the letters are placed from a draw at this dpi
fig = plt.figure(figsize=SIZE, dpi=200, layout='constrained')
fig.get_layout_engine().set(rect=(0, 0, 1, 0.94), w_pad=0.04)
gs = fig.add_gridspec(2, 3, width_ratios=[1.5, 1, 1])
ax_a = fig.add_subplot(gs[:, 0])
ax_b = fig.add_subplot(gs[0, 1:])
ax_ch, ax_cd = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
panel_spectrum(ax_a)
panel_vs_g(ax_b)
panel_extensive(ax_ch, ax_cd)
fig.canvas.draw()
for ax, s in [(ax_a, 'A'), (ax_b, 'B'), (ax_ch, 'C')]:
    p = ax.get_position()
    fig.text(max(p.x0 - 38 / 72 / SIZE[0], 0.025), p.y1 + 6 / 72 / SIZE[1], s,
             ha='right', va='bottom', fontsize=13, weight='bold')
C.save(fig, __file__)

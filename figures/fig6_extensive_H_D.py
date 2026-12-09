"""Fig 6: lambda_1 is intensive, H and D grow in proportion to N.

Data: Supplementary Data 1 (H = N * H/N and D = N * D/N, mean and SD).
"""
import os

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import components as C
import style

GAINS = {'Random': [2, 10, 100, 300], 'DC': [2, 10, 100, 300], 'ADL': [7, 14, 20, 40]}
SHADES = {'Random': ['#5BC8FF', '#1E90FF', '#1650C8', '#0D2E73'],
          'DC': ['#FF9466', '#F2462B', '#B0102B', '#5E0C18'],
          'ADL': ['#E29CF5', '#BF4CE6', '#7A20A6', '#43115F']}
ROWS = [('lambda_1', r'$\lambda_1$ ($\tau^{-1}$)'), ('H', r'$H$ ($\tau^{-1}$)'), ('D', r'$D$')]
RC = {'axes.labelsize': 11, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 9,
      'legend.title_fontsize': 9.5, 'axes.titlesize': 11, 'axes.linewidth': 1.0,
      'xtick.major.width': 1.0, 'ytick.major.width': 1.0}


def column(axs, d, m):
    n_max = d.N.max()
    for ax, (q, lab) in zip(axs, ROWS):
        for g, c in zip(GAINS[m], SHADES[m]):
            x = d[d.g == g].sort_values('N')
            mean, sd = x[f'{q}_mean'], x[f'{q}_sd']
            lo, hi = C.sd_band(q, mean, sd)
            ax.errorbar(x.N, mean, yerr=[mean - lo, hi - mean], color=c, lw=1.9, elinewidth=0.7,
                        capsize=1.4, capthick=0.7, marker='o', ms=4.5, label=f'{g:g}')
        ax.axhline(0, color='0.25', lw=0.8, zorder=0)
        ax.set_xlim(0, n_max * 1.05)
        ax.set_xticks([0, n_max // 2, n_max])
        ax.set_ylabel(lab)
    axs[-1].set_xlabel('$N$')
    for ax in axs[:-1]:
        ax.tick_params(labelbottom=False)
    axs[0].set_title(style.MODEL_NAMES[m], loc='center', pad=44)
    axs[0].legend(title='$g$', loc='lower center', bbox_to_anchor=(0.5, 1.13), ncol=4,
                  handlelength=1.4, columnspacing=1.0, fontsize=8.5, borderaxespad=0)


style.apply()
mpl.rcParams.update(RC)
s = pd.read_csv(os.path.join(C.DATA, 'supplementary_data1_point_statistics.csv'))
for q in ('H', 'D'):
    for k in ('mean', 'sd'):
        s[f'{q}_{k}'] = s.N * s[f'{q}_per_N_{k}']
fig, axes = plt.subplots(3, 3, figsize=(style.WIDTH_2COL, 5.4), layout='constrained')
for j, m in enumerate(style.MODEL_ORDER):
    column(axes[:, j], s[s.model == m], m)
for ax, s_ in zip(axes[:, 0], 'ABC'):
    C.letter(ax, s_, x=-0.22, fontsize=12)
C.save(fig, __file__)

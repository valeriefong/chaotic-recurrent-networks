"""Fig S3: ADL, fraction of all 20 networks that are chaotic (lambda_1 > 0) against N.

Data from data/figS3_adl_chaotic_fraction.csv.
"""
import os

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import components as C
import style

GAINS = [10, 20, 40]
COLORS = ['#c77ddb', '#9C3FB5', '#5e1a78']
RC = {'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
      'axes.titlesize': 11}

style.apply()
mpl.rcParams.update(RC)
cf = pd.read_csv(os.path.join(C.DATA, 'figS3_adl_chaotic_fraction.csv'))
fig, ax = plt.subplots(figsize=(style.WIDTH_1COL, 2.4), layout='constrained')
for g, c in zip(GAINS, COLORS):
    p = cf[cf.g == g].sort_values('N')
    ax.plot(p.N, p.chaotic_fraction, '-o', color=c, ms=3.5, lw=1.4, mew=0, label=f'{g:g}')
ax.set_xlim(0, 2100)
ax.set_xticks([0, 500, 1000, 1500, 2000])
ax.set_xlabel('$N$')
ax.set_ylim(-0.03, 1.05)
ax.set_yticks([0, 0.5, 1])
ax.set_ylabel('fraction chaotic')
ax.set_title(style.MODEL_NAMES['ADL'])
ax.legend(title='$g$', loc='lower right', handlelength=1.3, labelspacing=0.25,
          title_fontsize=8.5, frameon=False)
C.outward(ax)
C.save(fig, __file__)

"""Helpers shared by several figures: data and output paths, axes, panel letters, SD bands."""
import os

import numpy as np
from matplotlib.transforms import offset_copy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data')


def save(fig, script):
    """Write figures/out/<script name>.pdf."""
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    path = os.path.join(HERE, 'out', os.path.basename(script).replace('.py', '.pdf'))
    fig.savefig(path, metadata={'CreationDate': None})   # same bytes on every run
    print('wrote', path)


def outward(ax, pts=4):
    for s in ('left', 'bottom'):
        ax.spines[s].set_position(('outward', pts))


def letter(ax, s, x=0, dx_pt=0, fontsize=13):
    """Bold panel letter at (x, 1) in axes units, dx_pt points further left."""
    tr = offset_copy(ax.transAxes, fig=ax.figure, x=-dx_pt, units='points')
    ax.text(x, 1, s, transform=tr, ha='right', va='bottom', fontsize=fontsize, weight='bold')


def sd_band(q, mean, sd):
    """Mean +/- 1 SD across networks; the lower edge is clipped at 0 except for lambda_1."""
    lo, hi = np.asarray(mean) - np.asarray(sd), np.asarray(mean) + np.asarray(sd)
    if q != 'lambda_1':
        lo = np.maximum(lo, 0.0)
    return lo, hi

"""Figure style: Arial with math in Arial, editable PDF text, one color per model."""
import matplotlib as mpl

mpl.use('agg')   # files only: a screen backend can change the figure dpi

MODEL_COLORS = {'Random': '#0047AB', 'DC': '#C41E3A', 'ADL': '#B04CC8'}
MODEL_ORDER = ['Random', 'DC', 'ADL']
MODEL_NAMES = {'Random': 'Random', 'DC': 'Dynamically critical', 'ADL': 'Activity-dependent leak'}
WIDTH_1COL = 3.5
WIDTH_2COL = 7.2


def apply():
    mpl.rcParams.update({
        'font.family': 'Arial', 'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10.5, 'legend.fontsize': 8.5,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.linewidth': 0.8,
        'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.major.size': 3.5,
        'ytick.major.size': 3.5, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5,
        'axes.labelpad': 3, 'axes.titlepad': 6, 'axes.titleweight': 'bold',
        'axes.titlecolor': 'black', 'lines.linewidth': 1.2,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    })

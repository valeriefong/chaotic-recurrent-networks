"""Simulation settings of Table S1: gain grids, step rule, run lengths, and the ADL silence rule."""
import numpy as np
import torch
from rnn_lyapunov.models import ADL, DC, Random
from rnn_lyapunov.lyapunov import spectrum, summary

GAINS = [float(g) for g in [
    0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3,
    1.35, 1.4, 1.45, 1.5, 1.6, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0,
    7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300]]
GAINS_ADL = [g for g in GAINS if g <= 120]
SIZES = [20, 50, 100, 200, 500, 1000]
GAINS_N2000 = {'Random': [1.05, 1.25, 1.5, 2.0, 3.0, 10.0, 20.0, 40.0, 100.0, 300.0],
               'DC': [1.05, 1.25, 1.5, 2.0, 3.0, 10.0, 20.0, 40.0, 100.0, 300.0],
               'ADL': [2.5, 3.0, 3.5, 4.0, 5.0, 7.0, 10.0, 12.0, 14.0, 20.0, 30.0, 40.0]}
SEEDS = range(20)
T_ONS = {'Random': 1.0, 'DC': 1.0, 'ADL': 0.1}
MODELS = {'Random': Random, 'DC': DC, 'ADL': ADL}


def dt_for(g):
    return 0.01 if g < 80 else 0.005


def is_silent(lam, x):
    """An ADL run is silent if no unit is active at the end or most exponents are zero."""
    return bool(np.max(np.asarray(x)) < 1e-6 or np.mean(np.abs(lam) < 1e-3) >= 0.9)


def run_point(model, N, g, seed):
    """Summary of one run with the production settings, plus the spectrum and a silent flag."""
    torch.set_num_threads(1)
    lam, x = spectrum(MODELS[model](N, g, seed), dt_for(g), T_ONS[model],
                      T_transient=500.0, T_warmup=100.0, T_sim=1000.0,
                      seed_IC=42, seed_ONS=42, return_state=True)
    out = summary(lam)
    silent = model == 'ADL' and is_silent(lam, x)
    if silent:
        out.update(lambda_1=0.0, H=0.0, n_pos=0, D=float(N))
    return {**out, 'silent': silent, 'spectrum': lam}

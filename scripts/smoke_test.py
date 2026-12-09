"""Compute the Lyapunov spectrum of each model at N = 100 and print lambda_1, H/N, D/N.
Run lengths are far shorter than the paper's (Table S1 settings are in rnn_lyapunov/config.py)."""
import sys
import time
import numpy as np
import torch
from rnn_lyapunov import config
from rnn_lyapunov.lyapunov import spectrum, summary

torch.set_num_threads(1)
N = 100
gains = {'Random': 3.0, 'DC': 3.0, 'ADL': 10.0}  # chaotic gains at large N; at N = 100 some ADL networks are not chaotic
start = time.time()
ok = True
print(f'{"model":8s} {"seed":>4s} {"lambda_1":>9s} {"H/N":>7s} {"D/N":>7s}')
for name, g in gains.items():
    for seed in (0, 1):
        model = config.MODELS[name](N, g, seed)
        lam = spectrum(model, config.dt_for(g), config.T_ONS[name],
                       T_transient=50.0, T_warmup=10.0, T_sim=100.0)
        s = summary(lam)
        print(f'{name:8s} {seed:4d} {s["lambda_1"]:9.4f} {s["H"] / N:7.4f} {s["D"] / N:7.4f}')
        ok = ok and bool(np.all(np.isfinite(lam)))
print(f'{time.time() - start:.1f} s')
if not ok:
    print('FAILED: non-finite exponents')
    sys.exit(1)

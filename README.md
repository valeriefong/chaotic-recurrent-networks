# Connectivity and stabilization mechanisms shape high-dimensional chaos in recurrent neural networks

Code and data for the paper of the same title: full Lyapunov spectra of three recurrent network models, computed in PyTorch.

[![tests](https://github.com/valeriefong/chaotic-recurrent-networks/actions/workflows/tests.yml/badge.svg)](https://github.com/valeriefong/chaotic-recurrent-networks/actions/workflows/tests.yml)

![Figure 1](figures/fig1_preview.png)

*Figure 1. (A) A Random network ($N = 1000$) at $g = 0.9$, 2 and 5. (B) The three models at $N = 1000$ ($g = 2$ for Random and Dynamically critical, $g = 7$ for Activity-dependent leak): connections among a few units, eigenvalues of the connectivity, and example activity.*

## What the code does

- Builds three network models: Random, Dynamically critical (DC) and Activity-dependent leak (ADL) (`src/rnn_lyapunov/models.py`).
- Computes the full Lyapunov spectrum by the QR method, with RK4 for the state and the tangent vectors (`src/rnn_lyapunov/lyapunov.py`).
- Reports the largest exponent $\lambda_1$, the entropy rate $H$, the Kaplan-Yorke dimension $D$ and the number of positive exponents.
- Holds the simulation settings of Table S1 (`src/rnn_lyapunov/config.py`).
- Redraws the nine figures of the paper from the data in `data/`.

## Install

Python 3.11 or later; runs on CPU.

```bash
git clone https://github.com/valeriefong/chaotic-recurrent-networks.git
cd chaotic-recurrent-networks
pip install -e .
```

To match the paper's environment, first run `pip install -r requirements.txt`. On Linux, install the CPU build of PyTorch before that: `pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu`. For the tests, install with `pip install -e ".[dev]"` and run `pytest`. The reference test compares exactly against spectra made with PyTorch 2.12.0 on macOS (arm64) and is skipped for any other `torch.__version__` string (the Linux CPU wheel reports `2.12.0+cpu`).

## Smoke test

```bash
python scripts/smoke_test.py
```

This computes the spectra of two networks per model at $N = 100$ with short runs and prints $\lambda_1$, $H/N$ and $D/N$. It takes about 25 s on a laptop.

One run with the paper's settings (about 30 s):

```python
from rnn_lyapunov import config
out = config.run_point('DC', N=100, g=3.0, seed=0)
print(out['lambda_1'], out['H'], out['D'])
```

## Redraw the figures

```bash
python figures/make_all.py           # all nine
python figures/make_all.py fig2 figS1
```

PDFs are written to `figures/out/`. With the versions in `requirements.txt` and the Arial font installed, they look the same as the committed PDFs (no pixel differs at 150 dpi).

| Figure | Script | Data |
|---|---|---|
| 1 | `fig1_chaos_and_architectures.py` | `fig1_simulations.npz` |
| 2 | `fig2_random_baseline.py` | `fig2_random_spectra.npz`, `fig2_random_extensive_runs.csv`, Supplementary Data 1 |
| 3 | `fig3_transition_shape.py` | `fig3_per_network.csv` |
| 4 | `fig4_matched_lambda1.py` | `fig4_mean_spectra.npz`, `fig4_mean_spectra.json`, Supplementary Data 1 |
| 5 | `fig5_what_gain_does.py` | Supplementary Data 1 |
| 6 | `fig6_extensive_H_D.py` | Supplementary Data 1 |
| S1 | `figS1_dc_construction.py` | `figS1_dc_weight_norms.csv` |
| S2 | `figS2_reading_H_and_D.py` | `fig2_random_spectra.npz` |
| S3 | `figS3_adl_chaotic_fraction.py` | `figS3_adl_chaotic_fraction.csv` |

Figs 1 and S1 also build networks with `rnn_lyapunov` to plot their eigenvalues.

## Repository layout

```
src/rnn_lyapunov/   models.py, lyapunov.py, config.py
scripts/            smoke_test.py
figures/            one script per figure, make_all.py, out/ (PDFs)
data/               Supplementary Data 1 and the tables behind the figures
tests/              pytest suite; tests/data/reference.npz
```

## Method in brief

Full details are in the Methods of the paper. Time is in units of $\tau = 1$.

Random network, with $W_{ij} \sim \mathcal{N}(0, 1/N)$ and $W_{ii} = 0$:

```math
\tau \frac{dx}{dt} = -x + g W \tanh(x)
```

DC network: the same dynamics with $\tilde{W}$ in place of $W$. The complex-conjugate pairs of eigenvalues of $W$ with the largest real parts (about 30% of the eigenvalues) are moved to $\mathrm{Re}\,\lambda = 1 - \varepsilon$ ($\varepsilon = 0.01$), keeping their imaginary parts and eigenvectors; any other eigenvalue with $\mathrm{Re}\,\lambda \ge 1$ is moved to 0.9.

```math
\tau \frac{dx}{dt} = -x + g \tilde{W} \tanh(x)
```

ADL network, with $W_{ij} \sim \mathcal{N}(0, 1/N)$ including the diagonal (self-connections kept), $\mu = -40$ and $\alpha = 20$ (Fang et al., 2026):

```math
\tau \frac{dx}{dt} = -l(x)\, x + \hat{W}\, \mathrm{ReLU}(x), \qquad l(x) = \frac{\alpha}{N} \sum_j \mathrm{ReLU}(x_j), \qquad \hat{W} = \frac{\mu}{N} \mathbf{1}\mathbf{1}^\top + g W
```

The spectrum is computed by the QR method (Shimada & Nagashima, 1979; Benettin et al., 1980). The state and $N$ tangent vectors are integrated with RK4, and the tangent vectors are advanced by the exact derivative of each RK4 step. Every $T_\mathrm{ONS}$ the tangent vectors are re-orthonormalized by a QR decomposition, and $\lambda_i$ is the time average of $\log \lvert R_{ii} \rvert$. $H$ is the sum of the positive exponents (the Kolmogorov-Sinai entropy rate, by Pesin's identity) and $D$ is the Kaplan-Yorke dimension. The solver in this release reproduces exactly the spectra of the version used for the paper (`tests/test_reference.py`; the test runs only with PyTorch 2.12.0 as reported on macOS arm64 (see Install)).

## Simulation settings

The settings of Table S1 (gain grids, sizes, seeds, step size, run lengths, $T_\mathrm{ONS}$ and the rule for silent ADL runs) are in `src/rnn_lyapunov/config.py`, and `config.run_point` runs one network with them. `spectrum` has no defaults for the step size and $T_\mathrm{ONS}$.

## Data dictionary: Supplementary Data 1

`data/supplementary_data1_point_statistics.csv` has one row per model, $N$ and $g$, with statistics over 20 networks (connectivity seeds 0-19).

| Column | Meaning |
|---|---|
| `model` | `Random`, `DC` or `ADL` |
| `N` | number of units |
| `g` | gain (dimensionless) |
| `n_networks` | number of networks run (20) |
| `n_active` | number of networks still active at the end of the run |
| `n_silent` | number of silent ADL networks (no unit with ReLU(x) of at least 1e-6 at the end, or at least 90% of the $\lvert\lambda_i\rvert$ below 1e-3); 0 for Random and DC |
| `n_chaotic` | number of networks with $\lambda_1 > 0$ |
| `n_in_average` | number of networks in the statistics (20 or 0) |
| `averaged` | `False` means the statistics are blank: an ADL point where not all 20 networks are active |

Each of four quantities has ten statistic columns, named `<quantity>_<statistic>`:

| Quantity | Unit |
|---|---|
| `lambda_1` (largest exponent) | $1/\tau$ |
| `H_per_N` (entropy rate per unit, $H/N$) | nats/$\tau$ per unit |
| `D_per_N` (Kaplan-Yorke dimension per unit, $D/N$) | dimensionless |
| `n_pos_per_N` (fraction of positive exponents) | dimensionless |

Statistics: `mean`, `median`, `q25`, `q75`, `min`, `max`, `sd`, `se`, `ci95_lo`, `ci95_hi`.

Totals are $H = N \cdot (H/N)$ and $D = N \cdot (D/N)$, since $N$ is fixed within a row.

The other files in `data/` are used only by the figures (see the figure table above).

## Compute requirements

Redrawing the figures does not need the full grid. The 21,200 reported runs of the current dataset took about 43,300 core-hours, one CPU thread per run. Median time per run:

| $N$ | Median time per run |
|---|---|
| 200 or less | under 0.1 h |
| 500 | about 1 h |
| 1000 | about 8-10 h |
| 2000 | about 14-16 h |

## Citation

<!-- The manuscript is in preparation. Until it is published, please cite this repository (see `CITATION.cff`); a Zenodo DOI will be added with the first release. -->

If you use this code or data, please cite this repository (see `CITATION.cff`): https://github.com/valeriefong/chaotic-recurrent-networks.

## Acknowledgements

The method and the reference results for the Random network follow Engelken, Wolf & Abbott (2023). The ADL model follows Fang, Lindsey, Abbott, Aronov & Chettih (2026), run without input.

## References

- Benettin G, Galgani L, Giorgilli A, Strelcyn JM (1980). Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. Part 1: Theory. *Meccanica* 15, 9-20. https://doi.org/10.1007/BF02128236
- Benettin G, Galgani L, Giorgilli A, Strelcyn JM (1980). Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. Part 2: Numerical application. *Meccanica* 15, 21-30. https://doi.org/10.1007/BF02128237
- Engelken R, Wolf F, Abbott LF (2023). Lyapunov spectra of chaotic recurrent neural networks. *Physical Review Research* 5, 043044. https://doi.org/10.1103/PhysRevResearch.5.043044
- Fang C, Lindsey JW, Abbott LF, Aronov D, Chettih SN (2026). Barcode activity in a recurrent network model of the hippocampus enables efficient memory binding. *eLife* 14, e103512. https://doi.org/10.7554/eLife.103512
- Shimada I, Nagashima T (1979). A numerical approach to ergodic problem of dissipative dynamical systems. *Progress of Theoretical Physics* 61, 1605-1616. https://doi.org/10.1143/PTP.61.1605

## License

MIT (see `LICENSE`).

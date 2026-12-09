"""Random, dynamically critical (DC) and activity-dependent leak (ADL) networks, with tau = 1.

Each model has the vector field f(x) and its closed-form Jacobian J(x) = df/dx.
"""
import numpy as np
import torch


def random_W(N, seed):
    """Gaussian weights with variance 1/N and no self-connections (multiply by g)."""
    W = np.random.RandomState(seed).randn(N, N) / np.sqrt(N)
    np.fill_diagonal(W, 0.0)
    return W


def _dc_draw(N, seed):
    # Written differently from random_W on purpose: the rounding must match the paper's code.
    W = 1 / np.sqrt(N) * np.random.RandomState(seed).randn(N, N)
    np.fill_diagonal(W, 0.0)
    return W


def _shift(W, pick, fraction, eps):
    # Move the picked conjugate pairs to Re = 1 - eps, keeping their frequencies;
    # any other Re >= 1 goes to 1 - 10 eps.
    lam, V = np.linalg.eig(W)
    orig = lam.copy()
    upper = np.where(np.imag(lam) > 1e-10)[0]  # one eigenvalue per conjugate pair
    for i in pick(lam, upper, max(1, round(fraction * len(W) / 2))):
        partner = np.argmin(np.abs(lam - np.conj(orig[i])))
        lam[i] = (1 - eps) + 1j * np.imag(orig[i])
        lam[partner] = (1 - eps) - 1j * np.imag(orig[i])
    unstable = np.real(lam) >= 1
    lam[unstable] = (1 - 10 * eps) + 1j * np.imag(lam[unstable])
    return np.real(V @ np.diag(lam) @ np.linalg.inv(V))


def _top(lam, upper, k):
    return upper[np.argsort(-np.real(lam[upper]))][:k]


def dc_W(N, seed, fraction=0.30, eps=0.01):
    """DC weights at g = 1: the pairs with the largest real part are made near-critical."""
    return _shift(_dc_draw(N, seed), _top, fraction, eps)


def dc_random_selection_W(N, seed, fraction=0.30, eps=0.01):
    """As dc_W, but the near-critical pairs are chosen at random."""
    rng = np.random.RandomState(seed + 1_000_000)
    pick = lambda lam, upper, k: rng.choice(upper, size=min(k, len(upper)), replace=False)
    return _shift(_dc_draw(N, seed), pick, fraction, eps)


def dc_zeroed_diagonal_W(N, seed, fraction=0.30, eps=0.01):
    """As dc_W, with the diagonal that the eigenvalue shift brings back set to zero."""
    W = dc_W(N, seed, fraction, eps)
    np.fill_diagonal(W, 0.0)
    return W


class Random:
    """dx/dt = -x + W tanh(x), W_ij ~ N(0, g^2/N), W_ii = 0."""
    def __init__(self, N, g, seed):
        self.N = N
        # g goes in before the float32 cast here, after it in DC, to match the paper's rounding
        self.W = torch.tensor(g * random_W(N, seed), dtype=torch.float32)

    def f(self, x):
        return -x + self.W @ torch.tanh(x)

    def J(self, x):
        return self.W * (1.0 / torch.cosh(x) ** 2) - torch.eye(self.N, dtype=x.dtype)


class DC(Random):
    """Random dynamics with W = g * dc_W."""
    def __init__(self, N, g, seed, fraction=0.30, eps=0.01):
        self.N = N
        self.W = g * torch.tensor(dc_W(N, seed, fraction, eps), dtype=torch.float32)


class ADL:
    """dx/dt = -(alpha/N) sum(relu(x)) x + W relu(x), W_ij ~ N(mu/N, g^2/N), self-connections kept
    (Fang et al. 2026, eLife 14:e103512)."""
    def __init__(self, N, g, seed, mu=-40.0, alpha=20.0):
        self.N, self.alpha = N, alpha
        W = mu / N + g / np.sqrt(N) * np.random.RandomState(seed).randn(N, N)
        self.W = torch.tensor(W, dtype=torch.float32)

    def f(self, x):
        leak = self.alpha / self.N * torch.sum(torch.relu(x))
        return -leak * x + self.W @ torch.relu(x)

    def J(self, x):
        H = (x > 0).to(x.dtype)
        leak = self.alpha / self.N * torch.sum(torch.relu(x))
        return (self.W * H - self.alpha / self.N * torch.outer(x, H)
                - leak * torch.eye(self.N, dtype=x.dtype))

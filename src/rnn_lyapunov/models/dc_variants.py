import numpy as np
import torch
from rnn_lyapunov.models.base import RNN
from rnn_lyapunov.models.dynamically_critical import DynamicallyCriticalRNN

# The random selection draws from its own stream, so W's own draw (RandomState(seed_net)) is the same
# as in production DC for the same seed_net
SELECT_SEED_OFFSET = 1_000_000


class DCRandomSelectionRNN(DynamicallyCriticalRNN):
    '''
    Dynamically critical model where the near-critical modes are chosen at RANDOM. Used only for the Fig S1 construction comparison.

    Recipe: identical to the DynamicallyCriticalRNN except for which modes are shifted.
    Draw W, zero its diagonal, then move the same number of complex-conjugate pairs (30% of eigenvalues) to
    Re = 1 - shift, keeping their imaginary parts -- but the pairs are chosen uniformly at random among all
    complex pairs (RandomState(seed_net + 1_000_000)), not as the pairs with the largest real part.
    Rebuild W from the shifted eigenvalues; the diagonal it brings back is KEPT, as in production.

    Effect on the spectrum: the gap between the near-critical band and the untouched eigenvalues is filled
    in (production moves the top of the bulk, leaving an empty strip below 0.99). Because the moved
    eigenvalues come from anywhere in the bulk, W is perturbed much more: the rebuilt diagonal is larger and
    uneven (mean ~ +0.29, SD ~ 0.32 at gain 1, vs ~ +0.12, SD ~ 0.05-0.09 in production).

    Dynamics and the analytic Jacobians (jacobian, flow_jacobian) are inherited unchanged from
    DynamicallyCriticalRNN.
    '''
    def __init__(self, N:int, g:float, tau:float = 1.0, seed_net:int = 42, critical_modes:int = 1, shift:float = 0.01,
                 critical_modes_fraction:float = None):
        # Same conventions as DynamicallyCriticalRNN (see its docstring for the two ways to set the count)
        RNN.__init__(self, N)
        if critical_modes_fraction is not None:
            if critical_modes != 1:
                raise ValueError('pass either critical_modes (pairs) or critical_modes_fraction '
                                 '(fraction of eigenvalues), not both')
            critical_modes = max(1, round(critical_modes_fraction * N / 2))
        self.g = g
        self.tau = tau
        self.critical_modes = critical_modes
        self.critical_modes_fraction = critical_modes_fraction
        self.shift = shift

        rng = np.random.RandomState(seed_net)
        W = 1 / np.sqrt(N) * rng.randn(N, N)
        W = W - np.diag(np.diag(W))  # Remove self-connections W_ii before the shift, as in production

        eigenvalues, eigenvectors = np.linalg.eig(W)
        orig_eigenvalues = eigenvalues.copy()
        pos_imag_idx = np.where(np.imag(eigenvalues) > 1e-10)[0]  # one representative per conjugate pair

        # THE ONE CHANGE FROM PRODUCTION: choose the pairs at random instead of by largest real part
        select_rng = np.random.RandomState(seed_net + SELECT_SEED_OFFSET)
        selected = select_rng.choice(pos_imag_idx, size=min(critical_modes, len(pos_imag_idx)), replace=False)
        self.critical_fraction_actual = 2 * len(selected) / N

        for idx in selected:
            partner = np.argmin(np.abs(eigenvalues - np.conj(orig_eigenvalues[idx])))
            eigenvalues[idx] = (1 - shift) + 1j * np.imag(orig_eigenvalues[idx])
            eigenvalues[partner] = (1 - shift) - 1j * np.imag(orig_eigenvalues[idx])

        # Pull back any other eigenvalue that still exceeds the critical threshold, as in production
        unstable = np.real(eigenvalues) >= 1
        eigenvalues[unstable] = (1 - 10 * shift) + 1j * np.imag(eigenvalues[unstable])

        W_shifted = eigenvectors @ np.diag(eigenvalues) @ np.linalg.inv(eigenvectors)
        self.W = self.g * torch.tensor(np.real(W_shifted), dtype=torch.float32)


class DCZeroedDiagonalRNN(DynamicallyCriticalRNN):
    '''
    Dynamically critical model with NO self-connections (autapses) in the final W. Used only for the Fig S1 construction comparison.

    Recipe: build exactly the DynamicallyCriticalRNN W (draw W, zero its diagonal,
    move the top 30% of eigenvalues by real part to Re = 1 - shift, rebuild W from the shifted
    eigenvalues), then zero the diagonal of that final W a second time.

    Why a second zeroing: production zeroes the diagonal BEFORE the eigenvalue shift, and rebuilding
    W = V diag(lambda) V^-1 brings a diagonal back (trace(W) = sum of eigenvalues, so diag(W) ~ +0.12 at
    gain 1). Zeroing it again removes the autapses but moves the eigenvalues: the near-critical band no
    longer sits at Re = 0.99 (median max Re ~ 0.89 at N = 20 up to ~ 0.96 at N = 2000, gain 1, and a few
    networks end with an eigenvalue slightly above 1). The band is reported wherever it lands.

    Off-diagonal entries are exactly equal to DynamicallyCriticalRNN for the same seed_net; only the diagonal differs.
    Dynamics and the analytic Jacobians (jacobian, flow_jacobian) are inherited unchanged from
    DynamicallyCriticalRNN.
    '''
    def __init__(self, N:int, g:float, tau:float = 1.0, seed_net:int = 42, critical_modes:int = 1, shift:float = 0.01,
                 critical_modes_fraction:float = None):
        super().__init__(N, g, tau=tau, seed_net=seed_net, critical_modes=critical_modes, shift=shift,
                         critical_modes_fraction=critical_modes_fraction)
        # Record the autapses being removed (at gain 1), then zero the diagonal of the final W
        diag = torch.diagonal(self.W) / self.g if self.g != 0 else torch.diagonal(self.W)
        self.removed_diag_mean = float(diag.mean())
        self.removed_diag_sd = float(diag.std())
        self.W.fill_diagonal_(0.0)

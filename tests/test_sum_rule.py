"""Random network: Tr J = -N because W has no self-connections, so the exponents average to -1."""
import torch
from rnn_lyapunov import Random, spectrum


def test_mean_exponent_is_minus_one():
    torch.set_num_threads(1)
    lam = spectrum(Random(100, 3, 0), 0.01, 1.0, T_transient=10, T_warmup=5, T_sim=20)
    assert abs(lam.mean() + 1) < 1e-3

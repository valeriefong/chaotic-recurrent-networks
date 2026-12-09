import numpy as np
import torch
from rnn_lyapunov.models.adl import ActivityDependentLeakRNN
from rnn_lyapunov.models.dc_variants import DCRandomSelectionRNN, DCZeroedDiagonalRNN
from rnn_lyapunov.models.dynamically_critical import DynamicallyCriticalRNN


def test_adl_jacobian_matches_autodiff():
    model = ActivityDependentLeakRNN(N=50, g=10.0, seed_net=0, mu=-40.0, alpha=20.0, keep_diag=True)
    torch.manual_seed(0)
    x = torch.randn(50)
    assert torch.allclose(model.flow_jacobian(x), torch.func.jacrev(model.dynamics)(x), atol=1e-5)


def n_critical(W):
    return int(np.sum(np.abs(np.linalg.eigvals(W.numpy()).real - 0.99) < 1e-6))


def test_dc_variants_construction():
    zeroed = DCZeroedDiagonalRNN(N=200, g=1.0, seed_net=0, critical_modes_fraction=0.30)
    assert torch.all(torch.diagonal(zeroed.W) == 0)
    dc = DynamicallyCriticalRNN(N=200, g=1.0, seed_net=0, critical_modes_fraction=0.30)
    sel = DCRandomSelectionRNN(N=200, g=1.0, seed_net=0, critical_modes_fraction=0.30)
    assert n_critical(sel.W) == n_critical(dc.W)

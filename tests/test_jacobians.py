"""Closed-form Jacobians and the RK4 tangent map agree with automatic differentiation."""
import pytest
import torch
from torch.func import jacrev
from rnn_lyapunov import ADL, DC, Random
from rnn_lyapunov.lyapunov import rk4_step, rk4_tangent_step


def model_and_state(Model, g):
    model = Model(50, g, 0)
    model.W = model.W.double()
    torch.manual_seed(0)
    return model, torch.randn(50, dtype=torch.float64)


@pytest.mark.parametrize('Model, g', [(Random, 3), (DC, 3), (ADL, 10)])
def test_jacobian_matches_autodiff(Model, g):
    model, x = model_and_state(Model, g)
    assert torch.allclose(model.J(x), jacrev(model.f)(x), rtol=0, atol=1e-10)


@pytest.mark.parametrize('Model, g', [(Random, 3), (DC, 3), (ADL, 10)])
def test_rk4_tangent_matches_autodiff(Model, g):
    model, x = model_and_state(Model, g)
    Q = torch.linalg.qr(torch.randn(50, 50, dtype=torch.float64))[0]
    dt = 0.01
    x_next, Q_next = rk4_tangent_step(model, x, Q, dt)
    assert torch.equal(x_next, rk4_step(model, x, dt))
    D = jacrev(lambda y: rk4_step(model, y, dt))(x)
    assert torch.allclose(Q_next, D @ Q, rtol=0, atol=1e-10)

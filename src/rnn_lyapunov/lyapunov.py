"""Full Lyapunov spectrum by the QR method (Benettin et al. 1980; Engelken, Wolf & Abbott 2023,
Phys. Rev. Research 5, 043044), integrated with RK4 and its exact tangent map.
"""
import numpy as np
import torch


def rk4_step(model, x, dt):
    k1 = model.f(x)
    k2 = model.f(x + 0.5 * dt * k1)
    k3 = model.f(x + 0.5 * dt * k2)
    k4 = model.f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_tangent_step(model, x, Q, dt):
    """One RK4 step of x, and of the tangent vectors Q by the derivative of that step."""
    k1 = model.f(x)
    x2 = x + 0.5 * dt * k1
    k2 = model.f(x2)
    x3 = x + 0.5 * dt * k2
    k3 = model.f(x3)
    x4 = x + dt * k3
    k4 = model.f(x4)
    d1 = model.J(x) @ Q
    d2 = model.J(x2) @ (Q + 0.5 * dt * d1)
    d3 = model.J(x3) @ (Q + 0.5 * dt * d2)
    d4 = model.J(x4) @ (Q + dt * d3)
    return (x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4),
            Q + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4))


def spectrum(model, dt, T_ONS, T_transient=500.0, T_warmup=100.0, T_sim=1000.0,
             seed_IC=42, seed_ONS=42, return_state=False):
    """All N exponents, sorted descending (with the final state if return_state).
    Q is re-orthonormalized every T_ONS; log|diag R| is
    accumulated only after the state transient and the basis warm-up."""
    n_transient, n_warmup, n_sim = int(T_transient / dt), int(T_warmup / dt), int(T_sim / dt)
    n_ONS = max(1, int(T_ONS / dt))
    torch.manual_seed(seed_IC)
    x = torch.randn(model.N)
    torch.manual_seed(seed_ONS)
    Q, _ = torch.linalg.qr(torch.randn(model.N, model.N))
    log_r, t = torch.zeros(model.N), 0.0
    # One step short of the total, as in the code used for the paper
    for n in range(1, n_transient + n_warmup + n_sim):
        if n <= n_transient:
            x = rk4_step(model, x, dt)
            continue
        x, Q = rk4_tangent_step(model, x, Q, dt)
        if n % n_ONS == 0:
            Q, R = torch.linalg.qr(Q)
            if n > n_transient + n_warmup:
                log_r += torch.log(torch.abs(torch.diag(R)))
                t += n_ONS * dt
    lam = np.sort((log_r / t).numpy())[::-1]
    return (lam, x) if return_state else lam


def summary(lam):
    """Largest exponent, entropy rate H (sum of positive exponents), Kaplan-Yorke dimension D,
    and the number of positive exponents."""
    lam = np.sort(np.asarray(lam, dtype=float))[::-1]
    c = np.cumsum(lam)
    k = int(np.argmax(c < 0)) if c[-1] < 0 else len(lam)  # length of the non-negative prefix of c
    if lam[0] < 0:
        D = 0.0
    elif k == len(lam):
        D = float(k)
    else:
        D = k + c[k - 1] / abs(lam[k])
    return {'lambda_1': lam[0], 'H': lam[lam > 0].sum(), 'D': D, 'n_pos': int((lam > 0).sum())}

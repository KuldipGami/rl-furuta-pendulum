"""Exact Gaussian moment computations used by PILCO (Deisenroth & Rasmussen 2011).

Convention for every block f(x) with x ~ N(m, S):
    returns (M, V, C) with  E[f] = M,  Cov[f] = V,  Cov[x, f] = S @ C.
Keeping C (instead of Cov[x, f]) lets cross-covariances be chained through
several blocks without inverting covariance matrices:
    Cov[x, g(f(x))] = S @ C_f @ C_g.

All functions are differentiable torch code (autograd provides the policy
gradients that the original PILCO derives by hand).
"""

from __future__ import annotations

import torch


def trig_augment(m: torch.Tensor, S: torch.Tensor, i: int, keep=None):
    """Augment x ~ N(m, S) with [sin x_i, cos x_i] and optionally select dims.

    The augmented vector is concat(x, sin x_i, cos x_i) (length D + 2);
    `keep` selects a subset/ordering of its entries.
    """
    D = m.shape[0]
    mu, v = m[i], S[i, i]
    e1, e2 = torch.exp(-v / 2), torch.exp(-2 * v)
    Es, Ec = e1 * torch.sin(mu), e1 * torch.cos(mu)
    Vss = 0.5 * (1 - e2 * torch.cos(2 * mu)) - Es**2
    Vcc = 0.5 * (1 + e2 * torch.cos(2 * mu)) - Ec**2
    Vsc = 0.5 * e2 * torch.sin(2 * mu) - Es * Ec
    # Cov[x, sin x_i] = S[:, i] E[cos x_i];  Cov[x, cos x_i] = -S[:, i] E[sin x_i]  (Stein)
    e_i = torch.zeros(D, dtype=m.dtype, device=m.device)
    e_i[i] = 1.0
    Ct = torch.stack([e_i * Ec, -e_i * Es], 1)  # (D, 2)
    SC = S @ Ct
    M = torch.cat([m, torch.stack([Es, Ec])])
    Vt = torch.stack([torch.stack([Vss, Vsc]), torch.stack([Vsc, Vcc])])
    V = torch.cat([torch.cat([S, SC], 1), torch.cat([SC.T, Vt], 1)], 0)
    C = torch.cat([torch.eye(D, dtype=m.dtype, device=m.device), Ct], 1)
    if keep is not None:
        keep = torch.as_tensor(keep)
        M, V, C = M[keep], V[keep][:, keep], C[:, keep]
    return M, V, C


def sin_squash(m: torch.Tensor, S: torch.Tensor, umax: float = 1.0):
    """u = umax * sin(x) for scalar x ~ N(m, S) (m shape (1,), S shape (1, 1))."""
    mu, v = m[0], S[0, 0]
    e1 = torch.exp(-v / 2)
    M = umax * e1 * torch.sin(mu)
    V = umax**2 * 0.5 * (1 - torch.exp(-2 * v) * torch.cos(2 * mu)) - M**2
    C = umax * e1 * torch.cos(mu)
    return M.reshape(1), V.reshape(1, 1), C.reshape(1, 1)


def expected_saturating_cost(m: torch.Tensor, S: torch.Tensor, target: torch.Tensor, W: torch.Tensor):
    """E[1 - exp(-1/2 (z - t)^T W (z - t))] for z ~ N(m, S)."""
    I = torch.eye(m.shape[0], dtype=m.dtype, device=m.device)
    A = I + S @ W
    r = (m - target).unsqueeze(1)
    WiA = W @ torch.linalg.inv(A)
    quad = (r.T @ WiA @ r).squeeze()
    return 1.0 - torch.exp(-0.5 * quad) / torch.sqrt(torch.linalg.det(A))


def se_kernel_moments(
    m: torch.Tensor,
    S: torch.Tensor,
    X: torch.Tensor,
    beta: torch.Tensor,
    log_ell: torch.Tensor,
    log_sf: torch.Tensor,
    iK: torch.Tensor | None = None,
):
    """Moments of f_a(x) = sum_i beta[a, i] k_a(X_i, x), x ~ N(m, S), SE-ARD kernels.

    This is the GP predictive mean with uncertain inputs (eqs. 9-17 of
    Deisenroth & Rasmussen 2011). If `iK` (E, n, n) is given, the GP model
    variance sf^2 - tr(iK Q) is added on the diagonal (a GP); without it the
    function is deterministic (an RBF network, as used for the PILCO policy).

    Args:
        m (D,), S (D, D): input distribution.
        X (n, D): training inputs / RBF centres.  beta (E, n): weights.
        log_ell (E, D), log_sf (E,): kernel hyperparameters.
    Returns M (E,), V (E, E), C (D, E) with Cov[x, f] = S @ C.
    """
    E, D = log_ell.shape
    dtype = m.dtype
    I = torch.eye(D, dtype=dtype, device=m.device)
    nu = X - m  # (n, D)
    iL = torch.exp(-2 * log_ell)  # (E, D)  diag of Lambda^-1
    sf2 = torch.exp(2 * log_sf)  # (E,)

    # Mean and input-output covariance.
    B = S.unsqueeze(0) + torch.diag_embed(torch.exp(2 * log_ell))  # (E, D, D) = S + Lambda_a
    iBnu = torch.linalg.solve(B, nu.T.unsqueeze(0).expand(E, D, -1))  # (E, D, n)
    q_det = torch.linalg.det(S.unsqueeze(0) * iL.unsqueeze(1) + I)  # det(S Lambda^-1 + I)
    lq = -0.5 * (nu.T.unsqueeze(0) * iBnu).sum(1)  # (E, n)
    q = sf2.unsqueeze(1) * torch.exp(lq) / torch.sqrt(q_det).unsqueeze(1)  # (E, n)
    bq = beta * q
    M = bq.sum(1)  # (E,)
    C = (iBnu @ bq.unsqueeze(2)).squeeze(2).T  # (D, E): (S+Lambda)^-1 nu^T (beta*q)

    # Covariance.
    ii = nu.unsqueeze(0) * iL.unsqueeze(1)  # (E, n, D) = nu Lambda_a^-1
    k = 2 * log_sf.unsqueeze(1) - 0.5 * (ii * nu.unsqueeze(0)).sum(2)  # (E, n) log k_a(X_i, m)
    Vrows = []
    EE = [[None] * E for _ in range(E)]
    for a in range(E):
        for b in range(a, E):
            R = S * (iL[a] + iL[b]).unsqueeze(0) + I  # S (La^-1 + Lb^-1) + I
            t = 1.0 / torch.sqrt(torch.linalg.det(R))
            A = torch.linalg.solve(R, S) / 2  # R^-1 S / 2 (symmetric)
            ia, ib = ii[a], ii[b]
            maha = ((ia @ A) * ia).sum(1).unsqueeze(1) + ((ib @ A) * ib).sum(1).unsqueeze(0) \
                + 2 * (ia @ A) @ ib.T  # (n, n): (ii_a,i + ii_b,j)^T A (ii_a,i + ii_b,j)
            Lm = torch.exp(k[a].unsqueeze(1) + k[b].unsqueeze(0) + maha)
            val = t * (beta[a] @ Lm @ beta[b])
            if a == b and iK is not None:
                val = val + sf2[a] - t * (iK[a] * Lm).sum()
            EE[a][b] = val
            EE[b][a] = val
    for a in range(E):
        Vrows.append(torch.stack(EE[a]))
    V = torch.stack(Vrows) - torch.outer(M, M)
    V = 0.5 * (V + V.T)
    return M, V, C

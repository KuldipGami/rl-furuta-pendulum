"""Tests for the from-scratch PyTorch PILCO (furuta.agents.pilco).

The analytic moment blocks are checked against Monte Carlo with fixed seeds.
MC tolerances are expressed in units of the *empirical* standard error of each
estimate: for a mean, SE = std(y)/sqrt(N); for a (cross-)covariance entry,
SE = std((a - abar)(b - bbar))/sqrt(N) (the delta-method SE of the sample
covariance). A 5-sigma band gives a per-entry false-alarm rate < 1e-6 for a
correct formula, while a wrong factor / sign / missing term (all O(1) relative
errors) is detected by hundreds of SEs at N = 2e5.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from furuta.agents.pilco import (
    CostConfig,
    GPModel,
    RBFPolicy,
    ZOHController,
    expected_cost,
    obs_to_state,
    optimize_policy,
    propagate,
    rollout_cost,
    state_to_gp_input,
    state_to_policy_input,
)
from furuta.agents.pilco.moments import (
    expected_saturating_cost,
    se_kernel_moments,
    sin_squash,
    trig_augment,
)
from furuta.agents.pilco.pilco import ALPHA_IDX, COST_KEEP, G_KEEP, Z_KEEP
from furuta.envs import FurutaEnv

torch.set_num_threads(2)

DT = torch.float64
N_MC = 200_000
Z_SIG = 5.0


# ----------------------------------------------------------------- helpers
def t(x):
    return torch.as_tensor(x, dtype=DT)


def gen(seed):
    return torch.Generator().manual_seed(seed)


def mvn(m, S, n, seed):
    L = torch.linalg.cholesky(S + 1e-300 * torch.eye(len(m), dtype=DT))
    return m + torch.randn(n, len(m), generator=gen(seed), dtype=DT) @ L.T


def assert_mc_mean(Y, M, atol=1e-12, z=Z_SIG):
    """Y (N, k) samples; M (k,) analytic mean. Returns max |err|/SE."""
    n = Y.shape[0]
    err = (Y.mean(0) - M).abs()
    se = Y.std(0) / math.sqrt(n)
    assert torch.all(err <= z * se + atol), f"mean err {err} > {z} SE {se}"
    return float((err / (se + 1e-300)).max())


def assert_mc_cov(A, B, Cov, atol=1e-12, z=Z_SIG):
    """Sample Cov[A, B] vs analytic Cov (p, q), with per-entry empirical SE."""
    n = A.shape[0]
    prod = (A - A.mean(0)).unsqueeze(2) * (B - B.mean(0)).unsqueeze(1)
    est = prod.mean(0)
    se = prod.std(0) / math.sqrt(n)
    err = (est - Cov).abs()
    assert torch.all(err <= z * se + atol), f"cov err\n{err}\n> {z} SE\n{se}"
    return float((err / (se + atol)).max())


def rbf_eval(x, X, beta, log_ell, log_sf):
    """Independent implementation of f_a(x) = sum_i beta_ai sf_a^2 exp(-|x-X_i|^2_La / 2)."""
    out = []
    for a in range(beta.shape[0]):
        d = (x.unsqueeze(1) - X.unsqueeze(0)) / torch.exp(log_ell[a])
        out.append(torch.exp(2 * log_sf[a]) * torch.exp(-0.5 * d.pow(2).sum(-1)) @ beta[a])
    return torch.stack(out, 1)


def gp_sample_latent(gp, x, seed, chunk=20_000):
    """f(x) ~ N(mean(x), var(x)) per output (latent posterior, independent outputs)."""
    g = gen(seed)
    out = []
    for i in range(0, x.shape[0], chunk):
        mu, var = gp.predict(x[i:i + chunk])
        out.append(mu + var.clamp(min=0).sqrt() * torch.randn(mu.shape, generator=g, dtype=DT))
    return torch.cat(out)


def make_gp(D, E, n, seed, ell=None, sf=None, sn=0.05):
    """GP with hand-set hyperparameters and random data (no fitting)."""
    g = gen(seed)
    X = 2.0 * torch.randn(n, D, generator=g, dtype=DT)
    Y = torch.stack([torch.sin(X[:, 0] + a) + 0.5 * torch.cos(X[:, -1] * (a + 1)) for a in range(E)], 1)
    gp = GPModel(D, E)
    gp.log_ell = torch.log(t(ell) if ell is not None else torch.ones(E, D, dtype=DT))
    gp.log_sf = torch.log(t(sf) if sf is not None else torch.ones(E, dtype=DT))
    gp.log_sn = torch.full((E,), math.log(sn), dtype=DT)
    gp.set_data(X, Y)
    return gp


def toy_dynamics(G):
    """Pendulum-like deltas for GP input g = [th, thd, ald, u, sin a, cos a]."""
    th, thd, ald, u, sa, ca = G.unbind(1)
    return torch.stack([
        0.1 * thd + 0.02 * u,
        0.1 * ald + 0.01 * sa,
        0.6 * u - 0.05 * thd,
        0.1 * (8.0 * sa - 2.0 * u * ca) - 0.02 * ald,
    ], 1)


def toy_inputs(n, seed):
    g = gen(seed)
    U = torch.rand(n, 5, generator=g, dtype=DT) * 2 - 1
    th, thd, ald, u = U[:, 0], 2 * U[:, 1], 3 * U[:, 2], U[:, 3]
    a = math.pi * U[:, 4]
    return torch.stack([th, thd, ald, u, torch.sin(a), torch.cos(a)], 1)


@pytest.fixture(scope="module")
def toy_gp():
    G = toy_inputs(80, seed=1)
    Y = toy_dynamics(G) + 1e-3 * torch.randn(80, 4, generator=gen(2), dtype=DT)
    gp = GPModel(6, 4)
    gp.fit(G, Y, iters=150, lr=0.05)
    return gp


@pytest.fixture(scope="module")
def tiny_gp(toy_gp):
    gp = GPModel(6, 4)
    gp.log_ell, gp.log_sf, gp.log_sn = toy_gp.log_ell, toy_gp.log_sf, toy_gp.log_sn
    gp.set_data(toy_gp.X[:20], toy_gp.Y[:20])
    return gp


def policy_inputs(s):
    return torch.stack([s[:, 0], s[:, 2], s[:, 3], torch.sin(s[:, 1]), torch.cos(s[:, 1])], 1)


# --------------------------------------------------------- 1. trig_augment
TRIG_CASES = [
    # (m, S, i)
    ([0.3, 1.0, -0.5], np.diag([0.1, 0.2, 0.05]), 1),
    ([0.0, math.pi, 0.4, -1.0], None, 1),  # correlated S (built below)
    ([2.0, -0.7], [[0.5, 0.3], [0.3, 4.0]], 1),  # large variance on the angle
    ([-1.2, 0.5, 3.0], [[3.0, -0.5, 0.2], [-0.5, 1.0, 0.1], [0.2, 0.1, 0.3]], 0),
]


def _case_S(S, D, seed):
    if S is not None:
        return t(S)
    A = torch.randn(D, D, generator=gen(seed), dtype=DT)
    return 0.3 * A @ A.T + 0.05 * torch.eye(D, dtype=DT)


@pytest.mark.parametrize("k", range(len(TRIG_CASES)))
def test_trig_augment_vs_mc(k):
    m, S, i = TRIG_CASES[k]
    m = t(m)
    D = len(m)
    S = _case_S(S, D, seed=10 + k)
    M, V, C = trig_augment(m, S, i)
    x = mvn(m, S, N_MC, seed=100 + k)
    aug = torch.cat([x, torch.sin(x[:, i:i + 1]), torch.cos(x[:, i:i + 1])], 1)
    assert_mc_mean(aug, M)
    assert_mc_cov(aug, aug, V)
    assert_mc_cov(x, aug, S @ C)
    # Exact identities: V's x-block is S, its cross block is S @ C, V symmetric PSD.
    torch.testing.assert_close(V[:D, :D], S)
    torch.testing.assert_close(V[:D], S @ C)
    torch.testing.assert_close(V, V.T)
    assert torch.linalg.eigvalsh(V).min() > -1e-10


def test_trig_augment_keep_selection_and_order():
    m = t([0.2, 2.5, -0.3, 1.1])
    S = _case_S(None, 4, seed=3)
    M, V, C = trig_augment(m, S, 1)
    keep = [5, 0, 4, 2]
    Mk, Vk, Ck = trig_augment(m, S, 1, keep)
    torch.testing.assert_close(Mk, M[keep])
    torch.testing.assert_close(Vk, V[keep][:, keep])
    torch.testing.assert_close(Ck, C[:, keep])
    # Entry order matches the semantic layout.
    assert Mk[0] == pytest.approx(math.exp(-S[1, 1] / 2) * math.cos(2.5))
    assert Mk[1] == m[0] and Mk[3] == m[2]


def test_trig_augment_deterministic_limit():
    m = t([0.4, -2.0, 1.0])
    M, V, _ = trig_augment(m, torch.zeros(3, 3, dtype=DT), 1)
    torch.testing.assert_close(M, t([0.4, -2.0, 1.0, math.sin(-2.0), math.cos(-2.0)]))
    assert V.abs().max() < 1e-12


# ------------------------------------------------------------ 2. sin_squash
@pytest.mark.parametrize("mu,v,umax", [(0.3, 0.2, 1.0), (-1.4, 2.5, 1.0), (2.0, 0.05, 3.5), (0.0, 9.0, 0.7)])
def test_sin_squash_vs_mc(mu, v, umax):
    m, S = t([mu]), t([[v]])
    M, V, C = sin_squash(m, S, umax)
    x = mvn(m, S, N_MC, seed=7)
    u = umax * torch.sin(x)
    assert_mc_mean(u, M)
    assert_mc_cov(u, u, V)
    assert_mc_cov(x, u, S * C)
    # umax scaling: M, C linear, V quadratic in umax.
    M1, V1, C1 = sin_squash(m, S, 1.0)
    torch.testing.assert_close(M, umax * M1)
    torch.testing.assert_close(V, umax**2 * V1)
    torch.testing.assert_close(C, umax * C1)
    assert 0 <= V.item() <= umax**2


# ------------------------------------------------ 3. expected_saturating_cost
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_expected_saturating_cost_vs_mc(seed):
    g = gen(seed)
    D = 3
    m = torch.randn(D, generator=g, dtype=DT) * 0.5
    A = torch.randn(D, D, generator=g, dtype=DT)
    S = 0.2 * A @ A.T + 0.01 * torch.eye(D, dtype=DT)
    target = torch.randn(D, generator=g, dtype=DT) * 0.3
    B = torch.randn(D, D, generator=g, dtype=DT)
    W = B @ B.T + 0.5 * torch.eye(D, dtype=DT)  # non-diagonal SPD weight
    c = expected_saturating_cost(m, S, target, W)
    z = mvn(m, S, N_MC, seed=50 + seed)
    r = z - target
    cs = 1 - torch.exp(-0.5 * ((r @ W) * r).sum(1))
    assert_mc_mean(cs.unsqueeze(1), c.reshape(1))


def test_expected_saturating_cost_deterministic_limit():
    target, W = CostConfig(width=0.4, w_theta=0.1).tensors()
    m = t([0.3, 0.5, 0.8])
    c = expected_saturating_cost(m, 1e-14 * torch.eye(3, dtype=DT), target, W)
    r = m - target
    assert c.item() == pytest.approx(1 - math.exp(-0.5 * float(r @ W @ r)), abs=1e-10)
    assert expected_saturating_cost(target, torch.zeros(3, 3, dtype=DT), target, W).item() == pytest.approx(0, abs=1e-14)


def test_expected_cost_upright_vs_hanging():
    cost = CostConfig()
    S = 1e-10 * torch.eye(4, dtype=DT)
    assert expected_cost(t([0, 0, 0, 0]), S, cost).item() == pytest.approx(0, abs=1e-8)
    # hanging: unit-tip distance^2 = 4, so cost = 1 - exp(-0.5 * 4 / width^2)
    expected = 1 - math.exp(-0.5 * 4 / cost.width**2)
    assert expected_cost(t([0, math.pi, 0, 0]), S, cost).item() == pytest.approx(expected, abs=1e-8)


# ---------------------------------------------------- 4. se_kernel_moments
def test_gp_predict_matches_explicit_formula():
    gp = make_gp(D=2, E=2, n=15, seed=4, ell=[[0.8, 1.5], [1.2, 0.6]], sf=[1.3, 0.7])
    xs = torch.randn(7, 2, generator=gen(5), dtype=DT)
    mean, var = gp.predict(xs)
    for a in range(2):
        def k(A, B):
            d = (A.unsqueeze(1) - B.unsqueeze(0)) / torch.exp(gp.log_ell[a])
            return torch.exp(2 * gp.log_sf[a]) * torch.exp(-0.5 * d.pow(2).sum(-1))
        K = k(gp.X, gp.X) + gp._noise_var(gp.log_sn)[a] * torch.eye(15, dtype=DT)
        ks = k(xs, gp.X)
        torch.testing.assert_close(mean[:, a], ks @ torch.linalg.solve(K, gp.Y[:, a]))
        torch.testing.assert_close(var[:, a], torch.exp(2 * gp.log_sf[a]) - (ks @ torch.linalg.solve(K, ks.T)).diagonal())


GP_CASES = [
    (t([0.3, -0.4]), t([[0.4, 0.15], [0.15, 0.3]])),
    (t([1.5, 0.5]), t([[2.0, -0.6], [-0.6, 1.0]])),  # broad input: model variance matters
]


@pytest.mark.parametrize("k", range(len(GP_CASES)))
def test_se_kernel_moments_gp_vs_mc(k):
    gp = make_gp(D=2, E=2, n=20, seed=11, ell=[[0.8, 1.5], [1.2, 0.6]], sf=[1.3, 0.7])
    m, S = GP_CASES[k]
    M, V, C = gp.moments(m, S)
    x = mvn(m, S, N_MC, seed=200 + k)
    f = gp_sample_latent(gp, x, seed=300 + k)
    assert_mc_mean(f, M)
    assert_mc_cov(f, f, V)
    assert_mc_cov(x, f, S @ C)


@pytest.mark.parametrize("k", range(len(GP_CASES)))
def test_se_kernel_moments_rbf_net_vs_mc(k):
    """iK=None: deterministic f, so V is the variance of f(x) alone."""
    g = gen(21)
    X = torch.randn(12, 2, generator=g, dtype=DT)
    beta = torch.randn(2, 12, generator=g, dtype=DT)
    log_ell = torch.log(t([[0.7, 1.1], [1.5, 0.5]]))
    log_sf = torch.log(t([0.9, 1.4]))
    m, S = GP_CASES[k]
    M, V, C = se_kernel_moments(m, S, X, beta, log_ell, log_sf)
    x = mvn(m, S, N_MC, seed=400 + k)
    f = rbf_eval(x, X, beta, log_ell, log_sf)
    assert_mc_mean(f, M)
    assert_mc_cov(f, f, V)
    assert_mc_cov(x, f, S @ C)


def test_se_kernel_moments_deterministic_limit():
    gp = make_gp(D=2, E=2, n=20, seed=11, ell=[[0.8, 1.5], [1.2, 0.6]], sf=[1.3, 0.7])
    m = t([0.2, -0.9])
    S = 1e-12 * torch.eye(2, dtype=DT)
    M, V, C = gp.moments(m, S)
    mean, var = gp.predict(m.unsqueeze(0))
    torch.testing.assert_close(M, mean[0], atol=1e-8, rtol=0)
    torch.testing.assert_close(V, torch.diag(var[0]), atol=1e-8, rtol=0)
    # RBF-net version (iK=None) collapses to the deterministic function value.
    M2, V2, _ = se_kernel_moments(m, S, gp.X, gp.beta, gp.log_ell, gp.log_sf)
    torch.testing.assert_close(M2, rbf_eval(m.unsqueeze(0), gp.X, gp.beta, gp.log_ell, gp.log_sf)[0], atol=1e-8, rtol=0)
    assert V2.abs().max() < 1e-8


def test_rbf_policy_moments_deterministic_limit_matches_forward():
    pol = RBFPolicy(n_basis=10, umax=2.0, seed=3)
    with torch.no_grad():
        pol.weights.mul_(10.0)  # get away from the linear regime of sin
    z = t([0.1, -0.3, 0.5, 0.2, 0.9])
    with torch.no_grad():
        M, V, _ = pol.moments(z, 1e-12 * torch.eye(5, dtype=DT))
        u = pol(z.unsqueeze(0))[0]
    assert M.item() == pytest.approx(u.item(), abs=1e-6)
    assert V.item() < 1e-6


# ------------------------------------------------------------- 5. GPModel.fit
def test_gp_fit_1d_recovers_function():
    X = torch.linspace(-3, 3, 30, dtype=DT).unsqueeze(1)
    Y = torch.sin(2 * X)
    gp = GPModel(1, 1)
    nlml = gp.fit(X, Y, iters=200)
    assert math.isfinite(nlml)
    xt = torch.linspace(-2.9, 2.9, 101, dtype=DT).unsqueeze(1)
    mean, var = gp.predict(xt)
    assert (mean - torch.sin(2 * xt)).abs().max() < 2e-2
    sf2 = math.exp(2 * gp.log_sf.item())
    _, var_tr = gp.predict(X)
    assert var_tr.max() < 1e-3 * sf2
    mfar, vfar = gp.predict(t([[60.0]]))
    assert vfar.item() == pytest.approx(sf2, rel=1e-8)
    assert abs(mfar.item()) < 1e-8
    for v in gp.hyperparameters().values():
        assert np.all(np.isfinite(v))


def test_gp_fit_2d_recovers_function():
    g = gen(8)
    X = 4 * torch.rand(80, 2, generator=g, dtype=DT) - 2
    f = lambda x: torch.sin(x[:, :1]) * torch.cos(0.7 * x[:, 1:])  # noqa: E731
    gp = GPModel(2, 1)
    gp.fit(X, f(X), iters=200)
    xt = 3 * torch.rand(400, 2, generator=gen(9), dtype=DT) - 1.5
    mean, var = gp.predict(xt)
    rmse = (mean - f(xt)).pow(2).mean().sqrt().item()
    assert rmse < 1e-2
    assert torch.all(torch.isfinite(gp.log_ell)) and torch.all(torch.isfinite(gp.log_sf))
    assert torch.all(var > -1e-10)


def test_gp_fit_returns_loss_of_stored_hyperparameters():
    """fit() returns best[0]; it must be the NLML of the hyperparameters it stores."""
    X = torch.linspace(-3, 3, 25, dtype=DT).unsqueeze(1)
    Y = torch.sin(2 * X) + 0.05 * torch.randn(25, 1, generator=gen(0), dtype=DT)
    gp = GPModel(1, 1)
    best = gp.fit(X, Y, iters=60, lr=0.05)
    recomputed = gp._nlml(X, Y, gp.log_ell, gp.log_sf, gp.log_sn).item()
    assert recomputed == pytest.approx(best, abs=1e-9)


def test_gp_min_noise_floor_with_duplicate_inputs():
    X = torch.randn(15, 2, generator=gen(3), dtype=DT)
    X = torch.cat([X, X, X])  # exact duplicates -> singular kernel matrix
    Y = torch.sin(X[:, :1]) + X[:, 1:] ** 2
    gp = GPModel(2, 1, min_noise=1e-3)
    gp.fit(X, Y, iters=50)
    assert torch.all(torch.isfinite(gp.iK)) and torch.all(torch.isfinite(gp.beta))
    # Even with the learnable noise driven to ~0, the floor keeps K PD.
    gp.log_sn = torch.full((1,), -40.0, dtype=DT)
    gp.set_data(X, Y)
    K = gp._kernel(gp.X, gp.log_ell, gp.log_sf)[0] + gp._noise_var(gp.log_sn)[0] * torch.eye(45, dtype=DT)
    assert torch.linalg.eigvalsh(K).min() > 0.5 * gp.min_noise**2
    torch.testing.assert_close(gp.iK[0] @ K, torch.eye(45, dtype=DT), atol=1e-6, rtol=0)


# ---------------------------------------------------------------- 6. propagate
def _mc_propagate(m, S, policy, gp, seed):
    s = mvn(m, S, N_MC, seed=seed)
    with torch.no_grad():
        u = policy(policy_inputs(s))
    g = torch.stack([s[:, 0], s[:, 2], s[:, 3], u, torch.sin(s[:, 1]), torch.cos(s[:, 1])], 1)
    d = gp_sample_latent(gp, g, seed=seed + 1)
    return s + d


PROP_CASES = [
    # (m0, std0, tolerance on mean [in state std units], tolerance on correlation-normalized cov)
    ([0.0, math.pi, 0.0, 0.0], [0.05, 0.05, 0.05, 0.05], 0.01, 0.02),
    ([0.2, 0.4, -0.5, 1.0], [0.2, 0.3, 0.3, 0.4], 0.05, 0.10),
]


@pytest.mark.parametrize("k", range(len(PROP_CASES)))
def test_propagate_vs_mc(k, toy_gp):
    """Moment matching is exact for each block *given Gaussian inputs*; in propagate
    the policy input z (with sin/cos a), the RBF output before squashing and the GP
    input g are not exactly Gaussian, so the analytic N(m', S') is an approximation
    whose error grows with the input spread. Tolerances: tight for the narrow
    start-state distribution, looser for the broad one; the observed errors are far
    below these and far below the O(1) errors a wrong formula produces."""
    m0, std0, tol_m, tol_c = PROP_CASES[k]
    m0 = t(m0)
    A = torch.randn(4, 4, generator=gen(60 + k), dtype=DT)
    Corr = torch.eye(4, dtype=DT) + 0.3 * (A + A.T) / 4
    Corr = Corr / torch.sqrt(torch.outer(Corr.diagonal(), Corr.diagonal()))
    S0 = Corr * torch.outer(t(std0), t(std0))
    assert torch.linalg.eigvalsh(S0).min() > 0
    policy = RBFPolicy(n_basis=15, seed=4, init_mean=[0, 0, 0, 0, 1])
    with torch.no_grad():
        policy.weights.mul_(5.0)
        m2, S2 = propagate(m0, S0, policy, toy_gp)
    s2 = _mc_propagate(m0, S0, policy, toy_gp, seed=500 + 10 * k)
    mc_m = s2.mean(0)
    mc_S = torch.cov(s2.T)
    sd = mc_S.diagonal().sqrt()
    se_m = sd / math.sqrt(N_MC)
    mean_err = (m2 - mc_m).abs()
    assert torch.all(mean_err <= Z_SIG * se_m + tol_m * sd), (mean_err / sd)
    cov_err = ((S2 - mc_S) / torch.outer(sd, sd)).abs()
    assert cov_err.max() < tol_c, cov_err
    torch.testing.assert_close(S2, S2.T, atol=0, rtol=0)


def test_propagate_exact_for_linear_gaussian_case():
    """With a zero policy and a GP whose (latent) predictive is the same at all
    inputs, propagate must return m' = m + mean, S' = S + var exactly (no cross term)."""
    gp = make_gp(D=6, E=4, n=5, seed=0, sn=0.1)
    gp.beta = torch.zeros_like(gp.beta)
    gp.iK = torch.zeros_like(gp.iK)  # GP prior: f ~ N(0, sf^2) everywhere
    policy = RBFPolicy(n_basis=5)
    with torch.no_grad():
        policy.weights.zero_()
        m0, S0 = t([0.1, 2.0, -0.3, 0.4]), torch.diag(t([0.1, 0.5, 0.2, 0.3]))
        m2, S2 = propagate(m0, S0, policy, gp)
    torch.testing.assert_close(m2, m0)
    torch.testing.assert_close(S2, S0 + torch.eye(4, dtype=DT))


def test_rollout_covariances_symmetric_psd(toy_gp):
    policy = RBFPolicy(n_basis=20, seed=1, init_mean=[0, 0, 0, 0, -1])
    m0 = t([0.0, math.pi, 0.0, 0.0])
    S0 = 0.01 * torch.eye(4, dtype=DT)
    with torch.no_grad():
        total, traj = rollout_cost(m0, S0, policy, toy_gp, 30, CostConfig(), return_traj=True)
    assert len(traj) == 30
    assert total.item() == pytest.approx(sum(c for _, _, c in traj))
    for m, S, c in traj:
        assert torch.all(torch.isfinite(m)) and torch.all(torch.isfinite(S))
        torch.testing.assert_close(S, S.T, atol=0, rtol=0)
        ev = torch.linalg.eigvalsh(S)
        assert ev.min() > -1e-9 * max(ev.max().item(), 1.0), ev
        assert -1e-12 <= c <= 1 + 1e-12


# ---------------------------------------------------------------- 7. gradients
def test_rollout_cost_gradcheck(tiny_gp):
    policy = RBFPolicy(n_basis=4, seed=2, init_mean=[0, 0, 0, 0, 0.5], init_cov=0.5 * torch.eye(5, dtype=DT))
    with torch.no_grad():
        policy.weights.mul_(5.0)
    m0 = t([0.1, 0.6, 0.0, 0.3])
    S0 = 0.02 * torch.eye(4, dtype=DT) + 0.005
    cost = CostConfig()

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = policy

        def forward(self, m, S):
            return rollout_cost(m, S, self.policy, tiny_gp, 3, cost)

    w = Wrap()

    def f(weights, centres, log_ell):
        return torch.func.functional_call(
            w, {"policy.weights": weights, "policy.centres": centres, "policy.log_ell": log_ell}, (m0, S0))

    inputs = tuple(p.detach().clone().requires_grad_(True) for p in (policy.weights, policy.centres, policy.log_ell))
    J = f(*inputs)
    assert 0.05 < J.item() < 2.95  # not saturated: gradients are informative
    grads = torch.autograd.grad(J, inputs)
    assert all(gr.abs().max() > 1e-6 for gr in grads)
    assert torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-6, rtol=1e-4)


# ---------------------------------------------------------- 8. optimize_policy
def test_optimize_policy_decreases_cost(tiny_gp):
    policy = RBFPolicy(n_basis=8, seed=5, init_mean=[0, 0, 0, 0, 1])
    m0 = t([0.0, 0.4, 0.0, 0.0])
    S0 = 0.01 * torch.eye(4, dtype=DT)
    cost = CostConfig()
    with torch.no_grad():
        J0 = rollout_cost(m0, S0, policy, tiny_gp, 5, cost).item()
    J1, n_eval = optimize_policy(policy, tiny_gp, m0, S0, 5, cost, max_iter=10)
    with torch.no_grad():
        J1b = rollout_cost(m0, S0, policy, tiny_gp, 5, cost).item()
    assert J1 == pytest.approx(J1b, abs=1e-12)
    assert n_eval >= 2
    assert J1 < J0 - 1e-3, (J0, J1)
    assert all(torch.all(torch.isfinite(p)) for p in policy.parameters())


# -------------------------------------------- 9. ZOH controller + conversions
class _StubPolicy:
    def __init__(self):
        self.calls = []

    def act_state(self, s):
        self.calls.append(np.array(s))
        return 0.1 * len(self.calls)


def _obs(th, a, thd, ald):
    return np.array([th, math.sin(a), math.cos(a), thd, ald], dtype=np.float32)


def test_zoh_holds_action_for_k_steps_and_resets():
    stub = _StubPolicy()
    ctl = ZOHController(stub, k=5)
    obs_seq = [_obs(0.01 * i, 3.0 - 0.1 * i, 0.2 * i, -0.1 * i) for i in range(12)]
    acts = [ctl.act(o) for o in obs_seq]
    assert all(a.shape == (1,) and a.dtype == np.float32 for a in acts)
    vals = [float(a[0]) for a in acts]
    np.testing.assert_allclose(vals, [0.1] * 5 + [0.2] * 5 + [0.3] * 2, rtol=1e-6)
    # Policy queried only at the start of each hold block, with that block's obs.
    assert len(stub.calls) == 3
    for j, i in enumerate([0, 5, 10]):
        np.testing.assert_allclose(stub.calls[j], obs_to_state(obs_seq[i]))
    ctl.reset()
    a = ctl.act(obs_seq[3])
    assert len(stub.calls) == 4 and float(a[0]) == pytest.approx(0.4)
    np.testing.assert_allclose(stub.calls[-1], obs_to_state(obs_seq[3]))


def test_zoh_with_rbf_policy():
    pol = RBFPolicy(n_basis=10, seed=0)
    with torch.no_grad():
        pol.weights.mul_(10)
    ctl = ZOHController(pol, k=3)
    o1, o2 = _obs(0.1, 0.5, 0.0, 1.0), _obs(-0.4, 2.0, 1.0, -2.0)
    a = [ctl.act(o1)] + [ctl.act(o2) for _ in range(3)]
    assert float(a[0][0]) == pytest.approx(pol.act_state(obs_to_state(o1)), abs=1e-6)
    assert float(a[1][0]) == float(a[0][0]) and float(a[2][0]) == float(a[0][0])
    assert float(a[3][0]) == pytest.approx(pol.act_state(obs_to_state(o2)), abs=1e-6)


@pytest.mark.parametrize("state", [[0.3, 2.5, -1.0, 0.7], [-0.8, -3.0, 2.0, -5.0], [0.0, 4.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]])
def test_state_conversions_with_env_observation(state):
    env = FurutaEnv()
    obs, info = env.reset(seed=0, options={"state": state})
    s = obs_to_state(obs)
    wrapped = math.atan2(math.sin(state[1]), math.cos(state[1]))
    np.testing.assert_allclose(s, [state[0], wrapped, state[2], state[3]], atol=1e-6)
    np.testing.assert_allclose(s, info["state"], atol=1e-6)
    # Policy input = obs reordered [theta, theta_dot, alpha_dot, sin a, cos a].
    z = state_to_policy_input(s)
    np.testing.assert_allclose(z, obs[[0, 3, 4, 1, 2]], atol=1e-6)
    u = 0.37
    np.testing.assert_allclose(state_to_gp_input(s, u), [s[0], s[2], s[3], u, obs[1], obs[2]], atol=1e-6)
    # Analytic layouts (trig_augment + keep index lists) agree with the numpy conversions.
    S0 = torch.zeros(4, 4, dtype=DT)
    Mz, _, _ = trig_augment(t(s), S0, ALPHA_IDX, Z_KEEP)
    np.testing.assert_allclose(Mz.numpy(), z, atol=1e-12)
    Mg, _, _ = trig_augment(t(np.append(s, u)), torch.zeros(5, 5, dtype=DT), ALPHA_IDX, G_KEEP)
    np.testing.assert_allclose(Mg.numpy(), state_to_gp_input(s, u), atol=1e-12)
    Mc, _, _ = trig_augment(t(s), S0, ALPHA_IDX, COST_KEEP)
    np.testing.assert_allclose(Mc.numpy(), [s[0], math.sin(s[1]), math.cos(s[1])], atol=1e-12)
    env.close()


def test_optimize_policy_survives_non_finite_cost():
    """Regression: a NaN predicted cost must make L-BFGS back off, not crash."""
    from furuta.agents.pilco import pilco as P

    class NaNGP:
        def moments(self, m, S):
            nan = torch.full((4,), float("nan"), dtype=DT)
            return nan, torch.eye(4, dtype=DT), torch.zeros(6, 4, dtype=DT)

    pol = P.RBFPolicy(n_basis=5)
    P.optimize_policy(pol, NaNGP(), torch.zeros(4, dtype=DT), 1e-3 * torch.eye(4, dtype=DT),
                      3, P.CostConfig(), max_iter=3)

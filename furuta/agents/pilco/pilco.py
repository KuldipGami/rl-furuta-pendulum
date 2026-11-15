"""PILCO for the Furuta pendulum: RBF policy, analytic rollout, policy optimization.

State s = [theta, alpha, theta_dot, alpha_dot] (alpha = 0 upright). The angle
alpha only ever enters through sin/cos, so it never needs wrapping:
    policy input z = [theta, theta_dot, alpha_dot, sin a, cos a]
    GP input     g = [theta, theta_dot, alpha_dot, u, sin a, cos a]
    GP target      = s_{t+1} - s_t   (alpha difference wrapped to (-pi, pi])
Control interval is 0.1 s (ActionRepeat(FurutaEnv, 5)); u is the normalized
arm acceleration in [-1, 1] (squashed with umax * sin(.)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .gp import GPModel
from .moments import expected_saturating_cost, se_kernel_moments, sin_squash, trig_augment

DTYPE = torch.float64
S_DIM = 4
ALPHA_IDX = 1
# trig_augment(s) -> [theta, alpha, theta_dot, alpha_dot, sin a, cos a]
Z_KEEP = [0, 2, 3, 4, 5]  # policy input
COST_KEEP = [0, 4, 5]  # [theta, sin a, cos a]
# trig_augment([s, u]) -> [theta, alpha, theta_dot, alpha_dot, u, sin a, cos a]
G_KEEP = [0, 2, 3, 4, 5, 6]  # GP input


def obs_to_state(obs) -> np.ndarray:
    """FurutaEnv observation [theta, sin a, cos a, theta_dot, alpha_dot] -> s."""
    th, s, c, thd, ald = (float(v) for v in obs)
    return np.array([th, math.atan2(s, c), thd, ald])


def state_to_policy_input(s: np.ndarray) -> np.ndarray:
    return np.array([s[0], s[2], s[3], math.sin(s[1]), math.cos(s[1])])


def state_to_gp_input(s: np.ndarray, u: float) -> np.ndarray:
    return np.array([s[0], s[2], s[3], u, math.sin(s[1]), math.cos(s[1])])


class RBFPolicy(torch.nn.Module):
    """u = umax * sin( sum_i w_i exp(-1/2 |z - c_i|^2_{Lambda^-1}) )."""

    def __init__(self, n_basis: int = 50, umax: float = 1.0, init_mean=None, init_cov=None,
                 ell=(1.0, 4.0, 6.0, 0.7, 0.7), seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        Dz = 5
        mean = torch.zeros(Dz, dtype=DTYPE) if init_mean is None else torch.as_tensor(init_mean, dtype=DTYPE)
        cov = 0.1 * torch.eye(Dz, dtype=DTYPE) if init_cov is None else torch.as_tensor(init_cov, dtype=DTYPE)
        Lc = torch.linalg.cholesky(cov + 1e-9 * torch.eye(Dz, dtype=DTYPE))
        centres = mean + torch.randn(n_basis, Dz, generator=g, dtype=DTYPE) @ Lc.T
        self.centres = torch.nn.Parameter(centres)
        self.weights = torch.nn.Parameter(0.1 * torch.randn(n_basis, generator=g, dtype=DTYPE))
        self.log_ell = torch.nn.Parameter(torch.log(torch.as_tensor(ell, dtype=DTYPE)))
        self.umax = umax

    def moments(self, m: torch.Tensor, S: torch.Tensor):
        """(M, V, C) of u for z ~ N(m, S); Cov[z, u] = S @ C."""
        Mr, Vr, Cr = se_kernel_moments(m, S, self.centres, self.weights.unsqueeze(0),
                                       self.log_ell.unsqueeze(0), torch.zeros(1, dtype=DTYPE))
        Mu, Vu, Cu = sin_squash(Mr, Vr + 1e-10, self.umax)
        return Mu, Vu, Cr @ Cu

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Deterministic action for policy inputs z (N, 5)."""
        d = (z.unsqueeze(1) - self.centres.unsqueeze(0)) / torch.exp(self.log_ell)
        raw = (torch.exp(-0.5 * d.pow(2).sum(-1)) * self.weights).sum(1)
        return self.umax * torch.sin(raw)

    @torch.no_grad()
    def act_state(self, s: np.ndarray) -> float:
        z = torch.as_tensor(state_to_policy_input(s), dtype=DTYPE).unsqueeze(0)
        return float(self.forward(z)[0])


@dataclass
class CostConfig:
    """Saturating cost 1 - exp(-1/2 (z - t)^T W (z - t)), z = [theta, sin a, cos a].

    With W = diag(w_theta, 1, 1) / width^2 the pendulum part is the squared
    distance of the (unit-length) pendulum tip from upright.
    """

    width: float = 0.5
    w_theta: float = 0.5

    def tensors(self):
        W = torch.diag(torch.tensor([self.w_theta, 1.0, 1.0], dtype=DTYPE)) / self.width**2
        target = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
        return target, W


def propagate(m: torch.Tensor, S: torch.Tensor, policy: RBFPolicy, gp: GPModel):
    """One 0.1 s step of the analytic state distribution: N(m, S) -> N(m', S')."""
    Mz, Sz, Cz = trig_augment(m, S, ALPHA_IDX, Z_KEEP)  # Cov[s, z] = S Cz
    Mu, Su, Czu = policy.moments(Mz, Sz)  # Cov[z, u] = Sz Czu
    Csu = S @ (Cz @ Czu)  # Cov[s, u]
    mj = torch.cat([m, Mu])
    Sj = torch.cat([torch.cat([S, Csu], 1), torch.cat([Csu.T, Su], 1)], 0)
    Mg, Sg, Cjg = trig_augment(mj, Sj, ALPHA_IDX, G_KEEP)  # Cov[j, g] = Sj Cjg
    Md, Sd, Cgd = gp.moments(Mg, Sg)  # Cov[g, d] = Sg Cgd
    Csd = (Sj @ Cjg @ Cgd)[:S_DIM]  # Cov[s, delta]
    m2 = m + Md
    S2 = S + Sd + Csd + Csd.T
    S2 = 0.5 * (S2 + S2.T)
    return m2, S2


def expected_cost(m: torch.Tensor, S: torch.Tensor, cost: CostConfig):
    Mc, Sc, _ = trig_augment(m, S, ALPHA_IDX, COST_KEEP)
    target, W = cost.tensors()
    return expected_saturating_cost(Mc, Sc, target, W)


def rollout_cost(m0, S0, policy, gp, horizon: int, cost: CostConfig, return_traj=False):
    """Sum of expected costs over the horizon (and optionally the predicted means/vars)."""
    m, S = m0, S0
    total = torch.zeros((), dtype=DTYPE)
    traj = []
    for _ in range(horizon):
        m, S = propagate(m, S, policy, gp)
        c = expected_cost(m, S, cost)
        total = total + c
        if return_traj:
            traj.append((m.detach().clone(), S.detach().clone(), float(c)))
    return (total, traj) if return_traj else total


def optimize_policy(policy, gp, m0, S0, horizon, cost, max_iter: int = 150, verbose=False):
    """Minimize the predicted cost with L-BFGS (gradients via autograd)."""
    opt = torch.optim.LBFGS(policy.parameters(), lr=1.0, max_iter=max_iter, history_size=20,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)
    state = {"n": 0, "best": math.inf}

    def closure():
        opt.zero_grad()
        J = rollout_cost(m0, S0, policy, gp, horizon, cost)
        if not torch.isfinite(J):
            # Numerical blow-up (e.g. huge predicted variance): push back with a big loss.
            # Grads stay None (treated as zero by L-BFGS), so the line search just backtracks.
            opt.zero_grad()
            return torch.tensor(1e3 * horizon, dtype=DTYPE)
        J.backward()
        state["n"] += 1
        state["best"] = min(state["best"], J.item())
        if verbose and state["n"] % 25 == 0:
            print(f"    policy opt eval {state['n']:4d}  J = {J.item():.3f}")
        return J

    opt.step(closure)
    with torch.no_grad():
        J = rollout_cost(m0, S0, policy, gp, horizon, cost).item()
    return J, state["n"]


class ZOHController:
    """Wrap a PILCO policy (0.1 s) for the 50 Hz env: hold each action for k steps.

    Implements the furuta.eval.evaluate() policy protocol (act / reset).
    """

    def __init__(self, policy: RBFPolicy, k: int = 5):
        self.policy, self.k = policy, k
        self.reset()

    def reset(self):
        self._i, self._u = 0, 0.0

    def act(self, obs):
        if self._i % self.k == 0:
            self._u = self.policy.act_state(obs_to_state(obs))
        self._i += 1
        return np.array([self._u], dtype=np.float32)

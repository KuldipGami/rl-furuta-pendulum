"""Multi-output GP dynamics model: independent SE-ARD GPs per output dimension."""

from __future__ import annotations

import math

import numpy as np
import torch

from .moments import se_kernel_moments


class GPModel:
    """E independent GPs  y_a = f_a(x) + eps,  k_a(x, x') = sf_a^2 exp(-1/2 |x - x'|^2_{Lambda_a^-1}).

    Hyperparameters (log lengthscales, log signal std, log noise std) are fit by
    maximizing the marginal likelihood, with soft penalties that keep the
    signal-to-noise ratio and lengthscales in a sane range (as in PILCO's
    hypCurb). Inputs are used in raw units; targets are standardized internally
    only for initialization.

    The signal-to-noise ratio is capped HARD (noise std >= sf / max_snr): with
    noiseless simulator data the fitted noise otherwise collapses, K becomes
    ill-conditioned (~1e9) and the moment-matching variance term
    sf^2 - tr(K^-1 Q) loses all precision, making the predicted cost too
    noisy to optimize.
    """

    def __init__(self, input_dim: int, output_dim: int, dtype=torch.float64,
                 min_noise: float = 1e-3, max_snr: float = 100.0):
        self.D, self.E = input_dim, output_dim
        self.dtype = dtype
        self.min_noise = min_noise
        self.max_snr = max_snr
        self.log_ell = torch.zeros(output_dim, input_dim, dtype=dtype)
        self.log_sf = torch.zeros(output_dim, dtype=dtype)
        self.log_sn = torch.full((output_dim,), math.log(0.1), dtype=dtype)
        self.X = self.Y = self.iK = self.beta = None
        self._initialized = False

    # ------------------------------------------------------------------ fitting
    def _kernel(self, X, log_ell, log_sf):
        Xs = X.unsqueeze(0) / torch.exp(log_ell).unsqueeze(1)  # (E, n, D)
        d2 = (Xs.unsqueeze(2) - Xs.unsqueeze(1)).pow(2).sum(-1)  # (E, n, n)
        return torch.exp(2 * log_sf).view(-1, 1, 1) * torch.exp(-0.5 * d2)

    def _noise_var(self, log_sn, log_sf=None):
        log_sf = self.log_sf if log_sf is None else log_sf
        return torch.exp(2 * log_sn) + self.min_noise**2 + (torch.exp(log_sf) / self.max_snr) ** 2

    def _nlml(self, X, Y, log_ell, log_sf, log_sn):
        n = X.shape[0]
        K = self._kernel(X, log_ell, log_sf) + self._noise_var(log_sn, log_sf).view(-1, 1, 1) * torch.eye(
            n, dtype=self.dtype)
        Lc = torch.linalg.cholesky(K)
        alpha = torch.cholesky_solve(Y.T.unsqueeze(2), Lc)  # (E, n, 1)
        nlml = 0.5 * (Y.T.unsqueeze(1) @ alpha).squeeze() + torch.log(
            torch.diagonal(Lc, dim1=1, dim2=2)).sum(1) + 0.5 * n * math.log(2 * math.pi)
        # Soft penalty: lengthscales <= 100 x data std (SNR is capped hard in _noise_var).
        xstd = torch.log(X.std(0).clamp(min=1e-6) * 100.0)
        pen = ((log_ell - xstd) / math.log(10.0)).clamp(min=0).pow(30).sum()
        return nlml.sum() / n + pen

    def fit(self, X: np.ndarray, Y: np.ndarray, iters: int = 300, lr: float = 0.05, verbose=False):
        X = torch.as_tensor(X, dtype=self.dtype)
        Y = torch.as_tensor(Y, dtype=self.dtype)
        if not self._initialized:
            self.log_ell = torch.log(X.std(0).clamp(min=1e-3)).repeat(self.E, 1)
            ystd = Y.std(0).clamp(min=1e-4)
            self.log_sf = torch.log(ystd)
            self.log_sn = torch.log(0.05 * ystd)
            self._initialized = True
        params = [p.detach().clone().requires_grad_(True) for p in (self.log_ell, self.log_sf, self.log_sn)]
        opt = torch.optim.Adam(params, lr=lr)
        best = (math.inf, None)
        for it in range(iters):
            opt.zero_grad()
            loss = self._nlml(X, Y, *params)
            if loss.item() < best[0]:  # record BEFORE the step so loss and params match
                best = (loss.item(), [p.detach().clone() for p in params])
            loss.backward()
            opt.step()
            if verbose and it % 50 == 0:
                print(f"  gp fit {it:4d} nlml/n {loss.item():.4f}")
        self.log_ell, self.log_sf, self.log_sn = best[1]
        self.set_data(X, Y)
        return best[0]

    def set_data(self, X, Y):
        """Store training data and precompute (K + sn^2 I)^-1 and beta."""
        self.X = torch.as_tensor(X, dtype=self.dtype)
        self.Y = torch.as_tensor(Y, dtype=self.dtype)
        n = self.X.shape[0]
        K = self._kernel(self.X, self.log_ell, self.log_sf) + self._noise_var(self.log_sn).view(
            -1, 1, 1) * torch.eye(n, dtype=self.dtype)
        Lc = torch.linalg.cholesky(K)
        I = torch.eye(n, dtype=self.dtype).expand(self.E, n, n)
        self.iK = torch.cholesky_solve(I, Lc)  # (E, n, n)
        self.beta = (self.iK @ self.Y.T.unsqueeze(2)).squeeze(2)  # (E, n)

    # -------------------------------------------------------------- prediction
    def predict(self, x: torch.Tensor):
        """Deterministic-input posterior mean and variance at points x (N, D)."""
        x = torch.as_tensor(x, dtype=self.dtype)
        Xs = self.X.unsqueeze(0) / torch.exp(self.log_ell).unsqueeze(1)
        xs = x.unsqueeze(0) / torch.exp(self.log_ell).unsqueeze(1)
        d2 = (xs.unsqueeze(2) - Xs.unsqueeze(1)).pow(2).sum(-1)  # (E, N, n)
        ks = torch.exp(2 * self.log_sf).view(-1, 1, 1) * torch.exp(-0.5 * d2)
        mean = (ks @ self.beta.unsqueeze(2)).squeeze(2).T  # (N, E)
        var = torch.exp(2 * self.log_sf).view(-1, 1) - (ks @ self.iK * ks).sum(2)
        return mean, var.T

    def moments(self, m: torch.Tensor, S: torch.Tensor):
        """Predictive (M, V, C) of the latent function at an uncertain input N(m, S)."""
        return se_kernel_moments(m, S, self.X, self.beta, self.log_ell, self.log_sf, self.iK)

    def hyperparameters(self) -> dict:
        return {
            "ell": torch.exp(self.log_ell).tolist(),
            "sf": torch.exp(self.log_sf).tolist(),
            "sn": torch.sqrt(self._noise_var(self.log_sn)).tolist(),
        }

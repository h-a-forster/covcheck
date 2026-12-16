"""Deterministic covariance structures and data-generating processes (DGPs)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CovarianceModel:
    """Population covariance matrix and metadata for a DGP."""

    name: str
    sigma: NDArray[np.float64]
    chol: NDArray[np.float64]
    condition_number: float
    oracle_gmv_variance: float


def _random_orthogonal(p: int, seed: int) -> NDArray[np.float64]:
    """Deterministic Haar-distributed orthogonal matrix via QR with positive diagonal R."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((p, p))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def _build_model(name: str, sigma: NDArray[np.float64]) -> CovarianceModel:
    sym = 0.5 * (sigma + sigma.T)
    eigs = np.linalg.eigvalsh(sym)
    kappa = float(eigs[-1] / eigs[0])
    chol = np.linalg.cholesky(sym)
    ones = np.ones(sym.shape[0], dtype=np.float64)
    y = np.linalg.solve(chol, ones)
    z = np.linalg.solve(chol.T, y)
    oracle_var = 1.0 / float(np.sum(z))
    return CovarianceModel(
        name=name,
        sigma=sym,
        chol=chol,
        condition_number=kappa,
        oracle_gmv_variance=oracle_var,
    )


def ar1_toeplitz_model(p: int, rho: float = 0.7) -> CovarianceModel:
    """AR(1) Toeplitz covariance Sigma_{ij} = rho^|i - j|."""
    idx = np.arange(p)
    sigma = rho ** np.abs(idx[:, None] - idx[None, :])
    return _build_model(f"ar1_rho{rho:.2f}_p{p}", sigma)


def spiked_factor_model(
    p: int,
    spikes: tuple[float, ...] = (30.0, 12.0, 6.0),
    seed: int = 101,
) -> CovarianceModel:
    """Multi-factor spiked model rotated into non-axis-aligned eigenvectors.

    Eigenvalues consist of the specified factor spikes plus a unit-scale bulk
    spread smoothly across [0.7, 1.3] so GMV weights are non-trivial.
    """
    n_spikes = len(spikes)
    if n_spikes >= p:
        raise ValueError("Number of spikes must be strictly less than p")
    bulk = np.linspace(0.7, 1.3, p - n_spikes)
    eigs = np.concatenate([bulk, np.array(sorted(spikes), dtype=np.float64)])
    q = _random_orthogonal(p, seed=seed)
    sigma = (q * eigs[None, :]) @ q.T
    return _build_model(f"spiked_{n_spikes}f_p{p}", sigma)


def single_factor_spike_model(p: int, spike: float = 25.0, seed: int = 202) -> CovarianceModel:
    """Single-factor market spike model: top eigenvalue = spike, remaining p-1 = 1.0."""
    eigs = np.ones(p, dtype=np.float64)
    eigs[-1] = spike
    q = _random_orthogonal(p, seed=seed)
    sigma = (q * eigs[None, :]) @ q.T
    return _build_model(f"single_spike_{spike:.0f}_p{p}", sigma)


def ill_conditioned_model(p: int, kappa: float = 1e6, seed: int = 303) -> CovarianceModel:
    """Geometrically decaying eigenvalues spanning [1, kappa] rotated by Haar Q."""
    eigs = np.geomspace(1.0, kappa, p)
    q = _random_orthogonal(p, seed=seed)
    sigma = (q * eigs[None, :]) @ q.T
    return _build_model(f"illcond_k{kappa:.0e}_p{p}", sigma)


def sample_gaussian(
    model: CovarianceModel, n: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Draw n i.i.d. samples from N(0, Sigma)."""
    p = model.sigma.shape[0]
    z = rng.standard_normal((n, p))
    return z @ model.chol.T


def sample_student_t(
    model: CovarianceModel, n: int, df: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Draw n i.i.d. samples from multivariate Student-t_df scaled to exact covariance Sigma.

    Requires df > 2 so population covariance exists and equals model.sigma identically.
    """
    if df <= 2.0:
        raise ValueError(f"Student-t covariance requires df > 2, got {df}")
    p = model.sigma.shape[0]
    z = rng.standard_normal((n, p)) @ model.chol.T
    chi2 = rng.chisquare(df, size=(n, 1))
    scale = np.sqrt((df - 2.0) / chi2)
    return z * scale


def sample_contaminated_gaussian(
    model: CovarianceModel,
    n: int,
    rng: np.random.Generator,
    *,
    outlier_frac: float = 0.10,
    outlier_scale: float = 10.0,
) -> NDArray[np.float64]:
    """Draw n samples from (1 - eps) N(0, Sigma) + eps N(0, outlier_scale^2 * Sigma)."""
    x = sample_gaussian(model, n, rng)
    n_out = max(1, int(round(outlier_frac * n)))
    x[:n_out] *= outlier_scale
    return x


def exact_student_t_kurtosis_multiplier(df: float) -> float:
    """Elliptical fourth-moment inflation factor (df - 2) / (df - 4) for Student-t_df."""
    if df <= 4.0:
        return math.inf
    return (df - 2.0) / (df - 4.0)

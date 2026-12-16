"""Covariance matrix estimators: analytical nonlinear shrinkage (LW 2020),
Marchenko-Pastur eigenvalue clipping, numerically hardened linear shrinkage,
Higham Frobenius PSD projection, and wrappers for scikit-learn/statsmodels/numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.covariance import (
    MinCovDet,
    ShrunkCovariance,
    empirical_covariance,
    ledoit_wolf,
    oas,
)
from statsmodels.stats.correlation_tools import cov_nearest

SQRT5 = math.sqrt(5.0)


@dataclass(frozen=True)
class ShrinkageEstimate:
    """Floating-point covariance estimate with optional shrinkage intensity."""

    covariance: NDArray[np.float64]
    shrinkage: float | None = None


def _center(x: NDArray[np.float64], assume_centered: bool) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    if assume_centered:
        return arr
    return arr - np.mean(arr, axis=0, keepdims=True)


def _pava_nondecreasing(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pool Adjacent Violators Algorithm (isotonic non-decreasing regression)."""
    blocks: list[list[float]] = []  # [sum, count]
    for v in values:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (
            blocks[-1][0] / blocks[-1][1]
        ):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
    out = np.empty(len(values), dtype=np.float64)
    idx = 0
    for total, count in blocks:
        cnt = int(count)
        out[idx : idx + cnt] = total / count
        idx += cnt
    return out


def epanechnikov_kernel(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Epanechnikov kernel supported on [-sqrt(5), sqrt(5)], unit variance."""
    return (3.0 / (4.0 * SQRT5)) * np.maximum(0.0, 1.0 - (x * x) / 5.0)


def epanechnikov_hilbert(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Hilbert transform H[K](x) = (1/pi) p.v. int K(u)/(u - x) du of Epanechnikov kernel.

    Uses the exact convergent Laurent series for |x| >= 20 to eliminate catastrophic
    cancellation between (-3/(10*pi))*x and the log term on ill-conditioned spectra.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    abs_x = np.abs(x_arr)
    out = np.empty_like(x_arr, dtype=np.float64)

    far_mask = abs_x >= 20.0
    if np.any(far_mask):
        xf = x_arr[far_mask]
        inv_x = 1.0 / xf
        inv_x2 = inv_x * inv_x
        # H[K](x) = -(3/pi) * sum_{m=1}^{inf} 5^{m-1} / ((2m-1)(2m+1) * x^{2m-1})
        series = np.zeros_like(xf)
        pow5 = 1.0
        term_pow = inv_x
        for m in range(1, 9):
            series += (pow5 / ((2 * m - 1) * (2 * m + 1))) * term_pow
            pow5 *= 5.0
            term_pow = term_pow * inv_x2
        out[far_mask] = (-3.0 / math.pi) * series

    near_mask = ~far_mask
    if np.any(near_mask):
        xn = x_arr[near_mask]
        abs_xn = abs_x[near_mask]
        safe_mask = np.abs(abs_xn - SQRT5) > 1e-12
        log_term = np.zeros_like(xn, dtype=np.float64)
        xs = xn[safe_mask]
        log_term[safe_mask] = (1.0 - (xs * xs) / 5.0) * np.log(np.abs((SQRT5 - xs) / (SQRT5 + xs)))
        out[near_mask] = (-3.0 / (10.0 * math.pi)) * xn + (3.0 / (4.0 * SQRT5 * math.pi)) * log_term

    return out


def safe_ledoit_wolf(
    x: NDArray[np.float64],
    *,
    assume_centered: bool = False,
) -> ShrinkageEstimate:
    """Scale-invariant, cancellation-safe Ledoit-Wolf (2004) linear shrinkage."""
    y = _center(x, assume_centered)
    n, p = y.shape
    if p == 1:
        s = (y.T @ y) / n
        return ShrinkageEstimate(covariance=s, shrinkage=0.0)

    scale = float(np.max(np.abs(y)))
    if scale == 0.0:
        return ShrinkageEstimate(covariance=np.zeros((p, p), dtype=np.float64), shrinkage=0.0)

    ys = y / scale
    s_scaled = (ys.T @ ys) / n
    mu_scaled = float(np.trace(s_scaled)) / p

    # Exact sum-of-squares delta^2 = ||S - mu I||_F^2 >= 0 (no cancellation)
    diff = s_scaled.copy()
    diff[np.diag_indices(p)] -= mu_scaled
    delta_sq = float(np.sum(diff * diff))

    # Exact b^2 = (1/n^2) sum_i ||y_i y_i^T - S||_F^2 >= 0
    row_norms_sq = np.sum(ys * ys, axis=1)
    # Compute via (1/n^2) sum ||y_i||^4 - (1/n) ||S||_F^2 clamped at 0
    b_sq = max(
        0.0,
        float(np.sum(row_norms_sq * row_norms_sq)) / (n * n)
        - float(np.sum(s_scaled * s_scaled)) / n,
    )

    if b_sq == 0.0:
        alpha = 0.0
    elif delta_sq == 0.0:
        alpha = 1.0
    else:
        alpha = min(1.0, max(0.0, b_sq / delta_sq))

    cov_scaled = (1.0 - alpha) * s_scaled
    cov_scaled[np.diag_indices(p)] += alpha * mu_scaled
    return ShrinkageEstimate(covariance=cov_scaled * (scale * scale), shrinkage=alpha)


def safe_oas_chen2010(
    x: NDArray[np.float64],
    *,
    assume_centered: bool = False,
    omit_two_over_p: bool = False,
) -> ShrinkageEstimate:
    """Scale-invariant, cancellation-safe OAS (Chen et al. 2010 Eq. 23).

    Set omit_two_over_p=True to reproduce scikit-learn's simplified formula safely
    (without negative-denominator explosion or overflow/underflow).
    """
    y = _center(x, assume_centered)
    n, p = y.shape
    if p == 1:
        s = (y.T @ y) / n
        return ShrinkageEstimate(covariance=s, shrinkage=0.0)

    scale = float(np.max(np.abs(y)))
    if scale == 0.0:
        return ShrinkageEstimate(covariance=np.zeros((p, p), dtype=np.float64), shrinkage=1.0)

    ys = y / scale
    s_scaled = (ys.T @ ys) / n
    tr_s = float(np.trace(s_scaled))
    mu_scaled = tr_s / p
    tr_s2 = float(np.sum(s_scaled * s_scaled))

    # Cancellation-safe spread = ||S - mu I||_F^2 = tr(S^2) - tr(S)^2 / p >= 0
    diff = s_scaled.copy()
    diff[np.diag_indices(p)] -= mu_scaled
    spread = float(np.sum(diff * diff))

    if omit_two_over_p:
        num = tr_s2 + tr_s * tr_s
        den = (n + 1.0) * spread
    else:
        two_over_p = 2.0 / p
        num = (1.0 - two_over_p) * tr_s2 + tr_s * tr_s
        den = (n + 1.0 - two_over_p) * spread

    alpha = 1.0 if den <= 0.0 else min(1.0, max(0.0, num / den))

    cov_scaled = (1.0 - alpha) * s_scaled
    cov_scaled[np.diag_indices(p)] += alpha * mu_scaled
    return ShrinkageEstimate(covariance=cov_scaled * (scale * scale), shrinkage=alpha)


def analytical_nonlinear_shrinkage(
    x: NDArray[np.float64],
    *,
    assume_centered: bool = False,
) -> NDArray[np.float64]:
    """Analytical nonlinear shrinkage estimator of Ledoit & Wolf (2020), Ann. Stat. 48(5).

    Uses variable-bandwidth Epanechnikov kernel density and Hilbert transform estimation
    of the sample spectral distribution, followed by PAVA isotonic monotonicity enforcement.
    Scale-invariant and handles both p <= n_eff and singular p > n_eff regimes.
    """
    y = _center(x, assume_centered)
    n, p = y.shape
    n_eff = n if assume_centered else max(1, n - 1)

    if p == 1:
        return np.asarray((y.T @ y) / n_eff, dtype=np.float64)

    scale = float(np.max(np.abs(y)))
    if scale == 0.0:
        return np.zeros((p, p), dtype=np.float64)

    ys = y / scale
    s_scaled = (ys.T @ ys) / n_eff
    eigvals, eigvecs = np.linalg.eigh(s_scaled)
    eigvals = np.maximum(eigvals, 0.0)

    # Bandwidth h = n_eff^(-1/3) per Ledoit & Wolf (2020) Section 4.1
    h = n_eff ** (-1.0 / 3.0)
    tol = float(eigvals[-1]) * 1e-12 if eigvals[-1] > 0.0 else 0.0

    # Determine positive spectrum for density/Hilbert evaluation
    if p <= n_eff and int(np.sum(eigvals > tol)) == p:
        c = p / n_eff
        lam = eigvals  # shape (p,), strictly positive
        hj = lam * h  # variable bandwidth h_j = lambda_j * h
        # Matrix X_{ij} = (lambda_i - lambda_j) / h_j
        diff_scaled = (lam[:, None] - lam[None, :]) / hj[None, :]
        f_tilde = np.mean(epanechnikov_kernel(diff_scaled) / hj[None, :], axis=1)
        hf_tilde = np.mean(epanechnikov_hilbert(diff_scaled) / hj[None, :], axis=1)

        real_part = 1.0 - c - math.pi * c * lam * hf_tilde
        imag_part = math.pi * c * lam * f_tilde
        denom = real_part * real_part + imag_part * imag_part
        # Guard against degenerate zero denominator
        d_raw = np.where(denom > 0.0, lam / denom, lam)
        d_shrunk = _pava_nondecreasing(d_raw)
    else:
        # Singular sample covariance (p > n_eff or rank-deficient)
        # Keep the top k positive eigenvalues (at most n_eff)
        pos_mask = eigvals > tol
        k = min(int(np.sum(pos_mask)), n_eff)
        if k == 0:
            return np.zeros((p, p), dtype=np.float64)
        lam_pos = eigvals[p - k :]  # sorted ascending, length k
        c_eff = p / k
        hj = lam_pos * (k ** (-1.0 / 3.0))
        diff_scaled = (lam_pos[:, None] - lam_pos[None, :]) / hj[None, :]
        # Companion spectral density f_underline and its Hilbert transform
        f_under = np.mean(epanechnikov_kernel(diff_scaled) / hj[None, :], axis=1)
        hf_under = np.mean(epanechnikov_hilbert(diff_scaled) / hj[None, :], axis=1)

        denom_pos = (math.pi * math.pi) * lam_pos * (f_under * f_under + hf_under * hf_under)
        d_pos_raw = np.where(denom_pos > 0.0, 1.0 / denom_pos, lam_pos)
        d_pos = _pava_nondecreasing(d_pos_raw)

        # Null eigenvalues shrunk to 1 / ((c_eff - 1) * mean(1 / lam_pos))
        if c_eff > 1.0:
            m_under_zero = float(np.mean(1.0 / lam_pos))
            d_zero = 1.0 / ((c_eff - 1.0) * m_under_zero)
        else:
            d_zero = float(d_pos[0])

        d_shrunk = np.empty(p, dtype=np.float64)
        d_shrunk[: p - k] = min(d_zero, float(d_pos[0]))
        d_shrunk[p - k :] = d_pos
        d_shrunk = _pava_nondecreasing(d_shrunk)

    # Ensure strict positivity for PSD stability (scaled by scale^2)
    d_shrunk = np.maximum(d_shrunk, 1e-15 * float(np.max(d_shrunk)))
    cov_scaled = (eigvecs * d_shrunk[None, :]) @ eigvecs.T
    cov_scaled = 0.5 * (cov_scaled + cov_scaled.T)
    return np.asarray(cov_scaled * (scale * scale), dtype=np.float64)


def mp_clipped_covariance(
    x: NDArray[np.float64],
    *,
    assume_centered: bool = False,
    n_iter: int = 5,
) -> NDArray[np.float64]:
    """Marchenko-Pastur eigenvalue clipping in correlation space (Laloux et al. 1999).

    Estimates the bulk noise variance sigma^2 iteratively, retains signal eigenvalues
    above lambda_+ = sigma^2 * (1 + sqrt(p / n_eff))^2, replaces bulk eigenvalues by
    their trace-preserving mean, and maps back to covariance space.
    """
    y = _center(x, assume_centered)
    n, p = y.shape
    n_eff = n if assume_centered else max(1, n - 1)
    s = np.asarray((y.T @ y) / n_eff, dtype=np.float64)
    if p == 1:
        return s

    diag = np.diag(s)
    std = np.sqrt(np.maximum(diag, 0.0))
    positive = std > 0.0
    if not np.all(positive):
        # Fallback to covariance-space MP clipping if any feature is constant
        eigvals, eigvecs = np.linalg.eigh(s)
        eigvals = np.maximum(eigvals, 0.0)
        q = p / n_eff
        sigma2 = float(np.mean(eigvals))
        lam_plus = sigma2 * (1.0 + math.sqrt(q)) ** 2
        bulk = eigvals <= lam_plus
        clipped = eigvals.copy()
        if np.any(bulk):
            clipped[bulk] = float(np.mean(eigvals[bulk]))
        cov = (eigvecs * clipped[None, :]) @ eigvecs.T
        return np.asarray(0.5 * (cov + cov.T), dtype=np.float64)

    inv_std = 1.0 / std
    corr = s * np.outer(inv_std, inv_std)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    q = p / n_eff

    # Iteratively refine bulk variance sigma^2 = 1 - (1/p) sum_{signal} lambda_i
    sigma2 = 1.0
    for _ in range(n_iter):
        lam_plus = sigma2 * (1.0 + math.sqrt(q)) ** 2
        signal = eigvals > lam_plus
        if not np.any(signal):
            break
        remaining = p - int(np.sum(signal))
        if remaining <= 0:
            break
        sigma2_new = float(np.sum(eigvals[~signal])) / remaining
        if abs(sigma2_new - sigma2) < 1e-10:
            sigma2 = sigma2_new
            break
        sigma2 = sigma2_new

    lam_plus = sigma2 * (1.0 + math.sqrt(q)) ** 2
    bulk = eigvals <= lam_plus
    clipped = eigvals.copy()
    if np.any(bulk):
        bulk_mean = float(np.mean(eigvals[bulk]))
        clipped[bulk] = max(bulk_mean, 1e-12)

    corr_clean = (eigvecs * clipped[None, :]) @ eigvecs.T
    corr_clean = 0.5 * (corr_clean + corr_clean.T)
    # Rescale diagonal back to 1.0 so asset variances are preserved
    d_clean = np.sqrt(np.maximum(np.diag(corr_clean), 1e-15))
    corr_clean = corr_clean / np.outer(d_clean, d_clean)
    cov_clean = corr_clean * np.outer(std, std)
    return np.asarray(0.5 * (cov_clean + cov_clean.T), dtype=np.float64)


def nearest_psd_frobenius(a: NDArray[np.float64], *, eps: float = 0.0) -> NDArray[np.float64]:
    """Exact Higham (1988) nearest positive semidefinite matrix in Frobenius norm."""
    sym = 0.5 * (a + a.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, eps)
    proj = (eigvecs * clipped[None, :]) @ eigvecs.T
    return 0.5 * (proj + proj.T)


# --- Thin wrappers around external libraries for uniform benchmarking ---


def sample_cov_ddof0(
    x: NDArray[np.float64], *, assume_centered: bool = False
) -> NDArray[np.float64]:
    return np.asarray(empirical_covariance(x, assume_centered=assume_centered), dtype=np.float64)


def sample_cov_ddof1(
    x: NDArray[np.float64], *, assume_centered: bool = False
) -> NDArray[np.float64]:
    if assume_centered:
        y = np.asarray(x, dtype=np.float64)
        return np.asarray((y.T @ y) / (y.shape[0] - 1), dtype=np.float64)
    return np.asarray(np.atleast_2d(np.cov(x, rowvar=False, ddof=1)), dtype=np.float64)


def sklearn_ledoit_wolf(
    x: NDArray[np.float64], *, assume_centered: bool = False
) -> ShrinkageEstimate:
    cov, alpha = ledoit_wolf(x, assume_centered=assume_centered)
    return ShrinkageEstimate(covariance=np.asarray(cov, dtype=np.float64), shrinkage=float(alpha))


def sklearn_oas(x: NDArray[np.float64], *, assume_centered: bool = False) -> ShrinkageEstimate:
    cov, alpha = oas(x, assume_centered=assume_centered)
    return ShrinkageEstimate(covariance=np.asarray(cov, dtype=np.float64), shrinkage=float(alpha))


def sklearn_shrunk_fixed(
    x: NDArray[np.float64], *, shrinkage: float = 0.1, assume_centered: bool = False
) -> NDArray[np.float64]:
    est = ShrunkCovariance(shrinkage=shrinkage, assume_centered=assume_centered).fit(x)
    return np.asarray(est.covariance_, dtype=np.float64)


def sklearn_min_cov_det(
    x: NDArray[np.float64], *, random_state: int = 0, assume_centered: bool = False
) -> NDArray[np.float64]:
    est = MinCovDet(assume_centered=assume_centered, random_state=random_state).fit(x)
    return np.asarray(est.covariance_, dtype=np.float64)


def statsmodels_cov_nearest(
    cov: NDArray[np.float64], *, method: str = "clipped", threshold: float = 1e-15
) -> NDArray[np.float64]:
    return np.asarray(cov_nearest(cov, method=method, threshold=threshold), dtype=np.float64)

"""Evaluation metrics and bootstrap confidence intervals for covariance estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate with standard error and percentile bootstrap confidence interval."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    n_valid: int
    n_total: int

    def to_dict(self) -> dict[str, float | int | None]:
        def _clean(val: float) -> float | None:
            return None if (math.isnan(val) or math.isinf(val)) else val

        return {
            "estimate": _clean(self.estimate),
            "se": _clean(self.se),
            "ci_low": _clean(self.ci_low),
            "ci_high": _clean(self.ci_high),
            "n_valid": self.n_valid,
            "n_total": self.n_total,
        }


def frobenius_error_sq(sigma_hat: NDArray[np.float64], sigma_true: NDArray[np.float64]) -> float:
    """Squared Frobenius norm ||Sigma_hat - Sigma_true||_F^2."""
    diff = sigma_hat - sigma_true
    return float(np.sum(diff * diff))


def stein_loss(sigma_hat: NDArray[np.float64], sigma_true: NDArray[np.float64]) -> float:
    """Stein's loss tr(Sigma_hat^{-1} Sigma_true) - log|Sigma_hat^{-1} Sigma_true| - p.

    Returns np.nan if Sigma_hat is not numerically positive definite.
    """
    p = sigma_true.shape[0]
    sym_hat = 0.5 * (sigma_hat + sigma_hat.T)
    try:
        l_hat = np.linalg.cholesky(sym_hat)
        l_true = np.linalg.cholesky(0.5 * (sigma_true + sigma_true.T))
    except np.linalg.LinAlgError:
        return float("nan")

    # M = L_hat^{-1} L_true => tr(Sigma_hat^{-1} Sigma_true) = ||M||_F^2
    m = np.linalg.solve(l_hat, l_true)
    tr_term = float(np.sum(m * m))
    logdet_hat = 2.0 * float(np.sum(np.log(np.diag(l_hat))))
    logdet_true = 2.0 * float(np.sum(np.log(np.diag(l_true))))
    val = tr_term - (logdet_true - logdet_hat) - p
    # Clamp microscopic negative rounding around 0
    return max(0.0, val) if math.isfinite(val) else float("nan")


def condition_number(sigma: NDArray[np.float64]) -> float:
    """Spectral condition number lambda_max / lambda_min for a symmetric PSD matrix.

    Returns np.inf if min eigenvalue <= 0 or matrix is indefinite.
    """
    eigs = np.linalg.eigvalsh(0.5 * (sigma + sigma.T))
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    if lam_min <= 0.0 or lam_max <= 0.0:
        return float("inf")
    return lam_max / lam_min


def gmv_weights(sigma: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Global Minimum Variance weights w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1).

    Returns None if Sigma is not numerically positive definite or solve fails.
    """
    p = sigma.shape[0]
    sym = 0.5 * (sigma + sigma.T)
    try:
        l_chol = np.linalg.cholesky(sym)
    except np.linalg.LinAlgError:
        return None
    ones = np.ones(p, dtype=np.float64)
    y = np.linalg.solve(l_chol, ones)
    z = np.linalg.solve(l_chol.T, y)
    denom = float(np.sum(z))
    if not math.isfinite(denom) or abs(denom) < 1e-30:
        return None
    w = z / denom
    if not np.all(np.isfinite(w)):
        return None
    return w


def gmv_risk_ratio(
    sigma_hat: NDArray[np.float64],
    sigma_true: NDArray[np.float64],
    oracle_variance: float | None = None,
) -> float:
    """Out-of-sample GMV volatility ratio sqrt(w^T Sigma_true w / w*^T Sigma_true w*).

    Returns np.nan if Sigma_hat is not positive definite.
    """
    w_hat = gmv_weights(sigma_hat)
    if w_hat is None:
        return float("nan")
    if oracle_variance is None:
        w_star = gmv_weights(sigma_true)
        if w_star is None:
            return float("nan")
        oracle_variance = float(w_star @ sigma_true @ w_star)
    oos_var = float(w_hat @ sigma_true @ w_hat)
    if oos_var <= 0.0 or oracle_variance <= 0.0 or not math.isfinite(oos_var):
        return float("nan")
    ratio_sq = max(1.0, oos_var / oracle_variance)
    return math.sqrt(ratio_sq)


def bootstrap_mean_ci(
    values: NDArray[np.float64],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
    stat: str = "mean",
) -> BootstrapCI:
    """Percentile bootstrap CI for mean or median over finite values."""
    arr = np.asarray(values, dtype=np.float64)
    n_total = int(arr.size)
    valid = arr[np.isfinite(arr)]
    n_valid = int(valid.size)
    if n_valid == 0:
        return BootstrapCI(
            estimate=float("nan"),
            se=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            n_valid=0,
            n_total=n_total,
        )

    fn = np.mean if stat == "mean" else np.median
    est = float(fn(valid))
    if n_valid == 1:
        return BootstrapCI(
            estimate=est,
            se=0.0,
            ci_low=est,
            ci_high=est,
            n_valid=1,
            n_total=n_total,
        )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_valid, size=(n_boot, n_valid))
    samples = valid[idx]
    boot_stats = np.mean(samples, axis=1) if stat == "mean" else np.median(samples, axis=1)
    se = float(np.std(boot_stats, ddof=1))
    lo = float(np.quantile(boot_stats, alpha / 2.0))
    hi = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    return BootstrapCI(
        estimate=est,
        se=se,
        ci_low=lo,
        ci_high=hi,
        n_valid=n_valid,
        n_total=n_total,
    )


def bootstrap_prial_ci(
    est_frob_sq: NDArray[np.float64],
    emp_frob_sq: NDArray[np.float64],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> BootstrapCI:
    """Paired percentile bootstrap CI for Frobenius PRIAL (%).

    PRIAL = 100 * (1 - mean(||Sigma_hat - Sigma||_F^2) / mean(||S_emp - Sigma||_F^2)).
    """
    est_arr = np.asarray(est_frob_sq, dtype=np.float64)
    emp_arr = np.asarray(emp_frob_sq, dtype=np.float64)
    n_total = int(est_arr.size)
    mask = np.isfinite(est_arr) & np.isfinite(emp_arr)
    est_v = est_arr[mask]
    emp_v = emp_arr[mask]
    n_valid = int(est_v.size)
    if n_valid == 0 or float(np.mean(emp_v)) <= 0.0:
        return BootstrapCI(
            estimate=float("nan"),
            se=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            n_valid=n_valid,
            n_total=n_total,
        )

    est_prial = 100.0 * (1.0 - float(np.mean(est_v)) / float(np.mean(emp_v)))
    if n_valid == 1:
        return BootstrapCI(
            estimate=est_prial,
            se=0.0,
            ci_low=est_prial,
            ci_high=est_prial,
            n_valid=1,
            n_total=n_total,
        )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_valid, size=(n_boot, n_valid))
    boot_est = np.mean(est_v[idx], axis=1)
    boot_emp = np.mean(emp_v[idx], axis=1)
    boot_prial = 100.0 * (1.0 - boot_est / boot_emp)
    return BootstrapCI(
        estimate=est_prial,
        se=float(np.std(boot_prial, ddof=1)),
        ci_low=float(np.quantile(boot_prial, alpha / 2.0)),
        ci_high=float(np.quantile(boot_prial, 1.0 - alpha / 2.0)),
        n_valid=n_valid,
        n_total=n_total,
    )

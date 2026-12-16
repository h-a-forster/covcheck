"""Exact rational (fractions.Fraction) reference implementations for covariance estimation.

All core algebraic quantities (sample covariance, Ledoit-Wolf 2004 linear shrinkage,
Chen et al. 2010 OAS, oracle linear shrinkage, and Global Minimum Variance portfolio
out-of-sample risk) are computed in arbitrary-precision rational arithmetic with zero
floating-point rounding error.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FracMatrix = list[list[Fraction]]
FracVector = list[Fraction]


@dataclass(frozen=True)
class ExactShrinkageResult:
    """Exact rational output of a linear shrinkage covariance estimator."""

    covariance: FracMatrix
    sample_covariance: FracMatrix
    shrinkage: Fraction
    mu: Fraction
    numerator: Fraction
    denominator: Fraction
    variant: str

    def covariance_float(self) -> NDArray[np.float64]:
        return fraction_matrix_to_float(self.covariance)

    def shrinkage_float(self) -> float:
        return float(self.shrinkage)


@dataclass(frozen=True)
class ExactGMVResult:
    """Exact rational Global Minimum Variance portfolio evaluation."""

    weights_est: FracVector
    weights_oracle: FracVector
    oos_variance: Fraction
    oracle_variance: Fraction
    variance_ratio: Fraction

    @property
    def risk_ratio_float(self) -> float:
        """Exact volatility ratio sqrt(w^T Sigma w / w*^T Sigma w*) >= 1."""
        return math.sqrt(float(self.variance_ratio))


def to_fraction(value: float | int | str | Fraction) -> Fraction:
    """Convert an exact numeric value into a Fraction without decimal approximation."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    if isinstance(value, str):
        return Fraction(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Cannot convert non-finite float {fval!r} to Fraction")
        return Fraction(fval)
    raise TypeError(f"Unsupported scalar type for exact conversion: {type(value)!r}")


def to_fraction_matrix(
    data: ArrayLike | Sequence[Sequence[float | int | str | Fraction]],
) -> FracMatrix:
    """Convert a 2D array-like or nested sequence to an exact rational matrix."""
    if isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {data.shape}")
        return [[to_fraction(v) for v in row] for row in data.tolist()]
    rows = [list(row) for row in data]  # type: ignore[union-attr, arg-type]
    if not rows:
        raise ValueError("Matrix must be non-empty")
    ncols = len(rows[0])
    if ncols == 0 or any(len(r) != ncols for r in rows):
        raise ValueError("Matrix must be rectangular and non-empty")
    return [[to_fraction(v) for v in row] for row in rows]


def fraction_matrix_to_float(mat: FracMatrix) -> NDArray[np.float64]:
    """Convert an exact rational matrix to a float64 NumPy array."""
    return np.array([[float(x) for x in row] for row in mat], dtype=np.float64)


def fraction_vector_to_float(vec: FracVector) -> NDArray[np.float64]:
    """Convert an exact rational vector to a float64 NumPy array."""
    return np.array([float(x) for x in vec], dtype=np.float64)


def mat_trace(mat: FracMatrix) -> Fraction:
    """Exact trace of a square rational matrix."""
    p = len(mat)
    return sum((mat[i][i] for i in range(p)), Fraction(0))


def frobenius_norm_sq(mat: FracMatrix) -> Fraction:
    """Exact squared Frobenius norm ||A||_F^2 = sum_{i,j} A_{ij}^2."""
    total = Fraction(0)
    for row in mat:
        for val in row:
            total += val * val
    return total


def frobenius_inner(a: FracMatrix, b: FracMatrix) -> Fraction:
    """Exact Frobenius inner product <A, B>_F = sum_{i,j} A_{ij} B_{ij}."""
    total = Fraction(0)
    for row_a, row_b in zip(a, b, strict=True):
        for va, vb in zip(row_a, row_b, strict=True):
            total += va * vb
    return total


def exact_solve(a: FracMatrix, b: FracVector) -> FracVector:
    """Solve A x = b exactly over Q using Gaussian elimination with partial pivoting."""
    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        raise ValueError("Matrix A must be non-empty and square")
    if len(b) != n:
        raise ValueError(f"Vector b length {len(b)} does not match A dimension {n}")

    aug = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if pivot_val == 0:
            raise ValueError("Matrix is singular in exact arithmetic")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        inv_pivot = Fraction(1, 1) / aug[col][col]
        row_c = aug[col]
        for j in range(col, n + 1):
            row_c[j] *= inv_pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0:
                row_r = aug[r]
                for j in range(col, n + 1):
                    row_r[j] -= factor * row_c[j]

    return [aug[i][n] for i in range(n)]


def exact_center(x_mat: FracMatrix) -> FracMatrix:
    """Center columns of X exactly: Y_{ij} = X_{ij} - (1/n) sum_k X_{kj}."""
    n = len(x_mat)
    p = len(x_mat[0])
    means = [sum((x_mat[i][j] for i in range(n)), Fraction(0)) / n for j in range(p)]
    return [[x_mat[i][j] - means[j] for j in range(p)] for i in range(n)]


def exact_sample_covariance(
    x: ArrayLike | FracMatrix,
    *,
    ddof: int = 0,
    assume_centered: bool = False,
) -> FracMatrix:
    """Exact rational sample covariance S = (1 / (n - ddof)) Y^T Y."""
    x_mat = (
        x if isinstance(x, list) and x and isinstance(x[0][0], Fraction) else to_fraction_matrix(x)
    )  # type: ignore[index]
    n = len(x_mat)
    p = len(x_mat[0])
    if n <= ddof:
        raise ValueError(f"Need n > ddof, got n={n}, ddof={ddof}")
    y_mat = x_mat if assume_centered else exact_center(x_mat)
    denom = Fraction(n - ddof)
    cov: FracMatrix = [[Fraction(0) for _ in range(p)] for _ in range(p)]
    for j in range(p):
        for k in range(j, p):
            acc = Fraction(0)
            for i in range(n):
                acc += y_mat[i][j] * y_mat[i][k]
            val = acc / denom
            cov[j][k] = val
            cov[k][j] = val
    return cov


def exact_shrunk_covariance(s_mat: FracMatrix, shrinkage: Fraction) -> FracMatrix:
    """Exact linear shrinkage (1 - alpha) * S + alpha * mu * I_p."""
    p = len(s_mat)
    mu = mat_trace(s_mat) / p
    one_minus = Fraction(1) - shrinkage
    out: FracMatrix = [[one_minus * s_mat[i][j] for j in range(p)] for i in range(p)]
    diag_add = shrinkage * mu
    for i in range(p):
        out[i][i] += diag_add
    return out


def exact_ledoit_wolf(
    x: ArrayLike | FracMatrix,
    *,
    assume_centered: bool = False,
    variant: Literal["lw2004", "lw_ddof1"] = "lw2004",
) -> ExactShrinkageResult:
    """Exact rational Ledoit-Wolf (2004) linear shrinkage toward mu * I_p.

    Variants
    --------
    lw2004 :
        Exact Ledoit & Wolf (2004), JMVA 88(2), 365-411 (Section 3.3):
        S_n = (1/n) Y^T Y, mu = tr(S_n)/p,
        delta^2 = ||S_n - mu I||_F^2,
        b^2 = (1/n^2) sum_{i=1}^n ||y_i y_i^T - S_n||_F^2
            = (1/n^2) sum_{i=1}^n ||y_i||_2^4 - (1/n) ||S_n||_F^2,
        alpha = min(b^2, delta^2) / delta^2  (0 if b^2 == 0, 1 if delta^2 == 0 and b^2 > 0).
        Note: scikit-learn's ledoit_wolf implements this exact algebraic formula in float64.
    lw_ddof1 :
        Unbiased sample covariance S_{n-1} = (1/(n-1)) Y^T Y with
        b^2 = (1 / (n * (n - 1))) sum_{i=1}^n ||y_i y_i^T - S_{n-1}||_F^2.
    """
    x_mat = (
        x if isinstance(x, list) and x and isinstance(x[0][0], Fraction) else to_fraction_matrix(x)
    )  # type: ignore[index]
    n = len(x_mat)
    p = len(x_mat[0])
    y_mat = x_mat if assume_centered else exact_center(x_mat)

    if variant == "lw2004":
        ddof = 0
    elif variant == "lw_ddof1":
        if n < 2:
            raise ValueError("lw_ddof1 requires at least 2 samples")
        ddof = 1
    else:
        raise ValueError(f"Unknown Ledoit-Wolf variant: {variant!r}")

    s_mat = exact_sample_covariance(y_mat, ddof=ddof, assume_centered=True)
    mu = mat_trace(s_mat) / p

    if p == 1:
        return ExactShrinkageResult(
            covariance=s_mat,
            sample_covariance=s_mat,
            shrinkage=Fraction(0),
            mu=mu,
            numerator=Fraction(0),
            denominator=Fraction(0),
            variant=variant,
        )

    # delta^2 = ||S - mu I||_F^2 (guaranteed >= 0 as exact sum of squares)
    delta_sq = Fraction(0)
    for i in range(p):
        for j in range(p):
            diff = s_mat[i][j] - (mu if i == j else Fraction(0))
            delta_sq += diff * diff

    # Exact b^2 = sum_i ||y_i y_i^T - S||_F^2 / denom_b (guaranteed >= 0)
    sum_norm4 = Fraction(0)
    for i in range(n):
        row_norm_sq = sum((v * v for v in y_mat[i]), Fraction(0))
        sum_norm4 += row_norm_sq * row_norm_sq

    s_frob_sq = frobenius_norm_sq(s_mat)
    if variant == "lw2004":
        # Identity: sum_i ||y_i y_i^T - S_n||_F^2 = sum_i ||y_i||_2^4 - n ||S_n||_F^2
        b_sq = (sum_norm4 - n * s_frob_sq) / (n * n)
    else:
        # Direct sum_i ||y_i y_i^T - S_{n-1}||_F^2 / (n * (n - 1))
        # Using ||y_i y_i^T - S||_F^2 = ||y_i||^4 - 2 y_i^T S y_i + ||S||_F^2
        # and sum_i y_i^T S y_i = (n - 1) ||S_{n-1}||_F^2:
        # sum_i ||y_i y_i^T - S_{n-1}||_F^2 = sum_i ||y_i||^4 - (n - 2) ||S_{n-1}||_F^2
        b_sq = (sum_norm4 - (n - 2) * s_frob_sq) / (n * (n - 1))

    assert b_sq >= 0, f"Exact b_sq must be non-negative, got {b_sq}"
    assert delta_sq >= 0, f"Exact delta_sq must be non-negative, got {delta_sq}"

    if b_sq == 0:
        shrinkage = Fraction(0)
    elif delta_sq == 0:
        shrinkage = Fraction(1)
    else:
        shrinkage = min(Fraction(1), b_sq / delta_sq)

    cov = exact_shrunk_covariance(s_mat, shrinkage)
    return ExactShrinkageResult(
        covariance=cov,
        sample_covariance=s_mat,
        shrinkage=shrinkage,
        mu=mu,
        numerator=b_sq,
        denominator=delta_sq,
        variant=variant,
    )


def exact_oas(
    x: ArrayLike | FracMatrix,
    *,
    assume_centered: bool = False,
    variant: Literal["chen2010", "sklearn"] = "chen2010",
) -> ExactShrinkageResult:
    """Exact rational Oracle Approximating Shrinkage (Chen et al. 2010).

    Variants
    --------
    chen2010 :
        Exact Eq. (23) of Chen, Wiesel, Eldar & Hero (2010), IEEE TSP 58(10):
        rho = min(1, ((1 - 2/p) * tr(S^2) + tr(S)^2)
                     / ((n + 1 - 2/p) * (tr(S^2) - tr(S)^2 / p)))
    sklearn :
        Exact rational version of scikit-learn's simplified formula omitting 2/p:
        rho = min(1, (tr(S^2) + tr(S)^2)
                     / ((n + 1) * (tr(S^2) - tr(S)^2 / p)))
    """
    x_mat = (
        x if isinstance(x, list) and x and isinstance(x[0][0], Fraction) else to_fraction_matrix(x)
    )  # type: ignore[index]
    n = len(x_mat)
    p = len(x_mat[0])
    s_mat = exact_sample_covariance(x_mat, ddof=0, assume_centered=assume_centered)
    tr_s = mat_trace(s_mat)
    mu = tr_s / p

    if p == 1:
        return ExactShrinkageResult(
            covariance=s_mat,
            sample_covariance=s_mat,
            shrinkage=Fraction(0),
            mu=mu,
            numerator=Fraction(0),
            denominator=Fraction(0),
            variant=variant,
        )

    tr_s2 = frobenius_norm_sq(s_mat)
    tr_s_sq = tr_s * tr_s
    # tr(S^2) - tr(S)^2 / p == ||S - mu I||_F^2 >= 0
    spread = tr_s2 - tr_s_sq / p
    assert spread >= 0

    if variant == "chen2010":
        two_over_p = Fraction(2, p)
        num = (Fraction(1) - two_over_p) * tr_s2 + tr_s_sq
        den = (Fraction(n + 1) - two_over_p) * spread
    elif variant == "sklearn":
        num = tr_s2 + tr_s_sq
        den = Fraction(n + 1) * spread
    else:
        raise ValueError(f"Unknown OAS variant: {variant!r}")

    shrinkage = Fraction(1) if den == 0 else min(Fraction(1), max(Fraction(0), num / den))

    cov = exact_shrunk_covariance(s_mat, shrinkage)
    return ExactShrinkageResult(
        covariance=cov,
        sample_covariance=s_mat,
        shrinkage=shrinkage,
        mu=mu,
        numerator=num,
        denominator=den,
        variant=variant,
    )


def exact_oracle_linear_shrinkage(
    s_mat: ArrayLike | FracMatrix,
    sigma_true: ArrayLike | FracMatrix,
) -> ExactShrinkageResult:
    """Exact finite-sample oracle linear shrinkage minimizing ||(1-a)S + a*mu*I - Sigma||_F^2."""
    s_frac = (
        s_mat
        if isinstance(s_mat, list) and s_mat and isinstance(s_mat[0][0], Fraction)  # type: ignore[index]
        else to_fraction_matrix(s_mat)
    )
    sig_frac = (
        sigma_true
        if isinstance(sigma_true, list) and sigma_true and isinstance(sigma_true[0][0], Fraction)  # type: ignore[index]
        else to_fraction_matrix(sigma_true)
    )
    p = len(s_frac)
    mu = mat_trace(s_frac) / p

    s_minus_f = [
        [s_frac[i][j] - (mu if i == j else Fraction(0)) for j in range(p)] for i in range(p)
    ]
    s_minus_sig = [[s_frac[i][j] - sig_frac[i][j] for j in range(p)] for i in range(p)]

    num = frobenius_inner(s_minus_sig, s_minus_f)
    den = frobenius_norm_sq(s_minus_f)

    shrinkage = Fraction(0) if den == 0 else min(Fraction(1), max(Fraction(0), num / den))

    cov = exact_shrunk_covariance(s_frac, shrinkage)
    return ExactShrinkageResult(
        covariance=cov,
        sample_covariance=s_frac,
        shrinkage=shrinkage,
        mu=mu,
        numerator=num,
        denominator=den,
        variant="oracle_linear",
    )


def exact_gmv_weights(sigma: ArrayLike | FracMatrix) -> FracVector:
    """Exact rational GMV portfolio weights w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)."""
    sig_frac = (
        sigma
        if isinstance(sigma, list) and sigma and isinstance(sigma[0][0], Fraction)  # type: ignore[index]
        else to_fraction_matrix(sigma)
    )
    p = len(sig_frac)
    ones = [Fraction(1) for _ in range(p)]
    z = exact_solve(sig_frac, ones)
    total = sum(z, Fraction(0))
    if total == 0:
        raise ValueError("Sum of Sigma^{-1} 1 is zero; GMV weights undefined")
    return [zi / total for zi in z]


def exact_quadratic_form(w: FracVector, sigma: FracMatrix) -> Fraction:
    """Exact rational quadratic form w^T Sigma w."""
    p = len(w)
    total = Fraction(0)
    for i in range(p):
        wi = w[i]
        if wi == 0:
            continue
        row = sigma[i]
        row_acc = Fraction(0)
        for j in range(p):
            row_acc += row[j] * w[j]
        total += wi * row_acc
    return total


def exact_gmv_risk_ratio(
    sigma_hat: ArrayLike | FracMatrix,
    sigma_true: ArrayLike | FracMatrix,
) -> ExactGMVResult:
    """Exact rational out-of-sample GMV risk evaluation against true covariance Sigma_true."""
    hat_frac = (
        sigma_hat
        if isinstance(sigma_hat, list) and sigma_hat and isinstance(sigma_hat[0][0], Fraction)  # type: ignore[index]
        else to_fraction_matrix(sigma_hat)
    )
    true_frac = (
        sigma_true
        if isinstance(sigma_true, list) and sigma_true and isinstance(sigma_true[0][0], Fraction)  # type: ignore[index]
        else to_fraction_matrix(sigma_true)
    )
    w_est = exact_gmv_weights(hat_frac)
    w_oracle = exact_gmv_weights(true_frac)
    oos_var = exact_quadratic_form(w_est, true_frac)
    oracle_var = exact_quadratic_form(w_oracle, true_frac)
    if oracle_var <= 0:
        raise ValueError(f"Oracle GMV variance must be positive, got {oracle_var}")
    return ExactGMVResult(
        weights_est=w_est,
        weights_oracle=w_oracle,
        oos_variance=oos_var,
        oracle_variance=oracle_var,
        variance_ratio=oos_var / oracle_var,
    )


def exact_mp_clip_eigenvalues(
    eigenvalues: Sequence[float | int | str | Fraction],
    threshold: float | int | str | Fraction,
) -> FracVector:
    """Exact rational trace-preserving Marchenko-Pastur bulk eigenvalue averaging."""
    eigs = [to_fraction(v) for v in eigenvalues]
    thresh = to_fraction(threshold)
    bulk_idx = [i for i, lam in enumerate(eigs) if lam <= thresh]
    if not bulk_idx:
        return eigs
    bulk_mean = sum((eigs[i] for i in bulk_idx), Fraction(0)) / len(bulk_idx)
    out = list(eigs)
    for i in bulk_idx:
        out[i] = bulk_mean
    return out

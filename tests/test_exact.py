"""Tests for exact rational reference implementations in covcheck.exact."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from sklearn.covariance import empirical_covariance, ledoit_wolf, oas

from covcheck.exact import (
    exact_gmv_risk_ratio,
    exact_gmv_weights,
    exact_ledoit_wolf,
    exact_mp_clip_eigenvalues,
    exact_oas,
    exact_oracle_linear_shrinkage,
    exact_sample_covariance,
    exact_shrunk_covariance,
    exact_solve,
    fraction_matrix_to_float,
    fraction_vector_to_float,
    mat_trace,
    to_fraction_matrix,
)


def test_exact_sample_covariance_matches_numpy_and_sklearn() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(loc=2.5, scale=1.3, size=(12, 4))

    s0 = fraction_matrix_to_float(exact_sample_covariance(x, ddof=0))
    s1 = fraction_matrix_to_float(exact_sample_covariance(x, ddof=1))

    np.testing.assert_allclose(s0, empirical_covariance(x), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(s1, np.cov(x, rowvar=False, ddof=1), rtol=1e-14, atol=1e-14)
    # Exact ddof ratio identity: S_{ddof=1} == (n / (n - 1)) * S_{ddof=0}
    s0_exact = exact_sample_covariance(x, ddof=0)
    s1_exact = exact_sample_covariance(x, ddof=1)
    ratio = Fraction(12, 11)
    for i in range(4):
        for j in range(4):
            assert s1_exact[i][j] == ratio * s0_exact[i][j]


def test_exact_ledoit_wolf_matches_sklearn_on_well_scaled_data() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(15, 5))

    ref = exact_ledoit_wolf(x, variant="lw2004")
    cov_sk, alpha_sk = ledoit_wolf(x)

    assert abs(ref.shrinkage_float() - alpha_sk) < 1e-14
    np.testing.assert_allclose(ref.covariance_float(), cov_sk, rtol=1e-14, atol=1e-14)
    # Trace preservation: tr((1-a)S + a*mu*I) == tr(S) exactly
    assert mat_trace(ref.covariance) == mat_trace(ref.sample_covariance)


def test_exact_ledoit_wolf_scale_invariance_at_extreme_scales() -> None:
    x_small = [
        [Fraction(1), Fraction(2), Fraction(-1)],
        [Fraction(-3), Fraction(1), Fraction(4)],
        [Fraction(2), Fraction(-5), Fraction(1)],
        [Fraction(0), Fraction(2), Fraction(-4)],
    ]
    base = exact_ledoit_wolf(x_small, variant="lw2004")
    for scale in (Fraction(1, 10**100), Fraction(10**100)):
        x_scaled = [[v * scale for v in row] for row in x_small]
        res = exact_ledoit_wolf(x_scaled, variant="lw2004")
        assert res.shrinkage == base.shrinkage
        for i in range(3):
            for j in range(3):
                assert res.covariance[i][j] == base.covariance[i][j] * scale * scale


def test_exact_oas_variants_and_small_p_divergence() -> None:
    rng = np.random.default_rng(19)
    cov = np.array([[1.0, 0.7, 0.2], [0.7, 2.0, 0.5], [0.2, 0.5, 4.0]])
    x = rng.multivariate_normal(np.zeros(3), cov, size=20)

    ref_sk = exact_oas(x, variant="sklearn")
    ref_chen = exact_oas(x, variant="chen2010")
    cov_sk, alpha_sk = oas(x)

    # Exact sklearn variant matches sklearn to machine precision
    assert abs(ref_sk.shrinkage_float() - alpha_sk) < 1e-14
    np.testing.assert_allclose(ref_sk.covariance_float(), cov_sk, rtol=1e-14, atol=1e-14)

    # Chen 2010 Eq. (23) differs materially from sklearn at p=3 (2/p = 2/3)
    assert Fraction(0) < ref_chen.shrinkage < ref_sk.shrinkage < Fraction(1)


def test_exact_oracle_linear_shrinkage_optimality() -> None:
    rng = np.random.default_rng(99)
    a = rng.normal(size=(4, 4))
    sigma_true = a.T @ a + np.eye(4)
    x = rng.multivariate_normal(np.zeros(4), sigma_true, size=10)
    s_exact = exact_sample_covariance(x, ddof=0)
    sig_exact = to_fraction_matrix(sigma_true)

    oracle = exact_oracle_linear_shrinkage(s_exact, sig_exact)
    assert Fraction(0) <= oracle.shrinkage <= Fraction(1)

    # Perturbing shrinkage around oracle must not reduce exact Frobenius error
    def frob_err_sq(alpha: Fraction) -> Fraction:
        c = exact_shrunk_covariance(s_exact, alpha)
        return sum(
            ((c[i][j] - sig_exact[i][j]) ** 2 for i in range(4) for j in range(4)),
            Fraction(0),
        )

    best_err = frob_err_sq(oracle.shrinkage)
    for delta in (Fraction(-1, 20), Fraction(1, 20)):
        cand = min(Fraction(1), max(Fraction(0), oracle.shrinkage + delta))
        assert frob_err_sq(cand) >= best_err


def test_exact_gmv_weights_and_risk_ratio() -> None:
    # Diagonal Sigma = diag(1, 4, 9) => w* proportional to (1, 1/4, 1/9)
    sigma = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(4), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(9)],
    ]
    w = exact_gmv_weights(sigma)
    assert sum(w) == Fraction(1)
    assert w == [Fraction(36, 49), Fraction(9, 49), Fraction(4, 49)]

    # Oracle vs itself has variance ratio == 1 exactly
    res_self = exact_gmv_risk_ratio(sigma, sigma)
    assert res_self.variance_ratio == Fraction(1)
    assert res_self.oracle_variance == Fraction(36, 49)

    # Equal-weight estimate (identity covariance) has strictly worse OOS risk
    ident = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    res_eq = exact_gmv_risk_ratio(ident, sigma)
    assert res_eq.weights_est == [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)]
    assert res_eq.oos_variance == Fraction(14, 9)
    assert res_eq.variance_ratio == Fraction(14 * 49, 9 * 36)
    assert res_eq.variance_ratio > 1


def test_exact_solve_and_singular_rejection() -> None:
    a = [[Fraction(2), Fraction(1)], [Fraction(5), Fraction(3)]]
    b = [Fraction(1), Fraction(2)]
    x = exact_solve(a, b)
    assert x == [Fraction(1), Fraction(-1)]
    assert fraction_vector_to_float(x).tolist() == [1.0, -1.0]

    singular = [[Fraction(1), Fraction(2)], [Fraction(2), Fraction(4)]]
    with pytest.raises(ValueError, match="singular"):
        exact_solve(singular, b)


def test_exact_mp_clip_preserves_trace() -> None:
    eigs = [Fraction(1, 4), Fraction(3, 4), Fraction(1), Fraction(5)]
    clipped = exact_mp_clip_eigenvalues(eigs, Fraction(3, 2))
    assert sum(clipped) == sum(eigs)
    assert clipped == [Fraction(2, 3), Fraction(2, 3), Fraction(2, 3), Fraction(5)]

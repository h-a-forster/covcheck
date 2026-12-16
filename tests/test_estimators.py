"""Tests for estimators in covcheck.estimators."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from covcheck.estimators import (
    analytical_nonlinear_shrinkage,
    epanechnikov_hilbert,
    epanechnikov_kernel,
    mp_clipped_covariance,
    nearest_psd_frobenius,
    safe_ledoit_wolf,
    safe_oas_chen2010,
)
from covcheck.exact import exact_ledoit_wolf, exact_oas


def test_epanechnikov_kernel_and_hilbert_against_quadrature() -> None:
    # Kernel integrates to 1 on [-sqrt(5), sqrt(5)]
    area, _ = quad(
        lambda u: float(epanechnikov_kernel(np.array([u]))[0]), -math.sqrt(5), math.sqrt(5)
    )
    assert abs(area - 1.0) < 1e-12

    # Check Hilbert transform outside support against direct numerical quadrature
    for x_val in (3.0, -4.5, 10.0):
        num_h, _ = quad(
            lambda u, xv=x_val: float(epanechnikov_kernel(np.array([u]))[0]) / (u - xv) / math.pi,
            -math.sqrt(5),
            math.sqrt(5),
        )
        ana_h = float(epanechnikov_hilbert(np.array([x_val]))[0])
        assert abs(ana_h - num_h) < 1e-10

    # Check continuity at boundary |x| == sqrt(5)
    b = math.sqrt(5.0)
    val_at = float(epanechnikov_hilbert(np.array([b]))[0])
    val_near = float(epanechnikov_hilbert(np.array([b + 1e-8]))[0])
    assert abs(val_at - val_near) < 1e-6

    # Check Laurent series eliminates catastrophic cancellation at large |x|
    for large_x in (1e4, -1e8, 1e12):
        got = float(epanechnikov_hilbert(np.array([large_x]))[0])
        asymp = -1.0 / (math.pi * large_x)
        assert abs(got - asymp) / abs(asymp) < 1e-7


def test_analytical_nonlinear_shrinkage_handles_kappa_1e8() -> None:
    """Ill-conditioned kappa=1e8 must preserve top eigenvalues without Hilbert cancellation."""
    from covcheck.dgps import ill_conditioned_model, sample_gaussian

    mod = ill_conditioned_model(40, kappa=1e8, seed=304)
    x = sample_gaussian(mod, 80, np.random.default_rng(1))
    s_nlw = analytical_nonlinear_shrinkage(x)
    top_true = float(np.linalg.eigvalsh(mod.sigma)[-1])
    top_nlw = float(np.linalg.eigvalsh(s_nlw)[-1])
    assert 0.5 * top_true < top_nlw < 1.5 * top_true


@pytest.mark.parametrize("p,n", [(30, 300), (50, 100), (90, 100), (150, 100), (200, 70)])
def test_analytical_nonlinear_shrinkage_recovers_isotropic_spectrum(p: int, n: int) -> None:
    """Under Sigma = 2 * I_p, analytical nonlinear shrinkage must tightly recover 2 * I_p."""
    rng = np.random.default_rng(100 + p + n)
    sigma_true = 2.0 * np.eye(p)
    x = rng.normal(scale=math.sqrt(2.0), size=(n, p))

    s_emp = np.cov(x, rowvar=False, ddof=1)
    s_nlw = analytical_nonlinear_shrinkage(x)

    assert s_nlw.shape == (p, p)
    np.testing.assert_allclose(s_nlw, s_nlw.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(s_nlw)
    assert eigs.min() > 0.0

    err_emp = np.linalg.norm(s_emp - sigma_true, "fro")
    err_nlw = np.linalg.norm(s_nlw - sigma_true, "fro")
    # Nonlinear shrinkage must dramatically beat sample covariance on isotropic high-dim data
    assert err_nlw < 0.35 * err_emp


def test_analytical_nonlinear_shrinkage_scale_invariance() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 20))
    base = analytical_nonlinear_shrinkage(x)
    for scale in (1e-80, 1e80):
        res = analytical_nonlinear_shrinkage(x * scale)
        np.testing.assert_allclose(res / (scale * scale), base, rtol=1e-11, atol=1e-12)


def test_safe_linear_shrinkage_fixes_sklearn_edge_cases() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 5))
    exact_lw = exact_ledoit_wolf(x, variant="lw2004")
    exact_o = exact_oas(x, variant="chen2010")

    for scale in (1e-100, 1.0, 1e100):
        res_lw = safe_ledoit_wolf(x * scale)
        res_oas = safe_oas_chen2010(x * scale)
        assert res_lw.shrinkage is not None
        assert res_oas.shrinkage is not None
        assert abs(res_lw.shrinkage - exact_lw.shrinkage_float()) < 1e-13
        assert abs(res_oas.shrinkage - exact_o.shrinkage_float()) < 1e-13

    # Whitened matrix: safe_oas_chen2010 stays in [0, 1] and PSD
    xc = x - x.mean(axis=0)
    u, _, _ = np.linalg.svd(xc, full_matrices=False)
    x_white = u * math.sqrt(len(x))
    res_w = safe_oas_chen2010(x_white)
    assert res_w.shrinkage is not None
    assert 0.0 <= res_w.shrinkage <= 1.0
    assert np.linalg.eigvalsh(res_w.covariance).min() > 0.5


def test_mp_clipped_covariance_recovers_spiked_factor() -> None:
    rng = np.random.default_rng(77)
    n, p = 200, 50
    f = rng.normal(size=(n, 1))
    loadings = np.full((1, p), 0.7)
    eps = rng.normal(scale=math.sqrt(1.0 - 0.49), size=(n, p))
    x = f @ loadings + eps
    sigma_true = loadings.T @ loadings + (1.0 - 0.49) * np.eye(p)

    s_emp = np.cov(x, rowvar=False, ddof=1)
    s_mp = mp_clipped_covariance(x)
    assert np.linalg.eigvalsh(s_mp).min() > 0.0
    assert np.linalg.norm(s_mp - sigma_true, "fro") < np.linalg.norm(s_emp - sigma_true, "fro")


def test_nearest_psd_frobenius_optimality() -> None:
    a = np.array([[1e6, 1e3, 1e3], [1e3, 1.0, -0.5], [1e3, -0.5, 1.0]])
    proj = nearest_psd_frobenius(a)
    assert np.linalg.eigvalsh(proj).min() >= -1e-12
    # Exact Frobenius distance equals |min_eig| since only one eigenvalue is negative
    neg_eigs = [ev for ev in np.linalg.eigvalsh(a) if ev < 0]
    expected_dist = math.sqrt(sum(ev * ev for ev in neg_eigs))
    assert abs(np.linalg.norm(proj - a, "fro") - expected_dist) < 1e-10

"""Smoke and invariant tests for covcheck.study, covcheck.metrics, and covcheck.dgps."""

from __future__ import annotations

import numpy as np

from covcheck.dgps import (
    ar1_toeplitz_model,
    ill_conditioned_model,
    sample_gaussian,
    sample_student_t,
)
from covcheck.metrics import (
    bootstrap_mean_ci,
    bootstrap_prial_ci,
    gmv_risk_ratio,
    stein_loss,
)
from covcheck.study import run_full_study


def test_student_t_sample_covariance_matches_population_scale() -> None:
    model = ar1_toeplitz_model(5, rho=0.6)
    rng = np.random.default_rng(12345)
    x = sample_student_t(model, 50_000, df=5.0, rng=rng)
    s_hat = np.cov(x, rowvar=False, ddof=1)
    # Within Monte Carlo error of population Sigma (exact scaling (df-2)/df)
    np.testing.assert_allclose(s_hat, model.sigma, atol=0.06, rtol=0.06)


def test_metrics_basic_identities() -> None:
    model = ill_conditioned_model(8, kappa=1e4, seed=55)
    assert abs(model.condition_number - 1e4) / 1e4 < 1e-10
    assert stein_loss(model.sigma, model.sigma) < 1e-12
    assert abs(gmv_risk_ratio(model.sigma, model.sigma, model.oracle_gmv_variance) - 1.0) < 1e-12

    # Indefinite matrix returns nan for Stein loss and GMV ratio
    bad = np.diag([-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert np.isnan(stein_loss(bad, model.sigma))
    assert np.isnan(gmv_risk_ratio(bad, model.sigma, model.oracle_gmv_variance))


def test_bootstrap_ci_brackets_estimate() -> None:
    rng = np.random.default_rng(7)
    vals = rng.normal(loc=5.0, scale=1.0, size=200)
    ci = bootstrap_mean_ci(vals, n_boot=500, seed=11)
    assert ci.ci_low <= ci.estimate <= ci.ci_high
    assert ci.n_valid == 200

    est_err = np.full(100, 2.0) + rng.normal(0.0, 0.1, size=100)
    emp_err = np.full(100, 4.0) + rng.normal(0.0, 0.1, size=100)
    p_ci = bootstrap_prial_ci(est_err, emp_err, n_boot=500, seed=12)
    assert 40.0 < p_ci.estimate < 60.0
    assert p_ci.ci_low <= p_ci.estimate <= p_ci.ci_high


def test_study_smoke_and_determinism() -> None:
    s1 = run_full_study(replicates=5, n_boot=100, base_seed=999)
    s2 = run_full_study(replicates=5, n_boot=100, base_seed=999)

    assert len(s1["panel_a_high_dim"]) == 5
    assert len(s1["panel_b_heavy_tails"]) == 3
    assert len(s1["panel_c_structured_illcond"]) == 5
    assert len(s1["panel_d_small_p_oas"]) == 4
    assert len(s1["panel_e_robust_mcd"]) == 3

    # Identical seeds produce identical estimates
    assert (
        s1["panel_b_heavy_tails"][1]["estimators"]["sklearn_lw"]["prial_pct"]["estimate"]
        == s2["panel_b_heavy_tails"][1]["estimators"]["sklearn_lw"]["prial_pct"]["estimate"]
    )
    # Sample cov is infeasible for GMV at p/n = 1.5 and 3.0
    pn_15 = next(c for c in s1["panel_a_high_dim"] if c["cell"] == "hd_ar1_pn_1.5")
    assert pn_15["estimators"]["sample_ddof1"]["pd_feasible_pct"] == 0.0
    assert pn_15["estimators"]["sklearn_lw"]["pd_feasible_pct"] == 100.0
    assert pn_15["estimators"]["nonlinear_lw2020"]["pd_feasible_pct"] == 100.0


def test_sample_gaussian_shape() -> None:
    model = ar1_toeplitz_model(6, rho=0.5)
    x = sample_gaussian(model, 12, np.random.default_rng(1))
    assert x.shape == (12, 6)

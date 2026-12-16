"""Tests for covcheck.audit differential checks and edge cases."""

from __future__ import annotations

from covcheck.audit import (
    audit_edge_cases,
    audit_exact_baseline,
    audit_extreme_scales,
    audit_oas_formula_divergence,
    audit_oas_whitened_explosion,
)


def test_exact_baseline_machine_precision() -> None:
    res = audit_exact_baseline()
    assert res["max_empirical_ddof0_rel_frob_err"] < 1e-14
    assert res["max_numpy_ddof1_rel_frob_err"] < 1e-14
    assert res["max_ledoit_wolf_alpha_abs_err"] < 1e-14
    assert res["max_ledoit_wolf_cov_rel_frob_err"] < 1e-14
    assert res["max_shrunk_fixed_cov_rel_frob_err"] < 1e-14
    assert res["max_oas_sklearn_formula_alpha_abs_err"] < 1e-14
    assert res["max_oas_sklearn_formula_cov_rel_frob_err"] < 1e-14
    for row in res["ddof_scaling_gaps"]:
        assert abs(row["emp_rel_gap_1_over_n"] - row["exact_1_over_n"]) < 1e-14


def test_oas_formula_divergence_monotone_in_p() -> None:
    res = audit_oas_formula_divergence()
    by_p = {r["p"]: r for r in res["by_dimension"]}
    # At p=2, omitting 2/p inflates shrinkage strongly; by p=50 it fades under 1%
    assert by_p[2]["mean_rel_inflation_pct"] > 30.0
    assert by_p[50]["mean_rel_inflation_pct"] < 1.0
    assert by_p[2]["exact_rational_max_err"] < 1e-14


def test_oas_whitened_explosion_reproduces_bug_and_safe_fix() -> None:
    res = audit_oas_whitened_explosion(n_trials=30, n=50, p=10)
    assert res["sklearn_oas_negative_shrinkage_count"] > 0
    assert res["sklearn_oas_indefinite_cov_count"] > 0
    assert res["sklearn_oas_worst_min_eig"] < 0.0
    assert res["safe_oas_failure_count"] == 0
    assert res["sklearn_lw_failure_count"] == 0


def test_extreme_scales_detects_underflow_and_overflow() -> None:
    res = audit_extreme_scales()
    by_scale = {r["scale"]: r for r in res["scales"]}
    # Silent underflow collapse of sklearn LW at 1e-100
    assert by_scale[1e-100]["exact_lw_shrinkage"] > 0.1
    assert by_scale[1e-100]["sklearn_lw_shrinkage"] == 0.0
    # Overflow at 1e80 / 1e100
    assert by_scale[1e100]["sklearn_lw_status"] != "ok"
    assert by_scale[1e100]["sklearn_oas_status"] != "ok"
    # Hardened & nonlinear estimators remain accurate across all scales
    for r in res["scales"]:
        assert r["safe_lw_alpha_err"] < 1e-13
        assert r["safe_oas_chen_alpha_err"] < 1e-13
        assert r["nlw_rescaled_rel_frob_err"] < 1e-11


def test_edge_cases_invariants() -> None:
    res = audit_edge_cases()
    # statsmodels cov_nearest crashes on constant column
    assert res["constant_column"]["statsmodels_cov_nearest_status"].startswith("error:")
    # Heteroskedastic 1e6 distortion > 100x
    dist_1e6 = next(r for r in res["non_psd_nearest_distortion"] if r["variance_ratio"] == 1e6)
    assert dist_1e6["sm_clipped_distortion_ratio"] > 100.0
    assert dist_1e6["sm_nearest_distortion_ratio"] > 100.0
    # Rank-deficient p > n: sample cov GMV infeasible, regularized estimators well-conditioned
    assert res["rank_deficient_p30_n10"]["emp_gmv_feasible"] is False
    assert res["rank_deficient_p30_n10"]["lw_cond"] < 50.0
    assert res["rank_deficient_p30_n10"]["nlw_cond"] < 50.0

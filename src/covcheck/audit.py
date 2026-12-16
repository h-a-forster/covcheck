"""Differential numerical audit against exact rational references and edge-case stress suite."""

from __future__ import annotations

import math
import warnings
from fractions import Fraction
from typing import Any

import numpy as np
from sklearn.covariance import (
    ShrunkCovariance,
    empirical_covariance,
    ledoit_wolf,
    ledoit_wolf_shrinkage,
    oas,
)
from statsmodels.stats.correlation_tools import cov_nearest

from covcheck.dgps import ar1_toeplitz_model, sample_gaussian, single_factor_spike_model
from covcheck.estimators import (
    analytical_nonlinear_shrinkage,
    mp_clipped_covariance,
    nearest_psd_frobenius,
    safe_ledoit_wolf,
    safe_oas_chen2010,
)
from covcheck.exact import (
    exact_gmv_risk_ratio,
    exact_ledoit_wolf,
    exact_oas,
    exact_sample_covariance,
    exact_shrunk_covariance,
    fraction_matrix_to_float,
)
from covcheck.metrics import condition_number, gmv_risk_ratio


def _rel_frob_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b, "fro"))
    if denom == 0.0:
        return float(np.linalg.norm(a - b, "fro"))
    return float(np.linalg.norm(a - b, "fro")) / denom


def audit_exact_baseline(seed: int = 202601) -> dict[str, Any]:
    """Compare library outputs against exact rational references on well-scaled matrices."""
    rng = np.random.default_rng(seed)
    shapes = [(10, 4), (15, 6), (25, 8), (8, 12)]  # includes p > n

    max_emp_ddof0_err = 0.0
    max_np_ddof1_err = 0.0
    max_lw_alpha_err = 0.0
    max_lw_cov_err = 0.0
    max_shrunk_cov_err = 0.0
    max_oas_sk_alpha_err = 0.0
    max_oas_sk_cov_err = 0.0
    ddof_gaps: list[dict[str, Any]] = []

    for n, p in shapes:
        model = ar1_toeplitz_model(p, rho=0.65)
        for rep in range(5):
            x = sample_gaussian(model, n, rng) + 1.5

            # Sample covariance ddof=0 & ddof=1
            s0_ref = fraction_matrix_to_float(exact_sample_covariance(x, ddof=0))
            s1_ref = fraction_matrix_to_float(exact_sample_covariance(x, ddof=1))
            s0_sk = empirical_covariance(x)
            s1_np = np.cov(x, rowvar=False, ddof=1)

            max_emp_ddof0_err = max(max_emp_ddof0_err, _rel_frob_err(s0_sk, s0_ref))
            max_np_ddof1_err = max(max_np_ddof1_err, _rel_frob_err(s1_np, s1_ref))

            # Ledoit-Wolf exact lw2004 vs sklearn
            lw_ref = exact_ledoit_wolf(x, variant="lw2004")
            cov_lw, alpha_lw = ledoit_wolf(x)
            max_lw_alpha_err = max(max_lw_alpha_err, abs(alpha_lw - lw_ref.shrinkage_float()))
            max_lw_cov_err = max(max_lw_cov_err, _rel_frob_err(cov_lw, lw_ref.covariance_float()))

            # ShrunkCovariance(0.25) vs exact rational
            sc_ref = fraction_matrix_to_float(
                exact_shrunk_covariance(exact_sample_covariance(x, ddof=0), Fraction(1, 4))
            )
            sc_sk = ShrunkCovariance(shrinkage=0.25).fit(x).covariance_
            max_shrunk_cov_err = max(max_shrunk_cov_err, _rel_frob_err(sc_sk, sc_ref))

            # OAS exact sklearn-formula vs sklearn float64
            oas_sk_ref = exact_oas(x, variant="sklearn")
            cov_oas, alpha_oas = oas(x)
            max_oas_sk_alpha_err = max(
                max_oas_sk_alpha_err, abs(alpha_oas - oas_sk_ref.shrinkage_float())
            )
            max_oas_sk_cov_err = max(
                max_oas_sk_cov_err, _rel_frob_err(cov_oas, oas_sk_ref.covariance_float())
            )

            if rep == 0:
                lw_ddof1_ref = exact_ledoit_wolf(x, variant="lw_ddof1")
                ddof_gaps.append(
                    {
                        "n": n,
                        "p": p,
                        "emp_rel_gap_1_over_n": _rel_frob_err(s0_sk, s1_np),
                        "exact_1_over_n": 1.0 / n,
                        "lw2004_vs_ddof1_alpha_diff": abs(
                            lw_ref.shrinkage_float() - lw_ddof1_ref.shrinkage_float()
                        ),
                        "lw2004_vs_ddof1_cov_rel_gap": _rel_frob_err(
                            lw_ref.covariance_float(), lw_ddof1_ref.covariance_float()
                        ),
                    }
                )

    return {
        "n_matrices_tested": len(shapes) * 5,
        "shapes": shapes,
        "max_empirical_ddof0_rel_frob_err": max_emp_ddof0_err,
        "max_numpy_ddof1_rel_frob_err": max_np_ddof1_err,
        "max_ledoit_wolf_alpha_abs_err": max_lw_alpha_err,
        "max_ledoit_wolf_cov_rel_frob_err": max_lw_cov_err,
        "max_shrunk_fixed_cov_rel_frob_err": max_shrunk_cov_err,
        "max_oas_sklearn_formula_alpha_abs_err": max_oas_sk_alpha_err,
        "max_oas_sklearn_formula_cov_rel_frob_err": max_oas_sk_cov_err,
        "ddof_scaling_gaps": ddof_gaps,
    }


def audit_oas_formula_divergence(seed: int = 202602) -> dict[str, Any]:
    """Quantify exact formula divergence between Chen et al. (2010) Eq. 23 and sklearn OAS."""
    rng = np.random.default_rng(seed)
    n = 25
    dims = [2, 3, 5, 10, 20, 50]
    rows: list[dict[str, Any]] = []

    for p in dims:
        model = ar1_toeplitz_model(p, rho=0.75)
        alpha_chen_list: list[float] = []
        alpha_sk_list: list[float] = []
        abs_diffs: list[float] = []
        rel_diffs: list[float] = []
        cov_rel_diffs: list[float] = []
        exact_verified_err = 0.0

        for rep in range(50):
            x = sample_gaussian(model, n, rng)
            est_chen = safe_oas_chen2010(x, omit_two_over_p=False)
            cov_sk, alpha_sk = oas(x)
            assert est_chen.shrinkage is not None
            a_c = est_chen.shrinkage
            a_s = float(alpha_sk)
            alpha_chen_list.append(a_c)
            alpha_sk_list.append(a_s)
            abs_diffs.append(a_s - a_c)
            if a_c > 0:
                rel_diffs.append((a_s - a_c) / a_c)
            cov_rel_diffs.append(_rel_frob_err(cov_sk, est_chen.covariance))

            # Cross-check exact rational reference on first 3 replicates when p <= 10
            if rep < 3 and p <= 10:
                ex_chen = exact_oas(x, variant="chen2010")
                ex_sk = exact_oas(x, variant="sklearn")
                exact_verified_err = max(
                    exact_verified_err,
                    abs(a_c - ex_chen.shrinkage_float()),
                    abs(a_s - ex_sk.shrinkage_float()),
                )

        rows.append(
            {
                "p": p,
                "n": n,
                "mean_alpha_chen2010": float(np.mean(alpha_chen_list)),
                "mean_alpha_sklearn": float(np.mean(alpha_sk_list)),
                "mean_abs_inflation": float(np.mean(abs_diffs)),
                "max_abs_inflation": float(np.max(np.abs(abs_diffs))),
                "mean_rel_inflation_pct": 100.0 * float(np.mean(rel_diffs)) if rel_diffs else 0.0,
                "mean_cov_rel_frob_gap_pct": 100.0 * float(np.mean(cov_rel_diffs)),
                "exact_rational_max_err": exact_verified_err if p <= 10 else None,
            }
        )

    return {"n": n, "rho": 0.75, "replicates_per_p": 50, "by_dimension": rows}


def audit_oas_whitened_explosion(n_trials: int = 200, n: int = 50, p: int = 10) -> dict[str, Any]:
    """Audit sklearn.covariance.oas on PCA-whitened matrices where exact S = I_p."""
    neg_shrink_count = 0
    indefinite_count = 0
    safe_fail_count = 0
    lw_fail_count = 0
    worst_shrinkage = 1.0
    worst_min_eig = 1.0
    example_case: dict[str, Any] | None = None

    for seed in range(n_trials):
        rng = np.random.default_rng(10_000 + seed)
        x = rng.standard_normal((n, p))
        xc = x - x.mean(axis=0, keepdims=True)
        u, _, _ = np.linalg.svd(xc, full_matrices=False)
        x_white = u * math.sqrt(n)  # Sample cov (ddof=0) is mathematically I_p

        cov_sk, alpha_sk = oas(x_white)
        eigs_sk = np.linalg.eigvalsh(0.5 * (cov_sk + cov_sk.T))
        min_eig = float(eigs_sk[0])
        max_eig = float(eigs_sk[-1])

        if alpha_sk < 0.0 or alpha_sk > 1.0 or not math.isfinite(alpha_sk):
            neg_shrink_count += 1
        if min_eig < 0.0:
            indefinite_count += 1
        if alpha_sk < worst_shrinkage:
            worst_shrinkage = float(alpha_sk)
        if min_eig < worst_min_eig:
            worst_min_eig = min_eig
            example_case = {
                "seed": 10_000 + seed,
                "sklearn_oas_shrinkage": float(alpha_sk),
                "sklearn_oas_min_eig": min_eig,
                "sklearn_oas_max_eig": max_eig,
                "sklearn_oas_frob_err_from_I": float(np.linalg.norm(cov_sk - np.eye(p), "fro")),
            }

        # Verify safe_oas_chen2010 and sklearn ledoit_wolf on the exact same matrix
        res_safe = safe_oas_chen2010(x_white)
        assert res_safe.shrinkage is not None
        if (
            not (0.0 <= res_safe.shrinkage <= 1.0)
            or np.linalg.eigvalsh(res_safe.covariance).min() <= 0.0
        ):
            safe_fail_count += 1

        cov_lw, alpha_lw = ledoit_wolf(x_white)
        if not (0.0 <= alpha_lw <= 1.0) or np.linalg.eigvalsh(cov_lw).min() <= 0.0:
            lw_fail_count += 1

    return {
        "n_trials": n_trials,
        "n": n,
        "p": p,
        "sklearn_oas_negative_shrinkage_count": neg_shrink_count,
        "sklearn_oas_negative_shrinkage_rate_pct": 100.0 * neg_shrink_count / n_trials,
        "sklearn_oas_indefinite_cov_count": indefinite_count,
        "sklearn_oas_indefinite_cov_rate_pct": 100.0 * indefinite_count / n_trials,
        "sklearn_oas_worst_shrinkage": worst_shrinkage,
        "sklearn_oas_worst_min_eig": worst_min_eig,
        "safe_oas_failure_count": safe_fail_count,
        "sklearn_lw_failure_count": lw_fail_count,
        "worst_example": example_case,
    }


def audit_extreme_scales(seed: int = 202603) -> dict[str, Any]:
    """Test scale invariance across 1e-100 .. 1e100 against exact Fraction references."""
    rng = np.random.default_rng(seed)
    model = ar1_toeplitz_model(5, rho=0.7)
    x_base = sample_gaussian(model, 20, rng)

    exact_lw = exact_ledoit_wolf(x_base, variant="lw2004")
    exact_o_sk = exact_oas(x_base, variant="sklearn")
    exact_o_chen = exact_oas(x_base, variant="chen2010")
    base_nlw = analytical_nonlinear_shrinkage(x_base)

    scales = [1e-100, 1e-80, 1e-20, 1.0, 1e20, 1e80, 1e100]
    results: list[dict[str, Any]] = []

    for scale in scales:
        xs = x_base * scale
        row: dict[str, Any] = {
            "scale": scale,
            "exact_lw_shrinkage": exact_lw.shrinkage_float(),
            "exact_oas_sklearn_shrinkage": exact_o_sk.shrinkage_float(),
            "exact_oas_chen2010_shrinkage": exact_o_chen.shrinkage_float(),
        }

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                cov_lw, a_lw = ledoit_wolf(xs)
                row["sklearn_lw_status"] = "ok" if np.all(np.isfinite(cov_lw)) else "non_finite"
                row["sklearn_lw_shrinkage"] = float(a_lw) if math.isfinite(a_lw) else None
                row["sklearn_lw_alpha_err"] = (
                    abs(float(a_lw) - exact_lw.shrinkage_float()) if math.isfinite(a_lw) else None
                )
            except Exception as exc:
                row["sklearn_lw_status"] = f"error:{type(exc).__name__}"
                row["sklearn_lw_shrinkage"] = None
                row["sklearn_lw_alpha_err"] = None

            try:
                cov_o, a_o = oas(xs)
                row["sklearn_oas_status"] = "ok" if np.all(np.isfinite(cov_o)) else "non_finite"
                row["sklearn_oas_shrinkage"] = float(a_o) if math.isfinite(a_o) else None
                row["sklearn_oas_alpha_err"] = (
                    abs(float(a_o) - exact_o_sk.shrinkage_float()) if math.isfinite(a_o) else None
                )
            except Exception as exc:
                row["sklearn_oas_status"] = f"error:{type(exc).__name__}"
                row["sklearn_oas_shrinkage"] = None
                row["sklearn_oas_alpha_err"] = None

        res_slw = safe_ledoit_wolf(xs)
        res_soas = safe_oas_chen2010(xs)
        cov_nlw = analytical_nonlinear_shrinkage(xs)
        assert res_slw.shrinkage is not None and res_soas.shrinkage is not None

        row["safe_lw_alpha_err"] = abs(res_slw.shrinkage - exact_lw.shrinkage_float())
        row["safe_oas_chen_alpha_err"] = abs(res_soas.shrinkage - exact_o_chen.shrinkage_float())
        row["nlw_rescaled_rel_frob_err"] = _rel_frob_err(cov_nlw / (scale * scale), base_nlw)
        results.append(row)

    return {"scales": results}


def audit_edge_cases(seed: int = 202604) -> dict[str, Any]:
    """Audit antipodal rows, constant/collinear columns, rank-deficient p>n, high-mean offset,
    single-factor spike, ill-conditioned exact GMV, and statsmodels cov_nearest distortion."""
    rng = np.random.default_rng(seed)

    # 1. Antipodal rows: exact beta == 0 -> sklearn ledoit_wolf negative shrinkage rate
    lw_neg_count = 0
    lw_most_neg = 0.0
    for s in range(100):
        v = np.random.default_rng(20_000 + s).standard_normal(5)
        x_anti = np.vstack([v, -v, v, -v])
        sh = float(ledoit_wolf_shrinkage(x_anti, assume_centered=True))
        if sh < 0.0:
            lw_neg_count += 1
            lw_most_neg = min(lw_most_neg, sh)

    # 2. Constant column and collinear column
    x_base = rng.standard_normal((30, 6))
    x_const = x_base.copy()
    x_const[:, 0] = 5.0
    s_const = empirical_covariance(x_const)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _ = cov_nearest(s_const)
            sm_const_status = "ok"
        except Exception as exc:
            sm_const_status = f"error:{type(exc).__name__}"

    cov_lw_const, a_lw_const = ledoit_wolf(x_const)
    cov_oas_const, a_oas_const = oas(x_const)
    cov_nlw_const = analytical_nonlinear_shrinkage(x_const)
    cov_mp_const = mp_clipped_covariance(x_const)

    x_col = x_base.copy()
    x_col[:, 1] = 2.0 * x_col[:, 0]
    s_col = empirical_covariance(x_col)
    cov_lw_col, a_lw_col = ledoit_wolf(x_col)
    cov_oas_col, a_oas_col = oas(x_col)
    cov_nlw_col = analytical_nonlinear_shrinkage(x_col)

    # 3. Rank-deficient p > n (p=30, n=10)
    x_high = rng.standard_normal((10, 30))
    s_high = empirical_covariance(x_high)
    cov_lw_high, a_lw_high = ledoit_wolf(x_high)
    cov_oas_high, a_oas_high = oas(x_high)
    cov_nlw_high = analytical_nonlinear_shrinkage(x_high)
    cov_mp_high = mp_clipped_covariance(x_high)

    # 4. High-mean offset (X + 1e9)
    x_small = rng.standard_normal((20, 5))
    x_off = x_small + 1e9
    exact_unshifted = exact_ledoit_wolf(x_small, variant="lw2004")
    exact_shifted_inputs = exact_ledoit_wolf(x_off, variant="lw2004")
    cov_lw_off, a_lw_off = ledoit_wolf(x_off)

    # 5. Non-PSD heteroskedastic distortion: statsmodels cov_nearest vs exact Higham Frobenius
    non_psd_rows: list[dict[str, Any]] = []
    for var_ratio in (1.0, 1e2, 1e4, 1e6):
        s_big = math.sqrt(var_ratio)
        # Symmetric matrix with variances [var_ratio, 1, 1] and a negative eigenvalue
        a_mat = np.array(
            [
                [var_ratio, s_big, s_big],
                [s_big, 1.0, -0.5],
                [s_big, -0.5, 1.0],
            ],
            dtype=np.float64,
        )
        min_eig_in = float(np.linalg.eigvalsh(a_mat)[0])
        proj_frob = nearest_psd_frobenius(a_mat)
        dist_frob = float(np.linalg.norm(proj_frob - a_mat, "fro"))

        with warnings.catch_warnings(record=True) as w_clip:
            warnings.simplefilter("always")
            proj_sm_clip = cov_nearest(a_mat, method="clipped")
        dist_sm_clip = float(np.linalg.norm(proj_sm_clip - a_mat, "fro"))

        with warnings.catch_warnings(record=True) as w_near:
            warnings.simplefilter("always")
            proj_sm_near = cov_nearest(a_mat, method="nearest")
        dist_sm_near = float(np.linalg.norm(proj_sm_near - a_mat, "fro"))

        non_psd_rows.append(
            {
                "variance_ratio": var_ratio,
                "input_min_eig": min_eig_in,
                "higham_frob_dist": dist_frob,
                "sm_clipped_frob_dist": dist_sm_clip,
                "sm_clipped_distortion_ratio": dist_sm_clip / dist_frob,
                "sm_clipped_min_eig": float(np.linalg.eigvalsh(proj_sm_clip)[0]),
                "sm_nearest_frob_dist": dist_sm_near,
                "sm_nearest_distortion_ratio": dist_sm_near / dist_frob,
                "sm_nearest_min_eig": float(np.linalg.eigvalsh(proj_sm_near)[0]),
                "sm_nearest_warnings": len(w_near),
                "sm_clipped_warnings": len(w_clip),
            }
        )

    # 6. Exact rational GMV vs float64 GMV on ill-conditioned rational matrices
    gmv_cond_rows: list[dict[str, Any]] = []
    for kappa_exp in (4, 8, 12):
        kappa_val = 10**kappa_exp
        # Exact rational orthogonal-like rotation via Givens/Householder with rational entries:
        # H = I - 2 u u^T / (u^T u), u = [1, 2, 1, -1] => exact rational orthogonal matrix!
        u_vec = [Fraction(1), Fraction(2), Fraction(1), Fraction(-1)]
        u_norm_sq = sum(v * v for v in u_vec)
        h_mat = [
            [
                (Fraction(1) if i == j else Fraction(0))
                - Fraction(2) * u_vec[i] * u_vec[j] / u_norm_sq
                for j in range(4)
            ]
            for i in range(4)
        ]
        # True eigenvalues: [1, 10^(k/3), 10^(2k/3), 10^k] -> integer powers!
        d_true = [
            Fraction(1),
            Fraction(10 ** (kappa_exp // 3)),
            Fraction(10 ** (2 * kappa_exp // 3)),
            Fraction(kappa_val),
        ]
        # Perturbed estimate eigenvalues slightly off by 10%
        d_hat = [
            Fraction(11, 10),
            d_true[1] * Fraction(9, 10),
            d_true[2] * Fraction(11, 10),
            d_true[3] * Fraction(95, 100),
        ]

        def _rot(
            diag_vals: list[Fraction], rot_mat: list[list[Fraction]] = h_mat
        ) -> list[list[Fraction]]:
            return [
                [
                    sum(
                        (rot_mat[i][m] * diag_vals[m] * rot_mat[j][m] for m in range(4)),
                        Fraction(0),
                    )
                    for j in range(4)
                ]
                for i in range(4)
            ]

        sig_true_f = _rot(d_true)
        sig_hat_f = _rot(d_hat)
        ex_gmv = exact_gmv_risk_ratio(sig_hat_f, sig_true_f)
        fl_ratio = gmv_risk_ratio(
            fraction_matrix_to_float(sig_hat_f), fraction_matrix_to_float(sig_true_f)
        )
        gmv_cond_rows.append(
            {
                "kappa": float(kappa_val),
                "exact_risk_ratio": ex_gmv.risk_ratio_float,
                "float64_risk_ratio": fl_ratio,
                "abs_err": abs(fl_ratio - ex_gmv.risk_ratio_float),
            }
        )

    # 7. Single-factor spike eigenvalue preservation test (p=50, n=100, spike=50)
    spike_model = single_factor_spike_model(50, spike=50.0, seed=707)
    x_spike = sample_gaussian(spike_model, 100, np.random.default_rng(708))
    true_top = float(np.linalg.eigvalsh(spike_model.sigma)[-1])
    s_sp_emp = np.cov(x_spike, rowvar=False, ddof=1)
    s_sp_lw, a_sp_lw = ledoit_wolf(x_spike)
    s_sp_oas, a_sp_oas = oas(x_spike)
    s_sp_nlw = analytical_nonlinear_shrinkage(x_spike)
    s_sp_mp = mp_clipped_covariance(x_spike)

    def _spec_summary(mat: np.ndarray) -> dict[str, float]:
        ev = np.linalg.eigvalsh(0.5 * (mat + mat.T))
        return {
            "top_eig": float(ev[-1]),
            "top_eig_rel_err_pct": 100.0 * (float(ev[-1]) - true_top) / true_top,
            "min_eig": float(ev[0]),
            "condition_number": condition_number(mat),
            "gmv_risk_ratio": gmv_risk_ratio(
                mat, spike_model.sigma, spike_model.oracle_gmv_variance
            ),
        }

    return {
        "antipodal_lw_negative": {
            "n_trials": 100,
            "negative_shrinkage_count": lw_neg_count,
            "most_negative_shrinkage": lw_most_neg,
        },
        "constant_column": {
            "statsmodels_cov_nearest_status": sm_const_status,
            "emp_min_eig": float(np.linalg.eigvalsh(s_const)[0]),
            "lw_shrinkage": float(a_lw_const),
            "lw_min_eig": float(np.linalg.eigvalsh(cov_lw_const)[0]),
            "oas_shrinkage": float(a_oas_const),
            "oas_min_eig": float(np.linalg.eigvalsh(cov_oas_const)[0]),
            "nlw_min_eig": float(np.linalg.eigvalsh(cov_nlw_const)[0]),
            "mp_min_eig": float(np.linalg.eigvalsh(cov_mp_const)[0]),
        },
        "collinear_columns": {
            "emp_min_eig": float(np.linalg.eigvalsh(s_col)[0]),
            "lw_shrinkage": float(a_lw_col),
            "lw_cond": condition_number(cov_lw_col),
            "oas_shrinkage": float(a_oas_col),
            "oas_cond": condition_number(cov_oas_col),
            "nlw_cond": condition_number(cov_nlw_col),
        },
        "rank_deficient_p30_n10": {
            "emp_min_eig": float(np.linalg.eigvalsh(s_high)[0]),
            "emp_gmv_feasible": gmv_risk_ratio(s_high, np.eye(30))
            == gmv_risk_ratio(s_high, np.eye(30)),
            "lw_shrinkage": float(a_lw_high),
            "lw_cond": condition_number(cov_lw_high),
            "oas_shrinkage": float(a_oas_high),
            "oas_cond": condition_number(cov_oas_high),
            "nlw_cond": condition_number(cov_nlw_high),
            "mp_cond": condition_number(cov_mp_high),
        },
        "high_mean_offset_1e9": {
            "sklearn_vs_exact_on_shifted_inputs_rel_frob_err": _rel_frob_err(
                cov_lw_off, exact_shifted_inputs.covariance_float()
            ),
            "exact_shifted_vs_exact_unshifted_rel_frob_err": _rel_frob_err(
                exact_shifted_inputs.covariance_float(), exact_unshifted.covariance_float()
            ),
            "sklearn_lw_alpha_shifted": float(a_lw_off),
            "exact_lw_alpha_unshifted": exact_unshifted.shrinkage_float(),
        },
        "non_psd_nearest_distortion": non_psd_rows,
        "ill_conditioned_exact_gmv": gmv_cond_rows,
        "single_factor_spike": {
            "p": 50,
            "n": 100,
            "true_top_eig": true_top,
            "true_min_eig": 1.0,
            "sample_ddof1": _spec_summary(s_sp_emp),
            "ledoit_wolf": {**_spec_summary(s_sp_lw), "shrinkage": float(a_sp_lw)},
            "oas": {**_spec_summary(s_sp_oas), "shrinkage": float(a_sp_oas)},
            "nonlinear_lw2020": _spec_summary(s_sp_nlw),
            "mp_clip": _spec_summary(s_sp_mp),
        },
    }


def run_full_audit() -> dict[str, Any]:
    """Execute the complete deterministic differential numerical audit."""
    return {
        "exact_baseline": audit_exact_baseline(),
        "oas_formula_divergence": audit_oas_formula_divergence(),
        "oas_whitened_explosion": audit_oas_whitened_explosion(),
        "extreme_scales": audit_extreme_scales(),
        "edge_cases": audit_edge_cases(),
    }

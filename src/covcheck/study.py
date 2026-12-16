"""High-dimensional, heavy-tail, ill-conditioned, and robust Monte Carlo study engine."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.covariance import MinCovDet, empirical_covariance, ledoit_wolf, oas

from covcheck.dgps import (
    CovarianceModel,
    ar1_toeplitz_model,
    exact_student_t_kurtosis_multiplier,
    ill_conditioned_model,
    sample_contaminated_gaussian,
    sample_gaussian,
    sample_student_t,
    single_factor_spike_model,
    spiked_factor_model,
)
from covcheck.estimators import (
    analytical_nonlinear_shrinkage,
    mp_clipped_covariance,
    safe_oas_chen2010,
)
from covcheck.metrics import (
    bootstrap_mean_ci,
    bootstrap_prial_ci,
    condition_number,
    frobenius_error_sq,
    gmv_risk_ratio,
    stein_loss,
)

EstimatorFn = Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], float | None]]


def _float_oracle_linear_shrinkage(
    s_mat: NDArray[np.float64], sigma_true: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    """Finite-sample oracle linear shrinkage minimizing ||(1-a)S + a*mu*I - Sigma||_F^2."""
    p = s_mat.shape[0]
    mu = float(np.trace(s_mat)) / p
    diff_f = s_mat.copy()
    diff_f[np.diag_indices(p)] -= mu
    den = float(np.sum(diff_f * diff_f))
    if den <= 0.0:
        alpha = 0.0
    else:
        num = float(np.sum((s_mat - sigma_true) * diff_f))
        alpha = min(1.0, max(0.0, num / den))
    cov = (1.0 - alpha) * s_mat
    cov[np.diag_indices(p)] += alpha * mu
    return cov, alpha


def _make_sampler(
    model: CovarianceModel, n: int
) -> Callable[[np.random.Generator], NDArray[np.float64]]:
    def _sample(rng: np.random.Generator) -> NDArray[np.float64]:
        return sample_gaussian(model, n, rng)

    return _sample


def _wrap_sample_ddof1(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], float | None]:
    return np.asarray(np.atleast_2d(np.cov(x, rowvar=False, ddof=1)), dtype=np.float64), None


def _wrap_sample_ddof0(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], float | None]:
    return np.asarray(empirical_covariance(x), dtype=np.float64), None


def _make_standard_estimators(include_ddof0: bool = True) -> dict[str, EstimatorFn]:
    ests: dict[str, EstimatorFn] = {
        "sample_ddof1": _wrap_sample_ddof1,
    }
    if include_ddof0:
        ests["sample_ddof0"] = _wrap_sample_ddof0
    ests["sklearn_lw"] = _wrap_lw
    ests["sklearn_oas"] = _wrap_oas
    ests["oas_chen2010"] = _wrap_oas_chen
    ests["nonlinear_lw2020"] = lambda x: (analytical_nonlinear_shrinkage(x), None)
    ests["mp_clip"] = lambda x: (mp_clipped_covariance(x), None)
    return ests


def _wrap_lw(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    c, a = ledoit_wolf(x)
    return np.asarray(c, dtype=np.float64), float(a)


def _wrap_oas(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    c, a = oas(x)
    return np.asarray(c, dtype=np.float64), float(a)


def _wrap_oas_chen(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    res = safe_oas_chen2010(x, omit_two_over_p=False)
    assert res.shrinkage is not None
    return res.covariance, res.shrinkage


def _wrap_mcd(x: NDArray[np.float64], seed: int) -> tuple[NDArray[np.float64], float | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = MinCovDet(random_state=seed).fit(x)
    return np.asarray(est.covariance_, dtype=np.float64), None


def _evaluate_cell(
    *,
    cell_name: str,
    model: CovarianceModel,
    n: int,
    sampler: Callable[[np.random.Generator], NDArray[np.float64]],
    estimators: dict[str, EstimatorFn],
    replicates: int,
    seed: int,
    n_boot: int = 2000,
    include_oracle_linear: bool = False,
    include_mcd: bool = False,
) -> dict[str, Any]:
    """Run R Monte Carlo replicates for one (DGP, n, p) cell and compute bootstrap CIs."""
    rng = np.random.default_rng(seed)
    p = model.sigma.shape[0]
    est_names = list(estimators.keys())
    if include_oracle_linear:
        est_names.append("oracle_linear")
    if include_mcd:
        est_names.append("sklearn_mcd")

    frob_sq: dict[str, NDArray[np.float64]] = {
        k: np.empty(replicates, dtype=np.float64) for k in est_names
    }
    stein: dict[str, NDArray[np.float64]] = {
        k: np.empty(replicates, dtype=np.float64) for k in est_names
    }
    cond: dict[str, NDArray[np.float64]] = {
        k: np.empty(replicates, dtype=np.float64) for k in est_names
    }
    gmv: dict[str, NDArray[np.float64]] = {
        k: np.empty(replicates, dtype=np.float64) for k in est_names
    }
    shrinkage_vals: dict[str, list[float]] = {k: [] for k in est_names}

    for r in range(replicates):
        x = sampler(rng)
        for name, fn in estimators.items():
            cov_hat, alpha = fn(x)
            frob_sq[name][r] = frobenius_error_sq(cov_hat, model.sigma)
            stein[name][r] = stein_loss(cov_hat, model.sigma)
            cond[name][r] = condition_number(cov_hat)
            gmv[name][r] = gmv_risk_ratio(cov_hat, model.sigma, model.oracle_gmv_variance)
            if alpha is not None:
                shrinkage_vals[name].append(alpha)

        if include_oracle_linear:
            s0 = np.asarray(empirical_covariance(x), dtype=np.float64)
            cov_or, alpha_or = _float_oracle_linear_shrinkage(s0, model.sigma)
            frob_sq["oracle_linear"][r] = frobenius_error_sq(cov_or, model.sigma)
            stein["oracle_linear"][r] = stein_loss(cov_or, model.sigma)
            cond["oracle_linear"][r] = condition_number(cov_or)
            gmv["oracle_linear"][r] = gmv_risk_ratio(cov_or, model.sigma, model.oracle_gmv_variance)
            shrinkage_vals["oracle_linear"].append(alpha_or)

        if include_mcd:
            cov_mcd, _ = _wrap_mcd(x, seed=seed + r)
            frob_sq["sklearn_mcd"][r] = frobenius_error_sq(cov_mcd, model.sigma)
            stein["sklearn_mcd"][r] = stein_loss(cov_mcd, model.sigma)
            cond["sklearn_mcd"][r] = condition_number(cov_mcd)
            gmv["sklearn_mcd"][r] = gmv_risk_ratio(cov_mcd, model.sigma, model.oracle_gmv_variance)

    baseline = frob_sq["sample_ddof1"]
    summary: dict[str, Any] = {}
    for idx, name in enumerate(est_names):
        bseed = seed * 31 + idx + 7
        prial_ci = bootstrap_prial_ci(frob_sq[name], baseline, n_boot=n_boot, seed=bseed)
        frob_ci = bootstrap_mean_ci(frob_sq[name], n_boot=n_boot, seed=bseed + 1)
        stein_ci = bootstrap_mean_ci(stein[name], n_boot=n_boot, seed=bseed + 2)
        cond_med_ci = bootstrap_mean_ci(cond[name], n_boot=n_boot, seed=bseed + 3, stat="median")
        gmv_ci = bootstrap_mean_ci(gmv[name], n_boot=n_boot, seed=bseed + 4)
        pd_rate = 100.0 * float(np.mean(np.isfinite(gmv[name])))

        entry: dict[str, Any] = {
            "prial_pct": prial_ci.to_dict(),
            "frob_mse": frob_ci.to_dict(),
            "stein_loss": stein_ci.to_dict(),
            "median_cond": cond_med_ci.to_dict(),
            "gmv_risk_ratio": gmv_ci.to_dict(),
            "pd_feasible_pct": pd_rate,
        }
        if shrinkage_vals[name]:
            sh_arr = np.array(shrinkage_vals[name], dtype=np.float64)
            entry["shrinkage"] = bootstrap_mean_ci(sh_arr, n_boot=n_boot, seed=bseed + 5).to_dict()
        summary[name] = entry

    cell_out: dict[str, Any] = {
        "cell": cell_name,
        "model": model.name,
        "p": p,
        "n": n,
        "p_over_n": p / n,
        "replicates": replicates,
        "true_condition_number": model.condition_number,
        "oracle_gmv_variance": model.oracle_gmv_variance,
        "estimators": summary,
    }

    # If both oas_chen2010 and sklearn_oas are present, compute paired PRIAL difference CI
    if "oas_chen2010" in frob_sq and "sklearn_oas" in frob_sq:
        boot_rng = np.random.default_rng(seed + 999)
        b_idx = boot_rng.integers(0, replicates, size=(n_boot, replicates))
        base_b = np.mean(baseline[b_idx], axis=1)
        p_chen_b = 100.0 * (1.0 - np.mean(frob_sq["oas_chen2010"][b_idx], axis=1) / base_b)
        p_sk_b = 100.0 * (1.0 - np.mean(frob_sq["sklearn_oas"][b_idx], axis=1) / base_b)
        diff_b = p_chen_b - p_sk_b
        diff_pt = 100.0 * (
            1.0 - float(np.mean(frob_sq["oas_chen2010"])) / float(np.mean(baseline))
        ) - 100.0 * (1.0 - float(np.mean(frob_sq["sklearn_oas"])) / float(np.mean(baseline)))
        cell_out["paired_oas_chen_minus_sklearn_prial_pct"] = {
            "estimate": diff_pt,
            "se": float(np.std(diff_b, ddof=1)),
            "ci_low": float(np.quantile(diff_b, 0.025)),
            "ci_high": float(np.quantile(diff_b, 0.975)),
        }

    return cell_out


def run_full_study(
    *,
    replicates: int = 500,
    n_boot: int = 2000,
    base_seed: int = 202600,
) -> dict[str, Any]:
    """Run all five Monte Carlo study panels and return structured results."""
    t_start = time.perf_counter()

    # Panel A: High-dimensional aspect ratios p/n in {0.1, 0.5, 0.9, 1.5, 3.0}
    p_hd = 45
    model_ar1_hd = ar1_toeplitz_model(p_hd, rho=0.7)
    est_std = _make_standard_estimators(include_ddof0=True)
    panel_a: list[dict[str, Any]] = []
    for i, (ratio_label, n_val) in enumerate(
        [("0.1", 450), ("0.5", 90), ("0.9", 50), ("1.5", 30), ("3.0", 15)]
    ):
        panel_a.append(
            _evaluate_cell(
                cell_name=f"hd_ar1_pn_{ratio_label}",
                model=model_ar1_hd,
                n=n_val,
                sampler=_make_sampler(model_ar1_hd, n_val),
                estimators=est_std,
                replicates=replicates,
                seed=base_seed + 100 + i,
                n_boot=n_boot,
                include_oracle_linear=True,
            )
        )

    # Panel B: Heavy-tailed elliptical breakdown (Gaussian vs Student-t5 vs Student-t3)
    p_ht, n_ht = 40, 80
    model_ar1_ht = ar1_toeplitz_model(p_ht, rho=0.7)
    est_ht = _make_standard_estimators(include_ddof0=False)
    panel_b: list[dict[str, Any]] = []
    ht_specs: list[
        tuple[str, float | None, Callable[[np.random.Generator], NDArray[np.float64]]]
    ] = [
        ("gaussian", None, lambda rng: sample_gaussian(model_ar1_ht, n_ht, rng)),
        ("student_t5", 5.0, lambda rng: sample_student_t(model_ar1_ht, n_ht, 5.0, rng)),
        ("student_t3", 3.0, lambda rng: sample_student_t(model_ar1_ht, n_ht, 3.0, rng)),
    ]
    for i, (dist_name, df_val, samp_fn) in enumerate(ht_specs):
        cell = _evaluate_cell(
            cell_name=f"heavytail_{dist_name}",
            model=model_ar1_ht,
            n=n_ht,
            sampler=samp_fn,
            estimators=est_ht,
            replicates=replicates,
            seed=base_seed + 200 + i,
            n_boot=n_boot,
            include_oracle_linear=True,
        )
        cell["distribution"] = dist_name
        cell["df"] = df_val
        cell["elliptical_fourth_moment_multiplier"] = (
            1.0
            if df_val is None
            else (None if df_val <= 4.0 else exact_student_t_kurtosis_multiplier(df_val))
        )
        panel_b.append(cell)

    # Panel C: Spiked factor models & ill-conditioned spectra (kappa = 1e4, 1e6, 1e8)
    p_sp, n_sp = 40, 80
    panel_c_models: list[tuple[str, CovarianceModel]] = [
        ("spiked_3factor", spiked_factor_model(p_sp, spikes=(30.0, 12.0, 6.0), seed=101)),
        ("single_spike_50", single_factor_spike_model(p_sp, spike=50.0, seed=202)),
        ("illcond_1e4", ill_conditioned_model(p_sp, kappa=1e4, seed=303)),
        ("illcond_1e6", ill_conditioned_model(p_sp, kappa=1e6, seed=304)),
        ("illcond_1e8", ill_conditioned_model(p_sp, kappa=1e8, seed=305)),
    ]
    panel_c: list[dict[str, Any]] = []
    for i, (cname, mod) in enumerate(panel_c_models):
        panel_c.append(
            _evaluate_cell(
                cell_name=cname,
                model=mod,
                n=n_sp,
                sampler=_make_sampler(mod, n_sp),
                estimators=est_ht,
                replicates=replicates,
                seed=base_seed + 300 + i,
                n_boot=n_boot,
                include_oracle_linear=True,
            )
        )

    # Panel D: Small-p OAS Chen (2010) Eq. (23) vs sklearn omitted-2/p
    n_small = 20
    est_small: dict[str, EstimatorFn] = {
        "sample_ddof1": _wrap_sample_ddof1,
        "sample_ddof0": _wrap_sample_ddof0,
        "sklearn_lw": _wrap_lw,
        "sklearn_oas": _wrap_oas,
        "oas_chen2010": _wrap_oas_chen,
    }
    panel_d: list[dict[str, Any]] = []
    for i, p_val in enumerate([2, 3, 5, 10]):
        mod = ar1_toeplitz_model(p_val, rho=0.75)
        panel_d.append(
            _evaluate_cell(
                cell_name=f"small_p_oas_p{p_val}",
                model=mod,
                n=n_small,
                sampler=_make_sampler(mod, n_small),
                estimators=est_small,
                replicates=replicates,
                seed=base_seed + 400 + i,
                n_boot=n_boot,
                include_oracle_linear=True,
            )
        )

    # Panel E: Robust MinCovDet vs shrinkage in low-dimensional regimes (p=8, n=80)
    p_rob, n_rob = 8, 80
    model_rob = ar1_toeplitz_model(p_rob, rho=0.7)
    est_rob: dict[str, EstimatorFn] = {
        "sample_ddof1": _wrap_sample_ddof1,
        "sklearn_lw": _wrap_lw,
        "sklearn_oas": _wrap_oas,
        "nonlinear_lw2020": lambda x: (analytical_nonlinear_shrinkage(x), None),
    }
    rob_specs: list[tuple[str, Callable[[np.random.Generator], NDArray[np.float64]]]] = [
        ("robust_gaussian", lambda rng: sample_gaussian(model_rob, n_rob, rng)),
        ("robust_student_t3", lambda rng: sample_student_t(model_rob, n_rob, 3.0, rng)),
        (
            "robust_contaminated_10pct",
            lambda rng: sample_contaminated_gaussian(
                model_rob, n_rob, rng, outlier_frac=0.10, outlier_scale=10.0
            ),
        ),
    ]
    panel_e: list[dict[str, Any]] = []
    for i, (cname, samp_fn) in enumerate(rob_specs):
        panel_e.append(
            _evaluate_cell(
                cell_name=cname,
                model=model_rob,
                n=n_rob,
                sampler=samp_fn,
                estimators=est_rob,
                replicates=replicates,
                seed=base_seed + 500 + i,
                n_boot=n_boot,
                include_mcd=True,
            )
        )

    elapsed = time.perf_counter() - t_start
    return {
        "config": {
            "replicates": replicates,
            "n_boot": n_boot,
            "base_seed": base_seed,
            "runtime_seconds": elapsed,
        },
        "panel_a_high_dim": panel_a,
        "panel_b_heavy_tails": panel_b,
        "panel_c_structured_illcond": panel_c,
        "panel_d_small_p_oas": panel_d,
        "panel_e_robust_mcd": panel_e,
    }

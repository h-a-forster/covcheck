"""Deterministic REPORT.md generator from results/audit.json, study.json, and metadata.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_float(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _fmt_sci(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}e}"


def _fmt_ci(block: dict[str, Any], digits: int = 2, suffix: str = "") -> str:
    est = block.get("estimate")
    lo = block.get("ci_low")
    hi = block.get("ci_high")
    if est is None or lo is None or hi is None:
        return "infeasible"
    return f"{est:.{digits}f}{suffix} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_cond(val: float | None) -> str:
    if val is None:
        return "inf"
    if val >= 1e4 or (0.0 < val < 1e-2):
        return f"{val:.2e}"
    return f"{val:.1f}"


def render_report(
    audit: dict[str, Any],
    study: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    """Render complete REPORT.md directly from persisted JSON results."""
    versions = metadata["versions"]
    cfg = study["config"]
    base = audit["exact_baseline"]
    oas_div = audit["oas_formula_divergence"]
    whitened = audit["oas_whitened_explosion"]
    scales = audit["extreme_scales"]["scales"]
    edge = audit["edge_cases"]

    scale_m100 = next(r for r in scales if r["scale"] == 1e-100)
    scale_p80 = next(r for r in scales if r["scale"] == 1e80)
    scale_p100 = next(r for r in scales if r["scale"] == 1e100)
    p2_row = next(r for r in oas_div["by_dimension"] if r["p"] == 2)
    p3_row = next(r for r in oas_div["by_dimension"] if r["p"] == 3)
    p50_row = next(r for r in oas_div["by_dimension"] if r["p"] == 50)
    non_psd_1e6 = next(r for r in edge["non_psd_nearest_distortion"] if r["variance_ratio"] == 1e6)

    # Pull Panel A, B, C, D, E highlights
    a_pn3 = next(c for c in study["panel_a_high_dim"] if c["cell"] == "hd_ar1_pn_3.0")
    b_gauss = next(c for c in study["panel_b_heavy_tails"] if c["cell"] == "heavytail_gaussian")
    b_t5 = next(c for c in study["panel_b_heavy_tails"] if c["cell"] == "heavytail_student_t5")
    b_t3 = next(c for c in study["panel_b_heavy_tails"] if c["cell"] == "heavytail_student_t3")

    c_sp3 = next(c for c in study["panel_c_structured_illcond"] if c["cell"] == "spiked_3factor")
    c_k8 = next(c for c in study["panel_c_structured_illcond"] if c["cell"] == "illcond_1e8")
    d_p2 = next(c for c in study["panel_d_small_p_oas"] if c["cell"] == "small_p_oas_p2")
    e_gauss = next(c for c in study["panel_e_robust_mcd"] if c["cell"] == "robust_gaussian")
    e_contam = next(
        c for c in study["panel_e_robust_mcd"] if c["cell"] == "robust_contaminated_10pct"
    )

    lines: list[str] = []
    lines.append("# Covariance Matrix Estimator Audit Report")
    lines.append("")
    lines.append(
        "Numbers reported by statistical software and ML libraries are rarely checked against an "
        "exact arithmetic reference or audited across non-ideal regimes. This report audits "
        f"`scikit-learn` ({versions['scikit-learn']}), `statsmodels` ({versions['statsmodels']}), "
        f"`scipy` ({versions['scipy']}), and `numpy` ({versions['numpy']}) on Python "
        f"{versions['python']} against arbitrary-precision rational (`fractions.Fraction`) "
        "references and independent analytical nonlinear shrinkage (Ledoit & Wolf, 2020) / "
        "Marchenko-Pastur eigenvalue clipping."
    )
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append("### What Works Accurately (Null / Verified Findings)")
    lines.append(
        f"- **Well-scaled exact agreement**: Across all {base['n_matrices_tested']} well-scaled "
        "audit matrices (including rank-deficient $p > n$), `sklearn.covariance.empirical_covariance` "
        f"(max rel. Frobenius error `{_fmt_sci(base['max_empirical_ddof0_rel_frob_err'])}`), "
        f"`numpy.cov(ddof=1)` (`{_fmt_sci(base['max_numpy_ddof1_rel_frob_err'])}`), "
        f"`sklearn.covariance.ledoit_wolf` (shrinkage abs. error `{_fmt_sci(base['max_ledoit_wolf_alpha_abs_err'])}`, "
        f"covariance rel. error `{_fmt_sci(base['max_ledoit_wolf_cov_rel_frob_err'])}`), "
        f"`ShrunkCovariance(0.25)` (`{_fmt_sci(base['max_shrunk_fixed_cov_rel_frob_err'])}`), and "
        "`sklearn.covariance.oas` (against its own documented omitted-$2/p$ formula, shrinkage abs. error "
        f"`{_fmt_sci(base['max_oas_sklearn_formula_alpha_abs_err'])}`) match exact rational references "
        "to machine precision."
    )
    lines.append(
        "- **Gaussian linear shrinkage accuracy**: Under well-conditioned Gaussian data (Panel B, $p=40, n=80$), "
        f"`sklearn` OAS (`{_fmt_ci(b_gauss['estimators']['sklearn_oas']['prial_pct'], 1, '%')}`, GMV "
        f"`{_fmt_ci(b_gauss['estimators']['sklearn_oas']['gmv_risk_ratio'], 3)}`) and `sklearn` Ledoit-Wolf "
        f"(`{_fmt_ci(b_gauss['estimators']['sklearn_lw']['prial_pct'], 1, '%')}`, GMV "
        f"`{_fmt_ci(b_gauss['estimators']['sklearn_lw']['gmv_risk_ratio'], 3)}`) are statistically tied; "
        f"in the extreme high-dimensional Gaussian regime ($p/n=3.0$, Panel A), OAS edges ahead on GMV risk "
        f"(`{_fmt_ci(a_pn3['estimators']['sklearn_oas']['gmv_risk_ratio'], 3)}` vs "
        f"`{_fmt_ci(a_pn3['estimators']['sklearn_lw']['gmv_risk_ratio'], 3)}`)."
    )
    lines.append("")
    lines.append("### Verified Bugs, Formula Divergences, and Statistical Failures")
    lines.append(
        f"1. **CRITICAL BUG — `sklearn.covariance.oas` negative-quadrillion shrinkage and indefinite "
        f"covariance on PCA-whitened data**: Across {whitened['n_trials']} PCA-whitened Gaussian "
        f"matrices ($n={whitened['n']}, p={whitened['p']}$, exact sample covariance $I_{{10}}$), "
        f"`sklearn` OAS returns **negative shrinkage** in `{whitened['sklearn_oas_negative_shrinkage_count']}/{whitened['n_trials']}` "
        f"(`{whitened['sklearn_oas_negative_shrinkage_rate_pct']:.1f}%`) trials (worst shrinkage "
        f"`{_fmt_sci(whitened['sklearn_oas_worst_shrinkage'])}`) and produces a **non-PSD indefinite "
        f"covariance matrix** in `{whitened['sklearn_oas_indefinite_cov_count']}/{whitened['n_trials']}` "
        f"(`{whitened['sklearn_oas_indefinite_cov_rate_pct']:.1f}%`) trials (worst minimum eigenvalue "
        f"`{whitened['sklearn_oas_worst_min_eig']:.3f}` instead of `1.000`) with zero warnings. "
        "Root cause: naive cancellation in `alpha - mu**2 / p` yields `-O(1e-16)`, `den == 0` misses "
        "negative denominators, and `min(num / den, 1.0)` lacks a lower clamp at `0.0`. "
        f"Our cancellation-safe reference fails `{whitened['safe_oas_failure_count']}/{whitened['n_trials']}` times."
    )
    lines.append(
        "2. **BUG — Silent zero-shrinkage collapse at `1e-100` and overflow at `1e80`/`1e100`**: "
        f"At scale `1e-100` (where covariance entries `~1e-200` are normal float64 values and exact "
        f"scale-invariant shrinkage is `{scale_m100['exact_lw_shrinkage']:.4f}`), `sklearn.covariance.ledoit_wolf` "
        f"silently returns shrinkage `{scale_m100['sklearn_lw_shrinkage']:.4f}` because fourth-power "
        "intermediate products underflow to zero. At scales `1e80` and `1e100`, both `ledoit_wolf` "
        f"(`{scale_p80['sklearn_lw_status']}`, `{scale_p100['sklearn_lw_status']}`) and `oas` "
        f"(`{scale_p80['sklearn_oas_status']}`, `{scale_p100['sklearn_oas_status']}`) crash due to fourth-power overflow."
    )
    lines.append(
        "3. **FORMULA DIVERGENCE — `sklearn` OAS omits `-2/p` from Chen et al. (2010) Eq. (23)**: "
        f"At $p=2$ ($n={oas_div['n']}$), omitting `2/p` inflates shrinkage by `+{p2_row['mean_rel_inflation_pct']:.1f}%` "
        f"(mean $\\hat\\rho$ `{p2_row['mean_alpha_sklearn']:.4f}` vs exact Chen 2010 `{p2_row['mean_alpha_chen2010']:.4f}`, "
        f"covariance Frobenius gap `{p2_row['mean_cov_rel_frob_gap_pct']:.2f}%`); at $p=3$ by "
        f"`+{p3_row['mean_rel_inflation_pct']:.1f}%`; fading to `+{p50_row['mean_rel_inflation_pct']:.2f}%` at $p=50$. "
        f"In Panel D ($n=20, p=2$), this omission costs `{_fmt_ci(d_p2['paired_oas_chen_minus_sklearn_prial_pct'], 2, '%')}` "
        f"Frobenius PRIAL, turning OAS from `{d_p2['estimators']['oas_chen2010']['prial_pct']['estimate']:.2f}%` "
        f"(beating sample cov) to `{d_p2['estimators']['sklearn_oas']['prial_pct']['estimate']:.2f}%` (worse than sample cov)."
    )
    lines.append(
        "4. **STATISTICAL FAILURE — Heavy-tail breakdown of OAS and nonlinear LW2020 under Student-$t_5$ and $t_3$**: "
        f"Under Student-$t_5$ (Panel B, $p=40, n=80$), oracle linear shrinkage rises from "
        f"`{b_gauss['estimators']['oracle_linear']['shrinkage']['estimate']:.3f}` (Gaussian) to "
        f"`{b_t5['estimators']['oracle_linear']['shrinkage']['estimate']:.3f}`; Ledoit-Wolf tracks it "
        f"(`{b_t5['estimators']['sklearn_lw']['shrinkage']['estimate']:.3f}`, PRIAL "
        f"`{b_t5['estimators']['sklearn_lw']['prial_pct']['estimate']:.1f}%`), while OAS moves in the wrong direction "
        f"(`{b_t5['estimators']['sklearn_oas']['shrinkage']['estimate']:.3f}`, PRIAL "
        f"`{b_t5['estimators']['sklearn_oas']['prial_pct']['estimate']:.1f}%`). Under Student-$t_3$ "
        "(infinite 4th moment), oracle shrinkage jumps to "
        f"`{b_t3['estimators']['oracle_linear']['shrinkage']['estimate']:.3f}`, Ledoit-Wolf reaches "
        f"`{b_t3['estimators']['sklearn_lw']['shrinkage']['estimate']:.3f}` (PRIAL "
        f"`{b_t3['estimators']['sklearn_lw']['prial_pct']['estimate']:.1f}%`, GMV "
        f"`{b_t3['estimators']['sklearn_lw']['gmv_risk_ratio']['estimate']:.3f}`), whereas OAS drops to "
        f"`{b_t3['estimators']['sklearn_oas']['shrinkage']['estimate']:.3f}` (PRIAL "
        f"`{b_t3['estimators']['sklearn_oas']['prial_pct']['estimate']:.1f}%`) and nonlinear LW2020 "
        f"loses almost all Frobenius gain (PRIAL `{b_t3['estimators']['nonlinear_lw2020']['prial_pct']['estimate']:.1f}%`) "
        "because Marchenko-Pastur theory requires finite fourth moments."
    )
    lines.append(
        "5. **GEOMETRIC DISTORTION — `statsmodels.cov_nearest` on heteroskedastic and constant-column inputs**: "
        "Because `cov_nearest` projects in correlation space rather than covariance space, on a "
        f"heteroskedastic non-PSD matrix with variance ratio `1e6` (smallest eigenvalue `{non_psd_1e6['input_min_eig']:.3f}`), "
        f"exact Higham (1988) Frobenius projection moves the matrix by `{non_psd_1e6['higham_frob_dist']:.3f}`, "
        f"whereas `cov_nearest(method='clipped')` moves it by `{non_psd_1e6['sm_clipped_frob_dist']:.2f}` "
        f"(`{non_psd_1e6['sm_clipped_distortion_ratio']:.1f}x` distortion) and `method='nearest'` by "
        f"`{non_psd_1e6['sm_nearest_frob_dist']:.2f}` (`{non_psd_1e6['sm_nearest_distortion_ratio']:.1f}x`). "
        f"On any covariance matrix with a zero-variance column, `cov_nearest` crashes with `{edge['constant_column']['statsmodels_cov_nearest_status']}`."
    )
    lines.append(
        "6. **STRUCTURED, ILL-CONDITIONED, AND CONTAMINATED REGIMES**: "
        f"On the 3-factor spiked model (Panel C), nonlinear Ledoit-Wolf (2020) achieves GMV risk ratio "
        f"`{c_sp3['estimators']['nonlinear_lw2020']['gmv_risk_ratio']['estimate']:.3f}` vs "
        f"`{c_sp3['estimators']['sklearn_lw']['gmv_risk_ratio']['estimate']:.3f}` for linear Ledoit-Wolf "
        f"and `{c_sp3['estimators']['sample_ddof1']['gmv_risk_ratio']['estimate']:.3f}` for sample covariance. "
        f"On severely ill-conditioned spectra ($\\kappa=10^8$), nonlinear shrinkage (with Laurent-series "
        f"Hilbert transform eliminating float64 cancellation) achieves PRIAL "
        f"`{c_k8['estimators']['nonlinear_lw2020']['prial_pct']['estimate']:.1f}%`, Stein loss "
        f"`{c_k8['estimators']['nonlinear_lw2020']['stein_loss']['estimate']:.2f}`, and GMV risk ratio "
        f"`{c_k8['estimators']['nonlinear_lw2020']['gmv_risk_ratio']['estimate']:.3f}`, whereas linear shrinkage "
        f"inflates GMV risk ratio to `{c_k8['estimators']['sklearn_lw']['gmv_risk_ratio']['estimate']:.2f}`. "
        f"In Panel E ($p=8, n=80$), `MinCovDet` dominates under 10% gross outliers "
        f"(PRIAL `{e_contam['estimators']['sklearn_mcd']['prial_pct']['estimate']:.1f}%`, Stein "
        f"`{e_contam['estimators']['sklearn_mcd']['stein_loss']['estimate']:.2f}`), but suffers severe "
        f"efficiency loss on clean Gaussian data (PRIAL `{e_gauss['estimators']['sklearn_mcd']['prial_pct']['estimate']:.1f}%`)."
    )
    lines.append("")

    # Section 1: Exact Rational Differential Audit
    lines.append("## 1. Exact Rational Differential Audit (`fractions.Fraction`)")
    lines.append("")
    lines.append("### 1.1 Well-Scaled Agreement and `ddof=0` vs `ddof=1` Scaling")
    lines.append("")
    lines.append(
        "| Library Estimator | Exact Rational Reference | Max Shrinkage Abs. Err | Max Cov Rel. Frob Err |"
    )
    lines.append("| --- | --- | ---: | ---: |")
    lines.append(
        f"| `sklearn.empirical_covariance` | `exact_sample_covariance(ddof=0)` | — | `{_fmt_sci(base['max_empirical_ddof0_rel_frob_err'])}` |"
    )
    lines.append(
        f"| `numpy.cov(ddof=1)` | `exact_sample_covariance(ddof=1)` | — | `{_fmt_sci(base['max_numpy_ddof1_rel_frob_err'])}` |"
    )
    lines.append(
        f"| `sklearn.ledoit_wolf` | `exact_ledoit_wolf(lw2004)` | `{_fmt_sci(base['max_ledoit_wolf_alpha_abs_err'])}` | `{_fmt_sci(base['max_ledoit_wolf_cov_rel_frob_err'])}` |"
    )
    lines.append(
        f"| `sklearn.ShrunkCovariance(0.25)` | `exact_shrunk_covariance(ddof=0, 1/4)` | — | `{_fmt_sci(base['max_shrunk_fixed_cov_rel_frob_err'])}` |"
    )
    lines.append(
        f"| `sklearn.oas` | `exact_oas(variant='sklearn')` | `{_fmt_sci(base['max_oas_sklearn_formula_alpha_abs_err'])}` | `{_fmt_sci(base['max_oas_sklearn_formula_cov_rel_frob_err'])}` |"
    )
    lines.append("")
    lines.append(
        "All `scikit-learn` covariance estimators use `1/n` (`ddof=0`, MLE) scaling even when "
        "`assume_centered=False`, diverging from `numpy.cov`/`pandas.DataFrame.cov` (`ddof=1`) by "
        "exactly $1/n$ relative to $S_{n-1}$:"
    )
    lines.append("")
    lines.append(
        "| $(n, p)$ | Empirical `ddof=0` vs `ddof=1` Rel. Gap | Exact $1/n$ | LW2004 vs `ddof=1` $|\\Delta\\hat\\alpha|$ | LW2004 vs `ddof=1` Cov Rel. Gap |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in base["ddof_scaling_gaps"]:
        lines.append(
            f"| ({row['n']}, {row['p']}) | `{row['emp_rel_gap_1_over_n']:.6f}` | `{row['exact_1_over_n']:.6f}` | "
            f"`{row['lw2004_vs_ddof1_alpha_diff']:.6f}` | `{row['lw2004_vs_ddof1_cov_rel_gap']:.6f}` |"
        )
    lines.append("")

    # Section 1.2: OAS Formula Divergence
    lines.append(
        "### 1.2 OAS Formula Divergence: Chen et al. (2010) Eq. (23) vs `sklearn` Omitted-$2/p$"
    )
    lines.append("")
    lines.append(
        f"Evaluated across {oas_div['replicates_per_p']} Gaussian AR(1) ($\\rho={oas_div['rho']}$) "
        f"replicates per dimension at $n={oas_div['n']}$:"
    )
    lines.append("")
    lines.append(
        "| $p$ | Mean $\\hat\\rho$ (Chen 2010) | Mean $\\hat\\rho$ (`sklearn`) | Mean Abs. Inflation | Max Abs. Inflation | Mean Rel. Inflation | Mean Cov Rel. Frob Gap |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in oas_div["by_dimension"]:
        lines.append(
            f"| {row['p']} | `{row['mean_alpha_chen2010']:.4f}` | `{row['mean_alpha_sklearn']:.4f}` | "
            f"`+{row['mean_abs_inflation']:.4f}` | `{row['max_abs_inflation']:.4f}` | "
            f"`+{row['mean_rel_inflation_pct']:.2f}%` | `{row['mean_cov_rel_frob_gap_pct']:.2f}%` |"
        )
    lines.append("")

    # Section 2: Edge Cases & Numerical Pathologies
    lines.append("## 2. Edge-Case and Numerical Pathology Audit")
    lines.append("")
    lines.append("### 2.1 `sklearn` OAS Catastrophic Explosion on PCA-Whitened Data")
    lines.append("")
    w_ex = whitened["worst_example"]
    lines.append(
        f"- **Setup**: {whitened['n_trials']} random Gaussian matrices ($n={whitened['n']}, p={whitened['p']}$) "
        "centered and SVD-whitened ($X_{\\text{white}} = U\\sqrt{n}$) so exact sample covariance is $I_{10}$."
    )
    lines.append(
        f"- **`sklearn.covariance.oas`**: `{whitened['sklearn_oas_negative_shrinkage_count']}/{whitened['n_trials']}` "
        f"(`{whitened['sklearn_oas_negative_shrinkage_rate_pct']:.1f}%`) return negative shrinkage; "
        f"`{whitened['sklearn_oas_indefinite_cov_count']}/{whitened['n_trials']}` "
        f"(`{whitened['sklearn_oas_indefinite_cov_rate_pct']:.1f}%`) return an indefinite matrix (`min_eig < 0`)."
    )
    if w_ex is not None:
        lines.append(
            f"- **Worst case (seed `{w_ex['seed']}`)**: `shrinkage = {_fmt_sci(w_ex['sklearn_oas_shrinkage'])}`, "
            f"`min_eig = {w_ex['sklearn_oas_min_eig']:.4f}`, `max_eig = {w_ex['sklearn_oas_max_eig']:.4f}`, "
            f"`||Sigma_hat - I||_F = {w_ex['sklearn_oas_frob_err_from_I']:.4f}`."
        )
    lines.append(
        f"- **Controls**: `safe_oas_chen2010` failures: `{whitened['safe_oas_failure_count']}/{whitened['n_trials']}`; "
        f"`sklearn.covariance.ledoit_wolf` failures: `{whitened['sklearn_lw_failure_count']}/{whitened['n_trials']}`."
    )
    lines.append("")

    lines.append("### 2.2 Extreme Scale Invariance (`1e-100` to `1e100`)")
    lines.append("")
    lines.append(
        "| Scale | Exact LW $\\hat\\alpha$ | `sklearn` LW Status / $\\hat\\alpha$ | `sklearn` OAS Status / $\\hat\\alpha$ | `safe_lw` $|\\Delta\\hat\\alpha|$ | `safe_oas` $|\\Delta\\hat\\alpha|$ | NLW Rescaled Rel. Err |"
    )
    lines.append("| ---: | ---: | --- | --- | ---: | ---: | ---: |")
    for r in scales:
        sk_lw_cell = (
            f"{r['sklearn_lw_status']} (`{r['sklearn_lw_shrinkage']:.4f}`)"
            if r["sklearn_lw_shrinkage"] is not None
            else f"`{r['sklearn_lw_status']}`"
        )
        sk_oas_cell = (
            f"{r['sklearn_oas_status']} (`{r['sklearn_oas_shrinkage']:.4f}`)"
            if r["sklearn_oas_shrinkage"] is not None
            else f"`{r['sklearn_oas_status']}`"
        )
        lines.append(
            f"| `{r['scale']:.0e}` | `{r['exact_lw_shrinkage']:.4f}` | {sk_lw_cell} | {sk_oas_cell} | "
            f"`{_fmt_sci(r['safe_lw_alpha_err'])}` | `{_fmt_sci(r['safe_oas_chen_alpha_err'])}` | "
            f"`{_fmt_sci(r['nlw_rescaled_rel_frob_err'])}` |"
        )
    lines.append("")

    lines.append("### 2.3 `statsmodels.cov_nearest` vs Exact Higham (1988) Frobenius Projection")
    lines.append("")
    lines.append(
        "| Variance Ratio | Input $\\lambda_{\\min}$ | Higham Frob Dist | `cov_nearest(clipped)` Dist (Ratio) | `cov_nearest(nearest)` Dist (Ratio) | `nearest` Warnings |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in edge["non_psd_nearest_distortion"]:
        lines.append(
            f"| `{r['variance_ratio']:.0e}` | `{r['input_min_eig']:.4f}` | `{r['higham_frob_dist']:.4f}` | "
            f"`{r['sm_clipped_frob_dist']:.3f}` (`{r['sm_clipped_distortion_ratio']:.1f}x`) | "
            f"`{r['sm_nearest_frob_dist']:.3f}` (`{r['sm_nearest_distortion_ratio']:.1f}x`) | "
            f"`{r['sm_nearest_warnings']}` |"
        )
    lines.append("")

    lines.append("### 2.4 Additional Structural & Conditioning Edge Cases")
    lines.append("")
    anti = edge["antipodal_lw_negative"]
    ccol = edge["constant_column"]
    coll = edge["collinear_columns"]
    rk = edge["rank_deficient_p30_n10"]
    off = edge["high_mean_offset_1e9"]
    lines.append(
        f"- **Antipodal rank-1 rows (`[v, -v, v, -v]`, exact $\\hat\\alpha = 0$)**: `sklearn.ledoit_wolf_shrinkage` "
        f"returns tiny negative shrinkage in `{anti['negative_shrinkage_count']}/{anti['n_trials']}` trials "
        f"(most negative `{_fmt_sci(anti['most_negative_shrinkage'])}`) due to missing lower clamp at 0 (benign magnitude)."
    )
    lines.append(
        f"- **Constant column (`X[:, 0] = 5.0`)**: `statsmodels.cov_nearest` crashes (`{ccol['statsmodels_cov_nearest_status']}`); "
        f"`ledoit_wolf` (`min_eig={ccol['lw_min_eig']:.4f}`), `oas` (`min_eig={ccol['oas_min_eig']:.4f}`), "
        f"`nonlinear_lw2020` (`min_eig={ccol['nlw_min_eig']:.4f}`), and `mp_clip` (`min_eig={ccol['mp_min_eig']:.4f}`) remain strictly PD."
    )
    lines.append(
        f"- **Exact collinear column (`X[:, 1] = 2 * X[:, 0]`)**: sample cov is singular (`min_eig={_fmt_sci(coll['emp_min_eig'])}`); "
        f"`ledoit_wolf` (`cond={coll['lw_cond']:.1f}`), `oas` (`cond={coll['oas_cond']:.1f}`), and "
        f"`nonlinear_lw2020` (`cond={coll['nlw_cond']:.1f}`) stay well-conditioned."
    )
    lines.append(
        f"- **Rank-deficient $p > n$ ($p=30, n=10$)**: sample cov is singular (`emp_gmv_feasible={rk['emp_gmv_feasible']}`); "
        f"condition numbers: `ledoit_wolf={rk['lw_cond']:.2f}`, `oas={rk['oas_cond']:.2f}`, "
        f"`nonlinear_lw2020={rk['nlw_cond']:.2f}`, `mp_clip={rk['mp_cond']:.2f}`."
    )
    lines.append(
        f"- **High-mean offset (`X + 1e9`)**: float64 representation of `X + 1e9` loses ~9 digits before any estimator "
        f"runs (exact shifted vs exact unshifted rel. Frobenius error `{_fmt_sci(off['exact_shifted_vs_exact_unshifted_rel_frob_err'])}`); "
        f"given those float64 inputs, `sklearn.ledoit_wolf` matches the exact rational reference within "
        f"`{_fmt_sci(off['sklearn_vs_exact_on_shifted_inputs_rel_frob_err'])}`."
    )
    lines.append("")
    lines.append(
        "**Exact Rational GMV vs Float64 Cholesky GMV on Ill-Conditioned Rational Matrices:**"
    )
    lines.append("")
    lines.append(
        "| True $\\kappa(\\Sigma)$ | Exact Rational GMV Ratio | Float64 GMV Ratio | Abs. Error |"
    )
    lines.append("| ---: | ---: | ---: | ---: |")
    for g in edge["ill_conditioned_exact_gmv"]:
        lines.append(
            f"| `{g['kappa']:.0e}` | `{g['exact_risk_ratio']:.12f}` | `{g['float64_risk_ratio']:.12f}` | `{_fmt_sci(g['abs_err'])}` |"
        )
    lines.append("")

    # Section 3: Monte Carlo Study
    lines.append(
        f"## 3. Monte Carlo Study ($R = {cfg['replicates']}$ Replicates per Cell, "
        f"{cfg['n_boot']} Bootstrap Draws, 95% CIs)"
    )
    lines.append("")

    # Panel A
    lines.append(
        "### 3.1 Panel A: High-Dimensional Aspect Ratios ($p/n \\in \\{0.1, 0.5, 0.9, 1.5, 3.0\\}$, Gaussian AR(1) $\\rho=0.7, p=45$)"
    )
    lines.append("")
    lines.append(
        "| $p/n$ ($n$) | Estimator | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | Median $\\kappa(\\hat\\Sigma)$ | GMV Risk Ratio [95% CI] |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for cell in study["panel_a_high_dim"]:
        label = f"`{cell['p_over_n']:.1f}` ($n={cell['n']}$)"
        for est_key in (
            "sample_ddof1",
            "sample_ddof0",
            "sklearn_lw",
            "sklearn_oas",
            "nonlinear_lw2020",
            "mp_clip",
        ):
            e = cell["estimators"][est_key]
            lines.append(
                f"| {label} | `{est_key}` | {_fmt_ci(e['prial_pct'], 1, '%')} | "
                f"{_fmt_ci(e['stein_loss'], 2)} | `{_fmt_cond(e['median_cond']['estimate'])}` | "
                f"{_fmt_ci(e['gmv_risk_ratio'], 3)} |"
            )
    lines.append("")

    # Panel B
    lines.append(
        "### 3.2 Panel B: Heavy-Tailed Elliptical Breakdown (Gaussian vs Student-$t_5$ vs Student-$t_3$, $p=40, n=80$)"
    )
    lines.append("")
    lines.append(
        "All three distributions share the exact same population covariance $\\Sigma$ (AR(1), $\\rho=0.7$, "
        f"true $\\kappa={b_gauss['true_condition_number']:.1f}$)."
    )
    lines.append("")
    lines.append(
        "| Distribution | Estimator | Mean Shrinkage $\\hat\\alpha$ [95% CI] | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | GMV Risk Ratio [95% CI] |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for cell in study["panel_b_heavy_tails"]:
        dist = cell["distribution"]
        for est_key in (
            "oracle_linear",
            "sklearn_lw",
            "sklearn_oas",
            "oas_chen2010",
            "nonlinear_lw2020",
            "mp_clip",
        ):
            e = cell["estimators"][est_key]
            sh_str = _fmt_ci(e["shrinkage"], 3) if "shrinkage" in e else "—"
            lines.append(
                f"| `{dist}` | `{est_key}` | {sh_str} | {_fmt_ci(e['prial_pct'], 1, '%')} | "
                f"{_fmt_ci(e['stein_loss'], 2)} | {_fmt_ci(e['gmv_risk_ratio'], 3)} |"
            )
    lines.append("")

    # Panel C
    lines.append(
        "### 3.3 Panel C: Spiked Factor Models and Ill-Conditioned Spectra ($p=40, n=80$, Gaussian)"
    )
    lines.append("")
    lines.append(
        "| Regime (True $\\kappa$) | Estimator | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | Median $\\kappa(\\hat\\Sigma)$ | GMV Risk Ratio [95% CI] |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for cell in study["panel_c_structured_illcond"]:
        reg = f"`{cell['cell']}` (`{_fmt_cond(cell['true_condition_number'])}`)"
        for est_key in ("sample_ddof1", "sklearn_lw", "sklearn_oas", "nonlinear_lw2020", "mp_clip"):
            e = cell["estimators"][est_key]
            lines.append(
                f"| {reg} | `{est_key}` | {_fmt_ci(e['prial_pct'], 1, '%')} | "
                f"{_fmt_ci(e['stein_loss'], 2)} | `{_fmt_cond(e['median_cond']['estimate'])}` | "
                f"{_fmt_ci(e['gmv_risk_ratio'], 3)} |"
            )
    lines.append("")

    # Panel D
    lines.append(
        "### 3.4 Panel D: Small-$p$ OAS Empirical Test — Chen et al. (2010) Eq. (23) vs `sklearn` ($n=20$, AR(1) $\\rho=0.75$)"
    )
    lines.append("")
    lines.append(
        "| $p$ | `oas_chen2010` PRIAL (%) | `sklearn_oas` PRIAL (%) | Paired $\\Delta$PRIAL (Chen $-$ `sklearn`) [95% CI] | `sklearn_lw` PRIAL (%) |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for cell in study["panel_d_small_p_oas"]:
        e_ch = cell["estimators"]["oas_chen2010"]
        e_sk = cell["estimators"]["sklearn_oas"]
        e_lw = cell["estimators"]["sklearn_lw"]
        diff = cell["paired_oas_chen_minus_sklearn_prial_pct"]
        lines.append(
            f"| {cell['p']} | {_fmt_ci(e_ch['prial_pct'], 2, '%')} | {_fmt_ci(e_sk['prial_pct'], 2, '%')} | "
            f"{_fmt_ci(diff, 2, '%')} | {_fmt_ci(e_lw['prial_pct'], 2, '%')} |"
        )
    lines.append("")

    # Panel E
    lines.append(
        "### 3.5 Panel E: Robust `MinCovDet` vs Shrinkage ($p=8, n=80$, AR(1) $\\rho=0.7$)"
    )
    lines.append("")
    lines.append(
        "| Regime | Estimator | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | GMV Risk Ratio [95% CI] |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for cell in study["panel_e_robust_mcd"]:
        reg = f"`{cell['cell']}`"
        for est_key in (
            "sample_ddof1",
            "sklearn_lw",
            "sklearn_oas",
            "nonlinear_lw2020",
            "sklearn_mcd",
        ):
            e = cell["estimators"][est_key]
            lines.append(
                f"| {reg} | `{est_key}` | {_fmt_ci(e['prial_pct'], 1, '%')} | "
                f"{_fmt_ci(e['stein_loss'], 2)} | {_fmt_ci(e['gmv_risk_ratio'], 3)} |"
            )
    lines.append("")

    # Section 4: Reproducibility
    lines.append("## 4. Reproducibility and Methodology")
    lines.append("")
    lines.append(
        "Every figure in this report is generated deterministically from `results/*.json` and verified by `tests/test_report_numbers.py`."
    )
    lines.append("")
    lines.append("```bash")
    lines.append("uv sync --no-build --python 3.12.10")
    lines.append("uv run covcheck verify")
    lines.append(
        f"uv run covcheck study --replicates {cfg['replicates']} --n-boot {cfg['n_boot']} --seed {cfg['base_seed']}"
    )
    lines.append("uv run covcheck report")
    lines.append("uv run pytest")
    lines.append("```")
    lines.append("")
    lines.append(
        f"- **Environment**: Python `{versions['python']}`, `numpy=={versions['numpy']}`, "
        f"`scipy=={versions['scipy']}`, `scikit-learn=={versions['scikit-learn']}`, "
        f"`statsmodels=={versions['statsmodels']}`."
    )
    lines.append(
        f"- **Study runtime**: `{cfg['runtime_seconds']:.1f}s` across `{cfg['replicates']}` replicates per cell."
    )
    lines.append("")

    return "\n".join(lines)


def build_report_from_dir(results_dir: Path, output_path: Path) -> str:
    """Load JSON artifacts from results_dir, render REPORT.md, and write to output_path."""
    audit = json.loads((results_dir / "audit.json").read_text(encoding="utf-8"))
    study = json.loads((results_dir / "study.json").read_text(encoding="utf-8"))
    metadata = json.loads((results_dir / "metadata.json").read_text(encoding="utf-8"))
    rendered = render_report(audit, study, metadata)
    output_path.write_text(rendered, encoding="utf-8")
    return rendered
